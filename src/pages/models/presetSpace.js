/* A preset's members from its parameters.

   /models and /simulations/presets describe a preset by its parameters, not
   by listing its members: `axes` (each swept parameter's values; a compound
   axis also gives the fields each of its rows binds), `derived` (names
   computed from them, `{name: expression}`) and `constraints` (expressions
   every member satisfies). The members are every combination of axis values
   the constraints keep, the derived names evaluated first, as ServingStudio
   Sim's launcher expands a preset (`launcher/schema/expand.py`).

   The expressions are the launcher's small Python subset
   (`launcher/schema/expr.py`): numbers, strings, True/False/None, names,
   arithmetic (+ - * / // % **), comparisons (chained, as Python chains
   them), and/or/not, `a if c else b`, parentheses and min/max/abs. This
   evaluates them with Python's meaning. */

/* ---------- Expressions ---------- */

const TOKEN =
  /\s*(?:(\d+\.\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?|\d+(?:[eE][+-]?\d+)?)|('(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*")|([A-Za-z_]\w*)|(\*\*|\/\/|==|!=|<=|>=|[-+*/%<>(),]))/y;

function tokenize(text) {
  const tokens = [];
  TOKEN.lastIndex = 0;
  while (TOKEN.lastIndex < text.length) {
    if (/^\s*$/.test(text.slice(TOKEN.lastIndex))) break;
    const at = TOKEN.lastIndex;
    const match = TOKEN.exec(text);
    if (!match) throw new Error(`cannot read ${JSON.stringify(text)} at ${at}`);
    const [, number, string, name, op] = match;
    if (number != null) tokens.push({ type: "value", value: Number(number) });
    else if (string != null)
      tokens.push({
        type: "value",
        value: string.slice(1, -1).replace(/\\(.)/g, "$1"),
      });
    else if (name != null) tokens.push({ type: "name", value: name });
    else tokens.push({ type: "op", value: op });
  }
  return tokens;
}

const KEYWORDS = new Set(["and", "or", "not", "if", "else"]);
const CONSTANTS = { True: true, False: false, None: null };
const FUNCTIONS = {
  min: (...args) => args.reduce((a, b) => (pyLess(b, a) ? b : a)),
  max: (...args) => args.reduce((a, b) => (pyLess(a, b) ? b : a)),
  abs: (value) => Math.abs(value),
};

/* Python's truth, equality and order, for the values a preset holds:
   numbers, booleans (equal to 1 and 0), strings and None. */
const truthy = (value) =>
  !(value == null || value === false || value === 0 || value === "");
const numeric = (value) => typeof value === "number" || typeof value === "boolean";
const pyEqual = (a, b) =>
  numeric(a) && numeric(b) ? Number(a) === Number(b) : a === b;
const pyLess = (a, b) => (numeric(a) && numeric(b) ? Number(a) < Number(b) : a < b);
const COMPARE = {
  "==": pyEqual,
  "!=": (a, b) => !pyEqual(a, b),
  "<": pyLess,
  "<=": (a, b) => pyLess(a, b) || pyEqual(a, b),
  ">": (a, b) => pyLess(b, a),
  ">=": (a, b) => pyLess(b, a) || pyEqual(a, b),
};
const ARITHMETIC = {
  "+": (a, b) => (numeric(a) && numeric(b) ? Number(a) + Number(b) : a + b),
  "-": (a, b) => a - b,
  "*": (a, b) => a * b,
  "/": (a, b) => a / b,
  "//": (a, b) => Math.floor(a / b),
  "%": (a, b) => a - b * Math.floor(a / b),
};

/* Parse an expression into a function of an environment ({name: value}).
   A name the environment lacks is an error, as it is in Python. */
export function compile(text) {
  const tokens = tokenize(text);
  let at = 0;
  const peek = () => tokens[at];
  const isOp = (value) => peek()?.type === "op" && peek().value === value;
  const isWord = (value) => peek()?.type === "name" && peek().value === value;
  const expect = (check, what) => {
    if (!check()) throw new Error(`${JSON.stringify(text)}: expected ${what}`);
    at += 1;
  };

  const ternary = () => {
    const then = or();
    if (!isWord("if")) return then;
    at += 1;
    const condition = or();
    expect(() => isWord("else"), "else");
    const otherwise = ternary();
    return (env) => (truthy(condition(env)) ? then(env) : otherwise(env));
  };
  const or = () => {
    let left = and();
    while (isWord("or")) {
      at += 1;
      const [a, b] = [left, and()];
      left = (env) => {
        const value = a(env);
        return truthy(value) ? value : b(env);
      };
    }
    return left;
  };
  const and = () => {
    let left = not();
    while (isWord("and")) {
      at += 1;
      const [a, b] = [left, not()];
      left = (env) => {
        const value = a(env);
        return truthy(value) ? b(env) : value;
      };
    }
    return left;
  };
  const not = () => {
    if (!isWord("not")) return comparison();
    at += 1;
    const operand = not();
    return (env) => !truthy(operand(env));
  };
  const comparison = () => {
    const first = arithmetic();
    const chain = [];
    while (peek()?.type === "op" && COMPARE[peek().value]) {
      const op = COMPARE[tokens[at++].value];
      chain.push([op, arithmetic()]);
    }
    if (!chain.length) return first;
    return (env) => {
      let left = first(env);
      for (const [op, next] of chain) {
        const right = next(env);
        if (!op(left, right)) return false;
        left = right;
      }
      return true;
    };
  };
  const binary = (operand, ops) => () => {
    let left = operand();
    while (peek()?.type === "op" && ops.includes(peek().value)) {
      const op = ARITHMETIC[tokens[at++].value];
      const [a, b] = [left, operand()];
      left = (env) => op(a(env), b(env));
    }
    return left;
  };
  const unary = () => {
    if (isOp("-") || isOp("+")) {
      const sign = tokens[at++].value === "-" ? -1 : 1;
      const operand = unary();
      return (env) => sign * operand(env);
    }
    return power();
  };
  const power = () => {
    const base = atom();
    if (!isOp("**")) return base;
    at += 1;
    const exponent = unary();
    return (env) => base(env) ** exponent(env);
  };
  const term = binary(unary, ["*", "/", "//", "%"]);
  const arithmetic = binary(term, ["+", "-"]);
  const atom = () => {
    const token = tokens[at++];
    if (!token) throw new Error(`${JSON.stringify(text)}: unexpected end`);
    if (token.type === "value") return () => token.value;
    if (token.type === "op" && token.value === "(") {
      const inner = ternary();
      expect(() => isOp(")"), ")");
      return inner;
    }
    if (token.type === "name" && !KEYWORDS.has(token.value)) {
      if (token.value in CONSTANTS) return () => CONSTANTS[token.value];
      if (isOp("(")) {
        const fn = FUNCTIONS[token.value];
        if (!fn)
          throw new Error(`${JSON.stringify(text)}: no function ${token.value}`);
        at += 1;
        const args = [];
        while (!isOp(")")) {
          args.push(ternary());
          if (!isOp(")")) expect(() => isOp(","), ",");
        }
        at += 1;
        return (env) => fn(...args.map((arg) => arg(env)));
      }
      return (env) => {
        if (!(token.value in env))
          throw new Error(`name ${token.value} is not defined`);
        return env[token.value];
      };
    }
    throw new Error(`${JSON.stringify(text)}: unexpected ${String(token.value)}`);
  };

  const expression = ternary();
  if (at !== tokens.length)
    throw new Error(
      `${JSON.stringify(text)}: unexpected ${String(tokens[at].value)}`,
    );
  return expression;
}

/* ---------- GPUs ---------- */

/* The axis that picks the GPU. A preset that serves several GPUs has one, and
   the `gpu` its catalog entry gives is then only the first. */
export const isGpuAxis = (axis) => axis.name === "gpu";

/* Every GPU a preset offers: its GPU axis's values, else its one `gpu`. A sim
   preset has a `gpu` per pool, so its caller passes the pool's. */
export const offeredGpus = (preset, gpu = preset.gpu) =>
  preset.axes.find(isGpuAxis)?.values ?? [gpu];

/* ---------- Members ---------- */

const product = (lists) =>
  lists.reduce(
    (out, list) => out.flatMap((head) => list.map((v) => [...head, v])),
    [[]],
  );

/* Every member of `preset` as `{params}`, in the launcher's order (the first
   axis varies slowest). Computed once per preset object. */
const expanded = new WeakMap();
export function presetMembers(preset) {
  if (expanded.has(preset)) return expanded.get(preset);
  const axes = preset.axes ?? [];
  const derived = Object.entries(preset.derived ?? {}).map(([name, text]) => [
    name,
    compile(text),
  ]);
  const constraints = (preset.constraints ?? []).map(compile);
  const members = product(axes.map((axis) => axis.values))
    .map((values) => {
      const params = {};
      const env = {};
      axes.forEach((axis, index) => {
        const value = values[index];
        if (axis.rows) Object.assign(env, axis.rows[value]);
        env[axis.name] = value;
        params[axis.name] = value;
      });
      for (const [name, evaluate] of derived) env[name] = evaluate(env);
      return constraints.every((keep) => truthy(keep(env))) ? { params } : null;
    })
    .filter(Boolean);
  expanded.set(preset, members);
  return members;
}

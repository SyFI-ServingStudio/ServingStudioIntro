/* By kernel gap: each kernel call site's predicted time against the time its
   work takes at a limit, from the /predict answer's per-section `limits`
   (the Analyzer's `kernel-limits`: per slot, one call's `ms` and, per batch
   policy, its `bound` and the limit times).

   A call site's time is counted as the By kernel tab counts it: on the
   critical path of the section's cost tree (`nodes`), its layers summed.
   Under a `sum` every child adds, and a run of identical siblings shown once
   (`copies`) adds once per copy; under a `max` or `parallel` only the slowest
   child counts, scaled to the node's own time (the Analyzer divides the
   slowest child by the node's overlap). Each leaf's limit time is scaled by the same repeats as its
   predicted time, so the two columns compare the same calls. */

/* Which limit the gap is measured against, by `limits` field. */
export const REFERENCES = [
  ["hardware_ms", "Hardware spec", "R5"],
  ["burst_ms", "Burst peak", "R4b"],
  ["sustained_ms", "Sustained peak", "R4a"],
];
export const BATCHES = [
  ["locked", "As given"],
  ["unlocked", "Best batch"],
];
export const BOUNDS = [
  ["all", "All"],
  ["compute", "Compute"],
  ["memory", "Memory"],
  ["network", "Network"],
];

/* Each leaf node's weight in its section's time: the number of its calls on
   the critical path (its Scale repeats times the copies it stands for, times
   any overlap factor above it), 0 off the path, so the leaves' `ms` times
   their weights add up to the section's time. `nodes` is the Analyzer's
   pre-order list with depths. */
export function leafWeights(nodes) {
  const weights = new Map();
  const children = nodes.map(() => []);
  const stack = [];
  nodes.forEach((node, index) => {
    while (stack.length && nodes[stack.at(-1)].depth >= node.depth) stack.pop();
    if (stack.length) children[stack.at(-1)].push(index);
    stack.push(index);
  });
  const visit = (index, multiplier) => {
    const node = nodes[index];
    if (node.kind === "leaf") {
      if (node.ms > 0) weights.set(index, (multiplier * node.total_ms) / node.ms);
      return;
    }
    const kids = children[index];
    if (node.kind === "max" || node.kind === "parallel") {
      // Only the slowest child is on the path; one copy of it, scaled to
      // this node's time (max(children) / overlap).
      const slowest = kids.reduce(
        (best, kid) =>
          best == null || nodes[kid].total_ms > nodes[best].total_ms ? kid : best,
        null,
      );
      if (slowest == null || !(nodes[slowest].ms > 0)) return;
      visit(slowest, (multiplier * node.ms) / nodes[slowest].ms);
      return;
    }
    for (const kid of kids) visit(kid, multiplier * (nodes[kid].copies ?? 1));
  };
  if (nodes.length) visit(0, 1);
  return weights;
}

/* One row per call site (slot name), largest gap first: predicted ms, limit
   ms, their kernel kind, and the bound of the call that takes most of the
   time; and per answer section (`blocks`: section, layer, predicted and
   limit ms). `sections` is the answer's case sections; `tree` the member's
   tree (slot names and kinds). Null when the answer has no limits. Several
   sections are layer-wise blocks, each one block's time: like Live predict,
   list them, do not add them up; each row then is one block's call site and
   names its block (`block`, an index into `blocks`). */
export function gapRows(sections, tree, { reference, batch }) {
  if (!sections?.length || sections.some((section) => !section.limits)) return null;
  const slotsBySection = new Map(tree.sections.map((s) => [s.section, s.slots]));
  const rows = new Map();
  const blocks = [];
  const listed = sections.length > 1;
  for (const section of sections) {
    const slots = slotsBySection.get(section.section);
    const mode = section.limits[batch];
    if (!slots || !mode) return null;
    const time = { section: section.section, layer: section.layer, ms: 0, limitMs: 0 };
    blocks.push(time);
    for (const [index, weight] of leafWeights(section.nodes)) {
      const slot = section.nodes[index].slot;
      const ms = section.limits.ms[slot] * weight;
      const limitMs = mode[reference][slot] * weight;
      time.ms += ms;
      time.limitMs += limitMs;
      const name = slots[slot].name;
      const block = listed ? blocks.length - 1 : null;
      const key = `${block}:${name}`;
      const row = rows.get(key) ?? {
        name,
        block,
        kind: slots[slot].kernel,
        ms: 0,
        limitMs: 0,
        bound: null,
        boundMs: 0,
      };
      row.ms += ms;
      row.limitMs += limitMs;
      if (ms > row.boundMs) {
        row.bound = mode.bound[slot];
        row.boundMs = ms;
      }
      rows.set(key, row);
    }
  }
  const list = [...rows.values()]
    .filter((row) => row.ms > 0)
    .map(({ boundMs, ...row }) => ({
      ...row,
      gapMs: row.ms - row.limitMs,
      times: row.limitMs > 0 ? row.ms / row.limitMs : null,
    }))
    .sort((a, b) => b.gapMs - a.gapMs);
  return { rows: list, blocks };
}

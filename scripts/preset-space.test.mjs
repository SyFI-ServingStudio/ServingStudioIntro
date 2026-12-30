import assert from "node:assert/strict";
import { test } from "node:test";
import {
  compile,
  offeredGpus,
  presetMembers,
} from "../src/pages/models/presetSpace.js";

const run = (text, env = {}) => compile(text)(env);

test("expressions read as Python reads them", () => {
  assert.equal(run("2 + 3 * 4"), 14);
  assert.equal(run("-2 ** 2"), -4);
  assert.equal(run("7 // 2"), 3);
  assert.equal(run("-7 // 2"), -4);
  assert.equal(run("-7 % 3"), 2);
  assert.equal(run("7 / 2"), 3.5);
  assert.equal(run("1 < x <= 3", { x: 3 }), true);
  assert.equal(run("1 < x <= 3", { x: 4 }), false);
  assert.equal(run("x == 'deepinfer'", { x: "deepinfer" }), true);
  assert.equal(run('"a" != x', { x: "a" }), false);
  assert.equal(run("not (a == 4 and b == 2)", { a: 4, b: 2 }), false);
  assert.equal(run("a or b", { a: 0, b: 5 }), 5);
  assert.equal(run("a and b", { a: 0, b: 5 }), 0);
  assert.equal(run("32 if e == 'x' else 0", { e: "x" }), 32);
  assert.equal(run("32 if e == 'x' else 0", { e: "y" }), 0);
  assert.equal(run("min(a, 3) + max(1, 2) + abs(-1)", { a: 5 }), 6);
  assert.equal(run("flag == True", { flag: true }), true);
  assert.equal(run("flag == 1", { flag: true }), true);
  assert.equal(run("v == None", { v: null }), true);
  assert.throws(() => run("missing > 1"), /missing is not defined/);
  assert.throws(() => compile("a +"), /unexpected end/);
  assert.throws(() => compile("open('x')"), /no function open/);
});

test("a preset's members are its axes' product the constraints keep", () => {
  const preset = {
    axes: [
      { name: "prefill_tp", values: [1, 2, 4, 8] },
      { name: "prefill_replicas", values: [1, 2, 4] },
    ],
    derived: {},
    constraints: ["prefill_tp * prefill_replicas <= 8"],
  };
  const members = presetMembers(preset).map((m) => m.params);
  assert.equal(members.length, 9);
  assert.deepEqual(members[0], { prefill_tp: 1, prefill_replicas: 1 });
  assert.ok(!members.some((p) => p.prefill_tp * p.prefill_replicas > 8));
  // Computed once per preset object.
  assert.equal(presetMembers(preset), presetMembers(preset));
});

test("a compound axis binds its row's fields, and derived names come first", () => {
  const preset = {
    axes: [
      {
        name: "layout",
        values: ["ep4", "ep8"],
        rows: { ep4: { ep_size: 4 }, ep8: { ep_size: 8 } },
      },
      { name: "max_model_len", values: [131072, 1048576] },
      { name: "engine", values: ["vllm", "deepinfer"] },
    ],
    derived: { long: "max_model_len > 262144", deepinfer: "engine == 'deepinfer'" },
    constraints: ["ep_size == 8 or not long", "not deepinfer or ep_size == 8"],
  };
  assert.deepEqual(
    presetMembers(preset).map((m) => m.params),
    [
      { layout: "ep4", max_model_len: 131072, engine: "vllm" },
      { layout: "ep8", max_model_len: 131072, engine: "vllm" },
      { layout: "ep8", max_model_len: 131072, engine: "deepinfer" },
      { layout: "ep8", max_model_len: 1048576, engine: "vllm" },
      { layout: "ep8", max_model_len: 1048576, engine: "deepinfer" },
    ],
  );
});

test("a preset with no axes has one member", () => {
  assert.deepEqual(presetMembers({ axes: [] }), [{ params: {} }]);
});

test("a preset offers its GPU axis's values, or its one GPU", () => {
  const preset = {
    gpu: "NVIDIA B200",
    axes: [
      { name: "gpu", values: ["NVIDIA B200", "NVIDIA H200"] },
      { name: "layout", values: ["wide", "narrow"] },
    ],
    constraints: ['gpu == "NVIDIA B200" or layout == "wide"'],
  };
  assert.deepEqual(offeredGpus(preset), ["NVIDIA B200", "NVIDIA H200"]);
  assert.deepEqual(
    presetMembers(preset).map((m) => Object.values(m.params)),
    [
      ["NVIDIA B200", "wide"],
      ["NVIDIA B200", "narrow"],
      ["NVIDIA H200", "wide"],
    ],
  );
  assert.deepEqual(offeredGpus({ gpu: "NVIDIA H200", axes: [] }), ["NVIDIA H200"]);
  // A sim preset has a GPU per pool.
  assert.deepEqual(offeredGpus({ axes: [] }, "NVIDIA H200"), ["NVIDIA H200"]);
});

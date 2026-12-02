import assert from "node:assert/strict";
import { test } from "node:test";
import { gapRows, leafWeights } from "../src/pages/models/kernelGap.js";

/* total (sum)
     scale ×4 (layer)
       sum
         max (ranks): two copies of a rank sum, the slower one shown
           sum ×2 copies  -> leaf a (slot 0), leaf comm (slot 1)
           sum            -> leaf b (slot 2)          (faster rank, off the path)
         leaf c (slot 3) shown once for 3 copies under a sum
     leaf head (slot 4)
     leaf idle (slot 5, did not run) */
const nodes = [
  { node: 0, depth: 0, kind: "sum", ms: 31, total_ms: 31 },
  { node: 1, depth: 1, kind: "scale", ms: 7.5, total_ms: 30 },
  { node: 2, depth: 2, kind: "sum", ms: 7.5, total_ms: 30 },
  { node: 3, depth: 3, kind: "max", ms: 3, total_ms: 12 },
  { node: 4, depth: 4, kind: "sum", ms: 3, total_ms: 12, copies: 2 },
  { node: 5, depth: 5, kind: "leaf", slot: 0, ms: 2, total_ms: 8 },
  { node: 6, depth: 5, kind: "leaf", slot: 1, ms: 1, total_ms: 4 },
  { node: 7, depth: 4, kind: "sum", ms: 1, total_ms: 4 },
  { node: 8, depth: 5, kind: "leaf", slot: 2, ms: 1, total_ms: 4 },
  { node: 9, depth: 3, kind: "leaf", slot: 3, ms: 1.5, total_ms: 6, copies: 3 },
  { node: 10, depth: 1, kind: "leaf", slot: 4, ms: 1, total_ms: 1 },
  { node: 11, depth: 1, kind: "leaf", slot: 5, ms: 0, total_ms: 0 },
];

test("weights follow the critical path: scale repeats, copies under a sum, slowest under a max", () => {
  const weights = leafWeights(nodes);
  assert.deepEqual(Object.fromEntries(weights), { 5: 4, 6: 4, 9: 12, 10: 1 });
  let total = 0;
  for (const [index, weight] of weights) total += nodes[index].ms * weight;
  assert.equal(total, nodes[0].total_ms);
});

test("a max with overlap scales its slowest child to the node's time", () => {
  // scale ×2 over a parallel of two streams that overlap by 1.6:
  // max(4, 2) / 1.6 = 2.5 ms per layer.
  const overlapped = [
    { node: 0, depth: 0, kind: "scale", ms: 2.5, total_ms: 5 },
    { node: 1, depth: 1, kind: "parallel", ms: 2.5, total_ms: 5, overlap: 1.6 },
    { node: 2, depth: 2, kind: "sum", ms: 4, total_ms: 8 },
    { node: 3, depth: 3, kind: "leaf", slot: 0, ms: 3, total_ms: 6 },
    { node: 4, depth: 3, kind: "leaf", slot: 1, ms: 1, total_ms: 2 },
    { node: 5, depth: 2, kind: "leaf", slot: 2, ms: 2, total_ms: 4 },
  ];
  const weights = leafWeights(overlapped);
  assert.deepEqual(Object.fromEntries(weights), { 3: 1.25, 4: 1.25 });
  let total = 0;
  for (const [index, weight] of weights) total += overlapped[index].ms * weight;
  assert.equal(total, overlapped[0].total_ms);
});

const limits = {
  ms: [2, 1, 1, 1.5, 1, 0],
  locked: {
    bound: ["compute", "network", "memory", "memory", "memory", "memory"],
    sustained_ms: [1.5, 0.5, 0.5, 1, 0.5, 0],
    burst_ms: [1, 0.5, 0.5, 1, 0.5, 0],
    hardware_ms: [0.5, 0.25, 0.25, 0.5, 0.25, 0],
  },
};
const tree = {
  sections: [
    {
      section: "iter",
      slots: ["a", "comm", "b", "c", "head", "idle"].map((name, i) => ({
        name: `m.${name}`,
        kernel: i === 1 ? "all_reduce" : "single_gemm",
      })),
    },
  ],
};

test("rows sum each call site's predicted and limit time, largest gap first", () => {
  const gaps = gapRows([{ section: "iter", layer: -1, nodes, limits }], tree, {
    reference: "hardware_ms",
    batch: "locked",
  });
  assert.deepEqual(gaps.blocks, [
    {
      section: "iter",
      layer: -1,
      ms: 31,
      limitMs: 0.5 * 4 + 0.25 * 4 + 0.5 * 12 + 0.25,
    },
  ]);
  assert.ok(gaps.rows.every((row) => row.block === null));
  assert.deepEqual(
    gaps.rows.map((row) => [row.name, row.ms, row.limitMs, row.gapMs, row.bound]),
    [
      ["m.c", 18, 6, 12, "memory"],
      ["m.a", 8, 2, 6, "compute"],
      ["m.comm", 4, 1, 3, "network"],
      ["m.head", 1, 0.25, 0.75, "memory"],
    ],
  );
  assert.equal(gaps.rows[0].times, 3);
});

test("an answer without limits gives no rows", () => {
  assert.equal(
    gapRows([{ section: "iter", nodes }], tree, {
      reference: "hardware_ms",
      batch: "locked",
    }),
    null,
  );
});

test("layer-wise blocks are listed apart, not added up", () => {
  const ffnTree = { sections: [{ ...tree.sections[0], section: "ffn" }] };
  const gaps = gapRows(
    [
      { section: "ffn", layer: 3, nodes, limits },
      { section: "ffn", layer: 61, nodes, limits },
    ],
    ffnTree,
    { reference: "hardware_ms", batch: "locked" },
  );
  assert.deepEqual(
    gaps.blocks.map((block) => [block.section, block.layer, block.ms]),
    [
      ["ffn", 3, 31],
      ["ffn", 61, 31],
    ],
  );
  // One row per block and call site; the same slot in two blocks stays two rows.
  assert.equal(gaps.rows.length, 8);
  assert.deepEqual(
    gaps.rows.filter((row) => row.name === "m.c").map((row) => [row.block, row.ms]),
    [
      [0, 18],
      [1, 18],
    ],
  );
});

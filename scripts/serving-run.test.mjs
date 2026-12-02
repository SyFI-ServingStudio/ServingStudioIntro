import assert from "node:assert/strict";
import { test } from "node:test";
import {
  archOfSim,
  deploymentQuery,
  modelsQueryFromSimulate,
  prefixSimParams,
  runQuery,
  simParams,
  simsForArch,
} from "../src/pages/models/servingRun.js";

// Pools as /simulations/presets gives them: barebone and PD run one arch
// preset, a pipeline preset names its pool `stage`.
const pool = (arch_preset, worker) => ({
  arch_preset,
  arch: "x",
  gpu: "NVIDIA H200",
  worker,
});
const sims = [
  {
    id: "Llama-3.1-8B/llama3_dense_tp_barebone",
    pools: { main: pool("Llama-3.1-8B/llama3_dense_tp", "barebone") },
  },
  {
    id: "Llama-3.1-8B/llama3_dense_tp_pd",
    pools: {
      prefill: pool("Llama-3.1-8B/llama3_dense_tp", "barebone"),
      decode: pool("Llama-3.1-8B/llama3_dense_tp", "barebone"),
    },
  },
  {
    id: "GLM/glm_pp_chunked",
    pools: { stage: pool("GLM/glm_pp", "chunked_prefill") },
  },
];

test("a deployment's serving setups are the sim presets whose pools run it", () => {
  assert.deepEqual(
    simsForArch(sims, "Llama-3.1-8B/llama3_dense_tp").map((sim) => sim.id),
    ["Llama-3.1-8B/llama3_dense_tp_barebone", "Llama-3.1-8B/llama3_dense_tp_pd"],
  );
  assert.deepEqual(
    simsForArch(sims, "GLM/glm_pp").map((sim) => sim.id),
    ["GLM/glm_pp_chunked"],
  );
  // An attention-FFN split side, say, runs in no serving setup.
  assert.deepEqual(simsForArch(sims, "GLM/glm_afd_attention"), []);
  assert.equal(archOfSim(sims[1]), "Llama-3.1-8B/llama3_dense_tp");
});

test("the serving run's keys never meet the deployment's", () => {
  const query = {
    preset: "Llama-3.1-8B/llama3_dense_tp",
    tp_size: "2",
    view: "run",
    sim: "Llama-3.1-8B/llama3_dense_tp_pd",
    "sim.tp_size": "1",
    "sim.replicas": "2",
    run: "abc",
  };
  assert.deepEqual(simParams(query), { tp_size: "1", replicas: "2" });
  assert.deepEqual(prefixSimParams({ replicas: 2 }), { "sim.replicas": 2 });
  assert.deepEqual(deploymentQuery(query), {
    preset: "Llama-3.1-8B/llama3_dense_tp",
    tp_size: "2",
  });
  assert.deepEqual(runQuery(query), {
    view: "run",
    sim: "Llama-3.1-8B/llama3_dense_tp_pd",
    "sim.tp_size": "1",
    "sim.replicas": "2",
    run: "abc",
  });
});

test("an old simulate.html link becomes the same serving run on Models", () => {
  assert.equal(
    modelsQueryFromSimulate(
      "?preset=Llama-3.1-8B%2Fllama3_dense_tp_pd&replicas=2&tp_size=1&run=abc",
    ),
    "view=run&sim=Llama-3.1-8B%2Fllama3_dense_tp_pd&sim.replicas=2&sim.tp_size=1&run=abc",
  );
  // A run alone still opens it: the page reads the run's setup.
  assert.equal(modelsQueryFromSimulate("?run=abc"), "view=run&run=abc");
  assert.equal(modelsQueryFromSimulate(""), "view=run");
});

test("simulate.html is a redirect to Models, not a page", async () => {
  const { readFileSync } = await import("node:fs");
  const { PAGES } = await import("../src/sitePages.js");
  const html = readFileSync(new URL("../simulate.html", import.meta.url), "utf8");
  assert.match(
    html,
    /import \{ modelsQueryFromSimulate \} from "\/src\/pages\/models\/servingRun\.js"/,
  );
  assert.match(
    html,
    /location\.replace\(\s*`models\.html\?\$\{modelsQueryFromSimulate\(location\.search\)\}\$\{location\.hash\}`/,
  );
  assert.equal(
    PAGES.find((page) => page.file === "simulate.html"),
    undefined,
  );
});

import test from "node:test";
import assert from "node:assert/strict";
import { mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  fetchCatalogs,
  readSkills,
  renderCatalogPage,
  renderRobotsText,
} from "./agent-content.mjs";
import { injectStaticContent, removeInjected } from "./static-markup.mjs";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const origin = "https://example.org";
const links = {
  origin,
  api: `${origin}/api/public/v1`,
  apiPath: "/api/public/v1",
  page: (id, params = {}) => {
    const query = new URLSearchParams(params).toString();
    return `${origin}/${id}.html${query ? `?${query}` : ""}`;
  },
  skill: (name) => `${origin}/skills/${name}.md`,
  file: (fileName) => `${origin}/${fileName}`,
  footer: (fileName) => `\n---\n\nThis page as Markdown: ${origin}/${fileName}.\n`,
};

/* A stand-in Sim checkout: public_api/skills with two skills and a directory
   that holds no SKILL.md, which is not a skill. */
const SKILL_TEXT = (name) =>
  `---\nname: ${name}\ndescription: >-\n  Do ${name} things through\n  the API.\n---\n\n# ${name}\n`;
function fakeSim({ skills = ["skill-b", "skill-a"] } = {}) {
  const simDir = mkdtempSync(path.join(tmpdir(), "agent-content-sim-"));
  const directory = path.join(simDir, "public_api", "skills");
  mkdirSync(path.join(directory, "not-a-skill"), { recursive: true });
  for (const name of skills) {
    mkdirSync(path.join(directory, name));
    writeFileSync(path.join(directory, name, "SKILL.md"), SKILL_TEXT(name));
  }
  return simDir;
}

// The smallest answers of each catalog route the renderers read.
const catalogs = {
  health: { status: "ok", sim_commit: "abc123" },
  models: {
    checkpoints: [
      {
        checkpoint: "meta-llama/Llama-3.1-8B",
        name: "Llama 3.1 8B",
        family: "Llama",
        presets: [
          {
            id: "Llama-3.1-8B/llama3_dense_tp",
            arch: "llama3_dense_tp",
            arch_name: "TP",
            gpu: "NVIDIA H200",
            axes: [{ name: "tp_size", values: [1, 2, 4] }],
            derived: {},
            constraints: ["tp_size <= 2"],
            configurations: 2,
            predictable: 1,
            default: { tp_size: 1 },
          },
        ],
      },
    ],
  },
  kernels: {
    categories: ["GEMM", "Communication"],
    gpus: [{ name: "NVIDIA H200" }],
    snapshot: { last_measured_at: "2026-11-06T17:17:20+00:00" },
    kernels: [
      {
        kind: "all_reduce",
        documented: true,
        title: "All-reduce",
        summary: "Sum one buffer across the GPUs of a tensor-parallel group.",
        category: "Communication",
        subcategory: null,
        backends: ["nccl"],
        precisions: [],
        coverage: [
          { gpu: "NVIDIA H200", backend: "nccl", precision: null, rows: 57 },
        ],
        rows: 57,
      },
    ],
  },
  simulationPresets: {
    limits: { max_running: 2, max_queued: 32, max_requests: 2000, timeout_s: 600 },
    presets: [
      {
        id: "Llama-3.1-8B/llama3_dense_tp_barebone",
        checkpoint: "meta-llama/Llama-3.1-8B",
        deployment: "unified",
        pools: {
          main: {
            arch_preset: "Llama-3.1-8B/llama3_dense_tp",
            arch: "llama3_dense_tp",
            gpu: "NVIDIA H200",
            worker: "barebone",
          },
        },
        axes: [{ name: "replicas", values: [1, 2] }],
        derived: {},
        constraints: [],
        captures: [
          {
            name: "c32_long",
            facts: { requests: 64, prompt_tokens: 1856.4, output_tokens: 192 },
          },
        ],
        configurations: 2,
        default: { replicas: 1 },
      },
    ],
  },
  workloads: {
    routing: "An MoE member routes as its capture does.",
    sources: {
      capture: { summary: "A recorded trace." },
      generated: {
        summary: "A trace `tracegen` draws.",
        generators: [
          {
            name: "synthetic",
            about: "Draw a session workload",
            arguments: [
              {
                name: "seed",
                default: "0",
                choices: [],
                help: "Seed for every draw",
              },
            ],
          },
        ],
      },
      upload: {
        summary: "A CSV you send.",
        max_bytes: 1048576,
        keep_s: 86400,
        formats: [
          { name: "text-generation-independent", columns: ["id"], tags: ["slo"] },
        ],
        tags: [{ name: "slo", columns: ["ttft_slo_ms"] }],
      },
    },
  },
};

/* The per-kind and per-tree answers (agent-detail-pages.mjs), and a
   prerender that renders nothing: the plugin tests need no API or App. */
const details = {
  kernels: new Map([
    [
      "all_reduce",
      {
        title: "All-reduce",
        summary: "Sum one buffer across the GPUs of a tensor-parallel group.",
        category: "Communication",
        method: "Timed with NCCL.",
        args: [
          {
            name: "num_gpus",
            type: "number",
            unit: "GPUs",
            doc: "GPUs in the group.",
          },
        ],
        backends: {
          nccl: { summary: "NCCL all-reduce.", supports: { compute: [] } },
        },
        reference: null,
      },
    ],
  ]),
  trees: new Map([
    [
      "Llama-3.1-8B/llama3_dense_tp",
      {
        params: { tp_size: 1 },
        gpus_per_replica: 1,
        predict: { selector: "iter", groups: 1, max_model_len: 131072 },
        error: null,
        missing: {},
        sections: [
          {
            section: "iter",
            slots: [
              {
                name: "unified.attn_block.qkv_proj",
                kernel: "single_gemm",
                backends: ["torch"],
              },
            ],
          },
        ],
      },
    ],
  ]),
};
const stubs = { fetchDetails: async () => details, prerender: async () => ({}) };

const page = (id) => ({
  id,
  title: id,
  description: `The ${id} page.`,
  skills: ["servingstudio-timing-predict", "servingstudio-simulate"],
  render: () => "",
});

test("only the catalog pages get static text; without catalogs it says why", async () => {
  const module = await import("./agent-content.mjs");
  const plugin = module.agentContent({
    origin,
    ...stubs,
    pages: [
      { id: "models", name: "Models", file: "models.html" },
      { id: "kernels", name: "Kernels", file: "kernels.html" },
    ],
  });
  plugin.configResolved({ base: "/", root });
  const html = '<html><head></head><body><div id="root"></div></body></html>';
  const render = (file) =>
    plugin.transformIndexHtml.handler(html, { filename: path.join(root, file) });

  // Without catalogs the page says why its lists are missing.
  assert.match(render("models.html"), /without the API&#x27;s catalogs/);
  assert.equal(render("index.html"), html);
});

test("renderCatalogPage writes a page and names every skill it links", () => {
  const models = renderCatalogPage(
    { ...page("models"), render: (data) => data.models.checkpoints[0].name },
    catalogs,
    links,
  );
  assert.match(models, /^# models \| ServingStudio\n/);
  assert.match(models, /Sim commit `abc123`/);
  assert.match(models, /Llama 3\.1 8B/);
  assert.match(
    models,
    /through the \[servingstudio-timing-predict\]\(https:\/\/example\.org\/skills\/servingstudio-timing-predict\.md\) and \[servingstudio-simulate\]\(https:\/\/example\.org\/skills\/servingstudio-simulate\.md\) skills\./,
  );

  const missing = renderCatalogPage(page("models"), null, links);
  assert.match(missing, /ALLOW_NO_API_CATALOG=1/);
});

test("the real page bodies name every entry", async () => {
  const module = await import("./agent-content.mjs");
  const plugin = module.agentContent({
    origin,
    ...stubs,
    pages: [
      { id: "models", name: "Models", file: "models.html" },
      { id: "kernels", name: "Kernels", file: "kernels.html" },
    ],
    fetchCatalogs: async () => catalogs,
    simDir: fakeSim(),
    log: { log() {}, warn() {} },
  });
  plugin.configResolved({ base: "/", root });
  await plugin.buildStart();
  const emitted = {};
  plugin.generateBundle.call({
    emitFile: ({ fileName, source }) => (emitted[fileName] = source),
  });

  assert.match(
    emitted["models.md"],
    /- \[TP\]\(https:\/\/example\.org\/models\.html\?preset=Llama-3\.1-8B%2Fllama3_dense_tp\): `Llama-3\.1-8B\/llama3_dense_tp`; NVIDIA H200; sweeps `tp_size` 1, 2, 4; kept where `tp_size <= 2`; 1 of 2 configurations can be timed/,
  );
  assert.match(
    emitted["kernels.md"],
    /measured on NVIDIA H200, last measured 2026-11-06/,
  );
  assert.match(
    emitted["kernels.md"],
    /## Communication\n\n- \[All-reduce\]\(https:\/\/example\.org\/kernels\.html\?kind=all_reduce\) \(`all_reduce`\): Sum one buffer .*backends: `nccl`; GPUs: NVIDIA H200; 57 measured rows\./,
  );
  assert.doesNotMatch(emitted["kernels.md"], /## GEMM/);
  // The serving runs, once simulate.md, are the Models page's second part.
  assert.equal(emitted["simulate.md"], undefined);
  assert.match(emitted["models.md"], /\n## Serving runs\n\n.*`POST \/api\/public\/v1\/simulate`/);
  assert.match(
    emitted["models.md"],
    /- \[`Llama-3\.1-8B\/llama3_dense_tp_barebone`\]\(https:\/\/example\.org\/models\.html\?preset=Llama-3\.1-8B%2Fllama3_dense_tp&view=run&sim=Llama-3\.1-8B%2Fllama3_dense_tp_barebone\): unified deployment; /,
  );
  assert.match(
    emitted["models.md"],
    /main: \[TP\]\(https:\/\/example\.org\/models\/Llama-3\.1-8B\/llama3_dense_tp\.md\) on NVIDIA H200, worker `barebone`; sweeps `replicas` 1, 2; 2 configurations; captures: `c32_long` \(64 requests, mean 1,856 prompt and 192 output tokens\)/,
  );
  assert.match(
    emitted["models.md"],
    /- `seed` \(default `0`\): Seed for every draw/,
  );
  assert.match(emitted["llms.txt"], /^# ServingStudio\n\n> /);
  assert.match(
    emitted["llms.txt"],
    /\[Models\]\(https:\/\/example\.org\/models\.md\)/,
  );
  assert.match(emitted["llms.txt"], /api\/public\/v1\/openapi\.json/);
  assert.equal(String(emitted["skills/skill-a.md"]), SKILL_TEXT("skill-a"));
  assert.equal(emitted["skills/not-a-skill.md"], undefined);
  assert.match(
    emitted["llms.txt"],
    /- \[skill-a\]\(https:\/\/example\.org\/skills\/skill-a\.md\): Do skill-a things through the API\.\n- \[skill-b\]/,
  );
  // One page per documented kind and per deployment, linked from the lists.
  assert.match(
    emitted["kernels.md"],
    /Details: \[Markdown\]\(https:\/\/example\.org\/kernels\/all_reduce\.md\)/,
  );
  assert.match(
    emitted["kernels/all_reduce.md"],
    /^# All-reduce \(`all_reduce`\) \| ServingStudio Kernel Library\n/,
  );
  assert.match(
    emitted["kernels/all_reduce.md"],
    /\| `num_gpus` \| number \| GPUs \| GPUs in the group\. \|/,
  );
  assert.match(
    emitted["kernels/all_reduce.md"],
    /\| NVIDIA H200 \| `nccl` \|  \| 57 \|/,
  );
  assert.match(
    emitted["kernels/all_reduce.md"],
    /https:\/\/example\.org\/api\/public\/v1\/kernels\/all_reduce\/rows/,
  );
  const deployment = emitted["models/Llama-3.1-8B/llama3_dense_tp.md"];
  assert.match(deployment, /^# Llama 3\.1 8B: TP \| ServingStudio Models\n/);
  // The configurations as the API describes them: axes, constraints, counts,
  // and the default one's tree; never a row per configuration.
  assert.match(deployment, /\| `tp_size` \| 1, 2, 4 \|/);
  assert.match(deployment, /- `tp_size <= 2`/);
  assert.match(deployment, /2 configurations, 1 of which can be timed/);
  assert.match(
    deployment,
    /The default configuration, tp_size 1: 1 GPU per replica, case form `iter`, 1 group, max_model_len 131,072, can be timed: yes\./,
  );
  assert.match(
    deployment,
    /https:\/\/example\.org\/api\/public\/v1\/predict\?preset=Llama-3\.1-8B\/llama3_dense_tp&tp_size=1&decode_count=8/,
  );
  assert.match(
    deployment,
    /\| `unified\.attn_block\.qkv_proj` \| \[single_gemm\]\(https:\/\/example\.org\/kernels\/single_gemm\.md\) \| `torch` \|/,
  );
  assert.match(
    deployment,
    /## Serving runs\n\n.*\n\n- \[`Llama-3\.1-8B\/llama3_dense_tp_barebone`\]\(https:\/\/example\.org\/models\.html\?preset=Llama-3\.1-8B%2Fllama3_dense_tp&view=run&sim=Llama-3\.1-8B%2Fllama3_dense_tp_barebone\): unified deployment; main worker `barebone`; 2 configurations/,
  );
  assert.match(deployment, /One batch is also a link: `GET https:\/\/example\.org\/api\/public\/v1\/predict`/);
  assert.match(emitted["llms.txt"], /`GET \/predict` times one batch given in the query string/);
  assert.match(emitted["llms.txt"], /`GET \/attention` sizes one request's KV cache/);
  assert.match(emitted["llms.txt"], /A chat assistant's web browsing often cannot call it/);
  // Ready GET links come first; the kernel kinds are one line, not a list.
  assert.match(
    emitted["llms.txt"],
    /## Start here\n\n.*\n\n- \[Time one batch\]\(https:\/\/example\.org\/api\/public\/v1\/predict\?preset=Llama-3\.1-8B\/llama3_dense_tp&tp_size=1&decode_count=8&average_decode_length=4096\)/,
  );
  assert.match(
    emitted["llms.txt"],
    /- \[Size one request's KV cache\]\(https:\/\/example\.org\/api\/public\/v1\/attention\?preset=Llama-3\.1-8B\/llama3_dense_tp&tp_size=1&tokens=8192\)/,
  );
  assert.ok(
    emitted["llms.txt"].indexOf("## Start here") <
      emitted["llms.txt"].indexOf("## Pages"),
  );
  assert.match(
    emitted["llms.txt"],
    /## Kernel kinds\n\nThe \d+ kernel kinds, each with its own page, are listed on the \[Kernels page\]\(https:\/\/example\.org\/kernels\.md\)\.\n/,
  );
  assert.doesNotMatch(emitted["llms.txt"], /- \[All-reduce \(all_reduce\)\]/);
  assert.match(
    emitted["llms.txt"],
    /## Model deployments\n\n.*\n\n- \[Llama 3\.1 8B: TP\]/,
  );
  // Every page's text opens with the pointer to llms.txt.
  assert.match(
    emitted["models.md"],
    /^> For AI agents: \[llms\.txt\]\(https:\/\/example\.org\/llms\.txt\)/,
  );
  assert.match(emitted["llms.txt"], /introducing-servingstudio\/index\.md\)/);
  assert.ok(emitted["blog/introducing-servingstudio/index.md"]);
  assert.match(
    emitted["robots.txt"],
    /Sitemap: https:\/\/example\.org\/sitemap\.xml/,
  );
});

test("a preset with a gpu axis is listed with every GPU it offers", async () => {
  const { agentContent } = await import("./agent-content.mjs");
  const sweeping = structuredClone(catalogs);
  const axis = { name: "gpu", values: ["NVIDIA H200", "NVIDIA B200"] };
  sweeping.models.checkpoints[0].presets[0].axes.unshift(axis);
  sweeping.simulationPresets.presets[0].axes.unshift(axis);
  const plugin = agentContent({
    origin,
    ...stubs,
    pages: [
      { id: "models", name: "Models", file: "models.html" },
      { id: "kernels", name: "Kernels", file: "kernels.html" },
    ],
    fetchCatalogs: async () => sweeping,
    simDir: fakeSim(),
    log: { log() {}, warn() {} },
  });
  plugin.configResolved({ base: "/", root });
  await plugin.buildStart();
  const emitted = {};
  plugin.generateBundle.call({
    emitFile: ({ fileName, source }) => (emitted[fileName] = source),
  });
  assert.match(emitted["models.md"], /; NVIDIA H200 or NVIDIA B200; sweeps `gpu` /);
  assert.match(
    emitted["models.md"],
    / on NVIDIA H200 or NVIDIA B200, worker `barebone`/,
  );
  assert.match(
    emitted["models/Llama-3.1-8B/llama3_dense_tp.md"],
    /; GPU NVIDIA H200 or NVIDIA B200\. /,
  );
});

test("fetchCatalogs fails on an unreachable route or an empty list", async () => {
  const answers = {
    health: catalogs.health,
    models: catalogs.models,
    kernels: catalogs.kernels,
    "simulations/presets": catalogs.simulationPresets,
    workloads: catalogs.workloads,
  };
  const fetchFrom = (overrides) => async (url) => {
    const route = url.replace("https://api.test/", "");
    if (overrides[route] === "down") throw new TypeError("fetch failed");
    return {
      ok: true,
      status: 200,
      json: async () => overrides[route] ?? answers[route],
    };
  };

  const fetched = await fetchCatalogs("https://api.test", fetchFrom({}));
  assert.equal(fetched.simulationPresets.presets.length, 1);
  await assert.rejects(
    fetchCatalogs("https://api.test", fetchFrom({ kernels: "down" })),
    /https:\/\/api\.test\/kernels: fetch failed/,
  );
  await assert.rejects(
    fetchCatalogs("https://api.test", fetchFrom({ models: { checkpoints: [] } })),
    /models answered an empty list/,
  );
});

test("the plugin stops a build without catalogs unless allowed", async () => {
  const { agentContent } = await import("./agent-content.mjs");
  const unreachable = async () => {
    throw new Error("unreachable");
  };
  const quiet = { log() {}, warn() {} };
  const strict = agentContent({
    origin,
    ...stubs,
    pages: [],
    fetchCatalogs: unreachable,
    simDir: fakeSim(),
    log: quiet,
  });
  strict.configResolved({ base: "/", root });
  await assert.rejects(strict.buildStart(), /ALLOW_NO_API_CATALOG=1/);

  const lenient = agentContent({
    origin,
    ...stubs,
    pages: [],
    fetchCatalogs: unreachable,
    allowMissing: true,
    simDir: fakeSim(),
    log: quiet,
  });
  lenient.configResolved({ base: "/", root });
  await lenient.buildStart();
});

test("injectStaticContent puts the text in #root and hides it from scripted browsers", () => {
  const html = injectStaticContent(
    '<html><head><title>x</title></head><body><div id="root"></div></body></html>',
    { markdown: "# Title\n\n- [Item](https://example.org/)", markdownUrl: "/x.md" },
  );
  assert.match(
    html,
    /<link rel="alternate" type="text\/markdown" href="\/x\.md" \/>/,
  );
  assert.match(
    html,
    /@media \(scripting: enabled\) \{ \.static-page \{ display: none; \} \}/,
  );
  assert.match(
    html,
    /<div id="root"><!-- agent-content --><main class="static-page wrap"><h1>Title<\/h1>\n<ul>\n<li><a href="https:\/\/example\.org\/">Item<\/a><\/li>/,
  );
  // A page reused as a template loses all of it again.
  assert.equal(
    removeInjected(html),
    '<html><head><title>x</title>  \n  </head><body><div id="root"></div></body></html>',
  );
});

test("readSkills finds every skill directory of a Sim checkout", () => {
  const skills = readSkills(fakeSim());
  assert.deepEqual(
    skills.map((skill) => [skill.name, skill.description]),
    [
      ["skill-a", "Do skill-a things through the API."],
      ["skill-b", "Do skill-b things through the API."],
    ],
  );
  assert.throws(() => readSkills(undefined), /SERVINGSTUDIO_SIM_DIR is not set/);
  assert.throws(() => readSkills(root), /has no public_api\/skills directory/);
  assert.throws(
    () => readSkills(fakeSim({ skills: [] })),
    /holds no <name>\/SKILL\.md/,
  );
});

test("the plugin stops a build without skills unless allowed", async () => {
  const { agentContent } = await import("./agent-content.mjs");
  const quiet = { log() {}, warn() {} };
  const options = {
    origin,
    ...stubs,
    pages: [
      { id: "models", name: "Models", file: "models.html" },
      { id: "kernels", name: "Kernels", file: "kernels.html" },
    ],
    fetchCatalogs: async () => catalogs,
    log: quiet,
  };
  const strict = agentContent(options);
  strict.configResolved({ base: "/", root });
  await assert.rejects(
    strict.buildStart(),
    /No agent skills to publish: SERVINGSTUDIO_SIM_DIR is not set.*ALLOW_NO_SKILLS=1/,
  );

  const lenient = agentContent({ ...options, allowMissingSkills: true });
  lenient.configResolved({ base: "/", root });
  await lenient.buildStart();
  const emitted = {};
  lenient.generateBundle.call({
    emitFile: ({ fileName, source }) => (emitted[fileName] = source),
  });
  assert.match(emitted["llms.txt"], /without the skills \(ALLOW_NO_SKILLS=1\)/);
  assert.deepEqual(
    Object.keys(emitted).filter((name) => name.startsWith("skills/")),
    [],
  );
});

test("llms.txt's kernel link reads RMSNorm rows at one hidden size", async () => {
  const { quickStart } = await import("./agent-content.mjs");
  const start = quickStart(
    {
      models: { checkpoints: [] },
      kernels: {
        kernels: [
          { kind: "rms_norm", coverage: [{ gpu: "NVIDIA B200", backend: "flashinfer" }] },
        ],
      },
    },
    "https://example.org/api/public/v1",
  );
  assert.equal(start.deployment, null);
  assert.equal(
    start.rows.url,
    "https://example.org/api/public/v1/kernels/rms_norm/rows?gpu=NVIDIA%20B200&hidden=4096&format=csv",
  );
});

test("robots.txt allows everything and names llms.txt and the sitemap", () => {
  assert.equal(
    renderRobotsText(origin),
    `# Every crawler is welcome. For a plain-text guide to the site, its
# Markdown pages, the public API and the agent skills, read https://example.org/llms.txt
User-agent: *
Allow: /

Sitemap: https://example.org/sitemap.xml
`,
  );
});

test("a deployment's GET /predict link spells one batch in its case form", async () => {
  const { predictUrl } = await import("./agent-detail-pages.mjs");
  const api = "https://example.org/api/public/v1";
  assert.equal(
    predictUrl(api, "Llama-3.1-8B/llama3_dense_tp", {
      params: { tp_size: 2 },
      predict: { selector: "iter", groups: 1, max_model_len: 131072 },
    }),
    `${api}/predict?preset=Llama-3.1-8B/llama3_dense_tp&tp_size=2&decode_count=8&average_decode_length=4096`,
  );
  // A short member decodes at its own length; booleans read as the API spells them.
  assert.equal(
    predictUrl(api, "M/a", {
      params: { enable_expert_parallel: true },
      predict: { selector: "attn", groups: 1, max_model_len: 2048 },
    }),
    `${api}/predict?preset=M/a&enable_expert_parallel=true&decode_count=8&average_decode_length=2048`,
  );
  assert.equal(
    predictUrl(api, "M/s", {
      params: {},
      predict: { selector: "speculative_iter", groups: 1, query_width: 8, max_model_len: 8192 },
    }),
    `${api}/predict?preset=M/s&decode_count=8&average_decode_length=4096&accepted_draft_fraction=0.5`,
  );
  assert.equal(
    predictUrl(api, "M/f", { params: {}, predict: { selector: "ffn", groups: 2 } }),
    `${api}/predict?preset=M/f&tokens_per_group=8,8`,
  );
  assert.equal(predictUrl(api, "M/x", { params: {}, predict: null }), null);
});

test("a deployment's GET /attention link sizes its KV cache at a context length", async () => {
  const { attentionUrl } = await import("./agent-detail-pages.mjs");
  const api = "https://example.org/api/public/v1";
  assert.equal(
    attentionUrl(api, "Llama-3.1-8B/llama3_dense_tp", {
      params: { tp_size: 2 },
      predict: { selector: "iter", groups: 1, max_model_len: 131072 },
    }),
    `${api}/attention?preset=Llama-3.1-8B/llama3_dense_tp&tp_size=2&tokens=8192`,
  );
  assert.equal(
    attentionUrl(api, "M/a", { params: {}, predict: { selector: "speculative_iter", max_model_len: 4096 } }),
    `${api}/attention?preset=M/a&tokens=4096`,
  );
  // An FFN side keeps no KV cache.
  assert.equal(attentionUrl(api, "M/f", { params: {}, predict: { selector: "ffn", groups: 2 } }), null);
});

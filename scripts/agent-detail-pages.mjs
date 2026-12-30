/* One Markdown page per kernel kind (`kernels/<kind>.md`) and per public
   model deployment (`models/<checkpoint>/<arch>.md`), for crawlers and
   agents. The interactive pages show these details from a query string
   (`kernels.html?kind=…`, `models.html?preset=…`), which a static host
   answers with the list page's bytes, so a reader without JavaScript needs
   its own page per detail.

   Everything comes from the public API, read once per build by
   scripts/agent-content.mjs: `/kernels/{kind}` per kind, and per deployment
   the tree of its default configuration, `/models/{checkpoint}/{arch}/tree`.
   /models describes a deployment by its parameters (axes and constraints),
   not configuration by configuration, so a page names the space and shows
   one configuration. Wording is the API's own fields; this file only
   arranges them. */

import {
  axisValue,
  code,
  join,
  plural,
  predictable,
  text,
} from "./markdown-text.mjs";
import { offeredGpus } from "../src/pages/models/presetSpace.js";
import { RUN_VIEW, simsForArch } from "../src/pages/models/servingRun.js";

// Requests in flight at once while reading the per-kind and per-tree routes.
const DETAIL_CONCURRENCY = 6;

/* One route's JSON, or an error naming the URL that failed. */
export async function fetchJson(url, fetchImplementation = fetch) {
  let response;
  try {
    response = await fetchImplementation(url, {
      signal: AbortSignal.timeout(60_000),
    });
  } catch (error) {
    throw new Error(`${url}: ${error.cause?.message ?? error.message}`);
  }
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  return response.json();
}

async function mapWithConcurrency(items, limit, work) {
  const results = new Array(items.length);
  let next = 0;
  const worker = async () => {
    while (next < items.length) {
      const index = next++;
      results[index] = await work(items[index]);
    }
  };
  await Promise.all(Array.from({ length: Math.min(limit, items.length) }, worker));
  return results;
}

/* The URL path of a preset's routes: each part of "<checkpoint>/<arch>". */
const presetPath = (presetId) =>
  presetId.split("/").map(encodeURIComponent).join("/");
const queryString = (params) =>
  new URLSearchParams(
    Object.entries(params).map(([name, value]) => [name, String(value)]),
  ).toString();

/* A `GET /predict` link that times one small batch on `member` (its tree:
   `params` and `predict`): eight decode requests at 4,096 tokens of context
   (less when the member holds less), in the member's case form, every value
   spelled as the route reads it; a speculative member's also assumes half
   its drafts accepted. Null for a case form the route cannot spell
   from a query string. */
export const predictUrl = (apiBase, presetId, member) => {
  const shape = member.predict;
  if (!shape) return null;
  const context = Math.min(4096, shape.max_model_len ?? 4096);
  let fields;
  if (shape.selector === "iter" || shape.selector === "attn")
    fields = { decode_count: 8, average_decode_length: context };
  else if (shape.selector === "speculative_iter")
    // Each request at the full verify width; half the drafts accepted gives
    // the answer's decode TPOT.
    fields = {
      decode_count: 8,
      average_decode_length: Math.max(shape.query_width, context),
      accepted_draft_fraction: 0.5,
    };
  else if (shape.selector === "ffn")
    fields = { tokens_per_group: Array(shape.groups).fill(8).join(",") };
  else return null;
  return `${apiBase}/predict?${queryText({ preset: presetId, ...member.params, ...fields })}`;
};

/* A query string as the API reads it, with `/`, `:` and `,` left readable. */
const queryText = (values) =>
  Object.entries(values)
    .map(
      ([name, value]) =>
        `${encodeURIComponent(name)}=${encodeURIComponent(String(value))
          .replace(/%2F/g, "/")
          .replace(/%3A/g, ":")
          .replace(/%2C/g, ",")}`,
    )
    .join("&");

/* A `GET /attention` link that sizes one request's KV cache on `member` at
   8,192 tokens of context (less when the member holds less). Null for a
   member without a KV cache: an FFN side, or one that does not build. */
export const attentionUrl = (apiBase, presetId, member) => {
  const shape = member.predict;
  if (!shape || shape.selector === "ffn") return null;
  const tokens = Math.min(8192, shape.max_model_len ?? 8192);
  return `${apiBase}/attention?${queryText({ preset: presetId, ...member.params, tokens })}`;
};

export const treeUrl = (apiBase, presetId, params) => {
  const query = queryString(params);
  return `${apiBase}/models/${presetPath(presetId)}/tree${query ? `?${query}` : ""}`;
};

/* Every documented kind's `/kernels/{kind}` and the tree of every
   deployment's `default` configuration. Any failure rejects, naming the URL. */
export async function fetchDetails(apiBase, catalogs, fetchImplementation = fetch) {
  const kinds = catalogs.kernels.kernels.filter((kernel) => kernel.documented);
  const kernelDetails = await mapWithConcurrency(
    kinds,
    DETAIL_CONCURRENCY,
    (kernel) =>
      fetchJson(
        `${apiBase}/kernels/${encodeURIComponent(kernel.kind)}`,
        fetchImplementation,
      ),
  );
  const presets = catalogs.models.checkpoints.flatMap(
    (checkpoint) => checkpoint.presets,
  );
  const trees = await mapWithConcurrency(presets, DETAIL_CONCURRENCY, (preset) =>
    fetchJson(treeUrl(apiBase, preset.id, preset.default), fetchImplementation),
  );
  return {
    kernels: new Map(
      kinds.map((kernel, index) => [kernel.kind, kernelDetails[index]]),
    ),
    trees: new Map(presets.map((preset, index) => [preset.id, trees[index]])),
  };
}

/* ---------- Paths ---------- */

export const kernelPagePath = (kind) => `kernels/${kind}.md`;
export const deploymentPagePath = (presetId) => `models/${presetId}.md`;

// A table cell: one line, no pipes.
const cell = (value) =>
  value == null || value === ""
    ? ""
    : String(value)
        .replace(/\s*\n\s*/g, " ")
        .replace(/\|/g, "\\|");
const table = (header, rows) =>
  [
    `| ${header.join(" | ")} |`,
    `| ${header.map(() => "---").join(" | ")} |`,
    ...rows.map((row) => `| ${row.map(cell).join(" | ")} |`),
  ].join("\n");

/* ---------- Kernel kind ---------- */

export function renderKernelPage({ kernel, detail, links, archNames }) {
  const lines = [
    `# ${text(detail.title ?? kernel.title)} (${code(kernel.kind)}) | ServingStudio Kernel Library`,
    "",
  ];
  if (detail.summary) lines.push(text(detail.summary), "");
  if (detail.description) lines.push(text(detail.description), "");
  lines.push(
    `Category: ${text(detail.category ?? kernel.category)}${kernel.subcategory ? `; group: ${text(kernel.subcategory)}` : ""}. Interactive page: ${links.page("kernels", { kind: kernel.kind })}. All kernel kinds: ${links.file("kernels.md")}.`,
  );
  if (detail.formula?.length)
    lines.push(
      "",
      "## Formula",
      "",
      ...detail.formula.map((line) => `- ${code(line)}`),
    );
  if (detail.method)
    lines.push("", "## How it is measured", "", text(detail.method));
  if (detail.caveats?.length)
    lines.push(
      "",
      "## Caveats",
      "",
      ...detail.caveats.map((line) => `- ${text(line)}`),
    );
  if (detail.args?.length)
    lines.push(
      "",
      "## Arguments",
      "",
      table(
        ["Argument", "Type", "Unit", "Meaning"],
        detail.args.map((argument) => [
          code(argument.name),
          argument.type,
          argument.unit ?? "",
          text(argument.doc ?? ""),
        ]),
      ),
    );
  if (detail.metrics?.length)
    lines.push(
      "",
      "## Metrics",
      "",
      ...detail.metrics.map(
        (metric) =>
          `- ${text(metric.label)} (${code(metric.name)}${metric.unit ? `, ${metric.unit}` : ""})`,
      ),
    );
  const backends = Object.entries(detail.backends ?? {});
  if (backends.length) {
    lines.push("", "## Backends", "");
    for (const [name, backend] of backends) {
      const supports = backend.supports ?? {};
      const requirements = [
        supports.compute?.length
          ? `dtypes ${join(supports.compute.map(code))}`
          : null,
        supports.kv?.length ? `KV dtypes ${join(supports.kv.map(code))}` : null,
        supports.min_compute_capability != null
          ? `compute capability ${supports.min_compute_capability} or newer`
          : null,
        supports.sm_targets?.length
          ? `SM targets ${join(supports.sm_targets.map(code))}`
          : null,
        supports.gpus?.length ? `GPUs ${join(supports.gpus)}` : "any CUDA GPU",
      ].filter(Boolean);
      lines.push(
        `- ${code(name)}: ${backend.summary ? `${text(backend.summary)} ` : ""}${join(requirements)}.${backend.url ? ` Source: ${backend.url}` : ""}`,
      );
    }
  }
  lines.push("", "## Measured rows", "");
  if (kernel.coverage.length)
    lines.push(
      `${plural(kernel.rows ?? 0, "row")} in all.`,
      "",
      table(
        ["GPU", "Backend", "Precision", "Rows"],
        kernel.coverage.map((entry) => [
          entry.gpu,
          code(entry.backend),
          entry.precision ? code(entry.precision) : "",
          entry.rows.toLocaleString("en-US"),
        ]),
      ),
    );
  else lines.push("None measured yet.");
  if (kernel.used_by?.length)
    lines.push(
      "",
      "## Used by these deployments",
      "",
      ...kernel.used_by.map(
        (presetId) =>
          `- [${text(archNames.get(presetId) ?? presetId)}](${links.file(deploymentPagePath(presetId))}) (${code(presetId)})`,
      ),
    );
  lines.push(
    "",
    "## API",
    "",
    `- This kind: ${links.api}/kernels/${kernel.kind}`,
    `- Measured rows: ${links.api}/kernels/${kernel.kind}/rows (filter by any column, such as \`?gpu=NVIDIA%20H200\`; \`format=csv\` for CSV)`,
    `- Configs the public deployments ask of it: ${links.api}/kernels/${kernel.kind}/configs`,
  );
  if (detail.reference?.source)
    lines.push(
      "",
      "## Torch reference",
      "",
      `What the kind computes, as Torch code (\`${detail.reference.path}\` in ServingStudio Sim):`,
      "",
      "```python",
      detail.reference.source.trimEnd(),
      "```",
    );
  return `${lines.join("\n")}\n${links.footer(kernelPagePath(kernel.kind))}`;
}

/* ---------- Model deployment ---------- */

/* What each contract means for a reader (modelData.js CONTRACTS). */
const CONTRACTS = {
  iter_wise: "Whole iteration",
  layer_wise_attn: "Disaggregated attention side",
  layer_wise_ffn: "Disaggregated FFN side",
};

const paramsText = (params) =>
  Object.keys(params).length
    ? Object.entries(params)
        .map(([name, value]) => `${name} ${value}`)
        .join(", ")
    : "(none)";

/* A deployment's configurations as /models describes them: the axes and
   their values, the derived names and constraints that keep a combination,
   how many there are and can be timed, then the default configuration as its
   tree gives it. */
function configurationsText(preset, tree, links) {
  const lines = [];
  const count = `${plural(preset.configurations, "configuration")}, ${preset.predictable ?? "?"} of which can be timed`;
  if (!preset.axes.length) lines.push(`The preset has one configuration (${count}).`);
  else {
    lines.push(
      `The preset sweeps ${join(preset.axes.map((axis) => code(axis.name)))}; a configuration (member) is one value of each${preset.constraints?.length ? " that every constraint below keeps" : ""}: ${count}.`,
      "",
      table(
        ["Parameter", "Values"],
        preset.axes.map((axis) => [
          code(axis.name),
          join(axis.values.map(axisValue)),
        ]),
      ),
    );
    const derived = Object.entries(preset.derived ?? {});
    if (derived.length)
      lines.push(
        "",
        "Derived from them:",
        "",
        ...derived.map(([name, expression]) => `- ${code(name)} = ${code(expression)}`),
      );
    if (preset.constraints?.length)
      lines.push(
        "",
        "Constraints, Python expressions over the parameters, a row's fields and the derived names:",
        "",
        ...preset.constraints.map((expression) => `- ${code(expression)}`),
      );
  }
  if (tree)
    lines.push(
      "",
      `The default configuration, ${paramsText(tree.params)}: ${join(
        [
          tree.gpus_per_replica != null && `${plural(tree.gpus_per_replica, "GPU")} per replica`,
          tree.predict && `case form ${code(tree.predict.selector)}`,
          tree.predict?.groups != null && plural(tree.predict.groups, "group"),
          tree.predict?.max_model_len != null &&
            `max_model_len ${tree.predict.max_model_len.toLocaleString("en-US")}`,
          `can be timed: ${memberStatus(tree)}`,
        ].filter(Boolean),
      )}. Another configuration's GPUs, case form and status are its tree's: ${links.api}/models/${preset.id}/tree with each parameter in the query.`,
    );
  return lines;
}

function memberStatus(member) {
  if (member.error) return `cannot build: ${member.error}`;
  if (member.missing == null) return "not checked yet";
  const missing = Object.entries(member.missing);
  return missing.length
    ? `missing rows: ${missing.map(([kind, count]) => `${kind} ${count}`).join(", ")}`
    : "yes";
}

export function renderDeploymentPage({
  checkpoint,
  preset,
  tree,
  caseFields,
  simulationPresets,
  links,
}) {
  const name = preset.arch_name ?? preset.arch;
  const lines = [
    `# ${text(checkpoint.name)}: ${text(name)} | ServingStudio Models`,
    "",
    `Deployment ${code(preset.id)} of ${text(checkpoint.name)} (${code(checkpoint.checkpoint)}, family ${text(checkpoint.family)}). Arch ${code(preset.arch)}; ${CONTRACTS[preset.contract] ?? preset.contract}; GPU ${offeredGpus(preset).join(" or ")}. Interactive page, with its cost tree and live prediction: ${links.page("models", { preset: preset.id })}. All models: ${links.file("models.md")}.`,
    "",
    "## Configurations",
    "",
    ...configurationsText(preset, tree, links),
  ];

  // The default configuration's tree stands for the deployment.
  const example = tree;
  const selectors = tree?.predict ? [tree.predict.selector] : [];
  lines.push(
    "",
    "## Timing a batch",
    "",
    `\`POST ${links.api}/predict\` with the preset id, one configuration's \`params\` and 1 to 64 \`cases\`. A case is \`{"groups": [...]}\`, one object per group (the configuration's \`predict.groups\`, in its tree), each with the fields of the configuration's case form. The answer gives each case's time per section and per node of its cost tree. The servingstudio-timing-predict skill walks through it: ${links.file("skills/servingstudio-timing-predict.md")}.`,
  );
  if (example)
    lines.push(
      "",
      "```json",
      JSON.stringify({ preset: preset.id, params: example.params, cases: ["…"] }),
      "```",
    );
  const link = example && predictable(example) ? predictUrl(links.api, preset.id, example) : null;
  lines.push(
    "",
    `One batch is also a link: \`GET ${links.api}/predict\` with \`preset\`, each parameter and the case's fields in the query string, each value spelled by its type (int \`64\`, int_list \`1,2\`, int_pair_list \`0:2048,128:64\`); a group's fields describe every group alike. It does not analyze, and its answer adds \`request\`, the POST body it equals.`,
  );
  if (link)
    lines.push(
      "",
      `For example, configuration ${paramsText(example.params)} timing eight decoding requests: ${link}`,
    );
  if (link && example.predict.selector === "speculative_iter")
    lines.push(
      "",
      `Each decoding request verifies the preset's ${example.predict.query_width - 1} drafted tokens. \`accepted_draft_fraction\` (0 to 1, default 0.5) is the average share of them a verify step accepts; each case's \`speculative\` then gives \`tokens_per_step\` (1 + fraction × drafts) and \`decode_tpot_ms\` (the iteration's time over it). It is not \`/simulate\`'s \`accept_rate\`, a per-position conditional chance.`,
    );
  const sizing = example ? attentionUrl(links.api, preset.id, example) : null;
  if (sizing)
    lines.push(
      "",
      "## KV cache at a context length",
      "",
      `\`GET ${links.api}/attention\` with \`preset\`, each parameter and \`tokens\` gives what one request of that context holds in the KV cache, part by part, each size three ways: \`one_copy\` (stored once), \`per_gpu\` (one GPU of the KV partition) and \`partition\` (over it, copies included). Each part also gives its \`precision\` (how its bytes are stored, with a \`label\`) and its \`model\` (\`target\`, \`draft\` or \`target_and_draft\`). Every part counts in the totals, draft parts included; \`overhead.stored_in\` says where the engine keeps a part (\`shared_pool\`, \`own_pool\` or \`preallocated_slots\`), which is engine information, not the model's. For example, configuration ${paramsText(example.params)} at ${Math.min(8192, example.predict.max_model_len ?? 8192).toLocaleString("en-US")} tokens: ${sizing}`,
    );
  for (const selector of selectors) {
    const fields = caseFields?.[selector]?.groups ?? [];
    if (!fields.length) continue;
    lines.push(
      "",
      `Fields of a group for case form ${code(selector)}:`,
      "",
      table(
        ["Field", "Type", "Required", "Meaning"],
        fields.map((field) => [
          code(field.name),
          field.type,
          field.required ? "yes" : "no",
          text(field.description ?? ""),
        ]),
      ),
    );
  }

  if (tree?.sections?.length) {
    lines.push(
      "",
      `## Kernels of configuration ${paramsText(tree.params ?? {})}`,
      "",
      "Each section's leaf slots, in order: the kernel kind each calls and the backends measured for it. Other configurations share the shape but not every size.",
    );
    for (const section of tree.sections) {
      lines.push(
        "",
        `### Section ${code(section.section)}`,
        "",
        table(
          ["Slot", "Kernel", "Backends"],
          section.slots.map((slot) => [
            code(slot.name),
            `[${slot.kernel}](${links.file(kernelPagePath(slot.kernel))})`,
            join((slot.backends ?? []).map(code)),
          ]),
        ),
      );
    }
  }

  const simulations = simsForArch(simulationPresets, preset.id);
  lines.push("", "## Serving runs", "");
  if (simulations.length)
    lines.push(
      `The deployment's Serving run view (${links.page("models", { preset: preset.id, view: RUN_VIEW })}) runs a whole workload through it: \`POST ${links.apiPath}/simulate\` with one of these serving setups as its \`preset\`. The [Models page](${links.file("models.md")}) lists the workloads and upload formats a run takes.`,
      "",
      ...simulations.map(
        (simulation) =>
          `- [${code(simulation.id)}](${links.page("models", { preset: preset.id, view: RUN_VIEW, sim: simulation.id })}): ${simulation.deployment} deployment; ${join(Object.entries(simulation.pools).map(([role, pool]) => `${role} worker ${code(pool.worker)}`))}; ${plural(simulation.configurations, "configuration")}`,
      ),
    );
  else
    lines.push(
      "No serving setup runs this deployment yet, so it has no serving run. `POST /predict` times its iterations.",
    );
  lines.push(
    "",
    "## API",
    "",
    `- This deployment in the model list: ${links.api}/models`,
  );
  if (example)
    lines.push(
      `- The kernels of one configuration: ${treeUrl(links.api, preset.id, example.params)}`,
    );
  return `${lines.join("\n")}\n${links.footer(deploymentPagePath(preset.id))}`;
}

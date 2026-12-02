/* How a deployment's page keeps its two views in one query string, and which
   serving runs a deployment has. Plain functions, read by the page, by the
   old simulate.html link's redirect and by the build's Markdown
   (scripts/agent-detail-pages.mjs).

   models.html?preset=<checkpoint>/<arch>&<axis>=<value>…   Single iteration
     &view=run                       Serving run instead
     &sim=<sim preset id>            the serving setup it runs
     &sim.<axis>=<value>…            that setup's own configuration
     &run=<simulation id>            one run shown

   A sim preset sweeps axes of its own (such as `replicas`), so its values
   carry the `sim.` prefix and never meet the deployment's. */

export const RUN_VIEW = "run";
const PREFIX = "sim.";

/* The sim presets whose pools run the arch preset `archPresetId`. */
export const simsForArch = (simPresets, archPresetId) =>
  simPresets.filter((sim) =>
    Object.values(sim.pools).some((pool) => pool.arch_preset === archPresetId),
  );

/* The arch preset a sim preset's pools run: the deployment page it opens on. */
export const archOfSim = (sim) => Object.values(sim.pools)[0]?.arch_preset ?? null;

/* The serving run's configuration in a query, without its prefix. */
export const simParams = (query) =>
  Object.fromEntries(
    Object.entries(query)
      .filter(([key]) => key.startsWith(PREFIX))
      .map(([key, value]) => [key.slice(PREFIX.length), value]),
  );

/* A serving run's configuration as query keys. */
export const prefixSimParams = (params) =>
  Object.fromEntries(
    Object.entries(params).map(([key, value]) => [`${PREFIX}${key}`, value]),
  );

const isRunKey = (key) =>
  key === "view" || key === "sim" || key === "run" || key.startsWith(PREFIX);

/* The serving run's part of a query (view, setup, its configuration, the run
   shown), kept when the reader changes the deployment's configuration. */
export const runQuery = (query) =>
  Object.fromEntries(Object.entries(query).filter(([key]) => isRunKey(key)));

/* The deployment's part of a query: its preset and axis values. */
export const deploymentQuery = (query) =>
  Object.fromEntries(Object.entries(query).filter(([key]) => !isRunKey(key)));

/* An old simulate.html query as the models.html query that shows the same
   thing: its `preset` (a sim preset) becomes `sim`, each axis value takes the
   `sim.` prefix, and `run` stays. The page then finds the deployment the sim
   preset (or the run) runs. */
export function modelsQueryFromSimulate(search) {
  const query = new URLSearchParams();
  query.set("view", RUN_VIEW);
  for (const [key, value] of new URLSearchParams(search)) {
    if (key === "preset") query.set("sim", value);
    else if (key === "run") query.set("run", value);
    else query.set(`${PREFIX}${key}`, value);
  }
  return query.toString();
}

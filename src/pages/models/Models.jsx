import { useEffect, useState } from "react";
import { pageHref, setQuery, useQuery } from "../../url";
import { loadSimPresets, readSimulation } from "../simulate/simulateData";
import { archOfSim } from "./servingRun";
import { loadModels } from "./modelData";
import { ModelCatalog } from "./ModelCatalog";
import { ModelDetail } from "./ModelDetail";

/* The Models page: the list of checkpoints, or one public preset
   (`?preset=<checkpoint>/<arch>`) with one member picked by its axis values,
   its cost tree and Live predict, or its serving runs (`view=run`; the keys
   are servingRun.js's). */
export default function Models() {
  const query = useQuery();
  const [catalog, setCatalog] = useState(null);
  const [error, setError] = useState(null);
  // The serving setups, for the list's serving-run counts; the list shows
  // without them.
  const [sims, setSims] = useState(null);
  useEffect(() => {
    loadModels().then(setCatalog, setError);
    loadSimPresets().then(
      (answer) => setSims(answer.presets),
      () => {},
    );
  }, []);

  if (error)
    return (
      <p className="wrap blog-loading" role="alert">
        The model list did not load ({error.message}). The model data service may be
        down; reload the page to try again.
      </p>
    );
  if (!catalog)
    return (
      <p className="wrap blog-loading" role="status">
        Loading models…
      </p>
    );
  const { preset: id } = query;
  // An old simulate.html link names only the serving setup or the run.
  if (!id && (query.sim || query.run)) return <FindDeployment query={query} />;
  const checkpoint =
    id && catalog.checkpoints.find((c) => c.presets.some((p) => p.id === id));
  return checkpoint ? (
    <ModelDetail
      key={checkpoint.checkpoint}
      catalog={catalog}
      checkpoint={checkpoint}
      preset={checkpoint.presets.find((p) => p.id === id)}
    />
  ) : (
    <ModelCatalog
      catalog={catalog}
      sims={sims}
      unknownPreset={id && !checkpoint ? id : null}
    />
  );
}

/* A link that names a serving setup (`sim`) or only a run, as an old
   simulate.html link does once redirected: find the deployment the setup's
   pools run (the run's setup, read from the service) and open it there. */
function FindDeployment({ query }) {
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    let live = true;
    const sim = query.sim
      ? Promise.resolve(query.sim)
      : readSimulation(query.run).then((record) => record.preset);
    Promise.all([sim, loadSimPresets()])
      .then(([simId, sims]) => {
        const found = sims.presets.find((p) => p.id === simId);
        if (!live) return;
        if (!found) throw new Error(`no serving setup ${simId}`);
        const preset = archOfSim(found);
        if (!preset) throw new Error(`no deployment runs serving setup ${simId}`);
        setQuery({ preset, ...query, sim: simId });
      })
      .catch(() => live && setFailed(true));
    return () => {
      live = false;
    };
    // Runs once per link.
  }, [query.sim, query.run]);
  if (failed)
    return (
      <p className="wrap blog-loading" role="alert">
        This link names a serving setup or run the service does not have (it keeps a
        run for a day), or one no deployment here runs.{" "}
        <a href={pageHref("models")}>Pick a deployment</a> and
        choose Serving run to start one.
      </p>
    );
  return (
    <p className="wrap blog-loading" role="status">
      Opening the deployment…
    </p>
  );
}

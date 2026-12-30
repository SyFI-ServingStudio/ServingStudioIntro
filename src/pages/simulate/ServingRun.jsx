import { useEffect, useMemo, useState } from "react";
import { openInPage, pageHref, readQuery, setQuery, useQuery } from "../../url";
import {
  archLabel,
  archNames,
  closestMember,
  memberFromQuery,
} from "../models/modelData";
import { isGpuAxis, presetMembers } from "../models/presetSpace";
import {
  deploymentQuery,
  prefixSimParams,
  RUN_VIEW,
  simParams,
  simsForArch,
} from "../models/servingRun";
import { UnmatchedNotice } from "../models/StatusParts";
import { Level } from "../kernels/Level";
import { ToggleTag } from "../kernels/Tag";
import models from "../models/Models.module.css";
import detail from "../kernels/KernelDetail.module.css";
import { RunList } from "./RunList";
import { RunPanel } from "./RunPanel";
import {
  blockedText,
  captureOf,
  carriesAcceptance,
  customGenerator,
  initialWorkload,
  numberProblem,
  parseAcceptance,
  replays,
  routes,
  Setup,
  shapeFields,
  trafficFacts,
} from "./Setup";
import { useStickyTop } from "../../hooks/useStickyTop";
import { useRuns } from "./runs";
import {
  draftTokens,
  loadSimConfiguration,
  loadSimPresets,
  loadWorkloads,
  memberFromConfiguration,
  presetName,
  startSimulation,
} from "./simulateData";
import s from "./Simulate.module.css";

/* A deployment's Serving run view: the serving setups (sim presets) whose
   pools run this deployment, the traffic they serve and how hard it comes,
   run on the service, and the runs this browser started (`run` shows one).
   The query keys are servingRun.js's. */
export function ServingRun({ models, checkpoint, preset }) {
  useQuery();
  const sims = useSimCatalog(models);
  const [workloads, setWorkloads] = useState(null);
  useEffect(() => {
    loadWorkloads().then(setWorkloads, (failure) =>
      setWorkloads({ error: failure }),
    );
  }, []);

  if (sims.error)
    return (
      <p className="wrap blog-loading" role="alert">
        The serving setups did not load ({sims.error.reason ?? sims.error.message}).
        The simulation service may be down; reload the page to try again.
      </p>
    );
  if (!sims.catalog)
    return (
      <p className="wrap blog-loading" role="status">
        Loading serving setups…
      </p>
    );
  const choices = simsForArch([...sims.catalog.presets.values()], preset.id);
  if (!choices.length)
    return (
      <NoServingRun
        catalog={sims.catalog}
        checkpoint={checkpoint}
        preset={preset}
      />
    );
  return (
    <Workbench
      catalog={sims.catalog}
      choices={choices}
      workloads={workloads}
      deployments={
        <Deployments
          catalog={sims.catalog}
          checkpoint={checkpoint}
          preset={preset}
        />
      }
    />
  );
}

/* /simulations/presets, each named as /models names the arch presets its
   pools run, by id. */
export function useSimCatalog(models) {
  const [state, setState] = useState({});
  useEffect(() => {
    loadSimPresets().then(
      (sims) => setState({ catalog: join(sims, models) }),
      (error) => setState({ error }),
    );
  }, [models]);
  return state;
}

function join(sims, models) {
  const names = archNames(models);
  const checkpointName = (key) =>
    models?.checkpoints.find((c) => c.checkpoint === key)?.name ?? key;
  return {
    limits: sims.limits,
    presets: new Map(
      sims.presets.map((p) => [
        p.id,
        {
          ...p,
          name: presetName(p, names),
          checkpointName: checkpointName(p.checkpoint),
        },
      ]),
    ),
  };
}

/* A deployment no serving setup runs: say so plainly, with this model's
   deployments to pick from as the Serving run view lists them (those that
   have a serving run are not faint). */
function NoServingRun({ catalog, checkpoint, preset }) {
  const others = checkpoint.presets.some(
    (p) => p !== preset && simsForArch([...catalog.presets.values()], p.id).length,
  );
  return (
    <div className={`wrap ${s.body}`}>
      <section
        className={`${detail.controls} ${s.group}`}
        aria-labelledby="deployment-title"
      >
        <h2 id="deployment-title">Serving</h2>
        <div className={models.picker}>
          <Deployments catalog={catalog} checkpoint={checkpoint} preset={preset} />
        </div>
        <p className={s.hint} role="status">
          No serving run is published for {archLabel(preset)} yet, so only a single
          iteration can be timed.{" "}
          {others ? (
            "Pick another deployment of this model above."
          ) : (
            <>
              <a
                className={models.kernelLink}
                href={pageHref("models")}
                onClick={(event) => openInPage(event, {})}
              >
                Other models
              </a>{" "}
              have serving runs.
            </>
          )}
        </p>
      </section>
    </div>
  );
}

/* This model's deployments, as the Single iteration view lists them; one
   with no serving setup is faint and says so. Picking one keeps this view. */
function Deployments({ catalog, checkpoint, preset }) {
  const all = [...catalog.presets.values()];
  return (
    <Level label="Deployment" className={models.wrapLevel}>
      {checkpoint.presets.map((p) => {
        const none = !simsForArch(all, p.id).length;
        return (
          <ToggleTag
            key={p.id}
            type="choice"
            value={p.arch}
            pressed={p === preset}
            faint={none}
            title={[p.arch, none && "No serving run published"]
              .filter(Boolean)
              .join("\n")}
            onClick={() => setQuery({ preset: p.id, view: RUN_VIEW })}
          >
            {archLabel(p)}
          </ToggleTag>
        );
      })}
    </Level>
  );
}

/* The setup's configuration a link names. One that names none opens on the
   setup's default, on the GPU picked for the deployment when the setup offers
   it: going from one view to the other does not change the GPU. */
function runMember(preset, url) {
  const params = simParams(url);
  const picked = memberFromQuery(preset, params);
  if (Object.keys(params).length || !preset.axes.some(isGpuAxis)) return picked;
  const names = preset.axes.map((axis) => axis.name);
  const { params: start } = picked.member;
  const member = closestMember(presetMembers(preset), names, start, "gpu", url.gpu);
  return member ? { member } : picked;
}

function Workbench({ catalog, choices, workloads, deployments }) {
  const url = readQuery();
  const preset = choices.find((p) => p.id === url.sim) ?? choices[0];
  const picked = runMember(preset, url);
  const { unmatched } = picked;
  // The picked configuration as the service describes it: GPUs, pools, KV
  // caches and what it cannot run.
  const member = memberFromConfiguration(
    picked.member,
    useConfiguration(preset.id, picked.member.params),
  );
  const [workload, setWorkload] = useWorkload();
  const runs = useRuns(url.run);
  const selected = url.run ?? runs.ids[0] ?? null;
  const [start, setStart] = useState({});
  const aside = useStickyTop();

  // The deployment's own query stays; the serving run's is replaced.
  const show = (sim, params, run) =>
    setQuery({
      ...deploymentQuery(url),
      view: RUN_VIEW,
      sim,
      ...prefixSimParams(params),
      run,
    });
  const pick = (id, params) => {
    const next = catalog.presets.get(id);
    const fitted = params ? memberFromQuery(next, params).member.params : {};
    show(id, fitted, url.run);
  };
  const select = (id) => setQuery({ ...url, run: id });
  const remove = (id) => {
    runs.remove(id);
    if (id === url.run) setQuery({ ...url, run: undefined });
  };

  const request = useMemo(
    () => requestFor(preset, member, workload, workloads, catalog.limits),
    [preset, member, workload, workloads, catalog.limits],
  );

  const run = async () => {
    setStart({ busy: true });
    try {
      const answer = await startSimulation(request.body);
      runs.add(answer.simulation_id, null);
      setStart({});
      show(preset.id, member.params, answer.simulation_id);
    } catch (failure) {
      setStart({ failure: startFailure(failure) });
    }
  };

  return (
    <>
      <div className={`wrap ${s.body}`}>
        {unmatched && <UnmatchedNotice />}
        <div className={s.layout}>
          <Setup
            deployments={deployments}
            limits={catalog.limits}
            choices={choices}
            preset={preset}
            member={member}
            onPick={pick}
            workloads={workloads}
            workload={workload}
            setWorkload={(change) => {
              setStart({});
              setWorkload(change);
            }}
          />
          <aside className={s.aside} ref={aside}>
            <RunPanel
              request={request}
              starting={start.busy}
              startError={start.failure}
              onRun={run}
              id={selected}
              record={selected ? runs.records[selected] : null}
              presets={catalog.presets}
              limits={catalog.limits}
              onStop={runs.own.includes(selected) ? remove : null}
            />
          </aside>
        </div>
      </div>
      <RunList
        ids={runs.ids}
        records={runs.records}
        selected={selected}
        presets={catalog.presets}
        onSelect={select}
        onRemove={remove}
      />
    </>
  );
}

/* Why the service did not start a run, in a reader's words: its own for a
   request it found wrong (400), ours for a deployment it cannot run (409,
   which the setup should have said) and for a busy service (429). */
function startFailure(failure) {
  if (failure.status === 409)
    return "This configuration cannot run this traffic yet. Pick another configuration or recording.";
  if (failure.status === 429)
    return failure.retryAfter
      ? `The service is busy. Try again in ${failure.retryAfter} s.`
      : "The service is busy. Try again shortly.";
  return failure.reason ?? failure.message;
}

/* The workload outlives a change of deployment: a reader who built a trace
   keeps it while comparing deployments. Kept for the visit only. */
let kept = initialWorkload;
function useWorkload() {
  const [workload, setState] = useState(kept);
  const set = (change) =>
    setState((current) => {
      kept = typeof change === "function" ? change(current) : change;
      return kept;
    });
  return [workload, set];
}

/* One configuration of a sim preset, loaded when picked. */
function useConfiguration(presetId, params) {
  const key = JSON.stringify([presetId, params]);
  const [state, setState] = useState({ key: null });
  useEffect(() => {
    let live = true;
    loadSimConfiguration(presetId, params).then(
      (data) => live && setState({ key, data }),
      (error) => live && setState({ key, error }),
    );
    return () => {
      live = false;
    };
    // `key` stands for the preset and the params.
  }, [key]);
  return state.key === key ? state : {};
}

/* POST /simulate's body for the setup, or why there is none yet. Each field
   says what is wrong with its own value as it is typed; this only repeats it
   beside the run button. */
function requestFor(preset, member, workload, workloads, limits) {
  if (member.loading) return { blocked: "Checking this configuration…" };
  const capture = captureOf(preset, workload, member);
  const reason = blockedText(member, capture, replays(workload));
  if (reason)
    return { blocked: `${reason}. Pick another configuration or recording.` };
  const body = { source: workload.source };
  if (workload.source === "capture" || routes(preset)) body.capture = capture?.name;
  if (workload.source === "generated") {
    const c = workload.custom;
    const problem = shapeFields(limits)
      .map(([name, , rule]) => numberProblem(c[name], rule))
      .find(Boolean);
    if (problem) return { blocked: `Requests of your shape: ${problem}` };
    body.generator = customGenerator(c);
  }
  if (workload.source === "upload") {
    if (!workload.upload) return { blocked: "Choose a CSV first." };
    body.upload = workload.upload.workload_id;
  }

  const facts = trafficFacts(preset, member, workload, workloads);
  if (!facts) return { blocked: "Loading what the traffic holds…" };
  if (workload.load === "rate" && facts.rate != null) {
    if (workload.rate != null) {
      const problem = numberProblem(workload.rate);
      if (problem) return { blocked: `Request rate: ${problem}` };
      body.load = { rate: Number(workload.rate) };
    }
  } else {
    const text = workload.concurrency ?? String(facts.requests);
    const problem = numberProblem(text, { whole: true });
    if (problem) return { blocked: `Concurrency: ${problem}` };
    body.load = { concurrency: Number(text) };
  }

  const draft = draftTokens(member);
  if (draft != null && !carriesAcceptance(facts)) {
    const acceptance = parseAcceptance(workload.acceptRate, draft);
    if (acceptance.problem) return { blocked: acceptance.problem };
    body.accept_rate = acceptance.value;
  }
  return { body: { preset: preset.id, params: member.params, workload: body } };
}

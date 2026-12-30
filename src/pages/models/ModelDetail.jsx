import { ArrowLeft, CircleDashed } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { load, loadCatalog, shortGpu } from "../kernels/kernelData";
import { openInPage, pageHref, readQuery, setQuery, useQuery } from "../../url";
import { Level } from "../kernels/Level";
import { Tag, ToggleTag } from "../kernels/Tag";
import {
  archLabel,
  blockedReason,
  CONTRACTS,
  loadTree,
  memberFromQuery,
  memberFromTree,
  shortReference,
} from "./modelData";
import { isGpuAxis, presetMembers } from "./presetSpace";
import { useStickyTop } from "../../hooks/useStickyTop";
import { CostTreeExplorer } from "./CostTreeExplorer";
import { StatusLine, UnmatchedNotice } from "./StatusParts";
import { LivePredict } from "./LivePredict";
import { MemberPicker } from "./MemberPicker";
import { KvLayout } from "../../components/KvCache";
import { SkillInstall } from "../../components/SkillInstall";
import { ServingRun } from "../simulate/ServingRun";
import { RUN_VIEW, runQuery } from "./servingRun";
import detail from "../kernels/KernelDetail.module.css";
import s from "./Models.module.css";

/* The two ways to read a deployment: one iteration's cost tree and a batch
   timed on it, or a whole serving workload run through it (`view=run`). */
const MODES = [
  {
    id: "iteration",
    label: "Single iteration",
    note: "Cost tree, time one batch",
    skill: "servingstudio-timing-predict",
  },
  {
    id: RUN_VIEW,
    label: "Serving run",
    note: "TTFT, TPOT, throughput",
    skill: "servingstudio-simulate",
  },
];

/* One checkpoint: pick one of its public presets and a value per axis of the
   preset, then read that member's cost tree and time a batch on it, or run a
   serving workload through it. */
export function ModelDetail({ catalog, checkpoint, preset }) {
  const query = useQuery();
  const mode = MODES.find((m) => m.id === query.view) ?? MODES[0];
  const title = checkpoint.name ?? checkpoint.checkpoint;
  useEffect(() => {
    document.title = `${title} | Models | ServingStudio`;
  }, [title]);
  const family = checkpoint.family;

  return (
    <div className={detail.page}>
      <header className={`wrap ${detail.header}`}>
        <a
          className={detail.back}
          href={pageHref("models")}
          onClick={(event) => openInPage(event, {})}
        >
          <ArrowLeft size={18} aria-hidden="true" />
          All models
        </a>
        <h1>{title}</h1>
        <p className={detail.identity}>
          <code>{checkpoint.checkpoint}</code>
          {family && <Tag type="family" value={family} />}
          <Tag type="category" value={CONTRACTS[preset.contract]}>
            {CONTRACTS[preset.contract] ?? preset.contract ?? "Does not build"}
          </Tag>
        </p>
        <div className={s.mode}>
          <div className={detail.viewSwitch} role="radiogroup" aria-label="View">
            {MODES.map((m) => (
              <button
                key={m.id}
                type="button"
                role="radio"
                aria-checked={m === mode}
                onClick={() =>
                  setQuery(
                    { ...query, view: m.id === RUN_VIEW ? RUN_VIEW : undefined },
                    { push: true },
                  )
                }
              >
                {m.label}
                <span>{m.note}</span>
              </button>
            ))}
          </div>
          <SkillInstall skill={mode.skill} />
        </div>
      </header>

      {mode.id === RUN_VIEW ? (
        <ServingRun models={catalog} checkpoint={checkpoint} preset={preset} />
      ) : (
        <div className={`wrap ${s.detailBody}`}>
          <Explorer catalog={catalog} checkpoint={checkpoint} preset={preset} />
        </div>
      )}
    </div>
  );
}

function Explorer({ catalog, checkpoint, preset }) {
  const url = readQuery();
  const picked = memberFromQuery(preset, url);
  const { unmatched } = picked;
  // The serving run's keys (servingRun.js) stay while the deployment does.
  const pick = (params, id = preset.id) =>
    setQuery({ preset: id, ...params, ...(id === preset.id ? runQuery(url) : {}) });
  const tree = useTree(preset.id, picked.member);
  // The picked member as its tree describes it: its prediction shape and
  // whether it can be timed.
  const member = memberFromTree(picked.member, tree);
  const kernels = useKernelCatalog();
  // Live predict's time per node of the tree, once it has costed a batch,
  // the Analyzer's kernel ranking of that batch, and whether a newer batch
  // is being timed (its old times are stale).
  const [timed, setTimed] = useState({ times: null, share: null, sections: null });
  const onTimes = useCallback(
    (times, share = null, sections = null) => setTimed({ times, share, sections }),
    [],
  );
  const kinds = useKernelKinds();
  const [pending, setPending] = useState(false);
  // Which view of the costed batch the tree panel shows.
  const [view, setView] = useState("tree");
  // The batch a reader built, kept across members.
  const [batch, setBatch] = useState(null);

  const workload = preset.axes.find((axis) => axis.rows);
  const aside = useStickyTop();

  return (
    <>
      {unmatched && <UnmatchedNotice />}
      <section
        className={`${detail.controls} ${s.picker}`}
        aria-label="Configuration"
      >
        <Level label="Deployment" className={s.wrapLevel}>
          {checkpoint.presets.map((p) => (
            <ToggleTag
              key={p.id}
              type="choice"
              value={p.arch}
              pressed={p === preset}
              title={[p.arch, CONTRACTS[p.contract] ?? p.contract]
                .filter(Boolean)
                .join("\n")}
              onClick={() =>
                pick(memberFromQuery(p, member.params).member.params, p.id)
              }
            >
              {archLabel(p)}
            </ToggleTag>
          ))}
        </Level>
        {/* A preset that serves several GPUs picks one below, as an axis. */}
        {!preset.axes.some(isGpuAxis) && (
          <Level label="GPU">
            <Tag type="gpu" value={shortGpu(preset.gpu)} />
          </Level>
        )}
        {preset.axes.length > 0 && (
          <div className={s.axes}>
            <MemberPicker
              axes={preset.axes}
              members={presetMembers(preset)}
              current={member.params}
              onPick={(params) => pick(params)}
              valueTitle={(axis, value) =>
                axis.rows ? routingTitle(axis.rows[value]) : undefined
              }
            />
          </div>
        )}
        <MemberStatus member={member} workload={workload} />
      </section>

      {tree.data?.kv_cache && (
        <KvLayout
          kv={tree.data.kv_cache}
          partitions={tree.data.predict?.groups}
          maxModelLen={member.predict?.max_model_len}
        />
      )}

      <Legend />

      <CostTreeExplorer
        tree={tree.data}
        error={tree.error}
        kernels={kernels}
        times={timed.times}
        share={timed.share}
        sections={timed.sections}
        kinds={kinds}
        pending={pending}
        view={view}
        onView={setView}
        aside={
          <aside className={s.aside} ref={aside}>
            <LivePredict
              preset={preset}
              member={member}
              tree={tree.data}
              caseFields={catalog.case_fields}
              batch={batch}
              setBatch={setBatch}
              onPick={(params) => pick(params)}
              onTimes={onTimes}
              onPending={setPending}
            />
          </aside>
        }
      />
    </>
  );
}

/* A workload row binds the routing and the capture it reads. */
const routingTitle = (row) =>
  row &&
  Object.entries(row)
    .map(([name, value]) => `${name}: ${shortReference(value)}`)
    .join("\n");

/* Whether Live predict can time the picked member, and the routing its
   workload reads. One that cannot is still shown, with the reason. */
function MemberStatus({ member, workload }) {
  const reason = blockedReason(member);
  const routing = workload && workload.rows[member.params[workload.name]];
  return (
    <StatusLine blocked={reason}>
      {member.loading
        ? "Checking its measurements…"
        : reason
          ? `${reason}.`
          : "Every kernel it calls is measured."}
      {routing && (
        <>
          {" "}
          Routing: {routing.routing}
          {Object.entries(routing)
            .filter(([name]) => name !== "routing")
            .map(([name, value]) => (
              <span key={name} title={String(value)}>
                , <code>{shortReference(value)}</code>
              </span>
            ))}
          .
        </>
      )}
    </StatusLine>
  );
}

/* The member's cost tree. */
function useTree(presetId, member) {
  const key = JSON.stringify([presetId, member.params]);
  const [state, setState] = useState({ key: null });
  useEffect(() => {
    let live = true;
    loadTree(presetId, member.params).then(
      (data) => live && setState({ key, data }),
      (error) => live && setState({ key, error }),
    );
    return () => {
      live = false;
    };
    // `key` stands for the preset and the member's params.
  }, [key]);
  return state.key === key ? state : {};
}

/* The kernel catalog names each leaf's kind and says which have a page. A
   catalog that fails to load leaves the leaves unlinked. */
/* The Analyzer's kernel kinds (title, category, `fuses_communication`), or
   null until they load or when they do not. */
function useKernelKinds() {
  const [kinds, setKinds] = useState(null);
  useEffect(() => {
    load("analyzer/kernel-kinds").then(setKinds, () => setKinds(null));
  }, []);
  return kinds;
}

function useKernelCatalog() {
  const [kernels, setKernels] = useState(null);
  useEffect(() => {
    loadCatalog().then(
      (catalog) =>
        setKernels(new Map(catalog.kernels.map((kernel) => [kernel.kind, kernel]))),
      () => setKernels(new Map()),
    );
  }, []);
  return kernels;
}

const LEGEND = [
  ["Sum", "Children run one after another. Their times add."],
  ["Max", "Children run in parallel, one per rank. The slowest sets the time."],
  [
    "Parallel",
    "Children run at the same time on one GPU, on separate streams. The slowest sets the time.",
  ],
  ["Scale", "One child repeated n times, such as the decoder layers. Costed once."],
  ["Leaf", "One kernel call, timed from measured rows. Opens the kernel's page."],
];

function Legend() {
  return (
    <section className={s.legend} aria-labelledby="legend-title">
      <h2 id="legend-title">Reading the tree</h2>
      <dl>
        {LEGEND.map(([kind, text]) => (
          <div key={kind}>
            <dt>
              <b data-kind={kind} className={s.badge}>
                {kind}
              </b>
            </dt>
            <dd>{text}</dd>
          </div>
        ))}
      </dl>
      <p className={s.legendNote}>
        <CircleDashed size={14} aria-hidden="true" /> marks a picked configuration
        that cannot be timed yet: some of its kernel measurements are missing, or
        the simulator cannot build it.
      </p>
    </section>
  );
}

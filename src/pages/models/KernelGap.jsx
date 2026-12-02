import { ArrowUpRight } from "lucide-react";
import { useState } from "react";
import { BATCHES, BOUNDS, REFERENCES, gapRows } from "./kernelGap";
import { formatMs, kernelLink, sectionName } from "./modelData";
import { Pending, breakable } from "./TreeParts";
import detail from "../kernels/KernelDetail.module.css";
import s from "./Models.module.css";

// Rows shown before "Show all".
const FIRST = 25;
const PLACEHOLDERS = 8;

const timesText = (times) =>
  times == null ? "—" : `${times >= 10 ? times.toFixed(0) : times.toFixed(1)}×`;

// Sections whose one time is the whole iteration.
const ITERATION = new Set(["iter", "speculative_iter"]);

const blockName = (block) =>
  `${sectionName(block.section)}${block.layer >= 0 ? ` layer ${block.layer}` : ""}`;

/* By kernel gap: how far each kernel call site of the batch Live predict last
   timed is from the time its work takes at a limit (kernelGap.js), from the
   /predict answer's `limits` (`sections`). `kinds` is the Analyzer's kernel
   kinds (title, `fuses_communication`), or null while it loads. */
export function KernelGap({ tree, kernels, kinds, sections, pending }) {
  const [reference, setReference] = useState("hardware_ms");
  const [batch, setBatch] = useState("locked");
  const [bound, setBound] = useState("all");
  const [all, setAll] = useState(false);

  const controls = (
    <div className={s.gapControls}>
      <Segmented
        label="Compare to"
        options={REFERENCES}
        value={reference}
        onPick={setReference}
      />
      <Segmented label="Batch" options={BATCHES} value={batch} onPick={setBatch} />
      <Segmented label="Bound" options={BOUNDS} value={bound} onPick={setBound} />
    </div>
  );
  if (pending)
    return (
      <>
        {controls}
        <ol className={s.share} aria-label="Kernels by gap" aria-busy="true">
          {Array.from({ length: PLACEHOLDERS }, (_, index) => (
            <li key={index} className={s.shareRow}>
              <span className={s.shareRank}>{index + 1}</span>
              <span className={s.shareName}>
                <Pending className={s.pendingName} />
              </span>
              <span className={s.shareTime}>
                <Pending className={s.pendingNode} />
              </span>
            </li>
          ))}
        </ol>
      </>
    );
  if (!sections)
    return (
      <p role="status" className={s.treeLoading}>
        The gaps appear once Live predict has timed a batch.
      </p>
    );
  const gaps = gapRows(sections, tree, { reference, batch });
  if (!gaps)
    return (
      <p role="status" className={s.treeLoading}>
        The Analyzer gave no limits for this batch.
      </p>
    );
  const [, referenceName] = REFERENCES.find(([id]) => id === reference);
  const rows = gaps.rows.filter((row) => bound === "all" || row.bound === bound);
  const shown = all ? rows : rows.slice(0, FIRST);
  const top = rows[0]?.gapMs ?? 0;
  const slots = new Map(
    tree.sections.flatMap((section) =>
      section.slots.map((slot) => [slot.name, slot]),
    ),
  );
  return (
    <>
      <GapHeadline
        blocks={gaps.blocks}
        referenceName={referenceName}
        best={batch === "unlocked"}
      />
      {controls}
      {rows.length === 0 ? (
        <p role="status" className={s.predictQuiet}>
          No kernel of this batch is {bound}-bound.
        </p>
      ) : (
        <ol className={s.share} aria-label="Kernels by gap">
          <li className={`${s.gapRow} ${s.gapHeader}`} aria-hidden="true">
            <span />
            <span>Kernel</span>
            <span>Predicted</span>
            <span>Limit</span>
            <span>Gap</span>
          </li>
          {shown.map((row, index) => (
            <GapRow
              key={`${row.block}:${row.name}`}
              rank={index + 1}
              row={row}
              top={top}
              slot={slots.get(row.name)}
              kernel={kernels.get(row.kind)}
              fused={kinds?.kinds?.[row.kind]?.fuses_communication === true}
              block={row.block == null ? null : blockName(gaps.blocks[row.block])}
              tree={tree}
            />
          ))}
        </ol>
      )}
      {rows.length > FIRST && (
        <button
          type="button"
          className={`${s.addButton} ${s.shareMore}`}
          onClick={() => setAll(!all)}
        >
          {all
            ? `Show the first ${FIRST}`
            : `Show all ${rows.length.toLocaleString("en-US")}`}
        </button>
      )}
    </>
  );
}

/* One section is one time: the whole iteration (or the one block timed).
   Several sections are layer-wise blocks, each one block's time; as Live
   predict does, they are listed, not added up. */
function GapHeadline({ blocks, referenceName, best }) {
  const vs = (block) => (
    <>
      <strong>
        {timesText(block.limitMs > 0 ? block.ms / block.limitMs : null)} the{" "}
        {referenceName.toLowerCase()} limit
      </strong>{" "}
      ({formatMs(block.ms)} ms predicted, {formatMs(block.limitMs)} ms at the limit
      {best ? ", each kernel at its best batch" : ""})
    </>
  );
  if (blocks.length === 1) {
    const [block] = blocks;
    return (
      <p className={s.gapHeadline}>
        {ITERATION.has(block.section) ? "Whole iteration" : blockName(block)}:{" "}
        {vs(block)}. <GapHint />
      </p>
    );
  }
  return (
    <div className={s.gapHeadline}>
      <p>
        Listed blocks, each timed once and not added up: a middle layer stands
        for every layer but the last. <GapHint />
      </p>
      <ul>
        {blocks.map((block) => (
          <li key={`${block.section}:${block.layer}`}>
            {blockName(block)}: {vs(block)}
          </li>
        ))}
      </ul>
    </div>
  );
}

function Segmented({ label, options, value, onPick }) {
  return (
    <div className={s.gapControl}>
      <span className={s.gapControlLabel}>{label}</span>
      <div className={detail.viewSwitch} role="radiogroup" aria-label={label}>
        {options.map(([id, name, rung]) => (
          <button
            key={id}
            type="button"
            role="radio"
            aria-checked={value === id}
            title={rung}
            onClick={() => onPick(id)}
          >
            {name}
          </button>
        ))}
      </div>
    </div>
  );
}

function GapRow({ rank, row, top, slot, kernel, fused, block, tree }) {
  const href = slot && kernelLink(kernel, slot, tree);
  const title = kernel?.title ?? row.kind;
  return (
    <li className={s.gapRow}>
      <span className={s.shareRank}>{rank}</span>
      <span className={s.shareName}>
        <strong>{breakable(row.name)}</strong>
        <span className={s.gapTags}>
          {block && <span className={s.kernelPlain}>{block}</span>}
          {href ? (
            <a className={s.kernelLink} href={href}>
              {title}
              <ArrowUpRight size={15} aria-hidden="true" />
            </a>
          ) : (
            <span className={s.kernelPlain}>{title}</span>
          )}
          <span className={s.boundTag} data-bound={row.bound}>
            {row.bound}
          </span>
          {fused && (
            <span
              className={s.boundTag}
              data-bound="fused"
              title="This kernel moves data between GPUs inside a compute launch; its limit counts only the work it logs, so its gap includes that network time."
            >
              network + compute
            </span>
          )}
        </span>
      </span>
      <span className={s.gapValue}>{formatMs(row.ms)} ms</span>
      <span className={s.gapValue}>{formatMs(row.limitMs)} ms</span>
      <span className={`${s.gapValue} ${s.gapStrong}`}>
        {formatMs(row.gapMs)} ms <small>{timesText(row.times)}</small>
      </span>
      <span
        className={s.shareBar}
        style={{ "--share": top > 0 ? Math.max(0, row.gapMs) / top : 0 }}
        aria-hidden="true"
      />
    </li>
  );
}

function GapHint() {
  return (
    <span className={s.hint}>
      <button
        type="button"
        className={s.hintButton}
        aria-label="What these columns mean"
      >
        ?
      </button>
      <span className={s.hintTip} role="tooltip">
        One row per kernel call site, its layers summed, counted on the critical
        path as in By kernel.
        <br />
        <b>Predicted</b>: the simulator's time for this batch.
        <br />
        <b>Limit</b>: the same work (FLOPs, HBM bytes, or bytes sent over the
        network) at the chosen rate. <i>Hardware spec</i> is the GPU's datasheet
        peak (for the network, one direction of the interconnect); <i>Burst peak</i>{" "}
        the fastest measured GEMM, large copy or collective of that kind on this
        GPU; <i>Sustained peak</i> what a GEMM or copy holds back to back under the
        power cap.
        <br />
        <b>Gap</b>: predicted − limit, and how many times the limit the prediction
        is.
        <br />
        <b>Bound</b>: the resource the limit divides by. <i>As given</i> classifies
        each kernel at this batch; <i>Best batch</i> by the batch where its config
        runs fastest, so a kernel that is memory-bound here can count as
        compute-bound.
      </span>
    </span>
  );
}

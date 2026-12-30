import { CircleDashed } from "lucide-react";
import { Level } from "../kernels/Level";
import { Tag, ToggleTag } from "../kernels/Tag";
import { shortGpu } from "../kernels/kernelData";
import { closestMember, memberMatches, paramValue, sameValue } from "./modelData";
import { isGpuAxis } from "./presetSpace";
import s from "./Models.module.css";

/* One value per axis of a preset, over the members that exist: a level per
   axis, a chip per value. A value no member pairs with the other current
   values is faint; picking it moves to the member that keeps the most of
   them. `blocked(member)`, when it returns a reason, marks the chip that
   leads to that member. `label(axis)` and `valueTitle(axis, value)` let a
   page name an axis or explain a value. The GPU axis reads as the pages' other
   GPU levels do. Used by the Models page and the Kernels page's chart over
   several configs. */
export function MemberPicker({
  axes,
  members,
  current,
  onPick,
  blocked = () => null,
  label = (axis) => axis.name,
  valueTitle = () => undefined,
}) {
  const names = axes.map((axis) => axis.name);
  return axes.map((axis) => {
    const others = names.filter((name) => name !== axis.name);
    const gpu = isGpuAxis(axis);
    const type = gpu ? "gpu" : "choice";
    const text = gpu ? shortGpu : paramValue;
    const tagValue = gpu ? shortGpu : String;
    return (
      <Level
        key={axis.name}
        label={gpu ? "GPU" : axis.name}
        name={gpu ? "GPU" : <code className={s.axisName}>{label(axis)}</code>}
      >
        {axis.values.length === 1 ? (
          <Tag type={type} value={tagValue(axis.values[0])}>
            {text(axis.values[0])}
          </Tag>
        ) : (
          axis.values.map((value) => {
            const exact = members.find(
              (m) =>
                sameValue(m.params[axis.name], value) &&
                memberMatches(m, current, others),
            );
            const target =
              exact ?? closestMember(members, names, current, axis.name, value);
            if (!target) return null;
            const reason = blocked(target);
            const title = [
              valueTitle(axis, value),
              !exact && "No configuration pairs it with the other values picked",
              reason,
            ]
              .filter(Boolean)
              .join("\n");
            return (
              <ToggleTag
                key={String(value)}
                type={type}
                value={tagValue(value)}
                pressed={sameValue(current[axis.name], value)}
                faint={!exact}
                title={title || undefined}
                onClick={() => onPick(target.params)}
              >
                <span className={s.axisChip}>
                  {text(value)}
                  {reason && <CircleDashed size={13} aria-label={reason} />}
                </span>
              </ToggleTag>
            );
          })
        )}
      </Level>
    );
  });
}

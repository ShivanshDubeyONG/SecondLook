// Five sample paths gathering into their meaning groups, with the main answer as the reference on
// the right, linked to every group whose meaning matches it. Node size follows group size. Drawn
// from the result's own grouping; decorative, because the lists beside it carry the meaning.
import type { Group } from "../lib/collation.ts";
import styles from "./Convergence.module.css";

export function Convergence({ groups, total, selected }: { groups: readonly Group[]; total: number; selected: number | null }) {
  const height = 200;
  const sampleY = (i: number) => 20 + (i * (height - 40)) / Math.max(1, total - 1);
  const groupY = (i: number) => (groups.length === 1 ? height / 2 : 30 + (i * (height - 60)) / (groups.length - 1));
  const radius = (size: number) => 6 + (size / Math.max(1, total)) * 12;
  return (
    <svg className={styles.convergence} viewBox={`0 0 420 ${String(height)}`} aria-hidden="true" focusable="false">
      {groups.map((group, g) =>
        group.members.map((m) => {
          const y1 = sampleY(m.sample_index);
          const y2 = groupY(g);
          return (
            <path
              key={m.sample_answer_id}
              className={styles.path}
              data-active={selected === m.sample_index || undefined}
              d={`M 34 ${String(y1)} C 140 ${String(y1)}, 150 ${String(y2)}, ${String(236 - radius(group.size))} ${String(y2)}`}
            />
          );
        }),
      )}
      {Array.from({ length: total }, (_, i) => (
        <g key={i}>
          <circle className={styles.sample} data-active={selected === i || undefined} cx="26" cy={sampleY(i)} r="7.5" />
          <text className={styles.sampleText} x="26" y={sampleY(i) + 3.5}>
            {i + 1}
          </text>
        </g>
      ))}
      {groups.map((group, g) => (
        <g key={group.clusterIndex}>
          {group.fullyMatchesMain && (
            <path className={styles.link} d={`M ${String(236 + radius(group.size))} ${String(groupY(g))} C 300 ${String(groupY(g))}, 320 ${String(height / 2)}, 372 ${String(height / 2)}`} />
          )}
          <circle className={styles.group} data-main={group.fullyMatchesMain || undefined} cx="236" cy={groupY(g)} r={radius(group.size)} />
          <text className={styles.groupText} x="236" y={groupY(g) + 4}>
            {group.letter}
          </text>
        </g>
      ))}
      <rect className={styles.main} x="372" y={height / 2 - 13} width="40" height="26" rx="6" />
      <text className={styles.mainText} x="392" y={height / 2 + 4}>
        main
      </text>
    </svg>
  );
}

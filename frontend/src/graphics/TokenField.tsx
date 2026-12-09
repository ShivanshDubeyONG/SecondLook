// The measurement field under the answer: one mark per token, in order, its height the display
// level of the token's surprisal (the same fixed bins as the token marks). Decorative: the
// numbers live in Token uncertainty, which this summarises.
import type { Token } from "../api/types.ts";
import { levelOf } from "../lib/levels.ts";
import styles from "./TokenField.module.css";

export function TokenField({ tokens }: { tokens: readonly Token[] }) {
  const ordinary = tokens.filter((t) => !t.is_special_token);
  return (
    <span className={styles.field} data-few={ordinary.length <= 12 || undefined} aria-hidden="true">
      {ordinary.map((token, i) => (
        <span
          key={token.generation_index}
          className={styles.mark}
          data-level={levelOf(token.surprisal, "surprisal")}
          style={{ animationDelay: `${String(Math.min(i, 40) * 18)}ms` }}
        />
      ))}
    </span>
  );
}

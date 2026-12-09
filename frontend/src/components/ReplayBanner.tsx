// Shown above a replayed history record: the frozen label, when it was saved, and the ways out.
// Replay never discards the current live result; "Back" returns to it unchanged.
import { COPY } from "../copy.ts";
import { formatSavedAt } from "./HistoryDrawer.tsx";
import styles from "./ReplayBanner.module.css";

export function ReplayBanner(props: {
  savedAt: string;
  hasCurrent: boolean;
  canAskAgain: boolean;
  onBack: () => void;
  onAskAgain: () => void;
}) {
  return (
    <div className={styles.banner} role="region" aria-label={COPY.replay.label}>
      <div className={styles.text}>
        <p className={styles.label}>{COPY.replay.label}</p>
        <p className={styles.meta}>
          {COPY.replay.savedAt(formatSavedAt(props.savedAt))} · {COPY.replay.askAgainNote}
        </p>
      </div>
      <div className={styles.actions}>
        <button type="button" className="btn" onClick={props.onBack}>
          <span aria-hidden="true">←</span> {props.hasCurrent ? COPY.replay.back : COPY.replay.backToQuestion}
        </button>
        <button type="button" className="btn" data-variant="primary" disabled={!props.canAskAgain} onClick={props.onAskAgain}>
          {COPY.replay.askAgain}
        </button>
      </div>
    </div>
  );
}

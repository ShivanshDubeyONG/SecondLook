// A folded evidence section under the result summary: a heading, one line saying what is inside,
// an optional caution that stays visible while folded, and a Show/Hide button. The body is
// rendered only while open.
import { useId, type ReactNode } from "react";
import { COPY } from "../copy.ts";
import styles from "./Fold.module.css";

export function Fold(props: {
  id: string;
  heading: string;
  summary: string;
  note?: string;
  open: boolean;
  onToggle: () => void;
  children: ReactNode;
}) {
  const base = useId();
  const D = COPY.result.details;
  return (
    <section className={styles.fold} data-open={props.open || undefined} aria-labelledby={`${props.id}-heading`}>
      <div className={styles.head}>
        <div>
          <h3 id={`${props.id}-heading`} className={styles.heading}>
            {props.heading}
          </h3>
          <p className={styles.summary}>{props.summary}</p>
          {props.note && <p className={styles.note}>{props.note}</p>}
        </div>
        <button
          type="button"
          className="btn"
          aria-expanded={props.open}
          aria-controls={`${base}-body`}
          aria-label={`${props.open ? D.hide : D.show} ${props.heading.toLowerCase()}`}
          onClick={props.onToggle}
        >
          {props.open ? D.hide : D.show}
          <span aria-hidden="true" className={styles.chevron}>
            {props.open ? "−" : "+"}
          </span>
        </button>
      </div>
      <div id={`${base}-body`} hidden={!props.open} className={styles.body}>
        {props.open && props.children}
      </div>
    </section>
  );
}

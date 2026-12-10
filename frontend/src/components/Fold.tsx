// A folded section of a result: a heading, one line saying what is inside, an optional caution that
// stays visible while folded, and the disclosure trigger (D56). The trigger is one button whose hit
// area covers the whole header row; its visible text is the action word ("View" / "Hide") with a
// framed chevron, and its accessible name adds the section's label ("View token uncertainty").
// Opening never scrolls, never changes the URL and leaves focus on the trigger. The body is
// rendered only while open and appears directly beneath the row.
import { useId, type ReactNode } from "react";
import { COPY } from "../copy.ts";
import { Chevron } from "./Disclosure.tsx";
import styles from "./Fold.module.css";

export function FoldHead(props: {
  id: string;
  heading: string;
  summary: string;
  note?: string;
  open: boolean;
  controls: string;
  onToggle: () => void;
}) {
  const verb = props.open ? COPY.disclosure.hide : COPY.disclosure.view;
  return (
    <div className={styles.head} data-open={props.open || undefined}>
      <div className={styles.headText}>
        <h3 id={`${props.id}-heading`} className={styles.heading}>
          {props.heading}
        </h3>
        <p className={styles.summary}>{props.summary}</p>
        {props.note && <p className={styles.note}>{props.note}</p>}
      </div>
      <button
        type="button"
        id={`${props.id}-trigger`}
        className={styles.trigger}
        aria-expanded={props.open}
        aria-controls={props.controls}
        aria-label={`${verb} ${props.heading.toLowerCase()}`}
        onClick={props.onToggle}
      >
        <span className={styles.verb}>{verb}</span>
        <Chevron />
      </button>
    </div>
  );
}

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
  return (
    <section className={styles.fold} data-open={props.open || undefined} aria-labelledby={`${props.id}-heading`}>
      <FoldHead
        id={props.id}
        heading={props.heading}
        summary={props.summary}
        note={props.note}
        open={props.open}
        controls={`${base}-body`}
        onToggle={props.onToggle}
      />
      <div id={`${base}-body`} hidden={!props.open} className={styles.body}>
        {props.open && props.children}
      </div>
    </section>
  );
}

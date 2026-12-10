// The one disclosure of the interface (D56). The whole header row is a single button: a mono action
// word (View / Hide), the section's own label, an optional count and a framed chevron that turns
// when open. aria-expanded and aria-controls carry the state; the trigger stays where it is, and the
// content opens directly beneath it with a short clip reveal. Opening never scrolls, never changes
// the URL and never moves focus: focus stays on the trigger, so closing returns to the same place.
//
// Variants: "section" is a full-width ruled row (page-level disclosures); "inline" is a compact row
// inside a text column. Content stays in the document while closed (hidden), unless `lazy` asks for
// it to be rendered only while open (the heavy result sections).
import { useId, useState, type ReactNode } from "react";
import { COPY } from "../copy.ts";
import styles from "./Disclosure.module.css";

export function Chevron({ className }: { className?: string }) {
  return (
    <span className={`${styles.chevronFrame ?? ""} ${className ?? ""}`} aria-hidden="true">
      <svg className={styles.chevron} viewBox="0 0 16 16" focusable="false">
        <path d="M3.5 6l4.5 4.5L12.5 6" />
      </svg>
    </span>
  );
}

/** The action word and label inside a trigger: "View" or "Hide", then the section's own label. */
export function TriggerText({ open, label, count }: { open: boolean; label: string; count?: string }) {
  return (
    <span className={styles.text}>
      <span className={styles.verb}>{open ? COPY.disclosure.hide : COPY.disclosure.view}</span>{" "}
      <span className={styles.label} data-part="label">
        {label}
      </span>
      {count && (
        <>
          {" "}
          <span className={styles.count}>{count}</span>
        </>
      )}
    </span>
  );
}

/** A trigger on its own, for a toggle whose content is spread through a component (the token scale). */
export function DisclosureButton(props: {
  label: string;
  open: boolean;
  controls: string;
  variant?: "section" | "inline";
  onToggle: () => void;
}) {
  return (
    <button
      type="button"
      className={styles.trigger}
      data-variant={props.variant ?? "inline"}
      aria-expanded={props.open}
      aria-controls={props.controls}
      onClick={props.onToggle}
    >
      <TriggerText open={props.open} label={props.label} />
      <Chevron />
    </button>
  );
}

export function Disclosure(props: {
  label: string;
  count?: string;
  variant?: "section" | "inline";
  open?: boolean;
  onToggle?: (open: boolean) => void;
  lazy?: boolean;
  className?: string;
  bodyClassName?: string;
  testId?: string;
  children: ReactNode;
}) {
  const [own, setOwn] = useState(false);
  const open = props.open ?? own;
  const base = useId();
  const variant = props.variant ?? "section";
  return (
    <div
      className={`${styles.disclosure ?? ""} ${props.className ?? ""}`}
      data-variant={variant}
      data-open={open || undefined}
      data-testid={props.testId}
      data-disclosure=""
    >
      <button
        type="button"
        id={`${base}-trigger`}
        className={styles.trigger}
        data-variant={variant}
        aria-expanded={open}
        aria-controls={`${base}-body`}
        onClick={() => {
          if (props.onToggle) props.onToggle(!open);
          else setOwn(!open);
        }}
      >
        <TriggerText open={open} label={props.label} count={props.count} />
        <Chevron />
      </button>
      <div id={`${base}-body`} className={`${styles.body ?? ""} ${props.bodyClassName ?? ""}`} hidden={!open}>
        {(open || !props.lazy) && props.children}
      </div>
    </div>
  );
}

// The masthead: the mark and product name, the section rail (passed in as `nav`), model readiness,
// the History entry and the theme control. The honesty tagline is shown in the Analyze hero and in
// the footer of every area. The mark and name are one link that starts over on Analyze (D56).
import type { ReactNode, Ref } from "react";
import type { ReadyComponents } from "../api/types.ts";
import { COPY } from "../copy.ts";
import { BrandMark } from "../graphics/BrandMark.tsx";
import type { ThemeSetting } from "../lib/theme.ts";
import styles from "./Header.module.css";
import { ThemeControl } from "./ThemeControl.tsx";

export type Readiness =
  | { kind: "checking" }
  | { kind: "ready"; busy: boolean; components: ReadyComponents }
  | { kind: "loading"; message: string; components: ReadyComponents }
  | { kind: "unavailable"; message: string; components: ReadyComponents }
  | { kind: "unreachable" }
  | { kind: "schema"; detail: string };

export function readinessText(readiness: Readiness): string {
  switch (readiness.kind) {
    case "checking":
      return COPY.readiness.checking;
    case "ready":
      return readiness.busy ? COPY.readiness.busy : COPY.readiness.ready;
    case "loading":
      return COPY.readiness.loading;
    case "unavailable":
    case "schema":
      return COPY.readiness.unavailable;
    case "unreachable":
      return COPY.readiness.unreachable;
  }
}

export function Header({
  historyButtonRef,
  ...props
}: {
  readiness: Readiness;
  theme: ThemeSetting;
  onTheme: (setting: ThemeSetting) => void;
  historyCount: number | null;
  historyOpen: boolean;
  onHistory: () => void;
  historyButtonRef: Ref<HTMLButtonElement>;
  nav: ReactNode;
  /** The brand link starts over (D56); a modified click keeps the browser's own behaviour. */
  onStartOver: () => void;
}) {
  const { readiness } = props;
  return (
    <header className={styles.header}>
      <a
        className={styles.brand}
        href="#analyze"
        aria-label={COPY.brand.startOver}
        onClick={(event) => {
          if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || event.button !== 0) return;
          event.preventDefault();
          props.onStartOver();
        }}
      >
        <BrandMark size={26} className={styles.mark} />
        <span className={styles.wordmark}>{COPY.product}</span>
      </a>
      <div className={styles.nav}>{props.nav}</div>
      <div className={styles.tools}>
        <p
          className={styles.readiness}
          data-readiness={readiness.kind}
          data-busy={(readiness.kind === "ready" && readiness.busy) || undefined}
        >
          <span className={styles.dot} aria-hidden="true" />
          <span className={styles.statusLabel}>{COPY.readiness.label}</span>{" "}
          <span className={styles.readinessValue}>{readinessText(readiness)}</span>
        </p>
        <button
          ref={historyButtonRef}
          type="button"
          className={styles.historyButton}
          aria-haspopup="dialog"
          aria-expanded={props.historyOpen}
          onClick={props.onHistory}
        >
          <svg className={styles.historyIcon} viewBox="0 0 20 20" aria-hidden="true" focusable="false">
            <path d="M4 5.5h12M4 10h12M4 14.5h7" />
          </svg>
          <span>{COPY.history.button}</span>
          {props.historyCount !== null && props.historyCount > 0 && (
            <span className={`${styles.count ?? ""} mono`}>
              <span aria-hidden="true">{props.historyCount}</span>
              <span className="sr-only">, {COPY.history.count(props.historyCount)}</span>
            </span>
          )}
        </button>
        <ThemeControl value={props.theme} onChange={props.onTheme} />
      </div>
    </header>
  );
}

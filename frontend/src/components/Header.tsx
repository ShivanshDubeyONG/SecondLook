// The masthead: the mark and product name, the section rail (passed in as `nav`), the History entry
// and the theme control. The honesty tagline is shown in the Analyze hero and in the footer of every
// area. The mark and name are one link that starts over on Analyze (D56). Model readiness has no
// place here (D58): loading and failure are told in the question form, and spoken by a status region.
import type { ReactNode, Ref } from "react";
import { COPY } from "../copy.ts";
import { BrandMark } from "../graphics/BrandMark.tsx";
import type { ThemeSetting } from "../lib/theme.ts";
import styles from "./Header.module.css";
import { ThemeControl } from "./ThemeControl.tsx";

export function Header({
  historyButtonRef,
  ...props
}: {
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
        <BrandMark size={31} className={styles.mark} />
        <span className={styles.wordmark}>{COPY.product}</span>
      </a>
      <div className={styles.nav}>{props.nav}</div>
      <div className={styles.tools}>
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

// Area navigation in two levels (D56). The product: Analyze and Evidence, as editorial tabs with a
// sliding bar under the current one. The reference pages, How it works and the Failure lab, sit
// under one compact Learn control: a disclosure button that opens a short list of links (the WAI
// disclosure-navigation pattern, not an application menu). Every destination is a real link with
// its own fragment, so direct links, middle-click and Back/Forward keep working; aria-current marks
// the page being shown. Learn closes on Escape (focus returns to it), on a click outside, when focus
// leaves it, and whenever the area changes.
import { motion } from "motion/react";
import { useEffect, useId, useRef, useState, type KeyboardEvent, type MouseEvent } from "react";
import { NAV } from "../content.ts";
import { LEARN_VIEWS, PRIMARY_VIEWS, VIEW_HASH, isLearnView, type View } from "../lib/views.ts";
import styles from "./Nav.module.css";

function Indicator() {
  return (
    <motion.span
      layoutId="nav-indicator"
      className={styles.indicator}
      aria-hidden="true"
      transition={{ type: "spring", stiffness: 520, damping: 42 }}
    />
  );
}

export function Nav({ view, onView }: { view: View; onView: (view: View) => void }) {
  // Open "at" a view: any change of area closes Learn without an effect.
  const [openAt, setOpenAt] = useState<View | null>(null);
  const open = openAt === view;
  const wrap = useRef<HTMLLIElement>(null);
  const button = useRef<HTMLButtonElement>(null);
  const panelId = useId();
  const learnActive = isLearnView(view);

  useEffect(() => {
    if (!open) return undefined;
    const onPointer = (event: PointerEvent) => {
      if (!wrap.current?.contains(event.target as Node)) setOpenAt(null);
    };
    const onKey = (event: globalThis.KeyboardEvent) => {
      if (event.key !== "Escape") return;
      setOpenAt(null);
      button.current?.focus();
    };
    // Focus leaving Learn (Tab past its last link, or Shift+Tab before it) closes it.
    const onFocusOut = (event: FocusEvent) => {
      const next = event.relatedTarget as Node | null;
      if (next && !wrap.current?.contains(next)) setOpenAt(null);
    };
    const node = wrap.current;
    document.addEventListener("pointerdown", onPointer);
    document.addEventListener("keydown", onKey);
    node?.addEventListener("focusout", onFocusOut);
    return () => {
      document.removeEventListener("pointerdown", onPointer);
      document.removeEventListener("keydown", onKey);
      node?.removeEventListener("focusout", onFocusOut);
    };
  }, [open]);

  function follow(event: MouseEvent<HTMLAnchorElement>, id: View) {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || event.button !== 0) return;
    event.preventDefault();
    setOpenAt(null);
    onView(id);
  }

  function onButtonKey(event: KeyboardEvent<HTMLButtonElement>) {
    if (event.key !== "ArrowDown") return;
    event.preventDefault();
    setOpenAt(view);
    requestAnimationFrame(() => {
      document.getElementById(panelId)?.querySelector("a")?.focus();
    });
  }

  return (
    <nav className={styles.nav} aria-label={NAV.label}>
      <ul className={styles.list}>
        {PRIMARY_VIEWS.map((id) => (
          <li key={id} className={styles.item}>
            <a
              className={styles.link}
              href={`#${VIEW_HASH[id]}`}
              aria-current={view === id ? "page" : undefined}
              onClick={(event) => {
                follow(event, id);
              }}
            >
              {view === id && <Indicator />}
              <span className={styles.label}>{NAV.items[id]}</span>
            </a>
          </li>
        ))}
        <li ref={wrap} className={`${styles.item ?? ""} ${styles.learn ?? ""}`}>
          <button
            ref={button}
            type="button"
            className={styles.learnButton}
            aria-expanded={open}
            aria-controls={panelId}
            data-active={learnActive || undefined}
            aria-label={learnActive ? `${NAV.learn} · ${NAV.items[view]}` : undefined}
            onClick={() => {
              setOpenAt(open ? null : view);
            }}
            onKeyDown={onButtonKey}
          >
            {learnActive && <Indicator />}
            <span className={styles.label}>{NAV.learn}</span>
            {learnActive && (
              <span className={styles.current}>
                <span aria-hidden="true"> · </span>
                <span className={styles.currentName}>{NAV.items[view]}</span>
              </span>
            )}
            <svg className={styles.chevron} viewBox="0 0 16 16" aria-hidden="true" focusable="false">
              <path d="M4 6l4 4 4-4" />
            </svg>
          </button>
          <div id={panelId} className={styles.panel} hidden={!open}>
            <ul className={styles.panelList} aria-label={NAV.learnListLabel}>
              {LEARN_VIEWS.map((id, i) => (
                <li key={id}>
                  <a
                    className={styles.panelLink}
                    href={`#${VIEW_HASH[id]}`}
                    aria-current={view === id ? "page" : undefined}
                    onClick={(event) => {
                      follow(event, id);
                    }}
                  >
                    <span className={`${styles.panelIndex ?? ""} mono`} aria-hidden="true">
                      {String(i + 1).padStart(2, "0")}
                    </span>
                    <span className={styles.panelName}>{NAV.items[id]}</span>
                    <svg className={styles.arrow} viewBox="0 0 16 16" aria-hidden="true" focusable="false">
                      <path d="M3 8h9M8.5 4.5L12 8l-3.5 3.5" />
                    </svg>
                  </a>
                </li>
              ))}
            </ul>
          </div>
        </li>
      </ul>
    </nav>
  );
}

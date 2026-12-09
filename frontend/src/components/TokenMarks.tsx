// The answer's token group: one tab stop with roving focus. Hover only highlights; click, tap,
// Enter or Space selects; arrow keys move and select; Home and End jump; Escape clears.
import { useRef, useState, type KeyboardEvent } from "react";
import { COPY } from "../copy.ts";
import { LEVEL_WORDS, segmentLevel, type MarkMode } from "../lib/levels.ts";
import type { Segment, SegmentPlan } from "../lib/segments.ts";
import styles from "./TokenMarks.module.css";

export function TokenMarks(props: {
  plan: SegmentPlan;
  mode: MarkMode;
  selected: number | null;
  onSelect: (index: number | null) => void;
  label: string;
}) {
  const { plan, mode, selected, onSelect } = props;
  const [focusIndex, setFocusIndex] = useState(0);
  const refs = useRef<(HTMLSpanElement | null)[]>([]);
  const count = plan.segments.length;
  const tabStop = selected ?? Math.min(focusIndex, count - 1);

  function move(index: number) {
    const next = Math.max(0, Math.min(count - 1, index));
    setFocusIndex(next);
    onSelect(next);
    refs.current[next]?.focus();
  }

  function onKeyDown(event: KeyboardEvent<HTMLDivElement>) {
    const rtl = getComputedStyle(event.currentTarget).direction === "rtl";
    const forward = rtl ? "ArrowLeft" : "ArrowRight";
    const backward = rtl ? "ArrowRight" : "ArrowLeft";
    const current = selected ?? focusIndex;
    switch (event.key) {
      case forward:
      case "ArrowDown":
        move(selected === null ? current : current + 1);
        break;
      case backward:
      case "ArrowUp":
        move(selected === null ? current : current - 1);
        break;
      case "Home":
        move(0);
        break;
      case "End":
        move(count - 1);
        break;
      case "Escape":
        if (selected === null) return;
        onSelect(null);
        break;
      case "Enter":
      case " ":
        move(current);
        break;
      default:
        return;
    }
    event.preventDefault();
  }

  function option(segment: Segment) {
    const level = mode === "off" ? null : segmentLevel(segment.tokens, mode);
    const isSelected = selected === segment.index;
    return (
      // eslint-disable-next-line jsx-a11y/click-events-have-key-events -- keys are handled by the listbox (roving tabindex)
      <span
        key={segment.index}
        ref={(node) => {
          refs.current[segment.index] = node;
        }}
        role="option"
        aria-selected={isSelected}
        aria-label={COPY.marks.segmentName(
          segment.text,
          level === null ? null : LEVEL_WORDS[level],
          segment.kind === "special",
        )}
        tabIndex={segment.index === tabStop ? 0 : -1}
        className={segment.kind === "special" ? styles.special : styles.segment}
        data-level={level ?? undefined}
        data-fragments={segment.tokens.length > 1 || undefined}
        data-position={isSelected ? segment.index + 1 : undefined}
        onClick={() => {
          setFocusIndex(segment.index);
          onSelect(segment.index);
        }}
        onFocus={() => {
          setFocusIndex(segment.index);
        }}
      >
        {segment.kind === "special" ? (
          <>
            <span className={styles.specialLabel} aria-hidden="true">
              {COPY.marks.endOfAnswer}
            </span>
          </>
        ) : (
          segment.text
        )}
      </span>
    );
  }

  const specials = plan.segments.filter((s) => s.kind === "special");
  return (
    // eslint-disable-next-line jsx-a11y/interactive-supports-focus -- focus is on the options (roving tabindex)
    <div
      role="listbox"
      aria-label={props.label}
      aria-orientation="horizontal"
      className={plan.layout === "inline" ? styles.inline : styles.strip}
      data-mode={mode}
      dir="auto"
      onKeyDown={onKeyDown}
    >
      {plan.layout === "inline"
        ? plan.runs.map((run, i) =>
            run.kind === "plain" ? (
              <span key={`plain-${String(i)}`}>{run.text}</span>
            ) : (
              <span key={`seg-${String(run.segment.index)}`}>
                {run.segment.leading}
                {option(run.segment)}
              </span>
            ),
          )
        : plan.segments.filter((s) => s.kind === "text").map(option)}
      {specials.length > 0 && <span className={styles.specials}>{specials.map(option)}</span>}
    </div>
  );
}

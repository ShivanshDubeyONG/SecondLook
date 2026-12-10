// Small drawings for the pipeline steps on How it works, one per step in order: question, answer,
// token measurements with five samples, meaning groups, risk model, thresholds, state. Decorative;
// each step's text carries its meaning.
import styles from "./StageIcon.module.css";

const DRAWINGS = [
  // Question: an origin point and a rising lead.
  <>
    <circle cx="14" cy="36" r="5" className={styles.ink} />
    <path d="M19 36 H40 Q46 36 46 30 V14" className={styles.guide} />
  </>,
  // Answer: word shapes on a baseline.
  <>
    <rect x="6" y="20" width="12" height="6" rx="2" className={styles.solid} />
    <rect x="21" y="20" width="9" height="6" rx="2" className={styles.solid} />
    <rect x="33" y="20" width="15" height="6" rx="2" className={styles.solid} />
    <path d="M4 32 H52" className={styles.ink} />
  </>,
  // Token measurements and samples: marks of different heights, one branching.
  <>
    <path d="M10 40 V34 M18 40 V30 M26 40 V18 M34 40 V32 M42 40 V27" className={styles.measure} />
    <path d="M26 18 C30 12 38 10 46 10 M26 18 C32 16 40 16 48 17" className={styles.branch} />
  </>,
  // Meaning groups: five lines gathering into two nodes.
  <>
    <path d="M6 10 C24 10 26 20 40 20 M6 18 C24 18 26 20 40 20 M6 26 C24 26 26 21 40 21 M6 34 C24 34 26 22 40 21 M6 42 C24 42 28 40 40 40" className={styles.guide} />
    <circle cx="44" cy="20" r="5" className={styles.ink} />
    <circle cx="44" cy="40" r="3" className={styles.unresolved} />
  </>,
  // Risk model: four inputs into one estimate.
  <>
    <path d="M6 12 L28 26 M6 20 L28 26 M6 32 L28 26 M6 40 L28 26" className={styles.measure} />
    <circle cx="32" cy="26" r="5" className={styles.ink} />
    <path d="M37 26 H50" className={styles.ink} />
  </>,
  // Thresholds: a scale with two frozen cuts and a marker.
  <>
    <path d="M4 30 H52" className={styles.guide} />
    <path d="M20 22 V38 M38 22 V38" className={styles.ink} />
    <path d="M29 18 L33 24 H25 Z" className={styles.fillUnresolved} />
  </>,
  // State: the four state glyphs.
  <>
    <circle cx="14" cy="16" r="5" className={styles.fillInk} />
    <circle cx="38" cy="16" r="5" className={styles.unresolved} />
    <path d="M38 11 A5 5 0 0 0 38 21 Z" className={styles.fillUnresolved} />
    <path d="M14 30 L20 41 H8 Z" className={styles.fillHigh} />
    <circle cx="38" cy="36" r="5" className={styles.guide} />
    <path d="M34.5 39.5 L41.5 32.5" className={styles.guide} />
  </>,
];

export function StageIcon({ index }: { index: number }) {
  const drawing = DRAWINGS[index];
  if (!drawing) return null;
  return (
    <svg className={styles.icon} viewBox="0 0 56 52" aria-hidden="true" focusable="false">
      {drawing}
    </svg>
  );
}

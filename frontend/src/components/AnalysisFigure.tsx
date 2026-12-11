// The Analyze illustration and its caption (D59, D60). The figure decides once per mount whether
// the first-visit sequence plays, so the drawing and the caption's reading rule share one timeline.
// Nothing here gates interaction: the form beside it is usable from the first frame.
import { motion } from "motion/react";
import styles from "../App.module.css";
import { COPY } from "../copy.ts";
import { INTRO, UncertaintyLens } from "../graphics/UncertaintyLens.tsx";
import { useFirstVisitIntro } from "../lib/intro.ts";

export function AnalysisFigure({ mode }: { mode: "idle" | "analyzing" }) {
  const play = useFirstVisitIntro();
  return (
    <figure className={styles.illustration} data-intro={play ? "play" : "still"}>
      <div className={`plate ${styles.plate ?? ""}`}>
        <UncertaintyLens mode={mode} intro={play} />
      </div>
      <figcaption className={styles.caption}>
        {COPY.lens.caption}
        {/* The reading rule settles last (4.0–4.2s). It is in the document from the first frame. */}
        <motion.span
          className={styles.captionNote}
          initial={play ? { opacity: 0 } : false}
          animate={{ opacity: 1 }}
          transition={{ duration: 0.2, delay: INTRO.settle }}
        >
          {COPY.lens.note}
        </motion.span>
      </figcaption>
    </figure>
  );
}

// The Analyze illustration and its caption (D59–D62). The figure decides once per mount whether
// the sequence plays, so the drawing and its caption share one timeline. The caption is one block:
// what the drawing is, the one reading rule it needs, and its limit (D62).
// Nothing here gates interaction: the form beside it is usable from the first frame.
import { motion } from "motion/react";
import styles from "../App.module.css";
import { COPY } from "../copy.ts";
import { INTRO, UncertaintyLens } from "../graphics/UncertaintyLens.tsx";
import { useIntro } from "../lib/intro.ts";

export function AnalysisFigure({ mode }: { mode: "idle" | "analyzing" }) {
  const play = useIntro();
  return (
    <figure className={styles.illustration} data-intro={play ? "play" : "still"}>
      <div className={`plate ${styles.plate ?? ""}`}>
        <UncertaintyLens mode={mode} intro={play} />
      </div>
      {/* The caption settles last (4.0–4.2s). It is in the document from the first frame. */}
      <motion.figcaption
        className={styles.caption}
        initial={play ? { opacity: 0 } : false}
        animate={{ opacity: 1 }}
        transition={{ duration: 0.2, delay: INTRO.settle }}
      >
        {COPY.lens.caption}
      </motion.figcaption>
    </figure>
  );
}

// Whether the Analyze illustration plays its sequence (D61, amending D60). It plays every time the
// illustration appears: each page load or reload, each return to Analyze (including Back/Forward),
// start-over and "Ask another question". Nothing is stored.
import { useReducedMotion } from "motion/react";
import { useState } from "react";

/**
 * Decided once, on the first render of the mount that shows the illustration, so a re-render never
 * replays it and an analysis started mid-sequence does not restart it (the figure stays mounted
 * while the analysis runs). Reduced motion never plays: it shows the finished drawing at once.
 */
export function useIntro(): boolean {
  const reduced = useReducedMotion() ?? false;
  const [play] = useState(() => !reduced);
  return play;
}

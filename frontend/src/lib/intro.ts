// Whether the Analyze illustration plays its first-visit sequence (D60). It plays once per
// browser-tab session: sessionStorage remembers it for the tab and forgets it in a new one. Nothing
// is written to permanent storage. If sessionStorage is unavailable (blocked, private modes, quota),
// an in-memory flag keeps the promise of "at most once" for the life of the page, and nothing throws.
import { useReducedMotion } from "motion/react";
import { useEffect, useState } from "react";

export const INTRO_KEY = "secondlook:intro-seen:v1";

let seenInMemory = false;

function storage(): Storage | null {
  try {
    return typeof sessionStorage === "undefined" ? null : sessionStorage;
  } catch {
    return null;
  }
}

/** Whether this tab has already seen the sequence. */
export function hasSeenIntro(): boolean {
  if (seenInMemory) return true;
  try {
    return storage()?.getItem(INTRO_KEY) === "1";
  } catch {
    return false;
  }
}

/** Remembers, for this tab only, that the sequence has played. */
export function markIntroSeen(): void {
  seenInMemory = true;
  try {
    storage()?.setItem(INTRO_KEY, "1");
  } catch {
    // Storage refused: the in-memory flag still prevents a replay on this page.
  }
}

/** Tests only: forget the in-memory flag (sessionStorage is cleared by the test itself). */
export function forgetIntroForTests(): void {
  seenInMemory = false;
}

/**
 * Decided once, on the first render of the mount that shows the illustration: play the sequence
 * only if motion is allowed and this tab has not seen it. Reduced motion never plays and is not
 * recorded, so it costs nothing. Starting the sequence records it at once, so leaving Analyze
 * mid-sequence, Back/Forward, a new analysis or start-over all show the finished drawing.
 */
export function useFirstVisitIntro(): boolean {
  const reduced = useReducedMotion() ?? false;
  const [play] = useState(() => !reduced && !hasSeenIntro());
  useEffect(() => {
    if (play) markIntroSeen();
  }, [play]);
  return play;
}

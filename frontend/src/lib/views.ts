// The product areas, addressed by URL fragment so each can be linked, bookmarked and reached with
// Back/Forward, without a router dependency. Any other fragment (for example the skip link's #main)
// leaves the current area unchanged.
//
// Two levels (D56): the product itself, Analyze and Evidence (the aggregate final-test results,
// internally still the "results" view), and the reference pages under Learn: How it works and the
// Failure lab. Evidence is addressed as #evidence; the older #results fragment still opens it, so
// earlier links keep working.
import { useCallback, useEffect, useState } from "react";

export const VIEWS = ["analyze", "results", "how-it-works", "failure-lab"] as const;
export type View = (typeof VIEWS)[number];

export const PRIMARY_VIEWS = ["analyze", "results"] as const satisfies readonly View[];
export const LEARN_VIEWS = ["how-it-works", "failure-lab"] as const satisfies readonly View[];

/** The fragment each view is addressed by. */
export const VIEW_HASH: Record<View, string> = {
  analyze: "analyze",
  results: "evidence",
  "how-it-works": "how-it-works",
  "failure-lab": "failure-lab",
};

const ALIASES: Record<string, View> = { results: "results" };

export function viewFromHash(hash: string): View | null {
  const id = hash.replace(/^#/, "");
  const found = VIEWS.find((v) => VIEW_HASH[v] === id);
  return found ?? ALIASES[id] ?? null;
}

export function isLearnView(view: View): boolean {
  return (LEARN_VIEWS as readonly View[]).includes(view);
}

export function useView(): [View, (view: View) => void] {
  const [view, setView] = useState<View>(() => viewFromHash(window.location.hash) ?? "analyze");

  useEffect(() => {
    const follow = () => {
      const next = viewFromHash(window.location.hash);
      if (next) setView(next);
    };
    window.addEventListener("hashchange", follow);
    return () => {
      window.removeEventListener("hashchange", follow);
    };
  }, []);

  const go = useCallback((next: View) => {
    const hash = `#${VIEW_HASH[next]}`;
    if (window.location.hash !== hash) window.location.hash = VIEW_HASH[next];
    setView(next);
  }, []);

  return [view, go];
}

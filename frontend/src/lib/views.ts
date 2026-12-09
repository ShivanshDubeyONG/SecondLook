// The four product areas, addressed by URL fragment (#results and so on) so each can be linked,
// bookmarked and reached with Back/Forward, without a router dependency. Any other fragment (for
// example the skip link's #main) leaves the current area unchanged.
import { useCallback, useEffect, useState } from "react";

export const VIEWS = ["analyze", "results", "how-it-works", "failure-lab"] as const;
export type View = (typeof VIEWS)[number];

export function viewFromHash(hash: string): View | null {
  const id = hash.replace(/^#/, "");
  return (VIEWS as readonly string[]).includes(id) ? (id as View) : null;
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
    if (window.location.hash !== `#${next}`) window.location.hash = next;
    setView(next);
  }, []);

  return [view, go];
}

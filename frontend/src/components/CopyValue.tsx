// A long identifier shown shortened, with a button that copies the full value. When the
// clipboard is unavailable it says so and reveals the full value for manual selection.
import { useState } from "react";
import { COPY } from "../copy.ts";
import { shortHash } from "../lib/evidence.ts";
import styles from "./CopyValue.module.css";

export function CopyValue({ value, what }: { value: string; what: string }) {
  const [status, setStatus] = useState<"idle" | "copied" | "failed">("idle");
  async function copy() {
    try {
      if (typeof navigator.clipboard === "undefined") throw new Error("no clipboard");
      await navigator.clipboard.writeText(value);
      setStatus("copied");
    } catch {
      setStatus("failed");
    }
  }
  return (
    <span className={styles.copy}>
      <code className={styles.value} title={value}>
        {status === "failed" ? value : shortHash(value)}
      </code>
      <button
        type="button"
        className={styles.button}
        aria-label={COPY.technical.versions.copyLabel(what)}
        onClick={() => {
          void copy();
        }}
      >
        {COPY.technical.versions.copy}
      </button>
      <span className={styles.status} aria-live="polite">
        {status === "copied" ? COPY.technical.versions.copied : status === "failed" ? COPY.technical.versions.copyFailed : ""}
      </span>
    </span>
  );
}

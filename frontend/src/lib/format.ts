// Number formatting. Nothing here rounds a value into a verdict.

/** The estimated risk as a whole percentage, with "<1%" and ">99%" at the edges. */
export function formatRisk(probability: number): string {
  if (probability < 0.01) return "<1%";
  if (probability > 0.99) return ">99%";
  return `${String(Math.round(probability * 100))}%`;
}

/** A token probability, shown to three significant figures rather than binned. */
export function formatProbability(probability: number): string {
  if (probability === 0) return "0%";
  const percent = probability * 100;
  if (percent >= 10) return `${percent.toFixed(1)}%`;
  if (percent >= 0.001) return `${String(Number(percent.toPrecision(3)))}%`;
  return `${percent.toExponential(2)}%`;
}

/** A group-level rate as a percentage to one decimal: 0.1831 → "18.3%". Display only. */
export function formatRate(rate: number): string {
  return `${(rate * 100).toFixed(1)}%`;
}

export function formatNats(value: number): string {
  return `${value.toFixed(2)} nats`;
}

export function formatElapsed(seconds: number): string {
  const whole = Math.max(0, Math.floor(seconds));
  if (whole < 60) return `${String(whole)} s`;
  return `${String(Math.floor(whole / 60))} min ${String(whole % 60).padStart(2, "0")} s`;
}

/** Whitespace made visible, for the token reader only. */
export function visibleWhitespace(text: string): string {
  return text
    .replace(/ /g, "␣")
    .replace(/\u00a0/g, "⍽")
    .replace(/\t/g, "⇥")
    .replace(/\r?\n/g, "⏎");
}

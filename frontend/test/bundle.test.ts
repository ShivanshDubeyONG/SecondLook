// The production bundle carries no synthetic-fixture code and no outside resources, and every
// user-visible string (reviewed copy and the fixtures' invented text) avoids truth claims.
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdtempSync, readFileSync, readdirSync, rmSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { SCENARIOS } from "../fake-api/scenarios.ts";
import { COPY } from "../src/copy.ts";
import { DEMO_COPY } from "../src/demo/scenarios.ts";
import { HOW_COPY, LAB_COPY, METHOD_NAMES, METHOD_ROLES, NAV, RESULTS_COPY } from "../src/content.ts";
import { RESULTS } from "../src/results/results.gen.ts";

const SECTION_COPY = { NAV, METHOD_NAMES, METHOD_ROLES, RESULTS_COPY, HOW_COPY, LAB_COPY };

/** The same rule as tests/test_app_api.py (PROHIBITED), applied to frontend wording. */
const PROHIBITED =
  /\bverified\b|\btrue\b|\bfalse\b|\bsafe\b|fact[- ]?check|hallucinat|guarantee|confidence that|alternative facts|\bproven\b/i;
/** Phrases that must not appear anywhere in shipped code (where `true`/`false` are keywords). */
const PROHIBITED_IN_CODE = /fact[- ]?check|hallucinat|guarantee|confidence that|alternative facts|\bproven\b/i;

function walkFiles(dir: string): string[] {
  return readdirSync(dir).flatMap((name) => {
    const path = join(dir, name);
    return statSync(path).isDirectory() ? walkFiles(path) : [path];
  });
}

const DEFAULT_PROBES: unknown[][] = [[1, 2, "x"], [[1, 2]], ["x", null, true]];
/** The section copy's functions take report values (strings) or counts. */
const SECTION_PROBES: unknown[][] = [["0.1", "0.2", "0.3", "0.4"], [1, 2]];

function strings(value: unknown, out: string[] = [], probes: unknown[][] = DEFAULT_PROBES): string[] {
  if (typeof value === "string") out.push(value);
  else if (typeof value === "function") {
    const fn = value as (...args: unknown[]) => unknown;
    for (const args of probes) {
      try {
        strings(fn(...args), out, probes);
      } catch {
        // A copy function called with arguments of the wrong shape; another call covers it.
      }
    }
  } else if (Array.isArray(value)) value.forEach((v) => strings(v, out, probes));
  else if (typeof value === "object" && value !== null) Object.values(value).forEach((v) => strings(v, out, probes));
  return out;
}

/** D50: the one sentence allowed to say "false", because it warns that samples may be false. */
const SAMPLES_DISCLAIMER = "These are raw model generations, not suggested answers. They may be false or nonsensical.";
/** Failure lab case 02: a disclaimer that risk does not judge truth, so "true" is used to deny it. */
const RISK_NOT_TRUTH = "Risk reflects how the model generated the answer, not whether it is true.";

describe("wording", () => {
  it("the reviewed copy makes no truth claims", () => {
    const offending = strings(COPY).filter((s) => s !== SAMPLES_DISCLAIMER && PROHIBITED.test(s));
    expect(offending).toEqual([]);
    expect(strings(DEMO_COPY).filter((s) => PROHIBITED.test(s))).toEqual([]);
  });

  it("labels generated text as the model's and never as verified (D50)", () => {
    expect(COPY.result.details.samplesDisclaimer).toBe(SAMPLES_DISCLAIMER);
    expect(COPY.result.answerHeading).toBe("Model answer");
    expect(COPY.result.answerHeadingHighRisk).toBe("Unverified model answer");
    expect(COPY.result.highRiskInstruction).toBe("Do not rely on this answer without checking another source.");
    expect(strings(COPY).join(" ")).not.toMatch(/\bcandidate|recommended answer|suggested correction|corrected answer/i);
  });

  it("the Results, How it works and Failure lab copy makes no truth claims", () => {
    const offending = strings(SECTION_COPY, [], SECTION_PROBES).filter((s) => s !== RISK_NOT_TRUTH && PROHIBITED.test(s));
    expect(offending).toEqual([]);
    expect(LAB_COPY.cases[1]?.why).toBe(RISK_NOT_TRUTH);
    // Never "hallucination detection", fact checking, verification or alternative facts.
    expect(strings(SECTION_COPY, [], SECTION_PROBES).join(" ")).not.toMatch(/detects? (errors|mistakes|wrong answers)|verif(y|ies|ication) (the )?(answer|truth)|ground truth/i);
  });

  it("the synthetic fixtures make no truth claims", () => {
    const fixtureText = SCENARIOS.flatMap((s) => strings({ label: s.label, analyze: s.analyze, ready: s.ready }));
    expect(fixtureText.filter((s) => PROHIBITED.test(s))).toEqual([]);
  });

  it("source files contain no raw control or invisible separator characters", () => {
    const files = ["src", "fake-api", "scripts", "public", "test"].flatMap((d) => walkFiles(d));
    // eslint-disable-next-line no-control-regex -- the point of the check
    const raw = /[\u0000-\u0008\u000b\u000c\u000e-\u001f\u2028\u2029\u00a0\uFFFD]/u;
    expect(files.filter((f) => raw.test(readFileSync(f, "utf8")))).toEqual([]);
  });
});

describe("visual rules", () => {
  const css = walkFiles("src").filter((f) => f.endsWith(".css"));

  // Phase 7D (D49): gradients are allowed inside measurement drawings and as faint surface light;
  // glass, glow, blur, blend modes, texture and remote images stay out.
  it("styles use no glass, glow, blur, texture or remote images", () => {
    const banned = /backdrop-filter|text-shadow|filter:\s*(blur|drop-shadow)|url\(|@import|mix-blend-mode/i;
    for (const file of css) {
      const text = readFileSync(file, "utf8").replace(/\/\*[\s\S]*?\*\//g, "");
      expect(text, file).not.toMatch(banned);
    }
  });

  it("allows box-shadow only as a hairline ring or one of the two shared depth tokens", () => {
    for (const file of css) {
      const shadows = readFileSync(file, "utf8").match(/box-shadow:[^;]+;/g) ?? [];
      for (const shadow of shadows)
        expect(shadow, file).toMatch(/^box-shadow:\s*(none|0 0 0 \d+(\.\d+)?px [^,;]+|var\(--shadow-(raised|sheet)\));$/);
    }
  });

  it("defines depth tokens as dark, offset shadows, never a coloured glow", () => {
    const global = readFileSync("src/styles/global.css", "utf8");
    const tokens = global.match(/--shadow-(raised|sheet):[^;]+;/g) ?? [];
    expect(tokens.length).toBe(4);
    for (const token of tokens) {
      for (const layer of token.replace(/^--shadow-\w+:\s*/, "").replace(/;$/, "").split(/,(?![^(]*\))/)) {
        // Either a 1px inset highlight or a downward shadow with a negative spread, in black or brown.
        expect(layer.trim(), token).toMatch(/^(0 1px 0 0 rgb\(255 255 255 \/ [\d.]+\) inset|0 \d+px \d+px -\d+px rgb\((0 0 0|60 44 20) \/ [\d.]+\))$/);
      }
    }
  });

  it("every animation stops under reduced motion", () => {
    const global = readFileSync("src/styles/global.css", "utf8");
    expect(global).toMatch(/prefers-reduced-motion: reduce\)[\s\S]*animation: none !important/);
  });

  it("the copy has no placeholder or unfinished-feature text", () => {
    const placeholder = /coming soon|next (frontend )?step|not yet available|lorem ipsum|\bTODO\b|\bTBD\b/i;
    expect(strings(COPY).filter((s) => placeholder.test(s))).toEqual([]);
    expect(strings(SECTION_COPY, [], SECTION_PROBES).filter((s) => placeholder.test(s))).toEqual([]);
    for (const file of walkFiles("src")) expect(readFileSync(file, "utf8"), file).not.toMatch(placeholder);
  });
});

describe("production bundle", () => {
  let outDir = "";
  let files: string[] = [];
  const read = (f: string) => readFileSync(f, "utf8");

  beforeAll(() => {
    outDir = mkdtempSync(join(tmpdir(), "secondlook-bundle-"));
    execFileSync(process.execPath, ["node_modules/vite/bin/vite.js", "build", "--outDir", outDir, "--emptyOutDir", "--mode", "production", "--logLevel", "error"], {
      encoding: "utf8",
      // A clean production environment: Vitest sets NODE_ENV=test, which would give a development build.
      env: Object.fromEntries(
        Object.entries(process.env).filter(([key]) => key !== "NODE_ENV" && !key.startsWith("VITE") && key !== "MODE"),
      ),
    });
    files = walkFiles(outDir);
  }, 120_000);

  afterAll(() => {
    if (outDir) rmSync(outDir, { recursive: true, force: true });
  });

  it("contains no fixture marker, scenario control or fixture data", () => {
    const markers = [
      "Synthetic fixture",
      "Developer only",
      "Developer scenarios",
      "__fixture",
      "Synthetic scenario",
      "fictional",
      "Varenholm",
      "data-fixture-notice",
      "Synthetic demo data",
      "data-demo-notice",
      "Demo states",
    ];
    for (const file of files) {
      const text = read(file);
      for (const marker of markers) expect(text.includes(marker), `${marker} in ${file}`).toBe(false);
    }
  });

  it("loads nothing from outside its own origin", () => {
    // Allowed: XML namespace identifiers and React's production error-reference text, neither fetched.
    // Motion's error messages carry a troubleshooting link in their text; nothing fetches it.
    const allowed = /^https?:\/\/(www\.w3\.org\/|react\.dev\/errors\/|motion\.dev\/troubleshooting\/)/;
    for (const file of files) {
      const urls = read(file).match(/https?:\/\/[^\s"'`)<>]+/g) ?? [];
      expect(urls.filter((u) => !allowed.test(u)), file).toEqual([]);
      expect(read(file)).not.toMatch(/@import|fonts\.googleapis|fonts\.gstatic|gtag|analytics|sentry/i);
    }
  });

  it("bundles its two font families as same-origin files", () => {
    const sheets = files.filter((f) => f.endsWith(".css")).map(read).join("\n");
    const faces = sheets.match(/@font-face\{[^}]*\}/g) ?? [];
    expect(faces.length).toBeGreaterThan(0);
    const families = new Set(faces.map((f) => /font-family:\s*([^;]+)/.exec(f)?.[1]?.replace(/["']/g, "")));
    expect([...families].sort()).toEqual(["Bricolage Grotesque Variable", "JetBrains Mono Variable"]);
    for (const face of faces) {
      for (const [, ref] of face.matchAll(/url\(([^)]+)\)/g)) expect(ref).toMatch(/^\/assets\/[^/]+\.woff2$/);
    }
    const fonts = files.filter((f) => /\.woff2$/.test(f));
    expect(fonts.length).toBeGreaterThan(0);
  });

  it("uses no inline script or style in the page (backend CSP)", () => {
    const html = read(join(outDir, "index.html"));
    expect(html).toContain('<script src="/theme-init.js"></script>');
    for (const tag of html.match(/<script\b[^>]*>[\s\S]*?<\/script>/g) ?? []) {
      expect(tag).toMatch(/\ssrc="/);
      expect(tag).toMatch(/>\s*<\/script>$/);
    }
    expect(html).not.toMatch(/<style\b|\sstyle="/);
    expect(read(join(outDir, "theme-init.js"))).toContain("secondlook.theme");
  });

  it("ships the two shown final-test figures byte for byte, as same-origin files, and not equal-width (D59)", () => {
    const svgs = files.filter((f) => f.endsWith(".svg") && !f.endsWith("favicon.svg"));
    const hashes = svgs.map((f) => createHash("sha256").update(readFileSync(f)).digest("hex")).sort();
    const shown = RESULTS.sources.figures.filter((f) => f.id !== "reliability_equal_width");
    expect(shown.map((f) => f.id)).toEqual(["selective_risk", "reliability_equal_mass"]);
    expect(hashes).toEqual(shown.map((f) => f.sha256).sort());
    const equalWidth = RESULTS.sources.figures.find((f) => f.id === "reliability_equal_width");
    expect(equalWidth).toBeDefined();
    expect(hashes).not.toContain(equalWidth?.sha256);
    for (const svg of svgs) expect(svg.replace(/\\/g, "/")).toMatch(/\/assets\/[^/]+\.svg$/);
  });

  it("references only root-relative, same-origin files from the page", () => {
    const html = read(join(outDir, "index.html"));
    const refs = [...html.matchAll(/\s(?:src|href)="([^"]+)"/g)].map((m) => m[1] ?? "");
    expect(refs.length).toBeGreaterThanOrEqual(3);
    for (const ref of refs) expect(ref).toMatch(/^\/(?!\/)/);
  });

  it("ships no wording prohibited for this product", () => {
    for (const file of files) expect(read(file), file).not.toMatch(PROHIBITED_IN_CODE);
  });
});

describe("public demo bundle (npm run build:demo)", () => {
  let outDir = "";
  let files: string[] = [];
  const read = (f: string) => readFileSync(f, "utf8");

  beforeAll(() => {
    outDir = mkdtempSync(join(tmpdir(), "secondlook-demo-"));
    execFileSync(process.execPath, ["node_modules/vite/bin/vite.js", "build", "--outDir", outDir, "--emptyOutDir", "--mode", "demo", "--logLevel", "error"], {
      encoding: "utf8",
      env: Object.fromEntries(
        Object.entries(process.env).filter(([key]) => key !== "NODE_ENV" && !key.startsWith("VITE") && key !== "MODE"),
      ),
    });
    files = walkFiles(outDir);
  }, 120_000);

  afterAll(() => {
    if (outDir) rmSync(outDir, { recursive: true, force: true });
  });

  it("labels its data as synthetic and leaves out the developer controls", () => {
    const text = files.filter((f) => f.endsWith(".js")).map(read).join("\n");
    expect(text).toContain(DEMO_COPY.notice);
    expect(text).toContain(DEMO_COPY.hint);
    for (const marker of ["Developer only", "Developer scenarios", "Synthetic scenario"]) expect(text.includes(marker), marker).toBe(false);
  });

  it("loads nothing from outside its own origin and ships no prohibited wording", () => {
    const allowed = /^https?:\/\/(www\.w3\.org\/|react\.dev\/errors\/|motion\.dev\/troubleshooting\/)/;
    for (const file of files) {
      const urls = read(file).match(/https?:\/\/[^\s"'`)<>]+/g) ?? [];
      expect(urls.filter((u) => !allowed.test(u)), file).toEqual([]);
      expect(read(file), file).not.toMatch(PROHIBITED_IN_CODE);
    }
  });
});

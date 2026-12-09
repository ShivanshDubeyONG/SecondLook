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

describe("wording", () => {
  it("the reviewed copy makes no truth claims", () => {
    const offending = strings(COPY).filter((s) => PROHIBITED.test(s));
    expect(offending).toEqual([]);
  });

  it("the Results, How it works and Failure lab copy makes no truth claims", () => {
    const offending = strings(SECTION_COPY, [], SECTION_PROBES).filter((s) => PROHIBITED.test(s));
    expect(offending).toEqual([]);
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

  it("styles use no gradients, glass, glow, blur, texture or remote images", () => {
    const banned = /gradient\(|backdrop-filter|text-shadow|filter:\s*(blur|drop-shadow)|url\(|@import|mix-blend-mode/i;
    for (const file of css) {
      const text = readFileSync(file, "utf8").replace(/\/\*[\s\S]*?\*\//g, "");
      expect(text, file).not.toMatch(banned);
    }
  });

  it("allows box-shadow only as an unblurred hairline ring", () => {
    for (const file of css) {
      const shadows = readFileSync(file, "utf8").match(/box-shadow:[^;]+;/g) ?? [];
      for (const shadow of shadows) expect(shadow, file).toMatch(/^box-shadow:\s*(none|0 0 0 \d+(\.\d+)?px [^,;]+);$/);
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
    ];
    for (const file of files) {
      const text = read(file);
      for (const marker of markers) expect(text.includes(marker), `${marker} in ${file}`).toBe(false);
    }
  });

  it("loads nothing from outside its own origin", () => {
    // Allowed: XML namespace identifiers and React's production error-reference text, neither fetched.
    const allowed = /^https?:\/\/(www\.w3\.org\/|react\.dev\/errors\/)/;
    for (const file of files) {
      const urls = read(file).match(/https?:\/\/[^\s"'`)<>]+/g) ?? [];
      expect(urls.filter((u) => !allowed.test(u)), file).toEqual([]);
      expect(read(file)).not.toMatch(/@font-face|@import|fonts\.googleapis|gtag|analytics|sentry/i);
    }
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

  it("ships the three tracked final-test figures byte for byte, as same-origin files", () => {
    const svgs = files.filter((f) => f.endsWith(".svg"));
    const hashes = svgs.map((f) => createHash("sha256").update(readFileSync(f)).digest("hex")).sort();
    expect(hashes).toEqual(RESULTS.sources.figures.map((f) => f.sha256).sort());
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

// Captures the visual-review screenshots (e2e/visual-review.spec.ts) into the git-ignored
// visual-review/<pass>/ folder: `npm run visual:review -- <pass-name>`. Synthetic fixtures only.
import { spawnSync } from "node:child_process";

const pass = process.argv[2] ?? "latest";
const run = spawnSync(process.execPath, ["node_modules/@playwright/test/cli.js", "test", "e2e/visual-review.spec.ts"], {
  stdio: "inherit",
  env: { ...process.env, VR_CAPTURE: "1", VR_PASS: pass },
});
process.exit(run.status ?? 1);

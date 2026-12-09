// Starts the synthetic fake API and the Vite dev server together, both on 127.0.0.1.
// Ctrl+C (or either process exiting) stops both. Development preview only.
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";

const cwd = fileURLToPath(new URL("..", import.meta.url));
const env = {
  ...process.env,
  SECONDLOOK_FAKE_API_PORT: process.env.SECONDLOOK_FAKE_API_PORT ?? "8799",
  SECONDLOOK_FRONTEND_PORT: process.env.SECONDLOOK_FRONTEND_PORT ?? "5173",
};
const children = [
  spawn(process.execPath, ["fake-api/server.ts"], { cwd, env, stdio: "inherit" }),
  spawn(process.execPath, ["node_modules/vite/bin/vite.js"], { cwd, env, stdio: "inherit" }),
];

let stopping = false;
function stop(code) {
  if (stopping) return;
  stopping = true;
  for (const child of children) if (child.exitCode === null) child.kill();
  process.exitCode = code;
}
for (const child of children) child.on("exit", (code) => stop(code ?? 0));
process.on("SIGINT", () => stop(0));
process.on("SIGTERM", () => stop(0));

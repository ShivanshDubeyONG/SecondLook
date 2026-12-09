// Starts the Vite dev server against the real local SecondLook backend instead of the fake API.
// It does not start the backend (that loads the models): run `.venv\Scripts\python.exe -m
// secondlook.app` from the repository root first. Both stay on 127.0.0.1.
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";

const cwd = fileURLToPath(new URL("..", import.meta.url));
const api = process.env.SECONDLOOK_API_URL ?? "http://127.0.0.1:8765";
const env = {
  ...process.env,
  VITE_SECONDLOOK_BACKEND: "real",
  SECONDLOOK_API_URL: api,
  SECONDLOOK_FRONTEND_PORT: process.env.SECONDLOOK_FRONTEND_PORT ?? "5173",
};

try {
  const health = await fetch(`${api}/v1/health`);
  console.log(`SecondLook backend at ${api}: HTTP ${String(health.status)}`);
} catch {
  console.log(`SecondLook backend not reachable at ${api}. Start it from the repository root with .venv\\Scripts\\python.exe -m secondlook.app`);
  console.log("The page will say the server is not reachable until it is running.");
}

const vite = spawn(process.execPath, ["node_modules/vite/bin/vite.js"], { cwd, env, stdio: "inherit" });
vite.on("exit", (code) => {
  process.exitCode = code ?? 0;
});
process.on("SIGINT", () => vite.kill());
process.on("SIGTERM", () => vite.kill());

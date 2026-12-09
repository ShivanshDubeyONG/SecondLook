import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// Development only. `npm run dev` proxies /v1 to the synthetic fake API (fake-api/server.ts);
// `npm run dev:real` proxies /v1 to the real local SecondLook backend (python -m secondlook.app).
// Either way the browser talks only to this origin: the backend sends no CORS headers, and the
// forwarded Host header (127.0.0.1:<port>) passes its loopback-only Host check.
const REAL = process.env.VITE_SECONDLOOK_BACKEND === "real";
const FAKE_API = `http://127.0.0.1:${process.env.SECONDLOOK_FAKE_API_PORT ?? "8799"}`;
const REAL_API = process.env.SECONDLOOK_API_URL ?? "http://127.0.0.1:8765";
if (REAL && !/^http:\/\/(127\.0\.0\.1|localhost):\d+$/.test(REAL_API)) {
  throw new Error(`SECONDLOOK_API_URL must be a loopback http://127.0.0.1:<port> address, not ${REAL_API}`);
}

export default defineConfig({
  plugins: [react()],
  server: {
    host: "127.0.0.1",
    port: Number(process.env.SECONDLOOK_FRONTEND_PORT ?? "5173"),
    strictPort: true,
    proxy: REAL ? { "/v1": REAL_API } : { "/v1": FAKE_API, "/__fixture": FAKE_API },
  },
  preview: { host: "127.0.0.1", port: 4173, strictPort: true },
  build: { target: "es2022", sourcemap: false, assetsInlineLimit: 0 },
  test: {
    environment: "jsdom",
    setupFiles: ["./test/setup.ts"],
    include: ["src/**/*.test.{ts,tsx}", "test/**/*.test.{ts,tsx}"],
    css: { modules: { classNameStrategy: "non-scoped" } },
    testTimeout: 20000,
  },
});

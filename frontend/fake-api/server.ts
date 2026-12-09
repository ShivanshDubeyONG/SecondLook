// Development-only fake API server: loopback only, no external network, synthetic fixtures.
// Run with `node fake-api/server.ts` (Node's built-in TypeScript type stripping).
import { createServer } from "node:http";
import { createFakeApi } from "./handler.ts";

const HOST = "127.0.0.1";
const PORT = Number(process.env.SECONDLOOK_FAKE_API_PORT ?? "8799");
const SECURITY_HEADERS: Record<string, string> = {
  "content-security-policy": "default-src 'none'; frame-ancestors 'none'",
  "x-content-type-options": "nosniff",
  "referrer-policy": "no-referrer",
  "cache-control": "no-store",
};

const api = createFakeApi(process.env.SECONDLOOK_FIXTURE_SCENARIO);

const server = createServer((req, res) => {
  const chunks: Buffer[] = [];
  let size = 0;
  req.on("data", (chunk: Buffer) => {
    size += chunk.length;
    if (size > 16_384) req.destroy();
    else chunks.push(chunk);
  });
  req.on("end", () => {
    const url = new URL(req.url ?? "/", `http://${HOST}`);
    const response = api.handle({
      method: req.method ?? "GET",
      path: url.pathname,
      query: url.search,
      contentType: req.headers["content-type"],
      body: Buffer.concat(chunks).toString("utf8"),
    });
    if (response.kind === "drop") {
      req.socket.destroy();
      return;
    }
    const send = () => {
      if (res.destroyed) return;
      if (response.kind === "empty") {
        res.writeHead(response.status, SECURITY_HEADERS).end();
        return;
      }
      const payload = JSON.stringify(response.body);
      res
        .writeHead(response.status, {
          ...SECURITY_HEADERS,
          "content-type": "application/json",
          "content-length": Buffer.byteLength(payload),
        })
        .end(payload);
    };
    if (response.kind === "json" && response.delayMs > 0) {
      const timer = setTimeout(send, response.delayMs);
      res.on("close", () => {
        clearTimeout(timer);
      });
    } else {
      send();
    }
  });
});

server.listen(PORT, HOST, () => {
  console.log(
    `SecondLook fake API (synthetic fixtures) on http://${HOST}:${String(PORT)} — scenario "${api.scenario.id}"`,
  );
});

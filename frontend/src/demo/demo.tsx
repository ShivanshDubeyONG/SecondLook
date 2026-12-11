// PUBLIC DEMO ONLY. Loaded by main.tsx when the page is built with `npm run build:demo`
// (Vite mode "demo"); never part of the local application's bundle (test/bundle.test.ts checks).
// There is no backend and no model here: every /v1 request is answered in the browser by the
// synthetic fake API (fake-api/handler.ts), and every value on the page is invented.
import type { DevHooks } from "../App.tsx";
import { createFakeApi } from "../../fake-api/handler.ts";
import { DEFAULT_DEMO_SCENARIO, DEMO_COPY, demoScenarios, scenarioFromSearch } from "./scenarios.ts";
import styles from "../dev/devtools.module.css";

type FakeApi = ReturnType<typeof createFakeApi>;

function requestUrl(input: RequestInfo | URL): URL {
  const raw = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
  return new URL(raw, window.location.href);
}

/** Answer same-origin /v1 requests from the fake API; pass everything else to the browser. */
export function installDemoFetch(api: FakeApi, base: typeof fetch = window.fetch.bind(window)): typeof fetch {
  const demoFetch: typeof fetch = async (input, init) => {
    const url = requestUrl(input);
    if (url.origin !== window.location.origin || !url.pathname.startsWith("/v1/")) return base(input, init);
    const headers = new Headers(init?.headers);
    const response = api.handle({
      method: (init?.method ?? "GET").toUpperCase(),
      path: url.pathname,
      query: url.search,
      contentType: headers.get("content-type") ?? undefined,
      body: typeof init?.body === "string" ? init.body : undefined,
    });
    // "Backend unreachable": the request fails the way a dropped connection does.
    if (response.kind === "drop") throw new TypeError("Failed to fetch");
    if (response.kind === "empty") return new Response(null, { status: response.status });
    if (response.delayMs > 0) await new Promise((resolve) => setTimeout(resolve, response.delayMs));
    return new Response(JSON.stringify(response.body), {
      status: response.status,
      headers: { "content-type": "application/json" },
    });
  };
  window.fetch = demoFetch;
  return demoFetch;
}

function DemoNotice() {
  return (
    <p className={styles.notice} data-demo-notice="">
      {DEMO_COPY.notice}
    </p>
  );
}

function DemoPanel({ scenario }: { scenario: string }) {
  return (
    <aside className={styles.panel} aria-label={DEMO_COPY.panelLabel} data-demo-panel="">
      <span className={styles.tag}>{DEMO_COPY.tag}</span>
      <label className={styles.field}>
        <span>{DEMO_COPY.select}</span>
        <select
          value={scenario}
          onChange={(event) => {
            const params = new URLSearchParams(window.location.search);
            params.set("state", event.target.value);
            window.location.search = params.toString();
          }}
        >
          {demoScenarios().map((s) => (
            <option key={s.id} value={s.id}>
              {s.label}
            </option>
          ))}
        </select>
      </label>
      <span className={styles.hint}>{DEMO_COPY.hint}</span>
    </aside>
  );
}

export function loadDemoHooks(search: string = window.location.search): DevHooks {
  const scenario = scenarioFromSearch(search) ?? DEFAULT_DEMO_SCENARIO;
  const api = createFakeApi(scenario.id);
  installDemoFetch(api);
  return {
    panel: <DemoPanel scenario={scenario.id} />,
    notice: <DemoNotice />,
    ...(scenario.initialQuestion !== undefined ? { initialQuestion: scenario.initialQuestion } : {}),
  };
}

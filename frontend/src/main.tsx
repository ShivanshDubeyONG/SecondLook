import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App.tsx";
// Fonts are bundled from local packages (no font CDN): Bricolage Grotesque with all its standard
// axes (weight, width and optical size; the condensed width is the poster voice) for the interface
// and display, JetBrains Mono for measured values.
import "@fontsource-variable/bricolage-grotesque/standard.css";
import "@fontsource-variable/jetbrains-mono/index.css";
import "./styles/global.css";

const container = document.getElementById("root");
if (!container) throw new Error("missing #root");
const root = createRoot(container);

async function start() {
  // Public demo only (npm run build:demo, Vite mode "demo"): the synthetic fake API answers in the
  // browser and a demo bar labels every value as synthetic. In the local application's build the
  // mode is "production", so this branch and the demo module are removed from the bundle.
  if (import.meta.env.MODE === "demo") {
    const { loadDemoHooks } = await import("./demo/demo.tsx");
    root.render(
      <StrictMode>
        <App dev={loadDemoHooks()} />
      </StrictMode>,
    );
    return;
  }
  // Development only: the synthetic-scenario controls, for the fake API. `import.meta.env.DEV` is
  // false in a production build, so this branch and the dev module are removed from the bundle.
  // Against the real backend (npm run dev:real) the scenario tools are left out.
  if (import.meta.env.DEV && import.meta.env.VITE_SECONDLOOK_BACKEND !== "real") {
    const { loadDevHooks } = await import("./dev/devtools.tsx");
    const dev = await loadDevHooks();
    root.render(
      <StrictMode>
        <App dev={dev} />
      </StrictMode>,
    );
    return;
  }
  root.render(
    <StrictMode>
      <App />
    </StrictMode>,
  );
}

void start();

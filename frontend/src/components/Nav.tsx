// Section navigation: four in-page areas addressed by URL fragment. Links, so they work with the
// keyboard, middle-click and Back/Forward; aria-current marks the area being shown.
import { NAV } from "../content.ts";
import { VIEWS, type View } from "../lib/views.ts";
import styles from "./Nav.module.css";

export function Nav({ view, onView }: { view: View; onView: (view: View) => void }) {
  return (
    <nav className={styles.nav} aria-label={NAV.label}>
      <ul className={styles.list}>
        {VIEWS.map((id) => (
          <li key={id}>
            <a
              className={styles.link}
              href={`#${id}`}
              aria-current={view === id ? "page" : undefined}
              onClick={(event) => {
                if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || event.button !== 0) return;
                event.preventDefault();
                onView(id);
              }}
            >
              {NAV.items[id]}
            </a>
          </li>
        ))}
      </ul>
    </nav>
  );
}

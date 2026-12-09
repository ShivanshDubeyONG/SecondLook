// Theme: three radio options shown as small drawn icons, each with its text name for assistive
// technology and as a tooltip.
import { COPY } from "../copy.ts";
import { THEME_SETTINGS, type ThemeSetting } from "../lib/theme.ts";
import styles from "./ThemeControl.module.css";

function Icon({ setting }: { setting: ThemeSetting }) {
  return (
    <svg className={styles.icon} viewBox="0 0 20 20" aria-hidden="true" focusable="false">
      {setting === "light" && (
        <>
          <circle cx="10" cy="10" r="3.4" />
          <path d="M10 2.5v2M10 15.5v2M2.5 10h2M15.5 10h2M4.7 4.7l1.4 1.4M13.9 13.9l1.4 1.4M4.7 15.3l1.4-1.4M13.9 6.1l1.4-1.4" />
        </>
      )}
      {setting === "dark" && <path d="M15.5 12.2A6 6 0 0 1 7.8 4.5a6 6 0 1 0 7.7 7.7Z" />}
      {setting === "system" && (
        <>
          <rect x="3" y="4" width="14" height="9.5" rx="1.5" />
          <path d="M7.5 16.5h5" />
        </>
      )}
    </svg>
  );
}

export function ThemeControl({ value, onChange }: { value: ThemeSetting; onChange: (setting: ThemeSetting) => void }) {
  return (
    <fieldset className={styles.control}>
      <legend className="sr-only">{COPY.theme.legend}</legend>
      {THEME_SETTINGS.map((setting) => (
        <label key={setting} className={styles.option} title={COPY.theme[setting]}>
          <input
            type="radio"
            name="theme"
            value={setting}
            checked={value === setting}
            onChange={() => {
              onChange(setting);
            }}
            className={styles.input}
          />
          <span className={styles.face}>
            <Icon setting={setting} />
            <span className="sr-only">{COPY.theme[setting]}</span>
          </span>
        </label>
      ))}
    </fieldset>
  );
}

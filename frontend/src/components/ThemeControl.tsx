import { COPY } from "../copy.ts";
import { THEME_SETTINGS, type ThemeSetting } from "../lib/theme.ts";
import { Segmented } from "./Segmented.tsx";

export function ThemeControl({
  value,
  onChange,
}: {
  value: ThemeSetting;
  onChange: (setting: ThemeSetting) => void;
}) {
  return (
    <Segmented
      legend={COPY.theme.legend}
      hideLegend
      name="theme"
      value={value}
      options={THEME_SETTINGS.map((setting) => ({ value: setting, label: COPY.theme[setting] }))}
      onChange={onChange}
    />
  );
}

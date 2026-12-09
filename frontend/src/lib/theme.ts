// Theme preference: the only value this frontend stores. public/theme-init.js applies the same
// rule before first paint; keep both in step.
export type ThemeSetting = "system" | "light" | "dark";
export const THEME_KEY = "secondlook.theme";
export const THEME_SETTINGS: readonly ThemeSetting[] = ["system", "light", "dark"];

export function readThemeSetting(storage: Storage = localStorage): ThemeSetting {
  try {
    const value = storage.getItem(THEME_KEY);
    return value === "light" || value === "dark" ? value : "system";
  } catch {
    return "system";
  }
}

export function writeThemeSetting(setting: ThemeSetting, storage: Storage = localStorage): void {
  try {
    if (setting === "system") storage.removeItem(THEME_KEY);
    else storage.setItem(THEME_KEY, setting);
  } catch {
    // Storage can be unavailable (private mode); the choice then lasts for this page only.
  }
}

export function systemPrefersLight(): boolean {
  return typeof matchMedia === "function" && matchMedia("(prefers-color-scheme: light)").matches;
}

export function resolveTheme(setting: ThemeSetting): "light" | "dark" {
  if (setting === "system") return systemPrefersLight() ? "light" : "dark";
  return setting;
}

export function applyTheme(setting: ThemeSetting, root: HTMLElement = document.documentElement): void {
  root.dataset.theme = resolveTheme(setting);
  root.dataset.themeSetting = setting;
}

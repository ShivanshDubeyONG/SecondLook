// Applies the saved theme before first paint. External file: the backend's Content-Security-Policy
// forbids inline scripts. Mirrors src/lib/theme.ts (key "secondlook.theme"; dark unless the
// system prefers light).
(function () {
  var setting = "system";
  try {
    var saved = window.localStorage.getItem("secondlook.theme");
    if (saved === "light" || saved === "dark") setting = saved;
  } catch {
    setting = "system";
  }
  var prefersLight =
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-color-scheme: light)").matches;
  var root = document.documentElement;
  root.setAttribute("data-theme", setting === "system" ? (prefersLight ? "light" : "dark") : setting);
  root.setAttribute("data-theme-setting", setting);
})();

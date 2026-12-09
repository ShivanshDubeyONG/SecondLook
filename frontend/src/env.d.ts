// Development-only switch set by scripts/dev-real.mjs: "real" proxies /v1 to the local SecondLook
// backend and leaves the synthetic-scenario tools out. Unset in production builds.
interface ImportMetaEnv {
  readonly VITE_SECONDLOOK_BACKEND?: string;
}

import js from "@eslint/js";
import jsxA11y from "eslint-plugin-jsx-a11y";
import reactHooks from "eslint-plugin-react-hooks";
import globals from "globals";
import tseslint from "typescript-eslint";

export default tseslint.config(
  { ignores: ["dist", "dist-demo", "coverage", "node_modules", "visual-review", "src/api/schema.gen.ts"] },
  js.configs.recommended,
  ...tseslint.configs.strictTypeChecked,
  {
    languageOptions: {
      parserOptions: { projectService: true, tsconfigRootDir: import.meta.dirname },
    },
    rules: {
      "@typescript-eslint/restrict-template-expressions": ["error", { allowNumber: true }],
    },
  },
  reactHooks.configs.flat["recommended-latest"],
  { files: ["src/**/*.tsx"], ...jsxA11y.flatConfigs.strict },
  { files: ["src/**/*.{ts,tsx}"], languageOptions: { globals: globals.browser } },
  {
    files: ["fake-api/**/*.ts", "test/**/*.ts", "e2e/**/*.ts", "vite.config.ts", "playwright.config.ts", "scripts/**/*.mjs", "*.js"],
    languageOptions: { globals: globals.node },
  },
  { files: ["**/*.{js,mjs}", "public/**/*.js"], ...tseslint.configs.disableTypeChecked },
  { files: ["public/**/*.js"], languageOptions: { globals: globals.browser } },
);

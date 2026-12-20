import { defineConfig } from "eslint/config";
import eslintPluginAstro from "eslint-plugin-astro";
import tseslint from "typescript-eslint";

export default defineConfig(
  { ignores: ["dist/**", ".claude/worktrees/**", ".astro/**", "playwright-report/**", "test-results/**", "coverage/**"] },
  ...tseslint.configs.recommended,
  ...eslintPluginAstro.configs.recommended,
  ...eslintPluginAstro.configs["jsx-a11y-strict"],
  {
    files: ["**/*.astro"],
    // Labelled scroll regions need keyboard focus to pan wide tables and long previews.
    rules: { "astro/jsx-a11y/no-noninteractive-tabindex": ["error", { roles: ["region"] }] },
  },
  // Type-aware rules for .ts files (astro-eslint-parser cannot use projectService; .astro files keep the
  // recommended rules).
  {
    files: ["**/*.ts"],
    ignores: ["**/*.astro/*.ts"],
    extends: [tseslint.configs.recommendedTypeChecked],
    languageOptions: { parserOptions: { projectService: true, tsconfigRootDir: import.meta.dirname } },
    rules: {
      "@typescript-eslint/no-floating-promises": "error",
      "@typescript-eslint/no-misused-promises": "error",
    },
  },
  {
    rules: {
      eqeqeq: ["error", "smart"],
      "no-var": "error",
      "prefer-const": "error",
      // Only JSON-LD is written with set:html, through serializeJsonLd.
      "astro/no-set-html-directive": "off",
      "max-lines": ["error", { max: 400, skipBlankLines: true, skipComments: true }],
      complexity: ["error", 14],
    },
  },
);

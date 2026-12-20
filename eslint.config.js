import { defineConfig } from "eslint/config";
import eslintPluginAstro from "eslint-plugin-astro";
import tseslint from "typescript-eslint";

const typed = [tseslint.configs.strictTypeChecked, tseslint.configs.stylisticTypeChecked];
// The same rules without the typescript-eslint parser, which would replace astro-eslint-parser on .astro files.
const typedRuleSet = Object.assign({}, ...typed.flat().map((config) => config.rules ?? {}));
const typedRules = {
  // noUncheckedIndexedAccess makes `!` the marker for an index already bounds-checked (~430 in src);
  // replacing each with a runtime check or a fallback would add branches without catching bugs.
  "@typescript-eslint/no-non-null-assertion": "off",
  // Every hit is a deliberate runtime check the types cannot see: abort and connection flags re-read after an
  // await, browser feature detection, and validation of fetched release data whose cast type is optimistic.
  "@typescript-eslint/no-unnecessary-condition": "off",
  // Empty dataset strings are absent values, so `||` on strings is intended.
  "@typescript-eslint/prefer-nullish-coalescing": ["error", { ignorePrimitives: { string: true } }],
  // Empty arrow functions are intentional no-op stubs and callbacks.
  "@typescript-eslint/no-empty-function": ["error", { allow: ["arrowFunctions"] }],
  // Numbers format predictably in templates; null, undefined, booleans and objects stay flagged.
  "@typescript-eslint/restrict-template-expressions": [
    "error",
    { allowNumber: true, allowAny: false, allowBoolean: false, allowNullish: false, allowRegExp: false, allowNever: false },
  ],
};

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
  // Type-aware rules for .ts files and .astro frontmatter.
  {
    files: ["**/*.ts"],
    ignores: ["**/*.astro/*.ts"],
    extends: typed,
    languageOptions: { parserOptions: { projectService: true, tsconfigRootDir: import.meta.dirname } },
    rules: typedRules,
  },
  // astro-eslint-parser does not support projectService (it falls back to `project: true`), so .astro files name the
  // tsconfig. <script> blocks reach ESLint as virtual *.astro/*.ts files that are not on disk, so no TypeScript
  // program can include them; with `project` set their messages are silently dropped, so they keep the untyped rules.
  {
    files: ["**/*.astro"],
    languageOptions: {
      parserOptions: { project: "./tsconfig.json", tsconfigRootDir: import.meta.dirname, extraFileExtensions: [".astro"] },
    },
    rules: {
      ...typedRuleSet,
      ...typedRules,
      // The TypeScript program sees an .astro template's elements as untyped, so every expression returning markup
      // is reported as unsafe; the template itself is type-checked by `astro check`.
      "@typescript-eslint/no-unsafe-argument": "off",
      "@typescript-eslint/no-unsafe-assignment": "off",
      "@typescript-eslint/no-unsafe-call": "off",
      "@typescript-eslint/no-unsafe-member-access": "off",
      "@typescript-eslint/no-unsafe-return": "off",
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

# Check a change to Explorer

For a real corpus, use [the release setup](../README.md#run-locally). For repeatable tests, the [CI workflow](../.github/workflows/ci.yml) builds a small synthetic dataset. Never publish it or use it as evidence.

## Run the browser tests

From a checkout with Node.js 22.22 or a later 22.x release, or Node.js 24.8 or newer, run

```sh
npm ci
node scripts/demo.mjs
```

The script prints two settings for a new temporary directory. Use them in a separate checkout’s `.env`, or set both in the current shell to override your real release without editing `.env`. If the directory expires, run the script again.

```sh
npx playwright install chromium
npm run check
```

This runs lint, type checking, unit tests, the static build with its internal link check, HTML validation, size checks and browser tests. CI also audits the runtime dependencies for high-severity advisories. The build replaces `dist/`. Run `npm run preview` and search **Signs** for `MU USZ SA` to check the result manually. Expect two photo readings and three text records. The external links and images are placeholders.

# Check a change to Explorer

For a real corpus, use [the release setup](../website/README.md#run-locally). For repeatable tests, the [CI workflow](../.github/workflows/ci.yml) builds a small synthetic dataset. Never publish it or use it as evidence.

## Test the website

From `website/`, install dependencies with Node.js 24.16 or later in the 24.x series and create a temporary test collection.

```sh
npm ci
node scripts/demo.mjs
```

Copy the two printed settings into `website/.env` in a clean checkout. If you already use a full release, set those variables in the current shell instead. Run `npm run dev` for an interactive preview. Search **Signs** for `MU USZ SA` to find two photo readings and three text records. External links and images are placeholders.

Stop the development server before running the full checks.

```sh
npx playwright install chromium
npm run check
```

This replaces `dist/` and runs lint, type checks, unit tests, a static build, link and HTML validation, size checks and browser tests.

## Test the browser Reader

The Reader shares the website’s photo controls. Install the website dependencies first. From the repository root, run

```sh
npm --prefix website ci
npm --prefix browser-reader ci --ignore-scripts
npm --prefix browser-reader test
```

These tests work without model weights. To try a real photograph, [build the Reader](../browser-reader/README.md#build). Set `CUNEIFORM_BROWSER_DIR` to the absolute path of `browser-reader/dist` before running the website checks to include the Reader page.

## Check the research record

Run `python -m tools.check_notebook` from the repository root with Python 3.12. It checks the links between findings and sources and recalculates the progress chart from per-tablet results. The [early runs](../notebook/history.tsv) use several different sets, so compare runs within one set. Follow the [Reader](../reader/README.md) instructions for inference or [assemble the research package](../research/README.md) to run recognition tests. The workflow lists the exact dependency groups and test commands for each.

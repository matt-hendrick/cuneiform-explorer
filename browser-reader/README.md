# Browser Reader

[Read a tablet photograph](https://cuneiformexplorer.org/read/) without installing software. Your photograph and reading stay in your browser. The first reading downloads about 390 MB and needs several GB of free memory.

## Read and check a surface

1. Choose a still JPEG, PNG or WebP photograph up to 16 megapixels and 32 MB. Use an upright view. Use **Adjust crop** to read a missed area. Drag the corners around the writing, choose **Use crop**, then **Read photo**. The original and its readings remain available. A new crop replaces the previous custom crop.
2. Select the period and choose **Read photo**. If two faces appear, select the surface you want to read.
3. Check the signs against the photograph as words appear. Select a sign to locate it when positions are available. The colours estimate how often similar sign predictions were correct. They say nothing about placement, which can be off by a line or more.
4. Check names and quantities before copying. An ellipsis marks a gap in the words. **Copy signs** and **Copy words** copy the two readings separately.

The browser reads one surface at a time across nine periods. Use the [desktop Reader](../reader/) for ATF export, edge strips, alternate column layouts or high-resolution retries.

## Find similar texts on Explorer

Choose **Find similar texts** to compare the current surface with editions and photo readings. Select a line number to return to the shared signs on your photograph. Open a record to check the other text. A shared formula can occur on unrelated tablets.

The counts show how many distinct three-sign sequences match out of those checked. Longer and rarer matches carry more weight. For long readings the Reader samples up to 36 sequences. The comparison runs locally and downloads index files selected by the signs. Skip this optional step if those requests could reveal sensitive information.

## Build

Use Node.js 24.16 or later in the 24.x series, uv and Python 3.12. Download the [Reader 1.0 ONNX models](https://cuneiformexplorer.org/reader/) and save `cuneiform-release-1.0.zip` in the repository root. From `browser-reader/`, run

```sh
npm --prefix ../website ci
npm ci --ignore-scripts
npm test
uv sync --directory ../reader --locked --python 3.12 --no-default-groups --group portable
uv run --project ../reader --no-sync python export_periods.py ../cuneiform-release-1.0.zip assets
uv run --project ../reader --no-sync python export_words.py ../cuneiform-release-1.0.zip assets
npm run build -- --periods=ach,lb,mb,na,nb,oa,oakk,ob,ur3
python -m http.server 8080 --bind 127.0.0.1 --directory dist
```

Install the website dependencies first because the Reader shares [Explorer’s photo controls](../website/src/client/photo-panel.ts).

Open http://127.0.0.1:8080/ in a recent desktop browser. For an Ur III-only trial omit the periods argument. Use a fresh output directory if changing the set of periods. Keep the model archive and generated assets out of source control.

## Integration

Serve the contents of dist together on the same origin under HTTPS or localhost. For an embedded page, include the contents of the generated main element and load reader.css and page.js (a module) from that directory. reader.css imports photo-panel.css from beside it. Scripts resolve model files, workers and notices relative to their own location. Publish the same files listed in SHA256SUMS. Use a new directory name when any files change so returning users get consistent assets.

Serve .mjs as JavaScript and .wasm as application/wasm. A restrictive content policy can allow same-origin scripts, styles, workers and connections, blob images and WebAssembly compilation. The OpenCV build precompiles generated JavaScript wrappers, so it needs no dynamic JavaScript evaluation at runtime. A single WebAssembly thread avoids cross-origin isolation requirements.

A confidence of 80% means roughly eight in ten predictions in that score range matched the reference signs on validation photographs. A different crop may change the prediction. The sign colours use the validation estimates in `calibration-1.0.json`. To regenerate this small extract, run `node calibration.cjs path/to/release.json` with the Explorer 1.0 corpus manifest.

The exporter checks the release manifest and its file hashes. The worker verifies each model before use. Its sign decoder accepts only data from the release's language models and rejects executable pickle opcodes. The release notices and library licenses accompany the generated files.

# Browser Reader

Read signs on one tablet surface at a time. A photograph with two main faces can be split into selectable views. The photograph and reading stay in your browser. Select a sign to see its estimated location on the photograph. The confidence colours describe the reading of the sign. Its position can be off by a line or more.

Choose **Read photo**. Signs appear first, followed by suggested words for the selected period. Check names and quantities against the photograph. An ellipsis marks a gap in the word reading. You can copy the signs and suggested words separately. Use the [desktop Reader](../reader/) for ATF export, edge strips, alternate column layouts and high-resolution retries.

## Build

Use Node.js 24, uv and Python 3.12. Place the Reader 1.0 ONNX model archive beside this directory. From this directory run

```sh
npm ci --ignore-scripts
npm test
uv sync --directory ../reader --locked --python 3.12 --no-default-groups --group portable
uv run --project ../reader --no-sync python export_periods.py ../cuneiform-release-1.0.zip assets
uv run --project ../reader --no-sync python export_words.py ../cuneiform-release-1.0.zip assets
npm run build -- --periods=ach,lb,mb,na,nb,oa,oakk,ob,ur3
python -m http.server 8080 --bind 127.0.0.1 --directory dist
```

The photograph panel (zoom, line navigation, marks and layer switches) is the Explorer tablet page's own code. The build and tests bundle it from `../website/src/client/photo-panel.ts` with `build-photo.mjs`, so keep this directory beside `website/`.

Open http://127.0.0.1:8080/ in a recent desktop browser. For an Ur III-only trial omit the periods argument. Use a fresh output directory if changing the set of periods. Keep the model archive and generated assets out of source control.

The first reading downloads up to about 390 MB including the word model and needs several GB of free memory. A photograph must be a still JPEG, PNG or WebP, up to 16 megapixels and 32 MB. Use a close crop if the layout is ambiguous.

## Integration

Serve the contents of dist together on the same origin under HTTPS or localhost. For an embedded page, include the contents of the generated main element and load reader.css and page.js (a module) from that directory. reader.css imports photo-panel.css from beside it. Scripts resolve model files, workers and notices relative to their own location. Publish the same files listed in SHA256SUMS. Use a new directory name when any files change so returning users get consistent assets.

Serve .mjs as JavaScript and .wasm as application/wasm. A restrictive content policy can allow same-origin scripts, styles, workers and connections, blob images and WebAssembly compilation. The OpenCV build precompiles generated JavaScript wrappers, so it needs no dynamic JavaScript evaluation at runtime. A single WebAssembly thread avoids cross-origin isolation requirements.

The sign colours use the validation estimates in `calibration-1.0.json`. To regenerate this small extract, run `node calibration.cjs path/to/release.json` with the Explorer 1.0 corpus manifest.

The exporter checks the release manifest and its file hashes. The worker verifies each model before use. Its sign decoder accepts only data from the release's language models and rejects executable pickle opcodes. The release notices and library licenses accompany the generated files.

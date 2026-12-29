# Browser Reader

Read signs on one tablet surface at a time. A photograph with two main faces can be split into selectable views. The photograph stays in the browser. Only the sign models for the selected period and the two shared networks are fetched when needed.

The browser experiment omits word readings, edge strips, alternate column layouts and high-resolution retries. It can miss lines or add signs. Check the photograph alongside the output.

## Build

Use Node.js 24 and Python 3.11 or newer. Place the Reader 1.0 ONNX model archive beside this directory. From this directory run

```sh
npm ci --ignore-scripts
npm test
python export_periods.py ../cuneiform-release-1.0.zip assets
npm run build -- --periods=ach,lb,mb,na,nb,oa,oakk,ob,ur3
python -m http.server 8080 --bind 127.0.0.1 --directory dist
```

Open http://127.0.0.1:8080/ in a recent desktop browser. For an Ur III-only trial omit the periods argument. Use a fresh output directory if changing the set of periods. Keep the model archive and generated assets out of source control.

The first reading needs roughly 350–370 MB of downloads and several GB of free memory. A photograph must be a still JPEG, PNG or WebP, up to 16 megapixels and 32 MB. Use a close crop if the layout is ambiguous.

## Integration

Serve the contents of dist together on the same origin under HTTPS or localhost. For an embedded page, include the contents of the generated main element and load reader.css and page.js (a module) from that directory. Scripts resolve model files, workers and notices relative to their own location. Publish the same files listed in SHA256SUMS. Use a new directory name when any files change so returning users get consistent assets.

Serve .mjs as JavaScript and .wasm as application/wasm. A restrictive content policy can allow same-origin scripts, styles, workers and connections, blob images and WebAssembly compilation. The OpenCV build precompiles generated JavaScript wrappers, so it needs no dynamic JavaScript evaluation at runtime. A single WebAssembly thread avoids cross-origin isolation requirements.

The exporter checks the release manifest and its file hashes. The worker verifies each model before use. Its sign decoder accepts only data from the release's language models and rejects executable pickle opcodes. The release notices and library licenses accompany the generated files.

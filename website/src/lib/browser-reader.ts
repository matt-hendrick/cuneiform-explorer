// Server only. Keep the browser model outside the client bundles and page props.
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { ReleaseError } from "./release/validate";

const digest = (bytes: Buffer) => createHash("sha256").update(bytes).digest("hex");

export function browserReader(dir = process.env.EXPLORER_BROWSER_DIR) {
  if (dir === undefined) return null;
  const sums = readFileSync(join(dir, "SHA256SUMS"));
  const version = "browser-" + digest(sums).slice(0, 20);
  const files = new Map<string, string>();
  for (const line of sums.toString().trimEnd().split(/\r?\n/)) {
    const item = /^([a-f0-9]{64})  ([a-zA-Z0-9_-][a-zA-Z0-9._-]*)$/.exec(line);
    if (!item || files.has(item[2]!)) throw new ReleaseError("Invalid browser Reader manifest");
    files.set(item[2]!, item[1]!);
  }
  for (const file of ["page.js", "reader.js", "index.html", "reader.css", "det.onnx", "face.onnx", "NOTICE.md", "NOTICES.json"]) {
    if (!files.has(file)) throw new ReleaseError("Missing browser Reader file: " + file);
  }
  function read(file: string) {
    if (!files.has(file)) throw new ReleaseError("Unexpected browser Reader file");
    const bytes = readFileSync(join(dir!, file));
    if (digest(bytes) !== files.get(file)) throw new ReleaseError("Browser Reader checksum mismatch: " + file);
    return bytes;
  }
  const assets = [...files.keys()].filter(file => file !== "index.html");
  return { version, assets, read };
}

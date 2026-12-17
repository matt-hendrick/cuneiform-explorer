import { build } from "astro";
import { createHash } from "node:crypto";
import { mkdirSync, mkdtempSync, renameSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { extname, join, resolve } from "node:path";
import { assetPrefix } from "./r2.mjs";

const [, , id, output] = process.argv;
if (!id || !output) throw new Error("Usage: npm run stage:r2 -- BUILD_ID NEW_DIRECTORY");
const prefix = assetPrefix(id);
const root = resolve(output, "site");
mkdirSync(output); // Never let Astro clean a previous stage.
process.env.EXPLORER_R2_BUILD = id;
// Astro resolves server dependencies from its output during prerendering.
mkdirSync(".astro", { recursive: true });
const work = mkdtempSync(resolve(".astro/r2-"));
await build({ outDir: work });
renameSync(work, root);

const types = new Map(Object.entries({
  ".html": "text/html; charset=utf-8", ".atf": "text/plain; charset=utf-8", ".xml": "application/xml",
  ".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml", ".json": "application/json",
  ".woff": "font/woff", ".woff2": "font/woff2", ".bin": "application/octet-stream", ".parquet": "application/vnd.apache.parquet",
}));

function describe(file) {
  const contentType = types.get(extname(file));
  if (!contentType) throw new Error("Unknown MIME type: " + file);
  const bytes = readFileSync(join(root, file));
  const sha256 = createHash("sha256").update(bytes).digest("hex");
  const page = /\.(html|xml)$/.test(file) || file === "favicon.svg";
  if (!page && ![prefix.slice(1), "_astro", "downloads", "data/tablets", "data/concordance"].some(p => file.startsWith(p + "/"))) {
    throw new Error("Unversioned asset: " + file);
  }
  return {
    file, key: page ? `pages/${id}/${file}` : file, bytes: bytes.length, sha256, contentType,
    cacheControl: page ? "no-store" : "public, max-age=31536000, immutable",
  };
}

function* files(path = "") {
  for (const entry of readdirSync(join(root, path), { withFileTypes: true })) {
    const file = path + entry.name;
    if (entry.isDirectory()) yield* files(file + "/");
    else yield file;
  }
}

const objects = [...files()].sort().map(describe);
writeFileSync(join(output, "manifest.json"), JSON.stringify({ id, objects }, null, 2) + "\n");
console.log(objects.length, "objects,", objects.reduce((sum, o) => sum + o.bytes, 0), "bytes");

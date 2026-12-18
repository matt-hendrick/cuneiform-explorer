import { build } from "astro";
import { createHash } from "node:crypto";
import { mkdirSync, mkdtempSync, renameSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { assetPrefix, objectOf } from "./r2.mjs";

const [, , id, output] = process.argv;
if (!id || !output) throw new Error("Usage: npm run stage:r2 -- BUILD_ID NEW_DIRECTORY");
assetPrefix(id); // Checks the ID before anything is built.
const root = resolve(output, "site");
mkdirSync(output); // Never let Astro clean a previous stage.
process.env.EXPLORER_R2_BUILD = id;
// Astro resolves server dependencies from its output during prerendering.
mkdirSync(".astro", { recursive: true });
const work = mkdtempSync(resolve(".astro/r2-"));
await build({ outDir: work });
renameSync(work, root);

function describe(file) {
  const bytes = readFileSync(join(root, file));
  const sha256 = createHash("sha256").update(bytes).digest("hex");
  const { key, contentType, cacheControl } = objectOf(id, file);
  return { file, key, bytes: bytes.length, sha256, contentType, cacheControl };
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

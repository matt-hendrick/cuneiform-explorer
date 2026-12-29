import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdirSync, mkdtempSync, renameSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { assetPrefix, objectOf } from "./r2.mjs";

const [, , id, output, assets = id, downloads = id] = process.argv;
if (!id || !output || process.argv.length > 6) throw new Error("Usage: npm run stage:r2 -- STAGE_ID NEW_DIRECTORY [ASSET_ID [DOWNLOAD_ID]]");
for (const version of [id, assets, downloads]) assetPrefix(version);
const root = resolve(output, "site");
mkdirSync(output); // Never let Astro clean a previous stage.
process.env.EXPLORER_R2_BUILD = assets;
process.env.EXPLORER_DOWNLOAD_ID = downloads;
// Astro resolves server dependencies from its output during prerendering.
mkdirSync(".astro", { recursive: true });
const work = mkdtempSync(".astro/r2-");
// Release the corpus and Astro heap before hashing the generated files.
execFileSync(process.execPath, ["--run", "build", "--", "--outDir", work], { stdio: "inherit" });
renameSync(work, root);

function describe(file) {
  const bytes = readFileSync(join(root, file));
  const sha256 = createHash("sha256").update(bytes).digest("hex");
  const { key, contentType, cacheControl } = objectOf(id, file, assets);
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
writeFileSync(join(output, "manifest.json"), JSON.stringify({ id, assets, downloads, objects }, null, 2) + "\n");
console.log(objects.length, "objects,", objects.reduce((sum, o) => sum + o.bytes, 0), "bytes");

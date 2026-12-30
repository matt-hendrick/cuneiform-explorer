import { execFileSync } from "node:child_process";
import { stageObjects } from "./stage-objects.mjs";
import { mkdirSync, mkdtempSync, renameSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { assetPrefix } from "./r2.mjs";

const args = process.argv.slice(2);
const compact = args.at(-1) === "--compact";
if (compact) args.pop();
const [id, output, assets = id, downloads = id] = args;
if (!id || !output || args.length > 4) throw new Error("Usage: npm run stage:r2 -- STAGE_ID NEW_DIRECTORY [ASSET_ID [DOWNLOAD_ID]] [--compact]");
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

const objects = await stageObjects(root, id, assets, { compact });
writeFileSync(join(output, "manifest.json"), JSON.stringify({ id, assets, downloads, objects }, null, 2) + "\n");
console.log(objects.length, "objects,", objects.reduce((sum, o) => sum + o.bytes, 0), "bytes");

// Re-render the presentation while keeping the verified data and download URLs.
import assert from "node:assert/strict";
import { mkdir, writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { guideInputs } from "./patch-research.mjs";
import { stageObjects } from "./stage-objects.mjs";
import { plan } from "./transfer-r2.mjs";

export async function patchPages(previous, output, buildPages, inputs, compact = false) {
  const { id, assets, downloads, objects, origin } = await plan(previous);
  assert(origin && new URL(origin).protocol === "https:", "Expected a staged HTTPS site");
  const inventory = new Map(objects.map(row => [row.file, row]));
  await guideInputs(inventory, downloads, inputs);
  const inherited = objects.filter(row => row.cacheControl !== "no-store" && !row.file.startsWith("_astro/"));
  const retained = new Set(inherited.map(row => row.file));
  await mkdir(output);
  const outDir = join(output, "site");
  await buildPages({ outDir, origin, assets, downloads });
  const pages = await stageObjects(outDir, id, assets, { retained, compact });
  for (const row of pages) {
    if (row.cacheControl === "no-store") continue;
    assert(row.file.startsWith("_astro/"), "Unexpected generated data " + row.file);
    const prior = inventory.get(row.file);
    if (prior) assert.equal(row.sha256, prior.sha256, "Conflicting asset " + row.file);
  }
  assert(pages.some(row => row.file === "index.html"), "Missing homepage");
  const rows = inherited.concat(pages).sort((a, b) => a.file < b.file ? -1 : a.file > b.file ? 1 : 0);
  await writeFile(join(output, "manifest.json"), JSON.stringify({ id, assets, downloads, patch: "pages", objects: rows }) + "\n");
  console.log("Generated", pages.length, "files. Reused", inherited.length, "files,", inherited.reduce((n,row) => n + row.bytes, 0), "bytes.");
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const args = process.argv.slice(2);
  const compact = args.at(-1) === "--compact";
  if (compact) args.pop();
  assert(args.length === 2, "Usage: npm run patch:pages -- PREVIOUS NEW_DIRECTORY [--compact]");
  const { buildPages } = await import("./build-pages.mjs");
  await patchPages(resolve(args[0]), resolve(args[1]), buildPages, process.env, compact);
}

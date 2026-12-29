// A research edit inherits the deployed corpus. Only research routes and their dependencies are emitted.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdir, readFile, readdir, writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { assetPrefix, objectOf } from "./r2.mjs";
import { plan } from "./transfer-r2.mjs";
import { findBrokenLinks } from "./check-links.mjs";

const hash = bytes => createHash("sha256").update(bytes).digest("hex");

export async function patchResearch(previous, output, buildResearch) {
  const { id, assets, downloads, origin, objects } = await plan(previous);
  assert(origin && new URL(origin).protocol === "https:", "Expected a staged HTTPS site");
  const root = join(output, "site");
  const inventory = new Map(objects.map(row => [row.file, row]));
  const pages = new Set(objects.filter(row => row.file.startsWith("research/")).map(row => row.file));
  assert(pages.has("research/index.html"), "Missing previous Research page");
  await mkdir(output);
  await buildResearch({outDir:root, previous, origin, assetPrefix:assetPrefix(assets)});
  const produced = await readdir(root, {recursive:true, withFileTypes:true});
  for (const entry of produced) {
    if (entry.isDirectory()) continue;
    const path = join(entry.parentPath, entry.name);
    const file = path.slice(root.length + 1).replaceAll("\\","/");
    assert(entry.isFile() && (pages.delete(file) || file.startsWith("_astro/")), "Unexpected route " + file);
    const bytes = await readFile(path);
    const sha256 = hash(bytes);
    const old = inventory.get(file);
    if (old && file.startsWith("_astro/")) assert.equal(old.sha256, sha256, "Immutable conflict " + file);
    inventory.set(file, {file, ...objectOf(id,file), bytes:bytes.length, sha256});
  }
  assert.equal(pages.size, 0, "Missing research routes. Use a full stage for URL changes.");
  // Preserve the homepage for origin checks and small hashed bundles for subsequent rollbacks.
  await mkdir(join(root, "_astro"), {recursive:true});
  for (const row of objects) {
    if (row.file !== "index.html" && !row.file.startsWith("_astro/")) continue;
    const data = await readFile(join(previous,"site",row.file));
    assert.equal(hash(data), row.sha256, "Changed prior file " + row.file);
    await writeFile(join(root,row.file), data);
  }
  const broken = findBrokenLinks(root, new Set(inventory.keys()), "research");
  assert.deepEqual(broken.slice(0,10), [], "Broken research links: " + broken.slice(0,10).join(", "));
  const manifest = {id, assets, downloads, patch:true, objects:[...inventory.values()]};
  await writeFile(join(output,"manifest.json"), JSON.stringify(manifest) + "\n");
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [, , previous, output] = process.argv;
  assert(previous && output, "Usage: npm run patch:research -- PREVIOUS NEW_DIRECTORY");
  const { buildResearch } = await import("./build-research.mjs");
  await patchResearch(resolve(previous), resolve(output), buildResearch);
}

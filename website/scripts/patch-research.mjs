// Render only a single page, the research section, or the homepage and guide.
import { decodeHtml } from "./stage-html.mjs";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync } from "node:fs";
import { mkdir, readFile, readdir, writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { assetPrefix, objectOf } from "./r2.mjs";
import { guidePage, pageFile, plan, singlePage } from "./transfer-r2.mjs";
import { findBrokenLinks, idsOf } from "./check-links.mjs";

const hash = bytes => createHash("sha256").update(bytes).digest("hex");

export async function guideInputs(inventory, downloads, inputs) {
  if (!inputs) return null;
  const {CUNEIFORM_RELEASE: release, CUNEIFORM_READER_DIR: reader} = inputs;
  assert(release, "Set CUNEIFORM_RELEASE to the original release directory");
  const bytes = await readFile(join(release,"release.json"));
  const {release: name} = JSON.parse(bytes.toString("utf8"));
  const prefix = "downloads/" + name + "." + downloads + "/";
  // Earlier stages versioned only the Reader downloads.
  const manifest = inventory.get(prefix + "release.json") ?? inventory.get("downloads/" + name + "/release.json");
  assert.equal(hash(bytes), manifest?.sha256, "Wrong release for this stage");
  const sums = inventory.get(prefix + "SHA256SUMS");
  assert(sums || ![...inventory.keys()].some(file => file.endsWith("/SHA256SUMS")), "Wrong download ID");
  assert.equal(Boolean(reader), Boolean(sums), "CUNEIFORM_READER_DIR must match the staged Reader downloads");
  if (sums) assert.equal(hash(await readFile(join(reader,"SHA256SUMS"))), sums.sha256, "Wrong Reader downloads");
  const browser = inputs.CUNEIFORM_BROWSER_DIR;
  assert.equal(Boolean(browser), inventory.has("read/index.html"), "CUNEIFORM_BROWSER_DIR must match the staged Reader");
  if (browser && [...inventory.keys()].some(file => file.startsWith("downloads/browser-"))) {
    const sums = await readFile(join(browser, "SHA256SUMS"));
    const version = createHash("sha256").update(sums).digest("hex").slice(0, 20);
    assert(inventory.has("downloads/browser-" + version + "/page.js"), "Browser Reader changed. Use a full stage.");
  }

  return {release, reader, browser};
}

async function carryOver(previous, root, objects, selected) {
  for (const {file,sha256} of objects) {
    if (!singlePage(file) && !guidePage(file) && !file.startsWith("research/") && !file.startsWith("_astro/")) continue;
    const source = join(previous,"site",file);
    // Early research-only patches omitted guide pages. They can still be used for research.
    if ((singlePage(file) || file.startsWith("guide/")) && !existsSync(source)) {
      assert(!selected(file), "Missing rollback copy of " + file + ". Use the full matching stage.");
      continue;
    }
    const stored = await readFile(source);
    const data = file.endsWith(".html") ? decodeHtml(stored) : stored;
    assert.equal(hash(data), sha256, "Changed prior file " + file);
    const path = join(root,file);
    if (selected(file)) {
      if (guidePage(file) || singlePage(file)) {
        // An unchanged tablet or study can still link to any previously published section.
        const next = idsOf(await readFile(path,"utf8"));
        for (const id of idsOf(data.toString("utf8"))) assert(next.has(id), "Removed anchor " + file + "#" + id);
      }
      continue;
    }
    await mkdir(join(path,".."), {recursive:true});
    await writeFile(path, stored);
  }
}

function scopeOf(page, inputs, inventory) {
  if (page !== null) {
    assert(inputs && /^[a-z0-9-]+$/.test(page) && page !== "404", "Expected a single top-level page");
    assert(page === "read" || existsSync(join("src/pages", page + ".astro")), "Expected an existing page template");
  }
  const selected = page ? file => file === pageFile(page) : inputs ? guidePage : file => file.startsWith("research/");
  const pages = new Set([...inventory.keys()].filter(selected));
  assert(pages.has(page ? pageFile(page) : inputs ? "guide/index.html" : "research/index.html"), "Missing previous route");
  return {selected, pages, scope: page ?? (inputs ? "guide" : "research"), patch: page ? "page:" + page : inputs ? "guide" : true};
}

export async function patchResearch(previous, output, buildResearch, inputs = null, page = null) {
  const { id, assets, downloads, origin, objects } = await plan(previous);
  assert(origin && new URL(origin).protocol === "https:", "Expected a staged HTTPS site");
  const root = join(output, "site");
  const inventory = new Map(objects.map(row => [row.file, row]));
  const {selected, pages, scope, patch} = scopeOf(page, inputs, inventory);
  const guide = await guideInputs(inventory, downloads, inputs);
  await mkdir(output);
  await buildResearch({outDir:root, previous, origin, assetPrefix:assetPrefix(assets), assets, downloads, guide, page});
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
  assert.equal(pages.size, 0, "Missing routes. Use a full stage for URL changes.");
  const broken = findBrokenLinks(root, new Set(inventory.keys()));
  assert.deepEqual(broken.slice(0,10), [], "Broken " + scope + " links: " + broken.slice(0,10).join(", "));
  await carryOver(previous, root, objects, selected);
  const manifest = {id, assets, downloads, patch, objects:[...inventory.values()]};
  await writeFile(join(output,"manifest.json"), JSON.stringify(manifest) + "\n");
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const args = process.argv.slice(2);
  const guide = args[0] === "--guide";
  const single = args[0] === "--page";
  if (guide || single) args.shift();
  const page = single ? args.shift() : null;
  assert(args.length === 2, "Expected [PAGE] PREVIOUS NEW_DIRECTORY");
  const { buildResearch } = await import("./build-research.mjs");
  await patchResearch(resolve(args[0]), resolve(args[1]), buildResearch, guide || single ? process.env : null, page);
}

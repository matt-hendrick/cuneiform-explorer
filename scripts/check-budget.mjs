// Page-weight budget: the bytes a first visit to a page transfers (gzip), counting its HTML, the style sheets and
// scripts it links, and the woff2 fonts those style sheets name. Data loaded on demand (the photo, sign positions,
// search files) is reported apart. Run after `astro build`: node scripts/check-budget.mjs [dist]
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join, resolve, posix } from "node:path";
import ts from "typescript";
import { gzipSync } from "node:zlib";

/** Budgets in kB (gzip). */
export const BUDGETS = { tablet: 80, search: 80, other: 80, searchData: 200 };

const gz = (path) => gzipSync(readFileSync(path)).length;

// Thousands of pages share the same initial bundle. Count static imports once per visit.
const bundles = new Map();
function bundleBytes(root, html) {
  const urls = [...html.matchAll(/<(?:link[^>]+rel="stylesheet"[^>]+href|script[^>]+src)="([^"]+)"/g)].map((m) => m[1]);
  const key = JSON.stringify([root, ...urls]);
  if (bundles.has(key)) return bundles.get(key);
  const out = new Set(urls);
  for (const url of out) {
    if (!url.endsWith(".js")) continue;
    const js = readFileSync(join(root, url), "utf8");
    const file = ts.createSourceFile(url, js, ts.ScriptTarget.Latest);
    for (const node of file.statements) {
      if (!ts.isImportDeclaration(node) && !ts.isExportDeclaration(node)) continue;
      const spec = node.moduleSpecifier;
      if (spec && ts.isStringLiteral(spec)) out.add(posix.resolve(posix.dirname(url), spec.text));
    }
  }
  for (const u of urls.filter((u) => u.endsWith(".css"))) {
    for (const m of readFileSync(join(root, u), "utf8").matchAll(/url\(([^)]+\.woff2)\)/g)) out.add(m[1]);
  }
  const bytes = [...out].reduce((a, u) => a + gz(join(root, u)), 0);
  bundles.set(key, bytes);
  return bytes;
}

/** gzip kB of a page and what it links. */
export function pageWeight(root, page) {
  const file = join(root, page, "index.html");
  const html = readFileSync(file, "utf8");
  const bytes = gzipSync(html).length + bundleBytes(root, html);
  return bytes / 1000;
}

function main(root) {
  const tablets = readdirSync(join(root, "tablets"))
    .filter((id) => statSync(join(root, "tablets", id)).isDirectory()) // not the .atf downloads beside the pages
    .map((id) => [`tablets/${id}`, pageWeight(root, `tablets/${id}`)]);
  const heaviest = tablets.sort((a, b) => b[1] - a[1])[0];
  const rows = [
    ["tablet (heaviest)", heaviest[0], heaviest[1], BUDGETS.tablet],
    ["search", "search", pageWeight(root, "search"), BUDGETS.search],
    ["home", "", pageWeight(root, ""), BUDGETS.other],
    ["release", "release", pageWeight(root, "release"), BUDGETS.other],
  ];
  const search = (f) => gz(join(root, "data/search", f));
  // Desktop search opens filters immediately. Include the collection menu
  // even though mobile users only request it when they open the filters.
  const base = search("catalog.json") + search("signs.json") + search("collections.json");
  const searchData = base / 1000;
  rows.push(["search data, first query", "data/search", searchData, BUDGETS.searchData]);
  // A number query loads the withheld list and one number shard (the smallest its trigrams fall in; the largest is the bound).
  const idMax = Math.max(...readdirSync(join(root, "data/search/ids")).map((f) => search(`ids/${f}`)));
  rows.push(["number query, largest shard", "data/search/ids", (base + idMax + search("withheld.json")) / 1000, BUDGETS.searchData]);
  let failed = false;
  for (const [name, page, kb, budget] of rows) {
    const over = kb > budget;
    failed ||= over;
    console.log(`${over ? "OVER" : "ok  "} ${name.padEnd(26)} ${kb.toFixed(1).padStart(7)} kB of ${budget} kB  /${page}`);
  }
  const total = (dir) => readdirSync(dir).reduce((a, n) => { const p = join(dir, n); return a + (statSync(p).isDirectory() ? total(p) : statSync(p).size); }, 0);
  console.log(`site: ${(total(root) / 1e6).toFixed(1)} MB on disk`);
  if (failed) process.exit(1);
}

main(resolve(process.argv[2] ?? "dist"));

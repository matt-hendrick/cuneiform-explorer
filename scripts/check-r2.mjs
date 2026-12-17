// Exercise two staged builds of the test fixture without contacting the configured site.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { chromium } from "@playwright/test";

const origin = "https://example.invalid";
const objects = new Map();
function load(directory) {
  const { id, objects: rows } = JSON.parse(readFileSync(join(directory, "manifest.json"), "utf8"));
  for (const row of rows) {
    const previous = objects.get(row.key);
    if (previous) {
      for (const field of ["sha256", "contentType", "cacheControl"]) {
        assert.equal(previous[field], row[field], "Conflicting immutable key: " + row.key);
      }
    }
    objects.set(row.key, { ...row, path: join(directory, "site", row.file) });
  }
  return id;
}

const a = load(process.argv[2]);
const b = load(process.argv[3]);
assert.notEqual(a, b);
let live = a;
const requests = [];
async function serve(route) {
  const url = new URL(route.request().url());
  if (url.origin !== origin) return route.abort();
  const path = url.pathname.slice(1);
  const key = url.pathname.endsWith("/") ? `pages/${live}/${path}index.html` : path;
  requests.push(key);
  const object = objects.get(key);
  if (!object) return route.fulfill({ status: 404 });
  return route.fulfill({ path: object.path, contentType: object.contentType });
}

const browser = await chromium.launch();
try {
  const page = await browser.newPage();
  page.setDefaultTimeout(5000);
  await page.route("**/*", serve);
  const results = page.locator("[data-results]");
  await page.goto(origin + "/search/?mode=signs&q=mu+usz+sa");
  await results.getByText("P100001", { exact: true }).first().waitFor();
  assert(requests.some(k => k.startsWith(`assets/${a}/data/signgrams/`)));
  requests.length = 0;
  live = b;
  await page.getByText("Words", { exact: true }).click();
  await page.locator("#q").fill("niga");
  await page.getByRole("button", { name: "Search", exact: true }).click();
  await results.getByText("P100002", { exact: true }).first().waitFor();
  assert(requests.some(k => k.startsWith(`assets/${a}/data/search/words/`)));
  assert(requests.every(k => k.startsWith(`assets/${a}/`)));
  await page.reload();
  await results.getByText("P100002", { exact: true }).first().waitFor();
  assert(requests.includes(`assets/${b}/data/search/catalog.json`));
  await page.goto(origin + "/edit/?tablet=P100001");
  await page.locator("[data-editor]").waitFor();
  assert(requests.includes(`assets/${b}/tablets/P100001.atf`));
  live = a;
  await page.goto(origin + "/tablets/P100001/");
  assert.equal(await page.locator("a[download][href$='.atf']").getAttribute("href"), `/assets/${a}/tablets/P100001.atf`);
  console.log("Old tab, reload, editor and rollback passed.");
} finally {
  await browser.close();
}

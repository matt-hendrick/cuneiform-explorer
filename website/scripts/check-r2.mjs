// Exercise two staged builds of the test fixture without contacting the configured site.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { chromium } from "@playwright/test";
import { decodeHtml } from "./stage-html.mjs";
import { rewriteKey } from "./r2.mjs";

const origin = "https://example.invalid";
const objects = new Map();
function load(directory) {
  const { id, assets = id, objects: rows } = JSON.parse(readFileSync(join(directory, "manifest.json"), "utf8"));
  for (const [key, row] of objects) if (row.cacheControl === "no-store") objects.delete(key);
  for (const row of rows) {
    assert.equal(row.key, row.file);
    const previous = objects.get(row.key);
    if (previous) {
      for (const field of ["sha256", "contentType", "cacheControl"]) {
        assert.equal(previous[field], row[field], "Conflicting immutable key: " + row.key);
      }
    }
    objects.set(row.key, { ...row, path: join(directory, "site", row.file) });
  }
  return assets;
}

const a = load(process.argv[2]);
let b;
let live = a;
const requests = [];
async function serve(route) {
  const url = new URL(route.request().url());
  if (url.origin !== origin) return route.abort();
  const key = rewriteKey(live, url.pathname);
  requests.push(key);
  const object = objects.get(key);
  if (!object) return route.fulfill({ status: 404 });
  if (key.endsWith(".html")) {
    return route.fulfill({ body: decodeHtml(readFileSync(object.path)), contentType: object.contentType });
  }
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
  live = b = load(process.argv[3]);
  assert.notEqual(a, b);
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
  live = load(process.argv[2]);
  await page.goto(origin + "/tablets/P100001/");
  assert.equal(await page.locator("a[download][href$='.atf']").getAttribute("href"), `/assets/${a}/tablets/P100001.atf`);
  await page.goto(origin + "/release/");
  await page.locator('a[href="/THIRD-PARTY-NOTICES.txt"]').click();
  await page.waitForURL(origin + "/THIRD-PARTY-NOTICES.txt");
  assert.equal(requests.at(-1), "THIRD-PARTY-NOTICES.txt");
  assert.equal(objects.get("THIRD-PARTY-NOTICES.txt").cacheControl, "no-store");
  live = load(process.argv[3]);
  await page.goto(origin + "/favicon.svg");
  assert.equal(requests.at(-1), "favicon.svg");
  // A release with a second spelling of sign names reads it through the live build's versioned assets.
  // (A release without it, such as an older one, skips this.)
  await page.goto(origin + "/search/?mode=signs&q=mu+usz+sa%2C+mu+usz+gur&scope=text&texts=editions");
  if ((await page.locator("[data-export]").getAttribute("data-alt")) !== null) {
    await results.locator(":scope > li").first().waitFor();
    assert(requests.some(k => k.startsWith(`assets/${b}/data/signgrams-alt/3/`)));
    assert(requests.some(k => k.startsWith(`assets/${b}/data/signgrams-alt/same/`)));
    console.log("Second-spelling shards read from the build's versioned assets.");
  }
  console.log("Old tab, reload, editor, rollback and direct root files passed.");
} finally {
  await browser.close();
}

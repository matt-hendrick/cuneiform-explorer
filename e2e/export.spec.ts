import { readFile } from "node:fs/promises";
import { expect, test } from "@playwright/test";

test("export from page two includes repeated hits and keeps the submitted filters", async ({ page }) => {
  // 51 photo readings, with four separate occurrences in the first reading.
  const tids = Array.from({ length: 51 }, (_, i) => i);
  const id = (tid: number) => `P${100001 + tid}`;
  await page.route("**/data/search/catalog.json", (r) => r.fulfill({ json: {
    tidRuns: [[0, 51]], kind: tids.map(() => 0), edited: tids.map(() => 0),
    period: tids.map(() => 0), genre: tids.map(() => -1), provenience: tids.map(() => -1), collection: tids.map(() => -1),
    facets: { period: ["Ur III"], genre: [], provenience: [], collection: [] }, idShards: [],
  } }));
  await page.route("**/data/search/names/0.json", (r) => r.fulfill({ json: Object.fromEntries(tids.map((tid) =>
    [tid, [id(tid), tid === 0 ? "=1+2" : null, "ŠE", null, null, ["CDLI", "https://photos.invalid/p", null]]])) }));
  await page.route("**/data/search/words/*.json", (r) => r.fulfill({ json: {
    sze: tids.flatMap((tid) => (tid === 0 ? [0, 1, 2, 3] : [0]).map((i) => [tid, 0, i, i, 1])),
  } }));
  await page.route("**/data/search/drafts/0.json", (r) => r.fulfill({ json: Object.fromEntries(tids.map((tid) => [tid, {
    id: id(tid), lines: [{ line: 0, label: "1", column: "0", surface: "obverse", included: true,
      signs: ["SZE", "SZE", "SZE", "SZE"], p: [1, 1, 1, 1] }],
  }])) }));
  await page.goto("/search/?mode=words&q=sze&texts=drafts&page=2");
  await expect(page.locator("[data-results] > li")).toHaveCount(1);
  await expect(page.locator("[data-total]")).toHaveText("54 rows");
  await page.locator("#q").fill("unsubmitted");
  await page.locator("[data-export] summary").click();
  for (const format of ["CSV", "TSV"]) {
    const pending = page.waitForEvent("download");
    await page.getByRole("button", { name: `Download ${format}` }).click();
    const download = await pending;
    const text = await readFile(await download.path(), "utf8");
    const [header, ...data] = text.slice(1).trimEnd().split("\r\n");
    const separator = format === "CSV" ? "," : "\t";
    const column = (key: string) => data.map((row) => row.split(separator)[header!.split(separator).indexOf(key)]);
    expect(data).toHaveLength(54);
    expect(column("text_id")).toEqual(["P100001", "P100001", "P100001", ...tids.map(id)]);
    expect(column("position_start").slice(0, 4)).toEqual(["1", "2", "3", "4"]);
    expect(column("designation")[0]).toBe("'=1+2");
    expect(column("matched_words")[0]).toBe("še");
    expect(column("line_signs")[0]).toBe("ŠE ŠE ŠE ŠE");
    expect(column("passage_url")[0]).toContain("/passage/?tablet=P100001&release=t0");
    expect(column("search_url")[0]).toContain("q=sze&texts=drafts");
    expect(text).not.toContain("page=2");
  }
});

test("a stale link waits for explicit recovery and preserves the surviving scope through history", async ({ page }) => {
  const requests: string[] = [];
  page.on("request", (r) => { if (r.url().endsWith("/data/search/catalog.json")) requests.push(r.url()); });
  await page.goto("/search/?q=MU+USZ&period=Old+Babylonian&year=gone&genre=lost&collection=old");
  const warning = page.locator("[data-link-problems]");
  const results = page.locator("[data-results] > li");
  const panel = page.locator("[data-export]");
  await expect(warning).toContainText("Unavailable year: gone");
  await expect(warning).toContainText("Unavailable genre: lost");
  await expect(warning).toContainText("Unavailable collection: old");
  await page.locator("#q").press("Enter");
  await expect(panel).toBeHidden();
  expect(requests).toEqual([]);

  await page.locator("[data-recover]").click();
  await expect(results).toHaveCount(1);
  await expect(results).toContainText("CDLI edition, Old Babylonian");
  await expect(page).toHaveURL(/q=MU\+USZ&period=Old\+Babylonian$/);
  await panel.locator("summary").click();
  const pending = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download TSV" }).click();
  const text = await readFile(await (await pending).path(), "utf8");
  expect(text).toContain("q=MU+USZ&period=Old+Babylonian");
  expect(text).toContain("\tOld Babylonian\t");

  await page.goBack();
  await expect(warning).toBeVisible();
  await expect(results).toHaveCount(0);
  await expect(panel).toBeHidden();
  await page.goForward();
  await expect(results).toHaveCount(1);
  await page.locator("select[name=texts]").selectOption("drafts");
  await page.getByRole("button", { name: "Search", exact: true }).click();
  await expect(page.locator("[data-status]")).toHaveText("No match");
  await expect(warning).toBeHidden();
  await expect(panel).toBeHidden();
});

test("repeated or absent periods never become Any until cleared", async ({ page }) => {
  await page.goto("/search/?q=MU+USZ&period=Ur+III&period=Old+Babylonian&provenience=lost");
  await expect(page.locator("[data-link-problems]")).toContainText("Repeated period: Ur III, Old Babylonian");
  await expect(page.locator("[data-link-problems]")).toContainText("Unavailable provenience: lost");
  await page.goto("/search/?q=MU+USZ&period=obsolete");
  await expect(page.locator("[data-link-problems]")).toContainText("Unavailable period: obsolete");
  await page.getByRole("button", { name: "Clear" }).click();
  await expect(page.locator("[data-link-problems]")).toBeHidden();
  await expect(page.locator("#q")).toHaveValue("");
  await expect(page.locator("[data-export]")).toBeHidden();
});

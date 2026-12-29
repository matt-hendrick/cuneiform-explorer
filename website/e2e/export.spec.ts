import { readFile } from "node:fs/promises";
import { expect, test, type Page } from "@playwright/test";

async function manyReadings(page: Page) {
  // 51 photo readings, with four separate occurrences in the first reading.
  const tids = Array.from({ length: 51 }, (_, i) => i);
  // The first ten readings end at a chunk boundary.
  const id = (tid: number) => `P${100001 + tid}`;
  await page.route("**/data/search/catalog.json", (r) => r.fulfill({ json: {
    tidRuns: [[54, 51]], kind: tids.map(() => 0), edited: tids.map(() => 0),
    period: tids.map(() => 0), genre: tids.map(() => -1), provenience: tids.map(() => -1), collection: tids.map(() => -1),
    facets: { period: ["Ur III"], genre: [], provenience: [], collection: [] }, idShards: [],
  } }));
  await page.route("**/data/search/names/*.json", (r) => r.fulfill({ json: Object.fromEntries(tids.map((tid) =>
    [tid + 54, [id(tid), tid === 0 ? "=1+2" : null, "ŠE", null, null, ["CDLI", "https://photos.invalid/p", null]]])) }));
  await page.route("**/data/search/words/*.json", (r) => r.fulfill({ json: {
    sze: tids.flatMap((tid) => (tid === 0 ? [0, 1, 2, 3] : [0]).map((i) => [tid + 54, 0, i, i, 1])),
  } }));
  await page.route("**/data/search/drafts/*.json", (r) => r.fulfill({ json: Object.fromEntries(tids.map((tid) => [tid + 54, {
    id: id(tid), lines: [{ line: 0, label: "1", column: "0", surface: "obverse", included: true,
      signs: ["SZE", "SZE", "SZE", "SZE"], p: [1, 1, 1, 1] }],
  }])) }));
  return tids.map(id);
}

const query = "/search/?mode=words&q=sze&texts=drafts";

test("first results stay usable during loading, export and page navigation", async ({ page }) => {
  const ids = await manyReadings(page);
  await page.setViewportSize({ width: 390, height: 844 });
  const initial = Promise.withResolvers<undefined>();
  await page.route("**/data/search/names/0.json", async (route) => {
    await initial.promise;
    await route.fallback();
  }, { times: 1 });
  const gate = Promise.withResolvers<undefined>();
  await page.route("**/data/search/names/1.json", async (route) => {
    await gate.promise;
    await route.abort();
  }, { times: 1 });
  await page.goto(query);
  const links = page.locator("[data-results] p > a.mono");
  await page.getByRole("button", { name: "Jump to results" }).click();
  await expect(page.locator("[data-status]")).toBeFocused();
  initial.resolve(undefined);
  await expect(links).toHaveText(ids.slice(0, 10));
  await expect(links.first()).toBeInViewport();
  await page.locator("[data-export] summary").click();
  const pending = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download CSV" }).click();
  const csv = await readFile(await (await pending).path(), "utf8");
  expect(csv.trimEnd().split("\r\n")).toHaveLength(55);
  expect(csv).toContain(ids[50]!);
  await page.getByRole("button", { name: "Next" }).click();
  await expect(page).toHaveURL(/&page=2$/);
  await expect(links).toHaveText(ids.slice(50));
  gate.resolve(undefined);
  await page.goBack();
  await expect(links).toHaveText(ids.slice(0, 50));
  await expect(page.locator("[data-loading]")).toHaveText("Page loaded.");
});

test("Back restores the selected result beyond the first ten", async ({ page }) => {
  await manyReadings(page);
  await page.route("**/tablets/P100037/", (route) => route.fulfill({ contentType: "text/html", body: "Reading" }));
  await page.goto(query);
  const selected = page.getByRole("link", { name: "P100037", exact: true });
  await selected.click();
  await expect(page).toHaveURL(/tablets\/P100037\/$/);
  await page.goBack();
  await expect(selected).toBeInViewport();
  await expect(selected).toBeFocused();
});

for (const file of ["catalog", "signs"]) {
  test(`a temporary ${file} failure allows a new search without a reload`, async ({ page }) => {
    const errors: Error[] = [];
    page.on("pageerror", error => errors.push(error));
    let attempts = 0;
    await page.route(`**/data/search/${file}.json`, route => ++attempts === 1
      ? route.fulfill({ status: 503, headers: { "Cache-Control": "no-store" } })
      : route.continue());
    await page.goto("/search/?mode=signs&q=MU+USZ+SA");
    await expect(page.locator("[data-status]")).toContainText("HTTP 503");
    await page.locator("#q").fill("MU USZ");
    await page.getByRole("button", { name: "Search", exact: true }).click();
    await expect(page.locator("[data-results] > li").first()).toBeVisible();
    expect(attempts).toBe(2);
    expect(errors).toEqual([]);
  });
}

test("a failed autocomplete request can retry on focus", async ({ page }) => {
  const errors: Error[] = [];
  page.on("pageerror", error => errors.push(error));
  await page.route("**/data/search/signs.json", route => route.fulfill({ status: 503 }), { times: 1 });
  await page.goto("/search/");
  const failed = page.waitForResponse(response => response.status() === 503);
  const q = page.locator("#q");
  await q.focus();
  await failed;
  await q.blur();
  await q.focus();
  await expect(page.locator("#sign-names option").first()).toBeAttached();
  expect(errors).toEqual([]);
});

test("a missing later chunk marks the page as incomplete", async ({ page }) => {
  const ids = await manyReadings(page);
  await page.route("**/data/search/names/1.json", (r) => r.fulfill({ status: 503 }));
  await page.goto(query);
  await expect(page.locator("[data-loading]")).toContainText("Only the first 10");
  await expect(page.locator("[data-loading]")).toContainText("HTTP 503");
  await expect(page.locator("[data-results] p > a.mono")).toHaveText(ids.slice(0, 10));
});

test("export from page two includes repeated hits and keeps the submitted filters", async ({ page }) => {
  const ids = await manyReadings(page);
  await page.goto(query + "&page=2");
  await expect(page.locator("[data-results] > li")).toHaveCount(1);
  await expect(page.locator("[data-total]")).toHaveText("54 rows");
  await page.locator("#q").fill("unsubmitted");
  await expect(page.locator("[data-applied]")).toContainText("sze");
  await expect(page.locator("[data-pending]")).toBeVisible();
  await expect(page.locator("[data-pager]")).toBeHidden();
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
    expect(column("text_id")).toEqual(["P100001", "P100001", "P100001", ...ids]);
    expect(column("position_start").slice(0, 4)).toEqual(["1", "2", "3", "4"]);
    expect(column("designation")[0]).toBe("'=1+2");
    expect(column("matched_words")[0]).toBe("še");
    expect(column("line_signs")[0]).toBe("ŠE ŠE ŠE ŠE");
    expect(column("passage_url")[0]).toContain("/passage/?tablet=P100001&release=t0");
    expect(column("search_url")[0]).toContain("q=sze&texts=drafts");
    expect(text).not.toContain("page=2");
  }
});

test("opening search filters loads a native collection menu without needing a full search", async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 810 });
  const requests: string[] = [];
  page.on("request", (r) => { if (r.url().includes("/data/search/")) requests.push(new URL(r.url()).pathname); });
  await page.goto("/search/");
  expect(requests).toEqual([]);
  await page.locator("[data-filters] summary").press("Enter");
  const collection = page.getByRole("combobox", { name: "Collection" });
  await expect(collection).toBeEnabled();
  await expect(collection.locator("option")).toHaveText(["Any", "Penn Museum"]);
  // Corpus totals would be misleading when searching just one source or sequence.
  const options = page.locator('[data-filters] select:not([name="edited"]) option:not([value=""])');
  expect(await options.evaluateAll(items => items.every(item => item.textContent === item.getAttribute("value")))).toBe(true);
  await collection.press("End");
  await expect(collection).toHaveValue("Penn Museum");
  expect(requests).toEqual(["/data/search/collections.json"]);
  await page.getByRole("button", { name: "Apply filters" }).click();
  await expect(page.locator("[data-results]>li")).toHaveCount(2);
  await expect(page).toHaveURL(/collection=Penn\+Museum/);
  await page.goBack();
  await expect(collection).toHaveValue("");
  await page.goForward();
  await expect(collection).toHaveValue("Penn Museum");
});

test("a collection bookmark pauses on a missing list and retries without widening scope", async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 810 });
  let attempts = 0;
  await page.route("**/data/search/collections.json", route => ++attempts === 1
    ? route.fulfill({ status: 503, headers: { "Cache-Control": "no-store" } })
    : route.continue());
  await page.goto("/search/?q=MU+USZ&collection=Penn+Museum");
  await expect(page.locator("[data-status]")).toContainText("Search paused");
  await expect(page.getByRole("button", { name: "Search", exact: true })).toBeDisabled();
  await expect(page.locator("[data-apply-filters]")).toBeDisabled();
  await expect(page.locator("[data-results]>li")).toHaveCount(0);
  await expect(page.locator("[data-export]")).toBeHidden();
  await page.getByRole("button", { name: "Retry linked search" }).click();
  await expect(page.locator("[data-results]>li")).toHaveCount(2);
  await expect(page.locator("select[name=collection]")).toHaveValue("Penn Museum");
  await expect(page.locator("[data-applied]")).toContainText("Penn Museum");
  expect(attempts).toBe(2);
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
  await expect(results).toContainText("P200002 Old Babylonian · Nippur · Administrative · CDLI text record");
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
  await expect(page.locator("[data-status]")).toHaveText("No photo readings are catalogued as Old Babylonian. Choose Text records only under Match source.");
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

test("an isolated sign limits search coverage and exports, never a false zero for editions", async ({ page }) => {
  const url = "/search/?mode=signs&q=mu+usz+*+ki";
  const status = page.locator("[data-status]");
  await page.goto(url + "&texts=editions");
  await expect(status).toContainText("Text records not searched");
  await expect(page.locator("[data-export]")).toBeHidden();
  await page.goto(url);
  await expect(status).toHaveText("1 photo reading");
  await expect(page.locator("[data-applied]")).toContainText("Photo readings only");
  await expect(page.locator("select[name=texts]")).toHaveValue("all");
  await page.locator("[data-export] summary").click();
  const pending = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download TSV" }).click();
  const text = await readFile(await (await pending).path(), "utf8");
  expect(text).toContain("searched_sources");
  expect(text).toContain("Text records not searched");
  await page.goto(url + "&texts=drafts&floor=0.95");
  await expect(status).toHaveText("No match with the current confidence minimum");
  const retry = page.getByRole("button", { name: "Search without the confidence minimum" });
  await retry.click();
  await expect(status).toHaveText("1 photo reading");
  await expect(page.locator("#floor")).toHaveValue("0");
  await expect(page.locator("[data-floor-out]")).toHaveText("0%");
  await expect(retry).toBeHidden();
  expect(new URL(page.url()).searchParams.get("texts")).toBe("drafts");
  expect(new URL(page.url()).searchParams.has("floor")).toBe(false);
});

test("a word link pauses instead of searching signs on a release without Words", async ({ page }) => {
  // Simulate a release without the optional word index before the client reads the URL.
  await page.addInitScript(() => {
    document.addEventListener("readystatechange", () => {
      if (document.readyState === "interactive") document.querySelector('input[name=mode][value=words]')?.closest("label")?.remove();
    });
  });
  await page.goto("/search/?mode=words&q=niga");
  await expect(page.locator("[data-link-problems]")).toContainText("This release has no word index");
  await expect(page.locator("[data-status]")).toContainText("Search paused");
  await expect(page.locator("[data-export]")).toBeHidden();
  await expect(page.locator("#q")).toHaveValue("niga");
});

test("pasted readings in Signs get a hint that respects the selected source", async ({ page }) => {
  for (const source of ["drafts", "editions"]) {
    await page.goto(`/search/?mode=signs&q=ᵈšul‑gi&texts=${source}`);
    await expect(page.locator("[data-status]")).toContainText("No sign is named");
    const notes = page.locator("[data-notes]");
    await expect(notes).toContainText("Separate sign names with spaces");
    await expect(notes.locator("a")).toHaveAttribute("href", "/guide/#search-coverage");
    if (source === "drafts") await expect(notes).toContainText("try Words in photo readings");
    else await expect(notes).not.toContainText("Words");
    await expect(page.locator("#q")).toHaveValue("ᵈšul‑gi");
    await expect(page.locator('input[name="mode"][value="signs"]')).toBeChecked();
    await expect(page.locator('select[name="texts"]')).toHaveValue(source);
  }
});

test("unsearchable scopes offer a correction without changing the query silently", async ({ page }) => {
  await page.goto("/search/?mode=words&q=niga&texts=editions");
  const status = page.locator("[data-status]");
  await expect(status).toContainText("no word index");
  await expect(page.locator("[data-export]")).toBeHidden();
  await page.getByRole("button", { name: "Search words in photo readings" }).click();
  await expect(page.locator("[data-results]")).toContainText("P100002");
  await expect(page.locator("#q")).toHaveValue("niga");
  await page.locator("select[name=edited]").selectOption("edited");
  await page.getByRole("button", { name: "Restore search" }).click();
  await expect(page.locator("select[name=edited]")).toHaveValue("any");
  await expect(page.locator("[data-pending]")).toBeHidden();
  await page.goto("/search/?mode=signs&q=MU+USZ&texts=editions&edited=unedited");
  await expect(status).toContainText("exclude text records");
  await page.getByRole("button", { name: "Include text records" }).click();
  await expect(page.locator("[data-results] > li").first()).toBeVisible();
  await expect(page.locator("[data-floor-help]")).toContainText("Wildcards and text records are exempt");
});

test("Search follows the query before the open desktop filters", async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 720 });
  await page.goto("/search/");
  await expect(page.locator("[data-filters]")).toHaveJSProperty("open", true);
  const button = page.getByRole("button", { name: "Search", exact: true });
  await expect(button).toBeInViewport({ ratio: 1 });
  await page.locator("#q").fill("MU USZ");
  await page.keyboard.press("Tab");
  await expect(page.getByLabel("Match source")).toBeFocused();
  await page.keyboard.press("Tab");
  await expect(button).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(page.locator("[data-results] > li").first()).toBeVisible();
  await page.getByLabel("Match source").selectOption("editions");
  await page.getByRole("button", { name: "Apply filters" }).click();
  await expect(page.locator("[data-status]")).toBeFocused();
  await expect(page).toHaveURL(/texts=editions/);
});

test("mobile filters show the pending scope while the results retain the submitted scope", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/search/?mode=signs&q=MU+USZ&period=Old+Babylonian&floor=0.5");
  const summary = page.locator("[data-filters] summary");
  await expect(summary).toContainText("50% minimum on named photo signs");
  await expect(summary).toContainText("Old Babylonian");
  await expect(page.locator("[data-results] > li").first()).toBeInViewport();
  const appliedFilters = page.locator("[data-applied] span");
  await expect(appliedFilters).toContainText("50%");
  await expect(appliedFilters).toHaveClass(/sr-only/);
  await summary.click();
  await expect(appliedFilters).not.toHaveClass(/sr-only/);
  await page.getByLabel("Match source").selectOption("editions");
  await expect(page.locator("[data-floor-controls]")).toBeHidden();
  await page.getByLabel("Edition coverage").selectOption("unedited");
  await expect(summary).toContainText("No linked text record in the index");
  await page.getByLabel("Edition coverage").selectOption("edited");
  await summary.click();
  await expect(summary).toContainText("Text records only");
  await expect(summary).toContainText("Linked to a text record in the index");
  await expect(summary).not.toContainText("50%");
  await expect(page.locator("[data-applied]")).toContainText("50%");
  await expect(appliedFilters).not.toHaveClass(/sr-only/);
  await page.getByRole("button", { name: "Restore search" }).click();
  await expect(summary).toContainText("50%");
  await expect(appliedFilters).toHaveClass(/sr-only/);
  await page.getByRole("button", { name: "Jump to results" }).click();
  await expect(appliedFilters).not.toHaveClass(/sr-only/);
  await expect(page.locator("[data-filter-summary]")).toHaveClass(/sr-only/);
  await page.getByText("Catalogue ID", { exact: true }).click();
  await expect(page.locator("[data-filter-summary]")).not.toHaveClass(/sr-only/);
  await expect(summary).not.toContainText("50%");
});

test("an unknown count spelling links to numeral guidance without changing the query", async ({ page }) => {
  await page.goto("/search/?mode=signs&q=MU+9999(U)");
  const help = page.locator("[data-notes] a");
  await expect(help).toHaveAttribute("href", "/guide/#numerals");
  await expect(page.locator("#q")).toHaveValue("MU 9999(U)");
  await help.click();
  await expect(page.locator("#numerals")).toBeInViewport();
});

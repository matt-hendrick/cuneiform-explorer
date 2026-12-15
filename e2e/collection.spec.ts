import { readFile } from "node:fs/promises";
import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";
import { parseCollection, serializeCollection } from "../src/lib/collection";

async function download(page: Page) {
  const pending = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download collection" }).click();
  return readFile(await (await pending).path(), "utf8");
}

const file = (text: string) => ({ name: "collection.json", mimeType: "application/json", buffer: Buffer.from(text) });

test("a tablet and a passage survive a private collection file round trip in a fresh context", async ({ page, browser }) => {
  await page.route("https://photos.invalid/**", (r) => r.abort());
  await page.goto("/tablets/P100001/");
  await page.getByRole("link", { name: "My collection" }).click();
  const add = page.getByRole("button", { name: "Add", exact: true });
  await expect(add).toBeEnabled();
  await expect(page.locator("[data-id]")).toHaveValue("P100001");
  await add.click();
  const notes = page.locator("textarea");
  const note = "𒀭 še\n<private note>";
  await notes.first().fill(note);
  await add.click();
  await expect(notes).toHaveCount(1);
  await page.locator("[data-from]").selectOption("0");
  await page.locator("[data-to]").selectOption("2");
  await add.click();
  await expect(notes).toHaveCount(2);
  const text = await download(page);
  const saved = parseCollection(text);
  expect(saved[0]?.note).toBe(note);
  expect(saved[1]?.citation).toContain("obverse 1–reverse 1");
  const context = await browser.newContext({ viewport: { width: 360, height: 800 } });
  const fresh = await context.newPage();
  try {
    await fresh.goto(new URL("/collection/", page.url()).href);
    await expect(fresh.locator("[data-file]")).toBeEnabled();
    const requests: string[] = [];
    fresh.on("request", (r) => { if (r.resourceType() !== "font") requests.push(r.url()); });
    await fresh.locator("[data-file]").setInputFiles(file(text));
    await expect(fresh.locator("[data-proposed] li")).toHaveCount(2);
    await expect(fresh.locator("textarea")).toHaveCount(0);
    await fresh.getByRole("button", { name: "Import 2" }).click();
    await expect(fresh.locator("textarea").first()).toHaveValue(note);
    expect(parseCollection(await download(fresh))).toEqual(saved);
    expect(await fresh.evaluate(() => document.documentElement.scrollWidth)).toBe(360);
    expect(await fresh.evaluate(() => [localStorage.length, sessionStorage.length])).toEqual([0, 0]);
    expect(requests).toEqual([]);
    const result = await new AxeBuilder({ page: fresh }).withTags(["wcag2a", "wcag2aa", "wcag21aa", "wcag22aa"]).analyze();
    expect(result.violations.map((v) => v.id)).toEqual([]);
  } finally {
    await context.close();
  }
});

test("import can be cancelled, merged with conflicts or rejected without changing a note", async ({ page }) => {
  await page.goto("/collection/?tablet=P100001");
  await page.getByRole("button", { name: "Add", exact: true }).click();
  await page.locator("textarea").fill("original");
  const [first] = parseCollection(await download(page));
  const changed = { ...first!, note: '<img src="https://photos.invalid/unsafe">' };
  const incoming = file(serializeCollection([first!, changed, { ...first!, release: "old" }]));
  const input = page.locator("[data-file]");
  await input.setInputFiles(incoming);
  const preview = page.locator("[data-preview]");
  await expect(preview).toContainText("Conflict · keep both");
  await expect(preview).toContainText("Unavailable in this release");
  await expect(preview.locator("img")).toHaveCount(0);
  await page.getByRole("button", { name: "Cancel" }).click();
  await expect(page.locator("textarea")).toHaveValue("original");
  await input.setInputFiles(file("{"));
  await expect(page.locator("[data-status]")).toContainText("Invalid JSON");
  await input.setInputFiles(incoming);
  await page.getByRole("button", { name: "Import 2" }).click();
  expect(parseCollection(await download(page))).toEqual([first, changed, { ...first, release: "old" }]);
});

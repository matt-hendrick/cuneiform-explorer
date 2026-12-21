import type { WithheldIndex } from "../src/lib/search/withheld";
import { expect, test } from "@playwright/test";

test("inspect a zero-line photograph without fetching other photos or text overlays", async ({ page }) => {
  await page.setViewportSize({width: 375, height: 812});
  let photos = 0;
  let overlays = 0;
  await page.route("**/*", async (route) => {
    const url = new URL(route.request().url());
    if (url.pathname.includes("/data/tablets/")) overlays++;
    if (url.hostname === "127.0.0.1") return route.continue();
    if (route.request().resourceType() !== "image") return route.abort();
    photos++;
    return route.fulfill({ contentType: "image/svg+xml", body: '<svg xmlns="http://www.w3.org/2000/svg" width="23" height="27"/>' });
  });
  await page.goto("/release/");
  const link = page.locator('a[href^="/withheld/no-lines/"]');
  test.skip(!(await link.count()), "No zero-line records in this release");
  await link.first().click();
  const row = page.locator('li:has(details[name="inspect"])').first();
  await expect(row).toBeVisible();
  expect(photos).toBe(0);
  await row.locator("summary").click();
  const id = await row.getAttribute("id");
  if (!id) throw new Error("The withheld row has no id");
  await expect(page).toHaveURL(new RegExp(`#${id}$`));
  const load = row.locator("[data-load-photo]");
  if (Number(await row.locator("figure").getAttribute("data-bytes")) > 2500000 || !(await row.locator("figure").getAttribute("data-bytes"))) await load.click();
  await expect(row.locator("[data-photo-status]")).toContainText("does not match");
  await expect(row.locator(".stage img")).toHaveCount(0);
  expect(photos).toBe(1);
  expect(overlays).toBe(0);
  expect(await page.evaluate(() => document.body.scrollWidth)).toBeLessThanOrEqual(375);
  await page.reload();
  await expect(row.locator("details")).toHaveAttribute("open", "");
});

test("number lookup explains a withheld reading and links to the tablet outside text results", async ({ page }) => {
  await page.goto("/search/?mode=ids&q=P100003");
  const notice = page.locator("[data-notes] a");
  await expect(notice).toHaveAttribute("href", "/withheld/no-lines/#P100003");
  await expect(page.locator("[data-results] > li")).toHaveCount(0);
  await expect(page.locator("[data-export]")).toBeHidden();
  await notice.click();
  await expect(page.locator("#P100003")).toBeVisible();
});

test("an unavailable withheld list leaves edition results usable and retries on the next lookup", async ({ page }) => {
  let attempts = 0;
  await page.route("**/data/search/withheld.json", async (route) => {
    if (++attempts === 1) return route.fulfill({ status: 503 });
    const response = await route.fetch();
    const file = await response.json() as WithheldIndex;
    // Simulate a tablet with an edition but no photo reading.
    file.pages[0]!.ids.push("P200002");
    return route.fulfill({ response, json: file });
  });
  await page.goto("/search/?mode=ids&q=P200002");
  const notes = page.locator("[data-notes]");
  const edition = page.locator('[data-results] a[href="https://cdli.invalid/P200002"]');
  await expect(notes).toContainText("Could not check withheld tablets");
  await expect(edition).toBeVisible();
  await page.getByRole("button", { name: "Search", exact: true }).click();
  await expect(notes.locator("a")).toContainText("P200002");
  await expect(page.locator("[data-status]")).toHaveText("1 text record. Photo reading withheld.");
  await expect(edition).toBeVisible();
  await expect(page.locator("[data-results] > li")).toHaveCount(1);
});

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

import { expect, test } from "@playwright/test";

test("period browsing carries the same photo readings into filtered search", async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 700 });
  await page.goto("/browse/");
  await page.getByRole("link", { name: "Ur III", exact: true }).press("Enter");
  const ids = await page.locator("main table a[href^='/tablets/']").allTextContents();
  expect(ids.length).toBeGreaterThan(0);
  await page.getByRole("link", { name: "Filter these readings" }).press("Enter");
  await expect(page.locator('[name="period"]')).toHaveValue("Ur III");
  await expect(page.locator('[name="texts"]')).toHaveValue("drafts");
  const results = page.locator("[data-results] a[href^='/tablets/']");
  await expect(results).toHaveCount(ids.length);
  expect((await results.allTextContents()).sort()).toEqual(ids.sort());
});

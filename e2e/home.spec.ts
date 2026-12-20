import { expect, test } from "@playwright/test";

test("the release example opens the exact pair by keyboard on a narrow screen", async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 700 });
  await page.goto("/");
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(320);
  await page.getByRole("link", { name: "Inspect and cite MU USZ" }).press("Enter");
  await expect(page.locator("[data-citation]")).toContainText("obverse 1, signs 1-2");
  await page.goBack();
  await page.getByRole("link", { name: "MU USZ", exact: true }).press("Enter");
  await expect(page.locator("[data-results] a[href*='P100001/?hit='][href$='#line-0']").first()).toBeVisible();
});

test("home search follows the selected mode and explains its scope", async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 700 });
  await page.goto("/");
  const signs = page.getByRole("radio", { name: "Signs" });
  await signs.focus();
  await page.keyboard.press("ArrowRight");
  await expect(page.getByRole("radio", { name: "Words" })).toBeChecked();
  await expect(page.getByText(/Word search covers/)).toBeVisible();
  await expect(page.getByRole("link", { name: "MU USZ", exact: true })).toBeHidden();
  await page.keyboard.press("ArrowRight");
  await expect(page.getByText(/Enter a P-number/)).toBeVisible();
  await page.getByRole("textbox", { name: "Search terms" }).fill("P100001");
  await page.keyboard.press("Enter");
  await expect(page).toHaveURL(/\/search\/\?mode=ids&q=P100001/);
});

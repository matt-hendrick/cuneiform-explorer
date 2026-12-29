import { expect, test } from "@playwright/test";

test("a release link opens the right period and nested measurement on a phone", async ({ page }) => {
  await page.setViewportSize({ width: 360, height: 800 });
  await page.goto("/release/#h-edited");
  await expect(page.locator("#periods")).not.toHaveAttribute("open", "");
  await expect(page.getByRole("region", {name:"Release files", exact:true})).toBeVisible();
  await expect(page.locator("#h-ur3")).not.toHaveAttribute("open", "");
  await page.goto("/release/#doubt-ur3");
  await expect(page.locator("#doubt-ur3 + dd")).toContainText("raw model score");
  await expect(page.locator("#doubt-ur3")).toBeVisible();
  await page.goto("/release/#measured-ur3");
  await expect(page.locator("#measured-ur3")).toHaveAttribute("open", "");
  await page.goto("/release/#scorecard-ur3");
  await expect(page.locator("#scorecard-ur3")).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(360);
});

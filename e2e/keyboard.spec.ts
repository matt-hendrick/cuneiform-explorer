import { expect, test } from "@playwright/test";

test("skip navigation preserves a pending search and jumps to the submitted results without motion", async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 240 });
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.goto("/search/?mode=signs&q=MU+USZ&texts=drafts");
  await expect(page.locator("[data-results] > li").first()).toBeVisible();
  const query = page.locator("#q");
  await query.fill("MU * SA");
  await page.getByRole("link", { name: "Skip to content" }).press("Enter");
  await expect(query).toHaveValue("MU * SA");
  await page.keyboard.press("Tab");
  await expect(page.getByRole("button", { name: "Jump to results" })).toBeFocused();
  await page.keyboard.press("Enter");
  const status = page.locator("[data-status]");
  await expect(status).toBeFocused();

  expect(await status.evaluate((el) => Math.abs(el.getBoundingClientRect().top))).toBeLessThan(1);
});

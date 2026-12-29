import { expect, test } from "@playwright/test";

test("all dates are visible on a phone and switch both teams' study lists", async ({ page }) => {
  await page.setViewportSize({width: 320, height: 800});
  await page.goto("/research/process/");
  const calendar = page.getByRole("group", { name: /studies by day/i });
  const selected = calendar.locator('[aria-pressed="true"]');
  const panel = page.locator("[data-work]:visible");
  await expect(selected).toHaveAttribute("data-day", "2026-12-28");
  await expect(panel).toHaveAttribute("data-work", "2026-12-28");
  expect(await calendar.evaluate(el => el.scrollWidth)).toBeLessThanOrEqual(await calendar.evaluate(el => el.clientWidth));
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(320);
  await calendar.locator('[data-day="2026-11-21"]').click();
  await expect(panel).toContainText("17 commits credit Claude");
  await expect(panel.locator('a[href="/research/archive/#L-0003"]')).toHaveCount(1);
  await calendar.locator('[data-day="2026-12-13"]').click();
  await expect(panel.getByRole("heading", {level:4})).toHaveText("13 December 2026");
  for (const team of await panel.locator(".desk section").all()) {
    await expect(team.locator("h5 span")).toHaveText(String(await team.locator("li").count()));
  }
  await calendar.locator('[data-day="2026-12-28"]').press("Enter");
  await expect(panel).toHaveAttribute("data-work", "2026-12-28");
  const study = panel.locator('a[href="/research/archive/#I-664"]').first();
  await study.click();
  await expect(page.locator("#scope")).toContainText("I-664");
});

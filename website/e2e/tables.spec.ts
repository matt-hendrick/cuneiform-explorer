import { expect, test } from "@playwright/test";

test("wide tables scroll by keyboard without widening the page", async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 700 });
  for (const [path, name] of [["/release/", "Release files"], ["/periods/ur3/", "Tablets"]] as const) {
    await page.goto(path);
    await page.evaluate(() => document.fonts.ready);
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(320);
    const region = page.getByRole("region", { name, exact: true });
    if (name === "Tablets") {
      const paper = await page.locator("html").evaluate(el => getComputedStyle(el).backgroundColor);
      for (const selector of ["thead th", "tbody td"]) {
        const row = region.locator(selector).first();
        await expect(row).toHaveCSS("background-color", paper);
        await expect(row).toHaveCSS("position", "sticky");
      }
    }
    await region.focus();
    await page.keyboard.press("ArrowRight");
    await expect.poll(() => region.evaluate((el) => el.scrollLeft)).toBeGreaterThan(0);
    expect(await page.evaluate(() => window.scrollX)).toBe(0);
  }
});

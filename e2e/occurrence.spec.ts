import { expect, test } from "@playwright/test";

test("a search hit without photo positions clears the previous strip selection", async ({ page }) => {
  await page.route("https://photos.invalid/p.jpg", (r) => r.fulfill({ contentType: "image/svg+xml",
    body: '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="2000"/>' }));
  await page.goto("/search/?mode=signs&q=MU+USZ");
  const link = page.locator('[data-results] a[href*="P100001/?hit="][href$="#line-2"]');
  await link.focus();
  await page.keyboard.press("Enter");
  const cite = page.locator("[data-cite-passage]");
  await expect(cite).toHaveAttribute("href", /from=2&to=2&hit=/);
  await page.evaluate(() => { location.hash = "line-0"; });
  await page.locator("#line-0 [data-line-label]").click();
  await expect(page.locator(".dot.lit")).toHaveCount(4);
  await page.goBack();
  await expect(page.locator("#line-2 .sign.lit")).toHaveCount(2);
  await expect(page.locator(".dot.lit")).toHaveCount(0);
  await expect(page.locator("[data-selection]")).toBeEmpty();
  await expect(cite).toHaveAttribute("href", /from=2&to=2&hit=/);
  await page.locator("[data-strip]").click();
  await expect(cite).toHaveAttribute("href", /from=0&to=0$/);
});

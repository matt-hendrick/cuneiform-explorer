import { expect, test } from "@playwright/test";

test("an exact ID opens the original finding even when a newer title mentions it", async ({ page }) => {
  await page.goto("/research/archive/");
  const archive = page.locator("#archive");
  await archive.getByRole("searchbox").fill(" f-1380 ");
  await expect(archive.locator("#list a")).toHaveCount(1);
  await expect(archive.locator("article .eyebrow")).toContainText("F-1380");
  await archive.locator("article .correction a").click();
  await expect(archive.locator("article .eyebrow")).toContainText("F-1385");
});

test("follow the correction, browse the study and recover a filtered link", async ({ page }) => {
  await page.goto("/research/archive/#F-1380");
  const archive = page.locator("#archive");
  const article = archive.getByRole("article");
  await article.getByRole("link", { name: "F-1385", exact: true }).click();
  await expect(article.locator(".eyebrow")).toContainText("F-1385");
  await article.locator('a[href="#I-664"]').click();
  await expect(archive.locator("#scope")).toContainText("I-664");
  const field = archive.getByRole("searchbox");
  await field.fill("F-1389");
  await archive.locator("#list a").filter({ hasText: "F-1389" }).first().click();
  await page.reload();
  await expect(article.locator(".eyebrow")).toContainText("F-1389");
  await expect(field).toHaveValue("F-1389");
  await field.fill("no-such-study-xyz");
  await expect(archive.getByRole("status")).toHaveText("No matching findings");
  await archive.getByRole("button", { name: "Clear" }).click();
  await expect(field).toHaveValue("");
  await archive.locator(".activity button:enabled").last().click();
  await expect(archive.locator(".activity [aria-pressed=true]")).toHaveCount(1);
});

test("a phone can return to dated study results", async ({ page }) => {
  await page.setViewportSize({width:360, height:800});
  await page.goto("/research/archive/#I-664");
  const entry = page.locator('#list a[href$="#F-1380"]');
  await expect(entry).toContainText("28 Dec");
  await entry.click();
  await expect(page.locator("article .correction")).toContainText("F-1385");
  await page.getByRole("link", {name:"All results"}).click();
  await expect(entry).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(360);
});

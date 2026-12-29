import { existsSync } from "node:fs";
import { expect, test } from "@playwright/test";

test("a two-sign search opens the exact pair by keyboard on a narrow screen", async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 700 });
  await page.goto("/");
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(320);
  await expect(page.getByText(/Enter at least two signs/)).toBeVisible();
  await expect(page.getByRole("link", {name:"Compare one sign across tablets"})).toHaveAttribute("href","/concordance/");
  const query = page.getByRole("textbox", { name: "Search terms" });
  await query.fill("MU USZ");
  await query.press("Enter");
  const match = page.locator("[data-results] a[href*='P100001/?hit='][href$='#line-0']").first();
  await expect(match).toBeVisible();
  await match.press("Enter");
  await expect(page.locator("#line-0 .tok.lit")).toHaveCount(2);
  await page.locator("[data-cite-passage]").press("Enter");
  await expect(page.locator("[data-citation]")).toContainText("obverse 1, signs 1-2");
});

test("the browser reader opens directly from the homepage when available", async ({ page }) => {
  await page.goto("/");
  const read = page.getByRole("link", { name: "Transcribe a tablet photo" });
  if (!existsSync("dist/read/index.html")) {
    await expect(read).toHaveCount(0);
    return;
  }
  await expect(read).toHaveAccessibleName(/Transcribe a tablet photo.*photo and reading stay in your browser/);
  await read.click();
  await expect(page).toHaveURL(/\/read\/$/);
});

test("compare one sign opens a working example without a query", async ({page}) => {
  await page.goto("/");
  await page.getByRole("link", {name:"Compare one sign across tablets"}).click();
  await expect(page.getByRole("heading", {name:"Compare a sign across tablets"})).toBeVisible();
  await expect(page.locator("[data-status]")).toContainText("Example · ");
  await expect(page.locator("[data-witnesses] mark").first()).toBeVisible();
});

test("home search follows the selected mode and explains its scope", async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 700 });
  await page.goto("/");
  await expect(page.getByText(/Find passages in editions and automated readings/)).toBeVisible();
  const signs = page.getByRole("radio", { name: "Signs" });
  await signs.focus();
  await page.keyboard.press("ArrowRight");
  await expect(page.getByRole("radio", { name: "Words" })).toBeChecked();
  await expect(page.getByText(/Word search covers/)).toBeVisible();
  await expect(page.locator("#home-help .signs").first()).toBeHidden();
  await expect(page.getByRole("link", { name: "Compare one sign across tablets" })).toBeVisible();
  await page.keyboard.press("ArrowRight");
  await expect(page.getByText(/Enter a P-number/)).toBeVisible();
  await page.getByRole("textbox", { name: "Search terms" }).fill("P100001");
  await page.keyboard.press("Enter");
  await expect(page).toHaveURL(/\/search\/\?mode=ids&q=P100001/);
});

test("the sign comparison only carries over a sign query", async ({page}) => {
  await page.goto("/search/?mode=ids&q=P100001");
  const compare = page.locator("[data-compare]");
  await expect(compare).toHaveAttribute("href", "/concordance/");
  await page.locator('[name="mode"][value="words"]').press("Space");
  await page.locator("#q").fill("mu");
  await expect(compare).toHaveAttribute("href", "/concordance/");
  await page.locator('[name="mode"][value="signs"]').press("Space");
  await expect(compare).toHaveAttribute("href", "/concordance/?sign=mu");
});

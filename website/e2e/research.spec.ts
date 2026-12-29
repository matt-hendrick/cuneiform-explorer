import { test, expect } from "@playwright/test";

test("follow a data point to its experiment and reopen a filtered result by URL", async ({ page }) => {
  await page.goto("/research/");
  const chart = page.locator("[data-series]:visible");
  await expect(chart).toHaveAttribute("data-series", "exact");
  await expect(chart).toContainText("5,449 of 18,250 lines matched exactly");
  await chart.getByRole("button").first().click();
  await expect(chart).toHaveAttribute("data-series", "exact");
  await page.getByRole("button", {name:"Sign error rate",exact:true}).click();
  await expect(page.locator("[data-series]:visible [data-value]:visible")).toContainText("Old Babylonian specialist");
  await page.getByRole("link", { name: "Where Reader 1.0 improved on the five-period reader" }).click();
  const open = page.locator("#archive article .eyebrow");
  await expect(open).toContainText("F-1330");
  const url = page.url();
  await page.getByLabel("Search the archive").fill("zzx-no-entry");
  await expect(page.locator("#count")).toContainText("No matching findings");
  await page.goto(url);
  await expect(open).toContainText("F-1330");
  await page.goto("/research/");
  await page.getByRole("button", {name:"Sign F1",exact:true}).click();
  await expect(page.locator("[data-series]").nth(1)).toBeVisible();
});

test("open the interactive comparison from the reader on a narrow display", async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 800 });
  await page.goto("/reader/");
  await page.getByRole("link", { name: "Compare accuracy by period" }).click();
  const results = page.frameLocator("#results");
  await expect(results.getByRole("table").first()).toBeVisible();
  await expect(results.getByRole("button", { name: /Download CSV/ })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(375);
});

test("look up a paper and inspect the associated experiment", async ({ page }) => {
  await page.setViewportSize({ width: 360, height: 800 });
  await page.goto("/research/");
  await page.getByRole("link", { name: "Literature", exact: true }).click();
  await page.getByLabel("Search literature").fill("NabuOCR");
  const paper = page.locator("#literature article:visible").filter({ hasText: "NabuOCR" }).first();
  await paper.locator("li a").first().click();
  await expect(page.locator("#archive article")).toBeVisible();
  await expect(page.getByLabel("Search the archive")).toHaveValue("");
  await expect(page.locator('#archive article a[href^="/research/literature/#"]').first()).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(360);
});

test("trace a finding to its measurements", async ({ page }) => {
  await page.goto("/research/#F-1289");
  await expect(page.locator("#archive article .eyebrow")).toContainText("F-1289");
  await page.getByLabel("With detailed methods").check();
  await expect(page.locator("#count")).toHaveText("17 findings");
  await page.getByLabel("Search the archive").fill("F-1289");
  await page.locator("#list a").click();
  await page.reload();
  await expect(page.getByLabel("With detailed methods")).toBeChecked();
  await page.getByRole("link", { name: "Methods and measurements" }).click();
  await expect(page.locator("article")).toContainText("4,206");
  await page.getByRole("link", { name: /Finding F-1289/ }).click();
  await expect(page.locator("#archive article .eyebrow")).toContainText("F-1289");
});

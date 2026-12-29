import { readFile } from "node:fs/promises";
import { expect, test } from "@playwright/test";

test("the expanded phone comparison fits the wrong-tablet column", async ({ page }) => {
  await page.setViewportSize({ width: 360, height: 800 });
  await page.goto("/benchmark/");
  const report = page.frameLocator("#results");
  await report.getByRole("button", { name: /TRACCERR.*published prompt/ }).click();
  const table = report.locator("#paired table");
  await expect(table.getByRole("columnheader", { name: "Wrong-tablet F1" })).toBeVisible();
  for (const width of [360, 320, 768]) {
    await page.setViewportSize({ width, height: 800 });
    await report.locator("body").evaluate((body, narrow) => {
      body.style.fontFamily = narrow ? "Verdana, monospace" : "";
    }, width === 320);
    for (const mode of ["Scores", "Details"]) {
      await report.getByRole("button", { name: mode, exact: true }).click();
      await expect(table.getByRole("columnheader")).toHaveCount(5);
      expect(await table.evaluate(t => t.parentElement!.scrollWidth <= t.parentElement!.clientWidth)).toBe(true);
      expect(await table.locator("td, th, .pick").evaluateAll(cells =>
        cells.every(c => c.scrollWidth <= c.clientWidth))).toBe(true);
      expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    }
  }
});

test("wrong-tablet scores survive Progress and Transfer in the embedded benchmark", async ({ page }) => {
  await page.goto("/benchmark/");
  const report = page.frameLocator("#results");
  const progress = new Map<string, number>();
  for (const tab of ["Progress", "Transfer"]) {
    await report.getByRole("button", { name: tab, exact: true }).click();
    const pending = page.waitForEvent("download");
    await report.getByRole("button", { name: /Download CSV/ }).click();
    const csv = await readFile(await (await pending).path(), "utf8");
    // The report quotes every field, including names containing commas.
    const rows = csv.trimEnd().split(/\r?\n/).map(line => line.slice(1, -1).split('","'));
    const header = rows.shift()!;
    const column = header.indexOf("wrong_tablet_sign_f1");
    expect(column).toBeGreaterThanOrEqual(0);
    expect(rows).toHaveLength(tab === "Progress" ? 4 : 144);
    const controls = new Map<string, number>();
    for (const row of rows) {
      const value = row[column]!;
      expect(value.trim()).not.toBe("");
      expect(Number(value)).toBeGreaterThanOrEqual(0);
      expect(Number(value)).toBeLessThanOrEqual(1);
      const key = row[header.indexOf("system_id")]! + "/" + row[header.indexOf("period")]!;
      controls.set(key, Number(value));
    }
    expect(controls.size).toBe(rows.length);
    if (tab === "Progress") {
      const cells = report.locator("tbody tr td:last-child");
      await expect(cells).toHaveText([...controls.values()].map(score => (100 * score).toFixed(1) + "%"));
      for (const [key, score] of controls) progress.set(key, score);
    } else {
      for (const [key, score] of progress) expect(controls.get(key), key).toBe(score);
    }
  }
});

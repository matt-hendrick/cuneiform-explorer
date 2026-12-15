import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";

async function download(page: Page, name: string) {
  const pending = page.waitForEvent("download");
  await page.getByRole("button", { name, exact: true }).click();
  return readFile(await (await pending).path());
}

test("a private edition keeps original bytes and records only changed lines", async ({ page }) => {
  await page.route("https://photos.invalid/**", (route) => route.abort());
  await page.goto("/tablets/P100001/");
  await page.getByRole("link", { name: "Edit a private copy" }).click();
  const original = await (await page.request.get("/tablets/P100001.atf")).body();
  expect(await download(page, "Download ATF")).toEqual(original);
  const field = page.getByRole("textbox", { name: "obverse 1. Revised reading" });
  const save = page.getByRole("button", { name: "Download ATF", exact: true });
  await field.fill("[mu");
  await expect(field).toHaveAttribute("aria-invalid", "true");
  await expect(save).toBeDisabled();
  await page.getByRole("button", { name: "Revert" }).click();
  await expect(field).toHaveValue("mu usz-sa ki");
  await field.fill("mu? usz# [sa] ki");
  const revised = await download(page, "Download ATF");
  expect(revised.toString()).toContain("1. mu? usz# [sa] ki\n2. sze gur\n@reverse\n1. a? mu usz\n");
  const record: unknown = JSON.parse((await download(page, "Download change record")).toString());
  expect(record).toMatchObject({
    source: { release: "t0", tablet: "P100001", sha256: createHash("sha256").update(original).digest("hex") },
    changes: [{ originalRow: 4, original: "mu usz-sa ki", revised: "mu? usz# [sa] ki" }],
  });
  expect((await (await page.request.get("/tablets/P100001.atf")).body())).toEqual(original);
  const result = await new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa", "wcag21aa", "wcag22aa"]).analyze();
  expect(result.violations.map((v) => v.id)).toEqual([]);
  await page.setViewportSize({ width: 360, height: 800 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(360);
  await page.reload();
  await expect(field).toHaveValue("mu usz-sa ki");
});

test("a stale ATF download cannot be edited", async ({ page }) => {
  await page.route("**/tablets/P100001.atf", (route) => route.fulfill({ body: "&P100001 = changed" }));
  await page.goto("/edit/?tablet=P100001");
  await expect(page.locator("[data-status]")).toContainText("differs from the release");
  await expect(page.locator("textarea")).toHaveCount(0);
});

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
  await page.getByRole("link", { name: "Edit in browser" }).click();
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

test("similar texts search the revised reading on request and send none of it", async ({ page }) => {
  const requests: { url: string; method: string; body: string | null }[] = [];
  page.on("request", (r) => { requests.push({ url: r.url(), method: r.method(), body: r.postData() }); });
  await page.goto("/edit/?tablet=P100001");
  const field = page.getByRole("textbox", { name: "reverse 1. Revised reading" });
  const panel = page.locator("[data-parallels]");
  const find = panel.getByRole("button", { name: "Find similar texts" });
  await field.fill("mu usz sa DU");
  const before = requests.length;
  expect(requests.some((r) => r.url.includes("/signgrams/"))).toBe(false);
  await find.click();
  const match = panel.locator("li").filter({ hasText: "P200002" });
  await expect(match).toContainText("reverse 1");
  await expect(match).toContainText("MU USZ SA DU");
  await expect(match).toContainText("Only in your revision");
  await expect(panel.locator("li").filter({ hasText: "P100001" })).toHaveCount(0);
  await expect(panel.getByRole("status")).toContainText("1 revised line");
  const sent = requests.slice(before);
  expect(sent.some((r) => r.url.includes("/signgrams/"))).toBe(true);
  for (const r of sent) {
    expect(r.method).toBe("GET");
    expect(r.body).toBeNull();
    expect(new URL(r.url).origin).toBe(new URL(page.url()).origin);
    expect(decodeURIComponent(r.url)).not.toMatch(/usz|USZ|\bDU\b|mu sa/);
  }
  expect(page.url()).toMatch(/\/edit\/\?tablet=P100001$/);
  expect(await page.evaluate(() => localStorage.length + sessionStorage.length)).toBe(0);
  // Results refresh only on request; an ambiguous value makes the search unavailable rather than guessed.
  await field.fill("mu lugal");
  await expect(panel.locator("li")).toHaveCount(0);
  await expect(panel.getByRole("status")).toContainText("Search again");
  await find.click();
  await expect(panel.getByRole("status")).toContainText("unavailable for this revision. reverse 1: lugal");
  await expect(page.locator(".revision").last()).toContainText("a? mu usz");
});

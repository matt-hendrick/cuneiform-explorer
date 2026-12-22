import { expect, test } from "@playwright/test";

// Reads the synthetic release's second spelling (tests/fixture.ts altSpelling); a release without it skips.
test("a match only the second spelling holds is shown and explained; its shards load once and only when needed", async ({ page }) => {
  const second: string[] = [];
  page.on("request", (r) => { if (r.url().includes("/data/signgrams-alt/")) second.push(r.url()); });
  await page.goto("/search/?mode=signs&q=MU+USZ&texts=drafts");
  const downloads = page.locator("[data-export]");
  test.skip((await downloads.getAttribute("data-alt")) === null || (await downloads.getAttribute("data-release")) !== "t0",
    "not the synthetic release with a second spelling");
  await expect(page.locator("[data-results] > li").first()).toBeVisible();
  expect(second).toEqual([]);
  await page.goto("/search/?mode=signs&q=MU+USZ+U&texts=editions");
  const results = page.locator("[data-results] > li");
  await expect(results).toHaveCount(1);
  await expect(results.first()).toContainText("BM.1");
  await expect(results.first()).toContainText("index slots 2–4, found under the second spelling of sign names");
  await expect(page.locator("[data-notes]")).toContainText("One match in a text record was found only under a second spelling of sign names");
  expect(second.length).toBeGreaterThan(0);
  expect(new Set(second).size).toBe(second.length);
  await page.goto("/search/?mode=signs&q=LU+SZE&texts=editions");
  await expect(page.locator("[data-results] > li")).toHaveCount(1);
  await expect(page.locator("[data-results]")).not.toContainText("second spelling");
  await expect(page.locator("[data-notes]")).not.toContainText("second spelling");
});

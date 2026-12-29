import { expect, test, type Page } from "@playwright/test";

/** Skips unless PAGE (a search page) is of the synthetic release with a second spelling (tests/fixture.ts altSpelling). */
async function skipUnlessSecond(page: Page) {
  const downloads = page.locator("[data-export]");
  test.skip((await downloads.getAttribute("data-alt")) === null || (await downloads.getAttribute("data-release")) !== "t0",
    "not the synthetic release with a second spelling");
}

// Reads the synthetic release's second spelling (tests/fixture.ts altSpelling); a release without it skips.
test("a match only the second spelling holds is shown and explained; its shards load once and only when needed", async ({ page }) => {
  const second: string[] = [];
  page.on("request", (r) => { if (r.url().includes("/data/signgrams-alt/")) second.push(r.url()); });
  await page.goto("/search/?mode=signs&q=MU+USZ&texts=drafts");
  await skipUnlessSecond(page);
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

test("a passage's search in edited texts uses and labels the second spelling", async ({ page }) => {
  await page.setViewportSize({ width: 360, height: 740 });
  await page.goto("/search/?mode=signs&q=MU+USZ");
  await skipUnlessSecond(page);
  await page.locator('a[href*="P100002/?hit"]').first().click();
  await page.locator("[data-current-cite]").click();
  const panel = page.locator("[data-records]");
  await panel.getByLabel("Last sign").selectOption("2");
  await panel.getByRole("button").click();
  await expect(panel).toContainText("4 matches in 3 text records");
  await panel.getByRole("listitem").filter({ hasText: "CDLI P100002" }).locator("summary").click();
  await expect(panel.getByText("obverse 2, index slot 1, found under the second spelling of sign names")).toBeVisible();
});

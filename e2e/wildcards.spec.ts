import type { EditedLinesChunk } from "../src/lib/search/data";
import { expect, test } from "@playwright/test";

test("edition wildcard spans use pair coverage, while exact hits retain their slot numbers", async ({ page }) => {
  const results = page.locator("[data-results]");
  await page.goto("/search/?mode=signs&q=MU+USZ+*&texts=editions");
  await expect(results.locator(":scope > li")).toHaveCount(3);
  await expect(results).toContainText("index slot 2");
  // Leave the known pair at slot zero on text 3, but put a gap after it.
  await page.route("**/data/search/edited-lines/0.json", async (route) => {
    const response = await route.fetch();
    const data = await response.json() as EditedLinesChunk;
    data["3"]![0]![4] = 1;
    await route.fulfill({ response, json: data });
  });
  await page.reload();
  await expect(results.locator(":scope > li")).toHaveCount(2);
  await expect(results).not.toContainText("P200002");
  await page.goto("/search/?mode=signs&q=MU+USZ&texts=editions");
  await expect(results).toContainText("P200002");
});

import { shardOf, parseShard } from "../src/lib/release/shards";
import type { CheckShard } from "../src/lib/search/data";
import { expect, test } from "@playwright/test";

test("edition wildcard spans use pair coverage, while exact hits retain their slot numbers", async ({ page }) => {
  const results = page.locator("[data-results]");
  await page.goto("/search/?mode=signs&q=MU+USZ+*&texts=editions");
  await expect(results.locator(":scope > li")).toHaveCount(3);
  await expect(results.locator(":scope > li").filter({ hasText: "BM.1" })).toContainText("index slots 2–4");
  // Leave the known pair at slot zero on text 3, but put a gap after it.
  const hh = await shardOf("MU USZ");
  const pair = parseShard(await (await page.request.get(`/data/signgrams/2/${hh}.bin`)).body(), hh);
  const index = pair.head.grams["MU USZ"]![0] + pair.postings("MU USZ").findIndex((p) => p.tid === 3);
  await page.route("**/data/search/checks/*.json", async (route) => {
    const response = await route.fetch();
    const data = await response.json() as CheckShard;
    data.checks[index] = 0;
    await route.fulfill({ response, json: data });
  });
  await page.reload();
  await expect(results.locator(":scope > li")).toHaveCount(2);
  await expect(results).not.toContainText("P200002");
  await page.goto("/search/?mode=signs&q=MU+USZ&texts=editions");
  await expect(results).toContainText("P200002");
});

test("clearing a wildcard aborts pending verification and leaves the search empty", async ({ page }) => {
  const path = "**/data/search/checks/*.json";
  const pending = page.waitForRequest(path);
  await page.route(path, () => {});
  await page.goto("/search/?mode=signs&q=MU+USZ+*&texts=editions");
  const request = await pending;
  const aborted = page.waitForEvent("requestfailed", (r) => r === request);
  await page.getByRole("button", { name: "Clear" }).click();
  await aborted;
  await expect(page.locator("[data-status]")).toBeEmpty();
  await expect(page.locator("[data-results]")).toBeEmpty();
});

test("verification rejects stale checks and mismatched pair order", async ({ page }) => {
  for (const field of ["manifest", "pairs"]) {
    await page.route("**/data/search/checks/*.json", async (route) => {
      const response = await route.fetch();
      await route.fulfill({ response, json: { ...await response.json() as CheckShard, [field]: "old" } });
    }, { times: 1 });
    await page.goto("/search/?mode=signs&q=MU+USZ+*");
    await expect(page.locator("[data-status]")).toContainText("Pair index differs");
    await expect(page.locator("[data-results]")).toBeEmpty();
    await expect(page.locator("[data-export]")).toBeHidden();
  }
});

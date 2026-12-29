import { expect, test } from "@playwright/test";

test("between signs keeps draft positions, release and empty readings distinct", async ({ page }) => {
  await page.goto("/search/");
  await page.getByText("Search tips", { exact: true }).click();
  await page.getByRole("link", { name: "Find what’s read between two signs" }).click();
  await page.getByLabel("First sign").fill("mu");
  await page.getByLabel("Last sign").fill("uš");
  await page.getByRole("button", { name: "Find passages" }).click();
  await expect(page.getByRole("status")).toContainText("3 occurrences on 2 tablets");
  const rows = page.locator("[data-context] li");
  await expect(rows).toHaveCount(3);
  await expect(page.getByRole("navigation", { name: "Occurrence pages" })).toContainText("No sign read between");
  await expect(rows.nth(1)).toContainText("Low line confidence");
  await expect(rows.first()).toContainText("97% · 92%");
  await rows.first().getByRole("link", { name: "Cite" }).click();
  await expect(page.locator("[data-citation]")).toContainText("signs 1-2");
  await page.goBack();
  await rows.nth(1).getByRole("link").first().click();
  await expect(page.locator("#line-2 .sign.lit")).toHaveCount(2);
  await page.goto("/between/?first=MU&last=KI");
  await expect(rows).toHaveCount(1);
  await expect(rows.locator("mark")).toHaveCount(4);
  await page.goto("/between/?first=KI&last=MU");
  await expect(page.getByRole("status")).toContainText("0 occurrences");
});

test("bad requests and missing or stale assets never become empty results", async ({ page }) => {
  await page.goto("/between/?first=MU&last=*");
  await expect(page.getByRole("status")).toContainText("one known sign");
  await page.goto("/between/?first=MU&last=SA&page=2");
  await expect(page.getByRole("status")).toContainText("Unknown group");
  for (const status of [404, 200]) {
    await page.route("**/data/concordance/*.json", (route) => route.fulfill({ status, body: "{}" }));
    await page.goto("/between/?first=MU&last=SA");
    await expect(page.getByRole("status")).toContainText(status === 404 ? "HTTP 404" : "digest mismatch");
    await expect(page.locator("[data-context] li")).toHaveCount(0);
  }
});

test("a wildcard gap offers a separate photo lookup without losing the original query", async ({ page }) => {
  const original = "/search/?mode=signs&q=MU+*+USZ&texts=editions";
  await page.goto(original);
  const lookup = page.getByRole("link", { name: /zero to two signs/ });
  await expect(page.locator("[data-notes]")).toContainText("without filters or edited texts");
  await lookup.press("Enter");
  await expect(page.getByRole("status")).toContainText("3 occurrences on 2 tablets");
  await page.goBack();
  await expect(page.locator("#q")).toHaveValue("MU * USZ");
  await expect(page.locator('[name="texts"]')).toHaveValue("editions");
  await page.goto("/search/?mode=signs&q=MU+*+*+*+USZ");
  await expect(page.locator("[data-status]")).toContainText("needs two sign names");
  await expect(lookup).toHaveCount(0);
});

test("signs typed before the page scripts load survive initialization", async ({ page }) => {
  const gate = Promise.withResolvers<undefined>();
  await page.route("**/*.js", async route => {
    await gate.promise;
    await route.continue();
  });
  await page.goto("/between/", { waitUntil: "commit" });
  const first = page.getByLabel("First sign");
  const last = page.getByLabel("Last sign");
  try {
    await first.fill("mu");
    await last.fill("uš");
  } finally {
    gate.resolve(undefined);
  }
  await expect(page.locator("#names option").first()).toBeAttached();
  await expect(first).toHaveValue("mu");
  await expect(last).toHaveValue("uš");
});

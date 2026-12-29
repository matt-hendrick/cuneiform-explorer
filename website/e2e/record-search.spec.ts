import { expect, test } from "@playwright/test";

test("expand a cited hit in edited texts without changing the citation", async ({ page }) => {
  await page.setViewportSize({ width: 360, height: 740 });
  await page.goto("/search/?mode=signs&q=MU+USZ");
  await page.locator('a[href*="P100002/?hit"]').first().click();
  await page.locator("[data-current-cite]").click();
  const panel = page.locator("[data-records]");
  const citation = page.locator("[data-citation]");
  await expect(citation).toContainText("signs 1-2");
  const original = (await citation.textContent())!;
  await panel.getByLabel("Last sign").selectOption("3");
  const all = panel.getByRole("link", { name: "Search readings and edited texts" });
  await expect(all).toHaveAttribute("href", /q=MU\+U%C5%A0\+SA&texts=all&scope=line/);
  await all.click();
  await expect(page.locator('[name="q"]')).toHaveValue("MU U\u0160 SA");
  await page.goBack();
  await expect(panel.getByLabel("Last sign")).toHaveValue("3");
  await page.goForward();
  await expect(page.locator('[name="q"]')).toHaveValue("MU U\u0160 SA");
  await page.goBack();
  await expect(panel.getByLabel("Last sign")).toHaveValue("3");
  await expect(panel.locator("[data-found]")).toBeEmpty();
  await expect(citation).toHaveText(original);
  await panel.getByRole("button").click();
  await expect(panel).toContainText("3 matches in 3 text records");
  await expect(page).toHaveURL(/#records=1-3$/);
  await page.reload();
  await panel.getByRole("listitem").filter({ hasText: "eBL BM.1" }).locator("summary").click();
  await expect(panel.getByText("obverse 1, position 2", { exact: true }).first()).toBeVisible();
  await expect(citation).toHaveText(original);
  await panel.getByText("All edited matches and downloads").click();
  await expect(page.locator('[name="q"]')).toHaveValue("MU UŠ SA");
  await expect(page.locator('[name="texts"]')).toHaveValue("editions");
  await expect(page.locator("[data-total]")).toContainText("3 rows");
  await page.goBack();
  await expect(panel).toContainText("3 matches in 3 text records");
  await panel.getByLabel("Last sign").selectOption("2");
  await expect(panel.locator("[data-found]")).toBeEmpty();
  await expect(citation).toHaveText(original);
  await all.click();
  await expect(page.locator('[name="texts"]')).toHaveValue("all");
  await expect(page.locator('[name="q"]')).toHaveValue("MU UŠ");
  await expect(page.locator('a[href*="P100002/?hit"]').first()).toBeVisible();
  await page.goBack();
  await expect(citation).toHaveText(original);
});

test("an unfinished query and mode survive search startup, but not history navigation", async ({ page }) => {
  const gate = Promise.withResolvers<undefined>();
  await page.route("**/*.js", async route => {
    await gate.promise;
    await route.continue();
  });
  await page.goto("/search/?mode=signs&q=MU+USZ", { waitUntil: "commit" });
  const q = page.locator("#q");
  const ids = page.locator("input[name=mode][value=ids]");
  try {
    await page.locator("label:has(input[name=mode][value=ids])").first().click();
    await q.fill("P100002");
  } finally {
    gate.resolve(undefined);
  }
  await expect(page.locator("[data-sign-options]")).toBeHidden();
  await expect(q).toHaveValue("P100002");
  await expect(ids).toBeChecked();
  await q.press("Enter");
  await expect(page).toHaveURL(/P100002/);
  await page.goBack();
  await expect(q).toHaveValue("MU USZ");
  await expect(page.locator("input[name=mode][value=signs]")).toBeChecked();
});

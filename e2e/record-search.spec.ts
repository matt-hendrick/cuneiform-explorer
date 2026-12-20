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
  await panel.getByRole("button").click();
  await expect(panel).toContainText("3 matches in 3 text records");
  await expect(page).toHaveURL(/#records=1-3$/);
  await page.reload();
  await panel.getByRole("listitem").filter({ hasText: "eBL BM.1" }).locator("summary").click();
  await expect(panel.getByText("obverse 1, index slot 2", { exact: true }).first()).toBeVisible();
  await expect(citation).toHaveText(original);
  await panel.getByText("All results and downloads").click();
  await expect(page.locator('[name="q"]')).toHaveValue("MU USZ SA");
  await expect(page.locator('[name="texts"]')).toHaveValue("editions");
  await expect(page.locator("[data-total]")).toContainText("3 rows");
  await page.goBack();
  await expect(panel).toContainText("3 matches in 3 text records");
  await panel.getByLabel("Last sign").selectOption("2");
  await expect(panel.locator("[data-found]")).toBeEmpty();
  await expect(citation).toHaveText(original);
});

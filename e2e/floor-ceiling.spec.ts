import { expect, test, type Page } from "@playwright/test";

// The fixture's only calibrated period reaches 98%, above the slider's top. Serve the search page with a lower
// ceiling to see how a minimum the period cannot reach is explained.
async function lowCeiling(page: Page, ceiling = "0.5") {
  await page.route("**/search/**", async (route) => {
    if (route.request().resourceType() !== "document") return route.continue();
    const response = await route.fetch();
    const html = (await response.text()).replace(/data-ceiling="[^"]+"/g, `data-ceiling="${ceiling}"`);
    expect(html).toContain(`data-ceiling="${ceiling}"`);
    await route.fulfill({ response, body: html });
  });
}

test("a minimum above a period's ceiling names the period and offers the reset with other matches", async ({ page }) => {
  await lowCeiling(page);
  await page.goto("/search/?mode=signs&q=mu+usz+*+ki&floor=0.6");
  const notes = page.locator("[data-notes]");
  await expect(notes).toContainText("This minimum excludes all photo readings from Ur III: no sign there has a confidence above 50%.");
  const retry = page.getByRole("button", { name: "Search without the confidence minimum" });
  await expect(retry).toBeVisible();
  await retry.click();
  await expect(page.locator("#floor")).toHaveValue("0");
  await expect(notes).not.toContainText("no sign there has a confidence above");
  await expect(page.locator("[data-status]")).toContainText("photo reading");
});

test("a minimum above the only period's ceiling explains the empty result", async ({ page }) => {
  // At 95% the fixture's photo readings no longer match; the served ceiling says why.
  await lowCeiling(page, "0.9");
  await page.goto("/search/?mode=signs&q=mu+usz+*+ki&texts=drafts&floor=0.95");
  await expect(page.locator("[data-status]")).toHaveText("No match with the current confidence minimum");
  await expect(page.locator("[data-notes]")).toContainText("Ur III: no sign there has a confidence above 90%");
  await expect(page.getByRole("button", { name: "Search without the confidence minimum" })).toBeVisible();
});

test("a minimum below the period's ceiling adds no ceiling note", async ({ page }) => {
  await page.goto("/search/?mode=signs&q=mu+usz+*+ki&floor=0.6");
  await expect(page.locator("[data-status]")).not.toHaveText("");
  await expect(page.locator("[data-notes]")).not.toContainText("no sign there has a confidence above");
});

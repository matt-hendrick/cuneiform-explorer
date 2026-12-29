import { test, expect } from "@playwright/test";

test("Back restores a research day and the evidence link on a narrow screen", async ({page})=>{
  await page.setViewportSize({width:375,height:768});
  await page.goto("/research/#timeline");
  const cell=page.locator('#timeline [data-cell][aria-label^="21 Dec"][aria-label*="Layout"]');
  await cell.click();
  const link=page.locator('#timeline .results a[href="/research/archive/#F-0918"]');
  await link.click();
  await expect(page).toHaveURL(/\/research\/archive\/#F-0918$/);
  await page.goBack();
  await expect(cell).toHaveAttribute("aria-pressed","true");
  await expect(cell).toBeInViewport();
  await expect(link).toBeFocused();
  await expect(link).toBeInViewport();
  await page.goForward();
  await expect(page).toHaveURL(/\/research\/archive\/#F-0918$/);
  await page.goBack();
  await expect(link).toBeFocused();
  await expect(link).toBeInViewport();
});

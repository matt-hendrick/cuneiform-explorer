import { expect, test } from "@playwright/test";

test("the research timeline connects actual findings and supports chronological keyboard navigation", async ({ page }) => {
  await page.goto("/research/");
  const timeline = page.locator("#timeline");
  const points = timeline.locator("[data-ref]");
  expect(await points.count()).toBe(await page.locator("details[data-topic]").count());
  const selected = timeline.locator("[data-ref][aria-pressed=true]");
  await selected.focus();
  await expect(timeline.locator(".caption")).toContainText((await selected.getAttribute("data-title"))!);
  const next = points.nth(await points.evaluateAll(els => els.findIndex(el => el.getAttribute("aria-pressed") === "true")) + 1);
  await page.keyboard.press("ArrowRight");
  await expect(next).toBeFocused();
  await expect(next).toHaveAttribute("aria-pressed", "true");
  const labels = timeline.getByLabel("Labels", { exact: true });
  await labels.uncheck();
  await expect(timeline.locator(".annotation")).toHaveCount(0);
  await labels.check();
  await expect(timeline.locator(".annotation").first()).toBeVisible();
  const failed = timeline.getByRole("button", { name: "Setbacks", exact: true });
  await failed.click();
  await expect(selected).toHaveAttribute("data-kind", "negative");
  await timeline.getByRole("button", { name: "Next finding" }).click();
  await expect(selected).toHaveAttribute("data-kind", "negative");
  await failed.click();
  const ids = (await selected.getAttribute("data-near"))!.split(" ");
  await timeline.locator(".connections button").first().click();
  expect(ids).toContain(await selected.getAttribute("data-ref"));
});

test("a narrow screen follows a related experiment to the evidence", async ({ page }) => {
  await page.setViewportSize({ width: 360, height: 800 });
  await page.goto("/research/");
  const timeline = page.locator("#timeline");
  const peer = timeline.locator(".thread button:enabled").first();
  const title = await peer.evaluate(el => el.lastChild?.textContent ?? "");
  await peer.click();
  await expect(timeline.locator(".thread button:disabled")).toContainText(title);
  await page.getByLabel("Search experiments").fill("zzx-no-entry");
  await timeline.locator(".open").click();
  await expect(page.locator("details[data-topic][open]:target")).toContainText(title);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(360);
});

test("early Claude trials are visible with their original comparison sets", async ({ page }) => {
  await page.goto("/research/");
  await page.setViewportSize({width:360, height:800});
  await page.getByRole("button",{name:"Sign F1", exact:true}).click();
  await page.getByRole("button",{name:/Middle Babylonian fine-tune/}).click();
  await expect(page.locator("[data-series]:visible [data-point][aria-pressed=true]")).toHaveAttribute("aria-label", /Middle Babylonian fine-tune/);
  await page.locator("#claude-runs").click();
  await expect(page.locator("#scores tr")).toHaveCount(17);
  await expect(page.locator("#scores tr").first()).toContainText("4.72%");
  await page.locator("select[name=set]").selectOption("ur3-dev");
  await expect(page.locator("#scores")).toContainText("20.07%");
  await page.locator('a[href="#L-0003"]').first().click();
  await expect(page.locator("#L-0003")).toHaveAttribute("open", "");
  await page.locator("#L-0003").getByText("Methods and measurements", {exact:true}).click();
  await expect(page.locator("article")).toContainText("889");
});

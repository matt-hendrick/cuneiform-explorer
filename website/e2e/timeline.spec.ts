import { expect, test } from "@playwright/test";

test("the early Claude comparison links to its measurements on a narrow display", async ({ page }) => {
  await page.goto("/research/");
  await page.setViewportSize({width:360, height:800});
  await page.getByRole("button",{name:"Sign F1", exact:true}).click();
  await page.getByRole("button",{name:/Four-period reader adapted to Middle Babylonian/}).click();
  await expect(page.locator("[data-series]:visible [data-point][aria-pressed=true]")).toHaveAttribute("aria-label", /Four-period reader adapted to Middle Babylonian/);
  const comparison = page.locator(".early");
  await expect(comparison).toContainText("4.72%");
  await expect(comparison).toContainText("20.07%");
  await comparison.getByRole("link", {name: "Claude"}).click();
  await expect(page.locator("#archive article .eyebrow")).toContainText("L-0003");
  await page.locator("#archive article").getByText("Methods and measurements", {exact:true}).click();
  await expect(page.locator("article")).toContainText("889");
});

test("each topic and day leads to its evidence, including the archive", async ({ page }) => {
  await page.goto("/research/");
  const chart=page.locator("#timeline");
  const records=await chart.locator("[data-groups]").evaluate(node=>JSON.parse(node.textContent) as {items:{id:string}[]}[]);
  const ids=records.flatMap(g=>g.items.map(r=>r.id));
  expect(new Set(ids).size).toBe(ids.length);
  expect(ids.length).toBeGreaterThan(1000);
  const idx=records.findIndex(g=>g.items.some(r=>r.id==="F-1380"));
  await chart.locator("[data-cell]").nth(idx).click();
  await chart.locator('.results a[href="/research/archive/#F-1380"]').click();
  await expect(page.locator("#archive article")).toContainText("Superseded");
});

test("turning points lead to evidence and fit on a phone", async ({page})=>{
  await page.setViewportSize({width:360,height:800});
  await page.goto("/research/");
  const chart=page.locator("#timeline");
  for(const button of await chart.locator("[data-jump]").all()){
    await button.click();
    const id=await button.getAttribute("data-jump");
    await expect(chart.locator("[data-story]:visible")).toHaveAttribute("data-story",id!);
    await expect(chart.locator(".results a").first()).toHaveAttribute("href","/research/archive/#"+id!);
  }
  expect(await page.evaluate(()=>document.documentElement.scrollWidth)).toBeLessThanOrEqual(360);
});

test("a highlighted branch opens the related finding within its day", async ({ page }) => {
  await page.setViewportSize({width:1360,height:850});
  await page.goto("/research/#timeline");
  const chart = page.locator("#timeline");
  const source = chart.locator('[data-cell][aria-label^="30 Nov"][aria-label*="Sign recognition"]');
  await source.focus();
  await page.keyboard.press("Enter");
  await expect(chart.locator(".results a").first()).toHaveAttribute("href", "/research/archive/#F-0153");
  const title = "The last two signs of a line were particularly vulnerable";
  const label = chart.getByRole("button", {name:title, exact:true});
  await expect(label).toBeVisible();
  await label.click();
  await expect(chart.locator(".results a").first()).toHaveAttribute("href", "/research/archive/#F-0197");
  await expect(chart.locator(".reading a:visible")).toHaveAttribute("href", "/research/archive/#F-0197");
});

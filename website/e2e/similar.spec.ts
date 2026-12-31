import { expect, test } from "@playwright/test";

test("an edited example links to its exact three signs in the reading", async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 680 });
  await page.goto("/tablets/P100002/");
  const summary = page.locator("summary", { hasText: "Similar texts" });
  await summary.click();
  const row = summary.locator("..").getByRole("listitem").first();
  await expect(row).toContainText("this tablet’s edition");
  await expect(row.locator("[data-shared-signs]")).toHaveText("LU ŠE GUR");
  await row.locator("summary").click();
  // The longest match comes first, then another matching line, each beside its edition line.
  await expect(row.locator("mark")).toHaveText(["LU ŠE GUR", "LU ŠE GUR", "MU UŠ SA", "MU UŠ SA"]);
  await expect(row.getByRole("link", { name: "Edition obverse 2" })).toHaveAttribute("href", "https://cdli.invalid/P100002");
  await expect(row.getByRole("link", { name: "Edition obverse 1" })).toHaveAttribute("href", "https://cdli.invalid/P100002");
  await expect(row.getByRole("link", { name: "Photo reading obverse 1" })).toHaveAttribute("href", /^\/tablets\/P100002\/.*#line-0$/);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(320);
  await expect(row.getByRole("link", { name: "P100002" })).toHaveAttribute("href", "https://cdli.invalid/P100002");
  await row.getByRole("link", { name: "Photo reading obverse 2" }).click();
  await expect(page.locator("#line-1 .tok.lit")).toHaveCount(3);
  await page.setViewportSize({ width: 320, height: 240 });
  await page.locator(".tok[tabindex='0']").first().focus();
  for (const label of ["Download or edit", "Reading key"]) {
    await page.keyboard.press("Shift+Tab");
    const focused = page.locator(":focus");
    await expect(focused).toHaveText(label);
    expect(await focused.evaluate((el) => {
      const r = el.getBoundingClientRect();
      return el.contains(document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2));
    })).toBe(true);
  }
  await expect(page.locator("[data-current-cite]")).toHaveAttribute("href", /from=1&to=1&hit=/);
});

test("sign comparisons retain the selected period on reload", async ({ page }) => {
  await page.goto("/concordance/?sign=MU");
  const periods = page.getByRole("combobox", { name: "Period" });
  await periods.selectOption({label:"Ur III"});
  await page.getByRole("button", {name:"Compare", exact:true}).click();
  await expect(page).toHaveURL(/period=ur3/);
  await expect(page.locator("[data-witnesses] article").first()).toContainText("Ur III");
  await page.reload();
  await expect(periods).toHaveValue("ur3");
  await expect(page.locator("[data-witnesses] article").filter({hasNotText:"Ur III"})).toHaveCount(0);
});

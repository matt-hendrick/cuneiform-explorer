// The main pages of the built site: no WCAG 2.2 A/AA violation (axe), and the tablet view and search work.
import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";

const TAGS = ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"];

/** The tablet used below: the first tablet listed on the period page with a photo the model read at a known size. */
async function firstTablet(page: Page): Promise<string> {
  await page.goto("/periods/ur3/");
  const href = await page.locator("table a[href^='/tablets/']").first().getAttribute("href");
  if (!href) throw new Error("the period page lists no tablet");
  return href;
}

async function noViolations(page: Page) {
  const { violations } = await new AxeBuilder({ page }).withTags(TAGS).analyze();
  expect(violations.map((v) => `${v.id}: ${v.nodes.slice(0, 3).map((n) => n.target.join(" ")).join(", ")}`)).toEqual([]);
}

for (const path of ["/", "/release/", "/browse/", "/periods/ur3/", "/search/?mode=signs&q=MU+USZ+SA"]) {
  test(`${path} has no accessibility violations`, async ({ page }) => {
    await page.goto(path);
    if (path.startsWith("/search")) await expect(page.locator("[data-results] > li").first()).toBeVisible();
    await noViolations(page);
  });
}

test("a tablet page: accessible, its views switch, words light their signs, links work by keyboard", async ({ page }) => {
  const href = await firstTablet(page);
  await page.goto(href);
  await noViolations(page);
  const text = page.locator("[data-tablet-text]");
  await page.getByText("Signs", { exact: true }).click();
  await expect(page.locator("[data-tablet-text] .line").first()).toBeVisible();
  await expect(text).toHaveClass(/mode-signs/);
  await expect(text.locator(".reading").first()).toBeHidden();
  await page.getByText("Signs and words").click();
  const first = text.locator(".tok[tabindex='0']");
  await first.focus();
  await expect(first).toHaveClass(/lit/);
  await page.keyboard.press("ArrowRight");
  await expect(text.locator(".tok").nth(1)).toBeFocused();
  await expect(page.locator("meta[name='citation_title']")).toHaveAttribute("content", /reading of the signs/);
});

test("the photo: a photo of another size is reported as changed and gets no overlay; the right size gets one", async ({ page }) => {
  const href = await firstTablet(page);
  await page.goto(href);
  const fig = page.locator("[data-photo]");
  const [w, h, src] = await Promise.all(["data-read-w", "data-read-h", "data-src"].map(async (a) => (await fig.getAttribute(a))!));
  const svg = (width: string, height: string) => `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}"><rect width="100%" height="100%" fill="#c96"/></svg>`;
  const load = async (width: string, height: string) => {
    await page.unrouteAll();
    await page.route(src!, (r) => r.fulfill({ contentType: "image/svg+xml", body: svg(width, height) }));
    await page.reload();
    // A small photo loads by itself as it comes into view; a large one waits for the button.
    await page.getByRole("button", { name: "Load photo" }).click({ timeout: 1000 }).catch(() => undefined);
  };
  const status = page.locator("[data-photo-status]");
  await load("100", "200");
  await expect(status).toContainText("Photo changed at the source");
  await expect(page.locator(".overlay")).toHaveCount(0);

  await page.evaluate(() => localStorage.removeItem("photo-layers"));
  await load(w!, h!);
  await expect(status).toContainText("size checked");
  await expect(fig.locator(".overlay")).toHaveCount(1);
  if (await fig.getByText(/Sign positions are hidden|Uncalibrated reader positions/).count() && !(await fig.getByText(/Dots estimate/).count())) {
    await expect(fig.locator(".dot, .path")).toHaveCount(0);
    await expect(page.getByLabel("Sign positions")).toHaveCount(0);
    return;
  }
  await expect(page.locator(".overlay .dot").first()).toBeVisible();
  await page.getByLabel("Sign positions").press("Space");
  await expect(page.locator(".overlay .dot").first()).toBeHidden();
  await page.reload();
  await expect(page.getByLabel("Sign positions")).not.toBeChecked();
});

test("search: signs, an unknown sign, and a link from a result to its tablet", async ({ page }) => {
  await page.goto("/search/");
  await page.locator("#q").fill("mu usz sa");
  await page.getByRole("button", { name: "Search", exact: true }).click();
  await expect(page.locator("[data-status]")).toContainText(/\d+ texts: \d+ read here/);
  await expect(page).toHaveURL(/q=mu\+usz\+sa/);
  await page.locator("#q").fill("udu niga");
  await page.getByRole("button", { name: "Search", exact: true }).click();
  await expect(page.locator("[data-status]")).toHaveText("No sign is named UDU in this release.");
  await page.getByText("Words", { exact: true }).click();
  await page.getByRole("button", { name: "Search", exact: true }).click();
  await expect(page.locator("[data-results] a[href^='/tablets/']").first()).toBeVisible();
});

test("number search links indexed editions to their sources", async ({ page }) => {
  for (const [id, source, url] of [
    ["P200002", "CDLI", "https://cdli.invalid/P200002"],
    ["BM.1", "eBL", "https://ebl.invalid/BM.1"],
  ] as const) {
    await page.goto(`/search/?mode=ids&q=${id}&texts=editions`);
    const result = page.locator("[data-results] > li").filter({ hasText: `${source} edition` });
    await expect(result.getByRole("link", { name: id, exact: true })).toHaveAttribute("href", url);
  }
});

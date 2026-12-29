// Comparing two search occurrences by keyboard, on a wide and a narrow screen. The query needs at least three
// matched photo-reading lines; the pagination path runs when the release has more than one result page.
import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Locator, type Page } from "@playwright/test";

const SEARCH = "/search/?mode=signs&q=mu+usz&texts=drafts";

async function tabTo(page: Page, target: Locator, max = 12) {
  for (let i = 0; i < max; i++) {
    await page.keyboard.press("Tab");
    if (await target.evaluate((e) => e === document.activeElement)) return;
  }
  throw new Error(`Tab did not reach ${target.toString()}`);
}

async function press(target: Locator, key = "Enter") {
  await target.focus();
  await target.press(key);
}

const label = async (control: Locator, verb: string) => (await control.getAttribute("aria-label"))!.replace(`${verb} · `, "");

async function startComparing(page: Page) {
  await page.goto(SEARCH);
  await expect(page.locator("[data-results] > li").first()).toBeVisible();
  // Quiet until asked: one control, no per-line actions.
  await expect(page.locator(".pair-action")).toHaveCount(0);
  await expect(page.locator("[data-pair-note]")).toHaveText("");
  const toggle = page.locator("[data-pair-toggle]");
  await expect(toggle).toHaveText("Compare two occurrences");
  await press(toggle);
  await expect(toggle).toHaveText("Cancel comparison");
  await expect(toggle).toBeFocused();
  await expect(toggle).toHaveAttribute("aria-expanded", "true");
  await expect(page.locator("[data-pair-note]")).toContainText("Select “Choose as A”");
  await expect(page.locator("[data-pair-note]")).toContainText("Edition text is unavailable in this release.");
  return toggle;
}

async function expectComparison(page: Page, a: string, b: string) {
  await expect(page).toHaveURL(/\/compare\/\?/);
  const params = new URL(page.url()).searchParams;
  const release = await page.locator("footer a[href='/release/']").first().textContent();
  for (const [side, where] of [["a", a], ["b", b]] as const) {
    const passage = new URLSearchParams(params.get(`passage-${side}`)!);
    expect(`Explorer ${String(passage.get("release"))}`).toBe(release);
    expect(passage.get("hit")).toMatch(/^\d+-\d+\./);
    expect(params.get(side)).toBe(where.split(" ")[0]);
    const pane = page.locator(`[data-side="${side}"]`);
    await expect(pane.locator(".sign.hit").first()).toBeVisible();
    await expect(pane.locator("[data-start].bg-shade")).toHaveCount(1);
  }
}

test("exactly two photo matches open directly with their original positions", async ({ page }) => {
  const search = "/search/?mode=signs&q=mu+usz+sa";
  await page.goto(search);
  const keys = page.locator("[data-pair-key]");
  await expect(keys).toHaveCount(2);
  const hits = await keys.evaluateAll((slots) => slots.map((slot) => slot.getAttribute("data-pair-key")));
  await page.getByRole("button", { name: "Compare two occurrences" }).click();
  await expectComparison(page, "P100001", "P100002");
  const params = new URL(page.url()).searchParams;
  expect(["a", "b"].map((side) => new URLSearchParams(params.get(`passage-${side}`)!).get("hit"))).toEqual(hits);
  await page.goBack();
  await expect(page).toHaveURL(search);
});

async function chooseFirst(page: Page) {
  const toggle = await startComparing(page);
  await tabTo(page, page.locator(".pair-action").first());
  await page.keyboard.press("Enter");
  const clear = page.getByRole("button", { name: /^Clear A · / });
  await expect(clear).toBeFocused();
  const a = await label(clear, "Clear A");
  await expect(page.locator("[data-pair-note]")).toHaveText(`A · ${a}. Choose “Compare with A” on a second match.`);
  return { toggle, a };
}

async function compareAndReturn(page: Page, a: string) {
  const results = page.url();
  const status = await page.locator("[data-status]").textContent();
  const open = page.getByRole("link", { name: /^Compare with A · B / }).nth(1);
  const b = (await label(open, "Compare with A")).replace(/^B /, "").replace(` · A ${a}`, "");
  await press(open);
  await expectComparison(page, a, b);
  await page.goBack();
  expect(page.url()).toBe(results);
  await expect(page.locator("[data-status]")).toHaveText(status!);
  await expect(page.locator("[data-pair-note]")).toContainText(`A · ${a}`);
  await expect(page.getByRole("link", { name: `Compare with A · B ${b} · A ${a}` })).toBeFocused();
}

test("desktop: choose A and B by keyboard, compare, come Back to the same results and cancel", async ({ page }) => {
  const { toggle, a } = await chooseFirst(page);
  const { violations } = await new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa", "wcag21aa", "wcag22aa"])
    .options({ rules: { "label-content-name-mismatch": { enabled: true } } }).analyze();
  expect(violations.map((v) => v.id)).toEqual([]);
  await compareAndReturn(page, a);
  await press(toggle);
  await expect(page.locator(".pair-action")).toHaveCount(0);
  expect(new URL(page.url()).searchParams.has("compare")).toBe(false);
});

test("A stays chosen on the next result page and after browser Back to the first", async ({ page }) => {
  const { a } = await chooseFirst(page);
  const next = page.getByRole("button", { name: "Next" });
  test.skip(!(await next.isVisible()), "This release has a single result page for the query.");
  const note = page.locator("[data-pair-note]");
  const choice = new URL(page.url()).searchParams.get("compare");
  await press(next);
  await expect(page).toHaveURL(/[?&]page=2(&|$)/);
  expect(new URL(page.url()).searchParams.get("compare")).toBe(choice);
  await expect(note).toContainText(`A · ${a}. Choose “Compare with A”`);
  // A new A on page 2 is the choice on page 1 after Back, and again after Forward.
  const replace = page.getByRole("button", { name: /^Use as A · / }).first();
  const a2 = await label(replace, "Use as A");
  await press(replace);
  const latest = new URL(page.url()).searchParams.get("compare");
  await page.goBack();
  await expect(page).not.toHaveURL(/[?&]page=2(&|$)/);
  expect(new URL(page.url()).searchParams.get("compare")).toBe(latest);
  await expect(note).toContainText(`A · ${a2}. Choose “Compare with A”`);
  await page.goForward();
  await expect(page).toHaveURL(/[?&]page=2(&|$)/);
  await expect(note).toContainText(`A · ${a2}. Choose “Compare with A”`);
  await page.goBack();
  await compareAndReturn(page, a2);
});

test("mobile: replace and clear A, then compare and return, without overflowing the screen", async ({ browser }) => {
  const page = await browser.newPage({ viewport: { width: 360, height: 740 }, hasTouch: true, isMobile: true });
  await startComparing(page);
  const actions = page.locator(".pair-action");
  await expect(actions.first()).toBeInViewport();
  await press(actions.nth(0));
  const first = new URL(page.url()).searchParams.get("compare");
  const replace = page.getByRole("button", { name: /^Use as A · / }).first();
  const a = await label(replace, "Use as A");
  await press(replace);
  await expect(page.getByRole("button", { name: `Clear A · ${a}` })).toBeFocused();
  const replaced = new URL(page.url()).searchParams.get("compare");
  expect(replaced).not.toBe(first);
  await press(page.getByRole("button", { name: `Clear A · ${a}` }));
  await expect(page.getByRole("button", { name: `Choose as A · ${a}` })).toBeFocused();
  expect(new URL(page.url()).searchParams.get("compare")).toBe("choose");
  await press(page.getByRole("button", { name: `Choose as A · ${a}` }));
  expect(new URL(page.url()).searchParams.get("compare")).toBe(replaced);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  const results = page.url();
  const open = page.getByRole("link", { name: /^Compare with A · B / }).first();
  const b = (await label(open, "Compare with A")).replace(/^B /, "").replace(` · A ${a}`, "");
  await press(open);
  await expectComparison(page, a, b);
  await page.goBack();
  expect(page.url()).toBe(results);
  await expect(page.locator("[data-pair-note]")).toContainText(`A · ${a}`);
  await page.close();
});

test("a first choice from other data or another tablet is reported, and A can be chosen again", async ({ page }) => {
  await page.goto(SEARCH);
  const key = await page.locator("[data-results] a[href*='?hit=']").first().getAttribute("href")
    .then((href) => new URL(href!, "https://x.invalid").searchParams.get("hit")!);
  const release = key.split(".").slice(5).join(".");
  const note = page.locator("[data-pair-note]");
  const cases: [string, string | RegExp][] = [
    [key.replace(new RegExp(`\\.${release}$`), ".older"), `A is unavailable. A cites release older. This site serves ${release}. Choose another A or cancel.`],
    [key.replace(/\.(\d+)\.([^.]+)\./, ".$1.X999999."), /X999999 has no photo reading in this release/],
    [key.replace(/\.(\d+)\./, ".99999."), /cited line range is unavailable/],
    ["not-a-key", /first occurrence is malformed/],
  ];
  for (const [value, message] of cases) {
    await page.goto(`${SEARCH}&compare=${encodeURIComponent(value)}`);
    await expect(note).toHaveText(message);
    await expect(page.locator(".pair-action").first()).toHaveText("Choose as A");
    await expect(page.getByRole("link", { name: /^Compare with A/ })).toHaveCount(0);
  }
  // A comparison link whose B cites another release names the problem on that side.
  await press(page.locator(".pair-action").nth(0));
  const open = page.getByRole("link", { name: /^Compare with A · / }).first();
  const href = new URL((await open.getAttribute("href"))!, "https://x.invalid");
  const passage = new URLSearchParams(href.searchParams.get("passage-b")!);
  passage.set("release", "older");
  href.searchParams.set("passage-b", passage.toString());
  await page.goto(href.pathname + href.search);
  await expect(page.locator('[data-side="b"]')).toContainText(`This link cites release older. This site serves ${release}.`);
  await expect(page.locator('[data-side="a"] .sign.hit').first()).toBeVisible();
});

test("cancelling where no line can be compared keeps focus on the results", async ({ page }) => {
  await page.goto("/search/?mode=signs&q=mu+usz&texts=editions&compare=choose");
  await expect(page.locator("[data-pair-note]")).toContainText("No line on this page can be compared.");
  await press(page.locator("[data-pair-toggle]"));
  await expect(page.locator("[data-pair]")).toBeHidden();
  await expect(page.locator("[data-status]")).toBeFocused();
});


test("a complete pair opens on the readings and keeps the tablet chooser accessible", async ({ page }) => {
  await page.setViewportSize({ width: 360, height: 800 });
  await page.goto("/compare/?a=P100001&b=P100002&start-b=1");
  const chooser = page.getByText("Change tablets", { exact: true });
  await expect(chooser).toBeVisible();
  await page.locator("#start-a").press("Tab");
  const skip = page.getByRole("button", { name: "Jump to tablet B starting line" });
  await expect(skip).toBeFocused();
  await skip.press("Enter");
  await expect(page.locator("#start-b")).toBeFocused();
  await expect(page.locator('[data-side="b"] [data-start] .sign').first()).toBeInViewport();
  await expect(page.locator('[name="b"]')).toBeHidden();
  await chooser.press("Enter");
  await expect(page.locator('[name="b"]')).toHaveValue("P100002");
  await page.goto("/compare/?a=P100001&b=unknown");
  await expect(page.locator('[data-side="b"]')).toContainText("Choose a tablet ID");
  await expect(page.locator('[name="b"]')).toBeVisible();
});

test("Back from a tablet line resumes both comparison panes without changing shared starts", async ({ page }) => {
  await page.route("https://photos.invalid/p.jpg", (r) => r.abort());
  await page.goto("/compare/?a=P100001&b=P100002");
  const url = page.url();
  const sync = page.getByLabel("Scroll together");
  await sync.check();
  await page.evaluate(() => { history.replaceState({ other: 123 }, ""); });
  const panes = page.locator(".passage");
  const positions = () => panes.evaluateAll((els) => els.map((el) => el.scrollTop));
  await panes.first().press("End");
  await expect(page.locator('[data-side="b"]')).toContainText("Past last line");
  const before = await positions();
  const line = panes.first().locator("a").last();
  await line.click();
  await expect(page).toHaveURL(/\/tablets\/P100001\/.*#line-2$/);
  await page.goBack();
  await expect(page).toHaveURL(url);
  await expect(sync).toBeChecked();
  await expect(line).toBeFocused();
  expect(await page.evaluate(() => history.state as unknown)).toEqual({ other: 123 });
  await expect.poll(positions).toEqual(before);
  await expect(page.locator('[data-side="b"]')).toContainText("Past last line");
  await page.getByRole("button", { name: "Return to starts" }).click();
  await expect.poll(positions).toEqual([0, 0]);
});

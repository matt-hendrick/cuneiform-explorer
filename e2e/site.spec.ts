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

for (const path of ["/", "/release/", "/browse/", "/periods/ur3/", "/search/?mode=signs&q=MU+USZ+SA", "/guide/", "/guide/limitations/", "/guide/citing/"]) {
  test(`${path} has no accessibility violations`, async ({ page }) => {
    await page.goto(path);
    if (path.startsWith("/search")) await expect(page.locator("[data-results] > li").first()).toBeVisible();
    await noViolations(page);
  });
}

test("a tablet page: accessible, its views switch, words light their signs, links work by keyboard", async ({ page }) => {
  await page.goto(await firstTablet(page));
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
  await page.goto(await firstTablet(page));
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
  await expect(fig.locator("[data-strip]")).toBeHidden();
  await expect(page.locator("[data-line-label]:enabled")).toHaveCount(0);

  await page.evaluate(() => localStorage.removeItem("photo-layers"));
  await load(w!, h!);
  await expect(status).toContainText("cannot confirm photo identity");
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

test("a stale overlay or a line count mismatch disables inspection", async ({ page }) => {
  await page.route("https://photos.invalid/p.jpg", (r) => r.fulfill({ contentType: "image/svg+xml",
    body: '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="2000"/>' }));
  const url = "**/data/tablets/P100001.*.json";
  const rejected = async () => {
    await page.goto("/tablets/P100001/");
    await expect(page.locator("[data-photo-status]")).toContainText("positions could not be loaded");
    await expect(page.locator(".overlay, [data-line-label]:enabled")).toHaveCount(0);
  };
  await page.route(url, (r) => r.fulfill({ json: { lines: [[0, [1], [2], [0.5]]], faces: null } }));
  await rejected();
  await page.unroute(url);
  await page.route("/tablets/P100001/", async (r) => {
    const response = await r.fetch();
    const body = (await response.text()).replace('data-count="4"', 'data-count="3"').replace('data-frame="unknown"', 'data-frame="photo"');
    await r.fulfill({ response, body });
  });
  await rejected();
});

for (const width of [375, 1366]) {
  test(`inspection at ${width}px links a sign and a line in both directions`, async ({ page }) => {
    await page.setViewportSize({ width, height: 768 });
    const href = "/tablets/P100001/";
    const fig = page.locator("[data-photo]");
    const source = "https://photos.invalid/p.jpg";
    await page.route(source, (r) => r.abort());
    await page.goto(href);
    await expect(fig).toHaveAttribute("data-state", "failed");
    await expect(page.locator("[data-line-label]:enabled")).toHaveCount(0);
    await page.route(source, (r) => r.fulfill({ contentType: "image/svg+xml",
      body: '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="2000"/>' }));
    const line = page.locator("#line-0");
    const label = line.locator("[data-line-label]");
    const frame = await line.getAttribute("data-frame");
    if (frame === "raw" || frame === "unknown") {
      await fig.getByRole("button", { name: "Load photo" }).click();
      await expect(fig.locator(".overlay")).toHaveCount(1);
      await expect(fig.locator(".dot, .path")).toHaveCount(0);
      await expect(label).toBeDisabled();
      await expect(fig.locator("[data-strip]")).toBeHidden();
      return;
    }
    await fig.getByRole("button", { name: "Load photo" }).click();
    await expect(label).toBeEnabled();
    await expect(page.locator("#line-2 [data-line-label]")).toBeDisabled();
    await expect(page.locator("#line-2 .unlocated")).toBeVisible();
    await expect(line.locator(".unlocated")).toHaveCount(0);
    const cite = page.locator("[data-cite-passage]");
    await page.evaluate(() => { location.hash = "line-2"; });
    await expect(cite).toHaveAttribute("href", /&from=2&to=2$/);
    await expect(fig.locator("[data-strip]")).toBeDisabled();
    await expect(fig.locator("[data-next]")).toBeDisabled();
    await fig.locator("[data-prev]").press("Enter");
    await expect(cite).toHaveAttribute("href", /&from=0&to=0$/);
    await page.locator("#line-1 .tok").first().hover();
    await expect(cite).toHaveAttribute("href", /&from=0&to=0$/);
    await expect(fig.locator("[data-selection]")).toContainText("MU UŠ SA KI");
    const goToLine = fig.getByRole("button", { name: "Go to line" });
    if (width < 1024) await goToLine.press("Enter");
    else await goToLine.click();
    await expect(label).toBeFocused();
    await expect(line).toBeInViewport({ ratio: 0.99 });
    await expect(line).toHaveCSS("outline-style", "solid");
    await expect(label).toBeFocused();
    await label.press("Enter");
    await expect(fig.locator(".dot.lit")).toHaveCount(4);
    const stage = fig.locator(".stage");
    await expect(stage).toHaveAttribute("data-zoom", "");
    const dot = fig.locator('.dot[data-i="2"]');
    await expect(dot).toBeInViewport();
    await dot.click();
    const word = line.locator(".tok").nth(1);
    await expect(word).toBeFocused();
    await expect(word.locator(".sign.lit")).toHaveText("SA");
    await word.press("Shift+ArrowLeft");
    await expect(word.locator(".sign.lit")).toHaveText("UŠ");
    await word.press("Shift+ArrowRight");
    await expect(fig.locator("[data-selection]")).toContainText("SA");
    await fig.locator("[data-strip]").click();
    await expect(fig.locator(".dot.lit")).toHaveAttribute("data-i", "2");
    await fig.locator(".dot").first().hover();
    await stage.hover({ position: { x: 15, y: 15 } });
    await expect(fig.locator(".dot.lit")).toHaveAttribute("data-i", "2");
    await label.hover();
    await line.hover({ position: { x: 1, y: 1 } });
    await expect(word.locator(".sign.lit")).toHaveText("SA");
    await word.press("Enter");
    await expect(fig.locator(".dot.lit")).toHaveCount(2);
    await fig.getByRole("button", { name: "Zoom in" }).click();
    await expect(dot).toBeInViewport();
    expect(await stage.evaluate((el) => el.scrollHeight > el.clientHeight)).toBe(true);
    const before = await stage.evaluate((el) => el.scrollLeft);
    await stage.press("ArrowRight");
    await expect.poll(() => stage.evaluate((el) => el.scrollLeft)).toBeGreaterThan(before);
    await fig.getByRole("button", { name: "Full photo" }).click();
    await expect(stage).not.toHaveAttribute("data-zoom", "");
    await expect(fig.locator("img")).toBeInViewport({ ratio: 0.99 });
    await expect(fig.locator("[data-selection]")).toContainText("UŠ SA");
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(width);
    await noViolations(page);
  });
}

test("search: signs, an unknown sign, and a link from a result to its tablet", async ({ page }) => {
  await page.goto("/search/");
  await page.locator("#q").fill("mu usz sa");
  await page.getByRole("button", { name: "Search", exact: true }).click();
  await expect(page.locator("[data-status]")).toContainText(/\d+ texts: \d+ photo readings/);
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
    // The result's source line names the record's origin first ("CDLI text record, Old Babylonian, ...").
    const result = page.locator("[data-results] > li").filter({ hasText: `${source} text record` });
    await expect(result).toHaveCount(1);
    await expect(result.locator("p > span.text-muted")).toHaveText(new RegExp(`^${source} text record(, |$)`));
    await expect(result.getByRole("link", { name: id, exact: true })).toHaveAttribute("href", url);
  }
});

test("a single indexed sign compares witnesses and loads only checked photo details on request", async ({ page }) => {
  let requests = 0;
  await page.route("https://photos.invalid/p.jpg", (r) => {
    requests++;
    return r.fulfill({ contentType: "image/svg+xml",
      body: `<svg xmlns="http://www.w3.org/2000/svg" width="${requests === 1 ? 1000 : 400}" height="2000"/>` });
  });
  await page.goto("/search/");
  await page.locator("#q").fill("mu");
  await page.getByRole("link", { name: "Compare one sign across tablets" }).click();
  await expect(page.locator("[data-status]")).toContainText("3 occurrences on 2 tablets");
  const cards = page.locator("[data-witnesses] article");
  await expect(cards).toHaveCount(2);
  await expect(cards.first().locator("mark")).toHaveCount(2);
  await expect(cards.first()).toContainText("Word · mu");
  await expect(cards.first()).toContainText("Below line threshold");
  await expect(cards.first().locator("figure a").last()).toHaveAttribute("href", /^\/tablets\/P100001\/\?hit=2-2\..+#line-2$/);
  await expect(cards.last()).toContainText("No distinct calibrated position");
  expect(requests).toBe(0);
  const load = page.getByRole("button", { name: "Load photo" });
  await load.click();
  await expect(cards.locator("canvas")).toHaveCount(1);
  await noViolations(page);
  await page.reload();
  await load.click();
  await expect(cards.first()).toContainText("Photo changed");
  await expect(cards.locator("canvas")).toHaveCount(0);
  await page.route("**/data/concordance/*.json", (r) => r.fulfill({ json: [] }));
  await page.reload();
  await expect(page.locator("[data-status]")).toContainText("digest mismatch");
});

test("search strips keep matching lines in place and fetch one source photo only when asked", async ({ page }) => {
  let photos = 0;
  const lookups: string[] = [];
  page.on("request", (req) => {
    if (req.url().includes("/data/concordance/")) lookups.push(req.url());
  });
  await page.route("https://photos.invalid/p.jpg", (route) => {
    if (++photos === 1) return route.abort();
    return route.fulfill({ contentType: "image/svg+xml",
      body: '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="2000"/>' });
  });
  await page.goto("/search/?mode=signs&q=MU+USZ");
  const results = page.locator("[data-results] > li");
  const first = results.first();
  await expect(first).toContainText("P100001");
  const links = results.locator("p > a.mono");
  const order = await links.allTextContents();
  expect(lookups).toEqual([]);
  await expect(results.locator("details")).toHaveCount(2);
  await first.locator("summary").click();
  await expect(first.locator("figure")).toHaveCount(2);
  await expect(first.locator("figure").last()).toContainText("No distinct calibrated positions");
  expect(photos).toBe(0);
  const load = first.getByRole("button", { name: "Load photo" });
  await load.click();
  await expect(first).toContainText("did not load");
  await expect(first.locator("canvas")).toHaveCount(0);
  await load.click();
  await expect(first.locator("canvas")).toHaveCount(1);
  expect(photos).toBe(2);
  expect(await links.allTextContents()).toEqual(order);
  await noViolations(page);
  const open = first.getByRole("link", { name: "Open P100001, obverse 1 on the tablet" });
  const path = await open.getAttribute("href");
  expect(path).toMatch(/^\/tablets\/P100001\/\?hit=1-2\..+#line-0$/);
  await open.click();
  await expect(page).toHaveURL(path!);
  await expect(page.locator("#line-0 .sign.lit")).toHaveCount(2);
  await page.locator("[data-cite-passage]").focus();
  await page.keyboard.press("Enter");
  await expect(page.locator("[data-citation]")).toContainText("signs 1-2");
  await expect(page.locator("[data-lines] a")).toHaveAttribute("href", path!);
  await page.getByText("Change lines", { exact: true }).click();
  await page.getByLabel("Through").selectOption("2");
  await expect(page.locator("[data-permalink]")).not.toHaveAttribute("href", /hit=/);
});

test("a late preview cannot replace a new search", async ({ page }) => {
  let release!: () => void;
  const hold = new Promise<void>((resolve) => { release = resolve; });
  await page.route("**/data/concordance/*.json", async (route) => {
    await hold;
    await route.fulfill({ json: [] });
  });
  await page.goto("/search/?mode=signs&q=MU+USZ");
  const pending = page.waitForRequest("**/data/concordance/*.json");
  await page.locator("[data-results] summary").first().click();
  await pending;
  await page.locator("#q").fill("SZE GUR");
  await page.getByRole("button", { name: "Search", exact: true }).click();
  await expect(page.locator("[data-results] .hit").first()).toHaveText("ŠE");
  const done = page.waitForResponse("**/data/concordance/*.json");
  release();
  await done;
  await expect(page.locator("[data-results] details[open]")).toHaveCount(0);
  await expect(page.locator("[data-status]")).toContainText("texts");
});

test("comparison keeps manual starts and labels unequal ends during linked scrolling", async ({ page }) => {
  await page.route("https://photos.invalid/p.jpg", (r) => r.abort());
  await page.goto("/tablets/P100001/");
  await page.getByRole("link", { name: "Compare tablets" }).click();
  await expect(page.locator('[name="a"]')).toHaveValue("P100001");
  await page.locator('[name="b"]').fill("P100002");
  await page.getByRole("button", { name: "Compare" }).click();
  const a = page.locator('[data-side="a"]');
  const b = page.locator('[data-side="b"]');
  const left = a.locator(".passage");
  const right = b.locator(".passage");
  const top = async () => right.evaluate((el) => el.scrollTop);
  await expect(left.locator(":scope > div")).toHaveCount(3);
  await expect(right.locator(":scope > div")).toHaveCount(2);
  await left.press("End");
  await expect.poll(() => left.evaluate((el) => el.scrollTop)).toBeGreaterThan(0);
  expect(await top()).toBe(0);
  await page.getByLabel("Scroll together").check();
  await left.press("End");
  await expect(b).toContainText("Past last line");
  await expect.poll(top).toBeGreaterThan(0);
  await a.locator("select").selectOption("1");
  await expect.poll(top).toBe(0);
  await expect(a.locator("[data-start] a")).toHaveAttribute("href", /^\/tablets\/P100001\/\?hit=line\.[^.]+\.1\.P100001\.[0-9a-f]{64}\.t0#line-1$/);
  await expect(page).toHaveURL(/start-a=1/);
  await left.press("End");
  await expect.poll(top).toBeGreaterThan(0);
  await expect(b).not.toContainText("Past last line");
  await page.getByRole("button", { name: "Return to starts" }).click();
  await expect.poll(top).toBe(0);
  await a.getByRole("button", { name: "Load photo" }).click();
  await expect(a).toContainText("did not load");
  await expect(right).toContainText("GUR");
  await noViolations(page);
});

test("comparison shows the top line's strip or a labelled full photo at narrow widths", async ({ page }) => {
  await page.setViewportSize({ width: 360, height: 800 });
  await page.route("https://photos.invalid/p.jpg", (r) => r.fulfill({ contentType: "image/svg+xml",
    body: '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="2000"/>' }));
  await page.goto("/compare/?a=P100001&b=P100002&start-b=1");
  const a = page.locator('[data-side="a"]');
  const b = page.locator('[data-side="b"]');
  await expect(b.locator("select")).toHaveValue("1");
  await expect(page.locator("canvas, .detail img")).toHaveCount(0);
  await a.getByRole("button", { name: "Load photo" }).click();
  await expect(a.locator("canvas")).toBeVisible();
  await a.locator("select").selectOption("2");
  await expect(a.locator(".detail")).toContainText("Full photo");
  await expect(a.locator("canvas")).toHaveCount(0);
  await expect(b.locator("select")).toHaveValue("1");
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(360);
  await page.goto("/compare/?a=P100001&b=P100003");
  await expect(b).toContainText("Choose a tablet ID");
  await expect(a.locator(".passage")).toBeVisible();
  await expect(page.getByLabel("Scroll together")).toBeDisabled();
});

test("a copied passage reopens in a fresh browser and refuses a changed release", async ({ page, browser }) => {
  await page.context().grantPermissions(["clipboard-read", "clipboard-write"]);
  await page.route("https://photos.invalid/p.jpg", (route) => route.abort());
  await page.goto("/tablets/P100001/#line-1");
  const cite = page.getByRole("link", { name: "Cite a passage" });
  await expect(cite).toHaveAttribute("href", /&from=1&to=1$/);
  await page.evaluate(() => { location.hash = "line-2"; });
  await expect(cite).toHaveAttribute("href", /&from=2&to=2$/);
  await page.evaluate(() => { location.hash = ""; });
  await expect(cite).toHaveAttribute("href", /&from=0&to=0$/);
  await page.goBack();
  await expect(cite).toHaveAttribute("href", /&from=2&to=2$/);
  await page.goBack();
  await expect(cite).toHaveAttribute("href", /&from=1&to=1$/);
  const opened = page.context().waitForEvent("page");
  await cite.click({ button: "middle" });
  const tab = await opened;
  await expect(tab).toHaveURL(/&from=1&to=1$/);
  await tab.close();
  await cite.click();
  const lines = page.locator("[data-lines] > div");
  await expect(lines).toHaveCount(1);
  await expect(lines).toContainText("LUGAL");
  await page.getByText("Change lines", { exact: true }).click();
  await page.getByLabel("Through").selectOption("2");
  await expect(lines).toHaveCount(2);
  const citation = page.locator("[data-citation]");
  await expect(citation).toContainText("P100001, obverse 2–reverse 1");
  await expect(citation).toContainText("CDLI, Test photographer, https://photos.invalid/p");
  await expect(citation).toContainText("release t0");
  const clipboard = () => page.evaluate(() => navigator.clipboard.readText());
  await page.getByRole("button", { name: "Copy citation" }).click();
  await expect.poll(clipboard).toBe(await citation.textContent());
  await page.getByRole("button", { name: "Copy link" }).click();
  const canonical = await page.locator("[data-permalink]").getAttribute("href");
  await expect.poll(clipboard).toBe(canonical);
  await noViolations(page);

  // Exercise the published path on the preview server, independently of SITE_URL.
  const link = new URL(await clipboard());
  const fresh = await browser.newPage({ baseURL: new URL(page.url()).origin });
  try {
    await fresh.goto(link.pathname + link.search);
    await expect(fresh.locator("[data-citation]")).toHaveText((await citation.textContent())!);
    await expect(fresh.locator("[data-lines] > div")).toHaveCount(2);
    link.searchParams.set("release", "older");
    await fresh.goto(link.pathname + link.search);
    await expect(fresh.locator("[data-message]")).toContainText("This link cites release older");
    await expect(fresh.locator("[data-lines] > div")).toHaveCount(0);
    await expect(fresh.getByRole("link", { name: "Open tablet P100001" })).toHaveAttribute("href", "/tablets/P100001/");
  } finally {
    await fresh.close();
  }
});

import { expect, test } from "@playwright/test";

test("a concordance page without calibrated details points to the source", async ({ page }) => {
  await page.goto("/concordance/?sign=MU");
  await expect(page.locator("[data-detail-help]")).toBeVisible();
  await page.goto("/concordance/?sign=SZE");
  await expect(page.locator("[data-witnesses] article")).toHaveCount(2);
  await expect(page.locator("[data-detail-help]")).toBeHidden();
  await expect(page.getByRole("button", { name: "Load photo" })).toHaveCount(0);
  await expect(page.locator("[data-witnesses] article").last()).toContainText("source only");
});

test("an edited example links to its exact three signs in the reading", async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 680 });
  await page.goto("/tablets/P100002/");
  const summary = page.locator("summary", { hasText: "Similar edited texts" });
  await summary.click();
  const row = summary.locator("..").getByRole("listitem").first();
  await expect(row).toContainText("this tablet’s edition");
  await expect(row.locator("[data-shared-signs]")).toHaveText("LU ŠE GUR");
  await expect(row).toContainText("Edition obverse 2 · 1 text");
  await expect(row.getByRole("link", { name: "P100002" })).toHaveAttribute("href", "https://cdli.invalid/P100002");
  await row.getByRole("link", { name: "Draft obverse 2" }).click();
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

test("crowded search results flag low lines and expose every match by keyboard", async ({ page }) => {
  await page.setViewportSize({ width: 360, height: 740 });
  await page.goto("/search/?mode=signs&q=MU+USZ,USZ+SA,A+MU&scope=text&texts=drafts");
  const result = page.locator("[data-results] > li").first();
  const preview = result.locator("ul > li");
  await expect(preview).toHaveCount(2);
  // MU USZ and USZ SA overlap on one line. Each remains a separate comparison target.
  const first = preview.first();
  await expect(first.locator(".sign.hit")).toHaveText(["MU", "UŠ", "SA"]);
  await expect(first.getByRole("link")).toHaveText(["signs 1-2", "signs 2-3"]);
  for (const [i, span] of ["1-2", "2-3"].entries()) {
    const href = await first.getByRole("link").nth(i).getAttribute("href");
    const key = new URL(href!, page.url()).searchParams.get("hit")!;
    expect(key).toMatch(new RegExp(`^${span}\\.`));
    await expect(first.locator("[data-pair-key]").nth(i)).toHaveAttribute("data-pair-key", key);
  }
  await expect(preview.first()).not.toContainText("Below line threshold");
  await expect(preview.nth(1).getByText("Below line threshold")).toBeVisible();
  await expect(preview.nth(1).getByRole("link")).toHaveAccessibleName(/reverse 1.*Below line threshold/);
  const summary = result.locator("summary");
  await expect(summary).toHaveText("All 4 matches on 2 lines");
  await preview.last().getByRole("link").press("Tab");
  await expect(summary).toBeFocused();
  await page.keyboard.press("Enter");
  const panel = result.locator("details");
  await expect(panel.locator('a[href*="?hit="]')).toHaveCount(4);
  await expect(panel.getByText("Below line threshold")).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(360);
  await page.keyboard.press("Space");
  await expect(panel.locator("figure").first()).toBeHidden();
  await expect(summary).toBeFocused();

  await summary.press("Enter");
  const fourth = panel.locator('a[href*="?hit="]').last();
  await fourth.click();
  await expect(page).toHaveURL(/tablets\/.*#line-/);
  await page.goBack();
  await expect(fourth).toBeFocused();
  await expect(fourth).toBeInViewport();
});

test("Back from citation and comparison keeps the selected sign instead of the original search hit", async ({ page }) => {
  for (const route of ["cite", "compare"]) {
    await page.goto("/tablets/P100002/");
    await page.locator("summary", { hasText: "Similar edited texts" }).click();
    await page.getByRole("link", { name: "Draft obverse 2" }).first().click();
    await expect(page.locator("#line-1 .sign.lit")).toHaveCount(3);
    await page.locator("#line-0 .tok").first().click();
    const cite = page.locator("[data-cite-passage]");
    const selected = await cite.getAttribute("href");
    expect(selected).toMatch(/from=0&to=0&hit=/);
    await page.locator(`[data-${route}-passage]`).click();
    await page.waitForURL(route === "cite" ? "**/passage/?*" : "**/compare/?*");
    await page.goBack();
    await expect(cite).toHaveAttribute("href", selected!);
    await expect(page.locator("[data-return-line]")).toBeHidden();
  }
});

test("a reference photo opens beside the chosen sign from either tablet link", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.context().route("https://photos.invalid/p", (r) => r.fulfill({ contentType: "text/html", body: "Photo page" }));
  await page.goto("/tablets/P100002/");
  await page.locator("summary", { hasText: "Similar edited texts" }).click();
  await page.getByRole("link", { name: "Draft obverse 2" }).first().click();
  await expect(page.locator("#line-1 .sign.lit")).toHaveCount(3);
  const chosen = page.locator("#line-0 .tok").first();
  await chosen.click();
  const cite = page.locator("[data-current-cite]");
  const selected = await cite.getAttribute("href");
  expect(selected).toMatch(/from=0&to=0&hit=/);
  const original = page.url();
  const shortcut = page.locator("[data-show-source]");
  for (const link of [shortcut, page.locator("[data-photo-source]")]) {
    await expect(link).toHaveAccessibleName("View photo at CDLI (opens in new tab)");
    await expect(link).toHaveAttribute("href", "https://photos.invalid/p");
    const opening = page.waitForEvent("popup");
    await link.click();
    const source = await opening;
    await expect(source).toHaveURL("https://photos.invalid/p");
    await source.close();
    await expect(page).toHaveURL(original);
    await expect(cite).toHaveAttribute("href", selected!);
    await expect(page.locator("#line-1 .sign.lit")).toHaveCount(0);
  }
  await page.locator("[data-return-label]").click();
  await expect(chosen).toBeFocused();
  await expect(chosen).toBeInViewport();
});

test("on a phone the selected line label returns to the line by keyboard and tap", async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 300 });
  await page.goto("/tablets/P100002/");
  const chosen = page.locator("#line-1 .tok").first();
  await chosen.click();
  const label = page.locator("[data-reading-place]").getByRole("button", { name: "o 2, return to selected line" });
  await page.locator('[name=view-mode][value="signs"]').locator("..").click();
  const away = () => page.evaluate(() => { window.scrollTo(0, 0); });
  await away();
  await expect(chosen).not.toBeInViewport();
  await page.locator("[data-show-source]").focus();
  await page.keyboard.press("Shift+Tab");
  await expect(label).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(chosen).toBeFocused();
  await expect(chosen).toBeInViewport();
  await away();
  await label.press("Space");
  await expect(chosen).toBeFocused();
  await expect(chosen).toBeInViewport();
  await away();
  await label.click();
  await expect(chosen).toBeInViewport();
  await expect(page.locator("#line-1 .sign.lit")).not.toHaveCount(0);
  await page.setViewportSize({ width: 1280, height: 800 });
  await expect(label).toBeHidden();
});

test("the pinned reading bar returns to the line by tap, and by keyboard once focus unpins it, with 24px targets", async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 500 });
  await page.goto("/tablets/P100001/");
  const chosen = page.locator("#line-0 .tok").first();
  await chosen.click();
  const bar = page.locator("[data-reading-place]");
  const label = bar.getByRole("button", { name: "o 1, return to selected line" });
  const pin = () => page.evaluate(() => { scrollBy(0, document.getElementById("line-0")!.getBoundingClientRect().bottom + 1); });
  await pin();
  expect(await bar.evaluate((el) => el.getBoundingClientRect().top)).toBe(0);
  await expect(chosen).not.toBeInViewport();
  // Each target reaches 24px high, outside the text's 20px line box, without taking the other's taps.
  const owner = (selector: string, edge: "top" | "bottom", offset: number) => page.evaluate(([selector, edge, offset]) => {
    const r = document.querySelector(selector)!.getBoundingClientRect();
    return document.elementFromPoint(r.left + r.width / 2, r[edge] + offset)?.closest("button, a")?.matches(selector);
  }, [selector, edge, offset] as const);
  expect(await owner("[data-return-label]", "top", -3)).toBe(true);
  expect(await owner("[data-show-source]", "bottom", 3)).toBe(true);
  expect(await owner("[data-current-cite]", "bottom", 3)).toBe(true);
  expect(await owner("[data-return-label]", "bottom", 1)).toBeUndefined();
  for (const selector of ["[data-return-label]", "[data-show-source]", "[data-current-cite]"]) {
    expect(await page.locator(selector).evaluate((el) => parseFloat(getComputedStyle(el, "::after").height))).toBeGreaterThanOrEqual(24);
  }
  await label.click();
  await expect(chosen).toBeFocused();
  await expect(chosen).toBeInViewport();
  await pin();
  await bar.locator("[data-show-source]").focus();
  await page.keyboard.press("Shift+Tab");
  await expect(label).toBeFocused();
  await expect(label).toBeInViewport();
  await page.keyboard.press("Enter");
  await expect(chosen).toBeFocused();
  await expect(chosen).toBeInViewport();
});

test("a mode switch keeps the selected line where it was on screen on phones and wide screens", async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 300 });
  await page.goto("/tablets/P100002/");
  const line = page.locator("#line-1");
  await line.locator(".tok").first().click();
  const mode = (value: string) => page.locator(`[name=view-mode][value="${value}"]`).locator("..");
  const top = () => line.evaluate((el) => Math.round(el.getBoundingClientRect().top));
  await mode("signs").click();
  await line.evaluate((el) => { el.scrollIntoView({ block: "end" }); });
  await expect(mode("words")).toBeInViewport();
  const before = await top();
  await mode("words").click();
  expect(Math.abs(await top() - before)).toBeLessThanOrEqual(1);
  // By keyboard, the page keeps following the focused switch.
  await page.keyboard.press("ArrowLeft");
  await expect(page.locator("[name=view-mode]:focus-visible").locator("..")).toBeInViewport();
  // Wide screens (switch sticky here) hold the line too, and the switch stays in reach.
  await page.setViewportSize({ width: 1280, height: 400 });
  await mode("signs").click();
  await line.evaluate((el) => { el.scrollIntoView({ block: "end" }); });
  const wide = await top();
  await mode("words").click();
  expect(Math.abs(await top() - wide)).toBeLessThanOrEqual(1);
  await expect(mode("words")).toBeInViewport();
});

test("a source-only photo keeps the reading available without loading an image or positions", async ({ page }) => {
  const requests: string[] = [];
  page.on("request", (req) => { if (req.url().includes("/data/tablets/") || req.url().startsWith("https://photos.invalid/")) requests.push(req.url()); });
  await page.route("https://photos.invalid/p.jpg", (r) => r.fulfill({ contentType: "image/svg+xml",
    body: '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="2000"/>' }));
  await page.goto("/tablets/P100002/");
  const fig = page.locator("[data-photo]");
  const source = fig.getByRole("link", { name: "View photo at CDLI (opens in new tab)", exact: true });
  await expect(source).toBeVisible();
  await expect(source).toHaveAttribute("href", "https://photos.invalid/p");
  await expect(source).toHaveAttribute("target", "_blank");
  await expect(fig.locator("img, [data-load-photo]")).toHaveCount(0);
  await expect(fig.locator(".overlay, [data-layer]")).toHaveCount(0);
  await expect(fig).not.toHaveAttribute("data-positions");
  await page.locator("#line-0 .tok").first().press("Enter");
  await page.locator("[data-cite-passage]").click();
  await expect(page.locator("[data-citation]")).toContainText("The photo used for this reading could not be identified.");
  expect(requests).toEqual([]);
  await page.goto("/compare/?a=P100001&b=P100002");
  const second = page.locator('[data-side="b"]');
  await expect(second).toContainText("The photo used for this reading could not be identified.");
  await expect(second.locator(".source")).toContainText("(source only)");
  await expect(second.locator("canvas, img, [data-load-photo]")).toHaveCount(0);
  await expect(second.getByRole("button", { name: "Load photo" })).toHaveCount(0);
  await expect(page.locator('[data-side="a"]').getByRole("button", { name: "Load photo" })).toBeVisible();
  expect(requests).toEqual([]);
});

test("a cited reverse sign survives comparison, manual alignment and collection preview", async ({ page }) => {
  await page.setViewportSize({ width: 360, height: 740 });
  await page.goto("/search/?mode=signs&q=mu&floor=0.95");
  await expect(page.locator("[data-notes]")).toContainText("ignores search filters");
  await page.locator("[data-status] a").press("Enter");
  await page.locator("[data-witnesses] summary").press("Enter");
  const hit = page.locator('[data-witnesses] a[href$="#line-2"]');
  await expect(hit).toBeVisible();
  await hit.press("Enter");
  const tablet = new URL(page.url());
  await page.locator("[data-cite-passage]").click();
  const citation = page.locator("[data-citation]");
  await expect(citation).toContainText("reverse 1, sign 2. Automated reading by the reading model");
  const savedText = await citation.textContent();
  const path = new URL(page.url());
  await page.locator("[data-compare-passage]").click();
  await expect(page.locator("#start-a")).toHaveValue("2");
  const first = page.locator('[name="a"]');
  await first.fill(" " + await first.inputValue() + " ");
  await page.locator('[name="b"]').fill("P100002");
  await page.getByRole("button", { name: "Compare" }).click();
  const left = page.locator('[data-side="a"]');
  await expect(left.locator("[data-start] a")).toHaveAttribute("href", tablet.pathname + tablet.search + tablet.hash);
  await expect(left.locator(".sign.hit")).toHaveText(/MU/);
  await page.locator("#start-a").selectOption("1");
  await page.reload();
  await expect(page.locator("#start-a")).toHaveValue("1");
  await expect(left.locator(".sign.hit")).toHaveCount(1);
  await page.goto(page.url().replace("hit%3D2-2", "hit%3D2-9"));
  await expect(left).toContainText("sign range is unavailable");
  await page.goto(path.href);
  await page.locator("[data-save-passage]").click();
  await expect(page.locator("[data-count]")).toHaveText("0 entries");
  await page.getByRole("button", { name: "Add passage" }).click();
  await expect(page.locator("[data-entries] a")).toHaveAttribute("href", path.pathname + path.search);
  await expect(page.locator("[data-entries] details p")).toHaveText(savedText!);
  expect(await page.evaluate(() => localStorage.length)).toBe(0);
});

test("a search hit without photo positions clears the previous strip selection", async ({ page }) => {
  await page.route("https://photos.invalid/p.jpg", (r) => r.fulfill({ contentType: "image/svg+xml",
    body: '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="2000"/>' }));
  await page.goto("/search/?mode=signs&q=MU+USZ");
  const panel = page.locator('[data-strip-tablet="P100001"]');
  await panel.locator("summary").press("Enter");
  const link = panel.locator('figcaption a[href*="P100001/?hit="][href$="#line-2"]');
  await expect(link).toBeVisible();
  await link.focus();
  await page.keyboard.press("Enter");
  await expect(page.locator("#line-2").getByText("Below line threshold")).toBeVisible();
  await expect(page.locator("#line-0")).not.toContainText("Below line threshold");
  // The hit starts at sign 2 of the final line. Enter keyboard navigation
  // there without changing the two-sign citation as focus moves.
  const entry = page.locator('.tok[tabindex="0"]');
  await expect(entry).toHaveCount(1);
  await expect(entry).toHaveAttribute("data-signs", "1");
  await page.keyboard.press("Tab");
  await expect(page.locator("#line-2 .tok").nth(1)).toBeFocused();
  await page.keyboard.press("ArrowRight");
  await expect(page.locator("#line-2 .tok").nth(2)).toBeFocused();
  await expect(page.locator("[data-cite-passage]")).toHaveAttribute("href", /from=2&to=2&hit=2-3\./);
  await expect(page.locator("#line-1 .tok").first()).toHaveRole("button");
  await page.locator("#line-1 .tok").first().press("ArrowDown");
  await expect(page.locator("#line-2 .tok").first()).toBeFocused();
  await expect(page.locator("#line-2 .tok").first()).toHaveAccessibleName(/A/);
  await expect(page.locator("#line-2 .tok").first()).toHaveAccessibleDescription(/below line threshold/);
  await page.setViewportSize({ width: 360, height: 740 });
  const bar = page.locator("[data-reading-place]");
  await expect(bar).toContainText("P100001");
  await expect(bar).toContainText("Automated reading");
  await expect(bar.locator("a")).toHaveAttribute("href", /from=2&to=2&hit=/);
  await bar.getByRole("button", { name: "Show photo" }).click();
  await expect(page.locator("[data-photo]")).toBeInViewport();
  await expect(page.locator("[data-return-line]")).toBeInViewport();
  await page.locator("[data-return-line]").click();
  await expect(page.locator("#line-2")).toBeInViewport();
  await expect(page.locator("#line-2 .sign.lit")).toHaveCount(2);
  await page.setViewportSize({ width: 1280, height: 800 });
  await expect(page.getByRole("heading", { name: /Automated reading.*P100001/ })).toBeVisible();
  await expect(bar).toBeHidden();
  const copy = await page.locator("[data-tablet-text]").evaluate((text) => {
    const selection = window.getSelection()!;
    selection.selectAllChildren(text);
    const reading = selection.toString();
    selection.removeAllRanges();
    return reading;
  });
  expect(copy).toContain("MU");
  expect(copy).not.toContain("Below line threshold");
  const cite = page.locator("[data-cite-passage]");
  await expect(cite).toHaveAttribute("href", /from=2&to=2&hit=/);
  await page.evaluate(() => { location.hash = "line-0"; });
  await page.locator("#line-0 [data-line-label]").click();
  await expect(page.locator(".dot.lit")).toHaveCount(4);
  await page.goBack();
  await expect(page.locator("#line-2 .sign.lit")).toHaveCount(2);
  await expect(page.locator(".dot.lit")).toHaveCount(0);
  await expect(page.locator("[data-selection]")).toHaveText("No photo position for this line.");
  await expect(cite).toHaveAttribute("href", /from=2&to=2&hit=/);
  await expect(page.locator("[data-strip]")).toBeDisabled();
  await expect(page.locator("[data-next]")).toBeDisabled();
  await page.locator("[data-prev]").click();
  await expect(page.locator("[data-strip]")).toBeEnabled();
  await expect(cite).toHaveAttribute("href", /from=0&to=0$/);
});

test("text selection updates both citation links without a photograph", async ({ browser }) => {
  const page = await browser.newPage({ viewport: { width: 390, height: 844 }, hasTouch: true });
  await page.route("https://photos.invalid/p.jpg", (route) => route.abort());
  await page.goto("/tablets/P100001/");
  const cite = page.locator("[data-cite-passage]");
  const mobile = page.locator("[data-current-cite]");
  await page.locator("#line-0 .tok").first().press("Enter");
  await expect(cite).toHaveAttribute("href", /from=0&to=0&hit=1-1\./);
  await page.locator("#line-2 .sign").first().tap();
  await expect(cite).toHaveAttribute("href", /from=2&to=2&hit=1-1\./);
  await expect(mobile).toHaveAttribute("href", (await cite.getAttribute("href"))!);
  await mobile.tap();
  await expect(page).toHaveURL(/from=2&to=2&hit=1-1\./);
  await page.close();
});

test("a stale tablet hit cannot cite a reused line number until a new selection", async ({ page }) => {
  await page.route("https://photos.invalid/p.jpg", (route) => route.fulfill({ contentType: "image/svg+xml",
    body: '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="2000"/>' }));
  await page.goto("/search/?mode=signs&q=MU+USZ");
  const first = page.locator("[data-results] > li").first();
  const path = await first.getByRole("link", { name: "obverse 1, signs 1-2", exact: true }).getAttribute("href");
  const stale = new URL(path!, page.url());
  stale.searchParams.set("hit", stale.searchParams.get("hit")!.replace(/\.[a-f0-9]{64}\./, `.${"0".repeat(64)}.`));
  await page.goto(stale.href);
  const warning = page.locator("[data-stale-hit]");
  const cite = page.locator("[data-cite-passage]");
  const compare = page.locator("[data-compare-passage]");
  await expect(page.locator("[data-photo][data-linked]")).toBeVisible();
  await expect(page.locator("[data-strip]")).toBeDisabled();
  await expect(page.locator("[data-next]")).toBeDisabled();
  await expect(page.locator("[data-prev]")).toBeDisabled();
  await expect(warning).toBeVisible();
  await expect(cite).not.toHaveAttribute("href");
  await expect(compare).not.toHaveAttribute("href");
  await expect(page.locator("[data-reading-place]")).toBeHidden();
  await page.locator("#line-2 .tok").first().press("Enter");
  await expect(warning).toBeHidden();
  await expect(cite).toHaveAttribute("href", /from=2&to=2&hit=/);
  await expect(compare).toHaveAttribute("href", /start-a=2/);
  await page.evaluate(() => { location.hash = "line-0"; });
  await expect(cite).toHaveAttribute("href", /from=0&to=0$/);
  await expect(page.locator("[data-strip]")).toBeEnabled();
  await expect(page.locator("[data-selection]")).toContainText("MU");
  await page.goBack();
  await expect(cite).toHaveAttribute("href", /from=2&to=2&hit=/);
  await page.reload();
  await expect(page.locator("#line-2[data-selected]")).toBeVisible();
  await cite.click();
  await expect(page.locator("[data-citation]")).toContainText("reverse 1");
});

test("a photo preview links the named source directly and restores the submitted query on edits", async ({ page }) => {
  await page.goto("/search/?mode=signs&q=MU+USZ");
  const results = page.locator("[data-results] > li");
  const result = results.first();
  await expect(results.filter({ hasText: "P100002" }).getByRole("link", { name: /CDLI reference photo.*opens in new tab/ })).toHaveAttribute("href", "https://photos.invalid/p");
  const link = result.getByRole("link", { name: /CDLI photo source.*opens in new tab/ });
  await expect(link).toHaveAttribute("href", "https://photos.invalid/p");
  await expect(link).toHaveAttribute("target", "_blank");
  await link.focus();
  await expect(link).toBeFocused();
  await expect(result.locator("ul > li:visible")).toHaveCount(1);
  await expect(page.locator("[data-applied]")).toBeHidden();
  await page.locator("#q").fill("SA");
  await expect(page.locator("[data-applied]")).toContainText("MU USZ");
  await expect(page.locator("[data-applied]")).toBeVisible();
});

import { lineKey, occurrenceKey } from "../src/lib/occurrence";
import { passagePath } from "../src/lib/passage-link";
import { readFile } from "node:fs/promises";
import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";
import { parseCollection, serializeCollection } from "../src/lib/collection";

async function download(page: Page) {
  const pending = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download collection" }).click();
  return readFile(await (await pending).path(), "utf8");
}

const file = (text: string) => ({ name: "collection.json", mimeType: "application/json", buffer: Buffer.from(text) });

test("same-tab passage links replace stale confirmations without losing private entries", async ({ page }) => {
  await page.goto("/collection/");
  const identity = await page.locator("[data-collection]").evaluate(({ dataset }) => ({
    source: dataset.source!, release: dataset.release!,
  }));
  const open = (id: string, line = 0) => page.goto("/collection/#" + passagePath(identity, id, line));
  const pending = page.locator("[data-pending]");
  const confirm = page.getByRole("button", { name: "Add passage" });
  await expect(page.locator("[data-id]")).toBeEnabled();
  const backups = page.getByRole("link", { name: "Import or restore" });
  await expect(backups).toBeVisible();
  await expect(page.locator("[data-download]")).toBeHidden();
  await open("P100001");
  await expect(backups).toBeHidden();
  await confirm.click();
  await page.locator("textarea").fill("keep this note");
  await open("P100001", 1);
  await expect(pending).toContainText("P100001");
  await open("P100003"); // Withheld
  await expect(pending).toContainText("Enter a tablet ID");
  await expect(confirm).toHaveCount(0);
  await open("P100001", 1);
  await expect(pending).toContainText("P100001");
  await open("P100002");
  await expect(pending).toContainText("P100002");
  await confirm.click();
  expect(parseCollection(await download(page))).toMatchObject([
    { tablet: "P100001", from: 0, note: "keep this note" }, { tablet: "P100002", from: 0 },
  ]);
});

for (const width of [360, 1280]) {
  test(`passage confirmation and download stay in view at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 640 });
    await page.goto("/collection/");
    const identity = await page.locator("[data-collection]").evaluate(({ dataset }) => ({
      source: dataset.source!, release: dataset.release!,
    }));
    const path = passagePath(identity, "P100001", 0);
    await page.goto(path);
    await page.getByRole("link", { name: "Review in my collection" }).click();
    const confirm = page.getByRole("button", { name: "Add passage" });
    await expect(confirm).toBeInViewport({ ratio: 1 });
    await expect(page.locator("[data-pending]")).toContainText("P100001 · obverse 1");
    await expect(page.locator("[data-download]")).toBeDisabled();
    await confirm.click();
    await expect(page.locator("[data-status]")).toBeFocused();
    await expect(page.locator("[data-status]")).toContainText("Added P100001 · obverse 1 to this tab. Download");
    await expect(page.locator("[data-download]")).toBeInViewport({ ratio: 1 });
    expect(new URL(page.url()).hash).toBe("");
    expect(parseCollection(await download(page))).toMatchObject([{ tablet: "P100001", from: 0, to: 0 }]);
  });
}

test("a tablet and a passage survive a private collection file round trip in a fresh context", async ({ page, browser }) => {
  await page.route("https://photos.invalid/**", (r) => r.abort());
  await page.goto("/tablets/P100001/");
  await page.getByRole("link", { name: "My collection" }).click();
  const add = page.getByRole("button", { name: "Add", exact: true });
  await expect(add).toBeEnabled();
  await expect(page.locator("[data-id]")).toHaveValue("P100001");
  await add.click();
  const notes = page.locator("textarea");
  const note = "𒀭 še\n<private note>";
  await notes.first().fill(note);
  await add.click();
  await expect(notes).toHaveCount(1);
  await page.locator("[data-from]").selectOption("0");
  await page.locator("[data-to]").selectOption("2");
  await add.click();
  await expect(notes).toHaveCount(2);
  const text = await download(page);
  const saved = parseCollection(text);
  expect(saved[0]?.note).toBe(note);
  expect(saved[1]?.citation).toContain("obverse 1–reverse 1");
  const context = await browser.newContext({ viewport: { width: 360, height: 800 } });
  const fresh = await context.newPage();
  try {
    await fresh.goto(new URL("/collection/", page.url()).href);
    await fresh.locator("[data-import]").click();
    await expect(fresh.locator("[data-file]")).toBeEnabled();
    const requests: string[] = [];
    fresh.on("request", (r) => { if (r.resourceType() !== "font") requests.push(r.url()); });
    await fresh.locator("[data-file]").setInputFiles(file(text));
    await expect(fresh.locator("[data-proposed] li")).toHaveCount(2);
    await expect(fresh.locator("textarea")).toHaveCount(0);
    await fresh.getByRole("button", { name: "Import 2" }).click();
    await expect(fresh.locator("textarea").first()).toHaveValue(note);
    expect(parseCollection(await download(fresh))).toEqual(saved);
    expect(await fresh.evaluate(() => document.documentElement.scrollWidth)).toBe(360);
    expect(await fresh.evaluate(() => [localStorage.length, sessionStorage.length])).toEqual([0, 0]);
    expect(requests).toEqual([]);
    const result = await new AxeBuilder({ page: fresh }).withTags(["wcag2a", "wcag2aa", "wcag21aa", "wcag22aa"]).analyze();
    expect(result.violations.map((v) => v.id)).toEqual([]);
  } finally {
    await context.close();
  }
});

test("import can be cancelled, merged with conflicts or rejected without changing a note", async ({ page }) => {
  await page.goto("/collection/?tablet=P100001");
  await page.getByRole("button", { name: "Add", exact: true }).click();
  await page.locator("textarea").fill("original");
  const [first] = parseCollection(await download(page));
  const changed = { ...first!, note: '<img src="https://photos.invalid/unsafe">' };
  const incoming = file(serializeCollection([first!, changed, { ...first!, release: "old" }]));
  await page.locator("[data-import]").click();
  await expect(page.locator("[data-file]")).toBeEnabled();
  const input = page.locator("[data-file]");
  await input.setInputFiles(incoming);
  const preview = page.locator("[data-preview]");
  await expect(preview).toContainText("Conflict · keep both");
  await expect(preview).toContainText("Unavailable in this release");
  await expect(preview.locator("img")).toHaveCount(0);
  await page.getByRole("button", { name: "Cancel" }).click();
  await expect(page.locator("textarea")).toHaveValue("original");
  await input.setInputFiles(file("{"));
  await expect(page.locator("[data-status]")).toContainText("Invalid JSON");
  await input.setInputFiles(incoming);
  await page.getByRole("button", { name: "Import 2" }).click();
  expect(parseCollection(await download(page))).toEqual([first, changed, { ...first, release: "old" }]);
});

test("browser recovery requires consent to save notes and can be cleared independently", async ({ page }) => {
  await page.goto("/collection/?tablet=P100001");
  const note = page.locator("textarea");
  const saved = () => page.evaluate(() => JSON.stringify(localStorage));
  await page.locator("[data-from]").selectOption("1");
  await page.getByRole("button", { name: "Add", exact: true }).click();
  await note.fill("private 𒀭");
  await expect.poll(saved).toBe("{}");
  await page.getByRole("button", { name: "Start autosave" }).click();
  await expect.poll(saved).toContain("P100001");
  expect(await saved()).not.toContain("private");
  const consent = page.getByLabel("Include private notes in autosave");
  await consent.check();
  await expect.poll(saved).toContain("private 𒀭");
  await consent.uncheck();
  await expect.poll(saved).not.toContain("private");
  await consent.check();
  await note.fill("changed 𒀭");
  await page.reload();
  await expect(consent).not.toBeChecked();
  await page.getByRole("button", { name: "Restore saved copy" }).click();
  await expect(note).toHaveValue("changed 𒀭");
  await expect(page.locator("[data-entries] a")).toHaveAttribute("href", /from=1&to=1/);
  page.once("dialog", (dialog) => dialog.accept());
  await page.getByRole("button", { name: "Clear browser copy" }).click();
  await expect.poll(saved).toBe("{}");
  expect(parseCollection(await download(page))[0]?.note).toBe("changed 𒀭");
  await page.reload();
  await expect(page.getByRole("button", { name: "Start autosave" })).toBeEnabled();
  await expect(page.locator("[data-resume]")).toBeHidden();
  await expect(note).toHaveCount(0);
});

test("another tab cannot overwrite or silently revive a saved copy", async ({ page, context }) => {
  await page.goto("/collection/?tablet=P100001");
  await page.getByRole("button", { name: "Add", exact: true }).click();
  await page.locator("[data-auto]").click();
  await expect(page.locator("[data-auto]")).toHaveText("Stop autosave");
  const second = await context.newPage();
  await second.goto("/collection/");
  await second.locator("[data-resume]").click();
  await second.locator("textarea").fill("second tab");
  await second.locator("[data-save-notes]").check();
  await second.locator("[data-auto]").click();
  await expect(second.locator("[data-recovery-status]")).toContainText("Another tab");
  expect(await page.evaluate(() => JSON.stringify(localStorage))).not.toContain("second tab");
  await second.evaluate(() => { localStorage.clear(); });
  await expect(page.locator("[data-recovery-status]")).toContainText("changed elsewhere");
  await page.locator("textarea").fill("first tab");
  expect(await page.evaluate(() => localStorage.length)).toBe(0);
  expect(parseCollection(await download(second))[0]?.note).toBe("second tab");
  expect(parseCollection(await download(page))[0]?.note).toBe("first tab");
});

for (const blocked of ["denied", "full"]) {
  test(`file backups work with ${blocked} browser storage`, async ({ page }) => {
    await page.addInitScript((mode) => {
      if (mode === "denied") Object.defineProperty(window, "localStorage", { get() { throw new DOMException("blocked"); } });
      else Storage.prototype.setItem = () => { throw new DOMException("full", "QuotaExceededError"); };
    }, blocked);
    await page.goto("/collection/?tablet=P100002");
    await page.getByRole("button", { name: "Add", exact: true }).click();
    if (blocked === "full") await page.locator("[data-auto]").click();
    await expect(page.locator("[data-recovery-status]")).toContainText("Download a file");
    expect(parseCollection(await download(page))[0]?.tablet).toBe("P100002");
  });
}

test("two overlapping sign ranges and a legacy line retain distinct notes", async ({ page }) => {
  await page.goto("/collection/");
  const input = page.locator("[data-id]");
  await expect(input).toBeEnabled();
  const identity = await page.locator("[data-collection]").evaluate(({ dataset }) => ({
    source: dataset.source!, release: dataset.release!,
  }));
  const tablet = "P100001";
  const signature = lineKey(["MU", "USZ", "SA", "KI"]);
  const add = async (path: string) => {
    await input.fill("https://example.invalid" + path);
    await page.getByRole("button", { name: "Add", exact: true }).click();
  };
  const paths = [0, 1].map((start) => passagePath(identity, tablet, 0, 0,
    occurrenceKey(identity, tablet, signature, { line: 0, start, length: 3 - start })));
  const notes = page.locator("textarea");
  for (const [i, path] of paths.entries()) {
    await add(path);
    await expect(notes).toHaveCount(i + 1);
    await notes.last().fill(`private ${await notes.count()}`);
  }
  const first = paths[0]!;
  await add(first);
  await expect(page.locator("[data-status]")).toContainText("Already");
  for (const invalid of [first.replace(signature, "wrong"), first + "&hit=", first.replace("to=0", "to=1")]) {
    await add(invalid);
    await expect(page.locator("[data-status]")).toContainText("sign range");
  }
  const text = await download(page);
  const entries = parseCollection(text);
  expect(entries.map((e) => e.note)).toEqual(["private 1", "private 2"]);
  expect(entries[1]!.citation).toContain("signs 2-3");
  expect(text.match(/private/g)).toHaveLength(2);
  await page.reload();
  await page.locator("[data-import]").click();
  const upload = page.locator("[data-file]");
  await expect(upload).toBeEnabled();
  await upload.setInputFiles(file(text));
  await page.locator("[data-merge]").click();
  const legacy = { tablet, ...identity, from: 0, to: 0, citation: "original citation", note: "whole line" };
  await upload.setInputFiles(file(JSON.stringify({ format: "cuneiform-explorer-collection-1", entries: [legacy] })));
  await page.locator("[data-merge]").click();
  expect(await page.locator("[data-entries] a").evaluateAll((links) => links.map((a) => a.getAttribute("href"))))
    .toEqual([...paths, passagePath(identity, tablet, 0)]);
  expect(parseCollection(await download(page))).toEqual([...entries, { ...legacy, hit: null }]);
});

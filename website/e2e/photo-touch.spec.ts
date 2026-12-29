import { existsSync } from "node:fs";
import { expect, test, type Locator, type Page } from "@playwright/test";

import { photo, photoUrl } from "./photo";

// The shared photo panel's reach (src/client/photo-marks.ts): a tap near a sign's mark chooses it, on the tablet page
// and in the browser Reader alike.
test.use({ viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true });

/** Taps 15 CSS pixels below the center of DOT, clear of the mark itself. */
async function tapBelow(page: Page, dot: Locator) {
  await dot.scrollIntoViewIfNeeded();
  const box = (await dot.boundingBox())!;
  const x = box.x + box.width / 2, y = box.y + box.height / 2 + 15;
  expect(await page.evaluate(([px, py]) => document.elementFromPoint(px!, py!)?.matches(".dot") ?? false, [x, y])).toBe(false);
  await page.touchscreen.tap(x, y);
}

test("on the tablet page a tap beside a sign's mark chooses that sign", async ({ page }) => {
  await page.route(photoUrl, (r) => r.fulfill(photo()));
  await page.goto("/tablets/P100001/");
  const fig = page.locator("[data-photo]");
  const dot = fig.locator('.dot[data-i="1"]').first();
  await expect(dot).toBeAttached();
  const line = await dot.getAttribute("data-line");
  await tapBelow(page, dot);
  await expect(fig.locator(".dot.lit")).toHaveCount(1);
  await expect(fig.locator(".dot.lit")).toHaveAttribute("data-i", "1");
  await expect(fig.locator(".dot.lit")).toHaveAttribute("data-line", line!);
});

test("in the browser Reader a tap beside a sign's mark chooses that sign", async ({ page }) => {
  test.skip(!existsSync("dist/read/index.html"), "No browser Reader in this build");
  // A reading without models: two lines of signs well apart on a 400 x 300 photograph.
  await page.addInitScript(() => {
    const result = {
      lines: [["A", "KA", "DU"], ["AN", "KI"]], signP: [[0.97, 0.92, 0.85], [0.5, 0.97]], width: 400, height: 300,
      points: [[[80, 90], [200, 90], [320, 90]], [[120, 210], [280, 210]]], bounds: [[40, 60, 360, 120], [80, 180, 320, 240]],
    };
    class FakeWorker {
      onmessage: ((e: { data: unknown }) => void) | null = null;
      readonly url: string;
      constructor(url: URL | string) { this.url = String(url); }
      terminate = () => {};
      postMessage(msg: { key?: string }) {
        const r = this.url.includes("surfaces") ? [] : this.url.includes("words")
          ? { words: [null, null] } : msg.key === "det" ? { n: 1, pitch: 1 } : result;
        setTimeout(() => this.onmessage?.({ data: { event: "done", result: r } }), 10);
      }
    }
    Object.assign(window, { Worker: FakeWorker });
  });
  await page.goto("/read/");
  const png = await page.evaluate(() => {
    const canvas = Object.assign(document.createElement("canvas"), { width: 400, height: 300 });
    const ctx = canvas.getContext("2d")!;
    ctx.fillStyle = "#7a5a3a";
    ctx.fillRect(0, 0, 400, 300);
    return canvas.toDataURL().slice("data:image/png;base64,".length);
  });
  await page.locator("#pick").setInputFiles({ name: "tablet.png", mimeType: "image/png", buffer: Buffer.from(png, "base64") });
  const period = page.locator("select#period");
  if (await period.count()) await period.selectOption({ index: 1 });
  await page.locator("#run").click();
  const dot = page.locator('.overlay .dot[data-line="1"][data-i="1"]');
  await expect(dot).toBeAttached();
  await tapBelow(page, dot);
  await expect(page.locator(".dot.lit")).toHaveCount(1);
  await expect(page.locator('.sign[data-line="1"][data-i="1"]')).toHaveAttribute("aria-pressed", "true");
  await expect(page.locator("#selection")).toHaveText("Line 1 · sign 2 of 3 · KA · reading confidence 90–95%");
});

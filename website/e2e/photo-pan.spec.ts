import { expect, test } from "@playwright/test";

import { photo, photoUrl } from "./photo";

// The shared photo panel (src/client/photo-view.ts), also used by the browser Reader.
for (const width of [390, 1280]) {
  test(`at ${width}px a sign chosen off a zoomed photo comes into view without changing the zoom`, async ({ page }) => {
    await page.setViewportSize({ width, height: 844 });
    await page.route(photoUrl, (r) => r.fulfill(photo()));
    await page.goto("/tablets/P100001/");
    const fig = page.locator("[data-photo]");
    const stage = fig.locator(".stage");
    await expect(fig.locator(".dot").first()).toBeAttached();
    const zoomIn = fig.getByRole("button", { name: "Zoom in" });
    for (let i = 0; i < 3; i++) await zoomIn.click();
    await expect(stage).toHaveAttribute("data-zoom", "");
    const plane = fig.locator(".plane");
    const zoom = await plane.evaluate((el) => el.style.width);
    // The sign whose mark lies farthest from the visible part of the photo.
    const target = await stage.evaluate((el) => {
      const view = el.getBoundingClientRect();
      const cx = view.x + view.width / 2, cy = view.y + view.height / 2;
      let best = { line: "", i: "", d: -1 };
      for (const dot of el.querySelectorAll<SVGCircleElement>(".dot")) {
        const box = dot.getBoundingClientRect();
        const d = Math.hypot(box.x - cx, box.y - cy);
        if (d > best.d) best = { line: dot.dataset.line!, i: dot.dataset.i!, d };
      }
      return best;
    });
    const dot = fig.locator(`.dot[data-line="${target.line}"][data-i="${target.i}"]`);
    const inStage = () => dot.evaluate((d) => {
      const a = d.getBoundingClientRect(), b = d.closest(".stage")!.getBoundingClientRect();
      const x = a.x + a.width / 2, y = a.y + a.height / 2;
      return x >= b.left && x <= b.right && y >= b.top && y <= b.bottom;
    });
    expect(await inStage()).toBe(false);
    // Choose that one sign from the text: its word, then Shift+arrows to the sign.
    const sign = page.locator(`.line[data-line="${target.line}"] .sign[data-i="${target.i}"]`);
    const tok = sign.locator("xpath=ancestor::*[contains(@class,'tok')][1]");
    await tok.focus();
    // Focus only lights the word; Shift+arrows choose one of its signs.
    const chosen = fig.locator(`.dot.lit[data-line="${target.line}"][data-i="${target.i}"]`);
    for (let i = 0; i < 6 && (i === 0 || !(await chosen.count())); i++) await tok.press("Shift+ArrowRight");
    await expect(fig.locator(".dot.lit")).toHaveCount(1);
    await expect(chosen).toHaveCount(1);
    await expect.poll(inStage).toBe(true);
    expect(await plane.evaluate((el) => el.style.width)).toBe(zoom);
    await expect(stage).toHaveAttribute("data-zoom", "");
  });
}

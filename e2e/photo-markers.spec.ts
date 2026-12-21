import { expect, test } from "@playwright/test";

test("overlapping markers follow the closest center on hover and click", async ({ page }) => {
  await page.route("https://photos.invalid/p.jpg", (r) => r.fulfill({ contentType: "image/svg+xml",
    body: '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="2000"/>' }));
  await page.goto("/tablets/P100001/");
  const fig = page.locator("[data-photo]");
  const dots = fig.locator(".dot");
  await expect(dots.first()).toBeVisible();
  await fig.locator(".stage").scrollIntoViewIfNeeded();
  // Put two signs one CSS pixel apart. Both centers hit the later circle.
  const { x, y, first, last } = await dots.evaluateAll((nodes) => {
    const a = nodes[0] as SVGCircleElement;
    const b = nodes.at(-1) as SVGCircleElement;
    const svg = a.ownerSVGElement!;
    const { width, height } = svg.viewBox.baseVal;
    const scale = svg.getScreenCTM()!.a;
    const center = new DOMPoint(width / 2, height / 2).matrixTransform(svg.getScreenCTM()!);
    // Rounding the first center down to a whole pixel would select the second.
    const x = Math.floor(center.x) + 0.875;
    for (const [dot, offset] of [[a, 0], [b, -1]] as const) {
      dot.setAttribute("cx", String(width / 2 + (x - center.x + offset) / scale));
      dot.setAttribute("cy", String(height / 2));
    }
    return { x, y: center.y, first: a.dataset.i!, last: b.dataset.i! };
  });
  expect(first).not.toBe(last);
  await page.mouse.move(x - 1, y);
  await expect(fig.locator(".dot.lit").first()).toHaveAttribute("data-i", last);
  await page.mouse.move(x, y);
  await expect(fig.locator(".dot.lit").first()).toHaveAttribute("data-i", first);
  await page.mouse.click(x, y);
  await page.mouse.move(0, 0);
  await expect(fig.locator(".dot.lit").first()).toHaveAttribute("data-i", first);
});

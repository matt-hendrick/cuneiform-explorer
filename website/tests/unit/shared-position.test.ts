// @vitest-environment happy-dom
import { expect, test } from "vitest";
import { groupPositions, markSigns } from "../../src/client/link-reading";

test("a shared photo point identifies both signs without merging its neighbour", () => {
  const dots = [255.1, 255.1, 255.2, 255.1].map((x, i) => {
    const dot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    dot.dataset.i = String(i);
    dot.setAttribute("cx", String(x));
    dot.setAttribute("cy", i === 3 ? "664" : "663.8");
    return dot;
  });
  groupPositions(dots);
  expect(dots.map(markSigns)).toEqual([[0, 1], [0, 1], [2], [3]]);
  expect(markSigns(document.createElementNS("http://www.w3.org/2000/svg", "polyline"))).toBeNull();
});

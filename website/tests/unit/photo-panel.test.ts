// @vitest-environment happy-dom
// The shared photo panel used by the tablet page and the browser Reader.
import { afterEach, expect, test } from "vitest";
import { photoToolsHtml } from "../../src/client/photo-tools";
import { photoView } from "../../src/client/photo-view";
import { lineNavigation } from "../../src/client/line-navigation";
import { drawOverlay } from "../../src/client/photo-overlay";
import { applyLayers, initLayers } from "../../src/client/photo-layers";
import { HIT_RADIUS, hitRadius, lightMarks, nearestMark } from "../../src/client/photo-marks";

afterEach(() => {
  document.body.replaceChildren();
  localStorage.clear();
});

function panel(toText = true) {
  const fig = document.createElement("figure");
  fig.dataset.photo = "";
  fig.innerHTML = photoToolsHtml(["dots", "paths", "confidence"], toText) + '<div class="stage"></div>';
  document.body.append(fig);
  return fig;
}

// happy-dom does no layout: give the stage a fixed box and let scrolling follow the plane's size.
function sized(fig: HTMLElement, width: number, height: number) {
  const stage = fig.querySelector<HTMLElement>(".stage")!;
  for (const [k, v] of [["offsetWidth", width], ["clientWidth", width], ["offsetHeight", height], ["clientHeight", height]] as const) {
    Object.defineProperty(stage, k, { configurable: true, get: () => v });
  }
  return stage;
}

function image(w: number, h: number) {
  const img = document.createElement("img");
  Object.defineProperty(img, "naturalWidth", { value: w });
  Object.defineProperty(img, "naturalHeight", { value: h });
  return img;
}

function dot(line: number, i: number, x: number, y: number) {
  const c = document.createElementNS("http://www.w3.org/2000/svg", "circle");
  c.setAttribute("class", "dot");
  c.setAttribute("cx", String(x));
  c.setAttribute("cy", String(y));
  c.dataset.line = String(line);
  c.dataset.i = String(i);
  return c;
}

test("the controls name every layer and include Go to line only for the tablet page", () => {
  const fig = panel(false);
  expect([...fig.querySelectorAll<HTMLInputElement>("[data-layer]")].map((b) => [b.dataset.layer, b.checked]))
    .toEqual([["dots", true], ["paths", true], ["confidence", true]]);
  expect(fig.querySelector("[data-to-text]")).toBeNull();
  expect(fig.querySelector<HTMLFieldSetElement>("[data-layers]")!.disabled).toBe(true);
  expect(fig.querySelector<HTMLElement>("[data-tools]")!.hidden).toBe(true);
  expect(panel(true).querySelector("[data-to-text]")).not.toBeNull();
});

test("selecting a sign off the visible part of a zoomed photo pans the least and keeps the zoom", () => {
  const fig = panel();
  const stage = sized(fig, 200, 200);
  const view = photoView(fig, image(1000, 1000));
  fig.querySelector<HTMLButtonElement>("[data-in]")!.click();
  fig.querySelector<HTMLButtonElement>("[data-in]")!.click();
  expect(stage.hasAttribute("data-zoom")).toBe(true);
  const width = view.plane.style.width;
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const target = dot(7, 0, 900, 500);
  svg.append(target, dot(1, 0, 500, 500));
  view.plane.append(svg);
  const before = { left: stage.scrollLeft, top: stage.scrollTop };
  // Visible: no pan.
  svg.lastElementChild!.classList.add("lit");
  view.select({ x: 500, y: 500, width: 100, height: 20 }, false);
  expect({ left: stage.scrollLeft, top: stage.scrollTop }).toEqual(before);
  svg.lastElementChild!.classList.remove("lit");
  // Off to the right: pan right only, until the sign is just inside the view.
  target.classList.add("lit");
  view.select({ x: 900, y: 500, width: 100, height: 20 }, false);
  const scale = parseFloat(view.plane.style.width) / 1000;
  expect(view.plane.style.width).toBe(width);
  expect(stage.scrollTop).toBe(before.top);
  expect(900 * scale - stage.scrollLeft).toBeCloseTo(200 - 24);
  view.dispose();
});

test("an unzoomed photo or the line strip does not pan for a selection", () => {
  const fig = panel();
  const stage = sized(fig, 200, 200);
  const view = photoView(fig, image(1000, 1000));
  view.select({ x: 900, y: 900, width: 10, height: 10 }, false);
  expect([stage.scrollLeft, stage.scrollTop]).toEqual([0, 0]);
  expect(stage.hasAttribute("data-zoom")).toBe(false);
});

test("line navigation steps through lines and keeps focus when an arrow is disabled", () => {
  const fig = panel();
  const calls: [number, string][] = [];
  const nav = lineNavigation(fig, 3, (i, source) => { calls.push([i, source]); nav.at(i); });
  const button = (k: string) => fig.querySelector<HTMLButtonElement>(`[data-${k}]`)!;
  const prev = button("prev"), strip = button("strip"), next = button("next");
  expect(strip.textContent).toBe("Zoom to line");
  expect(fig.querySelector<HTMLElement>("[data-lines]")!.hidden).toBe(false);
  expect(prev.disabled).toBe(true);
  next.click();
  next.click();
  next.focus();
  next.click();
  expect(calls).toEqual([[0, "controls"], [1, "controls"], [2, "controls"]]);
  expect(next.disabled).toBe(true);
  expect(document.activeElement).toBe(strip);
  strip.click();
  expect(calls.at(-1)).toEqual([2, "zoom"]);
  nav.away(-1, 3, true);
  expect([nav.current(), prev.disabled, next.disabled, strip.disabled]).toEqual([-1, true, true, true]);
});

test("the overlay draws traces and confidence-coloured signs, and leaves unscored signs uncoloured", () => {
  const svg = drawOverlay(document, [200, 100], [2, 2], [
    { line: 1, xs: [10, 20, 30], ys: [10, 10, 10], ps: [0.99, 0.5, null] },
    { line: 2, xs: [10], ys: [30], ps: null },
  ], [{ surface: "obverse", x: 0, y: 0, w: 50, h: 40 }, { surface: "reverse", x: 0, y: 0, w: 500, h: 40 }],
  (line, i) => `s${line}.${i}`);
  expect(svg.getAttribute("viewBox")).toBe("0 0 200 100");
  expect(svg.querySelectorAll(".face")).toHaveLength(1);
  expect(svg.querySelector(".path")!.getAttribute("points")).toBe("20,20 40,20 60,20");
  const dots = [...svg.querySelectorAll<SVGCircleElement>(".dot")];
  expect(dots.map((d) => d.getAttribute("fill"))).toEqual(["var(--conf-c4)", "var(--conf-c1)", null, null]);
  expect(dots.map((d) => d.classList.contains("unscored"))).toEqual([false, false, true, true]);
  expect(dots.map((d) => d.querySelector("title")!.textContent)).toEqual(["s1.0 · 99%", "s1.1 · 50%", "s1.2", "s2.0"]);
});

test("lighting marks picks one line's signs and traces; layer switches persist", () => {
  const fig = panel();
  const svg = drawOverlay(document, [100, 100], [1, 1], [
    { line: 1, xs: [10, 20], ys: [10, 10], ps: [1, 1] }, { line: 2, xs: [10, 20], ys: [50, 50], ps: [1, 1] },
  ], [], () => "");
  fig.querySelector(".stage")!.append(svg);
  lightMarks(svg, 2, [1]);
  expect([...svg.querySelectorAll<SVGElement>(".lit")].map((e) => [e.getAttribute("class"), e.dataset.line]))
    .toEqual([["path lit", "2"], ["dot lit", "2"]]);
  initLayers(fig);
  const paths = fig.querySelector<HTMLInputElement>('[data-layer="paths"]')!;
  paths.checked = false;
  paths.dispatchEvent(new Event("change"));
  expect(svg.classList.contains("no-paths")).toBe(true);
  paths.checked = true;
  applyLayers(fig);
  expect(paths.checked).toBe(false);
});

test("between marks, the nearest sign within reach wins, else the nearest point of a line trace", () => {
  const svg = drawOverlay(document, [400, 400], [1, 1], [
    { line: 1, xs: [100, 200], ys: [100, 100], ps: [1, 1] }, { line: 2, xs: [100], ys: [300], ps: [1] },
  ], [], () => "");
  const pick = (x: number, y: number, r: number) => {
    const mark = nearestMark(svg, x, y, r);
    return mark && [mark.getAttribute("class"), mark.dataset.line, mark.dataset.i ?? null];
  };
  expect(pick(110, 115, 22)).toEqual(["dot", "1", "0"]);
  // Off the trace between two signs: the line.
  expect(pick(150, 110, 22)).toEqual(["path", "1", null]);
  // Out of reach: nothing.
  expect(pick(110, 115, 10)).toBeNull();
  expect(pick(300, 300, 22)).toBeNull();
  // Two signs equally near choose neither sign, only their line.
  expect(pick(150, 100, 60)).toEqual(["path", "1", null]);
  // Hidden layers are not chosen.
  svg.classList.add("no-dots");
  expect(pick(110, 115, 22)).toEqual(["path", "1", null]);
  svg.classList.add("no-paths");
  expect(pick(110, 115, 22)).toBeNull();
});

test("a finger or pen reaches farther than a mouse", () => {
  expect(HIT_RADIUS.coarse).toBeGreaterThan(HIT_RADIUS.fine);
  for (const [pointerType, r] of [["touch", HIT_RADIUS.coarse], ["pen", HIT_RADIUS.coarse], ["mouse", HIT_RADIUS.fine]] as const) {
    expect(hitRadius(new PointerEvent("click", { pointerType }))).toBe(r);
  }
});

// Sign marks on the photo: finding the mark under the pointer, choosing it, and lighting a line's marks.
// Shared by the tablet page and the browser Reader; they differ only in how they light and describe their text.

// Coordinates can be shared when one reading expands into multiple signs.
// Keep each text index independently selectable, but never pick an arbitrary
// topmost sign when the pointer identifies only the shared position.
export function markSigns(mark: SVGElement): number[] | null {
  if (mark.dataset.i === undefined) return null;
  return (mark.dataset.shared ?? mark.dataset.i).split(",").map(Number);
}

export function groupPositions(dots: Iterable<SVGCircleElement>) {
  const groups = new Map<string, SVGCircleElement[]>();
  for (const dot of dots) {
    const key = [dot.getAttribute("cx"), dot.getAttribute("cy")].join(",");
    const group = groups.get(key);
    if (group) group.push(dot);
    else groups.set(key, [dot]);
  }
  for (const group of groups.values()) {
    if (group.length < 2) continue;
    const indices = group.map((dot) => dot.dataset.i).join(",");
    for (const dot of group) dot.dataset.shared = indices;
  }
}

function samePosition(a: SVGCircleElement, b: SVGCircleElement) {
  return a.dataset.line === b.dataset.line && a.dataset.shared !== undefined && a.dataset.shared === b.dataset.shared;
}

/** How far from a mark, in CSS pixels, a tap (finger or pen) or a mouse click still chooses it. */
export const HIT_RADIUS = { coarse: 22, fine: 10 } as const;

export function hitRadius(event: MouseEvent): number {
  const type = event instanceof PointerEvent ? event.pointerType : "";
  const coarse = type === "touch" || type === "pen" ||
    (type !== "mouse" && typeof matchMedia === "function" && matchMedia("(pointer: coarse)").matches);
  return coarse ? HIT_RADIUS.coarse : HIT_RADIUS.fine;
}

function points(path: SVGElement): [number, number][] {
  return (path.getAttribute("points") ?? "").trim().split(/\s+/).filter(Boolean)
    .map((pair) => pair.split(",").map(Number) as [number, number]);
}

function toSegment(x: number, y: number, [ax, ay]: [number, number], [bx, by]: [number, number]): number {
  const dx = bx - ax, dy = by - ay, length = dx * dx + dy * dy;
  const t = length ? Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / length)) : 0;
  return Math.hypot(x - ax - t * dx, y - ay - t * dy);
}

function nearestDot(svg: SVGSVGElement, x: number, y: number, radius: number): SVGCircleElement | null {
  let best: SVGCircleElement | null = null;
  let distance = radius;
  let tied = false;
  for (const dot of svg.querySelectorAll<SVGCircleElement>(".dot")) {
    const d = Math.hypot(Number(dot.getAttribute("cx")) - x, Number(dot.getAttribute("cy")) - y);
    if (d < distance || (d === distance && !best)) {
      best = dot;
      distance = d;
      tied = false;
    } else if (d === distance && best && !samePosition(dot, best)) {
      tied = true;
    }
  }
  return tied ? null : best;
}

function nearestTrace(svg: SVGSVGElement, x: number, y: number, radius: number): SVGElement | null {
  let best: SVGElement | null = null;
  let distance = radius;
  for (const path of svg.querySelectorAll<SVGElement>(".path")) {
    const pts = points(path);
    pts.forEach((p, i) => {
      const d = toSegment(x, y, p, pts[Math.min(i + 1, pts.length - 1)]!);
      if (d <= distance) {
        best = path;
        distance = d;
      }
    });
  }
  return best;
}

/**
 * The mark of SVG nearest (X, Y) within RADIUS, all in the overlay's own units: a sign's dot if any lies within reach,
 * else the nearest point of a line trace (its whole line). Layers switched off are skipped. Equally near dots of
 * different positions choose no dot.
 */
export function nearestMark(svg: SVGSVGElement, x: number, y: number, radius: number): SVGElement | null {
  const dot = svg.classList.contains("no-dots") ? null : nearestDot(svg, x, y, radius);
  if (dot) return dot;
  return svg.classList.contains("no-paths") ? null : nearestTrace(svg, x, y, radius);
}

// A later line can paint over the center of another sign. Only consider marks
// actually under the pointer, in this overlay, with the current zoom and layers.
function markUnder(target: SVGElement, event: MouseEvent): SVGElement | null {
  const svg = target.ownerSVGElement;
  let best: SVGCircleElement | null = null;
  let distance = Infinity;
  let tied = false;
  for (const hit of document.elementsFromPoint(event.clientX, event.clientY)) {
    if (!(hit instanceof SVGCircleElement) || hit.ownerSVGElement !== svg || !hit.matches(".dot")) continue;
    const box = hit.getBoundingClientRect();
    const dx = box.x + box.width / 2 - event.clientX;
    const dy = box.y + box.height / 2 - event.clientY;
    const d = dx * dx + dy * dy;
    if (d < distance) {
      best = hit;
      distance = d;
      tied = false;
    } else if (d === distance && best && !samePosition(hit, best)) {
      tied = true;
    }
  }
  return tied ? null : best ?? target;
}

/** The mark a pointer event chooses: one under the pointer, else the nearest within a finger's (or a mouse
 * pointer's) reach, the same distance on screen at any zoom. */
export function photoMark(event: MouseEvent): SVGElement | null {
  const target = event.target;
  if (!(target instanceof Element)) return null;
  if (target instanceof SVGElement && target.matches(".dot, .path")) return markUnder(target, event);
  // Between marks: the overlay over the photo the pointer is on.
  const svg = target.closest<SVGSVGElement>("svg.overlay") ??
    target.closest(".plane")?.querySelector<SVGSVGElement>(":scope > svg.overlay") ?? null;
  const ctm = svg?.getScreenCTM();
  if (!svg || !ctm?.a) return null;
  const at = new DOMPoint(event.clientX, event.clientY).matrixTransform(ctm.inverse());
  return nearestMark(svg, at.x, at.y, hitRadius(event) / ctm.a);
}

/** Calls CHOOSE with the mark a click on PLANE (the photo and its overlay) chose, if any. */
export function onMarkClick(plane: HTMLElement, choose: (mark: SVGElement) => void): void {
  // Click coordinates may be rounded to whole pixels. Keep the matching
  // release point, but let the browser decide whether the gesture was a click.
  let release: PointerEvent | null = null;
  plane.addEventListener("pointerdown", () => { release = null; });
  plane.addEventListener("pointerup", (event) => { release = event; });
  plane.addEventListener("click", (event) => {
    const up = release;
    release = null;
    const samePointer = up && event instanceof PointerEvent && event.pointerId === up.pointerId &&
      event.target === up.target && Math.abs(event.clientX - up.clientX) < 1 && Math.abs(event.clientY - up.clientY) < 1;
    const mark = photoMark(samePointer ? up : event);
    if (mark) choose(mark);
  });
}

/** Lights the marks of SIGNS (indices) of LINE in ROOT, or the whole line's marks when SIGNS is null. */
export function lightMarks(root: ParentNode, line: number, signs: number[] | null): void {
  const want = new Set(signs ?? []);
  root.querySelectorAll<SVGElement>(`.dot[data-line="${line}"]`).forEach((dot) => {
    if (signs === null || want.has(Number(dot.dataset.i))) dot.classList.add("lit");
  });
  root.querySelectorAll(`.path[data-line="${line}"]`).forEach((p) => { p.classList.add("lit"); });
}

// Zooming or scrolling a sign under a stationary pointer also fires pointerover.
// Only intentional pointer movement should override a keyboard selection.
export function onHover<T extends Element | null>(root: Element, resolve: (e: PointerEvent) => T, show: (target: T) => void,
                                                  leave: () => void): void {
  let last: T | null = null;
  root.addEventListener("pointermove", (e) => {
    if (!(e instanceof PointerEvent)) return;
    if (e.pointerType === "touch") return;
    const target = resolve(e);
    if (last === target) return;
    last = target;
    show(target);
  });
  root.addEventListener("pointerleave", () => {
    last = null;
    leave();
  });
}

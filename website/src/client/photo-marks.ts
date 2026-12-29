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

// A later line can paint over the center of another sign. Only consider marks
// actually under the pointer, in this overlay, with the current zoom and layers.
export function photoMark(event: MouseEvent): SVGElement | null {
  const target = event.target;
  if (!(target instanceof SVGElement) || !target.matches(".dot, .path")) return null;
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

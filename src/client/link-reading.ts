import { linkedOccurrence, select } from "./highlight";
import type { photoView, Region } from "./photo-view";
import { lineBounds } from "../lib/line-bounds";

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

export function linkReading(fig: HTMLElement, view: ReturnType<typeof photoView>, natural: [number, number],
                            areas: Map<number, Region>, faces: Map<string, Region>) {
  const text = document.querySelector<HTMLElement>("[data-tablet-text]")!;
  const summary = fig.querySelector<HTMLElement>("[data-selection]")!;
  const toText = fig.querySelector<HTMLButtonElement>("[data-to-text]")!;
  const regions = new Map<HTMLElement, Region>();
  for (const row of text.querySelectorAll<HTMLElement>('.line:is([data-frame="photo"], [data-frame="estimate"])')) {
    const dots = view.plane.querySelectorAll<SVGCircleElement>(`.dot[data-line="${row.dataset.line!}"]`);
    const region = areas.get(Number(row.dataset.line)) ?? lineBounds([...dots].map((d) => [d.cx.baseVal.value, d.cy.baseVal.value]), natural);
    if (!region) continue;
    groupPositions(dots);
    regions.set(row, region);
    row.dataset.linked = "";
    row.querySelectorAll<HTMLElement>(".tok").forEach((tok) => {
      tok.setAttribute("aria-keyshortcuts", "Shift+ArrowLeft Shift+ArrowRight");
    });
    const label = row.querySelector<HTMLButtonElement>("[data-line-label]")!;
    label.disabled = false;
    label.ariaLabel = `Inspect ${row.closest("section")!.ariaLabel!}, line ${label.textContent.trim()}`;
  }
  const faceOnly = new Set<HTMLElement>();
  {
    for (const row of text.querySelectorAll<HTMLElement>(".line[data-surface]")) {
      if (regions.has(row)) continue;
      const surface = row.dataset.surface!;
      if (!["obverse", "reverse"].includes(surface)) continue;
      const area = areas.get(Number(row.dataset.line));
      const box = area ?? faces.get(surface);
      if (!box) continue;
      regions.set(row, box);
      if (!area) faceOnly.add(row);
      row.dataset.navigate = "";
      const label = row.querySelector<HTMLButtonElement>("[data-line-label]")!;
      label.disabled = false;
      label.ariaLabel = area ? `Show approximate area for ${label.textContent.trim()}` : `Show ${surface} for ${label.textContent.trim()}`;
    }
  }
  if (!regions.size) return;
  fig.dataset.linked = "";

  const rows = [...text.querySelectorAll<HTMLElement>(".line")].filter(row => regions.has(row));
  const prev = fig.querySelector<HTMLButtonElement>("[data-prev]")!;
  const next = fig.querySelector<HTMLButtonElement>("[data-next]")!;
  const strip = fig.querySelector<HTMLButtonElement>("[data-strip]")!;
  strip.textContent = "Zoom to line";
  fig.querySelector<HTMLElement>("[data-lines]")!.hidden = faceOnly.size === regions.size;
  prev.disabled = true;
  let current = -1;
  let chosen: number[] | null = null;
  let previous = -1;
  let following = 0;
  prev.onclick = () => { inspect(rows[previous]!, null, "controls"); };
  next.onclick = () => { inspect(rows[following]!, null, "controls"); };
  strip.onclick = () => {
    const row = rows[Math.max(0, current)]!;
    const occurrence = linkedOccurrence();
    const hit = occurrence?.line === Number(row.dataset.line) ? occurrence.hit : undefined;
    inspect(row, chosen, "zoom", hit);
  };

  function resetNavigation(row: HTMLElement | null, requested: boolean) {
    strip.disabled = requested;
    if (row) {
      const after = rows.findIndex((r) => Number(r.dataset.line) > Number(row.dataset.line));
      following = after < 0 ? rows.length : after;
      previous = following - 1;
    } else {
      // For an invalid link there is no safe starting line in either direction.
      previous = -1;
      following = requested ? rows.length : 0;
    }
  }

  // Photo registration can finish long after the reading and its citation are ready.
  function restore() {
    const occurrence = linkedOccurrence();
    const stale = !!document.querySelector("[data-stale-hit]:not([hidden])");
    const id = occurrence ? `line-${occurrence.line}` : location.hash.slice(1);
    const row = !stale && /^line-\d+$/.test(id) ? document.getElementById(id) : null;
    if (row && regions.has(row)) {
      inspect(row, occurrence?.signs ?? null, "controls", occurrence?.hit);
    } else {
      if (current !== -1) view.full();
      current = -1;
      chosen = null;
      // An unlocated text selection must never silently redirect its citation to the first photo line.
      resetNavigation(row, stale || id.startsWith("line-"));
      prev.disabled = previous < 0;
      next.disabled = following >= rows.length;
      toText.hidden = true;
      toText.onclick = null;
      summary.textContent = row ? "No photo position for this line." : "";
    }
  }
  restore();
  window.addEventListener("hashchange", restore);
  text.addEventListener("unlinked-selection", restore);

  function describe(row: HTMLElement, signs: number[] | null, label: HTMLElement) {
    const names = [...row.querySelectorAll<HTMLElement>(signs ? ".sign.lit" : ".sign")].map((s) => s.textContent).join(" ");
    summary.textContent = `${row.closest("section")!.ariaLabel!} · ${label.textContent.trim()}${names ? " · " + names : ""}`;
    if (signs?.length === 1) {
      const dot = view.plane.querySelector<SVGElement>(`.dot[data-line="${row.dataset.line!}"][data-i="${signs[0]!}"]`);
      if (dot) summary.append(` · ${dot.dataset.confidence!}% confidence`);
    }
    if (signs && view.plane.querySelector(`.dot.lit[data-line="${row.dataset.line!}"][data-shared]`)) {
      summary.textContent += " (shared estimated position)";
    }
  }

  function focusControl() {
    (strip.disabled ? toText : strip).focus();
  }

  function inspect(row: HTMLElement, signs: number[] | null, source: "mark" | "text" | "controls" | "zoom", hit?: string) {
    const region = regions.get(row);
    if (!region) return;
    current = rows.indexOf(row);
    strip.disabled = faceOnly.has(row);
    previous = current - 1;
    following = current + 1;
    chosen = signs;
    const end = (current === 0 && document.activeElement === prev) ||
      (current === rows.length - 1 && document.activeElement === next);
    if (end) focusControl();
    prev.disabled = current === 0;
    next.disabled = current === rows.length - 1;
    const label = row.querySelector<HTMLElement>("[data-line-label]")!;
    const word = signs && row.querySelector<HTMLElement>(`.sign[data-i="${signs[0]!}"]`)?.closest<HTMLElement>(".tok");
    const target = word ?? label;
    select(Number(row.dataset.line), signs, hit);
    describe(row, signs, label);
    if (faceOnly.has(row)) {
      summary.textContent = `Showing the full ${row.dataset.surface!}.`;
      view.full();
    } else {
      if (areas.has(Number(row.dataset.line))) summary.prepend("Approximate area · ");
      view.select(region, source === "zoom");
    }
    toText.hidden = false;
    function showText() {
      target.focus({ preventScroll: true });
      select(Number(row.dataset.line), signs, hit);
    }
    toText.onclick = () => {
      showText();
      // A short label may already be visible while its reading is clipped.
      const destination = row.offsetHeight > window.innerHeight * 0.8 ? target : row;
      destination.scrollIntoView({ block: "center" });
    };
    if (source === "mark") {
      showText();
      target.scrollIntoView({ block: "nearest" });
    } else if (source === "text" && window.innerWidth < 1024) {
      fig.querySelector<HTMLElement>(".stage")!.focus({ preventScroll: true });
      fig.scrollIntoView({ block: "start" });
    }
  }

  // Click coordinates may be rounded to whole pixels. Keep the matching
  // release point, but let the browser decide whether the gesture was a click.
  let release: PointerEvent | null = null;
  view.plane.addEventListener("pointerdown", () => { release = null; });
  view.plane.addEventListener("pointerup", (event) => { release = event; });
  view.plane.addEventListener("click", (event) => {
    const up = release;
    release = null;
    const samePointer = up && event instanceof PointerEvent && event.pointerId === up.pointerId &&
      event.target === up.target && Math.abs(event.clientX - up.clientX) < 1 && Math.abs(event.clientY - up.clientY) < 1;
    const mark = photoMark(samePointer ? up : event);
    if (!mark) return;
    const row = document.getElementById(`line-${mark.dataset.line!}`)!;
    inspect(row, markSigns(mark), "mark");
  });
  function activate(target: Element) {
    const row = target.closest<HTMLElement>(".line[data-linked], .line[data-navigate]");
    if (!row) return;
    const sign = target.closest<HTMLElement>(".sign");
    const tok = target.closest<HTMLElement>(".tok");
    if (tok) inspect(row, sign ? [Number(sign.dataset.i)] : tok.dataset.signs!.split(",").map(Number), "text");
    else if (target.closest("[data-line-label]")) inspect(row, null, "text");
  }
  text.addEventListener("click", (e) => {
    if (window.getSelection()?.isCollapsed) activate(e.target as Element);
  });
  function cycle(tok: HTMLElement, step: number) {
    const row = tok.closest<HTMLElement>(".line")!;
    const signs = tok.dataset.signs!.split(",").map(Number);
    const at = rows[current] === row && chosen?.length === 1 ? signs.indexOf(chosen[0]!) : -1;
    const index = at < 0 ? (step > 0 ? 0 : signs.length - 1) : (at + step + signs.length) % signs.length;
    inspect(row, [signs[index]!], "controls");
  }
  text.addEventListener("keydown", (e) => {
    const target = e.target as HTMLElement;
    if (target.matches(".line[data-linked] .tok, .line[data-navigate] .tok")) {
      if (target.closest("[data-linked]") && e.shiftKey && ["ArrowRight", "ArrowLeft"].includes(e.key)) {
        e.preventDefault();
        cycle(target, e.key === "ArrowRight" ? 1 : -1);
      } else if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        activate(target);
      }
      return;
    }
    if (target.matches("[data-line-label]") && (e.key === "ArrowDown" || e.key === "ArrowUp")) {
      e.preventDefault();
      const labels = [...text.querySelectorAll<HTMLButtonElement>("[data-line-label]:enabled")];
      const next = labels[labels.indexOf(target as HTMLButtonElement) + (e.key === "ArrowDown" ? 1 : -1)];
      next?.focus();
      if (next) activate(next);
    }
  });
}

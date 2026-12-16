// Lighting a line's signs at once in the text and on the photo: what the tablet view and the photo overlay share.

import { citeLine } from "./copy";

const textLine = (line: number) => document.querySelector<HTMLElement>(`.line[data-line="${line}"]`);

let selected: { line: number; signs: number[] | null } | undefined;

export function select(line: number, signs: number[] | null): void {
  document.querySelector(".line[data-selected]")?.removeAttribute("data-selected");
  selected = { line, signs };
  citeLine(String(line));
  textLine(line)?.setAttribute("data-selected", "");
  light(line, signs);
}

export function clear(): void {
  if (selected) light(selected.line, selected.signs);
  else reset();
}

function reset(): void {
  document.querySelectorAll(".lit, .lit-line").forEach((el) => el.classList.remove("lit", "lit-line"));
  document.querySelectorAll(".overlay.focused").forEach((el) => el.classList.remove("focused"));
}

/** Lights the signs SIGNS (indices) of LINE, or the whole line when SIGNS is null. */
export function light(line: number, signs: number[] | null): void {
  reset();
  const row = textLine(line);
  const all = signs === null;
  if (all) row?.classList.add("lit-line");
  const want = new Set(signs ?? []);
  row?.querySelectorAll<HTMLElement>(".tok").forEach((tok) => {
    const mine = (tok.dataset.signs ?? "").split(",").map(Number);
    if (!all && mine.some((i) => want.has(i))) {
      tok.classList.add("lit");
      tok.querySelectorAll<HTMLElement>(".sign").forEach((s) => {
        if (want.has(Number(s.dataset.i))) s.classList.add("lit");
      });
    }
  });
  document.querySelectorAll<SVGElement>(`.dot[data-line="${line}"]`).forEach((dot) => {
    if (all || want.has(Number(dot.dataset.i))) dot.classList.add("lit");
  });
  document.querySelectorAll(`.path[data-line="${line}"]`).forEach((p) => p.classList.add("lit"));
  if (row?.hasAttribute("data-linked")) document.querySelector(".overlay")?.classList.add("focused");
}

// Zooming or scrolling a sign under a stationary pointer also fires pointerover.
// Only intentional pointer movement should override a keyboard selection.
export function onHover(root: Element, show: (e: PointerEvent) => void): void {
  let last: EventTarget | null = null;
  root.addEventListener("pointermove", (e) => {
    if (!(e instanceof PointerEvent)) return;
    if (e.pointerType === "touch" || last === e.target) return;
    last = e.target;
    show(e);
  });
  root.addEventListener("pointerleave", () => {
    last = null;
    clear();
  });
}

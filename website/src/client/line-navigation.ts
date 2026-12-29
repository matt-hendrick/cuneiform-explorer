// The photo toolbar's line controls (previous line, zoom to line, next line) over a page's located lines in reading
// order. Shared by the tablet page and the browser Reader: the page decides what showing a line means.

export interface LineNavigation {
  /** The index of the shown line, or -1. */
  current(): number;
  /** Shows the line at INDEX as the current one. */
  at(index: number): void;
  /** No current line; PREVIOUS and FOLLOWING are the lines the arrows go to (-1 or the line count for none). */
  away(previous: number, following: number, stripDisabled: boolean): void;
}

/** Wires FIG's [data-prev], [data-strip] and [data-next] to GO with a line index; "zoom" comes from the strip button. */
export function lineNavigation(fig: HTMLElement, count: number,
                               go: (index: number, source: "controls" | "zoom") => void): LineNavigation {
  const prev = fig.querySelector<HTMLButtonElement>("[data-prev]")!;
  const next = fig.querySelector<HTMLButtonElement>("[data-next]")!;
  const strip = fig.querySelector<HTMLButtonElement>("[data-strip]")!;
  strip.textContent = "Zoom to line";
  fig.querySelector<HTMLElement>("[data-lines]")!.hidden = false;
  prev.disabled = true;
  let current = -1;
  let previous = -1;
  let following = 0;
  prev.onclick = () => { go(previous, "controls"); };
  next.onclick = () => { go(following, "controls"); };
  strip.onclick = () => { go(Math.max(0, current), "zoom"); };
  return {
    current: () => current,
    at(index) {
      current = index;
      strip.disabled = false;
      previous = index - 1;
      following = index + 1;
      // An arrow that has just become disabled would drop keyboard focus.
      const end = (index === 0 && document.activeElement === prev) ||
        (index === count - 1 && document.activeElement === next);
      if (end) strip.focus();
      prev.disabled = index === 0;
      next.disabled = index === count - 1;
    },
    away(before, after, stripDisabled) {
      current = -1;
      strip.disabled = stripDisabled;
      previous = before;
      following = after;
      prev.disabled = previous < 0;
      next.disabled = following >= count;
    },
  };
}

// The tablet page's link between its text and the shared photo panel (photo-view.ts, photo-marks.ts,
// line-navigation.ts): passage citations, deep links and the "Go to line" return are this page's own.
import { linkedOccurrence, select } from "./highlight";
import type { photoView, Region } from "./photo-view";
import { groupPositions, markSigns, onMarkClick } from "./photo-marks";
import { lineNavigation } from "./line-navigation";
import { lineBounds } from "../lib/line-bounds";

export function linkReading(fig: HTMLElement, view: ReturnType<typeof photoView>, natural: [number, number],
                            areas: Map<number, Region>) {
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
  for (const row of text.querySelectorAll<HTMLElement>(".line[data-surface]")) {
    if (regions.has(row)) continue;
    const area = areas.get(Number(row.dataset.line));
    if (!area) continue;
    regions.set(row, area);
    row.dataset.navigate = "";
    const label = row.querySelector<HTMLButtonElement>("[data-line-label]")!;
    label.disabled = false;
    label.ariaLabel = `Show approximate area for ${label.textContent.trim()}`;
  }
  if (!regions.size) return;
  fig.dataset.linked = "";

  const rows = [...text.querySelectorAll<HTMLElement>(".line")].filter(row => regions.has(row));
  let chosen: number[] | null = null;
  const nav = lineNavigation(fig, rows.length, (index, source) => {
    const row = rows[index]!;
    if (source === "controls") {
      inspect(row, null, "controls");
      return;
    }
    const occurrence = linkedOccurrence();
    const hit = occurrence?.line === Number(row.dataset.line) ? occurrence.hit : undefined;
    inspect(row, chosen, "zoom", hit);
  });

  function resetNavigation(row: HTMLElement | null, requested: boolean) {
    if (row) {
      const after = rows.findIndex((r) => Number(r.dataset.line) > Number(row.dataset.line));
      const following = after < 0 ? rows.length : after;
      nav.away(following - 1, following, requested);
    } else {
      // For an invalid link there is no safe starting line in either direction.
      nav.away(-1, requested ? rows.length : 0, requested);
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
      if (nav.current() !== -1) view.full();
      chosen = null;
      // An unlocated text selection must never silently redirect its citation to the first photo line.
      resetNavigation(row, stale || id.startsWith("line-"));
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

  function inspect(row: HTMLElement, signs: number[] | null, source: "mark" | "text" | "controls" | "zoom", hit?: string) {
    const region = regions.get(row);
    if (!region) return;
    chosen = signs;
    nav.at(rows.indexOf(row));
    const label = row.querySelector<HTMLElement>("[data-line-label]")!;
    const word = signs && row.querySelector<HTMLElement>(`.sign[data-i="${signs[0]!}"]`)?.closest<HTMLElement>(".tok");
    const target = word ?? label;
    select(Number(row.dataset.line), signs, hit);
    describe(row, signs, label);
    if (areas.has(Number(row.dataset.line))) summary.prepend("Approximate area · ");
    view.select(region, source === "zoom");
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
      // Pinch zoom can leave the requested token horizontally clipped within the row.
      target.scrollIntoView({ block: "nearest", inline: "nearest" });
    };
    if (source === "mark") {
      showText();
      target.scrollIntoView({ block: "nearest" });
    } else if (source === "text" && window.innerWidth < 1024) {
      fig.querySelector<HTMLElement>(".stage")!.focus({ preventScroll: true });
      fig.scrollIntoView({ block: "start" });
    }
  }

  onMarkClick(view.plane, (mark) => {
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
    const at = rows[nav.current()] === row && chosen?.length === 1 ? signs.indexOf(chosen[0]!) : -1;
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

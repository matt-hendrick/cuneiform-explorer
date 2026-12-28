// Lighting a line's signs at once in the text and on the photo: what the tablet view and the photo overlay share.

import { comparisonPath } from "../lib/passage-link";
import { isWholeLine, occurrenceKey, resolveOccurrence, wholeLineKey } from "../lib/occurrence";

const textLine = (line: number) => document.querySelector<HTMLElement>(`.line[data-line="${line}"]`);

let selected: { line: number; signs: number[] | null; hit: string | undefined } | undefined;

export function select(line: number, signs: number[] | null, hit?: string): void {
  document.querySelector(".line[data-selected]")?.removeAttribute("data-selected");
  hit ??= selectionKey(line, signs);
  selected = { line, signs, hit };
  citeLine(String(line), hit);
  textLine(line)?.setAttribute("data-selected", "");
  light(line, signs);
}

// A passage link encodes a single contiguous range. Never imply that
// intervening signs were selected when marks share a nonadjacent point.
function selectionKey(line: number, signs: number[] | null) {
  if (!signs?.length || !signs.every((s, i) => s === signs[0]! + i)) return undefined;
  const link = document.querySelector<HTMLAnchorElement>("[data-cite-passage]");
  const key = textLine(line)?.dataset.lineKey;
  if (!link || !key) return undefined;
  const params = new URL(link.dataset.initial!).searchParams;
  return occurrenceKey({ release: params.get("release")!, source: params.get("source")! },
    params.get("tablet")!, key, { line, start: signs[0]!, length: signs.length });
}

export function clear(): void {
  if (selected) light(selected.line, selected.signs);
  else reset();
}

function reset(): void {
  document.querySelectorAll(".lit, .lit-line").forEach((el) => { el.classList.remove("lit", "lit-line"); });
  document.querySelectorAll(".overlay.focused").forEach((el) => { el.classList.remove("focused"); });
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
  document.querySelectorAll(`.path[data-line="${line}"]`).forEach((p) => { p.classList.add("lit"); });
  if (row?.hasAttribute("data-linked")) document.querySelector(".overlay")?.classList.add("focused");
}

// Zooming or scrolling a sign under a stationary pointer also fires pointerover.
// Only intentional pointer movement should override a keyboard selection.
export function onHover<T extends Element | null>(root: Element, resolve: (e: PointerEvent) => T, show: (target: T) => void): void {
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
    clear();
  });
}

export function linkedOccurrence() {
  return selected;
}

export function initPassageSelection(enterAt: (row: HTMLElement) => void) {
  const cite = document.querySelector<HTMLAnchorElement>("[data-cite-passage]");
  if (!cite) return;
  const initial = cite.href;
  cite.dataset.initial = initial;
  // Native link actions (copy address, open in new tab) use href without firing click.
  // Moving to another fragment within the tablet keeps the original query.
  // A hit already verified here belongs only to its original line.
  const followFragment = () => {
    selected = undefined;
    document.querySelector(".line[data-selected]")?.removeAttribute("data-selected");
    reset();
    const line = /^#line-(\d+)$/.exec(location.hash)?.[1];
    const row = line && document.getElementById(`line-${line}`);
    if (row) {
      const meta = new URL(initial).searchParams;
      const identity = { release: meta.get("release")!, source: meta.get("source")! };
      const params = new URLSearchParams(location.search);
      const tablet = meta.get("tablet")!;
      const signature = row.dataset.lineKey!;
      if (isWholeLine(params, identity, tablet, Number(line), signature)) {
        cite.dataset.verifiedQuery = location.search;
      }
      const hit = resolveOccurrence(params, identity, tablet, Number(line), signature, Number(row.dataset.count));
      if (hit) {
        cite.dataset.verifiedQuery = location.search;
        select(Number(line), hit.signs, hit.key);
        enterAt(row);
        return;
      }
    }
    if (location.search !== cite.dataset.verifiedQuery && new URLSearchParams(location.search).has("hit")) {
      // A new release may assign the same line number to the opposite side.
      cite.removeAttribute("href");
      document.querySelector("[data-compare-passage]")?.removeAttribute("href");
      document.querySelector("[data-current-cite]")?.removeAttribute("href");
      document.querySelector("[data-reading-place]")?.setAttribute("hidden", "");
      const warning = document.querySelector<HTMLElement>("[data-stale-hit]")!;
      warning.hidden = false;
      warning.scrollIntoView({ block: "nearest" });
      return;
    }
    // Preserve invalid line IDs so the passage resolver reports them instead of citing the first line.
    if (row) enterAt(row);
    if (line !== undefined) citeLine(line);
    else citeLine(new URL(initial).searchParams.get("from")!);
  };
  followFragment();
  passageReturn(initial);
  window.addEventListener("hashchange", followFragment);
}

function citeLine(line: string, hit?: string): void {
  const cite = document.querySelector<HTMLAnchorElement>("[data-cite-passage]");
  if (!cite) return;
  const url = new URL(cite.dataset.initial!);
  const warning = document.querySelector<HTMLElement>("[data-stale-hit]");
  if (warning && !warning.hidden) {
    warning.hidden = true;
    const current = new URL(location.href);
    if (hit) current.searchParams.set("hit", hit);
    else current.searchParams.delete("hit");
    current.hash = `line-${line}`;
    history.replaceState(history.state, "", current);
    cite.dataset.verifiedQuery = current.search;
  }
  url.searchParams.set("from", line);
  url.searchParams.set("to", line);
  if (hit) url.searchParams.set("hit", hit);
  else url.searchParams.delete("hit");
  cite.href = url.href;
  mobilePassage(line, url.href);
  const compare = document.querySelector<HTMLAnchorElement>("[data-compare-passage]");
  if (compare) compare.href = comparisonPath(url.searchParams);
}

// Save on departure so Back restores the cited selection through the normal deep-link checks.
function passageReturn(initial: string) {
  function save(e: MouseEvent) {
    if (e.defaultPrevented || e.button || e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return;
    const url = new URL(location.href);
    if (selected) {
      const params = new URL(initial).searchParams;
      const identity = { release: params.get("release")!, source: params.get("source")! };
      const key = selected.hit ?? wholeLineKey(identity, params.get("tablet")!,
        selected.line, textLine(selected.line)!.dataset.lineKey!);
      url.searchParams.set("hit", key);
      url.hash = `line-${selected.line}`;
    }
    if (!/^#line-\d+$/.test(url.hash)) return;
    // A non-contiguous selection cannot be represented by one URL span.
    const signs = selected?.hit ? undefined : selected?.signs;
    const photo = (e.currentTarget as HTMLAnchorElement).hasAttribute("data-photo-source");
    history.replaceState({ ...history.state, passageReturn: { initial, url: url.href, signs, photo } }, "", url);
  }
  const links = "[data-photo-source]:not([target=_blank]), [data-cite-passage], [data-current-cite], [data-compare-passage]";
  for (const a of document.querySelectorAll<HTMLAnchorElement>(links)) a.addEventListener("click", save);
  interface Saved { initial: string; url: string; signs?: unknown; photo: boolean }
  const saved = (history.state as { passageReturn?: Saved } | null)?.passageReturn;
  if (saved?.initial !== initial || saved.url !== location.href) return;
  const row = document.getElementById(location.hash.slice(1));
  const back = document.querySelector<HTMLButtonElement>("[data-return-line]");
  if (!back || !row || document.querySelector<HTMLElement>("[data-reading-place]")?.hidden !== false) return;
  const signs = saved.signs;
  const count = Number(row.dataset.count);
  if (signs === null || (Array.isArray(signs) && signs.length && signs.every((i) => Number.isInteger(i) && i >= 0 && i < count))) {
    select(Number(row.dataset.line), signs);
  }
  back.hidden = !saved.photo;
}

// Keep the cited line in reach even if the photo is unavailable or has no registered overlay.
function mobilePassage(line: string, href: string): void {
  const place = document.querySelector<HTMLElement>("[data-reading-place]");
  const back = document.querySelector<HTMLButtonElement>("[data-return-line]");
  if (!place || !back) return;
  const row = textLine(Number(line));
  place.hidden = !row || (!selected && location.hash !== `#line-${line}`);
  if (!row || place.hidden || row.matches("[data-linked], [data-navigate]")) back.hidden = true;
  if (!row || place.hidden) return;
  const label = row.querySelector<HTMLElement>("[data-line-label]")!.textContent.trim();
  place.querySelector<HTMLElement>("[data-current-line]")!.textContent = label;
  const returnLabel = place.querySelector<HTMLButtonElement>("[data-return-label]")!;
  // The visible label comes first in the name.
  returnLabel.setAttribute("aria-label", `${label}, return to selected line`);
  place.querySelector<HTMLAnchorElement>("[data-current-cite]")!.href = href;
  const show = place.querySelector<HTMLButtonElement>("button[data-show-source]");
  if (show) show.onclick = () => {
    const photo = document.querySelector<HTMLElement>("[data-photo]")!;
    // Registered lines with an active strip already have a Go to line control.
    back.hidden = photo.querySelector<HTMLButtonElement>("[data-to-text]")?.hidden === false;
    photo.tabIndex = -1;
    photo.focus({ preventScroll: true });
    photo.scrollIntoView({ block: "start" });
  };
  // The bar's line label is the same return, reachable after a mode change moves the text.
  back.onclick = returnLabel.onclick = () => {
    const token = row.querySelector<HTMLElement>(".sign.lit")?.closest<HTMLElement>(".tok");
    row.tabIndex = -1;
    (token ?? row).focus({ preventScroll: true });
    clear();
    row.scrollIntoView({ block: "center" });
  };
}

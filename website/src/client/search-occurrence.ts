import { lineKey, occurrenceKey, tabletPath } from "../lib/occurrence";
import type { Hit } from "../lib/search/engine";
import { HIT_PREVIEW, type DraftLine } from "../lib/search/data";
import { confidenceClass } from "../lib/confidence";
import { reading, signName } from "../lib/translit";
import { lineReference, signReference } from "../lib/passage-link";
import type { pairEligibility } from "../lib/search/pair";
import { element, link } from "./photo-controls";

/** Keep the first three occurrence links, then fill unused line slots in search order. */
export function previewGroups(hits: Hit[], drafted: boolean): Hit[][] {
  if (!drafted) return hits.slice(0, HIT_PREVIEW).map((hit) => [hit]);
  const lines = new Map<number, Hit[]>();
  for (const [i, hit] of hits.entries()) {
    if (lines.size === HIT_PREVIEW) break;
    const group = lines.get(hit.line);
    if (!group) lines.set(hit.line, [hit]);
    else if (i < HIT_PREVIEW) group.push(hit);
  }
  return [...lines.values()];
}

/** Count full matching lines, including hits folded out of the preview. */
export function draftSummary(tid: number, hits: Hit[], drafts: ReadonlyMap<string, DraftLine>): string {
  if (hits.length === 1) return "Match details";
  const lines = new Set(hits.map((hit) => hit.line));
  const count = `All ${hits.length} matches`;
  const span = lines.size === hits.length ? "" : ` on ${lines.size} ${lines.size === 1 ? "line" : "lines"}`;
  const low = [...lines].every((line) => {
    const d = drafts.get(`${tid}:${line}`);
    return d?.included === false && d.p != null;
  });
  return count + span + (low ? " · all on low-confidence lines" : "");
}

export function signsView({ signs, p, doubtful }: DraftLine, hits: Hit[]) {
  const box = document.createElement("span");
  box.className = "inline-flex max-w-full flex-wrap gap-1";
  // Long runs can otherwise fill a phone screen. Keep context around each visible match.
  let omitted = false;
  signs.forEach((name, i) => {
    if (signs.length > 36 && !hits.some(({ start, length }) => i >= start - 3 && i < start + length + 3)) {
      if (!omitted) box.append("…");
      omitted = true;
      return;
    }
    omitted = false;
    const sign = document.createElement("span");
    const cls = p ? confidenceClass(p[i]!).key : "";
    const selected = hits.some(({ start, length }) => i >= start && i < start + length);
    sign.className = `sign ${cls}${selected ? " hit" : ""}`;
    sign.textContent = signName(name);
    if (doubtful?.includes(i)) {
      const mark = element("span", "?", "select-none");
      mark.setAttribute("aria-hidden", "true");
      sign.append(mark, element("span", " uncertain", "sr-only select-none"));
    }
    box.append(sign);
  });
  return box;
}

export function searchOccurrence(id: string, signs: string[], hit: Hit) {
  if (!Number.isSafeInteger(hit.start) || !Number.isSafeInteger(hit.length) ||
      hit.start < 0 || hit.length < 1 || hit.start + hit.length > signs.length) {
    throw new Error("Invalid search span");
  }
  const { release, source } = document.querySelector<HTMLElement>("[data-export]")!.dataset;
  return tabletPath(id, hit.line, occurrenceKey({ release: release!, source: source! }, id, lineKey(signs), hit));
}

// A result line's comparison slot: its occurrence key (when it can be compared) and label.
// src/client/search-pair.ts fills it from the URL.
function pairSlot(href: string, label: string, eligible: boolean) {
  const slot = Object.assign(document.createElement("span"), { className: "pair-slot block text-xs" });
  if (eligible) slot.dataset.pairKey = new URL(href, location.origin).searchParams.get("hit")!;
  slot.dataset.label = label;
  return slot;
}

// One line of context, with a separate link and comparison control for each previewed position.
export function draftPreview(id: string, d: DraftLine, hits: Hit[], eligible: ReturnType<typeof pairEligibility>) {
  const label = lineReference(d);
  const view = signsView(d, hits);
  const note = d.included ? "" : "Low line confidence";
  if (note) view.append(element("strong", note, "ml-1 self-center text-xs text-muted"));
  const multi = hits.length > 1;
  const gutter = element("span", multi ? label : "", "mono w-20 shrink-0 text-xs leading-6");
  const body = element("div", "", "min-w-0");
  const words = hits[0]!.words;
  if (words) body.append(element("span", words.map(reading).join(" "), "block font-semibold wrap-anywhere"));
  body.append(view);
  const links = element("div", "", "flex flex-wrap gap-x-3 text-xs");
  for (const hit of hits) {
    const href = searchOccurrence(id, d.signs, hit);
    const position = signReference({ start: hit.start, end: hit.start + hit.length });
    const reference = `${label}, ${position}`;
    const anchor = link(multi ? position : label, href);
    const uncertain = d.doubtful?.some((i) => i >= hit.start && i < hit.start + hit.length);
    anchor.ariaLabel = [reference, uncertain && "uncertain reading", note].filter(Boolean).join(", ");
    anchor.className = "inline-block min-h-6 leading-6";
    const target = multi ? element("span") : body;
    if (multi) links.append(target);
    (multi ? target : gutter).append(anchor);
    if (eligible !== "ineligible") target.append(pairSlot(href, `${id} ${reference}`, eligible === "eligible"));
  }
  if (multi) body.append(links);
  const item = element("li", "", "flex items-start gap-3");
  item.append(gutter, body);
  return item;
}

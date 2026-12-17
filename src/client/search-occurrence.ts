import { lineKey, occurrenceKey, tabletPath } from "../lib/occurrence";
import type { Hit } from "../lib/search/engine";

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
export function pairSlot(href: string, label: string, eligible: boolean) {
  const slot = Object.assign(document.createElement("span"), { className: "pair-slot block text-xs" });
  if (eligible) slot.dataset.pairKey = new URL(href, location.origin).searchParams.get("hit")!;
  slot.dataset.label = label;
  return slot;
}

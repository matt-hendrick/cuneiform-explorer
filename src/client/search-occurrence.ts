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

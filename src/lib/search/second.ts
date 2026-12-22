// Joins the second-spelling family's hits to a search's first-spelling hits (engine.ts). The families are searched
// apart, so no hit mixes spellings; a hit both found stays once, as the first spelling found it. Several sequences
// must all stand in one family: a text with one sequence only in the first spelling and another only in the second
// is not found.
import type { Catalog } from "./data";
import type { Hit, Source } from "./engine";

/** A hit's identity across families. */
export const hitKey = (tid: number, h: Pick<Hit, "line" | "start" | "length">): string => `${tid}:${h.line}:${h.start}:${h.length}`;

/** Adds SECOND's hits to HITS, marked, after each text's first-spelling hits. Returns how many were added. */
function addSecond(hits: Map<number, Hit[]>, second: Map<number, Hit[]>): number {
  let added = 0;
  for (const [tid, hs] of second) {
    const own = hits.get(tid) ?? [];
    const seen = new Set(own.map((h) => hitKey(tid, h)));
    const fresh = hs.filter((h) => !seen.has(hitKey(tid, h))).map((h): Hit => ({ ...h, second: true }));
    if (!fresh.length) continue;
    hits.set(tid, [...own, ...fresh]);
    added += fresh.length;
  }
  return added;
}

const secondNote = (n: number) =>
  `${n === 1 ? "One match in a text record was" : `${n} matches in text records were`} found only under a second ` +
  "spelling of sign names, the one the photo readings of that period use.";

/** When WANTED (the release has the family and text records are searched), adds the second-spelling family's hits
 * (SEARCH) to HITS and notes how many only it found; otherwise reads nothing. */
export async function withSecond(wanted: boolean, hits: Map<number, Hit[]>, notes: string[],
  search: () => Promise<{ hits: Map<number, Hit[]> }>) {
  if (!wanted) return;
  const added = addSecond(hits, (await search()).hits);
  if (added) notes.push(secondNote(added));
}

/** Whether SOURCE has the family and a PERIOD filter (a catalogue label, or a release period grouping labels) can
 * reach one of its texts, which carry the catalogue periods SOURCE.altPeriods (no filter or no list: it can). */
export function secondCovers(cat: Catalog, period: string | undefined, source: Pick<Source, "altShard" | "altPeriods">): boolean {
  if (!source.altShard) return false;
  const labels = source.altPeriods;
  if (period === undefined || labels === undefined) return true;
  const index = cat.facets.period.indexOf(period);
  return [...labels].some((l) => l === period || cat.periodParents?.[cat.facets.period.indexOf(l)] === index);
}

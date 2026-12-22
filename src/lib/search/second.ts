// Joins the second-spelling family's hits to a search's first-spelling hits (engine.ts). The families are searched
// apart, so no hit mixes spellings; a hit both found stays once, as the first spelling found it.
import type { Hit } from "./engine";

/** Adds SECOND's hits to HITS, marked, after each text's first-spelling hits. Returns how many were added. */
function addSecond(hits: Map<number, Hit[]>, second: Map<number, Hit[]>): number {
  let added = 0;
  for (const [tid, hs] of second) {
    const own = hits.get(tid) ?? [];
    const seen = new Set(own.map((h) => `${h.line}:${h.start}:${h.length}`));
    const fresh = hs.filter((h) => !seen.has(`${h.line}:${h.start}:${h.length}`)).map((h): Hit => ({ ...h, second: true }));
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

// Joins the second spelling's hits to a search's first-spelling hits (engine.ts). The families are searched apart, so
// no hit mixes spellings; a hit both found stays once, as the first spelling found it. A text's second spelling is its
// family lines plus the lines the release aligned as reading the same in both (same-lines.json), so several
// sequences found in a text may stand on either; a line of other slots, or a text the release could not align, is
// read in the first spelling only. A hit is marked second only when its own sequence is not in the first spelling
// there; a match of several sequences that holds only under the second spelling is noted apart.
import { KIND, type Catalog } from "./data";
import type { Hit, Result, Source } from "./engine";
import type { Sequence } from "./query";

export interface Place {
  tid: number;
  line: number;
  start: number;
  posting: number;
}

export const placeKey = (p: Pick<Place, "tid" | "line" | "start">): string => `${p.tid}:${p.line}:${p.start}`;

/** A second pass: per sequence its first-spelling candidates, and the hits the first pass kept (hitKey). */
export interface SecondPass { first: Place[][]; known: ReadonlySet<string> }

/** A hit's identity across families. */
export const hitKey = (tid: number, h: Pick<Hit, "line" | "start" | "length">): string => `${tid}:${h.line}:${h.start}:${h.length}`;

/** Adds PER sequence's first-spelling places (FIRST) on lines that read the same in both spellings (SAME) to PER,
 * the second pass's places, in the texts KEEP keeps where some sequence stands in the family (a text without one is
 * the first pass's to find) and every sequence has a place in either spelling (any other the join drops). */
export async function joinSame(per: Place[][], first: Place[][], keep: (tid: number) => boolean,
  same: (tid: number) => Promise<readonly number[] | undefined>) {
  const reach = per.map((ps, i) => new Set([...ps, ...first[i]!].map((p) => p.tid)));
  const tids = [...new Set(per.flat().map((p) => p.tid))].filter((tid) => keep(tid) && reach.every((r) => r.has(tid)));
  const lines = new Map(await Promise.all(tids.map(async (tid) => [tid, new Set(await same(tid))] as const)));
  per.forEach((ps, i) => {
    const have = new Set(ps.map(placeKey));
    const add = first[i]!.filter((p) => keep(p.tid) && lines.get(p.tid)?.has(p.line) && !have.has(placeKey(p)));
    per[i] = [...ps, ...add].sort((a, b) => a.tid - b.tid || a.line - b.line || a.start - b.start);
  });
}

/** Adds SECOND's hits to HITS after each text's first-spelling hits; counts those marked second and, when JOINT
 * (several sequences), the texts only the second spelling matched. */
function addSecond(hits: Map<number, Hit[]>, second: Map<number, Hit[]>, joint: boolean) {
  let marked = 0;
  const only = new Set<number>();
  for (const [tid, hs] of second) {
    const own = hits.get(tid);
    const seen = new Set(own?.map((h) => hitKey(tid, h)));
    const fresh = hs.filter((h) => !seen.has(hitKey(tid, h)));
    if (!fresh.length) continue;
    if (!own && joint) only.add(tid);
    hits.set(tid, [...(own ?? []), ...fresh]);
    marked += fresh.filter((h) => h.second).length;
  }
  return { marked, joint: only.size };
}

const secondNote = (n: number) =>
  `${n === 1 ? "One match in a text record" : `${n} matches in text records`} required the alternate sign names used for photo readings.`;

const jointNote = (n: number, unit: "line" | "text") =>
  `${n === 1 ? "One text record matches" : `${n} text records match`} all the sequences ` +
  `${unit === "line" ? "on one line" : "together"} only with alternate sign names.`;

/** When WANTED (the release has the family and text records are searched), adds the second spelling's hits (SEARCH)
 * to HITS and notes how many only it holds, and, for several sequences matched per UNIT, in how many texts only it
 * matches them all; otherwise reads nothing. */
export async function withSecond(wanted: boolean, hits: Map<number, Hit[]>, notes: string[], unit: "line" | "text" | null,
  search: () => Promise<{ hits: Map<number, Hit[]> }>) {
  if (!wanted) return;
  const { marked, joint } = addSecond(hits, (await search()).hits, unit !== null);
  if (marked) notes.push(secondNote(marked));
  if (joint && unit) notes.push(jointNote(joint, unit));
}

// One OCR loop can create dozens of overlapping matches for a repeated sign or word.
// Count distinct passages for ranking only. Preserve every hit for display and export.
function separatePassages(hits: Hit[]) {
  if (hits.length < 2) return hits.length;
  let line = -1, end = 0, count = 0;
  for (const hit of [...hits].sort((a, b) => a.line - b.line || a.start - b.start)) {
    if (hit.line !== line || hit.start >= end) count++;
    end = Math.max(hit.line === line ? end : 0, hit.start + hit.length);
    line = hit.line;
  }
  return count;
}

function repeatedSequence(seqs: Sequence[], hits: Map<number, Hit[]>) {
  if (!seqs.length) {
    const words = hits.values().next().value?.[0]?.words;
    return words && words.length > 1 && words.every(w => w === words[0]);
  }
  const terms = seqs[0]!.terms;
  const first = terms[0];
  return seqs.length === 1 && terms.length > 1 && first?.kind === "sign" &&
    terms.every(t => t.kind === "sign" && t.name === first.name);
}

export function rankingCounts(first: Map<number, number> | undefined, hits: Map<number, Hit[]> | null,
  seqs: Sequence[], isDraft: (tid: number) => boolean) {
  if (!hits || !repeatedSequence(seqs, hits)) return first;
  const counts = new Map(first);
  for (const [tid, matches] of hits) {
    if (isDraft(tid)) counts.set(tid, separatePassages(matches));
  }
  return counts;
}

/** The result order: drafts first, then texts by the hits the first spelling found (FIRST, per tid; every hit when
 * undefined), so the second spelling never moves a text the first found; texts only it found rank among themselves
 * by their hits; then catalogue order. */
export function ranked(cat: Catalog, first: ReadonlyMap<number, number> | undefined) {
  const drafted = (r: Result) => (cat.kind[r.row] === KIND.drafted ? 1 : 0);
  const own = (r: Result) => (first ? first.get(r.tid) ?? 0 : r.hits.length);
  return (a: Result, b: Result) =>
    drafted(b) - drafted(a) || own(b) - own(a) || (own(a) === 0 ? b.hits.length - a.hits.length : 0) || a.row - b.row;
}

/** Whether SOURCE has the family and a PERIOD filter (a catalogue label, or a release period grouping labels) can
 * reach one of its texts, which carry the catalogue periods SOURCE.alt.periods (no filter: it can). */
export function secondCovers(cat: Catalog, period: string | undefined, source: Pick<Source, "alt">): boolean {
  if (!source.alt) return false;
  const labels = source.alt.periods;
  if (period === undefined) return true;
  const index = cat.facets.period.indexOf(period);
  return [...labels].some((l) => l === period || cat.periodParents?.[cat.facets.period.indexOf(l)] === index);
}

/** The hits of PER sequence's places, each occurrence once; in a second PASS, marked second where the sequence is not
 * in the first spelling. */
export function hitsOf(per: Place[][], seqs: Sequence[], pass: SecondPass | undefined) {
  const hits = new Map<number, Hit[]>();
  // Intersect first. Multiple requested sequences can identify the same occurrence.
  const seen = per.length > 1 ? new Map<string, Hit>() : null;
  const firstAt = pass?.first.map((ps) => new Set(ps.map(placeKey)));
  per.forEach((ps, i) => {
    const length = seqs[i]!.terms.length;
    for (const p of ps) {
      const second = !!firstAt && !firstAt[i]!.has(placeKey(p));
      const key = [p.tid, p.line, p.start, length].join(":");
      const twin = seen?.get(key);
      if (twin) {
        if (!second) delete twin.second;          // another sequence holds it in the first spelling: not second
        continue;
      }
      const hit: Hit = { line: p.line, start: p.start, length, ...(second ? { second: true as const } : {}) };
      seen?.set(key, hit);
      const existing = hits.get(p.tid);
      if (existing) existing.push(hit);
      else hits.set(p.tid, [hit]);
    }
  });
  return hits;
}

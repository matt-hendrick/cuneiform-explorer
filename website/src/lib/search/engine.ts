// Runs a search over the release's search files. Pure apart from SOURCE, which fetches files (the browser fetches them
// from the site; the tests read the fixture), so a query reads only the shards and chunks it needs.
//
// Sign sequences: the pair and triple shards give the places where every run of two or more named signs of a
// sequence stands at the right offsets. A named pair with optional surrounding wildcards can be checked
// from the corresponding pair shard and its compact span and confidence data. Broad wildcard searches
// can also use the span when all named signs have been matched. For other queries on drafts,
// check wildcards and confidence floors against the drafted line itself. Edited texts carry no text in the
// release, only their n-gram postings and line metadata. Wildcards must stay within one contiguous
// run of visible signs. A named sign with no named neighbor cannot be checked on an edited text, so such a
// query searches the drafts only, and the outcome says so.
import { idMatches } from "./id-shard";
import { parseSignQuery, parseWordQuery, mentionsCount, runs, type SignKeys, type Sequence, type QueryError } from "./query";
import {
  textUnit, coversEditedSpan, periodNote, draftChunkOf, editedChunkOf, nameChunkOf, wordShardOf, KIND, FACETS,
  type Catalog, type DraftChunk, type DraftLine, type EditedLine, type EditedLinesChunk, type Facet, type FactsIndex, type IdShard, type SameChunk,
  type Names, type NamesChunk, type PairCheck, type WordShard,
} from "./data";
import { repeatLabels } from "../repeat-labels";
import { shardOf, type Shard } from "../release/shards";
import { hitKey, hitsOf, joinSame, placeKey, ranked, rankingCounts, secondCovers, withSecond, type Place, type SecondPass } from "./second";

export interface Source {
  shard(n: 2 | 3, hh: string): Promise<Shard>;
  /** The second-spelling family (signgrams-alt/), when the release has it: its shards, its texts' lines that read the
   * same under both spellings by edited chunk, and the catalogue periods of its texts (a period filter outside them
   * reads none of it). */
  alt?: { shard(n: 2 | 3, hh: string): Promise<Shard>; same(chunk: number): Promise<SameChunk>; periods: ReadonlySet<string> };
  checks(hh: string): Promise<PairCheck[]>;
  drafts(chunk: number): Promise<DraftChunk>;
  editedLines(chunk: number): Promise<EditedLinesChunk>;
  words(shard: string): Promise<WordShard>;
  catalog(): Promise<Catalog>;
  facts(): Promise<FactsIndex>;
  names(chunk: number): Promise<NamesChunk>;
  ids(shard: number): Promise<IdShard>;
}

export type Mode = "signs" | "words" | "ids";

export interface Request {
  mode: Mode;
  text: string;
  /** Sign mode: several sequences must share a line, or only a text. */
  scope: "line" | "text";
  /** Lowest P(right) of every matched drafted sign. */
  floor: number;
  facets: Partial<Record<Facet, string>>;
  /** Which texts: drafts, edited texts, or both. */
  texts: "all" | "drafts" | "editions";
  /** Edited or not: a draft is edited when the catalogue links it to an edition; an edited text always is. */
  edited: "any" | "edited" | "unedited";
  facts: Partial<Record<string, string>>;
}

export interface Hit {
  line: number;
  start: number;
  length: number;
  /** Consecutive matched keys of the word index, in release spelling. */
  words?: string[];
  /** Found only under the second spelling of an edited text: its first spelling does not hold this sequence here. */
  second?: true;
}

export interface Result {
  /** Row of the catalog. */
  row: number;
  tid: number;
  hits: Hit[];
  eblRefs?: string[];
}

export interface Matches { ok: true; results: Result[]; notes: string[]; sources: Request["texts"]; excludedByFloor?: boolean }
export type Outcome = Matches | QueryError;


class Loader {
  private readonly cache = new Map<string, Promise<unknown>>();
  constructor(readonly source: Source, readonly projectStarts?: Catalog["projectStarts"]) {}
  private memo<T>(key: string, load: () => Promise<T>): Promise<T> {
    if (!this.cache.has(key)) this.cache.set(key, load());
    return this.cache.get(key) as Promise<T>;
  }
  shard = (n: 2 | 3, hh: string) => this.memo(`s${n}/${hh}`, () => this.source.shard(n, hh));
  altShard = (n: 2 | 3, hh: string) => this.memo(`a${n}/${hh}`, () => this.source.alt!.shard(n, hh));
  checks = (hh: string) => this.memo(`c${hh}`, () => this.source.checks(hh));
  drafts = (c: number) => this.memo(`d${c}`, () => this.source.drafts(c));
  edited = (c: number) => this.memo(`e${c}`, () => this.source.editedLines(c));
  sameLines = async (tid: number) => (await this.memo(`m${editedChunkOf(tid)}`, () => this.source.alt!.same(editedChunkOf(tid))))[String(tid)];
  words = (s: string) => this.memo(`w${s}`, () => this.source.words(s));
  async draftLine(tid: number, line: number): Promise<DraftLine | undefined> {
    return (await this.drafts(draftChunkOf(tid)))[String(tid)]?.lines.find((l) => l.line === line);
  }
  async editedLine(tid: number, line: number): Promise<EditedLine | undefined> {
    return (await this.edited(editedChunkOf(tid)))[String(tid)]?.[line];
  }
}

/** The places where every run of two or more named signs of SEQ lines up, all in one family (no mixed spellings). */
async function candidates(seq: Sequence, load: Loader, second: boolean): Promise<Place[]> {
  let places: Map<string, Place> | null = null;
  for (const run of runs(seq.terms).filter((r) => r.names.length >= 2)) {
    const n = run.names.length === 2 ? 2 : 3;
    // Each posting fixes the line and absolute position. Cover every sign once,
    // overlapping the last gram only when needed to fit the end of the run.
    const last = run.names.length - n;
    const offsets = Array.from({ length: Math.ceil(last / n) + 1 }, (_, i) => Math.min(i * n, last));
    for (const k of offsets) {
      const gram = run.names.slice(k, k + n).join(" ");
      const hh = await shardOf(gram);
      const shard = await (second ? load.altShard(n, hh) : load.shard(n, hh));
      const found = new Map<string, Place>();
      for (const [index, p] of shard.postings(gram).entries()) {
        const place = { tid: p.tid, line: p.line, start: p.pos - run.offset - k, posting: shard.head.grams[gram]![0] + index };
        if (place.start >= 0 && (places === null || places.has(placeKey(place)))) found.set(placeKey(place), place);
      }
      places = found;
      if (places.size === 0) return [];
    }
  }
  return [...(places ?? new Map<string, Place>()).values()];
}

function draftMatches(seq: Sequence, line: DraftLine, start: number, floor: number): boolean {
  if (start + seq.terms.length > line.signs.length || (floor > 0 && line.p === null)) return false;
  return seq.terms.every((t, i) => t.kind === "any" || (line.signs[start + i] === t.name && (floor === 0 || (line.p !== null && line.p[start + i]! >= floor))));
}

async function editedKeeps(length: number, place: Place, load: Loader): Promise<boolean> {
  const line = await load.editedLine(place.tid, place.line);
  if (!line) throw new Error(`Missing edited line at ${place.tid}:${place.line}`);
  return coversEditedSpan(line, place.start, length);
}

// Check contiguous ranges concurrently so each worker can reuse a chunk.
// Concatenating in range order preserves every occurrence, even across chunk boundaries.
async function checked<T>(items: T[], matches: (item: T) => Promise<boolean>): Promise<T[]> {
  const width = Math.ceil(items.length / 6);
  const ranges: Promise<T[]>[] = [];
  async function checkRange(start: number) {
    const kept: T[] = [];
    for (const item of items.slice(start, start + width)) if (await matches(item)) kept.push(item);
    return kept;
  }
  for (let i = 0; i < items.length; i += width) ranges.push(checkRange(i));
  return (await Promise.all(ranges)).flat();
}

// For sparse queries, reading a few line chunks costs less than fetching another
// pair shard and its checks. At 32 chunks the six readers need at least six
// rounds of requests. A pair and its checks take two rounds.
function manyChunks(places: Place[], isDraft: (tid: number) => boolean): boolean {
  const chunks = new Set<string>();
  for (const { tid } of places) {
    chunks.add(isDraft(tid) ? `d${draftChunkOf(tid)}` : `e${editedChunkOf(tid)}`);
    if (chunks.size >= 32) return true;
  }
  return false;
}

// A triple's posting number cannot index the pair checks. Align by tablet,
// line and position, keeping the order of the surviving candidates.
async function alignPair(places: Place[], load: Loader, hh: string, gram: string, offset: number) {
  const shard = await load.shard(2, hh);
  const pending = new Map(places.map((p) => [placeKey(p), p]));
  for (const [i, { tid, line, pos }] of shard.postings(gram).entries()) {
    const key = placeKey({ tid, line, start: pos - offset });
    const p = pending.get(key);
    if (p) {
      p.posting = shard.head.grams[gram]![0] + i;
      pending.delete(key);
    }
  }
  if (pending.size) throw new Error("Missing pair posting for a matched sequence");
}

function pairMatches(check: PairCheck | undefined, p: Place, draft: boolean, before: number, after: number, floor: number) {
  if (Array.isArray(check) && draft) {
    const [length, min] = check;
    if (!Number.isInteger(length) || (min !== null && !(min >= 0 && min <= 1))) {
      throw new Error(`Invalid pair check for ${p.tid}:${p.line}`);
    }
    if (p.start + before + 2 + after > length) return false;
    if (floor === 0) return true;
    return min === null ? "uncalibrated" : min >= floor;
  }
  if (typeof check !== "number" || draft) throw new Error(`Missing pair check for ${p.tid}:${p.line}`);
  return (check >>> 16) >= before && (check & 65535) >= after;
}

/** Whether the pair checks verify PLACES: a single named pair, or many chunks' worth of fully named runs. */
function byPair(singlePair: boolean, named: ReturnType<typeof runs>, places: Place[], floor: number, isDraft: (tid: number) => boolean) {
  return singlePair || (floor === 0 && named.every((run) => run.names.length >= 2) && manyChunks(places, isDraft));
}

/** PASS: search the second spelling (edited texts only, no pair checks: wildcards check line coverage), keeping
 * without a line read the places the first pass found; several sequences in a text may also stand on its lines that
 * read the same in both (joinSame). Returns the first-spelling CANDIDATES too, for that pass. */
async function signHits(seqs: Sequence[], req: Request, load: Loader, keep: (tid: number) => boolean,
  isDraft: (tid: number) => boolean, pass?: SecondPass) {
  const second = pass !== undefined;
  const per: Place[][] = [];
  let unavailable = false;
  for (const seq of seqs) {
    per.push((await candidates(seq, load, second)).filter(({ tid }) => keep(tid)));
  }
  const found = [...per];
  if (pass && req.scope === "text" && seqs.length > 1) await joinSame(per, pass.first, keep, load.sameLines);
  // Intersect postings before fetching lines. Intersect again after verification:
  // a wildcard gap or a low-confidence sign can remove the last match in a unit.
  const unit = (p: Place) => (req.scope === "line" ? `${p.tid}:${p.line}` : textUnit(load.projectStarts, p));
  function intersect() {
    if (per.length === 1) return;
    const shared = per.map((ps) => new Set(ps.map(unit))).reduce((a, b) => new Set([...a].filter((u) => b.has(u))));
    per.forEach((ps, i) => { per[i] = ps.filter((p) => shared.has(unit(p))); });
  }
  intersect();
  for (const [i, seq] of seqs.entries()) {
    const exact = seq.terms.every((t) => t.kind !== "any");
    const places = per[i]!;
    if (!places.length || (exact && (req.floor === 0 || !places.some((p) => isDraft(p.tid))))) continue;
    // One pair checks the visible span of the whole sequence. Its confidence
    // only covers two signs, and an isolated named sign still needs a draft.
    const named = runs(seq.terms);
    const singlePair = named.length === 1 && named[0]!.names.length === 2;
    if (!second && byPair(singlePair, named, places, req.floor, isDraft)) {
      const { names, offset } = named[0]!;
      const gram = names.slice(0, 2).join(" ");
      const hh = await shardOf(gram);
      if (!singlePair) await alignPair(places, load, hh, gram, offset);
      const checks = await load.checks(hh);
      const after = seq.terms.length - offset - 2;
      per[i] = places.filter((p) => {
        const keep = pairMatches(checks[p.posting], p, isDraft(p.tid), offset, after, req.floor);
        if (keep === "uncalibrated") unavailable = true;
        return keep === true;
      });
      continue;
    }
    per[i] = await checked(places, async (place) => {
      const length = seq.terms.length;
      if (!isDraft(place.tid)) return exact || !!pass?.known.has(hitKey(place.tid, { ...place, length })) || editedKeeps(length, place, load);
      const line = await load.draftLine(place.tid, place.line);
      if (!line) throw new Error(`Missing draft line at ${place.tid}:${place.line}`);
      if (req.floor > 0 && line.p === null && draftMatches(seq, line, place.start, 0)) unavailable = true;
      return draftMatches(seq, line, place.start, req.floor);
    });
  }
  intersect();
  return { hits: hitsOf(per, seqs, pass), unavailable, candidates: found };
}

/** The first spelling's hits of SEQS, joined (when SECOND) by the second spelling's (second.ts), and how many hits
 * each text had in the first. */
async function bothSpellings(seqs: Sequence[], req: Request, load: Loader, keep: (tid: number) => boolean,
  isDraft: (tid: number) => boolean, notes: string[], second: boolean) {
  const { hits, candidates, unavailable } = await signHits(seqs, req, load, keep, isDraft);
  const firstCount = new Map([...hits].map(([tid, hs]) => [tid, hs.length]));
  const pass = { first: candidates, known: new Set([...hits].flatMap(([tid, hs]) => hs.map((h) => hitKey(tid, h)))) };
  await withSecond(second, hits, notes, seqs.length > 1 ? req.scope : null,
    () => signHits(seqs, req, load, (tid) => keep(tid) && !isDraft(tid), isDraft, pass));
  return { hits, firstCount, unavailable };
}

async function wordHits(words: string[], req: Request, load: Loader, keep: (tid: number) => boolean, notes: string[]) {
  const places = await Promise.all(words.map(async (w) => (await load.words(await wordShardOf(w)))[w] ?? []));
  const at = places.map((ps) => new Map(ps.map((p) => [`${p[0]}:${p[1]}:${p[2]}`, p])));
  const spans: { tid: number; hit: Hit }[] = [];
  for (const [tid, line, word, first] of places[0]!) {
    if (!keep(tid)) continue;
    const span = at.map((m, i) => m.get(`${tid}:${line}:${word + i}`));
    if (span.some((p) => p === undefined)) continue;
    const last = span.at(-1)!;
    spans.push({ tid, hit: { line, words, start: first, length: last[3] + last[4] - first } });
  }
  // Word spans are validated against drafts at build time.
  const kept = req.floor === 0 ? spans : await checked(spans, async ({ tid, hit }) => {
    const line = await load.draftLine(tid, hit.line);
    return line?.p?.slice(hit.start, hit.start + hit.length).every((p) => p >= req.floor) ?? false;
  });
  const hits = new Map<number, Hit[]>();
  for (const { tid, hit } of kept) hits.set(tid, [...(hits.get(tid) ?? []), hit]);
  // Count components may follow a hyphen, but a trailing index such as the 3 in sila3 is not a count.
  if (hits.size && words.some((w) => /(?:^|[-.])(?:\d|n\()/.test(w))) notes.push(COUNT_NOTE);
  return hits;
}

function rowFilter(cat: Catalog, req: Request, facts: FactsIndex | null): string | ((row: number) => boolean) {
  const facetIdx = FACETS.flatMap((f) => {
    const v = req.facets[f];
    return v === undefined ? [] : [[f, cat.facets[f].indexOf(v)] as const];
  });
  // An unknown value would otherwise match rows with missing metadata (index -1).
  for (const [f, i] of facetIdx) if (i < 0) return `Unavailable ${f}: ${req.facets[f]!}`;
  const factTids = Object.entries(req.facts).flatMap(([kind, value]) =>
    value === undefined ? [] : [new Set(facts?.[kind]?.[value] ?? [])],
  );
  return (r) =>
    (req.texts === "all" || (req.texts === "drafts") === (cat.kind[r] === KIND.drafted)) &&
    (req.edited === "any" || (req.edited === "edited") === (cat.edited[r] === 1)) &&
    facetIdx.every(([f, i]) => cat[f][r] === i || (f === "period" && cat.periodParents?.[cat.period[r]!] === i)) &&
    factTids.every((s) => s.has(cat.tid[r]!));
}

// Resolve coverage once so matching, result counts and exports describe the same sources.
function planSearch(req: Request, keys: SignKeys) {
  const notes: string[] = [];
  const wordQuery = req.mode === "words" && !!req.text.trim();
  const facts = Object.values(req.facts).some((v) => v !== undefined);
  const onlyDrafts = facts || wordQuery || req.edited === "unedited";
  let sources = onlyDrafts ? "drafts" as const : req.texts;
  if (onlyDrafts && req.texts === "editions") {
    return { ok: false as const, error: "These filters require photo readings. Change the filters or choose photo readings." };
  }
  let sequences: Sequence[] = [];
  if (req.mode === "signs" && req.text.trim()) {
    const parsed = parseSignQuery(req.text, keys);
    if (!parsed.ok) return parsed;
    sequences = parsed.value;
    const isolated = sequences.some((s) => runs(s.terms).some((r) => r.names.length === 1));
    if (isolated && sources !== "drafts") {
      const message = "Text records not searched. Their index needs each named sign next to another named sign.";
      if (sources === "editions") return { ok: false as const, error: message + " Change the sequence or choose photo readings." };
      notes.push(message);
      sources = "drafts";
    }
  }
  return { ok: true as const, sources, facts, notes, sequences };
}

function searchRows(cat: Catalog, req: Request, keep: (row: number) => boolean, signOnly?: ReadonlySet<string>,
  ceilings?: ReadonlyMap<string, number>) {
  // Check coverage before looking for matching sequences. An uncalibrated period, or a period whose highest sign
  // confidence is below the minimum, can be out of scope even when no sign pair from that period matches.
  const floorApplies = req.mode !== "ids" && !!req.text.trim() && req.floor > 0 && req.texts !== "editions";
  const checkFloor = floorApplies && ((req.mode === "signs" && !!signOnly?.size) || !!ceilings?.size);
  const excluded = new Set<string>();
  const capped = new Map<string, number>();
  const rowOf = new Map<number, number>();
  cat.tid.forEach((tid, row) => {
    rowOf.set(tid, row);
    if (checkFloor && cat.kind[row] === KIND.drafted) {
      const period = cat.facets.period[cat.period[row]!];
      if (!period || !keep(row)) return;
      const ceiling = ceilings?.get(period);
      if (req.mode === "signs" && signOnly?.has(period)) excluded.add(period);
      else if (ceiling !== undefined && ceiling < req.floor) capped.set(period, ceiling);
    }
  });
  return { rowOf, excluded, capped };
}

const COUNT_NOTE = "A match can be part of a longer number. Check the whole line in the photo or linked edition.";

function addSignNotes(notes: string[], seqs: Sequence[], excluded: Set<string>, unavailable: boolean, matches: number) {
  if (excluded.size) {
    notes.push(`This minimum excludes all photo readings from ${[...excluded].sort().join(", ")} because they lack calibrated confidence.`);
  } else if (unavailable) {
    notes.push("The confidence filter excluded candidate sequences without calibrated sign probabilities.");
  }
  if (matches && mentionsCount(seqs)) notes.push(COUNT_NOTE);
}

/** A period whose highest sign confidence is below the minimum: none of its photo readings can match. */
function addCeilingNotes(notes: string[], capped: ReadonlyMap<string, number>) {
  for (const [period, ceiling] of [...capped].sort(([a], [b]) => a.localeCompare(b))) {
    notes.push(`This minimum excludes all photo readings from ${period}: no sign there has a confidence above ${pctUp(ceiling)}.`);
  }
}

/** A percentage to one decimal, rounded up so no sign exceeds the stated value. */
const pctUp = (p: number) => `${Math.ceil(p * 1000) / 10}%`;

/** Runs REQ. KEYS resolves sign names. Results: the tablets read here first, then edited texts; within each, most
 * hits first (separate passages for repeated OCR tokens), then catalogue order. */
export async function search(req: Request, keys: SignKeys, source: Source, signOnly?: ReadonlySet<string>,
  ceilings?: ReadonlyMap<string, number>): Promise<Outcome> {
  const cat = await source.catalog();
  const load = new Loader(source, cat.projectStarts);
  const plan = planSearch(req, keys);
  if (!plan.ok) return plan;
  const { sources, notes } = plan;
  const grouping = periodNote(cat, req.facets.period, sources === "drafts");
  if (grouping) notes.push(grouping);
  const facts = plan.facts ? await source.facts() : null;
  const keep = rowFilter(cat, { ...req, texts: sources }, facts);
  if (typeof keep === "string") return { ok: false, error: keep };
  const { rowOf, excluded, capped } = searchRows(cat, req, keep, signOnly, ceilings);
  const keepTid = (tid: number) => keep(rowOf.get(tid)!);
  const isDraft = (tid: number) => cat.kind[rowOf.get(tid)!] === KIND.drafted;
  let references: Map<number, string[]> | undefined;
  let hits: Map<number, Hit[]> | null = null;
  let firstCount: Map<number, number> | undefined;
  if (req.mode === "ids") {
    const found = await idMatches(req.text, cat, source);
    if (typeof found === "string") return { ok: false, error: found };
    references = found;
    hits = new Map([...references.keys()].map((tid) => [tid, []]));
  } else if (plan.sequences.length) {
    const found = await bothSpellings(plan.sequences, req, load, keepTid, isDraft, notes,
      sources !== "drafts" && secondCovers(cat, req.facets.period, source));
    ({ hits, firstCount } = found);
    addSignNotes(notes, plan.sequences, excluded, found.unavailable, hits.size);
  } else if (req.mode === "words" && req.text.trim() !== "") {
    const parsed = parseWordQuery(req.text);
    if (!parsed.ok) return parsed;
    hits = await wordHits(parsed.value, req, load, keepTid, notes);
  }
  addCeilingNotes(notes, capped);
  const rows = hits === null ? cat.tid.map((_, r) => r) : [...hits.keys()].map((t) => rowOf.get(t)!);
  const results = rows
    .filter(keep)
    .map((row) => {
      const tid = cat.tid[row]!;
      const eblRefs = references?.get(tid);
      return { row, tid, hits: hits?.get(tid) ?? [], ...(eblRefs?.length ? { eblRefs } : {}) };
    })
    .sort(ranked(cat, rankingCounts(firstCount, hits, plan.sequences, isDraft)));
  return { ok: true, results, notes, sources, excludedByFloor: excluded.size > 0 || capped.size > 0 };
}

// Each result needs at most one chunk per kind. Bound parallel fetches
// even when a page has a hit in a different chunk for every row.
async function prefetch(chunks: Set<number>, fetch: (chunk: number) => Promise<unknown>) {
  const remaining = chunks.values();
  async function worker() {
    for (const c of remaining) await fetch(c);
  }
  await Promise.all(Array.from({ length: Math.min(chunks.size, 4) }, worker));
}

/** The names and links of RESULTS, by tid. */
export async function resultNames(results: Result[], source: Source): Promise<Map<number, Names>> {
  const chunks = new Map<number, NamesChunk>();
  await prefetch(new Set(results.map((r) => nameChunkOf(r.tid))), async (c) => chunks.set(c, await source.names(c)));
  const out = new Map<number, Names>();
  for (const r of results) {
    const row = chunks.get(nameChunkOf(r.tid))![String(r.tid)];
    if (row === undefined) throw new Error(`names chunk ${nameChunkOf(r.tid)} lacks text ${r.tid}`);
    const [id, designation, museum, cdliId, url, photo, envelope, photoReadingId, bdtns, oracc, unindexed, cataloguePeriod] = row;
    out.set(r.tid, { id, designation, museum, cdliId, url,
      ...(photo && { photo }), ...(envelope && { envelope }), ...(photoReadingId && { photoReadingId }), ...(bdtns && { bdtns }), ...(oracc && { oracc }), ...(unindexed && { unindexed }),
      ...(cataloguePeriod && { cataloguePeriod }),
    });
  }
  return out;
}

export function matchedRepeats(tablet: DraftChunk[string], wanted: Set<number>) {
  const lines = tablet.lines.filter((d) => wanted.has(d.line));
  return repeatLabels(lines, tablet.repeatSurfaces?.filter((surface) => lines.some((d) => d.surface === surface)) ?? []);
}

/** The draft and edited lines that RESULTS' hits stand on, for showing a page of results. */
export async function hitLines(results: Result[], cat: Catalog, source: Source) {
  const load = new Loader(source);
  const drafts = new Map<string, DraftLine>();
  const repeats = new Map<number, string[]>(), repeatSurfaces = new Map<number, string[] | undefined>();
  const edited = new Map<string, EditedLine>();
  const wantedDrafts = new Set<number>(), wantedEditions = new Set<number>();
  for (const r of results) {
    if (!r.hits.length) continue;
    if (cat.kind[r.row] === KIND.drafted) wantedDrafts.add(draftChunkOf(r.tid));
    else wantedEditions.add(editedChunkOf(r.tid));
  }
  await Promise.all([prefetch(wantedDrafts, load.drafts), prefetch(wantedEditions, load.edited)]);
  for (const r of results) {
    if (!r.hits.length) continue;
    if (cat.kind[r.row] === KIND.drafted) {
      // The first hit already brings every line of this tablet. Keep each matching
      // line once, including lines beyond the first three shown in search.
      const wanted = new Set(r.hits.map((h) => h.line));
      const tablet = (await load.drafts(draftChunkOf(r.tid)))[r.tid];
      if (!tablet) throw new Error(`Missing draft ${r.tid}`);
      for (const d of tablet.lines) if (wanted.has(d.line)) drafts.set(`${r.tid}:${d.line}`, d);
      repeatSurfaces.set(r.tid, tablet.repeatSurfaces);
      const matched = matchedRepeats(tablet, wanted);
      if (matched.length) repeats.set(r.tid, matched);
    } else {
      for (const h of r.hits) {
        const e = await load.editedLine(r.tid, h.line);
        if (e) edited.set(`${r.tid}:${h.line}`, e);
      }
    }
  }
  return { drafts, edited, repeats, repeatSurfaces };
}

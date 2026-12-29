// Writes the search page's files from a checked release (served by src/pages/data/search/*).
import type { Shard } from "../release/shards";
import type { Release } from "../release/read";
import { tabletFragments } from "./catalogue-link";
import { indexedEdition, unindexedTablets } from "../release/edition";
import { ReleaseError } from "../release/validate";
import { normaliseId, normaliseReading } from "./query";
import {
  FACETS, ID_SHARDS, KIND, addEditedPair, editedRange, type PairCheck, bdtnsShard, cdliShard, draftChunkOf, editedChunkOf, idShardOf, nameChunkOf, trigrams, wordShardOf,
  type Catalog, type Facet, type DraftChunk, type EditedLinesChunk, type SameChunk, type FactsIndex, type IdShard, type Kind, type Names,
  type NamesChunk, type WordShard,
} from "./data";

export function facetOptions(cat: Catalog, f: Facet) {
  const counts = cat.facets[f].map(() => 0);
  for (const i of cat[f]) if (i >= 0) counts[i]! += 1;
  if (f === "period") {
    for (const [label, parent] of Object.entries(cat.periodParents ?? {})) counts[parent]! += counts[Number(label)]!;
  }
  return cat.facets[f].map((v, i) => ({ v, n: counts[i]! })).sort((a, b) => b.n - a.n || a.v.localeCompare(b.v));
}

export function catalogueHelp(r: Release) {
  const number = r.bdtns.values().next().value ?? r.editedBdtns.values().next().value;
  const hint = number ? ` For BDTNS, enter the prefix and number, e.g. BDTNS ${number}.` : "";
  return "Enter a P-number, museum number or eBL number, or paste a CDLI artifact or eBL fragment link." + hint;
}

export function searchOptions(info: Release["info"]) {
  const hasWords = Object.values(info.periods).some((p) => p.words !== null);
  const modes = [["signs", "Signs"], ["words", "Words"], ["ids", "Catalogue ID"]]
    .filter(([key]) => hasWords || key !== "words");
  const wordScope = hasWords ? "Word search covers only photo readings where the Reader identified word boundaries." : "This release has no word index.";
  return { modes, wordScope };
}

/** Only photo readings can have a word index. Text records may use narrower period labels. */
export function recordOnlyPeriods(cat: Catalog) {
  const labels = new Set(cat.facets.period);
  cat.period.forEach((index, row) => {
    if (index < 0 || cat.kind[row] !== KIND.drafted) return;
    labels.delete(cat.facets.period[index]!);
    const parent = cat.periodParents?.[index];
    if (parent !== undefined) labels.delete(cat.facets.period[parent]!);
  });
  return labels;
}

/** The highest sign confidence in each period's photo readings, by display name: a confidence minimum above it
 * excludes every photo reading of the period. Taken from the readings themselves, so a stated ceiling is one a sign
 * actually reaches. */
export function confidenceCeilings(r: Release) {
  const period = photoPeriods(r);
  const out = new Map<string, number>();
  for (const l of r.tables["lines.parquet"]) {
    const labels = period.get(l.tid);
    if (!labels || !l.sign_p?.length) continue;
    const highest = Math.max(...l.sign_p);
    for (const name of labels) out.set(name, Math.max(out.get(name) ?? 0, highest));
  }
  return out;
}

/** A period filter uses the display name. If several periods share it, one word index suffices. */
export function signOnlyPeriods(info: Release["info"]) {
  const periods = Object.values(info.periods);
  const names = new Set(periods.map((p) => p.period));
  for (const p of periods) if (p.words !== null) names.delete(p.period);
  for (const [label, parent] of periodOwners(info)) if (parent && names.has(parent)) names.add(label);
  return names;
}

function facetIndex(values: (string | null)[]): { dict: string[]; idx: number[] } {
  const dict = [...new Set(values.filter((v): v is string => v !== null))].sort();
  const at = new Map(dict.map((v, i) => [v, i]));
  return { dict, idx: values.map((v) => (v === null ? -1 : at.get(v)!)) };
}

interface CatalogRow extends Names {
  fragmentIds?: string[];
  eblIds?: string[];
  cdliRef?: string;
  tid: number;
  kind: Kind;
  edited: 0 | 1;
  period: string | null;
  provenience: string | null;
  genre: string | null;
  collection: string | null;
}

/** Every text of the release, drafted and edited, in tid order. */
export function catalogRows(r: Release): CatalogRow[] {
  const drafted = r.tables["tablets.parquet"].filter((t) => t.status === "drafted");
  const periods = photoPeriods(r);
  const fragments = tabletFragments(r);
  const unindexed = unindexedTablets(r.tables);
  // Keep full credits on the tablet page. Search only needs project attribution and line ranges.
  const links = new Map(Array.from(r.oracc ?? [], ([key, projects]) =>
    [key, projects.map(({ firstLine, lines, project, url }) => ({ firstLine, lines, project, url }))] as const));
  const photoReadings = new Map(drafted.filter((t) => t.edition).map((t) => [t.edition, t.id]));
  return [
    ...drafted.map((t): CatalogRow => ({
      tid: t.tid, kind: KIND.drafted, id: t.id, designation: t.designation, museum: t.museum_no, cdliId: null,
      fragmentIds: fragments(t),
      ...(t.catalogue_period !== periods.get(t.tid)![0] &&
        { cataloguePeriod: t.catalogue_period ?? "Period unknown" }),
      ...(t.edition && unindexed.has(t.edition) && { unindexed: true }),
      ...(t.edition && links.has(t.edition) && { oracc: links.get(t.edition)! }),
      ...(r.bdtns.has(t.id) && { bdtns: r.bdtns.get(t.id)! }),
      ...(t.envelope_photo && { envelope: [t.envelope_photo.source, t.envelope_photo.page_url, t.envelope_photo.credit] as NonNullable<Names["envelope"]> }),
      photo: [t.photo_source ?? new URL(t.photo_url!).hostname, t.photo_page_url ?? t.photo_url!, t.photo_credit, ...(t.positions_withheld ? [true] as const : [] as const)],
      url: t.cdli_url ?? t.ebl_url, edited: t.edited ? 1 : 0,
      period: periods.get(t.tid)![0], provenience: t.provenience, genre: t.genre, collection: t.collection,
    })),
    ...r.tables["edited.parquet"].map((e): CatalogRow => {
      const oracc = links.get(e.edition);
      const { source, id, url } = indexedEdition(e, oracc);
      const photoReadingId = photoReadings.get(e.edition);
      // An eBL fragment may carry a CDLI number even when the group has no CDLI edition.
      const cdliRef = source === "oracc" ? id : source === "ebl" && e.cdli_id === null
        ? /^cdli:(P(?!000000)\d{6})$/.exec(e.edition)?.[1] : undefined;
      return {
        tid: e.tid, kind: KIND[source], id, designation: e.designation, museum: e.museum_no, cdliId: e.cdli_id, eblIds: e.ebl_ids,
        ...(r.editedBdtns.has(e.edition) && { bdtns: r.editedBdtns.get(e.edition)! }),
        ...(cdliRef && { cdliRef }), ...(oracc && { oracc }),
        ...(photoReadingId && { photoReadingId }),
        url, edited: 1, period: e.period, provenience: e.provenience, genre: e.genre, collection: e.collection,
      };
    }),
  ].sort((a, b) => a.tid - b.tid);
}

/** A text's numbers as number search matches them: normalised, distinct, joined by "\n" (which no query holds). */
const idText = (row: Names): string =>
  [...new Set([row.id, row.designation, row.museum, row.cdliId].flatMap((v) => (v === null ? [] : [normaliseId(v)])))]
    .filter((v) => v !== "")
    .join("\n");

function numberAliases(row: CatalogRow) {
  const text = idText(row);
  // Additional fragment numbers are catalogue references, not necessarily the source of the indexed lines.
  const refs = [...new Set(row.eblIds)].filter((id) => !text.includes(normaliseId(id)));
  // A matching number has a trigram in every shard the query can choose.
  // Preserve the original reference spellings even for reference-only hits.
  const aliases = new Map<number, string[]>();
  for (const name of text.split("\n")) {
    for (const hh of new Set(trigrams(name).map(idShardOf))) {
      const bucket = aliases.get(hh) ?? [];
      bucket.push(name);
      aliases.set(hh, bucket);
    }
  }
  const references = row.cdliRef ? [...refs, row.cdliRef] : refs;
  for (const hh of references.flatMap((ref) => trigrams(normaliseId(ref))).map(idShardOf)) {
    if (!aliases.has(hh)) aliases.set(hh, []);
  }
  return { aliases, refs };
}

function fragmentShards(row: CatalogRow, aliases: Map<number, string[]>) {
  const links = new Map<number, string[]>();
  for (const id of new Set(row.fragmentIds ?? row.eblIds)) {
    const h = idShardOf(id);
    if (!aliases.has(h)) aliases.set(h, []);
    const bucket = links.get(h) ?? [];
    bucket.push(id);
    links.set(h, bucket);
  }
  return links;
}

function idRow(tid: number, text: string, refs: string[], cdli?: string, fragments?: string[], bdtns?: string): IdShard[number] {
  if (bdtns) return [tid, text, refs, cdli ?? null, fragments ?? [], bdtns];
  if (fragments) return [tid, text, refs, cdli ?? null, fragments];
  if (cdli) return [tid, text, refs, cdli];
  return refs.length ? [tid, text, refs] : [tid, text];
}

export function buildIdShards(rows: CatalogRow[]): Map<number, IdShard> {
  const out = new Map<number, IdShard>();
  for (const row of rows) {
    const { aliases, refs } = numberAliases(row);
    // A designation or museum number can contain the same digits as an unrelated tablet.
    const cdli = row.kind === KIND.drafted ? row.id : row.cdliId ?? row.cdliRef;
    const exact = cdli ? cdliShard(cdli) : undefined;
    if (exact !== undefined && !aliases.has(exact)) aliases.set(exact, []);
    const fragments = fragmentShards(row, aliases);
    const bdtns = row.bdtns ? bdtnsShard(row.bdtns) : undefined;
    if (bdtns !== undefined && !aliases.has(bdtns)) aliases.set(bdtns, []);
    for (const [hh, names] of aliases) {
      const shard = out.get(hh) ?? [];
      const local = names.join("\n");
      const ref = hh === exact ? cdli : row.cdliRef;
      shard.push(idRow(row.tid, local, refs, ref, fragments.get(hh), hh === bdtns ? row.bdtns : undefined));
      out.set(hh, shard);
    }
  }
  return out;
}

export function buildNameChunks(rows: CatalogRow[]): Map<number, NamesChunk> {
  const out = new Map<number, NamesChunk>();
  for (const x of rows) {
    const c = out.get(nameChunkOf(x.tid)) ?? {};
    c[String(x.tid)] = [x.id, x.designation, x.museum, x.cdliId ?? x.cdliRef ?? null, x.url];
    if (x.photo) c[String(x.tid)]![5] = x.photo;
    if (x.envelope) c[String(x.tid)]![6] = x.envelope;
    if (x.photoReadingId) c[String(x.tid)]![7] = x.photoReadingId;
    if (x.bdtns) c[String(x.tid)]![8] = x.bdtns;
    if (x.oracc) c[String(x.tid)]![9] = x.oracc;
    if (x.unindexed) c[String(x.tid)]![10] = true;
    if (x.cataloguePeriod) c[String(x.tid)]![11] = x.cataloguePeriod;
    out.set(nameChunkOf(x.tid), c);
  }
  return out;
}

// A record's period label may come from a different catalogue than its indexed signs.
// Group only unambiguous labels, never another draft period or a site-limited scope.
function periodOwners(info: Release["info"]) {
  const owners = new Map<string, string | null>();
  for (const p of Object.values(info.periods)) owners.set(p.period, p.period);
  for (const [code, scope] of Object.entries(info.edited.scope)) {
    const period = info.periods[code]?.period;
    const assign = (label: string, sites: string[]) => {
      const conflict = owners.has(label) && owners.get(label) !== period;
      owners.set(label, conflict || sites.length ? null : period ?? null);
    };
    for (const label of scope.cdli_periods) assign(label, scope.cdli_proveniences);
    for (const label of scope.ebl_periods) assign(label, scope.ebl_sites);
  }
  return owners;
}

// Keep the specific catalogue date searchable within its broader period.
// A missing, ambiguous or contradictory date cannot determine a subgroup.
function photoPeriods(r: Release) {
  const owners = periodOwners(r.info);
  const periods = new Map<number, [string] | [string, string]>();
  for (const t of r.tables["tablets.parquet"]) {
    if (t.status !== "drafted") continue;
    const group = r.info.periods[t.period]!.period;
    const label = t.catalogue_period;
    periods.set(t.tid, label && label !== group && owners.get(label) === group ? [label, group] : [group]);
  }
  return periods;
}

function groupPeriods(labels: string[], info: Release["info"]) {
  const owners = periodOwners(info);
  const parents: Record<number, number> = {};
  labels.forEach((label, i) => {
    const period = owners.get(label);
    if (!period || label === period) return;
    if (!labels.includes(period)) labels.push(period);
    parents[i] = labels.indexOf(period);
  });
  return parents;
}

export function buildCatalog(rows: CatalogRow[], ids: Map<number, IdShard>, info: Release["info"]): Catalog {
  const f = Object.fromEntries(FACETS.map((name) => [name, facetIndex(rows.map((x) => x[name]))])) as Record<
    (typeof FACETS)[number],
    { dict: string[]; idx: number[] }
  >;
  const periodParents = groupPeriods(f.period.dict, info);
  const projectStarts: Record<number, number[]> = {};
  for (const row of rows) {
    if (row.kind === KIND.oracc && row.oracc && row.oracc.length > 1) {
      projectStarts[row.tid] = row.oracc.map(p => p.firstLine);
    }
  }
  return {
    ...(Object.keys(periodParents).length && { periodParents }),
    ...(Object.keys(projectStarts).length && { projectStarts }),
    tid: rows.map((x) => x.tid),
    kind: rows.map((x) => x.kind),
    edited: rows.map((x) => x.edited),
    period: f.period.idx,
    provenience: f.provenience.idx,
    genre: f.genre.idx,
    collection: f.collection.idx,
    facets: { period: f.period.dict, provenience: f.provenience.dict, genre: f.genre.dict, collection: f.collection.dict },
    idShards: Array.from({ length: ID_SHARDS }, (_, k) => ids.get(k)?.length ?? 0),
  };
}

export function buildDraftChunks(r: Release): Map<number, DraftChunk> {
  const tablets = new Map(r.tables["tablets.parquet"].map((t) => [t.tid, t]));
  const out = new Map<number, DraftChunk>();
  for (const l of r.tables["lines.parquet"]) {
    const c = out.get(draftChunkOf(l.tid)) ?? {};
    let t = c[l.tid];
    if (!t) {
      const { id, advisories } = tablets.get(l.tid)!;
      t = c[l.tid] = { id, lines: [] };
      const repeats = advisories?.filter((a) => a.kind === "repeat" && a.status === "flagged").map((a) => a.surface);
      if (repeats?.length) t.repeatSurfaces = repeats;
    }
    const doubtful = l.sign_doubt?.flatMap((marked, i) => marked ? [i] : []);
    t.lines.push({
      line: l.line, label: l.label, surface: l.surface, column: l.column, included: l.included, signs: l.signs, p: l.sign_p,
      ...(doubtful?.length ? { doubtful } : {}),
    });
    out.set(draftChunkOf(l.tid), c);
  }
  return out;
}

export function buildEditedChunks(r: Release): Map<number, EditedLinesChunk> {
  const out = new Map<number, EditedLinesChunk>();
  for (const l of r.tables["edited_lines.parquet"]) {
    const c = out.get(editedChunkOf(l.tid)) ?? {};
    const lines = (c[String(l.tid)] ??= []);
    if (l.line !== lines.length) throw new ReleaseError(`edited_lines: text ${l.tid} has line ${l.line} after ${lines.length} lines`);
    lines.push([l.surface, l.column, l.label, l.n_signs, 0]);
    out.set(editedChunkOf(l.tid), c);
  }
  // n_signs excludes gaps, while posting offsets count them. Stream each
  // gram into the line's bitset without retaining a second postings table.
  const drafts = new Set(r.tables["tablets.parquet"].filter((t) => t.status === "drafted").map((t) => t.tid));
  for (const shard of r.shards[2]!.values()) {
    for (const gram of Object.keys(shard.head.grams)) {
      for (const p of shard.postings(gram)) {
        if (drafts.has(p.tid)) continue;
        const line = out.get(editedChunkOf(p.tid))?.[p.tid]?.[p.line];
        if (!line) throw new ReleaseError(`Pair posting without edited line at ${p.tid}:${p.line}`);
        addEditedPair(line, p.pos);
      }
    }
  }
  return out;
}

export async function buildWordShards(r: Release): Promise<Map<string, WordShard>> {
  const out = new Map<string, WordShard>();
  for (const w of r.tables["words.parquet"]) {
    const signs = [...w.signs].sort((a, b) => a - b);
    const first = signs[0]!;
    if (signs.some((s, i) => s !== first + i)) {
      throw new ReleaseError(`words: ${w.tid}:${w.line} word ${w.word} spans signs ${w.signs.join(",")}, not a run`);
    }
    const key = normaliseReading(w.reading);
    const hh = await wordShardOf(key);
    const shard = out.get(hh) ?? {};
    (shard[key] ??= []).push([w.tid, w.line, w.word, first, signs.length]);
    out.set(hh, shard);
  }
  return out;
}

export function buildFacts(r: Release): FactsIndex {
  const out: FactsIndex = {};
  for (const f of r.tables["facts.parquet"]) {
    const tids = ((out[f.kind] ??= {})[f.value.join(" ")] ??= []);
    if (!tids.includes(f.tid)) tids.push(f.tid);
  }
  return out;
}

/** The catalogue period labels of the edited texts the second-spelling family holds, sorted (empty without one). */
export function secondPeriods(r: Release): string[] {
  const tids = new Set<number>();
  for (const shard of r.alt?.shards[1]!.values() ?? []) {
    for (const gram of Object.keys(shard.head.grams)) for (const p of shard.postings(gram)) tids.add(p.tid);
  }
  const labels = new Set(r.tables["edited.parquet"].flatMap((e) => (tids.has(e.tid) && e.period !== null ? [e.period] : [])));
  return [...labels].sort();
}

/** The second-spelling family's lines that read the same under both spellings, by edited chunk (editedChunkOf): one,
 * empty or not, for each chunk holding a text of the family, which search may ask for. */
export function buildSameChunks(r: Release): Map<number, SameChunk> {
  const out = new Map<number, SameChunk>();
  for (const shard of r.alt?.shards[1]!.values() ?? []) {
    for (const gram of Object.keys(shard.head.grams)) for (const p of shard.postings(gram)) out.set(editedChunkOf(p.tid), {});
  }
  for (const [tid, lines] of Object.entries(r.alt?.same ?? {})) {
    const chunk = editedChunkOf(Number(tid));
    const c = out.get(chunk) ?? {};
    c[tid] = lines;
    out.set(chunk, c);
  }
  return out;
}

/** Every sign name of the release (the pair shards' of both spellings and the drafts'), sorted. */
export function signNames(r: Release): string[] {
  const names = new Set<string>();
  for (const shard of [...r.shards[2]!.values(), ...(r.alt?.shards[2]!.values() ?? [])]) for (const g of Object.keys(shard.head.grams)) g.split(" ").forEach((s) => names.add(s));
  for (const l of r.tables["lines.parquet"]) l.signs.forEach((s) => names.add(s));
  return [...names].sort();
}

/** Materialize one shard at a time. Posting order is part of the contract. */
export function buildPairChecks(shard: Shard, drafts: Map<number, DraftChunk>, edited: Map<number, EditedLinesChunk>) {
  const checks = new Array<PairCheck>(shard.head.postings);
  for (const [gram, [offset]] of Object.entries(shard.head.grams)) {
    for (const [i, { tid, line, pos }] of shard.postings(gram).entries()) {
      const draft = drafts.get(draftChunkOf(tid))?.[tid];
      if (draft) {
        const row = draft.lines.find((d) => d.line === line);
        if (!row) throw new ReleaseError(`Missing draft line at ${tid}:${line}`);
        checks[offset + i] = [row.signs.length, row.p && Math.min(row.p[pos]!, row.p[pos + 1]!)];
      } else {
        const row = edited.get(editedChunkOf(tid))?.[tid]?.[line];
        if (!row) throw new ReleaseError(`Missing edited line at ${tid}:${line}`);
        checks[offset + i] = editedRange(row, pos);
      }
    }
  }
  return checks;
}

// Writes the search page's files from a checked release (served by src/pages/data/search/*).
import type { Release } from "../release/read";
import { indexedEdition } from "../release/edition";
import { ReleaseError } from "../release/validate";
import { normaliseReading } from "./query";
import {
  FACETS, KIND, draftChunkOf, editedChunkOf, wordShardOf,
  type Catalog, type DraftChunk, type EditedLinesChunk, type FactsIndex, type WordShard,
} from "./data";

function facetIndex(values: (string | null)[]): { dict: string[]; idx: number[] } {
  const dict = [...new Set(values.filter((v): v is string => v !== null))].sort();
  const at = new Map(dict.map((v, i) => [v, i]));
  return { dict, idx: values.map((v) => (v === null ? -1 : at.get(v)!)) };
}

export function buildCatalog(r: Release): Catalog {
  const drafted = r.tables["tablets.parquet"].filter((t) => t.status === "drafted");
  const edited = r.tables["edited.parquet"];
  const rows = [
    ...drafted.map((t) => ({
      tid: t.tid, kind: KIND.drafted, id: t.id, designation: t.designation, museum: t.museum_no, cdliId: null,
      url: t.cdli_url ?? t.ebl_url, edited: t.edited ? 1 : 0,
      period: r.info.periods[t.period]!.period, provenience: t.provenience, genre: t.genre, collection: t.collection,
    })),
    ...edited.map((e) => {
      const { source, id, url } = indexedEdition(e);
      return {
        tid: e.tid, kind: KIND[source], id, designation: e.designation, museum: e.museum_no, cdliId: e.cdli_id,
        url, edited: 1, period: e.period, provenience: e.provenience, genre: e.genre, collection: e.collection,
      };
    }),
  ].sort((a, b) => a.tid - b.tid);
  const f = Object.fromEntries(FACETS.map((name) => [name, facetIndex(rows.map((x) => x[name]))])) as Record<
    (typeof FACETS)[number],
    { dict: string[]; idx: number[] }
  >;
  return {
    tid: rows.map((x) => x.tid),
    kind: rows.map((x) => x.kind),
    id: rows.map((x) => x.id),
    designation: rows.map((x) => x.designation),
    museum: rows.map((x) => x.museum),
    cdliId: rows.map((x) => x.cdliId),
    url: rows.map((x) => x.url),
    edited: rows.map((x) => x.edited as 0 | 1),
    period: f.period.idx,
    provenience: f.provenience.idx,
    genre: f.genre.idx,
    collection: f.collection.idx,
    facets: { period: f.period.dict, provenience: f.provenience.dict, genre: f.genre.dict, collection: f.collection.dict },
  };
}

export function buildDraftChunks(r: Release): Map<number, DraftChunk> {
  const ids = new Map(r.tables["tablets.parquet"].map((t) => [t.tid, t.id]));
  const out = new Map<number, DraftChunk>();
  for (const l of r.tables["lines.parquet"]) {
    const c = out.get(draftChunkOf(l.tid)) ?? {};
    const t = (c[String(l.tid)] ??= { id: ids.get(l.tid)!, lines: [] });
    t.lines.push({ line: l.line, label: l.label, surface: l.surface, signs: l.signs, p: l.sign_p });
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
    lines.push([l.surface, l.column, l.label, l.n_signs]);
    out.set(editedChunkOf(l.tid), c);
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

/** Every sign name of the release (the pair shards' and the drafts'), sorted. */
export function signNames(r: Release): string[] {
  const names = new Set<string>();
  for (const shard of r.shards[2]!.values()) for (const g of Object.keys(shard.head.grams)) g.split(" ").forEach((s) => names.add(s));
  for (const l of r.tables["lines.parquet"]) l.signs.forEach((s) => names.add(s));
  return [...names].sort();
}

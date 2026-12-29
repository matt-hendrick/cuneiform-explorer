import { catalogueLink } from "./catalogue-link";
import { cdliNumber, normaliseId } from "./query";
import type { Source } from "./engine";
import { bdtnsShard, cdliShard, idShardOf, trigrams, type Catalog, type IdShard } from "./data";

// An older build of the same release can lack exact references at unchanged row counts.
export const idManifest = (manifest: string) => "exact-3:" + manifest;

// Shared with the writer. Ranking by bytes, or fetching an arbitrary trigram, would lose matches.
export function smallerIdShard(counts: number[], candidate: number, current: number): boolean {
  return counts[candidate]! < counts[current]!;
}

// A query spanning a cheaper trigram cannot use this shard. Keep every run that could select
// it, including ties. Newlines cannot occur in a normalized query or join two matching runs.
function searchable(text: string, shard: number, counts: number[], hash: (tri: string) => number) {
  const runs = new Set<string>();
  for (const field of text.split("\n")) {
    let start = 0;
    let relevant = false;
    const grams = trigrams(field);
    for (let i = 0; i <= grams.length; i++) {
      const id = i < grams.length ? hash(grams[i]!) : undefined;
      if (id === undefined || smallerIdShard(counts, id, shard)) {
        if (relevant) runs.add(field.slice(start, i + 2));
        start = i + 1;
        relevant = false;
      } else if (id === shard) relevant = true;
    }
  }
  return [...runs].join("\n");
}

// The object wrapper makes a pre-compression reader fail rather than interpret gaps as absolute IDs.
interface PackedIds { manifest: string; shard: number; delta: IdShard }
export type IdFile = IdShard | PackedIds;

export function idWriter(counts: number[], manifest: string) {
  const hashes = new Map<string, number>();
  function hash(gram: string) {
    if (!hashes.has(gram)) hashes.set(gram, idShardOf(gram));
    return hashes.get(gram)!;
  }
  return (shard: number, rows: IdShard): PackedIds => {
    let previous = 0;
    const delta = rows.map(([tid, text, ...refs]): IdShard[number] => {
      const gap = tid - previous;
      previous = tid;
      return [gap, searchable(text, shard, counts, hash), ...refs];
    });
    return { manifest, shard, delta };
  };
}

export function readIdShard(file: IdFile, shard: number, catalog: Pick<Catalog, "idManifest" | "idShards">): IdShard {
  const stale = "Number index differs from this release. Reload the page.";
  if (Array.isArray(file)) {
    if (catalog.idManifest !== undefined || file.length !== catalog.idShards[shard]) throw new Error(stale);
    return file;
  }
  if (!catalog.idManifest || file.manifest !== catalog.idManifest || file.shard !== shard ||
      file.delta.length !== catalog.idShards[shard]) throw new Error(stale);
  let tid = 0;
  return file.delta.map(([gap, text, ...refs], i): IdShard[number] => {
    if (!Number.isSafeInteger(gap) || gap < 0 || (i > 0 && gap === 0)) throw new Error(stale);
    tid += gap;
    return [tid, text, ...refs];
  });
}

/** Complete CDLI numbers use the unabridged reference. Packed substrings cannot establish identity. */
export async function idMatches(raw: string, cat: Catalog, source: Source) {
  // Only qualified numbers search BDTNS. Bare digits retain ordinary catalogue semantics.
  const bdtns = /^bdtns[\s:.-]*(\d{1,6})$/i.exec(raw.trim())?.[1]?.padStart(6, "0");
  if (bdtns) return exactMatches(bdtns, "bdtns", cat, source);
  const link = catalogueLink(raw);
  if (link?.source === "ebl") return exactMatches(link.id, "ebl", cat, source);
  const number = link?.id ?? cdliNumber(raw);
  if (number) return exactMatches(number, "cdli", cat, source);
  if (/^(?:[a-z][\w+.-]*:\/\/|\/\/|(?:https?|javascript|file|data|blob):)/i.test(raw.trim())) {
    return "Use a CDLI artifact link, an eBL fragment link or a catalogue number.";
  }
  const id = normaliseId(raw);
  if (id === "") return "Type a P-number, museum number or eBL number.";
  if (id.length < 3) return "Type at least three characters of the number.";
  return partialMatches(id, cat, source);
}

async function exactMatches(id: string, kind: "cdli" | "ebl" | "bdtns", cat: Catalog, source: Source) {
  const h = { cdli: cdliShard, ebl: idShardOf, bdtns: bdtnsShard }[kind](id);
  const rows = cat.idShards[h] ? await source.ids(h) : [];
  const matches = new Map<number, string[]>();
  for (const [tid, , , cdli, fragments, bdtns] of rows) {
    if (kind === "ebl") {
      if (fragments?.includes(id)) matches.set(tid, [id]);
    } else if ((kind === "bdtns" ? bdtns : cdli) === id) matches.set(tid, []);
  }
  return matches;
}

/** The smallest shard for a trigram of the normalized query holds every possible substring match. */
async function partialMatches(id: string, cat: Catalog, source: Source) {
  const shards = trigrams(id).map(idShardOf);
  const smallest = shards.reduce((a, b) => (smallerIdShard(cat.idShards, b, a) ? b : a));
  const found = new Map<number, string[]>();
  if (cat.idShards[smallest] === 0) return found;
  for (const [tid, text, refs, cdliRef] of await source.ids(smallest)) {
    if (text.includes(id) || (cdliRef && normaliseId(cdliRef) === id)) found.set(tid, []);
    else if (refs) {
      const exact = refs.filter((ref) => normaliseId(ref) === id);
      if (exact.length) found.set(tid, exact);
    }
  }
  return found;
}

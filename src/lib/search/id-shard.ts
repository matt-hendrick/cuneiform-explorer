import { idShardOf, trigrams, type Catalog, type IdShard } from "./data";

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

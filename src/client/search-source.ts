import { assetPath } from "./asset-path";
import { sha256Hex } from "./load-photo";
import { shared } from "./search-chunks";
import { readCatalog, type CatalogFile, type CheckShard, type SameChunk } from "../lib/search/data";
import type { Source } from "../lib/search/engine";
import { idManifest, readIdShard, type IdFile } from "../lib/search/id-shard";

export async function getJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  const res = await fetch(assetPath(path), { signal: signal ?? null });
  if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
  return (await res.json()) as T;
}

// The catalog and sign keys are shared across queries. Only cancel query-specific fetches.
const getCatalog = shared(() => getJson<CatalogFile>("/data/search/catalog.json").then(readCatalog));
/** The shard at PATH, its bytes and the parsed shard. */
async function loadShard(path: string, signal: AbortSignal) {
  const url = assetPath(path);
  const compressed = url !== path;
  const [res, { parseShard }] = await Promise.all([
    fetch(compressed ? url + ".gz" : url, { signal }), import("../lib/release/shards"),
  ]);
  if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
  // R2 stages store gzip files. Pair checks and the parser use the original release bytes.
  if (!res.body) throw new Error(`${path}: empty shard response`);
  const bytes = compressed
    ? await new Response(res.body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer()
    : await res.arrayBuffer();
  return { bytes, shard: parseShard(new Uint8Array(bytes), path) };
}

/** ALT: the page's data-alt, the catalogue periods of the release's second-spelling texts as JSON; undefined without
 * the family. */
export function querySource(signal: AbortSignal, manifest: string, alt?: string): Source {
  const pairs = new Map<string, Promise<string>>();
  return {
    // Second-spelling shards load only when the release has them and a query reaches text records.
    ...(alt ? {
      alt: {
        periods: new Set(JSON.parse(alt) as string[]),
        shard: async (n: 2 | 3, hh: string) => (await loadShard(`/data/signgrams-alt/${n}/${hh}.bin`, signal)).shard,
        same: (chunk: number) => getJson<SameChunk>(`/data/signgrams-alt/same/${chunk}.json`, signal),
      },
    } : {}),
    async shard(n, hh) {
      const { bytes, shard } = await loadShard(`/data/signgrams/${n}/${hh}.bin`, signal);
      if (n === 2) pairs.set(hh, sha256Hex(bytes));
      return shard;
    },
    async checks(hh) {
      const [file, digest] = await Promise.all([
        getJson<CheckShard>(`/data/search/checks/${hh}.json`, signal),
        pairs.get(hh)!,
      ]);
      if (file.manifest !== manifest || file.pairs !== digest) throw new Error("Pair index differs from this release. Reload the page.");
      return file.checks;
    },
    drafts: (c) => getJson(`/data/search/drafts/${c}.json`, signal),
    editedLines: (c) => getJson(`/data/search/edited-lines/${c}.json`, signal),
    words: (s) => getJson(`/data/search/words/${s}.json`, signal),
    async catalog() {
      const cat = await getCatalog();
      if (cat.idManifest !== undefined && cat.idManifest !== idManifest(manifest)) throw new Error("Catalogue differs from this release. Reload the page.");
      return cat;
    },
    facts: () => getJson("/data/search/facts.json", signal),
    names: (c) => getJson(`/data/search/names/${c}.json`, signal),
    async ids(s) {
      const file = await getJson<IdFile>(`/data/search/ids/${s}.json`, signal);
      return readIdShard(file, s, await getCatalog());
    },
  };
}

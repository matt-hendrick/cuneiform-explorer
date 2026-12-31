import { indexLine, type Match, type Pairs } from "../search/between";
import { createHash } from "node:crypto";
import { sources } from "../passage-link";
import { referenceFor, type CollectionIndex } from "../collection";
import { witnessChunkOf } from "../search/data";
import { signRank, usableCrops, witness, type SignEntry, type SignKey } from "../concordance";
import { getSite, type Tablet } from "./model";

interface Ranked { tid: number; period: string; count: number; rank: number }

// Start each round with the strongest remaining example in each period.
// Exhaust usable crops across periods before showing any text-only witnesses.
function rankedKeys(rows: Ranked[]) {
  rows.sort((a, b) => b.rank - a.rank);
  const keys: SignKey[] = [];
  for (const crop of [true, false]) {
    const offsets = new Map<string, number>();
    const rounds: SignKey[][] = [];
    for (const r of rows) {
      if ((r.rank > 1) !== crop) continue;
      const round = offsets.get(r.period) ?? 0;
      (rounds[round] ??= []).push([r.tid, r.period, r.count]);
      offsets.set(r.period, round + 1);
    }
    for (const round of rounds) keys.push(...round);
  }
  return keys;
}

// Each tablet is stored once. A sign points to one list of tablet keys, even
// when it occurs many times on one line. The page pins the directory digest.
export function concordanceFiles(tablets: Iterable<Tablet>, overlayCredit?: string) {
  const files = new Map<string, string>();
  function put(value: unknown) {
    const body = JSON.stringify(value);
    const digest = createHash("sha256").update(body).digest("hex");
    files.set(digest, body);
    return digest;
  }
  const pairs = new Map<string, Match[]>();
  const index = new Map<string, Ranked[]>();
  // Per tablet: id, ATF digest, line count, photo source and tid, which finds its photo reading among the witnesses.
  const editions: Record<string, [string, string, number, string, number][]> = {};
  const references: CollectionIndex = [];
  const ids: [string, number][] = [];
  const chunks: Record<number, Record<number, string>> = {};
  for (const tablet of tablets) {
    const record = witness(tablet, overlayCredit);
    const key = put(record);
    if (tablet.edition) {
      const { atf, lines } = tablet.edition;
      const prefix = createHash("sha256").update(record.id).digest("hex").slice(0, 2);
      (editions[prefix] ??= []).push([record.id, createHash("sha256").update(atf).digest("hex"), lines, sources(record), tablet.row.tid]);
    }
    // A single local index lets a reader check an entire private file without
    // sending the selected identifiers to the server, even as asset requests.
    references.push(referenceFor(record));
    const tid = tablet.row.tid;
    ids.push([tablet.row.id, tid]);
    (chunks[witnessChunkOf(tid)] ??= {})[tid] = key;
    for (const line of tablet.lines) {
      indexLine(pairs, tid, line);
      const crops = usableCrops(line, record.photo);
      for (const [i, name] of line.signs.entries()) {
        let rows = index.get(name);
        if (!rows) index.set(name, rows = []);
        const last = rows.at(-1);
        const rank = signRank(line, i, !!crops?.[i]);
        if (last?.tid === tid) {
          last.count++;
          last.rank = Math.max(last.rank, rank);
        } else rows.push({ tid, period: record.periodKey, count: 1, rank });
      }
    }
  }
  const entries: SignEntry[] = [];
  for (const [name, rows] of index) {
    entries.push({ name, total: rows.reduce((n, r) => n + r.count, 0), key: put(rankedKeys(rows)) });
    rows.length = 0;
  }
  entries.sort((a, b) => b.total - a.total || a.name.localeCompare(b.name));
  // Search loads only the requested tablet's key chunk, never a corpus-wide witness list.
  const lookup = put(Object.fromEntries(Object.entries(chunks).map(([chunk, keys]) => [chunk, put(keys)])));
  // Hash each distinct pair once. A query needs one shard, then only the visible witnesses.
  const buckets: Record<string, Pairs> = {};
  for (const [pair, hits] of pairs) {
    const prefix = createHash("sha256").update(pair).digest("hex").slice(0, 2);
    (buckets[prefix] ??= {})[pair] = hits;
  }
  const shards = Object.fromEntries(Object.entries(buckets).map(([prefix, entries]) => [prefix, put(entries)]));
  const between = put({ names: [...index.keys()], shards });
  const editionIndex = put(Object.fromEntries(Object.entries(editions).map(([prefix, rows]) => [prefix, put(rows)])));
  return { files, between, directory: put(entries), lookup, tabletsById: put(ids), references: put(references), editions: editionIndex };
}

let built: Promise<ReturnType<typeof concordanceFiles>> | undefined;
export function getConcordance() {
  return built ??= getSite().then((site) => concordanceFiles(site.tablets.values(), site.release.info.overlay_credit));
}

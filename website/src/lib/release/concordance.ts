import { isEnvelope } from "../envelope";
import { lineKey } from "../occurrence";
import { indexLine, type Match, type Pairs } from "../search/between";
import { createHash } from "node:crypto";
import { lineReference, sources, readingSource } from "../passage-link";
import type { CollectionIndex } from "../collection";
import { witnessChunkOf } from "../search/data";
import { witness, type SignEntry } from "../concordance";
import { getSite, type Tablet } from "./model";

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
  const index = new Map<string, { keys: string[]; total: number }>();
  const editions: [string, string, number, string][] = [];
  const references: CollectionIndex = [];
  const ids: [string, number][] = [];
  const chunks: Record<number, Record<number, string>> = {};
  for (const tablet of tablets) {
    const record = witness(tablet, overlayCredit);
    const key = put(record);
    if (tablet.edition) {
      const { atf, lines } = tablet.edition;
      editions.push([record.id, createHash("sha256").update(atf).digest("hex"), lines, sources(record)]);
    }
    // A single local index lets a reader check an entire private file without
    // sending the selected identifiers to the server, even as asset requests.
    const reference: CollectionIndex[number] = [record.id, readingSource(record),
      record.lines.map((l) => [l.line, lineReference(l), lineKey(l.signs), l.signs.length])];
    const envelope = record.lines.filter((l) => isEnvelope(l.surface));
    if (envelope.length && envelope.length < record.lines.length) {
      reference[3] = {
        tablet: readingSource(record, record.lines.filter((l) => !isEnvelope(l.surface))),
        envelope: readingSource(record, envelope), lines: envelope.map((l) => l.line),
      };
    }
    references.push(reference);
    const tid = tablet.row.tid;
    ids.push([tablet.row.id, tid]);
    (chunks[witnessChunkOf(tid)] ??= {})[tid] = key;
    for (const line of tablet.lines) indexLine(pairs, tid, line);
    for (const line of tablet.lines) for (const name of line.signs) {
      const entry = index.get(name) ?? { keys: [], total: 0 };
      if (entry.keys.at(-1) !== key) entry.keys.push(key);
      entry.total++;
      index.set(name, entry);
    }
  }
  const entries: SignEntry[] = [...index].map(([name, { keys, total }]) => ({ name, total, key: put(keys) }));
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
  return { files, between, directory: put(entries), lookup, tabletsById: put(ids), references: put(references), editions: put(editions) };
}

let built: Promise<ReturnType<typeof concordanceFiles>> | undefined;
export function getConcordance() {
  return built ??= getSite().then((site) => concordanceFiles(site.tablets.values(), site.release.info.overlay_credit));
}

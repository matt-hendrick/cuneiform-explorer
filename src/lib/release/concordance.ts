import { createHash } from "node:crypto";
import { draftChunkOf } from "../search/data";
import { witness, type SignEntry } from "../concordance";
import { getSite, type Tablet } from "./model";

// Each tablet is stored once. A sign points to one list of tablet keys, even
// when it occurs many times on one line. The page pins the directory digest.
export function concordanceFiles(tablets: Iterable<Tablet>) {
  const files = new Map<string, string>();
  function put(value: unknown) {
    const body = JSON.stringify(value);
    const digest = createHash("sha256").update(body).digest("hex");
    files.set(digest, body);
    return digest;
  }
  const index = new Map<string, { keys: string[]; total: number }>();
  const ids: [string, number][] = [];
  const chunks: Record<number, Record<number, string>> = {};
  for (const tablet of tablets) {
    const key = put(witness(tablet));
    const tid = tablet.row.tid;
    ids.push([tablet.row.id, tid]);
    (chunks[draftChunkOf(tid)] ??= {})[tid] = key;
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
  return { files, directory: put(entries), lookup, tabletsById: put(ids) };
}

let built: Promise<ReturnType<typeof concordanceFiles>> | undefined;
export function getConcordance() {
  return built ??= getSite().then((site) => concordanceFiles(site.tablets.values()));
}

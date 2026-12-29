import { witnessChunkOf } from "../lib/search/data";
import type { Witness } from "../lib/concordance";
import { sha256Hex } from "./load-photo";

export async function asset<T>(digest: string): Promise<T> {
  const res = await fetch(`/data/concordance/${digest}.json`);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const data = await res.arrayBuffer();
  if (await sha256Hex(data) !== digest) throw new Error("Concordance digest mismatch");
  return JSON.parse(new TextDecoder().decode(data)) as T;
}

async function lookupKey(digest: string, index: number) {
  const key = (await asset<Record<number, string>>(digest))[index];
  if (!key) throw new Error("Missing tablet key");
  return key;
}

export async function fetchWitness(lookup: string, tid: number) {
  const chunk = await lookupKey(lookup, witnessChunkOf(tid));
  const key = await lookupKey(chunk, tid);
  return asset<Witness>(key);
}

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

type Lookups = Map<string, Promise<Record<number, string>>>;

async function lookupKey(digest: string, index: number, batch: Lookups) {
  const data = batch.get(digest) ?? asset<Record<number, string>>(digest);
  batch.set(digest, data);
  const key = (await data)[index];
  if (!key) throw new Error("Missing tablet key");
  return key;
}

export async function fetchWitness(lookup: string, tid: number, batch: Lookups = new Map()) {
  const chunk = await lookupKey(lookup, witnessChunkOf(tid), batch);
  const key = await lookupKey(chunk, tid, batch);
  return asset<Witness>(key);
}

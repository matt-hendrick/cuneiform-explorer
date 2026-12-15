import { sha256Hex } from "./load-photo";

export async function asset<T>(digest: string): Promise<T> {
  const res = await fetch(`/data/concordance/${digest}.json`);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const data = await res.arrayBuffer();
  if (await sha256Hex(data) !== digest) throw new Error("Concordance digest mismatch");
  return JSON.parse(new TextDecoder().decode(data)) as T;
}

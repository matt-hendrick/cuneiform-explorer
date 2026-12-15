import { parseCollection, serializeCollection, type Entry } from "./collection";

export const RECOVERY_KEY = "explorer-collection-v1";

export function recoveryText(entries: Entry[], includeNotes: boolean) {
  return serializeCollection(includeNotes ? entries : entries.map((entry) => ({ ...entry, note: "" })));
}

/** Called only while holding the collection lock. A browser clear or a
 * previously unseen edit must stop the writer even before its storage event. */
export function updateCopy(storage: Pick<Storage, "getItem" | "setItem" | "removeItem">, expected: string | null, next: string | null) {
  if (storage.getItem(RECOVERY_KEY) !== expected) throw new Error("Browser copy changed.");
  if (next === null) storage.removeItem(RECOVERY_KEY);
  else if (next !== expected) storage.setItem(RECOVERY_KEY, next);
}

export function inspectCopy(raw: string | null) {
  if (raw === null) return null;
  const entries = parseCollection(raw);
  return { entries, notes: entries.some((entry) => entry.note !== "") };
}

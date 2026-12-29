import { referenceFor, type CollectionIndex } from "../lib/collection";
import { asset, fetchWitness } from "./concordance-asset";

export async function collectionIndex(root: HTMLElement) {
  const { ids, lookup, index } = root.dataset;
  const directory = new Map(await asset<[string, number][]>(ids!));
  const tablets = new Map<string, CollectionIndex[number]>();
  const pending = new Map<string, Promise<void>>();
  let all: Promise<void> | undefined;

  // Import, recovery and private passage links must never generate requests
  // for the identifiers inside them. Load the same file for every collection.
  function privateIndex() {
    return all ??= asset<CollectionIndex>(index!).then(rows => {
      for (const row of rows) tablets.set(row[0], row);
    }).catch((error: unknown) => {
      all = undefined;
      throw error;
    });
  }

  async function lookupTablet(id: string) {
    const tid = directory.get(id);
    if (tid === undefined || tablets.has(id)) return;
    if (!pending.has(id)) {
      pending.set(id, fetchWitness(lookup!, tid).then(record => {
        if (record.id !== id) throw new Error("Tablet ID mismatch.");
        tablets.set(id, referenceFor(record));
      }).finally(() => pending.delete(id)));
    }
    await pending.get(id);
  }
  return { directory, tablets, privateIndex, lookupTablet };
}

export type Index = Awaited<ReturnType<typeof collectionIndex>>;

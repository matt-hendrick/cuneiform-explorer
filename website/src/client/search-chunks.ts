import type { Source } from "../lib/search/engine";

// Share in-flight and successful requests across queries. Leave failures retryable.
export function shared<T>(load: () => Promise<T>) {
  let cached: Promise<T> | undefined;
  return () => cached ??= load().catch((error: unknown) => {
    cached = undefined;
    throw error;
  });
}

// Reuse chunks shared by both batches of one page. Keep large exports outside this cache.
function pageChunks<T>(load: (chunk: number) => Promise<T>) {
  const cache = new Map<number, Promise<T>>();
  return (chunk: number) => {
    if (!cache.has(chunk)) cache.set(chunk, load(chunk));
    return cache.get(chunk)!;
  };
}

export function pageSource(source: Source): Source {
  return {
    ...source,
    names: pageChunks((c) => source.names(c)),
    drafts: pageChunks((c) => source.drafts(c)),
    editedLines: pageChunks((c) => source.editedLines(c)),
  };
}

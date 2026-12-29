import type { PassageIdentity } from "./passage-link";

// An additional mixed-cache check for search chunks loaded separately from the page.
// The release identity itself is the digest of all three source tables.
export function lineKey(signs: string[]): string {
  let h = 0x811c9dc5;
  for (const b of new TextEncoder().encode(JSON.stringify(signs))) h = Math.imul(h ^ b, 0x01000193) >>> 0;
  return h.toString(36);
}

interface Span { line: number; start: number; length: number }

// One-based inclusive positions, scoped to the exact release tables and line.
// A new fragment on an old URL must never select the same offsets elsewhere.
export function occurrenceKey(identity: PassageIdentity, tablet: string, key: string, hit: Span): string {
  return `${hit.start + 1}-${hit.start + hit.length}.${key}.${hit.line}.${tablet}.${identity.source}.${identity.release}`;
}

// A whole-line citation has no sign range. Keep its identity on the way back to the photo.
export function wholeLineKey(identity: PassageIdentity, tablet: string, line: number, signature: string) {
  return `line.${signature}.${line}.${tablet}.${identity.source}.${identity.release}`;
}

export function isWholeLine(params: URLSearchParams, identity: PassageIdentity, tablet: string, line: number, signature: string) {
  const keys = params.getAll("hit");
  return keys.length === 1 && keys[0] === wholeLineKey(identity, tablet, line, signature);
}

export function tabletPath(id: string, line: number, hit?: string): string {
  return `/tablets/${id}/${hit ? "?" + new URLSearchParams({ hit }).toString() : ""}#line-${line}`;
}

export function resolveOccurrence(params: URLSearchParams, identity: PassageIdentity, id: string, line: number, signature: string, count: number) {
  const values = params.getAll("hit");
  const key = values[0];
  const parts = key && /^([1-9]\d*)-([1-9]\d*)\./.exec(key);
  if (!parts || values.length !== 1) return;
  const start = Number(parts[1]) - 1;
  const end = Number(parts[2]);
  const length = end - start;
  if (!Number.isSafeInteger(count) || end > count || length < 1 ||
      occurrenceKey(identity, id, signature, { line, start, length }) !== key) return;
  return { key, start, end, signs: Array.from({ length }, (_, i) => start + i) };
}

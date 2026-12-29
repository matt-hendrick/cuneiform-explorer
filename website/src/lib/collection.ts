import { isEnvelope } from "./envelope";
import type { Witness } from "./concordance";
import { lineKey, resolveOccurrence } from "./occurrence";
import { lineReference, readingSource, passagePath, referenceCitation, signReference, type PassageIdentity } from "./passage-link";

export type CollectionIndex = [id: string, attribution: string, lines: [line: number, label: string, signature: string, count: number][], split?: { tablet: string; envelope: string; lines: number[] }][];

export function referenceFor(record: Witness): CollectionIndex[number] {
  const reference: CollectionIndex[number] = [record.id, readingSource(record),
    record.lines.map((l) => [l.line, lineReference(l), lineKey(l.signs), l.signs.length])];
  const envelope = record.lines.filter((l) => isEnvelope(l.surface));
  if (envelope.length && envelope.length < record.lines.length) {
    reference[3] = {
      tablet: readingSource(record, record.lines.filter((l) => !isEnvelope(l.surface))),
      envelope: readingSource(record, envelope), lines: envelope.map((l) => l.line),
    };
  }
  return reference;
}

export interface Entry extends PassageIdentity {
  tablet: string;
  from: number | null;
  to: number | null;
  hit: string | null;
  citation: string;
  note: string;
}

export interface Catalogue extends PassageIdentity {
  site: string;
  built: string;
  tablets: Map<string, CollectionIndex[number]>;
}

const LEGACY = "cuneiform-explorer-collection-1";
const FORMAT = "cuneiform-explorer-collection-2";
const legacyFields = ["tablet", "release", "source", "from", "to", "citation", "note"];
const fields = [...legacyFields, "hit"];

function objectWith(value: unknown, keys: string[]): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value) &&
    Object.keys(value).length === keys.length && keys.every((key) => Object.hasOwn(value, key));
}

function isText(value: unknown): value is string {
  return typeof value === "string" && !!value.trim();
}

function validRange(a: unknown, b: unknown) {
  if (a === null && b === null) return true;
  return typeof a === "number" && typeof b === "number" &&
    Number.isSafeInteger(a) && Number.isSafeInteger(b) && a >= 0 && b >= a;
}

function validHit(hit: unknown, from: unknown, to: unknown) {
  return hit === null || (isText(hit) && from !== null && from === to);
}

function isEntry(value: unknown): value is Entry {
  return objectWith(value, fields) && isText(value.tablet) && isText(value.release) &&
    isText(value.source) && /^[a-f0-9]{64}$/.test(value.source) &&
    validHit(value.hit, value.from, value.to) &&
    validRange(value.from, value.to) && isText(value.citation) && typeof value.note === "string";
}

export function parseCollection(text: string): Entry[] {
  let file: unknown;
  try { file = JSON.parse(text); } catch { throw new Error("Invalid JSON file."); }
  if (!objectWith(file, ["format", "entries"]) || (file.format !== LEGACY && file.format !== FORMAT) || !Array.isArray(file.entries)) {
    throw new Error("Unknown collection format.");
  }
  return file.entries.map((entry: unknown, i) => {
    if (file.format === LEGACY) {
      if (!objectWith(entry, legacyFields)) throw new Error(`Invalid entry ${i + 1}.`);
      entry = { ...entry, hit: null };
    }
    if (!isEntry(entry)) throw new Error(`Invalid entry ${i + 1}.`);
    return entry;
  });
}

export const serializeCollection = (entries: Entry[]) => JSON.stringify({ format: FORMAT, entries }, null, 2);

function referenceKey(entry: Entry) {
  return JSON.stringify([entry.tablet, entry.release, entry.source, entry.from, entry.to, entry.hit]);
}

export function sameReference(a: Entry, b: Entry) {
  return referenceKey(a) === referenceKey(b);
}

export function previewCollection(current: Entry[], incoming: Entry[]) {
  const seen = new Set<string>();
  const exact = new Set<string>();
  function inspect(entry: Entry) {
    const ref = referenceKey(entry);
    const key = JSON.stringify([ref, entry.citation, entry.note]);
    const status = exact.has(key) ? "duplicate" : seen.has(ref) ? "conflict" : "new";
    seen.add(ref);
    exact.add(key);
    return { entry, status };
  }
  current.forEach(inspect);
  return incoming.map(inspect);
}

// Reconstruct only local links from checked catalogue identifiers. Never use a
// URL from an imported citation for navigation.
function creditFor(info: CollectionIndex[number], from: number | null, to: number | null) {
  const [, credit, lines, split] = info;
  if (!split || from === null || to === null) return credit;
  const span = lines.filter(([n]) => n >= from && n <= to);
  const envelope = span.filter(([n]) => split.lines.includes(n));
  if (!envelope.length) return split.tablet;
  return envelope.length === span.length ? split.envelope : credit;
}

export function resolveEntry(cat: Catalogue, entry: Omit<Entry, "citation" | "note">) {
  const { tablet, release, source, from, to, hit } = entry;
  if (!validHit(hit, from, to)) return null;
  if (release !== cat.release || source !== cat.source) return null;
  const info = cat.tablets.get(tablet);
  if (!info) return null;
  const [, , lines] = info;
  let label = "";
  let path = `/tablets/${encodeURIComponent(tablet)}/`;
  if (from !== null && to !== null) {
    const first = lines.find(([n]) => n === from);
    const last = lines.find(([n]) => n === to);
    if (!first || !last || to < from) return null;
    label = from === to ? first[1] : `${first[1]}–${last[1]}`;
    if (hit !== null) {
      const match = resolveOccurrence(new URLSearchParams({ hit }), cat, tablet, from, first[2], first[3]);
      if (!match) return null;
      label += `, ${signReference(match)}`;
    }
    path = passagePath(cat, tablet, from, to, hit ?? undefined);
  }
  const citation = referenceCitation(tablet, label, creditFor(info, from, to), release, cat.built, new URL(path, cat.site).href);
  return { path, label, citation };
}

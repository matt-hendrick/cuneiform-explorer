import { passagePath, referenceCitation, type PassageIdentity } from "./passage-link";

export type CollectionIndex = [id: string, attribution: string, lines: [number, string][]][];
export interface Entry extends PassageIdentity {
  tablet: string;
  from: number | null;
  to: number | null;
  citation: string;
  note: string;
}

export interface Catalogue extends PassageIdentity {
  site: string;
  built: string;
  tablets: Map<string, CollectionIndex[number]>;
}

const FORMAT = "cuneiform-explorer-collection-1";
const fields = ["tablet", "release", "source", "from", "to", "citation", "note"];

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

function isEntry(value: unknown): value is Entry {
  return objectWith(value, fields) && isText(value.tablet) && isText(value.release) &&
    isText(value.source) && /^[a-f0-9]{64}$/.test(value.source) &&
    validRange(value.from, value.to) && isText(value.citation) && typeof value.note === "string";
}

export function parseCollection(text: string): Entry[] {
  let file: unknown;
  try { file = JSON.parse(text); } catch { throw new Error("Invalid JSON file."); }
  if (!objectWith(file, ["format", "entries"]) || file.format !== FORMAT || !Array.isArray(file.entries)) {
    throw new Error("Unknown collection format.");
  }
  return file.entries.map((entry: unknown, i) => {
    if (!isEntry(entry)) throw new Error(`Invalid entry ${i + 1}.`);
    return entry;
  });
}

export const serializeCollection = (entries: Entry[]) => JSON.stringify({ format: FORMAT, entries }, null, 2);

export function sameReference(a: Entry, b: Entry) {
  return a.tablet === b.tablet && a.release === b.release && a.source === b.source && a.from === b.from && a.to === b.to;
}

export function previewCollection(current: Entry[], incoming: Entry[]) {
  const seen = new Set<string>();
  const exact = new Set<string>();
  function inspect(entry: Entry) {
    const ref = JSON.stringify([entry.tablet, entry.release, entry.source, entry.from, entry.to]);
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
export function resolveEntry(cat: Catalogue, entry: Omit<Entry, "citation" | "note">) {
  const { tablet, release, source, from, to } = entry;
  if (release !== cat.release || source !== cat.source) return null;
  const info = cat.tablets.get(tablet);
  if (!info) return null;
  const [, credit, lines] = info;
  let label = "";
  let path = `/tablets/${encodeURIComponent(tablet)}/`;
  if (from !== null && to !== null) {
    const first = lines.find(([n]) => n === from);
    const last = lines.find(([n]) => n === to);
    if (!first || !last || to < from) return null;
    label = from === to ? first[1] : `${first[1]}–${last[1]}`;
    path = passagePath(cat, tablet, from, to);
  }
  const citation = referenceCitation(tablet, label, credit, release, cat.built, new URL(path, cat.site).href);
  return { path, label, citation };
}

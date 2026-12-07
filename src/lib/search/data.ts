// The files the search page fetches (written at build time by src/pages/data/search/*), and how they are cut into
// chunks so a query fetches only what it needs. Pure: used by the build and in the browser.

/** Drafted tablets per draft chunk, edited texts per edited-lines chunk, word shards. */
export const DRAFT_CHUNK = 64;
export const EDITED_CHUNK = 512;
export const WORD_SHARDS = 16;

export const draftChunkOf = (tid: number): number => Math.floor(tid / DRAFT_CHUNK);
export const editedChunkOf = (tid: number): number => Math.floor(tid / EDITED_CHUNK);

/** The word shard ("0" to "f") of a normalised reading: the first hex digit of SHA-1 of its UTF-8. */
export async function wordShardOf(reading: string): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-1", new TextEncoder().encode(reading));
  return (new Uint8Array(digest)[0]! >> 4).toString(16);
}

export const KIND = { drafted: 0, cdli: 1, ebl: 2 } as const;
export type Kind = (typeof KIND)[keyof typeof KIND];

/** catalog.json: one column per field over every text of the release, drafted and edited, in tid order. */
export interface Catalog {
  tid: number[];
  kind: Kind[];
  /** P-number of a draft; CDLI P-number or eBL number of an edited text. */
  id: string[];
  designation: (string | null)[];
  museum: (string | null)[];
  /** The CDLI number an eBL fragment carries. */
  cdliId: (string | null)[];
  /** The CDLI or eBL page of an edited text, or of a drafted tablet that is edited; else null. */
  url: (string | null)[];
  /** Whether a drafted tablet is edited (always 1 for edited texts). */
  edited: (0 | 1)[];
  /** Facet values as indices into `facets[name]`, -1 when the catalogue has none. */
  period: number[];
  provenience: number[];
  genre: number[];
  collection: number[];
  facets: { period: string[]; provenience: string[]; genre: string[]; collection: string[] };
}

export const FACETS = ["period", "provenience", "genre", "collection"] as const;
export type Facet = (typeof FACETS)[number];

/** A drafted line as search shows it: label, signs and their P(right). */
export interface DraftLine {
  line: number;
  label: string;
  surface: string;
  signs: string[];
  p: number[];
}

/** drafts/<chunk>.json: the drafted tablets of a chunk, by tid. */
export type DraftChunk = Record<string, { id: string; lines: DraftLine[] }>;

/** edited-lines/<chunk>.json: per edited text, its lines in order as [surface, column, label, signs]. */
export type EditedLinesChunk = Record<string, [string, string, string, number][]>;

/** words/<shard>.json: per normalised reading, its places as [tid, line, word, first sign, signs]. */
export type WordShard = Record<string, [number, number, number, number, number][]>;

/** facts.json: per fact kind, per value (sign names joined by spaces), the tids of drafts with that fact. */
export type FactsIndex = Record<string, Record<string, number[]>>;

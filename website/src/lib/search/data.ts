// The files the search page fetches (written at build time by src/pages/data/search/*), and how they are cut into
// chunks so a query fetches only what it needs. Pure: used by the build and in the browser.

/** Drafted tablets per draft chunk, edited texts per edited-lines chunk, texts per names chunk, word shards, number
 * shards. */
export const DRAFT_CHUNK = 8;
export const EDITED_CHUNK = 128;
export const NAME_CHUNK = 64;
export const WORD_SHARDS = 256;
export const ID_SHARDS = 1024;

/** The matching lines a search result lists before folding the rest away; the guide states it. */
export const HIT_PREVIEW = 3;

/** Follows a text record's match that only the second spelling of sign names found. */
export const SECOND_HIT = ", alternate sign names";

// The concordance indexes small witness keys. Keep its directory compact even when preview files shrink.
export const witnessChunkOf = (tid: number): number => Math.floor(tid / 64);
export const draftChunkOf = (tid: number): number => Math.floor(tid / DRAFT_CHUNK);
export const editedChunkOf = (tid: number): number => Math.floor(tid / EDITED_CHUNK);
export const nameChunkOf = (tid: number): number => Math.floor(tid / NAME_CHUNK);

// Use two digits even for 00 to 0f so no URL overlaps the older single-digit shards.
export const wordShardName = (byte: number): string => byte.toString(16).padStart(2, "0");

/** Route a normalised reading by the first byte of SHA-1 of its UTF-8. */
export async function wordShardOf(reading: string): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-1", new TextEncoder().encode(reading));
  return wordShardName(new Uint8Array(digest)[0]!);
}

/** The number shard (0 to ID_SHARDS - 1) of three characters of a normalised number: 32-bit FNV-1a of their UTF-8. */
export function idShardOf(trigram: string): number {
  let h = 0x811c9dc5;
  for (const b of new TextEncoder().encode(trigram)) h = Math.imul(h ^ b, 0x01000193) >>> 0;
  return h % ID_SHARDS;
}

/** Exact BDTNS lookups use one shard without indexing unqualified digits. */
export const bdtnsShard = (number: string) => idShardOf("bdtns" + number);
/** Exact CDLI lookups use one shard, usually already needed for the substring index. */
export const cdliShard = (number: string) => idShardOf(number.slice(-3));

/** Every run of three characters of a normalised number. */
export const trigrams = (s: string): string[] => Array.from({ length: Math.max(0, s.length - 2) }, (_, i) => s.slice(i, i + 3));

export const KIND = { drafted: 0, cdli: 1, ebl: 2, oracc: 3 } as const;
export type Kind = (typeof KIND)[keyof typeof KIND];

/** The catalog (catalog.json, as CatalogFile): what every query filters on, one column per field over every text of the release, drafted and
 * edited, in tid order. Names and links are in the names chunks, numbers in the number shards. */
export interface Catalog {
  tid: number[];
  kind: Kind[];
  /** Only for multi-edition records. Group text-level matches by project. */
  projectStarts?: Record<number, number[]>;
  /** Whether a drafted tablet is edited (always 1 for edited texts). */
  edited: (0 | 1)[];
  /** Facet values as indices into `facets[name]`, -1 when the catalogue has none. */
  period: number[];
  /** Specific catalogue period index → broader release period index. */
  periodParents?: Record<number, number>;
  provenience: number[];
  genre: number[];
  collection: number[];
  facets: { period: string[]; provenience: string[]; genre: string[]; collection: string[] };
  /** Texts per number shard, so a number query fetches the smallest shard one of its trigrams falls in. */
  idShards: number[];
  /** Absent in releases storing absolute IDs in plain arrays. */
  idManifest?: string;
}

/** Store repeated values and their lengths in separate arrays so gzip can compress each pattern. */
interface Runs<T extends number> { values: T[]; counts: number[] }
type Column = "kind" | "edited" | "period" | "provenience" | "genre" | "collection";
type PackedCatalog = Omit<Catalog, "tid" | Column> & { tidSteps: Runs<number> } &
  { [K in Column]: Runs<Catalog[K][number]> };
export type CatalogFile = PackedCatalog | (Omit<Catalog, "tid"> & { tidRuns: [number, number][] });

function pack<T extends number>(column: T[]): Runs<T> {
  const values: T[] = [];
  const counts: number[] = [];
  for (const x of column) {
    if (values.at(-1) === x) counts[counts.length - 1]!++;
    else {
      values.push(x);
      counts.push(1);
    }
  }
  return { values, counts };
}

function unpack<T extends number>({ values, counts }: Runs<T>, size: number): T[] {
  const out = new Array<T>(size);
  let pos = 0;
  for (const [i, value] of values.entries()) {
    const n = counts[i]!;
    if (!Number.isSafeInteger(n) || n < 1 || pos + n > size) throw new Error("Invalid catalogue run");
    out.fill(value, pos, pos + n);
    pos += n;
  }
  if (pos !== size || counts.length !== values.length) throw new Error("Catalogue columns differ in length");
  return out;
}

/** Several sequences in one text must refer to the same edition of a grouped tablet. */
export function textUnit(groups: Catalog["projectStarts"], { tid, line }: { tid: number; line: number }) {
  const starts = groups?.[tid];
  return starts ? `${tid}:${starts.findLastIndex(i => i <= line)}` : String(tid);
}

export function writeCatalog(cat: Catalog): PackedCatalog {
  const { tid, kind, edited, period, provenience, genre, collection, ...rest } = cat;
  // Most IDs advance by one. Gaps preserve the exact IDs shared with postings and downloads.
  const tidSteps = pack(tid.map((id, i) => id - (tid[i - 1] ?? -1)));
  return { tidSteps, kind: pack(kind), edited: pack(edited), period: pack(period),
    provenience: pack(provenience), genre: pack(genre), collection: pack(collection), ...rest };
}

export function periodNote(cat: Catalog, period: string | undefined, draftsOnly: boolean) {
  if (!period || !cat.periodParents) return;
  const labels = cat.facets.period;
  const index = labels.indexOf(period);
  const parent = cat.periodParents[index];
  if (parent !== undefined) {
    if (cat.period.some((p, row) => p === index && cat.kind[row] === KIND.drafted)) return;
    return `${period} covers text records only. For photo readings, choose ${labels[parent]!}.`;
  }
  if (draftsOnly) return;
  const included = labels.filter((_, i) => cat.periodParents![i] === index);
  return included.length ? `${period} includes records catalogued as ${included.join(", ")}.` : undefined;
}

export function readCatalog(file: CatalogFile): Catalog {
  if ("tidRuns" in file) {
    const { tidRuns, ...rest } = file;
    return { ...rest, tid: tidRuns.flatMap(([first, n]) => Array.from({ length: n }, (_, i) => first + i)) };
  }
  const { tidSteps, kind, edited, period, provenience, genre, collection, ...rest } = file;
  const size = tidSteps.counts.reduce((sum, n) => sum + n, 0);
  const tid = unpack(tidSteps, size);
  for (let i = 0; i < size; i++) tid[i] = (tid[i - 1] ?? -1) + tid[i]!;
  return { tid, kind: unpack(kind, size), edited: unpack(edited, size), period: unpack(period, size),
    provenience: unpack(provenience, size), genre: unpack(genre, size), collection: unpack(collection, size), ...rest };
}

/** A text's names and link, as a result shows them. */
export interface Names {
  /** P-number of a draft; CDLI P-number or eBL number of an edited text. */
  id: string;
  designation: string | null;
  museum: string | null;
  /** The CDLI number an eBL fragment carries. */
  cdliId: string | null;
  /** The source page of an edited text, or of a drafted tablet that is edited; else null. */
  url: string | null;
  /** Local tablet page for this edition when a matching photo reading exists. */
  photoReadingId?: string;
  bdtns?: string;
  unindexed?: boolean;
  /** Display the catalogue date when it differs from the OCR setting used for filtering. */
  cataloguePeriod?: string;
  oracc?: import("../release/edition").ProjectLink[];
  envelope?: [source: string, url: string, credit: string | null];
  photo?: [source: string, page: string, credit: string | null, referenceOnly?: true];
}

/** names/<chunk>.json: per tid, [id, designation, museum, cdliId, url, photo?, envelope?, photoReadingId?, bdtns?, oracc?, unindexed?, cataloguePeriod?]. */
export type NamesChunk = Record<string, [string, string | null, string | null, string | null, string | null, Names["photo"]?, Names["envelope"]?, string?, string?, Names["oracc"]?, boolean?, string?]>;

/** Decoded number shard: [tid, normalised numbers with a trigram in this shard joined by "\n"].
 * Optional fields: eBL aliases for number searches, CDLI number, exact eBL link IDs, exact BDTNS number. */
export type IdShard = [number, string, string[]?, (string | null)?, string[]?, string?][];

export const FACETS = ["period", "provenience", "genre", "collection"] as const;
export type Facet = (typeof FACETS)[number];

/** A drafted line as search shows it: label, signs and their P(right). */
export interface DraftLine {
  /** Positions marked ? in the edition, independent of the confidence filter. */
  doubtful?: number[];
  line: number;
  label: string;
  surface: string;
  column: string;
  included: boolean;
  signs: string[];
  p: number[] | null;
}

/** drafts/<chunk>.json: the drafted tablets of a chunk, by tid. */
export type DraftChunk = Record<string, { id: string; lines: DraftLine[]; repeatSurfaces?: string[] }>;

/** Each edited line has its surface, column, label, visible count, then a bit
 * per index slot indicating whether a pair of adjacent signs starts there.
 * Keep 30 bits per integer so even a full word fits a small positive integer. */
export type EditedLine = [string, string, string, number, number, ...number[]];
export type EditedLinesChunk = Record<string, EditedLine[]>;
/** Per second-spelling text (tid) of an edited chunk, its lines that read the same under both spellings. */
export type SameChunk = Record<string, number[]>;

const PAIR_BITS = 30;
const pairWord = (slot: number) => 4 + Math.floor(slot / PAIR_BITS);
const pairBit = (slot: number) => 1 << (slot % PAIR_BITS);

export function addEditedPair(line: EditedLine, slot: number) {
  const word = pairWord(slot);
  while (line.length <= word) line.push(0);
  line[word] = Number(line[word]) | pairBit(slot);
}

/** Every slot in a sequence of two or more signs must be visible. The union
 * of pair postings proves this exactly when no adjacent pair is missing. */
export function coversEditedSpan(line: EditedLine, start: number, length: number): boolean {
  if (line.length < 5) throw new Error("Edited line lacks pair coverage");
  if (start < 0 || length < 2) return false;
  for (let slot = start; slot < start + length - 1; slot++) {
    const word = line[pairWord(slot)];
    if (typeof word !== "number" || !(word & pairBit(slot))) return false;
  }
  return true;
}

/** words/<shard>.json: per normalised reading, its places as [tid, line, word, first sign, signs]. */
export type WordShard = Record<string, [number, number, number, number, number][]>;

/** facts.json: per fact kind, per value (sign names joined by spaces), the tids of drafts with that fact. */
export type FactsIndex = Record<string, Record<string, number[]>>;

/** One entry per posting in the matching pair shard. A draft has a line
 * length and the exact minimum probability of the two named signs. For an
 * edition, store how many adjacent pairs precede and follow this pair,
 * stopping at damage. Each distance fits a posting's 16-bit position. */
export type PairCheck = [number, number | null] | number;
export interface CheckShard {
  manifest: string;
  pairs: string;
  checks: PairCheck[];
}

export function editedRange(line: EditedLine, pos: number): number {
  let first = pos, last = pos;
  while (coversEditedSpan(line, first - 1, 2)) first--;
  while (coversEditedSpan(line, last + 1, 2)) last++;
  return (pos - first) * 65536 + (last - pos);
}

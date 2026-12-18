// The release contract, format "cuneiform-explorer-release-9": one type per file, field for field as the release's
// schema.json states it (contracts/release-9.schema.json is the copy these types were written from; read.ts
// refuses a release whose schema differs from it, so a change to the contract stops the build here first).

export const LEGACY_FORMAT = "cuneiform-explorer-release-3";
export const FRAME_FORMAT = "cuneiform-explorer-release-4";
export const SIGN_ONLY_FORMAT = "cuneiform-explorer-release-5";
export const PHOTO_FORMAT = "cuneiform-explorer-release-6";
export const COVERAGE_FORMAT = "cuneiform-explorer-release-7";
export const ENVELOPE_FORMAT = "cuneiform-explorer-release-8";
export const RELEASE_FORMAT = "cuneiform-explorer-release-9";
export const GRAMS_FORMAT = "cuneiform-explorer-grams-1";

export interface EnvelopePhoto {
  url: string;
  page_url: string;
  source: "CDLI";
  credit: string | null;
  sha256: string;
  bytes: number;
  width: number;
  height: number;
}

export interface Calibration {
  method: string;
  why: string;
  n_signs: number;
  /** Bin upper edges of the raw confidence. */
  edges: number[];
  /** P(right) per bin. */
  p: number[];
}

/** When the draft edition marks a sign "?": its confidence is at or below `below`, the lowest `share` of n_signs. */
export interface Doubt {
  below: number;
  share: number;
  n_signs: number;
}

/** What kind of figure a measure is: the held-out test (the confirmation), validation (tablets used to choose among
 * readers or settings) or historical (an earlier figure kept for reference). */
export type MeasureStatus = "historical" | "validation" | "final_test";

/** Whole lines of the scored tablets: reference lines of the published transliterations, those the reader wrote no
 * line for, the reference lines eligible for an exact reading and those read sign for sign. */
export interface LineCounts {
  reference: number;
  omitted: number;
  eligible: number;
  exact: number;
}

/** Numeral signs, not verified amounts: references in the transliterations, matches written at their place, signs
 * the reader wrote, and the share of those that line up with a sign of the transliteration (null with a reason). */
export interface NumeralCounts {
  references: number;
  matches: number;
  predicted: number;
  precision: number | null;
}

/** The scored tablets by the language their catalogue entry gives. */
export interface LanguageCounts {
  counts: Record<string, number>;
  no_language: number;
  not_in_catalogue: number;
}

/** A reader scored on a set of tablets (format 9). Every figure is given with its source, or null and named in
 * `missing` with the reason. */
export interface Measure {
  /** The tablets scored, in plain words. */
  label: string;
  role: string;
  status: MeasureStatus;
  /** Whether the tablets are a fixed benchmark set; only a historical figure may come from tablets that are not. */
  frozen_set: boolean;
  why: string | null;
  model: string;
  decoder: string | null;
  same_model_as_drafts: boolean;
  same_decoder_as_drafts: boolean | null;
  tablets: number;
  /** The fixed set's tablets; null when the tablets are not a fixed set. */
  set_tablets: number | null;
  /** The set's tablets not scored, by reason. */
  refusals: Record<string, number>;
  sign_p: number;
  sign_r: number;
  sign_f1: number;
  ser: number;
  ser_ci: number[];
  ser_control: number;
  cer: number | null;
  cer_ci: number[] | null;
  cer_control: number | null;
  lines: LineCounts | null;
  numerals: NumeralCounts | null;
  languages: LanguageCounts | null;
  scripts: Record<string, number> | null;
  /** Where each figure given comes from, in plain words. */
  sources: Record<string, string>;
  /** Why each figure without a value has none. */
  missing: Record<string, string>;
}

/** A measure of formats 3 to 8: no status, reader, line, numeral or language figures. */
export interface LegacyMeasure {
  label: string;
  role: string;
  why: string | null;
  tablets: number;
  sign_p: number;
  sign_r: number;
  sign_f1: number;
  ser: number;
  ser_ci: number[];
  ser_control: number;
  cer: number | null;
  cer_ci: number[] | null;
  cer_control: number | null;
  cer_missing: string | null;
}

export type AnyMeasure = Measure | LegacyMeasure;

/** True for a format 9 measure, which states its status, reader and figures with their sources. */
export const isMeasure = (m: AnyMeasure): m is Measure => "status" in m;

/** Why a measure has no character error rate, as the release states it; null when it has one or gives no reason. */
export const cerMissing = (m: AnyMeasure): string | null =>
  m.cer !== null ? null : isMeasure(m) ? (m.missing.cer ?? null) : m.cer_missing;

export interface Precision {
  value: number;
  ci: number[];
  n: number;
  what: string;
}

export interface Coverage {
  considered: number;
  drafted: number;
  withheld: Record<string, number>;
  edited_since: number;
  sample: { n: number; seed: string; proveniences: string[]; of: number } | null;
}

interface FactsInfo {
  support: number;
  purity: number;
  distance: number;
  why: string;
  lexicon_values: number;
  labelled_values: number;
  unjudged_year_facts: number;
}

interface Rate {
  value: number;
  ci: number[];
}

interface PoolRecall {
  pool_texts: number;
  tablets: number;
  recall_at_1: Rate;
  recall_at_5: Rate;
  ceiling_at_1: Rate;
}

interface LengthRecall {
  length: string;
  share_of_drafts: number;
  tablets: number;
  recall_at_1: Rate;
}

interface Difference {
  cause: string;
  tablets: number;
  recall_at_1_diff: Rate;
}

interface Matching {
  excluded: Record<string, string>;
  every_provenience: PoolRecall;
  shipped: PoolRecall;
  by_length: LengthRecall[];
  val_tablets: number;
  val_recall_at_1: Rate;
  paired: Difference;
  spread: Difference[];
  no_edition_threshold: number;
  no_edition_found: number;
  no_edition_false_match: number;
  summary: string;
}

export interface PeriodInfo {
  period: string;
  /** The reading model, named for readers with its version date. */
  model: string;
  drafts_read: string | null;
  sign_only_reason?: string | null;
  words: null | { model: string; model_sha1: string; written: string };
  measured: Record<string, AnyMeasure>;
  calibration: Calibration | null;
  doubt: Doubt | null;
  line_threshold: null | { value: number; applies_to: "line_conf"; source: string };
  sign_precision: Precision | null;
  facts: Record<string, Precision> | null;
  facts_info: FactsInfo | null;
  matching: Matching | null;
  coverage: Coverage;
}

export interface SourceSnapshot {
  name: string;
  kind: "cdli" | "ebl";
  date: string;
  files: { name: string; bytes: number; sha256: string }[];
  texts: number;
}

export interface FileEntry {
  bytes: number;
  sha256: string;
  rows: number | null;
}

export interface ReleaseInfo {
  format: typeof RELEASE_FORMAT | typeof ENVELOPE_FORMAT | typeof COVERAGE_FORMAT | typeof PHOTO_FORMAT | typeof SIGN_ONLY_FORMAT | typeof FRAME_FORMAT | typeof LEGACY_FORMAT;
  release: string;
  built: string;
  periods: Record<string, PeriodInfo>;
  sources: SourceSnapshot[];
  edited: {
    texts: Record<string, number>;
    tablets: number;
    scope: Record<string, { cdli_periods: string[]; cdli_proveniences: string[]; ebl_periods: string[]; ebl_sites: string[] }>;
  };
  signgrams: {
    format: string;
    shard_hash: string;
    shards: number;
    sizes: number[];
    grams: Record<string, number>;
    postings: Record<string, number>;
  };
  files: Record<string, FileEntry>;
  withheld_reasons: Record<string, string>;
}

export interface Face {
  surface: string;
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface TabletRow {
  tid: number;
  id: string;
  period: string;
  status: "drafted" | "withheld";
  withheld: string | null;
  release: string;
  model: string;
  designation: string | null;
  museum_no: string | null;
  catalogue_period: string | null;
  provenience: string | null;
  genre: string | null;
  collection: string | null;
  object_type: string | null;
  dates_referenced: string | null;
  envelope_photo?: EnvelopePhoto | null;
  photo_url: string | null;
  photo_page_url: string | null;
  photo_source: string | null;
  photo_credit: string | null;
  photo_cors: boolean | null;
  photo_sha256: string | null;
  photo_bytes: number | null;
  photo_read_width: number | null;
  photo_read_height: number | null;
  photo_max_side: number | null;
  faces: Face[] | null;
  /** Format 6 can retain text when the reading photo cannot be identified. */
  positions_withheld?: string | null;
  surface_coverage?: {
    edges: "recorded" | "not_assessed" | "unknown";
    surfaces: {
      surface: string;
      state: "text" | "empty" | "skipped" | "unavailable" | "catalogue" | "partial";
      lines: number;
    }[];
  } | null;
  edited: boolean;
  edition: string | null;
  cdli_url: string | null;
  ebl_url: string | null;
  n_lines: number;
  n_lines_included: number;
  n_signs: number;
  mean_sign_p: number | null;
  words_withheld: string | null;
}

export interface LineRow {
  tid: number;
  line: number;
  surface: string;
  column: string;
  label: string;
  signs: string[];
  sign_p: number[] | null;
  /** The signs the draft edition marks "?". */
  sign_doubt: boolean[] | null;
  line_p: number | null;
  line_conf: number;
  included: boolean;
  /** Absent only in format 3, where calibration cannot be verified. */
  position_frame?: "photo" | "raw" | null;
  sign_x: number[] | null;
  sign_y: number[] | null;
}

export interface WordRow {
  tid: number;
  line: number;
  word: number;
  reading: string;
  signs: number[];
}

/** A drafted tablet's draft edition in C-ATF. */
export interface EditionRow {
  tid: number;
  atf: string;
  lines: number;
  doubtful: number;
}

export type FactKind = "year" | "month" | "commodity";

export interface FactRow {
  tid: number;
  line: number;
  kind: FactKind;
  quantity: string[];
  value: string[];
  start: number;
  end: number;
  p: number;
}

export interface EditedRow {
  tid: number;
  edition: string;
  cdli_url: string | null;
  ebl_ids: string[];
  ebl_urls: string[];
  lines_from: string;
  designation: string | null;
  museum_no: string | null;
  period: string | null;
  provenience: string | null;
  genre: string | null;
  collection: string | null;
  cdli_id: string | null;
  n_lines: number;
  n_signs: number;
}

export interface EditedLineRow {
  tid: number;
  line: number;
  surface: string;
  column: string;
  label: string;
  n_signs: number;
}

export interface SignKeyRow {
  reading: string;
  reading_unicode: string;
  sign: string;
}

export interface ShardHead {
  format: string;
  n: number;
  shard: string;
  postings: number;
  grams: Record<string, [number, number]>;
}

/** The tables of a release, keyed by their file name. */
export interface Tables {
  "tablets.parquet": TabletRow[];
  "lines.parquet": LineRow[];
  "words.parquet": WordRow[];
  "editions.parquet": EditionRow[];
  "facts.parquet": FactRow[];
  "edited.parquet": EditedRow[];
  "edited_lines.parquet": EditedLineRow[];
  "signkeys.parquet": SignKeyRow[];
}

export const TABLE_FILES = [
  "tablets.parquet",
  "lines.parquet",
  "words.parquet",
  "editions.parquet",
  "facts.parquet",
  "edited.parquet",
  "edited_lines.parquet",
  "signkeys.parquet",
] as const satisfies readonly (keyof Tables)[];

export const SHARD_SCHEMA_KEY = "signgrams/<n>/<hh>.bin (head)";
export const GRAM_SIZES = [1, 2, 3] as const;

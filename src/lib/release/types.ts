// The release contract, format "cuneiform-explorer-release-2": one type per file, field for field as the release's
// schema.json states it (contracts/release-2.schema.json is the copy these types were written from; read.ts
// refuses a release whose schema differs from it, so a change to the contract stops the build here first).

export const RELEASE_FORMAT = "cuneiform-explorer-release-2";
export const GRAMS_FORMAT = "cuneiform-explorer-grams-1";

export interface Calibration {
  version: string;
  finding: string;
  fitted_on: string;
  why: string;
  n_signs: number;
  /** Bin upper edges of the raw confidence. */
  edges: number[];
  /** P(right) per bin. */
  p: number[];
}

export interface Measure {
  set: string;
  role: string;
  run: string;
  model: string;
  of_record: boolean;
  why: string | null;
  finding: string | null;
  tablets: number;
  sign_p: number;
  sign_r: number;
  sign_f1: number;
  ser_version: string;
  ser: number;
  ser_ci: number[];
  ser_control: number;
  cer_version: string | null;
  cer: number | null;
  cer_ci: number[] | null;
  cer_control: number | null;
  cer_word_model: string | null;
  cer_missing: string | null;
}

export interface Precision {
  value: number;
  ci: number[];
  n: number;
  run: string;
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
  definition: string;
  year_version: string;
  support: number;
  purity: number;
  distance: number;
  tuned_on: string;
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
  runs: string[];
  cause: string;
  tablets: number;
  recall_at_1_diff: Rate;
}

interface Matching {
  record: string;
  run: string;
  excluded: Record<string, string>;
  every_provenience: PoolRecall;
  shipped: PoolRecall;
  by_length: LengthRecall[];
  val_run: string;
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
  run: string;
  run_written: string | null;
  model: string;
  reader: string;
  words: { model: string; model_sha1: string; kind: string; written: string };
  gold_parse: string;
  measured: Record<string, Measure>;
  calibration: Calibration;
  line_threshold: { value: number; applies_to: "line_conf"; source: string };
  sign_precision: Precision;
  facts: Record<string, Precision> | null;
  facts_info: FactsInfo | null;
  matching: Matching | null;
  coverage: Coverage;
}

export interface SourceSnapshot {
  name: string;
  kind: "cdli" | "ebl";
  date: string;
  files: { path: string; bytes: number; sha256: string }[];
  texts: number;
}

export interface FileEntry {
  bytes: number;
  sha256: string;
  rows: number | null;
}

export interface ReleaseInfo {
  format: typeof RELEASE_FORMAT;
  release: string;
  built: string;
  code_state: Record<string, unknown>;
  config: { path: string; sha256: string };
  periods: Record<string, PeriodInfo>;
  sources: SourceSnapshot[];
  edited: {
    parse_version: string;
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
  run: string;
  designation: string | null;
  museum_no: string | null;
  catalogue_period: string | null;
  provenience: string | null;
  genre: string | null;
  collection: string | null;
  object_type: string | null;
  dates_referenced: string | null;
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
  sign_p: number[];
  line_p: number;
  line_conf: number;
  included: boolean;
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
  "facts.parquet": FactRow[];
  "edited.parquet": EditedRow[];
  "edited_lines.parquet": EditedLineRow[];
  "signkeys.parquet": SignKeyRow[];
}

export const TABLE_FILES = [
  "tablets.parquet",
  "lines.parquet",
  "words.parquet",
  "facts.parquet",
  "edited.parquet",
  "edited_lines.parquet",
  "signkeys.parquet",
] as const satisfies readonly (keyof Tables)[];

export const SHARD_SCHEMA_KEY = "signgrams/<n>/<hh>.bin (head)";
export const GRAM_SIZES = [1, 2, 3] as const;

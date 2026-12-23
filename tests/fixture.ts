// A small synthetic release, written into a folder for the tests: two read tablets and one withheld, three edited
// texts, their sign, pair and triple shards, release.json with every file's size and SHA-256, and the contract's schema.json.
// makeRelease(dir, edit) lets a test change the parts before they are written, so each check can be broken alone.
import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { parquetWriteBuffer } from "hyparquet-writer";
import { encodeShard, gramsOf, shardOf, type Posting } from "../src/lib/release/shards";
import {
  GRAM_SIZES, isMeasure, isStated, POLICY_FORMAT, RELEASE_FORMAT, type LegacyMeasure, type Measure, type Measure9, type ReleaseInfo, type Tables,
} from "../src/lib/release/types";

type Col = "int" | "double" | "string" | "bool" | "string[]" | "double[]" | "int[]" | "bool[]" | "faces" | "coverage" | "envelope" | "advisories";

const COLUMNS: Record<keyof Tables, Record<string, Col>> = {
  "tablets.parquet": {
    tid: "int", id: "string", period: "string", status: "string", withheld: "string", release: "string", model: "string",
    designation: "string", museum_no: "string", catalogue_period: "string", provenience: "string",
    genre: "string", collection: "string", object_type: "string", dates_referenced: "string", photo_url: "string",
    photo_page_url: "string", photo_source: "string", photo_credit: "string", photo_display: "string", photo_display_basis: "string", photo_licence: "string", photo_licence_url: "string", photo_cors: "bool", photo_sha256: "string",
    photo_bytes: "int", photo_read_width: "int", photo_read_height: "int", photo_max_side: "int", faces: "faces", positions_withheld: "string", surface_coverage: "coverage", advisories: "advisories", envelope_photo: "envelope",
    edited: "bool", edition: "string", cdli_url: "string", ebl_url: "string", n_lines: "int", n_lines_included: "int", n_signs: "int",
    mean_sign_p: "double", words_withheld: "string",
  },
  "lines.parquet": {
    tid: "int", line: "int", surface: "string", column: "string", label: "string", signs: "string[]",
    sign_p: "double[]", sign_doubt: "bool[]", line_p: "double", line_conf: "double", included: "bool", position_frame: "string", sign_x: "double[]", sign_y: "double[]",
  },
  "words.parquet": { tid: "int", line: "int", word: "int", reading: "string", signs: "int[]" },
  "editions.parquet": { tid: "int", atf: "string", lines: "int", doubtful: "int" },
  "facts.parquet": {
    tid: "int", line: "int", kind: "string", quantity: "string[]", value: "string[]", start: "int", end: "int", p: "double",
  },
  "edited.parquet": {
    tid: "int", edition: "string", lines_from: "string", cdli_url: "string", ebl_ids: "string[]", ebl_urls: "string[]", designation: "string", museum_no: "string",
    period: "string", provenience: "string", genre: "string", collection: "string", cdli_id: "string", n_lines: "int",
    n_signs: "int",
  },
  "signkeys.parquet": { reading: "string", reading_unicode: "string", sign: "string" },
  "edited_lines.parquet": { tid: "int", line: "int", surface: "string", column: "string", label: "string", n_signs: "int" },
};

const LEAF: Record<string, object> = {
  int: { type: "INT64" },
  double: { type: "DOUBLE" },
  string: { type: "BYTE_ARRAY", converted_type: "UTF8" },
  bool: { type: "BOOLEAN" },
};

function schemaOf(name: string, col: Col): object[] {
  const list = (element: object) => [
    { name, repetition_type: "OPTIONAL", num_children: 1, converted_type: "LIST" },
    { name: "list", repetition_type: "REPEATED", num_children: 1 },
    { name: "element", repetition_type: "OPTIONAL", ...element },
  ];
  if (col === "envelope") {
    return [
      { name, repetition_type: "OPTIONAL", num_children: 12 },
      ...["url", "page_url", "source", "credit", "sha256", "display", "display_basis", "licence", "licence_url"].flatMap((key) => schemaOf(key, "string")),
      ...["bytes", "width", "height"].flatMap((key) => schemaOf(key, "int")),
    ];
  }
  if (col === "advisories") {
    return [
      ...list({ num_children: 4 }),
      ...["surface", "kind", "status"].flatMap((k) => schemaOf(k, "string")),
      { name: "evidence", repetition_type: "OPTIONAL", num_children: 7 },
      ...["tokens", "boxes", "signs", "min_boxes"].map((k) => ({ name: k, repetition_type: "OPTIONAL", type: "INT32" })),
      ...schemaOf("top_share", "double"), ...schemaOf("score_threshold", "double"), ...schemaOf("unchecked", "string"),
    ];
  }
  if (col === "coverage") {
    return [
      { name, repetition_type: "OPTIONAL", num_children: 2 },
      ...schemaOf("edges", "string"),
      { name: "surfaces", repetition_type: "OPTIONAL", num_children: 1, converted_type: "LIST" },
      { name: "list", repetition_type: "REPEATED", num_children: 1 },
      { name: "element", repetition_type: "OPTIONAL", num_children: 3 },
      ...schemaOf("surface", "string"), ...schemaOf("state", "string"), { name: "lines", repetition_type: "OPTIONAL", type: "INT32" },
    ];
  }
  if (col === "faces") {
    return [
      ...list({ num_children: 5 }),
      { name: "surface", repetition_type: "OPTIONAL", ...LEAF.string },
      ...["x", "y", "w", "h"].map((k) => ({ name: k, repetition_type: "OPTIONAL", ...LEAF.double })),
    ];
  }
  if (col.endsWith("[]")) return list(LEAF[col.slice(0, -2)]!);
  return [{ name, repetition_type: "OPTIONAL", ...LEAF[col] }];
}

function parquet(file: keyof Tables, rows: Record<string, unknown>[]): Uint8Array {
  const cols = Object.entries(COLUMNS[file]).filter(([name]) => !["position_frame", "positions_withheld", "surface_coverage", "advisories", "envelope_photo", "photo_display", "photo_display_basis", "photo_licence", "photo_licence_url"].includes(name) || rows.some((row) => name in row));
  function big(v: unknown, col: Col): unknown {
    if (col === "envelope" && v) {
      const obj = v as Record<string, unknown>;
      return { ...obj, ...Object.fromEntries(["bytes", "width", "height"].map((k) => [k, BigInt(obj[k] as number)])) };
    }
    return v === null ? null : col === "int" ? BigInt(v as number) : col === "int[]" ? (v as number[]).map(BigInt) : v;
  }
  return new Uint8Array(
    parquetWriteBuffer({
      columnData: cols.map(([name, col]) => ({ name, data: rows.map((r) => big(r[name] ?? null, col)) })),
      schema: [{ name: "root", num_children: cols.length }, ...cols.flatMap(([n, c]) => schemaOf(n, c))] as never,
    }),
  );
}

const tablet = (over: Record<string, unknown>) => ({
  period: "ur3", status: "drafted", withheld: null, release: "t0", model: "the reading model, version 2026-11-22", designation: null,
  museum_no: null, catalogue_period: "Ur III", provenience: "Nippur (mod. Nuffar)", genre: "Administrative",
  collection: "Penn Museum", object_type: "tablet", dates_referenced: null, photo_url: "https://photos.invalid/p.jpg",
  photo_page_url: "https://photos.invalid/p", photo_source: "CDLI", photo_credit: "Test photographer", photo_cors: false,
  photo_display: "inline", photo_display_basis: "Verified caption for this image",
  photo_licence: "CC0-1.0", photo_licence_url: "https://creativecommons.org/publicdomain/zero/1.0/",
  photo_sha256: "a".repeat(64), photo_bytes: 1000, photo_read_width: 1000, photo_read_height: 2000, photo_max_side: null,
  faces: null, positions_withheld: null, surface_coverage: null, edited: false, edition: null, cdli_url: null, ebl_url: null, words_withheld: null, ...over,
});

/** All 64 damage masks. The first visible six-sign run spans slots 29..34 across a bitset word. */
export function damagedEdition() {
  const slots = "MU USZ _ SA DU".split(" ").concat(Array<string>(24).fill("_"));
  const run = ["MU", "USZ", "SA", "DU", "KI", "LU"];
  for (let mask = 0; mask < 64; mask++) {
    slots.push(...run.map((s, i) => (mask & (1 << i)) ? "_" : s), "_");
  }
  slots.push(...run);
  const pairs: Record<string, Posting[]> = {};
  for (const [pos, sign] of slots.entries()) {
    const next = slots[pos + 1];
    if (next && sign !== "_" && next !== "_") (pairs[sign + " " + next] ??= []).push({ tid: 3, line: 0, pos });
  }
  return { slots, pairs };
}

/** The edited texts' signs: the release carries only their n-grams, so the fixture keeps them here. */
export const EDITED_SIGNS: Record<number, string[][]> = {
  3: [["MU", "USZ", "SA", "DU"]],
  4: [["KI", "MU", "USZ", "SA"]],
  5: [["MU", "USZ", "SA"], ["LU", "SZE", "GUR"]],
};

export const TEST_LINES = "Whole lines and numeral signs are counted on validation readings only; none were counted on these test tablets.";
export const NO_SCRIPTS = "No source records the scripts of these tablets.";

/** A format 10 measure: Ur III's final test with a character error rate and catalogue languages, no line or numeral
 * counts (test readings are not counted) and no scripts; OVER changes any field. */
export const measure = (over: Partial<Measure> = {}): Measure => ({
  label: "held-out test tablets", role: "test", status: "final_test", frozen_set: true, why: null,
  model: "the reading model, version 2026-11-22", decoder: "beam search with the sign language model",
  same_model_as_drafts: true, same_decoder_as_drafts: true, set_tablets: 10, excluded: 0, excluded_reasons: {}, eligible: 10,
  unavailable: 0, unavailable_reasons: {}, scored: 10,
  sign_p: 0.9, sign_r: 0.8, sign_f1: 0.85, ser: 0.3, ser_ci: [0.25, 0.35], ser_control: 1.1,
  cer: 0.2, cer_ci: [0.15, 0.25], cer_control: 0.9, lines: null, numerals: null,
  languages: { counts: { Sumerian: 9 }, no_language: 1, not_in_catalogue: 0 }, scripts: null,
  sources: {
    sign: "Sign scores of the test reading.", model: "Settings of the test reading.", decoder: "Settings of the test reading.",
    cer: "Word scores of the test reading.", languages: "The catalogue of the release's source snapshot.",
  },
  missing: { lines: TEST_LINES, numerals: TEST_LINES, scripts: NO_SCRIPTS },
  ...over,
});

/** Turns every measure of the release into the shape of formats 3 to 8, for reading an earlier format. */
export function legacyMeasures({ info }: Parts) {
  for (const p of Object.values(info.periods)) {
    p.measured = Object.fromEntries(Object.entries(p.measured).map(([k, m]): [string, LegacyMeasure] => {
      if (!isStated(m)) return [k, m];
      const { label, role, why, sign_p, sign_r, sign_f1, ser, ser_ci, ser_control, cer, cer_ci, cer_control } = m;
      const tablets = isMeasure(m) ? m.scored : m.tablets;
      return [k, { label, role, why, tablets, sign_p, sign_r, sign_f1, ser, ser_ci, ser_control, cer, cer_ci, cer_control, cer_missing: m.missing.cer ?? null }];
    }));
  }
}

/** A format 10 measure in the shape of format 9: excluded and unavailable tablets become refusals, numerals lose
 * their kind (format 9 gave the predicted count always). */
export function measure9(m: Measure): Measure9 {
  const dropped = new Set(["scored", "excluded", "excluded_reasons", "eligible", "unavailable", "unavailable_reasons", "numerals"]);
  const rest = Object.fromEntries(Object.entries(m).filter(([k]) => !dropped.has(k)));
  const { numerals } = m;
  return {
    ...(rest as Omit<Measure9, "tablets" | "refusals" | "numerals">), tablets: m.scored,
    refusals: { ...m.excluded_reasons, ...m.unavailable_reasons },
    numerals: numerals && { references: numerals.references, matches: numerals.matches, predicted: numerals.predicted ?? 0, precision: numerals.precision },
  };
}

export interface Parts {
  info: ReleaseInfo;
  tables: { [K in keyof Tables]: Record<string, unknown>[] };
  schema: Record<string, unknown>;
  /** Other files the release lists, such as its NOTICE.md, by name. */
  extra?: Record<string, string>;
  /** A second-spelling family (signgrams-alt/) for PERIOD: per edited tid, its differing lines' second-spelling signs
   * by line, and SAME, its lines that read the same in both; EXTRA: postings added as they stand (tid, line, pos,
   * gram), to test the reader's checks. */
  alt?: { period: string; lines: Record<number, Record<number, string[]>>; same: Record<number, number[]>; extra?: [number, number, number, string][] };
}

/** A second spelling for two Ur III editions: 4's line "KI MU USZ SA" with its first and last signs renamed, and 5's
 * second line "LU SZE GUR" with its first two, so that edition also holds MU USZ in the second spelling only; 5's
 * first line "MU USZ SA" reads the same in both. */
export function altSpelling(p: Parts) {
  p.alt = { period: "ur3", lines: { 4: { 0: ["HI", "MU", "USZ", "U"] }, 5: { 1: ["MU", "USZ", "GUR"] } }, same: { 5: [0] } };
}

export function defaultParts(): Parts {
  const lines = [
    { tid: 0, line: 0, surface: "obverse", column: "0", label: "1", signs: ["MU", "USZ", "SA", "KI"], sign_p: [0.97, 0.92, 0.85, 0.7], line_p: 0.86, included: true, sign_x: [300, 400, 500, 600], sign_y: [1200, 1200, 1200, 1200] },
    { tid: 0, line: 1, surface: "obverse", column: "0", label: "2", signs: ["SZE", "GUR", "LUGAL"], sign_p: [0.9, 0.96, 0.98], line_p: 0.95, included: true, sign_x: null, sign_y: null },
    { tid: 0, line: 2, surface: "reverse", column: "0", label: "1", signs: ["A", "MU", "USZ"], sign_p: [0.7, 0.72, 0.75], line_p: 0.72, included: false, sign_x: null, sign_y: null },
    { tid: 1, line: 0, surface: "obverse", column: "0", label: "1", signs: ["MU", "USZ", "SA"], sign_p: [0.6, 0.9, 0.9], line_p: 0.8, included: true, sign_x: null, sign_y: null },
    { tid: 1, line: 1, surface: "obverse", column: "0", label: "2", signs: ["LU", "SZE", "GUR"], sign_p: [0.95, 0.95, 0.9], line_p: 0.93, included: true, sign_x: null, sign_y: null },
  ];
  const editedText = EDITED_SIGNS;
  const signsOf = (tid: number) => lines.filter((l) => l.tid === tid).flatMap((l) => l.signs).length;
  const tablets = [
    tablet({ tid: 0, id: "P100001", faces: [
      { surface: "obverse", x: 100, y: 100, w: 800, h: 800 },
      { surface: "reverse", x: 100, y: 1100, w: 800, h: 800 },
    ], surface_coverage: { edges: "recorded", surfaces: [
      { surface: "obverse", state: "text", lines: 2 }, { surface: "reverse", state: "text", lines: 1 },
      { surface: "bottom", state: "skipped", lines: 0 },
    ] }, n_lines: 3, n_lines_included: 2, n_signs: signsOf(0), mean_sign_p: 0.85 }),
    tablet({ tid: 1, id: "P100002", photo_display: "link", photo_display_basis: "No verified caption",
      photo_credit: null, photo_licence: null, photo_licence_url: null, positions_withheld: "The photo used for this reading could not be identified.", edited: true, edition: "P100002", cdli_url: "https://cdli.invalid/P100002", n_lines: 2, n_lines_included: 2, n_signs: signsOf(1), mean_sign_p: 0.86 }),
    tablet({ tid: 2, id: "P100003", status: "withheld", withheld: "no_lines", n_lines: 0, n_lines_included: 0, n_signs: 0, mean_sign_p: null }),
  ];
  const ed = (tid: number, source: string, id: string, cdli_id: string | null) => ({
    tid, edition: cdli_id ?? id, lines_from: `${source}:${id}`,
    cdli_url: cdli_id ? `https://cdli.invalid/${cdli_id}` : null,
    ebl_ids: source === "ebl" ? [id] : [], ebl_urls: source === "ebl" ? [`https://ebl.invalid/${id}`] : [],
    designation: null, museum_no: null, period: tid === 3 ? "Old Babylonian" : "Ur III",
    provenience: "Nippur", genre: "Administrative", collection: null, cdli_id,
    n_lines: editedText[tid]!.length, n_signs: editedText[tid]!.flat().length,
  });
  const contract = JSON.parse(readFileSync(join(import.meta.dirname, "../contracts/release-11.schema.json"), "utf8")) as Record<string, unknown>;
  const info = {
    format: POLICY_FORMAT, inline_licences: ["CC0-1.0"], overlay_credit: "Approximate overlays by Cuneiform Explorer.", release: "t0", built: "2026-12-01T10:00:00",
    periods: {
      ur3: {
        sign_only_reason: null, period: "Ur III", model: "the reading model, version 2026-11-22", drafts_read: null,
        words: { model: "the word model, version 2026-11-29", model_sha1: "00", written: "2026-12-01" },
        measured: { test: measure() },
        calibration: { method: "isotonic regression", why: "w", n_signs: 100, edges: [0.5, 1], p: [0.7, 0.95] },
        doubt: { below: 0.5, share: 0.2, n_signs: 100 },
        line_threshold: { value: 0.6, applies_to: "line_conf", source: "s" },
        sign_precision: { value: 0.9, ci: [0.88, 0.92], n: 100, what: "Sign precision" },
        facts: { commodity: { value: 0.9, ci: [0.85, 0.95], n: 50, what: "Commodity precision" } },
        facts_info: null, matching: null,
        coverage: { considered: 3, drafted: 2, withheld: { no_lines: 1 }, edited_since: 1, sample: null },
      },
    },
    sources: [{ name: "cdli-x", kind: "cdli", date: "2026-11-26T20:49:12", files: [], texts: 2 }],
    edited: { texts: { cdli: 3, ebl: 1 }, tablets: 3, scope: {} },
    signgrams: { format: "cuneiform-explorer-grams-1", shard_hash: "sha1-first-byte", shards: 256, sizes: [], grams: {}, postings: {} },
    files: {},
    withheld_reasons: { no_lines: "the reader found no line of text on the photo" },
  } as unknown as ReleaseInfo;
  return {
    info,
    schema: contract,
    tables: {
      "tablets.parquet": tablets,
      "lines.parquet": lines.map((line) => ({ ...line, position_frame: line.sign_x ? "photo" : null, sign_doubt: line.sign_p.map((p) => p < 0.71), line_conf: line.included ? 0.8 : 0.4 })),
      // Both drafted tablets have words, so each has an edition, marking "?" on as many signs as its lines.
      "editions.parquet": [
        { tid: 0, atf: "&P100001 = P100001\n@tablet\n@obverse\n1. mu usz-sa ki\n2. sze gur\n@reverse\n1. a? mu usz\n", lines: 3, doubtful: 2 },
        { tid: 1, atf: "&P100002 = P100002\n@tablet\n@obverse\n1. mu? usz sa\n2. udu niga gur\n", lines: 2, doubtful: 1 },
      ],
      "words.parquet": [
        { tid: 0, line: 0, word: 0, reading: "mu", signs: [0] },
        { tid: 0, line: 0, word: 1, reading: "usz-sa", signs: [1, 2] },
        { tid: 0, line: 0, word: 2, reading: "ki", signs: [3] },
        { tid: 0, line: 1, word: 0, reading: "sze", signs: [0] },
        { tid: 0, line: 1, word: 1, reading: "gur", signs: [1] },
        { tid: 1, line: 1, word: 0, reading: "udu", signs: [0] },
        { tid: 1, line: 1, word: 1, reading: "niga", signs: [1] },
      ],
      "facts.parquet": [{ tid: 0, line: 1, kind: "commodity", quantity: [], value: ["SZE"], start: 0, end: 1, p: 0.9 }],
      "edited.parquet": [ed(3, "cdli", "P200002", "P200002"), ed(4, "ebl", "BM.1", "P200001"), ed(5, "cdli", "P100002", "P100002")],
      "signkeys.parquet": [{ reading: "sze", reading_unicode: "?e", sign: "SZE" }],
      "edited_lines.parquet": Object.entries(editedText).flatMap(([tid, ls]) =>
        ls.map((signs, line) => ({ tid: Number(tid), line, surface: "obverse", column: "0", label: String(line + 1), n_signs: signs.length })),
      ),
    },
  };
}

const sha256 = (b: Uint8Array) => createHash("sha256").update(b).digest("hex");

/** Writes the 256 shards of N-grams of TEXTS into FILES under FAMILY; returns their gram and posting counts. */
async function addShards(n: number, texts: [number, number, string[]][], files: Map<string, Uint8Array>, family = "signgrams",
  extra: [number, number, number, string][] = []) {
  const byShard = new Map<string, Record<string, Posting[]>>();
  const placed = texts.flatMap(([tid, line, signs]) => gramsOf(signs, n).map(([pos, gram]): [number, number, number, string] => [tid, line, pos, gram]));
  for (const [tid, line, pos, gram] of [...placed, ...extra.filter((e) => e[3].split(" ").length === n)]) {
    const hh = await shardOf(gram);
    const shard = byShard.get(hh) ?? {};
    (shard[gram] ??= []).push({ tid, line, pos });
    byShard.set(hh, shard);
  }
  let grams = 0;
  let postings = 0;
  for (let k = 0; k < 256; k++) {
    const hh = k.toString(16).padStart(2, "0");
    const g = byShard.get(hh) ?? {};
    grams += Object.keys(g).length;
    postings += Object.values(g).reduce((a, ps) => a + ps.length, 0);
    files.set(`${family}/${n}/${hh}.bin`, encodeShard(n, hh, g));
  }
  return { grams, postings };
}

/** Writes the first-spelling family of TEXTS into FILES and its counts into INFO (unless a test set them). */
async function addFirst(texts: [number, number, string[]][], info: ReleaseInfo, files: Map<string, Uint8Array>) {
  for (const n of GRAM_SIZES) {
    const { grams, postings } = await addShards(n, texts, files);
    info.signgrams.grams[String(n)] ??= grams;
    info.signgrams.postings[String(n)] ??= postings;
  }
}

/** Writes PARTS' second-spelling family and its info.json into FILES. */
async function addAlt(alt: NonNullable<Parts["alt"]>, files: Map<string, Uint8Array>) {
  const texts = Object.entries(alt.lines).flatMap(([tid, ls]) =>
    Object.entries(ls).map(([line, signs]): [number, number, string[]] => [Number(tid), Number(line), signs]));
  const info = { shards_format: "cuneiform-explorer-grams-1", periods: [alt.period],
    lines: { [alt.period]: { differing: texts.length, indexed: texts.length, first_spelling_only: 0, unaligned_texts: 0 } },
    grams: {} as Record<string, number>, postings: {} as Record<string, number>, bytes: {} as Record<string, number> };
  for (const n of GRAM_SIZES) {
    const counts = await addShards(n, texts, files, "signgrams-alt", alt.extra);
    info.grams[String(n)] = counts.grams;
    info.postings[String(n)] = counts.postings;
    info.bytes[String(n)] = [...files].filter(([f]) => f.startsWith(`signgrams-alt/${n}/`)).reduce((a, [, b]) => a + b.byteLength, 0);
  }
  files.set("signgrams-alt/info.json", new TextEncoder().encode(JSON.stringify(info)));
  files.set("signgrams-alt/same-lines.json", new TextEncoder().encode(JSON.stringify(alt.same)));
}

/** Writes a release into DIR; EDIT may change the parts first. Returns DIR. */
export function signOnlySecond({ info, tables }: Parts) {
  const reason = "Sign confidence has not been calibrated for this period.";
  const first = info.periods.ur3!;
  first.coverage = { ...first.coverage, considered: 2, drafted: 1, edited_since: 0 };
  info.periods.oa = {
    period: "Old Assyrian", model: first.model, drafts_read: null, sign_only_reason: reason,
    words: null, calibration: null, doubt: null, measured: {}, line_threshold: null, sign_precision: null,
    facts: null, facts_info: null, matching: null,
    coverage: { considered: 1, drafted: 1, edited_since: 1, withheld: {}, sample: null },
  };
  const t = tables["tablets.parquet"].find((x) => x.tid === 1)!;
  Object.assign(t, { period: "oa", catalogue_period: "Old Assyrian", n_lines_included: t.n_lines, mean_sign_p: null, words_withheld: "Sign readings only." });
  for (const l of tables["lines.parquet"]) if (l.tid === 1) {
    Object.assign(l, { included: true, line_p: null, sign_p: null, sign_doubt: null, sign_x: null, sign_y: null, position_frame: null });
  }
  tables["editions.parquet"] = tables["editions.parquet"].filter((e) => e.tid !== 1);
  tables["words.parquet"] = tables["words.parquet"].filter((w) => w.tid !== 1);
  tables["facts.parquet"] = tables["facts.parquet"].filter((f) => f.tid !== 1);
}

export function withAdvisories(parts: Parts): void {
  parts.info.format = RELEASE_FORMAT;
  parts.schema = JSON.parse(readFileSync(join(import.meta.dirname, "../contracts/release-12.schema.json"), "utf8")) as Parts["schema"];
  const rows = parts.tables["tablets.parquet"];
  rows[0]!.advisories = [
    { surface: "reverse", kind: "repeat", status: "flagged", evidence: { tokens: 3, top_share: 1 } },
    { surface: "bottom", kind: "missing_text", status: "unchecked", evidence: { unchecked: "surface_not_covered" } },
  ];
  rows[1]!.advisories = null;
  rows[2]!.advisories = [
    { surface: "obverse", kind: "missing_text", status: "flagged", evidence: { boxes: 12, min_boxes: 10, signs: 0, score_threshold: 0.3 } },
  ];
}

export async function makeRelease(dir: string, edit: (p: Parts) => void = () => {}): Promise<string> {
  const parts = defaultParts();
  edit(parts);
  if (parts.info.format !== RELEASE_FORMAT && parts.info.format !== POLICY_FORMAT) {
    delete parts.info.overlay_credit;
    delete parts.info.inline_licences;
    for (const row of parts.tables["tablets.parquet"]) {
      delete row.photo_display;
      delete row.photo_display_basis;
      delete row.photo_licence;
      delete row.photo_licence_url;
    }
  }
  const files = new Map<string, Uint8Array>();
  for (const [name, rows] of Object.entries(parts.tables)) files.set(name, parquet(name as keyof Tables, rows));
  const texts: [number, number, string[]][] = [
    ...(parts.tables["lines.parquet"] as { tid: number; line: number; signs: string[] }[]).map((l): [number, number, string[]] => [l.tid, l.line, l.signs]),
    ...Object.entries(EDITED_SIGNS).flatMap(([tid, ls]) => ls.map((s, line): [number, number, string[]] => [Number(tid), line, s])),
  ];
  await addFirst(texts, parts.info, files);
  if (parts.alt) await addAlt(parts.alt, files);
  files.set("schema.json", new TextEncoder().encode(JSON.stringify(parts.schema)));
  for (const [name, text] of Object.entries(parts.extra ?? {})) files.set(name, new TextEncoder().encode(text));
  for (const [name, bytes] of files) {
    const rows = name.endsWith(".parquet") ? parts.tables[name as keyof Tables].length : null;
    parts.info.files[name] ??= { bytes: bytes.byteLength, sha256: sha256(bytes), rows };
  }
  for (const [name, bytes] of files) {
    mkdirSync(dirname(join(dir, name)), { recursive: true });
    writeFileSync(join(dir, name), bytes);
  }
  writeFileSync(join(dir, "release.json"), JSON.stringify(parts.info));
  return dir;
}

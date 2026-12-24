import { mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test } from "vitest";
import { DECODER_STUDY, exactOfEligible, f1Pair, pair } from "../../src/lib/guide";
import { readRelease } from "../../src/lib/release/read";
import type { Measure } from "../../src/lib/release/types";
import {
  readerNote, NOT_FIXED_SET, NOT_IN_RELEASE, NOT_MEASURED, NOT_RELEASED_READER, NOT_REPORTED, NOT_STATED, scorecard,
} from "../../src/lib/scorecard";
import { legacyMeasures, makeRelease, measure, measure9, NO_SCRIPTS, signOnlySecond, TEST_LINES, type Parts } from "../fixture";

const mixed = async (edit: (p: Parts) => void = () => {}) =>
  (await readRelease(await makeRelease(mkdtempSync(join(tmpdir(), "scorecard-")), (p) => { signOnlySecond(p); edit(p); }))).info;

const VAL_LINES = "Counted on the validation reading's scorecard.";
const NO_DECODING = "The scored readings record no decoding settings.";

/** Old Assyrian's validation read: 147 scored of 150 eligible, three unavailable; lines and numeral signs counted; no
 * CER (sign only). */
const without = (o: Record<string, string>, key: string) => Object.fromEntries(Object.entries(o).filter(([k]) => k !== key));

const validation = (over: Partial<Measure> = {}) => measure({
  label: "validation tablets", role: "val", status: "validation", scored: 147, set_tablets: 150, eligible: 150, unavailable: 3,
  unavailable_reasons: { "No published transliteration of this tablet was available to score against.": 2, "Photo unreadable.": 1 },
  model: "an earlier reading model, version 2026-10-01", same_model_as_drafts: false, decoder: null, same_decoder_as_drafts: null,
  cer: null, cer_ci: null, cer_control: null,
  lines: { reference: 2835, omitted: 300, eligible: 2000, exact: 600 },
  numerals: { kind: "numeral_signs", references: 1033, matches: 584, predicted: 0, precision: null },
  languages: { counts: { Akkadian: 140 }, no_language: 5, not_in_catalogue: 2 },
  sources: { sign: "Sign scores of the validation reading.", model: "Settings of the validation reading.", lines: VAL_LINES, numerals: VAL_LINES, languages: "The catalogue." },
  missing: {
    decoder: NO_DECODING, same_decoder_as_drafts: NO_DECODING, cer: "Sign readings only: no words to score.",
    "numerals.precision": "The reader wrote no numeral sign on these tablets, so there is no numeral precision.", scripts: NO_SCRIPTS,
  },
  ...over,
});

test("a final test word period shows its figures, reader, languages and sources, and lists its missing reasons verbatim", async () => {
  const [ur3] = scorecard(await mixed());
  expect(ur3).toMatchObject({ key: "ur3", period: "Ur III", mode: "Words and signs" });
  expect(ur3!.rows).toEqual([{
    from: "release", set: "held-out test tablets", status: "Final test", tablets: 10, tabletsShown: "10 scored of 10 eligible", small: false,
    f1: "85.0%", ser: "30.0% (25.0–35.0%)", control: "110.0%", exact: NOT_MEASURED, omitted: null, numerals: NOT_MEASURED,
    numeralsWhat: null, notes: [], href: "/release/#measured-ur3",
    details: [
      { term: "Reader", value: "the reading model, version 2026-11-22" },
      { term: "Decoder", value: "beam search with the sign language model" },
      { term: "Tablets", value: "10 scored of 10 eligible (10 in the set; 0 excluded before reading; 0 unavailable)" },
      { term: "Figures computed on", value: "the 10 scored tablets" },
      { term: "Coverage of eligible tablets", value: "10/10 (100.0%)" },
      { term: "Character error rate (95% CI)", value: "20.0% (15.0–25.0%); wrong tablet 90.0%" },
      { term: "Languages (catalogue)", value: "Sumerian: 9 · no language: 1 · not in catalogue: 0" },
    ],
    sources: [
      { term: "Sign figures", value: "Sign scores of the test reading." },
      { term: "Reader", value: "Settings of the test reading." },
      { term: "Decoder", value: "Settings of the test reading." },
      { term: "Character error rate", value: "Word scores of the test reading." },
      { term: "Languages", value: "The catalogue of the release's source snapshot." },
    ],
  }]);
  // The two counts share one reason, so they are listed together; nothing hard-coded is added.
  expect(ur3!.missing).toEqual([
    "validation figures",
    `Whole lines (held-out test tablets): ${TEST_LINES}`,
    `Numerals (held-out test tablets): ${TEST_LINES}`,
    `Scripts (held-out test tablets): ${NO_SCRIPTS}`,
  ]);
});

test("a sign-only period's validation measure: scored of eligible with the unavailable, lines, numerals, no CER, not the released reader", async () => {
  const info = await mixed((p) => { p.info.periods.oa!.measured = { val: validation() }; });
  const [, oa] = scorecard(info);
  expect(oa).toMatchObject({ key: "oa", mode: "Signs only" });
  const [row, study] = oa!.rows;
  expect(row).toMatchObject({
    status: "Validation", tablets: 147, tabletsShown: "147 scored of 150 eligible", exact: "600 of 2,000 (30.0%)",
    omitted: "300 of 2,835 reference lines omitted", numerals: "584 of 1,033 (56.5%)", numeralsWhat: "numeral signs matched", notes: [],
  });
  expect(row!.status).not.toMatch(/test/i);
  expect(row!.details).toEqual([
    { term: "Reader", value: `an earlier reading model, version 2026-10-01 (${NOT_RELEASED_READER})` },
    { term: "Decoder", value: NO_DECODING },
    { term: "Tablets", value: "147 scored of 150 eligible (150 in the set; 0 excluded before reading; 3 unavailable)" },
    { term: "Figures computed on", value: "the 147 scored tablets" },
    { term: "Coverage of eligible tablets", value: "147/150 (98.0%)" },
    { term: "Unavailable", value: "2 tablets: No published transliteration of this tablet was available to score against. 1 tablet: Photo unreadable." },
    { term: "Numeral sign precision (count and unit as one sign, not verified amounts)", value: "The reader wrote no numeral sign on these tablets, so there is no numeral precision." },
    { term: "Languages (catalogue)", value: "Akkadian: 140 · no language: 5 · not in catalogue: 2" },
  ]);
  expect(row!.details.map((d) => d.term)).not.toContain("Character error rate (95% CI)");
  expect(study).toMatchObject({ from: "study", status: "Earlier study (validation)", tablets: 150, numerals: NOT_REPORTED, details: [], sources: [] });
  expect(oa!.missing).toEqual([
    "final test figures",
    "calibrated chance per sign",
    `Decoder (validation tablets): ${NO_DECODING}`,
    `Whether the decoder is the released readings' own (validation tablets): ${NO_DECODING}`,
    "Character error rate (validation tablets): Sign readings only: no words to score.",
    "Numeral precision (validation tablets): The reader wrote no numeral sign on these tablets, so there is no numeral precision.",
    `Scripts (validation tablets): ${NO_SCRIPTS}`,
  ]);
});

test("a sign-only period may not carry a character error rate", async () => {
  await expect(mixed((p) => {
    const v = validation();
    p.info.periods.oa!.measured = { val: validation({
      cer: 0.5, cer_ci: [0.4, 0.6], cer_control: 1, missing: without(v.missing, "cer"), sources: { ...v.sources, cer: "Word scores." },
    }) };
  })).rejects.toThrow(/inconsistent sign-only evidence/);
});

test("a historical figure on tablets outside a fixed set says so and gives no set count", async () => {
  const info = await mixed((p) => {
    p.info.periods.ur3!.measured.old = measure({
      label: "an earlier reading of other tablets", role: "", status: "historical", frozen_set: false, set_tablets: null, eligible: null, scored: 40,
      languages: { counts: { Sumerian: 40 }, no_language: 0, not_in_catalogue: 0 }, why: "Kept from the previous release.",
    });
  });
  const old = scorecard(info)[0]!.rows[1]!;
  expect(old).toMatchObject({ status: "Historical", tabletsShown: "40" });
  expect(old.notes).toEqual(["An earlier reading of other tablets: Kept from the previous release.", NOT_FIXED_SET]);
  // Only a historical figure may come from tablets outside a fixed set.
  await expect(mixed((p) => {
    p.info.periods.ur3!.measured.old = measure({ label: "x", role: "val", status: "validation", frozen_set: false, set_tablets: null, eligible: null });
  })).rejects.toThrow(/inconsistent set, excluded, eligible, unavailable and scored tablets/);
});

test("the scored, excluded and unavailable tablets must make up the fixed set, eligible being the set less the excluded", async () => {
  for (const over of [{ set_tablets: 151 }, { eligible: 149 }, { unavailable: 2 }, { excluded: 1 }]) {
    await expect(mixed((p) => { p.info.periods.oa!.measured = { val: validation(over) }; }))
      .rejects.toThrow(/inconsistent set, excluded, eligible, unavailable and scored tablets/);
  }
});

const HELD = "This tablet belongs to a held-out benchmark set, so it was left out before reading.";
const REFUSED = "The 2026 catalogue gives no object type for this tablet, so the read of live photos refused it.";
const GLYPHS = "No count of the reader's numerals is given. These figures are glyph recovery at reference numeric positions.";
const NO_PRECISION = "No numeral precision is given. These figures are glyph recovery at reference numeric positions.";

/** Late Babylonian's validation read as format 10 gives it: 150 in the set, 1 held out, 149 eligible, 2 unavailable,
 * 147 scored; numerals as glyph recovery at reference numeral positions, the reader's numerals withheld. */
const lb = () => validation({
  label: "Late Babylonian validation tablets", model: "the reading model, version 2026-12-18", same_model_as_drafts: true,
  set_tablets: 150, excluded: 1, excluded_reasons: { [HELD]: 1 }, eligible: 149, unavailable: 2, unavailable_reasons: { [REFUSED]: 2 },
  scored: 147, languages: { counts: { Akkadian: 90 }, no_language: 48, not_in_catalogue: 9 },
  numerals: { kind: "glyphs_at_reference_numerals", references: 5828, matches: 3235, predicted: null, precision: null },
  missing: { ...without(validation().missing, "numerals.precision"), "numerals.predicted": GLYPHS, "numerals.precision": NO_PRECISION },
});

test("Late Babylonian: 147 scored of 149 eligible, figures on the 147, coverage 147/149, glyphs at reference numeral positions", async () => {
  const info = await mixed((p) => { p.info.periods.oa!.measured = { val: lb() }; });
  const row = scorecard(info)[1]!.rows[0]!;
  expect(row).toMatchObject({
    status: "Validation", tablets: 147, tabletsShown: "147 scored of 149 eligible",
    numerals: "3,235 of 5,828 (55.5%)", numeralsWhat: "glyphs recovered at reference numeral positions",
  });
  expect(row.status).not.toMatch(/test/i);
  const d = Object.fromEntries(row.details.map((x) => [x.term, x.value]));
  expect(d).toMatchObject({
    Tablets: "147 scored of 149 eligible (150 in the set; 1 excluded before reading; 2 unavailable)",
    "Figures computed on": "the 147 scored tablets",
    "Coverage of eligible tablets": "147/149 (98.7%)",
    "Excluded before reading": `1 tablet: ${HELD}`,
    Unavailable: `2 tablets: ${REFUSED}`,
    "Numerals the reader wrote": GLYPHS,
    "Numeral precision": NO_PRECISION,
  });
  expect(row.details.map((x) => x.value).join(" ")).not.toMatch(/\b0(\.0)?%? of [0-9,]+ numeral/);
  expect(scorecard(info)[1]!.missing).toContain(`Numerals the reader wrote (Late Babylonian validation tablets): ${GLYPHS}`);
});

test("glyph recovery never carries a predicted count or precision, and its gaps need their reasons", async () => {
  const n = lb().numerals!;
  for (const numerals of [{ ...n, predicted: 0 }, { ...n, precision: 0 }]) {
    await expect(mixed((p) => { p.info.periods.oa!.measured = { val: lb() }; (p.info.periods.oa!.measured.val as Measure).numerals = numerals; }))
      .rejects.toThrow(/inconsistent numeral counts|missing must give a reason/);
  }
  await expect(mixed((p) => { p.info.periods.oa!.measured = { val: { ...lb(), missing: without(lb().missing, "numerals.predicted") } }; }))
    .rejects.toThrow(/missing must give a reason for exactly/);
});

test("a format 9 release stays readable: N of M with its refusals and numeral signs", async () => {
  const info = await mixed((p) => {
    p.schema = JSON.parse(readFileSync(join(import.meta.dirname, "../../contracts/release-9.schema.json"), "utf8")) as Parts["schema"];
    p.info.format = p.schema.format as typeof p.info.format;
    for (const period of Object.values(p.info.periods)) {
      period.measured = Object.fromEntries(Object.entries(period.measured).map(([k, m]) => [k, measure9(m as Measure)]));
    }
    p.info.periods.oa!.measured = { val: measure9(validation()) };
  });
  const row = scorecard(info)[1]!.rows[0]!;
  expect(row).toMatchObject({ tabletsShown: "147 of 150", numeralsWhat: "numeral signs matched" });
  expect(row.details).toContainEqual({
    term: "Not scored", value: "2 tablets: No published transliteration of this tablet was available to score against. 1 tablet: Photo unreadable.",
  });
});

test("a missing figure needs its reason, and a reason no figure; a null decoder shows its reason", async () => {
  const info = await mixed((p) => {
    p.info.periods.ur3!.measured.test = measure({
      decoder: null, same_decoder_as_drafts: null,
      sources: without(measure().sources, "decoder"),
      missing: { ...measure().missing, decoder: NO_DECODING, same_decoder_as_drafts: NO_DECODING },
    });
  });
  const [ur3] = scorecard(info);
  expect(ur3!.rows[0]!.details[1]).toEqual({ term: "Decoder", value: NO_DECODING });
  expect(ur3!.missing).toContain(`Decoder (held-out test tablets): ${NO_DECODING}`);
  await expect(mixed((p) => { p.info.periods.ur3!.measured.test = measure({ decoder: null }); }))
    .rejects.toThrow(/missing must give a reason for exactly decoder/);
  await expect(mixed((p) => { p.info.periods.ur3!.measured.test = measure({ missing: { ...measure().missing, cer: "No words." } }); }))
    .rejects.toThrow(/missing must give a reason for exactly lines, numerals, scripts/);
  await expect(mixed((p) => { p.info.periods.ur3!.measured.test = measure({ status: "validation" }); }))
    .rejects.toThrow(/a test measure must be a final_test figure/);
});

test("a release before format 9 keeps its role as status and the measures it never carried", async () => {
  const info = await mixed((p) => {
    p.schema = JSON.parse(readFileSync(join(import.meta.dirname, "../../contracts/release-8.schema.json"), "utf8")) as Parts["schema"];
    p.info.format = p.schema.format as typeof p.info.format;
    legacyMeasures(p);
  });
  const m = info.periods.ur3!.measured.test!;
  info.periods.ur3!.measured = { a: { ...m, role: " " }, test: m, b: { ...m, role: "historical", why: "Read by an earlier model." } };
  const [ur3] = scorecard(info);
  expect(ur3!.rows.map((r) => [r.status, r.tabletsShown, r.exact, r.numerals])).toEqual([
    [NOT_STATED, "10", NOT_IN_RELEASE, NOT_IN_RELEASE], ["Final test", "10", NOT_IN_RELEASE, NOT_IN_RELEASE], ["Historical", "10", NOT_IN_RELEASE, NOT_IN_RELEASE],
  ]);
  expect(ur3!.rows[2]!.notes).toEqual(["Held-out test tablets: Read by an earlier model."]);
  expect(ur3!.missing).toEqual(["validation figures", "exact and omitted lines", "numeral signs", "languages and scripts of the measured tablets"]);
});

test("small panels are flagged only against a given threshold; counts are always shown", async () => {
  const info = await mixed();
  expect(scorecard(info).flatMap((p) => p.rows.map((r) => [r.tablets, r.small]))).toEqual([[10, false], [150, false]]);
  expect(scorecard(info, 20).flatMap((p) => p.rows.map((r) => [r.tablets, r.small]))).toEqual([[10, true], [150, false]]);
});

test("the scorecard separates the release's ED III figure from the earlier decoder study", async () => {
  const info = await mixed();
  const val = validation({ model: "released reader", same_model_as_drafts: true, decoder: "beam", same_decoder_as_drafts: true });
  info.periods.ed3 = { ...info.periods.oa!, period: "Early Dynastic III", measured: { val } };
  const [current, earlier] = scorecard(info).find((p) => p.key === "ed3")!.rows;
  expect(current).toMatchObject({ from: "release", status: "Validation", exact: "600 of 2,000 (30.0%)" });
  expect(earlier).toMatchObject({ from: "study", status: "Earlier study (validation)", tablets: 150 });
  expect(earlier!.notes[1]).toMatch(/^Very limited line recovery/);
});

test("brief period tables flag a different or unverified decoder", () => {
  expect(readerNote(measure())).toBeNull();
  expect(readerNote(validation())).toBe("Different reading model.");
  expect(readerNote(measure({ same_decoder_as_drafts: false }))).toBe("Different decoder.");
  expect(readerNote(measure({ same_decoder_as_drafts: null }))).toBe("Decoder match unknown.");
  const missing = { same_decoder_as_drafts: "Image scale unavailable." };
  expect(readerNote(measure({ same_decoder_as_drafts: null, missing }))).toBe(
    "Same reader. Decoder settings unverified. Image scale unavailable.",
  );
});

test("the decoder study renders as the Limitations table did before it moved into guide.ts", () => {
  expect(DECODER_STUDY.map((r) => [r.code, f1Pair(r), exactOfEligible(r), pair(r.changed), pair(r.better)])).toEqual([
    ["oakk", "49.4% / 52.5%", "76 / 136 of 993 (7.7% / 13.7%)", "65 / 5", "112 / 28"],
    ["ed3", "16.3% / 19.5%", "4 / 19 of 2,407 (0.2% / 0.8%)", "15 / 0", "113 / 26"],
    ["oa", "70.7% / 74.9%", "514 / 851 of 2,835 (18.1% / 30.0%)", "361 / 24", "142 / 7"],
    ["lb", "56.1% / 60.8%", "77 / 132 of 1,005 (7.7% / 13.1%)", "59 / 4", "131 / 14"],
    ["ach", "74.1% / 78.8%", "168 / 307 of 1,041 (16.1% / 29.5%)", "146 / 7", "72 / 2"],
  ]);
});

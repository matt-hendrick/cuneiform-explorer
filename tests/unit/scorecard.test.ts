import { mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test } from "vitest";
import { DECODER_STUDY, exactOfEligible, f1Pair, pair } from "../../src/lib/guide";
import { readRelease } from "../../src/lib/release/read";
import type { Measure } from "../../src/lib/release/types";
import {
  ed3Lines, NOT_FIXED_SET, NOT_IN_RELEASE, NOT_MEASURED, NOT_RELEASED_READER, NOT_REPORTED, NOT_STATED, scorecard,
} from "../../src/lib/scorecard";
import { legacyMeasures, makeRelease, measure, NO_SCRIPTS, signOnlySecond, TEST_LINES, type Parts } from "../fixture";

const mixed = async (edit: (p: Parts) => void = () => {}) =>
  (await readRelease(await makeRelease(mkdtempSync(join(tmpdir(), "scorecard-")), (p) => { signOnlySecond(p); edit(p); }))).info;

const VAL_LINES = "Counted on the validation reading's scorecard.";
const NO_DECODING = "The scored readings record no decoding settings.";

/** Old Assyrian's validation read: 147 of 150 tablets, three refused; lines and numerals counted; no CER (sign only). */
const without = (o: Record<string, string>, key: string) => Object.fromEntries(Object.entries(o).filter(([k]) => k !== key));

const validation = (over: Partial<Measure> = {}) => measure({
  label: "validation tablets", role: "val", status: "validation", tablets: 147, set_tablets: 150,
  refusals: { "No published transliteration of this tablet was available to score against.": 2, "Photo unreadable.": 1 },
  model: "an earlier reading model, version 2026-10-01", same_model_as_drafts: false, decoder: null, same_decoder_as_drafts: null,
  cer: null, cer_ci: null, cer_control: null,
  lines: { reference: 2835, omitted: 300, eligible: 2000, exact: 600 },
  numerals: { references: 1033, matches: 584, predicted: 0, precision: null },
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
    from: "release", set: "held-out test tablets", status: "Final test", tablets: 10, tabletsShown: "10 of 10", small: false,
    f1: "85.0%", ser: "30.0% (25.0–35.0%)", control: "110.0%", exact: NOT_MEASURED, omitted: null, numerals: NOT_MEASURED,
    notes: [], href: "/release/#measured-ur3",
    details: [
      { term: "Reader", value: "the reading model, version 2026-11-22" },
      { term: "Decoder", value: "beam search with the sign language model" },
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
    `Numeral signs (held-out test tablets): ${TEST_LINES}`,
    `Scripts (held-out test tablets): ${NO_SCRIPTS}`,
  ]);
});

test("a sign-only period's validation measure: N of M tablets with refusals, lines, numerals, no CER, not the released reader", async () => {
  const info = await mixed((p) => { p.info.periods.oa!.measured = { val: validation() }; });
  const [, oa] = scorecard(info);
  expect(oa).toMatchObject({ key: "oa", mode: "Signs only" });
  const [row, study] = oa!.rows;
  expect(row).toMatchObject({
    status: "Validation", tablets: 147, tabletsShown: "147 of 150", exact: "600 of 2,000 (30.0%)",
    omitted: "300 of 2,835 reference lines omitted", numerals: "584 of 1,033 (56.5%)", notes: [],
  });
  expect(row!.status).not.toMatch(/test/i);
  expect(row!.details).toEqual([
    { term: "Reader", value: `an earlier reading model, version 2026-10-01 (${NOT_RELEASED_READER})` },
    { term: "Decoder", value: NO_DECODING },
    { term: "Not scored", value: "2 tablets: No published transliteration of this tablet was available to score against. 1 tablet: Photo unreadable." },
    { term: "Numeral sign precision (sign glyphs, not verified amounts)", value: "The reader wrote no numeral sign on these tablets, so there is no numeral precision." },
    { term: "Languages (catalogue)", value: "Akkadian: 140 · no language: 5 · not in catalogue: 2" },
  ]);
  expect(row!.details.map((d) => d.term)).not.toContain("Character error rate (95% CI)");
  expect(study).toMatchObject({ from: "study", status: "Validation", tablets: 150, numerals: NOT_REPORTED, details: [], sources: [] });
  expect(oa!.missing).toEqual([
    "final test figures",
    "calibrated chance per sign",
    `Decoder (validation tablets): ${NO_DECODING}`,
    `Whether the decoder is the released readings' own (validation tablets): ${NO_DECODING}`,
    "Character error rate (validation tablets): Sign readings only: no words to score.",
    "Numeral sign precision (validation tablets): The reader wrote no numeral sign on these tablets, so there is no numeral precision.",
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
      label: "an earlier reading of other tablets", role: "", status: "historical", frozen_set: false, set_tablets: null, tablets: 40,
      languages: { counts: { Sumerian: 40 }, no_language: 0, not_in_catalogue: 0 }, why: "Kept from the previous release.",
    });
  });
  const old = scorecard(info)[0]!.rows[1]!;
  expect(old).toMatchObject({ status: "Historical", tabletsShown: "40" });
  expect(old.notes).toEqual(["An earlier reading of other tablets: Kept from the previous release.", NOT_FIXED_SET]);
  // Only a historical figure may come from tablets outside a fixed set.
  await expect(mixed((p) => {
    p.info.periods.ur3!.measured.old = measure({ label: "x", role: "val", status: "validation", frozen_set: false, set_tablets: null });
  })).rejects.toThrow(/inconsistent set, tablets and refusals/);
});

test("a subset's refusals must make up the fixed set", async () => {
  await expect(mixed((p) => { p.info.periods.oa!.measured = { val: validation({ set_tablets: 151 }) }; }))
    .rejects.toThrow(/inconsistent set, tablets and refusals/);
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

test("Early Dynastic III's line recovery leads the scorecard only when the release has the period", async () => {
  const info = await mixed();
  expect(ed3Lines(info)).toBeNull();
  info.periods.ed3 = { ...info.periods.oa!, period: "Early Dynastic III" };
  expect(ed3Lines(info)).toEqual({ period: "Early Dynastic III", exact: 19, eligible: 2407, tablets: 150 });
  expect(scorecard(info).find((p) => p.key === "ed3")!.rows[0]!.notes[1]).toMatch(/^Very limited line recovery/);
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

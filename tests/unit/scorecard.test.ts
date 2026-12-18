import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test } from "vitest";
import { DECODER_STUDY, exactOfEligible, f1Pair, pair } from "../../src/lib/guide";
import { readRelease } from "../../src/lib/release/read";
import { ed3Lines, NOT_IN_RELEASE, NOT_REPORTED, NOT_STATED, scorecard } from "../../src/lib/scorecard";
import { makeRelease, signOnlySecond, type Parts } from "../fixture";

const mixed = async (edit: (p: Parts) => void = () => {}) =>
  (await readRelease(await makeRelease(mkdtempSync(join(tmpdir(), "scorecard-")), (p) => { signOnlySecond(p); edit(p); }))).info;

test("a word period shows its release figures with status and tablets, and names the measures it lacks", async () => {
  const [ur3] = scorecard(await mixed());
  expect(ur3).toMatchObject({ key: "ur3", period: "Ur III", mode: "Words and signs" });
  expect(ur3!.rows).toEqual([{
    from: "release", set: "held-out test tablets", status: "Test", tablets: 10, small: false,
    f1: "85.0%", ser: "30.0% (25.0–35.0%)", control: "110.0%", exact: NOT_IN_RELEASE, notes: [], href: "/release/#measured-ur3",
  }]);
  expect(ur3!.missing).toEqual(["validation figures", "character error rate", "exact and omitted lines", "numeral signs", "languages and scripts of the measured tablets"]);
});

test("a sign-only period has no release figures; the guide's decoder study is shown as validation", async () => {
  const [, oa] = scorecard(await mixed());
  expect(oa).toMatchObject({ key: "oa", mode: "Signs only" });
  expect(oa!.rows).toHaveLength(1);
  expect(oa!.rows[0]).toMatchObject({
    from: "study", status: "Validation", tablets: 150, ser: NOT_REPORTED, control: NOT_REPORTED,
    f1: "70.7% / 74.9%", exact: "514 / 851 of 2,835 (18.1% / 30.0%)", href: "/guide/limitations/#decoder-oa",
  });
  expect(oa!.rows[0]!.notes[1]).toMatch(/^Not a description of Old Assyrian texts in general/);
  expect(oa!.missing).toEqual(expect.arrayContaining(["test figures", "validation figures", "character error rate", "calibrated chance per sign"]));

  // A sign-only period the guide has no evidence for: no figures at all.
  const info = await mixed((p) => {
    p.info.periods.x = { ...p.info.periods.oa!, period: "Other period" };
    delete p.info.periods.oa;
    p.tables["tablets.parquet"].find((t) => t.tid === 1)!.period = "x";
  });
  const x = scorecard(info).find((s) => s.key === "x")!;
  expect(x.rows).toEqual([]);
  expect(x.missing[0]).toBe("test figures");
});

test("a figure's status is the release's role; an empty role is not stated", async () => {
  const info = await mixed();
  const m = info.periods.ur3!.measured.test!;
  info.periods.ur3!.measured = { a: { ...m, role: " " }, b: { ...m, role: "historical", why: "Read by an earlier model." } };
  const [ur3] = scorecard(info);
  expect(ur3!.rows.map((r) => r.status)).toEqual([NOT_STATED, "Historical"]);
  expect(ur3!.rows[1]!.notes).toEqual(["Held-out test tablets: Read by an earlier model."]);
  expect(ur3!.missing.slice(0, 2)).toEqual(["test figures", "validation figures"]);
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

import { readerName } from "./public-version";
// The scorecard on the Release page: for each period of release.json, every figure behind its readings, what it was
// measured on, its status and the number of tablets, and the measures the release does not have. Figures come from
// release.json (`measured`) and from the guide's fixed decoder study, keyed by period code; nothing else. A format 9
// or 10 measure states its status, reader, decoder, lines, numerals and languages, each with its source, and the
// reason for each figure it lacks; those reasons are the "not measured" list, verbatim. A format 10 measure also
// states its fixed set's tablets excluded before reading, eligible, unavailable and scored: its figures are on the
// scored tablets, its coverage scored of eligible.
import {
  isMeasure, isStated, MEASURE_FORMAT, POLICY_FORMAT, RELEASE_FORMAT, scoredOf,
  type AnyMeasure, type LegacyMeasure, type Measure, type Measure9, type MeasureStatus, type PeriodInfo, type ReleaseInfo,
} from "./release/types";
import { DECODER_STUDY, DECODER_STUDY_DATE, evidenceRows, exactOfEligible, f1Pair } from "./guide";
import { ciPct, count, counted, pct } from "./format";

export const NOT_STATED = "not stated";
export const NOT_IN_RELEASE = "not in this release";
export const NOT_REPORTED = "not reported";
export const NOT_MEASURED = "not measured";
export const NOT_FIXED_SET = "Not from a fixed benchmark set: an earlier figure on other tablets, kept for reference.";
export const NOT_RELEASED_READER = "not the released reader";
/** What a format 10 measure's numeral column counts, by kind; format 9 counted numeral signs. */
export const NUMERAL_KINDS = {
  glyphs_at_reference_numerals: "glyphs recovered at reference numeral positions",
  numeral_signs: "numeral signs matched",
} as const;

const capital = (s: string) => s[0]!.toUpperCase() + s.slice(1);

export const STATUS_LABELS: Readonly<Record<MeasureStatus, string>> = {
  historical: "Historical", validation: "Validation", final_test: "Final test",
};

/** A measure's status as release.json states it in its role, for releases before format 9 ("test" -> "Final test");
 * "not stated" when the role is empty. */
export const statusOf = (role: string): string => {
  const r = role.trim();
  return r === "" ? NOT_STATED : r === "test" ? STATUS_LABELS.final_test : capital(r);
};

/** A measure's status for readers: Final test, Validation or Historical. */
export const statusLabel = (m: AnyMeasure): string => (isStated(m) ? STATUS_LABELS[m.status] : statusOf(m.role));

/** Qualifications to show alongside a score wherever the detailed reader information is absent. */
export function readerNote(m: AnyMeasure): string | null {
  if (!isStated(m)) return "Reader and decoder match unknown.";
  if (!m.same_model_as_drafts) return "Different reading model.";
  if (m.same_decoder_as_drafts === false) return "Different decoder.";
  if (m.same_decoder_as_drafts === null) {
    const reason = m.missing.same_decoder_as_drafts;
    return reason ? `Same reader. Decoder settings unverified. ${reason}` : "Decoder match unknown.";
  }
  return null;
}

/** The tablets a measure scored: "N scored of E eligible" for a format 10 measure of a fixed set, "N of M" for a
 * format 9 one, else the count. */
export const tabletsShown = (m: AnyMeasure): string => {
  if (isMeasure(m)) return m.eligible !== null ? `${count(m.scored)} scored of ${count(m.eligible)} eligible` : count(m.scored);
  return isStated(m) && m.set_tablets !== null ? `${count(m.tablets)} of ${count(m.set_tablets)}` : count(m.tablets);
};

/** A format 10 measure's tablets in full: "147 scored of 149 eligible (150 in the set; 1 excluded before reading;
 * 2 unavailable)"; null outside a fixed set. */
export const tabletAccount = (m: Measure): string | null =>
  m.set_tablets === null || m.eligible === null ? null
    : `${count(m.scored)} scored of ${count(m.eligible)} eligible (${count(m.set_tablets)} in the set; ${count(m.excluded)} `
      + `excluded before reading; ${count(m.unavailable)} unavailable)`;

/** A format 10 measure's coverage: the eligible tablets scored, "147/149 (98.7%)"; null outside a fixed set. */
export const coverage = (m: Measure): string | null =>
  m.eligible === null ? null : `${count(m.scored)}/${count(m.eligible)}${m.eligible > 0 ? ` (${pct(m.scored / m.eligible)})` : ""}`;

/** The figures a measure's `sources` and `missing` name, in plain words. */
const FIGURES: Readonly<Record<string, string>> = {
  sign: "Sign figures",
  model: "Reader",
  decoder: "Decoder",
  same_decoder_as_drafts: "Whether the decoder is the released readings' own",
  cer: "Character error rate",
  lines: "Whole lines",
  numerals: "Numerals",
  "numerals.predicted": "Numerals the reader wrote",
  "numerals.precision": "Numeral precision",
  languages: "Languages",
  scripts: "Scripts",
};

/** A figure's name for readers; a key this site does not know is shown as the release spells it. */
export const figureName = (key: string): string => FIGURES[key] ?? capital(key.replace(/[._]/g, " "));

/** A labelled value under a figure. */
export interface Detail {
  term: string;
  value: string;
}

/** One figure: a scored set and what it gave. Cells are display text. */
export interface ScoreRow {
  /** Where the figure comes from: this release, or the guide's decoder study. */
  from: "release" | "study";
  set: string;
  status: string;
  /** The tablets scored. */
  tablets: number;
  /** The tablets scored, as "N of M" when they are part of a fixed set of M. */
  tabletsShown: string;
  /** True only when a small-panel threshold is given and the set has fewer tablets. */
  small: boolean;
  f1: string;
  ser: string;
  control: string;
  exact: string;
  /** Reference lines the reader wrote no line for, when counted. */
  omitted: string | null;
  numerals: string;
  /** What the numeral column counts for this row; null when it is not measured. */
  numeralsWhat: string | null;
  notes: string[];
  /** Reader, decoder, tablets not scored, numeral precision, languages and the like, as the release gives them. */
  details: Detail[];
  /** Where each figure comes from, as the release states it. */
  sources: Detail[];
  /** The page that gives the figure in full. */
  href: string;
}

export interface PeriodScore {
  key: string;
  period: string;
  mode: "Words and signs" | "Signs only";
  rows: ScoreRow[];
  /** Measures release.json does not carry for the period's released readings, in plain words. */
  missing: string[];
}

const share = (n: number, of: number) => `${count(n)} of ${count(of)}${of > 0 ? ` (${pct(n / of)})` : ""}`;

function common(key: string, m: AnyMeasure, smallPanel: number | null) {
  return {
    from: "release" as const,
    set: m.label,
    status: statusLabel(m),
    tablets: scoredOf(m),
    small: smallPanel !== null && scoredOf(m) < smallPanel,
    f1: pct(m.sign_f1),
    ser: `${pct(m.ser)} (${ciPct(m.ser_ci)})`,
    control: pct(m.ser_control),
    href: `/release/#measured-${key}`,
  };
}

function legacyRow(key: string, m: LegacyMeasure, smallPanel: number | null): ScoreRow {
  return {
    ...common(key, m, smallPanel),
    tabletsShown: count(m.tablets),
    exact: NOT_IN_RELEASE,
    omitted: null,
    numerals: NOT_IN_RELEASE,
    numeralsWhat: null,
    notes: m.why ? [`${capital(m.label)}: ${m.why}`] : [],
    details: [],
    sources: [],
  };
}

const byReason = (o: Record<string, number>) => Object.entries(o).map(([why, n]) => `${counted(n, "tablet")}: ${why}`).join(" ");

/** A format 10 measure's tablets: the account of its fixed set, the scored tablets the figures rest on, the coverage
 * of the eligible tablets, and the reasons for those excluded or unavailable. */
function tabletDetails(m: Measure): Detail[] {
  const account = tabletAccount(m);
  const cover = coverage(m);
  return [
    ...(account ? [{ term: "Tablets", value: account }] : []),
    { term: "Figures computed on", value: `the ${counted(m.scored, "scored tablet")}` },
    ...(cover ? [{ term: "Coverage of eligible tablets", value: cover }] : []),
    ...(m.excluded ? [{ term: "Excluded before reading", value: byReason(m.excluded_reasons) }] : []),
    ...(m.unavailable ? [{ term: "Unavailable", value: byReason(m.unavailable_reasons) }] : []),
  ];
}

/** Numeral details: a format 10 glyph count gives the reasons the reader's numerals and their precision are not
 * counted; a count of numeral signs gives their precision. */
function numeralDetails(m: Measure | Measure9): Detail[] {
  const n = m.numerals;
  if (!n) return [];
  if ("kind" in n && n.kind === "glyphs_at_reference_numerals") {
    return [
      { term: "Numerals the reader wrote", value: m.missing["numerals.predicted"] ?? NOT_STATED },
      { term: "Numeral precision", value: m.missing["numerals.precision"] ?? NOT_STATED },
    ];
  }
  return [{
    term: "Numeral sign precision (count and unit as one sign, not verified amounts)",
    value: n.precision === null || n.predicted === null ? (m.missing["numerals.precision"] ?? NOT_STATED)
      : `${pct(n.precision)} of ${counted(n.predicted, "numeral sign")} written`,
  }];
}

function details(m: Measure | Measure9): Detail[] {
  const out: Detail[] = [{ term: "Reader", value: m.same_model_as_drafts ? readerName(m.model) : `${readerName(m.model)} (${NOT_RELEASED_READER})` }];
  const decoder = m.decoder ?? m.missing.decoder ?? NOT_STATED;
  out.push({ term: "Decoder", value: m.same_decoder_as_drafts === false ? `${decoder} (not the released readings' decoder)` : decoder });
  if (isMeasure(m)) out.push(...tabletDetails(m));
  else if (Object.keys(m.refusals).length) out.push({ term: "Not scored", value: byReason(m.refusals) });
  if (m.cer !== null && m.cer_ci !== null && m.cer_control !== null) {
    out.push({ term: "Character error rate (95% CI)", value: `${pct(m.cer)} (${ciPct(m.cer_ci)}); wrong tablet ${pct(m.cer_control)}` });
  }
  out.push(...numeralDetails(m));
  if (m.languages) {
    const { counts, no_language, not_in_catalogue } = m.languages;
    out.push({
      term: "Languages (catalogue)",
      // A tablet whose entries differ counts under their languages joined by "; ", so entries are set apart by " · ".
      value: [...Object.entries(counts).map(([l, n]) => `${l}: ${count(n)}`), `no language: ${count(no_language)}`,
        `not in catalogue: ${count(not_in_catalogue)}`].join(" · "),
    });
  }
  if (m.scripts) out.push({ term: "Scripts", value: Object.entries(m.scripts).map(([s, n]) => `${s}: ${count(n)}`).join(" · ") });
  return out;
}

function measureRow(key: string, m: Measure | Measure9, smallPanel: number | null): ScoreRow {
  const n = m.numerals;
  return {
    ...common(key, m, smallPanel),
    tabletsShown: tabletsShown(m),
    exact: m.lines ? share(m.lines.exact, m.lines.eligible) : NOT_MEASURED,
    omitted: m.lines ? `${count(m.lines.omitted)} of ${count(m.lines.reference)} reference lines omitted` : null,
    numerals: n ? share(n.matches, n.references) : NOT_MEASURED,
    numeralsWhat: n ? NUMERAL_KINDS["kind" in n ? n.kind : "numeral_signs"] : null,
    notes: [...(m.why ? [`${capital(m.label)}: ${m.why}`] : []), ...(m.frozen_set ? [] : [NOT_FIXED_SET])],
    details: details(m),
    sources: Object.entries(m.sources).map(([k, v]) => ({ term: figureName(k), value: v })),
  };
}

/** Each figure the period's format 9 or 10 measures lack, with the sets that lack it and the release's reason,
 * verbatim. */
function missingReasons(measures: (Measure | Measure9)[]): string[] {
  const groups = new Map<string, { key: string; reason: string; sets: string[] }>();
  for (const m of measures) {
    for (const [key, reason] of Object.entries(m.missing)) {
      const id = JSON.stringify([key, reason]);
      const g = groups.get(id) ?? { key, reason, sets: [] };
      g.sets.push(m.label);
      groups.set(id, g);
    }
  }
  return [...groups.values()].map((g) => `${figureName(g.key)} (${g.sets.join("; ")}): ${g.reason}`);
}

/** What the guide says of a period's decoder study figures, by period code. */
const STUDY_NOTES: Readonly<Record<string, string>> = {
  ed3: "Very limited line recovery in this study. Use the readings to locate signs and compare tablets, not as text.",
  oa: "Not a description of Old Assyrian texts in general: other archives, genres, object types or photo sources may read worse.",
};

/**
 * The figures of each period of the release, in release.json order. SMALL_PANEL flags sets of fewer tablets; the
 * project has set no such threshold, so the Release page passes none and states the counts alone.
 */
export function scorecard(info: ReleaseInfo, smallPanel: number | null = null): PeriodScore[] {
  const study = new Map(evidenceRows(info, DECODER_STUDY).map((r) => [r.code, r]));
  return Object.entries(info.periods).map(([key, p]: [string, PeriodInfo]) => {
    const measures = Object.values(p.measured);
    const rows = measures.map((m) => (isStated(m) ? measureRow(key, m, smallPanel) : legacyRow(key, m, smallPanel)));
    const s = study.get(key);
    if (s) {
      const note = STUDY_NOTES[key];
      rows.push({
        from: "study",
        set: `validation tablets, decoder study of ${DECODER_STUDY_DATE}`,
        status: "Earlier study (validation)",
        tablets: s.tablets,
        tabletsShown: count(s.tablets),
        small: smallPanel !== null && s.tablets < smallPanel,
        f1: f1Pair(s),
        ser: NOT_REPORTED,
        control: NOT_REPORTED,
        exact: exactOfEligible(s),
        omitted: null,
        numerals: NOT_REPORTED,
        numeralsWhat: null,
        notes: [
          "One earlier candidate, decoded two ways. Each pair gives simple decoding first, then decoding with the sign language model.",
          ...(note ? [note] : []),
        ],
        details: [],
        sources: [],
        href: `/guide/limitations/#decoder-${key}`,
      });
    }
    const released = new Set(measures.map(statusLabel));
    const missing = [
      ...(released.has(STATUS_LABELS.final_test) ? [] : ["final test figures"]),
      ...(released.has(STATUS_LABELS.validation) ? [] : ["validation figures"]),
      ...(p.calibration === null ? ["calibrated chance per sign"] : []),
      ...(info.format === RELEASE_FORMAT || info.format === POLICY_FORMAT || info.format === MEASURE_FORMAT
        ? missingReasons(measures.filter(isStated))
        : [
          ...(measures.every((m) => m.cer === null) ? ["character error rate"] : []),
          "exact and omitted lines",
          "numeral signs",
          "languages and scripts of the measured tablets",
        ]),
    ];
    return { key, period: p.period, mode: p.words === null ? "Signs only" : "Words and signs", rows, missing };
  });
}

// The scorecard on the Release page: for each period of release.json, every figure behind its readings, what it was
// measured on, its status and the number of tablets, and the measures the release does not have. Figures come from
// release.json (`measured`) and from the guide's fixed decoder study, keyed by period code; nothing else.
import type { Measure, PeriodInfo, ReleaseInfo } from "./release/types";
import { DECODER_STUDY, DECODER_STUDY_DATE, evidenceRows, exactOfEligible, f1Pair } from "./guide";
import { ciPct, pct } from "./format";

export const NOT_STATED = "not stated";
export const NOT_IN_RELEASE = "not in this release";
export const NOT_REPORTED = "not reported";

const capital = (s: string) => s[0]!.toUpperCase() + s.slice(1);

/** A measure's status as release.json states it in its role ("test" -> "Test"); "not stated" when the role is empty. */
export const statusOf = (role: string): string => {
  const r = role.trim();
  return r === "" ? NOT_STATED : capital(r);
};

/** One figure: a scored set and what it gave. Cells are display text. */
export interface ScoreRow {
  /** Where the figure comes from: this release, or the guide's decoder study. */
  from: "release" | "study";
  set: string;
  status: string;
  tablets: number;
  /** True only when a small-panel threshold is given and the set has fewer tablets. */
  small: boolean;
  f1: string;
  ser: string;
  control: string;
  exact: string;
  notes: string[];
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

function releaseRow(key: string, m: Measure, smallPanel: number | null): ScoreRow {
  return {
    from: "release",
    set: m.label,
    status: statusOf(m.role),
    tablets: m.tablets,
    small: smallPanel !== null && m.tablets < smallPanel,
    f1: pct(m.sign_f1),
    ser: `${pct(m.ser)} (${ciPct(m.ser_ci)})`,
    control: pct(m.ser_control),
    exact: NOT_IN_RELEASE,
    notes: m.why ? [`${capital(m.label)}: ${m.why}`] : [],
    href: `/release/#measured-${key}`,
  };
}

/** What the guide says of a period's decoder study figures, by period code. */
const STUDY_NOTES: Readonly<Record<string, string>> = {
  ed3: "Very limited line recovery: use the readings to locate signs and compare tablets, not as text.",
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
    const rows = measures.map((m) => releaseRow(key, m, smallPanel));
    const s = study.get(key);
    if (s) {
      const note = STUDY_NOTES[key];
      rows.push({
        from: "study",
        set: `validation tablets, decoder study of ${DECODER_STUDY_DATE}`,
        status: "Validation",
        tablets: s.tablets,
        small: smallPanel !== null && s.tablets < smallPanel,
        f1: f1Pair(s),
        ser: NOT_REPORTED,
        control: NOT_REPORTED,
        exact: exactOfEligible(s),
        notes: [
          "One training run of a reader evaluated for this release, not necessarily the released one. Pairs of figures: simple decoding / with the sign language model.",
          ...(note ? [note] : []),
        ],
        href: `/guide/limitations/#decoder-${key}`,
      });
    }
    const released = new Set(measures.map((m) => statusOf(m.role)));
    const missing = [
      ...(released.has("Test") ? [] : ["test figures"]),
      ...(released.has("Validation") ? [] : ["validation figures"]),
      ...(measures.every((m) => m.cer === null) ? ["character error rate"] : []),
      "exact and omitted lines",
      "numeral signs",
      ...(p.calibration === null ? ["calibrated chance per sign"] : []),
      "languages and scripts of the measured tablets",
    ];
    return { key, period: p.period, mode: p.words === null ? "Signs only" : "Words and signs", rows, missing };
  });
}

/** Early Dynastic III's exact lines with the language model, for the scorecard's lead, when the release has it. */
export function ed3Lines(info: ReleaseInfo): { period: string; exact: number; eligible: number; tablets: number } | null {
  const [r] = evidenceRows(info, DECODER_STUDY.filter((d) => d.code === "ed3"));
  return r ? { period: r.period, exact: r.exact[1], eligible: r.eligible, tablets: r.tablets } : null;
}

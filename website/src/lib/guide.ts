// The guide pages, and the figures they take from release.json so that their prose cannot drift from the release.
import type { AnyMeasure, ReleaseInfo } from "./release/types";
import type { Release } from "./release/read";
import type { Site } from "./release/model";
import { INSPECT_REASONS, inspectable } from "./photo-coverage";
import { count, pct } from "./format";
import { slugify } from "./slug";

/** Only show the worked comparison when both readings support it. */
export function passageExample(site: Site) {
  const passage = "UR AN PA SAG SZU BA TI";
  const reverse = (id: string, label: string) => site.tablets.get(id)?.lines.find(
    (l) => l.surface === "reverse" && l.label === label,
  )?.signs.join(" ");
  const continuation = reverse("P423358", "15");
  return reverse("P388913", "4") === passage && continuation?.startsWith(passage + " ")
    && continuation.split(" ").length === 13 ? passage : null;
}

/** Count records once per search capability. A query needs a pair even if single signs are indexed. */
export function searchCoverage(release: Release) {
  const records = release.tables["edited.parquet"];
  const drafts = release.tables["tablets.parquet"].filter((t) => t.status === "drafted");
  function indexed(n: 1 | 2) {
    const ids = new Set<number>();
    for (const shard of release.shards[n]!.values()) {
      for (const gram of Object.keys(shard.head.grams)) {
        for (const hit of shard.postings(gram)) ids.add(hit.tid);
      }
    }
    return ids;
  }
  const signs = indexed(1);
  const pairs = indexed(2);
  const words = new Set<number>();
  for (const word of release.tables["words.parquet"]) words.add(word.tid);
  return {
    records: records.length,
    withSigns: records.filter((r) => signs.has(r.tid)).length,
    withPairs: records.filter((r) => pairs.has(r.tid)).length,
    drafts: drafts.length,
    draftPairs: drafts.filter((d) => pairs.has(d.tid)).length,
    draftWords: drafts.filter((d) => words.has(d.tid)).length,
  };
}

export const GUIDE_PAGES = [
  { href: "/guide/", label: "Reading and checking" },
  { href: "/guide/methods/", label: "Methods" },
  { href: "/guide/limitations/", label: "Limitations" },
  { href: "/guide/citing/", label: "Citing" },
  { href: "/release/notes/", label: "Release notes" },
] as const;

export interface PeriodSummary {
  key: string;
  period: string;
  words: boolean;
  calibrated: boolean;
  test: AnyMeasure | null;
}

/** What each period of the release offers, in release.json order. */
export function periodSummary(info: ReleaseInfo): PeriodSummary[] {
  return Object.entries(info.periods).map(([key, p]) => ({
    key,
    period: p.period,
    words: p.words !== null,
    calibrated: p.calibration !== null,
    test: p.measured.test ?? null,
  }));
}

export interface CoverageRow {
  key: string;
  period: string;
  considered: number;
  read: number;
  withheld: number;
  edited: number;
  /** The period's count is of a sample of its candidates. */
  sample: boolean;
}

/** Tablets considered, read and withheld per period, and their totals. */
export function coverageRows(info: ReleaseInfo): { rows: CoverageRow[]; total: Omit<CoverageRow, "key" | "period" | "sample"> } {
  const rows = Object.entries(info.periods).map(([key, p]) => ({
    key,
    period: p.period,
    considered: p.coverage.considered,
    read: p.coverage.drafted,
    withheld: Object.values(p.coverage.withheld).reduce((a, b) => a + b, 0),
    edited: p.coverage.edited_since,
    sample: p.coverage.sample !== null,
  }));
  const sum = (f: (r: CoverageRow) => number) => rows.reduce((a, r) => a + f(r), 0);
  return { rows, total: { considered: sum((r) => r.considered), read: sum((r) => r.read), withheld: sum((r) => r.withheld), edited: sum((r) => r.edited) } };
}

const WORDS = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"];

/** A count in words up to ten, in digits above. */
export const spelled = (n: number): string => WORDS[n] ?? n.toLocaleString("en-US");

/** "A", "A and B", "A, B and C". */
export function listOf(items: readonly string[]): string {
  return items.length < 2 ? items.join("") : `${items.slice(0, -1).join(", ")} and ${items.at(-1)!}`;
}

/** The periods the guide's fixed evidence describes, by release period code, with the name it was written for. */
export const EVIDENCE_PERIODS = {
  oakk: "Old Akkadian",
  ed3: "Early Dynastic III",
  oa: "Old Assyrian",
  lb: "Late Babylonian",
  ach: "Achaemenid",
} as const;
export type EvidenceCode = keyof typeof EVIDENCE_PERIODS;

export const isEvidenceCode = (code: string): code is EvidenceCode => Object.hasOwn(EVIDENCE_PERIODS, code);

/**
 * The evidence periods the release has. A release period with no evidence gets no section; a release period named
 * like an evidence period under another code stops the build, so a changed code cannot silently drop its evidence.
 */
export function evidencePeriods(info: ReleaseInfo): Set<EvidenceCode> {
  for (const [key, p] of Object.entries(info.periods)) {
    for (const [code, name] of Object.entries(EVIDENCE_PERIODS)) {
      if (p.period === name && key !== code) throw new Error(`release.json period ${key} is "${name}", which the guide's evidence keys as ${code}`);
    }
  }
  return new Set(Object.keys(info.periods).filter(isEvidenceCode));
}

/** Rows of a fixed evidence table for the periods the release has, named as the release names them. A row keyed
 * to a code the guide does not know stops the build. */
export function evidenceRows<T extends { code: string }>(info: ReleaseInfo, rows: readonly T[]): (T & { period: string })[] {
  const unknown = rows.filter((r) => !isEvidenceCode(r.code)).map((r) => r.code);
  if (unknown.length) throw new Error(`guide evidence keyed to unknown period codes: ${unknown.join(", ")}`);
  const has = evidencePeriods(info);
  return rows.filter((r) => has.has(r.code as EvidenceCode)).map((r) => ({ ...r, period: info.periods[r.code]!.period }));
}

/** One period of the decoder study on validation tablets: the same visual predictions of one training run of a
 * ten-period candidate reader, decoded simply and with the sign language model. Pairs are [simple, with language
 * model]. */
export interface DecoderStudyRow {
  code: string;
  /** Validation tablets scored in the earlier decoder study. */
  tablets: number;
  f1: [number, number];
  exact: [number, number];
  eligible: number;
  /** Lines that became exact / stopped being exact. */
  changed: [number, number];
  /** Tablets better / worse in sign F1. */
  better: [number, number];
  gain: string;
  ci: string;
  margin: string;
}

export const DECODER_STUDY_DATE = "16 December 2026";

/** The decoder study's figures, by release period code (Limitations and the Release page's scorecard). */
export const DECODER_STUDY: readonly DecoderStudyRow[] = [
  { code: "oakk", tablets: 150, f1: [0.494, 0.525], exact: [76, 136], eligible: 993, changed: [65, 5], better: [112, 28], gain: "+3.1", ci: "[2.5, 3.8]", margin: "2.46" },
  { code: "ed3", tablets: 150, f1: [0.163, 0.195], exact: [4, 19], eligible: 2407, changed: [15, 0], better: [113, 26], gain: "+3.2", ci: "[2.7, 3.8]", margin: "2.31" },
  { code: "oa", tablets: 150, f1: [0.707, 0.749], exact: [514, 851], eligible: 2835, changed: [361, 24], better: [142, 7], gain: "+4.3", ci: "[3.8, 4.8]", margin: "3.85" },
  { code: "lb", tablets: 149, f1: [0.561, 0.608], exact: [77, 132], eligible: 1005, changed: [59, 4], better: [131, 14], gain: "+4.7", ci: "[3.9, 5.7]", margin: "4.02" },
  { code: "ach", tablets: 75, f1: [0.741, 0.788], exact: [168, 307], eligible: 1041, changed: [146, 7], better: [72, 2], gain: "+4.7", ci: "[4.1, 5.2]", margin: "3.49" },
];

/** "4 / 19 of 2,407 (0.2% / 0.8%)": exact lines, simple / with language model, of the eligible lines. */
export const exactOfEligible = (r: DecoderStudyRow): string =>
  `${count(r.exact[0])} / ${count(r.exact[1])} of ${count(r.eligible)} (${pct(r.exact[0] / r.eligible)} / ${pct(r.exact[1] / r.eligible)})`;

/** "16.3% / 19.5%": sign F1, simple / with language model. */
export const f1Pair = (r: DecoderStudyRow): string => `${pct(r.f1[0])} / ${pct(r.f1[1])}`;

/** "65 / 5". */
export const pair = ([a, b]: readonly [number, number]): string => `${count(a)} / ${count(b)}`;

export interface PhotoGuide {
  /** A read tablet whose page shows a Photo coverage list, preferring one with a surface that returned no text; null
   * when no tablet of the release records its coverage. */
  coverageExample: string | null;
  /** The withheld lists, one per reason, whose photos a reader can inspect, with the release's reason text. */
  inspectLists: { href: string; text: string; tablets: number }[];
}

/** What the guide can point to for the photos: a tablet page with Photo coverage, and the withheld photos to inspect. */
export function photoGuide(site: Site): PhotoGuide {
  const recorded = [...site.tablets.values()].map((t) => t.row).filter((r) => r.surface_coverage);
  const example = recorded.find((r) => r.surface_coverage!.surfaces.some((s) => s.lines === 0)) ?? recorded[0];
  const inspectLists = INSPECT_REASONS.flatMap((reason) => {
    const tablets = site.withheld.filter((t) => t.withheld === reason && inspectable(t)).length;
    const text = site.release.info.withheld_reasons[reason];
    return tablets && text ? [{ href: `/withheld/${slugify(reason)}/`, text, tablets }] : [];
  });
  return { coverageExample: example?.id ?? null, inspectLists };
}

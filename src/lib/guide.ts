// The guide pages, and the figures they take from release.json so that their prose cannot drift from the release.
import type { Measure, ReleaseInfo } from "./release/types";

export const GUIDE_PAGES = [
  { href: "/guide/", label: "Reading and checking" },
  { href: "/guide/methods/", label: "Methods" },
  { href: "/guide/limitations/", label: "Limitations" },
  { href: "/guide/citing/", label: "Citing" },
  { href: "/guide/reporting-errors/", label: "Reporting errors" },
  { href: "/release/notes/", label: "Release notes" },
] as const;

export interface PeriodSummary {
  key: string;
  period: string;
  words: boolean;
  calibrated: boolean;
  test: Measure | null;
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

/** The release's period names, to show evidence about a period only when the release has it. */
export const periodNames = (info: ReleaseInfo): Set<string> => new Set(Object.values(info.periods).map((p) => p.period));

/** Rows of a fixed evidence table, keeping those whose period the release has. */
export function present<T extends { period: string }>(info: ReleaseInfo, rows: readonly T[]): T[] {
  const names = periodNames(info);
  return rows.filter((r) => names.has(r.period));
}

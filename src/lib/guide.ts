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
  /** Draft editions exist for read tablets with words (invariants.ts). */
  editions: boolean;
  test: Measure | null;
}

/** What each period of the release offers, in release.json order. */
export function periodSummary(info: ReleaseInfo): PeriodSummary[] {
  return Object.entries(info.periods).map(([key, p]) => ({
    key,
    period: p.period,
    words: p.words !== null,
    calibrated: p.calibration !== null,
    editions: p.words !== null,
    test: p.measured.test ?? null,
  }));
}

export interface CoverageRow {
  key: string;
  period: string;
  considered: number;
  read: number;
  withheld: number;
}

/** Tablets considered, read and withheld per period, and their totals. */
export function coverageRows(info: ReleaseInfo): { rows: CoverageRow[]; total: Omit<CoverageRow, "key" | "period"> } {
  const rows = Object.entries(info.periods).map(([key, p]) => ({
    key,
    period: p.period,
    considered: p.coverage.considered,
    read: p.coverage.drafted,
    withheld: Object.values(p.coverage.withheld).reduce((a, b) => a + b, 0),
  }));
  const sum = (f: (r: CoverageRow) => number) => rows.reduce((a, r) => a + f(r), 0);
  return { rows, total: { considered: sum((r) => r.considered), read: sum((r) => r.read), withheld: sum((r) => r.withheld) } };
}

/** "A", "A and B", "A, B and C". */
export function listOf(items: readonly string[]): string {
  return items.length < 2 ? items.join("") : `${items.slice(0, -1).join(", ")} and ${items.at(-1)!}`;
}

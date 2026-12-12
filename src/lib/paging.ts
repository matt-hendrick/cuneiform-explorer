// Long tablet lists (a period, provenience or collection, the tablets withheld for a reason) cut into pages of LIST_PAGE rows: the first at the list's
// own address, the rest at <address><n>/.
import type { TabletRow } from "./release/types";

export const LIST_PAGE = 200;

export interface ListPage {
  rows: TabletRow[];
  /** 0-based. */
  page: number;
  pages: number;
  /** All the list's tablets. */
  total: number;
  /** The list's own address, its first page's. */
  base: string;
}

/** The address of page K (0-based) of the list at BASE (which ends in "/"). */
export const pageHref = (base: string, k: number): string => (k === 0 ? base : `${base}${k + 1}/`);

/** The pages of TABLETS in P-number order, each with its Astro rest parameter (undefined for the first). */
export function listPages(tablets: TabletRow[], base: string): { page: string | undefined; list: ListPage }[] {
  const rows = [...tablets].sort((a, b) => a.id.localeCompare(b.id, "en", { numeric: true }));
  const pages = Math.max(1, Math.ceil(rows.length / LIST_PAGE));
  return Array.from({ length: pages }, (_, k) => ({
    page: k === 0 ? undefined : String(k + 1),
    list: { rows: rows.slice(k * LIST_PAGE, (k + 1) * LIST_PAGE), page: k, pages, total: rows.length, base },
  }));
}

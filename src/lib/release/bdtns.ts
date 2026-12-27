import type { FileEntry, TabletRow } from "./types";
import { ReleaseError } from "./validate";

export const BDTNS = "bdtns-v1.json";

function isLink(row: unknown): row is { id: string; bdtns: string } {
  return typeof row === "object" && row !== null && Object.keys(row).length === 2 &&
    "id" in row && typeof row.id === "string" && /^P\d{6}$/.test(row.id) &&
    "bdtns" in row && typeof row.bdtns === "string" && /^\d{6}$/.test(row.bdtns) && row.bdtns !== "000000";
}

/** External catalogue pointers do not add searchable editions. */
export function bdtnsLinks(bytes: Uint8Array, entry: FileEntry, tablets: TabletRow[]): ReadonlyMap<string, string> {
  let rows: unknown;
  try {
    rows = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes));
  } catch {
    throw new ReleaseError(BDTNS + ": invalid UTF-8 JSON");
  }
  if (!Array.isArray(rows) || rows.length !== entry.rows) {
    throw new ReleaseError(BDTNS + ": unexpected row count");
  }
  const ids = new Set(tablets.filter(t => t.status === "drafted").map(t => t.id));
  const links = new Map<string, string>();
  const targets = new Set<string>();
  let last = "";
  const records: unknown[] = rows;
  for (const row of records) {
    if (!isLink(row) || !ids.has(row.id) || row.id <= last || targets.has(row.bdtns)) {
      throw new ReleaseError(BDTNS + ": expected sorted, unique tablet and BDTNS numbers");
    }
    links.set(row.id, row.bdtns);
    targets.add(row.bdtns);
    last = row.id;
  }
  return links;
}

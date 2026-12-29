import type { EditedRow, FileEntry, TabletRow } from "./types";
import { ReleaseError } from "./validate";

export const BDTNS_EDITED = "bdtns-edited-v1.json";
export const BDTNS = "bdtns-v1.json";

function isLink(row: unknown): row is { id: string; bdtns: string } {
  return typeof row === "object" && row !== null && Object.keys(row).length === 2 &&
    "id" in row && typeof row.id === "string" && /^P\d{6}$/.test(row.id) &&
    "bdtns" in row && typeof row.bdtns === "string" && /^\d{6}$/.test(row.bdtns) && row.bdtns !== "000000";
}

/** External catalogue pointers do not add searchable editions. */
export function bdtnsLinks(bytes: Uint8Array, entry: FileEntry, tablets: TabletRow[]): ReadonlyMap<string, string> {
  const ids = new Set(tablets.filter(t => t.status === "drafted" || t.withheld === "wrong_object").map(t => t.id));
  return parseLinks(BDTNS, bytes, entry, ids);
}

/** Edition groups can have eBL lines even when their grouping key is a CDLI number. */
export function editedBdtnsLinks(bytes: Uint8Array, entry: FileEntry, edited: EditedRow[], drafts: ReadonlyMap<string, string>) {
  const groups = new Set(edited.map(e => e.edition));
  const links = parseLinks(BDTNS_EDITED, bytes, entry, groups, "cdli:");
  const targets = new Map([...drafts].map(([id, number]) => [number, "cdli:" + id]));
  for (const [group, number] of links) {
    const draft = drafts.get(group.slice("cdli:".length));
    if (draft && draft !== number) throw new ReleaseError(BDTNS_EDITED + ": conflicting CDLI number " + group);
    if (targets.has(number) && targets.get(number) !== group) throw new ReleaseError(BDTNS_EDITED + ": conflicting BDTNS number " + number);
  }
  return links;
}

function parseLinks(file: string, bytes: Uint8Array, entry: FileEntry, ids: Set<string>, prefix = "") {
  let rows: unknown;
  try {
    rows = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes));
  } catch {
    throw new ReleaseError(file + ": invalid UTF-8 JSON");
  }
  if (!Array.isArray(rows) || rows.length !== entry.rows) {
    throw new ReleaseError(file + ": unexpected row count");
  }
  const links = new Map<string, string>();
  const targets = new Set<string>();
  let last = "";
  const records: unknown[] = rows;
  for (const row of records) {
    if (!isLink(row) || !ids.has(prefix + row.id) || row.id <= last || targets.has(row.bdtns)) {
      throw new ReleaseError(file + ": expected sorted, unique tablet and BDTNS numbers");
    }
    links.set(prefix + row.id, row.bdtns);
    targets.add(row.bdtns);
    last = row.id;
  }
  return links;
}

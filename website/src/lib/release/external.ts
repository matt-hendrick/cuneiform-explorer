import { projectName } from "./edition";
import type { FileEntry, TabletRow } from "./types";
import { ReleaseError } from "./validate";

export const EXTERNAL = "edition-links-v1.json";

export interface Link { label: string; url: string }

function isLink(row: unknown): row is { id: string; source: string; url: string } {
  return typeof row === "object" && row !== null && Object.keys(row).length === 3 &&
    "id" in row && typeof row.id === "string" && "source" in row && typeof row.source === "string" &&
    "url" in row && typeof row.url === "string";
}

function label(id: string, source: string, url: string) {
  if (source === "ORACC") {
    const match = /^https:\/\/oracc\.museum\.upenn\.edu\/([a-z0-9_-]+(?:\/[a-z0-9_-]+)*)\/(P\d{6})\/html$/.exec(url);
    if (match?.[2] === id) return projectName(match[1]!);
  } else if (source === "BDTNS") {
    const number = /^https:\/\/bdtns\.cesga\.es\/catalogo_directo_new\.php\?numBDTS=(\d{6})$/.exec(url)?.[1];
    if (number && number !== "000000") return "BDTNS " + number;
  } else if (source === "eBL") {
    const fragment = /^https:\/\/www\.ebl\.lmu\.de\/fragmentarium\/([a-zA-Z0-9.,_-]+)$/.exec(url)?.[1];
    if (fragment && fragment !== "." && fragment !== "..") return "eBL " + fragment;
  }
  throw new ReleaseError(EXTERNAL + ": invalid edition URL for " + id);
}

/** Confirmed readings at the source. No lines, postings or indexed edition IDs. */
export function externalEditions(bytes: Uint8Array, entry: FileEntry, tablets: TabletRow[]) {
  let rows: unknown;
  try {
    rows = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes));
  } catch {
    throw new ReleaseError(EXTERNAL + ": invalid UTF-8 JSON");
  }
  if (!Array.isArray(rows) || rows.length !== entry.rows) throw new ReleaseError(EXTERNAL + ": unexpected row count");
  // The catalogue ID can identify an edition even when the supplied photo belongs to another object.
  const eligible = new Set(tablets.filter(t => !t.edited && (t.status === "drafted" || t.withheld === "wrong_object")).map(t => t.id));
  const links = new Map<string, Link[]>();
  for (const row of rows as unknown[]) {
    if (!isLink(row) || !eligible.has(row.id)) {
      throw new ReleaseError(EXTERNAL + ": ineligible tablet or malformed edition link");
    }
    const { id, source, url } = row;
    const group = links.get(id) ?? [];
    if (group.some(e => e.url === url)) throw new ReleaseError(EXTERNAL + ": duplicate link for " + id);
    group.push({ label: label(id, source, url), url });
    links.set(id, group);
  }
  return links;
}

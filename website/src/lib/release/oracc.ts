import type { OraccEdition } from "./edition";
import type { EditedRow, Tables } from "./types";
import { ReleaseError } from "./validate";

export const ORACC = "oracc-v1.json";

function valid(value: unknown): value is OraccEdition {
  if (!value || typeof value !== "object") return false;
  const e = value as Partial<OraccEdition>;
  return Number.isSafeInteger(e.tid) && Number.isSafeInteger(e.firstLine) && Number.isSafeInteger(e.lines)
    && typeof e.lines === "number" && e.lines > 0
    && typeof e.id === "string" && /^P[0-9]{6}$/.test(e.id)
    && typeof e.project === "string" && /^[a-z0-9_-]+(?:\/[a-z0-9_-]+)*$/.test(e.project)
    && e.url === `https://oracc.museum.upenn.edu/${e.project}/${e.id}/html`
    && typeof e.credit === "string" && e.credit.trim() !== "";
}

/** Each posting belongs to exactly one project, even if the tablet has several editions. */
export function oraccEditions(bytes: Uint8Array | undefined, count: number, tables: Tables) {
  let records: unknown = [];
  if (bytes) {
    try {
      records = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes));
    } catch {
      throw new ReleaseError(ORACC + ": invalid UTF-8 JSON");
    }
  }
  if (!Array.isArray(records) || records.length !== count) throw new ReleaseError(ORACC + ": unexpected edition count");
  const byEdition = groupProjects(records);
  checkCoverage(byEdition, tables);
  for (const t of tables["tablets.parquet"]) {
    if (t.edition?.startsWith("oracc:") && (t.edition !== "oracc:" + t.id || !byEdition.has(t.edition))) {
      throw new ReleaseError(ORACC + ": wrong tablet for " + t.id);
    }
  }
  return byEdition;
}

type Projects = Map<string, OraccEdition[]>;

function groupProjects(records: unknown[]): Projects {
  const byEdition: Projects = new Map();
  let last = -1;
  for (const record of records) {
    if (!valid(record) || record.tid < last) throw new ReleaseError(ORACC + ": invalid or unsorted edition");
    last = record.tid;
    const key = "oracc:" + record.id;
    const projects = byEdition.get(key) ?? [];
    const prev = projects.at(-1);
    if ((prev && record.tid !== prev.tid) || record.firstLine !== (prev ? prev.firstLine + prev.lines : 0)
      || projects.some(p => p.project === record.project)) {
      throw new ReleaseError(ORACC + ": ambiguous project or line range for " + key);
    }
    projects.push(record);
    byEdition.set(key, projects);
  }
  return byEdition;
}

function lineCounts(byEdition: Projects, tables: Tables) {
  const counts = new Map<number, number>();
  if (byEdition.size) {
    const tids = new Set([...byEdition.values()].map(list => list[0]!.tid));
    for (const l of tables["edited_lines.parquet"]) {
      if (!tids.has(l.tid)) continue;
      if (l.line !== (counts.get(l.tid) ?? 0)) throw new ReleaseError(`${ORACC}: invalid line number for ${l.tid}`);
      counts.set(l.tid, l.line + 1);
    }
  }
  return counts;
}

function ownSource(e: EditedRow) {
  return e.lines_from === e.edition && e.cdli_id === null && e.cdli_url === null && !e.ebl_ids.length && !e.ebl_urls.length;
}

function checkCoverage(byEdition: Projects, tables: Tables) {
  const pending = new Set(byEdition.keys());
  const counts = lineCounts(byEdition, tables);
  for (const e of tables["edited.parquet"]) {
    if (!e.edition.startsWith("oracc:") && !e.lines_from.startsWith("oracc:")) continue;
    const end = byEdition.get(e.edition)?.at(-1);
    if (!pending.delete(e.edition) || e.tid !== end?.tid || !ownSource(e)
      || e.n_lines !== counts.get(e.tid) || e.n_lines !== end.firstLine + end.lines) {
      throw new ReleaseError(ORACC + ": source or line mismatch for " + e.edition);
    }
  }
  if (pending.size) throw new ReleaseError(ORACC + ": unlinked edition");
}

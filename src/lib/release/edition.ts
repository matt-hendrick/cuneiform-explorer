import type { EditedRow, Tables } from "./types";

/** Linked text records may lack usable signs. A catalogue cross-reference alone is never a reading. */
export function unindexedTablets(tables: Tables) {
  const records = new Set(tables["tablets.parquet"].flatMap(t => t.edition ? [t.edition] : []));
  for (const e of tables["edited.parquet"]) if (e.n_signs > 0) records.delete(e.edition);
  return records;
}

export function editionStatus(linked: boolean, unindexed = false) {
  if (!linked) return "No indexed edition in this release";
  return unindexed ? "Text record only · No indexed signs" : "Indexed edition";
}

/** One credited project and its zero-based line range within a tablet. */
export interface OraccEdition {
  tid: number;
  id: string;
  project: string;
  url: string;
  credit: string;
  firstLine: number;
  lines: number;
}

export type ProjectLink = Pick<OraccEdition, "firstLine" | "lines" | "url" | "project">;

export function projectAt(projects: ProjectLink[] | undefined, line: number) {
  if (!projects) return;
  const match = projects.find(p => line >= p.firstLine && line < p.firstLine + p.lines);
  if (!match) throw new Error(`Missing ORACC attribution for line ${line}`);
  return match;
}

export function sourceLabel(source: string) {
  return source === "ebl" ? "eBL" : source.toUpperCase();
}

export function projectName(project: string) {
  return "ORACC · " + project.replace(/^saao\/saa0?/, "SAA ").replace("dcclt/signlists", "DCCLT Sign Lists")
    .replace(/^[a-z]+$/, s => s.toUpperCase());
}

/** The source of the lines indexed for this tablet. */
export function indexedEdition(row: EditedRow, projects?: ProjectLink[], line = 0) {
  const separator = row.lines_from.indexOf(":");
  const source = row.lines_from.slice(0, separator);
  const id = row.lines_from.slice(separator + 1);
  if (source === "cdli" && id === row.cdli_id && row.cdli_url) {
    return { source, id, url: row.cdli_url } as const;
  }
  if (source === "oracc") {
    const match = projectAt(projects, line);
    if (match) return { source, id, url: match.url } as const;
  }
  const url = row.ebl_urls[row.ebl_ids.indexOf(id)];
  if (source === "ebl" && url) return { source, id, url } as const;
  throw new Error(`edited: ${row.edition} has no source link for ${row.lines_from}`);
}

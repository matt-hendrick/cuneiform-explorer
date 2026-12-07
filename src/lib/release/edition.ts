import type { EditedRow } from "./types";

/** The source of the lines indexed for this tablet. */
export function indexedEdition(row: EditedRow) {
  const separator = row.lines_from.indexOf(":");
  const source = row.lines_from.slice(0, separator);
  const id = row.lines_from.slice(separator + 1);
  if (source === "cdli" && id === row.cdli_id && row.cdli_url) {
    return { source, id, url: row.cdli_url } as const;
  }
  const url = row.ebl_urls[row.ebl_ids.indexOf(id)];
  if (source === "ebl" && url) return { source, id, url } as const;
  throw new Error(`edited: ${row.edition} has no source link for ${row.lines_from}`);
}

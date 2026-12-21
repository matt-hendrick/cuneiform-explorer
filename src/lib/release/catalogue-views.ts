import type { FileEntry, TabletRow } from "./types";
import { ReleaseError } from "./validate";

export const CATALOGUE_VIEWS = "catalogue-views.json";

// The catalogue lists these resources for the object. No side or line correspondence is implied.
const labels = new Map([
  ["RTI", "a relightable view (RTI)"],
  ["drawing", "a drawing"],
  ["model", "a 3D model"],
]);
const list = new Intl.ListFormat("en");

function credited(t: TabletRow | undefined): boolean {
  if (t?.status !== "drafted" || t.photo_source !== "CDLI" ||
      !t.photo_credit?.trim() || t.photo_credit === "Photo via CDLI") return false;
  const photo = `https://cdli.earth/dl/photo/${t.id}`;
  return t.photo_page_url === `https://cdli.earth/artifacts/${Number(t.id.slice(1))}` &&
    (t.photo_url === `${photo}.jpg` || t.photo_url === `${photo}_d.jpg`);
}

function describe(roles: unknown, where: string): string {
  if (!Array.isArray(roles) || !roles.length) throw new ReleaseError(`${where}: expected at least one view`);
  const descriptions: string[] = [];
  let last = "";
  for (const role of roles) {
    const label = typeof role === "string" && labels.get(role);
    if (!label || role <= last) throw new ReleaseError(`${where}: expected known, unique views in increasing order`);
    descriptions.push(label);
    last = role;
  }
  return list.format(descriptions);
}

/** Optional, already hash-checked release input. Keep the destination on the tablet's own photo record. */
export function catalogueViews(
  bytes: Uint8Array, entry: FileEntry, tablets: TabletRow[],
): ReadonlyMap<string, string> {
  let rows: unknown;
  try {
    rows = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes));
  } catch {
    throw new ReleaseError(`${CATALOGUE_VIEWS}: invalid UTF-8 JSON`);
  }
  if (!Array.isArray(rows) || rows.length !== entry.rows) {
    throw new ReleaseError(`${CATALOGUE_VIEWS}: expected an array matching the manifest row count`);
  }
  const byId = new Map(tablets.map((t) => [t.id, t]));
  const cues = new Map<string, string>();
  let previous = "";
  for (const [index, row] of rows.entries()) {
    const where = `${CATALOGUE_VIEWS} row ${index + 1}`;
    if (!Array.isArray(row) || row.length !== 2 || typeof row[0] !== "string" ||
        !/^P[0-9]{6}$/.test(row[0]) || row[0] === "P000000" || row[0] <= previous) {
      throw new ReleaseError(`${where}: expected a unique CDLI ID in increasing order and its views`);
    }
    const id = row[0];
    previous = id;
    if (!credited(byId.get(id))) {
      throw new ReleaseError(`${where}: ${id} needs a draft with a credited CDLI photo and matching page`);
    }
    cues.set(id, describe(row[1], where));
  }
  return cues;
}

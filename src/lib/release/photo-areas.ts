import type { Release } from "./read";
import type { LineRow, TabletRow, Face } from "./types";
import { ReleaseError } from "./validate";

export const AREAS = "photo-areas-v1.json";
export interface Area { x: number; y: number; width: number; height: number }

// A reading may identify a neighborhood even without trustworthy individual sign points.
export function photoAreas({ info, files, tables }: Pick<Release, "info" | "files" | "tables">) {
  const entry = info.files[AREAS];
  if (!entry) return;
  const data: unknown = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(files.get(AREAS)));
  const pending = indexRows(parseRows(data, info, entry.rows));
  const byId = new Map(tables["tablets.parquet"].map(t => [t.tid, t]));
  const regions = new Map<LineRow, Area>();
  for (const row of tables["lines.parquet"]) {
    const pair = pending.get(row.tid)?.get(row.line);
    if (!pair) continue;
    const [top, bottom] = pair;
    const t = byId.get(row.tid);
    regions.set(row, areaFor(t, row, top, bottom));
  }
  if (regions.size !== entry.rows) throw new ReleaseError(AREAS + ": missing line");
  return regions;
}

function parseRows(data: unknown, info: Release["info"], count: number | null): unknown[] {
  if (!data || typeof data !== "object" ||
      !("lines" in data) || data.lines !== info.files["lines.parquet"]!.sha256 ||
      !("tablets" in data) || data.tablets !== info.files["tablets.parquet"]!.sha256 ||
      !("areas" in data) || !Array.isArray(data.areas) || data.areas.length !== count) {
    throw new ReleaseError(AREAS + ": mismatched release or count");
  }
  return data.areas;
}

function indexRows(rows: unknown[]) {
  const pending = new Map<number, Map<number, [number, number]>>();
  for (const a of rows) {
    if (!Array.isArray(a) || a.length !== 4 || !a.every(Number.isFinite)) {
      throw new ReleaseError(AREAS + ": invalid area");
    }
    const [id, line, top, bottom] = a as [number, number, number, number];
    const group = pending.get(id) ?? new Map<number, [number, number]>();
    if (group.has(line)) throw new ReleaseError(AREAS + ": duplicate line");
    group.set(line, [top, bottom]);
    pending.set(id, group);
  }
  return pending;
}

function fits(face: Face, tablet: TabletRow, top: number, bottom: number) {
  return face.x >= 0 && face.w > 0 && face.x + face.w <= (tablet.photo_read_width ?? 0)
    && 0 <= face.y && face.y <= top && top < bottom && bottom <= face.y + face.h
    && face.y + face.h <= (tablet.photo_read_height ?? 0);
}

function areaFor(t: TabletRow | undefined, row: LineRow, top: number, bottom: number): Area {
  const matches = t?.faces?.filter(f => f.surface === row.surface);
  const face = matches?.[0];
  if (t?.status !== "drafted" || t.photo_display !== "inline" || t.positions_withheld ||
      !["obverse", "reverse"].includes(row.surface) || row.position_frame === "photo" ||
      matches?.length !== 1 || !face || !fits(face, t, top, bottom)) {
    throw new ReleaseError(`${AREAS}: invalid face or line for ${row.tid}`);
  }
  return { x: face.x + face.w / 2, y: (top + bottom) / 2, width: face.w, height: bottom - top };
}

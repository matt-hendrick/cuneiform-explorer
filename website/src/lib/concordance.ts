import { displayPoints } from "./release/display-points";
import { isEnvelope } from "./envelope";
import type { EnvelopePhoto } from "./release/types";
import type { Line, Tablet } from "./release/model";
import type { PhotoRecord } from "./photo-check";

export type SignKey = [tid: number, periodKey: string, count: number];

export interface SignEntry {
  name: string;
  total: number;
  key: string;
}

function canCrop(line: Line, photo: Witness["photo"]) {
  return photo.display === "inline" && !photo.positionsWithheld && !isEnvelope(line.surface);
}

export function signDetail(line: Line, i: number, photo: Witness["photo"]) {
  return canCrop(line, photo) ? detail(line, i, photo.read) : null;
}

// Confidence is in [0,1]. Keep even an unscored crop ahead of a text-only hit.
export function signRank(line: Line, i: number, crop: boolean) {
  return (crop ? 3 : 0) + ((line.estimate?.confidence ?? line.signP)?.[i] ?? -1);
}

export function representative(hits: { line: Line; i: number }[], regions: ReturnType<typeof detail>[]) {
  let best = 0, rank = -Infinity;
  for (const [index, { line, i }] of hits.entries()) {
    const score = signRank(line, i, !!regions[index]);
    if (score > rank) { best = index; rank = score; }
  }
  return best;
}

// Equivalent to detail() availability for an entire line. Only the client
// needs the actual crop widths. Avoid a nearest-neighbour scan per sign.
export function usableCrops(line: Line, photo: Witness["photo"]) {
  if (!canCrop(line, photo)) return;
  const points = displayPoints(line);
  if (!points) return;
  const { x, y } = points;
  if (x.length === 1) return [!!detail(line, 0, photo.read)];
  const [w, h] = photo.read;
  const inside = x.map((v, i) => v >= 0 && v < w && y[i]! >= 0 && y[i]! < h);
  if (inside.filter(Boolean).length < 2) return;
  if (x.every((v, i) => !i || v - x[i - 1]! >= 1)) return inside;

  return isolatedPoints(x, y, w, inside);
}

function isolatedPoints(x: number[], y: number[], w: number, inside: boolean[]) {
  // Points in one half-pixel cell are always too close. Only singleton
  // cells need testing, so each point is visited by at most 25 neighbours.
  const stride = 2 * w + 5;
  const cells = new Map<number, number[]>();
  for (const [i, valid] of inside.entries()) {
    if (!valid) continue;
    const key = Math.floor(x[i]! * 2) + stride * Math.floor(y[i]! * 2);
    const cell = cells.get(key);
    if (cell) cell.push(i);
    else cells.set(key, [i]);
  }
  for (const [key, indices] of cells) {
    if (indices.length > 1) {
      for (const i of indices) inside[i] = false;
      continue;
    }
    const i = indices[0]!;
    for (let dx = -2; dx <= 2; dx++) for (let dy = -2; dy <= 2; dy++) {
      const near = cells.get(key + dx + stride * dy);
      if (near?.some(j => j !== i && Math.hypot(x[i]! - x[j]!, y[i]! - y[j]!) < 1)) inside[i] = false;
    }
  }
  return inside;
}

export interface Witness {
  envelope?: EnvelopePhoto | null;
  id: string;
  period: string;
  periodKey: string;
  model: string;
  provenience: string | null;
  photo: PhotoRecord & {
    display?: "inline" | "link" | null;
    licence?: string | null;
    licence_url?: string | null;
    overlayCredit?: string;
    url: string;
    source: string;
    credit: string | null;
    page: string | null;
    bytes: number | null;
  };
  lines: Line[];
}

export function witness({ row, period, lines }: Tablet, overlayCredit?: string): Witness {
  return {
    ...(row.envelope_photo && { envelope: row.envelope_photo }), id: row.id, period: period.period, periodKey: row.period, model: row.model, provenience: row.provenience, lines,
    photo: {
      ...(row.photo_display && { display: row.photo_display }),
      ...(row.photo_licence && row.photo_licence_url && { licence: row.photo_licence, licence_url: row.photo_licence_url }),
      ...(row.photo_display === "inline" && overlayCredit && { overlayCredit }),
      positionsWithheld: row.positions_withheld ?? null,
      url: row.photo_url!, source: row.photo_source ?? new URL(row.photo_url!).hostname,
      credit: row.photo_credit, page: row.photo_page_url, bytes: row.photo_bytes,
      read: [row.photo_read_width!, row.photo_read_height!], sha256: row.photo_sha256,
      maxSide: row.photo_max_side, cors: row.photo_cors === true,
    },
  };
}

// Sign ordinal, never the spelling of the word, identifies a particular occurrence.
export function occurrences(lines: Line[], name: string) {
  return lines.flatMap((line) => line.signs.flatMap((sign, i) => {
    if (sign !== name) return [];
    const words = line.tokens.filter((t) => t.signs.includes(i)).flatMap((t) => t.reading ?? []);
    return [{ line, i, words }];
  }));
}

// A window around a point, never a claim about sign boundaries. Keep neighbouring
// clay visible. Check for coincident positions within the same line.
export function detail(line: Line, i: number, [w, h]: PhotoRecord["read"]) {
  const points = displayPoints(line);
  if (!points) return null;
  const {x: xs, y: ys} = points;
  const x = xs[i]!, y = ys[i]!;
  if (!(x >= 0 && x < w && y >= 0 && y < h)) return null;
  if (xs.length === 1 && line.estimate && line.area) {
    const width = Math.min(2 * line.area.height, line.area.width, w, h * 2);
    return width > 0 ? {x, y, width} : null;
  }
  const distances = xs.flatMap((u, j) => {
    const v = ys[j]!;
    return j !== i && u >= 0 && u < w && v >= 0 && v < h ? [Math.hypot(u - x, v - y)] : [];
  });
  const step = Math.min(...distances);
  if (!Number.isFinite(step) || step < 1) return null;
  const width = Math.min(Math.max(5 * step, Math.min(w, h) / 5), w, h * 2);
  return { x, y, width };
}

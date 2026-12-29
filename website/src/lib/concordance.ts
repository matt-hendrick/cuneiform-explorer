import { displayPoints } from "./release/display-points";
import type { EnvelopePhoto } from "./release/types";
import type { Line, Tablet } from "./release/model";
import type { PhotoRecord } from "./photo-check";

export interface SignEntry {
  name: string;
  total: number;
  key: string;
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

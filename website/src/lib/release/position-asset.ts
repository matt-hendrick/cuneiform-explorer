import { displayPoints } from "./display-points";
import { createHash } from "node:crypto";
import type { Line } from "./model";
import type { ReleaseInfo, TabletRow } from "./types";

// The same tablet can be re-read under the same identifier. Bind the URL
// to the exact overlay, source line table and release that produced the page.
export function positionAsset(info: ReleaseInfo, row: TabletRow, lines: Line[]) {
  const body = JSON.stringify({
    tablet: row.id,
    release: info.release,
    source: info.files["lines.parquet"]!.sha256,
    frame: "photo",
    lines: lines.flatMap(l => {
      const points = displayPoints(l);
      return points ? [[l.line, points.x, points.y, points.confidence]] : [];
    }),
    faces: row.faces,
    areas: lines.filter(l => l.area).map(l => [l.line, l.area]),
  });
  const digest = createHash("sha256").update(body).digest("hex");
  return { key: `${row.id}.${digest}`, body };
}

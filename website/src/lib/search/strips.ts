import { displayPoints } from "../release/display-points";
import { detail, type Witness } from "../concordance";
import { lineBounds } from "../line-bounds";
import type { DraftLine } from "./data";
import type { Result } from "./engine";

// One strip per matching line in hit order. Check the whole line as search
// data and photo data can belong to different releases after a cache change.
export function matchingStrips(witness: Witness, id: string, result: Result, drafts: Map<string, DraftLine>) {
  if (id !== witness.id) throw new Error("Tablet mismatch");
  const grouped = new Map<number, Set<number>>();
  for (const { line, start, length } of result.hits) {
    const selected = grouped.get(line) ?? new Set<number>();
    if (start < 0 || length < 1 || start + length > (drafts.get(`${result.tid}:${line}`)?.signs.length ?? 0)) {
      throw new Error("Invalid search span");
    }
    for (let i = start; i < start + length; i++) selected.add(i);
    grouped.set(line, selected);
  }
  return [...grouped].map(([number, selected]) => {
    const draft = drafts.get(`${result.tid}:${number}`)!;
    const line = witness.lines.find((l) => l.line === number);
    if (line?.surface !== draft.surface || line.label !== draft.label ||
        line.signs.length !== draft.signs.length || line.signs.some((s, i) => s !== draft.signs[i] || line.signP?.[i] !== draft.p?.[i])) {
      throw new Error("Search line mismatch");
    }
    const size = witness.photo.read;
    const points = displayPoints(line);
    const region = points && [...selected].every((i) => detail(line, i, size))
      ? lineBounds(points.x.map((x, i) => [x, points.y[i]!]), size)
      : line.area;
    return { line, selected, region };
  });
}

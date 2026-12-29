import { lineReference } from "./passage-link";
import type { Line } from "./release/model";
import { signName } from "./translit";

type ReadingLine = Pick<Line, "signs" | "surface" | "column" | "label">;

/** One label per surface. A long run on a mixed line can escape a whole-surface
 * warning. Give the longest run's location and length without judging the reading. */
export function repeatLabels(lines: ReadingLine[], flagged: string[]) {
  const labels = new Map(flagged.map((surface) => [surface, surface]));
  const longest = new Map<string, number>();
  for (const line of lines) {
    const { signs, surface } = line;
    for (let start = 0; start < signs.length;) {
      const name = signs[start]!;
      let end = start + 1;
      while (end < signs.length && signs[end] === name) end++;
      const length = end - start;
      start = end;
      if (length < 10 || length <= (longest.get(surface) ?? 0)) continue;
      // Unknown signs, gaps and unspecified counts are not named repetitions.
      if (!/[a-z]/i.test(name) || /^(?:[<|]?(?:x+|n|unk|unknown)[>|]?)(?:\(|$)/i.test(name)) continue;
      longest.set(surface, length);
      labels.set(surface, `${lineReference(line)} · ${length} consecutive ${signName(name)}`);
    }
  }
  return [...labels.values()];
}

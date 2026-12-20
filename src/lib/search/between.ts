import type { Line } from "../release/model";
import { SignKeys } from "./query";

export type Match = [tid: number, line: number, start: number, between: string[]];
export type Pairs = Record<string, Match[]>;
export interface Directory { names: string[]; shards: Record<string, string> }

export function indexLine(pairs: Map<string, Match[]>, tid: number, { signs, line }: Pick<Line, "signs" | "line">) {
  for (let i = 0; i < signs.length; i++) {
    for (let j = i + 1; j <= i + 3 && j < signs.length; j++) {
      const key = `${signs[i]!} ${signs[j]!}`;
      const hits = pairs.get(key) ?? [];
      hits.push([tid, line, i, signs.slice(i + 1, j)]);
      pairs.set(key, hits);
    }
  }
}

export function parsePair(params: URLSearchParams, names: string[]) {
  const keys = new SignKeys(names);
  function get(field: string) {
    const values = params.getAll(field);
    const name = values.length === 1 && keys.resolve(values[0]!);
    if (!name) throw new Error(`Enter one known sign for the ${field} position.`);
    return name;
  }
  return [get("first"), get("last")] as const;
}

export function groupMatches(matches: Match[]) {
  const groups = new Map<string, Match[]>();
  for (const hit of matches) {
    const key = hit[3].join(" ");
    const rows = groups.get(key) ?? [];
    rows.push(hit);
    groups.set(key, rows);
  }
  return [...groups.entries()].sort(([a, u], [b, v]) => v.length - u.length || a.localeCompare(b));
}

export function checkedLine(lines: Line[], pair: readonly [string, string], [, number, start, inside]: Match) {
  const line = lines.find((l) => l.line === number);
  const expected = [pair[0], ...inside, pair[1]];
  if (!line || !Number.isSafeInteger(start) || start < 0 || inside.length > 2 ||
      expected.some((s, i) => line.signs[start + i] !== s)) throw new Error("Search and reading disagree.");
  return line;
}

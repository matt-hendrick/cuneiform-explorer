import { expect, test } from "vitest";
import { groupMatches, indexLine, parsePair, type Match } from "../../src/lib/search/between";

test("every overlapping within-line span survives grouping, including adjacency", () => {
  const index = new Map<string, Match[]>();
  indexLine(index, 12, { line: 4, signs: ["A", "A", "A", "A", "B"] });
  indexLine(index, 12, { line: 5, signs: ["A"] });
  expect(groupMatches(index.get("A A")!)).toEqual([
    ["", [[12, 4, 0, []], [12, 4, 1, []], [12, 4, 2, []]]],
    ["A", [[12, 4, 0, ["A"]], [12, 4, 1, ["A"]]]],
    ["A A", [[12, 4, 0, ["A", "A"]]]],
  ]);
  expect(index.has("B A")).toBe(false);
  expect(index.get("A B")?.map((x) => x[2])).toEqual([1, 2, 3]);
});

test("resolve a single known sign at each end", () => {
  const pair = (query: string) => parsePair(new URLSearchParams(query), ["SZU", "TI", "LU2"]);
  expect(pair("first=šu&last=lu₂")).toEqual(["SZU", "LU2"]);
  for (const q of ["last=TI", "first=TI&last=*", "first=SZU+TI&last=TI", "first=TI&first=TI&last=TI"]) {
    expect(() => pair(q)).toThrow("one known sign");
  }
});

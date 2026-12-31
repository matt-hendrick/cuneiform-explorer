import { expect, test } from "vitest";
import { encodeShard, parseShard, type Posting } from "../../src/lib/release/shards";
import type { NamesChunk } from "../../src/lib/search/data";
import type { Source } from "../../src/lib/search/engine";
import { readerParallels } from "../../src/lib/search/reader-parallels";

function fixture(postings: Record<string, Posting[]>) {
  const calls: string[] = [];
  const names: NamesChunk = {
    0: ["P123456", null, null, null, null],
    1: ["BM.1234", null, null, "P123456", "https://example.org/1234"],
    2: ["P234567", null, null, null, null],
  };
  names[0]![11] = "Hellenistic";
  names[2]![9] = ["one", "two"].map((project, i) =>
    ({ project, firstLine: i * 2, lines: 2, url: "https://example.org/" + project }));
  function unused(): never { throw Error("Unexpected data request"); }
  const source: Source = {
    catalog: () => Promise.resolve({
      tid: [0, 1, 2], kind: [0, 2, 3], edited: [1, 1, 1], projectStarts: { 2: [0, 2] },
      facets: { period: ["Late Babylonian"], provenience: [], genre: [], collection: [] },
      period: [0, 0, 0], provenience: [], genre: [], collection: [], idShards: [],
    }),
    names: () => Promise.resolve(names),
    shard: (n, key) => {
      calls.push(key);
      return Promise.resolve(parseShard(encodeShard(n, key, postings), key));
    },
    checks: unused, drafts: unused, editedLines: unused, words: unused, facts: unused, ids: unused,
  };
  return { source, calls };
}
const at = (tid: number, line: number, pos: number) => ({ tid, line, pos });

test("distinct sequences, precise input example and one result per linked tablet", async () => {
  const { source } = fixture({
    "A B C": [at(0, 5, 0), at(0, 7, 2), at(1, 0, 1)],
    "B C D": [at(0, 7, 3), at(1, 0, 2)],
    "C D E": [at(0, 7, 4), at(2, 2, 1)],
    "D E F": [at(2, 2, 2)],
  });
  const lines = ["A B C", "", "A B C D E F"].map(s => s.split(" "));
  const { total, checked, matches } = await readerParallels(lines, source);
  expect([total, checked]).toEqual([4, 4]);
  expect(matches).toEqual([
    { id: "P123456", period: "Hellenistic", source: "OCR", href: "/tablets/P123456/#line-7",
      shared: 3, line: 3, example: "A B C D E" },
    { id: "P234567", period: "Late Babylonian", source: "ORACC", href: "https://example.org/two",
      shared: 2, line: 3, example: "C D E F" },
  ]);
  // The tablet being edited: neither its photo reading nor an edition carrying its number is a parallel.
  const self = await readerParallels(lines, source, new Set(["P123456"]));
  expect(self.matches.map(m => m.id)).toEqual(["P234567"]);
});

test("unrelated occurrences, separate ORACC editions and generic phrases cannot pool evidence", async () => {
  const { source } = fixture({
    "A B C": [at(0, 0, 0), at(2, 1, 0)],
    "B C D": [at(0, 1, 1), at(2, 2, 1)],
    "E F G": [at(2, 1, 3)],
    "F G H": [at(2, 2, 4)],
  });
  const lines = ["A B C D", "E F G <unk> F G H"].map(s => s.split(" "));
  expect(await readerParallels(lines, source)).toEqual({ total: 4, checked: 4, matches: [] });
  const common = fixture({
    "A B C": [0, 1, 2].map(i => at(i, 0, 0)),
    "B C D": [0, 1, 2].map(i => at(i, 0, 1)),
  });
  expect((await readerParallels([lines[0]!], common.source)).matches).toEqual([]);
});

test("only hashed shard keys are requested, once each, with bounded sampling on long readings", async () => {
  const { source, calls } = fixture({});
  await readerParallels([["A", "B", "C"], ["A", "B", "C"]], source);
  expect(calls).toEqual([]);
  const signs = Array.from({ length: 100 }, (_, i) => "SIGN" + String(i));
  const result = await readerParallels([signs], source);
  expect(result).toEqual({ total: 98, checked: 36, matches: [] });
  expect(calls.length).toBeGreaterThan(0);
  expect(calls.length).toBeLessThanOrEqual(36);
  expect(new Set(calls).size).toBe(calls.length);
  expect(calls.every(key => /^[a-f0-9]{2}$/.test(key))).toBe(true);
});

test("repetitions alone cannot change the suggested passage or outrank a mixed sequence", async () => {
  const { source } = fixture({
    "AN NU BA": [at(0, 1, 0)],
    "NU BA TI": [at(0, 1, 1)],
    "DISZ DISZ DISZ": Array.from({ length: 6 }, (_, i) => at(0, 9, i)),
  });
  const line = ["AN", "NU", "BA", "TI"];
  const original = await readerParallels([line], source);
  expect(original.matches[0]?.example).toBe("AN NU BA TI");
  expect(await readerParallels([line, Array<string>(8).fill("DISZ")], source)).toEqual(original);
});

test("isolated triples count, but a longer run does not shift the sample of a long reading", async () => {
  const { source } = fixture({});
  const triple = ["U", "U", "U"];
  const signs = Array.from({ length: 100 }, (_, i) => "SIGN" + String(i));
  expect(await readerParallels([triple, triple, signs], source)).toMatchObject({ total: 99, checked: 36 });
  expect(await readerParallels([triple, [...triple, "U"], signs], source)).toMatchObject({ total: 98, checked: 35 });
});

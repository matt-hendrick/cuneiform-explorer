import { expect, test } from "vitest";
import { adjacentPassages } from "../../src/lib/release/adjacent";
import { encodeShard, parseShard, type Posting } from "../../src/lib/release/shards";
import { GramPool, type Passage } from "../../src/lib/release/similar";

const row = (line: number, label = line + 1) => ({
  tid: 1, line, surface: "reverse", column: "0", label: String(label), n_signs: 4,
});

function pair(n: number): Passage {
  return { draft: { ...row(n), signs: ["HA", "ZA", "AN", "NU"] }, start: 0, length: 4,
    indexed: row(n + 2), frequency: 1 };
}

test("P255568 and P267512 can share two consecutive starts outside the three longest examples", () => {
  // The draft starts on reverse 7?8 and the edition on reverse 9?10.
  const lines = [pair(6), pair(7)].map(p => p.draft);
  const grams: Record<string, Posting[]> = {};
  const indexed = [];
  for (const i of [0, 1, 2, 6, 7]) {
    const signs = i < 3 ? ["A", "B", String(i), "C", "D"] : lines[i - 6]!.signs;
    if (i < 3) lines.push({ ...row(i), signs });
    const line = i < 3 ? i * 2 : i + 2;
    indexed.push({ ...row(line), n_signs: signs.length });
    for (let pos = 0; pos + 3 <= signs.length; pos++) {
      (grams[signs.slice(pos, pos + 3).join(" ")] ??= []).push({ tid: 1, line, pos });
    }
  }
  const shard = parseShard(encodeShard(3, "00", grams), "triples");
  const pool = new GramPool([shard], new Set([1, 2]), indexed);
  const [result] = pool.rank(lines.sort((a, b) => a.line - b.line), 1);
  expect(result!.shared).toBe(11);
  expect(result!.score).toBeCloseTo(11 * Math.log(2));
  expect([result!, ...result!.others].map(p => p.draft.line)).toEqual([0, 1, 2]);
  expect(result!.adjacent).toMatchObject({ repeated: true, total: 2, rows: [
    { draft: { label: "7" }, indexed: { label: "9" } },
    { draft: { label: "8" }, indexed: { label: "10" } },
  ] });
});

test("a visible sequence needs at most an order hint and a long sequence retains just three pairs", () => {
  const rows = Array.from({ length: 9 }, (_, i) => pair(i));
  const first = rows.slice(0, 3);
  expect(adjacentPassages(first, first)).toBeUndefined();
  expect(adjacentPassages(first, [first[0]!, first[2]!, first[1]!])).toEqual({ order: [1, 3, 2], repeated: true });
  expect(adjacentPassages(rows, first)).toEqual({ first: 3, total: 9, rows: rows.slice(3, 6), repeated: true });
});

test("neither missing lines nor changes in section, numbering or project can join two matches", () => {
  const a = pair(0), b = pair(1);
  for (const bad of [
    { ...b, indexed: { ...b.indexed, tid: 2 } },
    { ...b, length: 3 }, { ...b, draft: { ...b.draft, line: 2 } },
    { ...b, draft: { ...b.draft, surface: "edge" } }, { ...b, draft: { ...b.draft, label: "2'" } },
    { ...b, indexed: { ...b.indexed, column: "2" } }, { ...b, indexed: { ...b.indexed, label: "5" } },
    { ...b, indexed: { ...b.indexed, line: 4 } },
  ]) expect(adjacentPassages([a, bad], [])).toBeUndefined();
  // Three signs shared by two different numerical starts do not trigger the repetition note.
  const one = { ...a, draft: { ...a.draft, signs: ["1(DISZ)", "ZA", "AN", "NU"] } };
  const two = { ...b, draft: { ...b.draft, signs: ["2(DISZ)", "ZA", "AN", "NU"] } };
  expect(adjacentPassages([one, two], [])?.repeated).toBe(false);
  const projects = ["a", "b"].map((project, i) => ({ project, lines: 1, firstLine: i + 2, url: "/" + project }));
  expect(adjacentPassages([a, b], [], projects)).toBeUndefined();
  expect(() => adjacentPassages([a, b], [], projects.slice(0, 1))).toThrow("Missing ORACC attribution");
});

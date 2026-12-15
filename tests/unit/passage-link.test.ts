import { expect, test } from "vitest";
import { lineReference, passagePath, resolvePassage } from "../../src/lib/passage-link";
import { passageIdentity } from "../../src/lib/release/passage";

const file = (sha256: string) => ({ bytes: 1, rows: 1, sha256 });
const files = { "tablets.parquet": file("a"), "lines.parquet": file("b"), "words.parquet": file("c") };
const release = "Ur III #1";
const identity = passageIdentity({ release, files });
const lines = [{ line: 1 }, { line: 3 }, { line: 5 }];
const parse = (start: number, end?: number) =>
  new URL(passagePath(identity, "BM.1", start, end), "https://example.org").searchParams;

test("inclusive endpoints use released line IDs, with distinct side and column references", () => {
  const params = parse(3, 5);
  expect(params.get("release")).toBe(release);
  expect(params.get("tablet")).toBe("BM.1");
  expect(resolvePassage(params, identity, lines)).toEqual({ start: 1, end: 2 });
  expect(resolvePassage(parse(3), identity, lines)).toEqual({ start: 1, end: 1 });
  expect(lineReference({ surface: "reverse", column: "ii", label: "1" })).toBe("reverse col. ii 1");
});

test("incomplete, duplicate, reversed and stale targets cannot resolve to another line", () => {
  const missing = parse(1);
  missing.delete("from");
  const duplicate = parse(1);
  duplicate.append("to", "5");
  for (const params of [missing, duplicate, parse(2), parse(5, 1)]) {
    expect(() => resolvePassage(params, identity, lines)).toThrow();
  }
  for (const table of Object.keys(files)) {
    const changed = passageIdentity({ release, files: { ...files, [table]: file("d") } });
    expect(() => resolvePassage(parse(1), changed, lines)).toThrow("source data differ");
  }
});

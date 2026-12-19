import { isWholeLine, lineKey, occurrenceKey, resolveOccurrence, tabletPath, wholeLineKey } from "../../src/lib/occurrence";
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

test("a cited whole line stays on its release and cannot become a sign selection", () => {
  const key = lineKey(["MU", "USZ"]);
  const anchor = wholeLineKey(identity, "BM.1", 8, key);
  const path = tabletPath("BM.1", 8, anchor);
  const params = new URL(path, "https://example.org").searchParams;
  expect(isWholeLine(params, identity, "BM.1", 8, key)).toBe(true);
  expect(resolveOccurrence(params, identity, "BM.1", 8, key, 2)).toBeUndefined();
  expect(isWholeLine(params, { ...identity, release: "B" }, "BM.1", 8, key)).toBe(false);
  expect(isWholeLine(params, { ...identity, source: "other" }, "BM.1", 8, key)).toBe(false);
  expect(isWholeLine(params, identity, "BM.1", 8, "changed")).toBe(false);
  expect(isWholeLine(params, identity, "BM.1", 9, key)).toBe(false);
  expect(isWholeLine(params, identity, "BM.2", 8, key)).toBe(false);
  params.append("hit", anchor);
  expect(isWholeLine(params, identity, "BM.1", 8, key)).toBe(false);
  expect(tabletPath("BM.1", 8)).toBe("/tablets/BM.1/#line-8");
});

test("repeated matches retain their own positions and reject stale or ambiguous targets", () => {
  const id = "BM.1";
  const key = lineKey(["MU", "USZ", "SA", "MU", "USZ", "SA"]);
  for (const start of [0, 3]) {
    const hit = occurrenceKey(identity, id, key, { start, length: 3, line: 2 });
    for (const path of [tabletPath(id, 2, hit), passagePath(identity, id, 2, 2, hit)]) {
      const params = new URL(path, "https://example.org").searchParams;
      const resolve = (count = 6) => resolveOccurrence(params, identity, id, 2, key, count);
      expect(resolve()?.signs).toEqual([start, start + 1, start + 2]);
      expect(resolve(start + 2)).toBeUndefined();
      expect(resolveOccurrence(params, identity, id, 3, key, 6)).toBeUndefined();
      expect(resolveOccurrence(params, identity, id, 2, "changed", 6)).toBeUndefined();
      expect(resolveOccurrence(params, identity, "BM.2", 2, key, 6)).toBeUndefined();
      expect(resolveOccurrence(params, { ...identity, source: "other" }, id, 2, key, 6)).toBeUndefined();
      params.append("hit", hit);
      expect(resolve()).toBeUndefined();
    }
  }
});

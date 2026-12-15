import { expect, test } from "vitest";
import {
  parseCollection, previewCollection, resolveEntry, serializeCollection, type Catalogue, type Entry,
} from "../../src/lib/collection";

const entry: Entry = {
  tablet: "P100001", from: 0, to: 2, release: "r1", source: "a".repeat(64),
  citation: "A saved citation", note: "𒀭 · še\n<reconsider>",
};
const cat: Catalogue = {
  site: "https://example.org", built: "2026-12-01", release: entry.release, source: entry.source,
  tablets: new Map([["P100001", ["P100001", "CDLI", [[0, "obverse 1"], [2, "reverse 1"]]]]]),
};

test("versioned files retain notes and distinguish identical entries from conflicts", () => {
  const different = { ...entry, note: "another reading" };
  const whole = { ...entry, from: null, to: null };
  const incoming = [entry, different, different, whole, { ...entry, citation: "other" }];
  const entries = parseCollection(serializeCollection(incoming));
  expect(entries).toEqual(incoming);
  expect(previewCollection([entry], entries).map((r) => r.status)).toEqual(["duplicate", "conflict", "duplicate", "new", "conflict"]);
});

test("unavailable entries remain portable but never link to replacement lines or imported URLs", () => {
  const resolved = resolveEntry(cat, { ...entry });
  expect(resolved?.label).toBe("obverse 1–reverse 1");
  expect(resolved?.path).toContain("/passage/?tablet=P100001");
  for (const change of [{ tablet: "missing" }, { source: "b".repeat(64) }, { release: "old" }, { to: 1 }]) {
    const [saved] = parseCollection(serializeCollection([{ ...entry, ...change }]));
    expect(resolveEntry(cat, saved!)).toBeNull();
    expect(saved!.note).toBe(entry.note);
  }
});

test("an unsupported file or a single malformed item rejects the entire import", () => {
  expect(() => parseCollection("{")).toThrow("Invalid JSON");
  expect(() => parseCollection('{"format":"v2","entries":[]}')).toThrow("Unknown collection");
  for (const field of [{ from: null }, { to: -1 }, { to: 0.5 }, { note: {} }, { source: "bad" }, { extra: 1 }]) {
    const file = serializeCollection([entry, { ...entry, ...field } as Entry]);
    expect(() => parseCollection(file)).toThrow("Invalid entry 2");
  }
});

import { inspectCopy, recoveryText, updateCopy } from "../../src/lib/recovery";
import { expect, test } from "vitest";
import {
  parseCollection, previewCollection, resolveEntry, serializeCollection, type Catalogue, type Entry,
} from "../../src/lib/collection";

const entry: Entry = {
  hit: null, tablet: "P100001", from: 0, to: 2, release: "r1", source: "a".repeat(64),
  citation: "A saved citation", note: "𒀭 · še\n<reconsider>",
};
const cat: Catalogue = {
  site: "https://example.org", built: "2026-12-01", release: entry.release, source: entry.source,
  tablets: new Map([["P100001", ["P100001", "CDLI", [[0, "obverse 1", "abc", 5], [2, "reverse 1", "def", 4]]]]]),
};

test("citations follow the saved span on tablets with two photographs", () => {
  const mixed = structuredClone(cat);
  const item = mixed.tablets.get(entry.tablet)!;
  item[1] = "Both images";
  item[3] = { tablet: "Tablet source", envelope: "Envelope source", lines: [2] };
  expect(resolveEntry(mixed, entry)?.citation).toContain("Both images");
  expect(resolveEntry(mixed, { ...entry, from: 2 })?.citation).toContain("Envelope source");
  expect(resolveEntry(mixed, { ...entry, to: 0 })?.citation).toContain("Tablet source");
});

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

test("bookmark storage strips notes without mutating the file backup", () => {
  expect(inspectCopy(recoveryText([entry], false))).toEqual({ notes: false, entries: [{ ...entry, note: "" }] });
  expect(inspectCopy(recoveryText([entry], true))).toEqual({ notes: true, entries: [entry] });
  expect(() => inspectCopy("{")).toThrow("Invalid JSON");
  expect(inspectCopy(null)).toBeNull();
});

test("a stale writer cannot replace an updated or externally cleared copy", () => {
  const storage = {
    getItem: (): string | null => "newer", setItem: () => { throw new Error("unexpected write"); },
    removeItem: () => { throw new Error("unexpected clear"); },
  };
  expect(() => { updateCopy(storage, "older", "newest"); }).toThrow("changed");
  expect(() => { updateCopy(storage, "older", null); }).toThrow("changed");
  storage.getItem = () => null;
  expect(() => { updateCopy(storage, "newer", "newest"); }).toThrow("changed");
});

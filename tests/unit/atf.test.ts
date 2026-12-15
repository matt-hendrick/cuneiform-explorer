import { expect, test } from "vitest";
import { parseEdition, readingProblem, reviseEdition } from "../../src/lib/atf";

const source = { tablet: "P100001", release: "t0", sha256: "a".repeat(64), photo: "CDLI", url: "https://example.org/P100001.atf" };
const original = "\uFEFF&P100001 = P100001\r\n# doubt: '?'\r\n@tablet\r\n@obverse\r\n$ (no signs read)\r\n1.  mu? usz# [sa]\r\n@reverse\r\n@column 2\r\n1. 1(disz) {d}utu";
const edition = parseEdition(original, source.tablet, 2);

test("unchanged ATF preserves the BOM, line endings, whitespace, comments and final line", () => {
  const copy = reviseEdition(edition, source, new Map([[5, "mu? usz# [sa]"]]));
  expect(copy.atf).toBe(original);
  expect(copy.record.changes).toEqual([]);
});

test("edits address original file rows and preserve uncertainty, damage and restoration separately", () => {
  const changed = "sze? x# [mu usz-sa]";
  const { atf, record } = reviseEdition(edition, source, new Map([[8, changed]]));
  expect(atf).toContain(source.sha256);
  expect(atf).toContain("$ (no signs read)\r\n1.  mu? usz# [sa]\r\n@reverse");
  expect(atf.endsWith(`@column 2\r\n1. ${changed}`)).toBe(true);
  expect(parseEdition(atf, source.tablet, 2).readings.map((row) => row.original)).toEqual(["mu? usz# [sa]", changed]);
  expect(record.changes).toEqual([{ originalRow: 9, section: "reverse, column 2", label: "1", original: "1(disz) {d}utu", revised: changed }]);
});

test("rejects structural drift and unsupported edits, keeping legacy readings intact", () => {
  expect(() => parseEdition(original, "P999999", 2)).toThrow("identifier");
  expect(() => parseEdition(original, source.tablet, 3)).toThrow("Expected 3");
  expect(() => parseEdition(original + "\r\n1a. text", source.tablet, 3)).toThrow("Unsupported ATF");
  for (const bad of ["", "# comment", "2. mu", "mu\n@reverse", "mu ?", "sz[e", "{d}x]", "[]", "še", "mu??", "mu--ki", "mu!"]) {
    expect(() => reviseEdition(edition, source, new Map([[5, bad]])), bad).toThrow("obverse 1");
  }
  for (const good of ["1/2(disz)?", "{d?}en-lil2", "x [x] mu#", "|BAD3.AN|?-ki", "1(asz@c)?", "1/3(|ninda2x(sze.2(asz))|)?"]) {
    expect(readingProblem(good), good).toBeNull();
  }
});

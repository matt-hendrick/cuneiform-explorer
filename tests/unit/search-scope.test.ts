import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test } from "vitest";
import { readRelease } from "../../src/lib/release/read";
import { searchOptions, signOnlyPeriods } from "../../src/lib/search/build";
import type { Request } from "../../src/lib/search/engine";
import { describe as describeSearch, scopeConflict, wordScope } from "../../src/client/search-scope";
import { makeRelease, signOnlySecond } from "../fixture";

test("word scope distinguishes a sign-only period from a word index with no hits", async () => {
  const { info } = await readRelease(await makeRelease(mkdtempSync(join(tmpdir(), "words-")), signOnlySecond));
  const only = signOnlyPeriods(info);
  const words: Request = { scope: "line", floor: 0, texts: "all", edited: "any", facts: {}, mode: "words", text: "sze", facets: { period: "Old Assyrian" } };
  for (const floor of [0, 0.5]) {
    const problem = scopeConflict({ ...words, floor }, only);
    expect(problem?.message).toContain("Choose Signs");
    expect(problem).toMatchObject({ field: "period", value: "" });
  }
  expect(scopeConflict({ ...words, text: " " }, only)).toBeUndefined();
  expect(scopeConflict({ ...words, mode: "signs" }, only)).toBeUndefined();
  expect(scopeConflict({ ...words, facets: {} }, only)).toBeUndefined();
  expect(scopeConflict({ ...words, facets: { period: "Ur III" } }, only)).toBeUndefined();
  expect(wordScope({ ...words, facets: {} }, only)).toContain("Old Assyrian (signs only)");
  expect(wordScope(words, only)).toBeUndefined();
  expect(wordScope({ ...words, text: " ", facets: {} }, only)).toBeUndefined();
  // Across periods the applied search names the periods whose photo readings it cannot match.
  expect(describeSearch({ ...words, facets: {} }, only)).toContain("not Old Assyrian (signs only)");
  expect(describeSearch({ ...words, facets: { period: "Ur III" } }, only)).not.toContain("signs only");
  expect(describeSearch({ ...words, mode: "signs", facets: {} }, only)).not.toContain("signs only");
  expect(scopeConflict({ ...words, texts: "editions" }, only)?.field).toBe("texts");
  for (const kind of ["year", "month", "commodity"]) {
    const filtered = { ...words, mode: "signs" as const, text: "MU USZ", facts: { [kind]: "x" } };
    expect(scopeConflict(filtered, only)).toMatchObject({ field: "facts" });
    expect(scopeConflict(filtered, new Set(), only)?.message).toContain("Old Assyrian");
    expect(scopeConflict({ ...filtered, facets: { period: "Ur III" } }, only)).toBeUndefined();
  }
  info.periods.ur3!.period = "Old Assyrian";
  expect(signOnlyPeriods(info).size).toBe(0);
  expect(searchOptions(info).modes.map(([key]) => key)).toEqual(["signs", "words", "ids"]);
  info.periods.ur3!.words = null;
  expect(searchOptions(info).modes.map(([key]) => key)).toEqual(["signs", "ids"]);
});

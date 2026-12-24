import { describe, expect, test } from "vitest";
import { SignKeys, mentionsCount, normaliseId, normaliseReading, normaliseSign, parseSignQuery, parseWordQuery, runs } from "../../src/lib/search/query";

import { WORD_SHARDS, wordShardName, wordShardOf } from "../../src/lib/search/data";
import { literalSequence } from "../../src/lib/search/literal";

test("word lookups use two hex digits even for a leading zero", async () => {
  const names = Array.from({ length: WORD_SHARDS }, (_, i) => wordShardName(i));
  expect(new Set(names).size).toBe(256);
  expect(names.every((name) => /^[0-9a-f]{2}$/.test(name))).toBe(true);
  expect(await Promise.all(["en", "1(disz)", "udu"].map(wordShardOf))).toEqual(["09", "7a", "fc"]);
});

test("passage searches preserve sign identities and never turn a sign into query syntax", () => {
  expect(literalSequence(["S,A", "1/2(DISZ)"])).toBe("ṢA 1/2(DIŠ)");
  expect(literalSequence(["MU", "*", "SA"])).toBeNull();
  expect(literalSequence(["MU", "SA,AN"])).toBeNull();
  expect(literalSequence(["MU", "SA"], new SignKeys(["MU"]))).toBeNull();
});

const keys = new SignKeys(["MU", "USZ", "SA", "SZE", "GIR3", "|AMAR×PAP|", "2(DISZ)", "LU"]);

describe("sign names", () => {
  test.each([
    ["mu", "MU"],
    ["šE", "SZE"],
    ["gir₃", "GIR3"],
    ["2(diš)", "2(DISZ)"],
    ["|amarxpap|", "|AMAR×PAP|"],
  ])("%s is %s", (typed, name) => { expect(keys.resolve(typed)).toBe(name); });

  test("x outside a compound stays a letter", () => { expect(normaliseSign("x")).toBe("X"); });

  test("a sign list drops in as extra keys: readings resolve to their sign", () => {
    expect(keys.resolve("udu")).toBeNull();
    expect(new SignKeys(["LU"], [["udu", "LU"]]).resolve("UDU")).toBe("LU");
  });
});

describe("parseSignQuery", () => {
  test("explicit counts include fractions and unknown counts, unlike sign indices and wildcards", () => {
    const signs = new SignKeys(["SILA3", "NI", "1(DISZ)", "1/2(DISZ)", "N(DISZ)"]);
    for (const [query, expected] of [
      ["1(diš) sila₃ ni", true], ["sila3 ni, 1/2(disz) ni", true], ["N(DISZ) SILA3", true],
      ["* SILA3 NI", false], ["sila₃ ni", false],
    ] as const) {
      const parsed = parseSignQuery(query, signs);
      if (!parsed.ok) throw new Error(parsed.error);
      expect(mentionsCount(parsed.value)).toBe(expected);
    }
  });

  test("sequences, wildcards and their runs", () => {
    const q = parseSignQuery("mu usz *, sze 2(disz)", keys);
    expect(q.ok && q.value.map((s) => s.terms.map((t) => (t.kind === "any" ? "*" : t.name)))).toEqual([
      ["MU", "USZ", "*"],
      ["SZE", "2(DISZ)"],
    ]);
    expect(q.ok && runs(q.value[0]!.terms)).toEqual([{ offset: 0, names: ["MU", "USZ"] }]);
  });

  test.each([
    ["", /Type sign names/],
    ["mu usz,", /A comma needs a sequence/],
    ["udu niga", /No sign is named UDU/],
    ["mu * sa", /needs two sign names in a row/],
  ])("refuses %j", (text, error) => {
    const q = parseSignQuery(text, keys);
    expect(q.ok ? "" : q.error).toMatch(error);
  });
});

describe("words and ids", () => {
  test("readings fold to the words table's spelling", () => {
    expect(normaliseReading(" Šu-gi₄ ")).toBe("szu-gi4");
    expect(parseWordQuery("udu  niga")).toEqual({ ok: true, value: ["udu", "niga"] });
  });
  test("pasted hyphens and explicit superscripts preserve word boundaries and determinatives", () => {
    expect(parseWordQuery("ᵈšul\u2011gi ki\u2010mašᵏⁱ")).toEqual(parseWordQuery("{d}szul-gi ki-masz{ki}"));
    expect(normaliseReading("ki-maški")).toBe("ki-maszki");
    expect(normaliseReading("šul–gi?")).toBe("szul–gi?");
    expect(normaliseReading("šul-gi")).toBe("szul-gi");
  });
  test("ids compare without case, spaces, dots or leading zeros", () => {
    expect(normaliseId("BM.130 101")).toBe(normaliseId("bm 130101"));
    expect(normaliseId("CBS 08242")).toBe(normaliseId("cbs 8242"));
    expect(normaliseId("BM 100")).toBe("bm100");
  });
});

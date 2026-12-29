import { expect, test } from "vitest";
import { SignKeys, parseSignQuery } from "../../src/lib/search/query";
import { suggestSigns } from "../../src/lib/search/suggestion";

const names = ["|UD×(U.U.U)|", "BARA2", "UD", "TUR", "LU", "MU", "SZE", "1(DISZ)", "X"];
const keys = new SignKeys(names);

test("suggestions resolve whole names and can be submitted unchanged", () => {
  for (const [text, expected] of [
    [" iti   bar₂ ", "|UD×(U.U.U)| BARA2"],
    ["ITI BARA2", "|UD×(U.U.U)| BARA2"],
    ["u₄ MU", "UD MU"],
    ["dumu udu še", "TUR LU SZE"],
  ] as const) {
    const suggestion = suggestSigns(text, keys);
    expect(suggestion).toBe(expected);
    expect(parseSignQuery(suggestion!, keys).ok).toBe(true);
  }
});

test("honour the release vocabulary, including names that look like readings", () => {
  expect(suggestSigns("iti", keys)).toBe("|UD×(U.U.U)|");
  expect(suggestSigns("ITI bar2", new SignKeys([...names, "ITI"]))).toBe("ITI BARA2");
  expect(suggestSigns("ITI bar2", new SignKeys(["BARA2"]))).toBeNull();
  expect(suggestSigns("mu še", keys)).toBeNull();
});

test("do not guess missing terms or rewrite counts and special syntax", () => {
  for (const text of ["", "iti unknown", "iti x", "iti * MU", "iti, MU", "iti 1(diš)", "{iti}bar2", "iti(UD) MU"]) {
    expect(suggestSigns(text, keys)).toBeNull();
  }
});

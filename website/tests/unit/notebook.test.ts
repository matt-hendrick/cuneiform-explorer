import { expect, test } from "vitest";
import { chartData, matchesTerms, searchTerms, type Series } from "../../src/lib/notebook";

const series: Series = {
  id: "ser", title: "Sign error", scope: "One set", metric: "SER", unit: "%", lowerBetter: true,
  points: [112, 36, 41].map((value, i) => ({ value, date: "2026-12-01", label: String(i), source: "F-1" })),
};

test("chart retains ties in training date, regressions and errors above 100%", () => {
  const { points, top } = chartData(series);
  expect(top).toBe(120);
  expect(points.map(p => p.x)).toEqual([0, 50, 100]);
  expect(points.map(p => p.value)).toEqual([112, 36, 41]);
  expect(() => chartData({ ...series, points: [] })).toThrow("ser");
});

test("short model names match whole words", () => {
  expect(matchesTerms("how well", ["w"])).toBe(false);
  expect(matchesTerms("reader (w), words", ["w", "word"])).toBe(true);
});

test("search accepts scholarly diacritics and finding IDs", () => {
  expect(searchTerms("  ŠU   F-0123 ")).toEqual(["su", "f-0123"]);
});

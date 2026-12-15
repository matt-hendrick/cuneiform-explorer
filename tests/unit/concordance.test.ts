import { expect, test } from "vitest";
import { detail, occurrences } from "../../src/lib/concordance";
import type { Line } from "../../src/lib/release/model";

const line: Line = {
  line: 0, surface: "obverse", column: "0", label: "1", included: true, p: 0.85,
  signs: ["MU", "LU", "MU"], signP: [0.9, 0.95, 0.7], signDoubt: [false, false, true],
  tokens: [{ reading: "mu", signs: [0] }, { reading: "mu", signs: [1] }, { reading: "mu2", signs: [2] }],
  frame: "photo", points: [[100, 200, 300], [120, 120, 120]],
};

test("repeated sign names preserve separate positions and their own word readings", () => {
  const hits = occurrences([line], "MU");
  expect(hits.map(({ i, words }) => [i, words])).toEqual([[0, ["mu"]], [2, ["mu2"]]]);
  expect(hits.map(({ i }) => detail(line, i, [600, 400])?.x)).toEqual([100, 300]);
  expect(occurrences([line], "MU2")).toEqual([]);
});

test("uncertain locations give line context alone", () => {
  for (const frame of ["unknown", "raw", null] as const) {
    expect(detail({ ...line, frame }, 0, [600, 400])).toBeNull();
  }
  expect(detail(line, 2, [300, 400])).toBeNull();
  expect(detail({ ...line, points: [[100, 200, 100], [120, 120, 120]] }, 0, [600, 400])).toBeNull();
  expect(detail({ ...line, points: [[100], [120]] }, 0, [600, 400])).toBeNull();
  expect(detail({ ...line, points: [[100, 700, 120], [120, 120, -1]] }, 0, [600, 400])).toBeNull();
});

import { expect, test } from "vitest";
import { detail, occurrences } from "../../src/lib/concordance";
import { matchingStrips } from "../../src/lib/search/strips";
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

test("overlapping hits share one strip, with exact line identity required", () => {
  const witness = {
    id: "A", lines: [line], period: "Ur III", periodKey: "ur3", model: "test", provenience: null,
    photo: { read: [600, 400] as const, source: "CDLI", url: "", credit: null, page: null,
      bytes: null, sha256: null, maxSide: null, cors: false },
  };
  const result = { tid: 7, row: 1, hits: [0, 1].map((start) => ({ line: 0, start, length: 2 })) };
  const drafts = new Map([["7:0", { ...line, p: line.signP }]]);
  const match = () => matchingStrips(witness, "A", result, drafts);
  expect(match()).toMatchObject([{ selected: new Set([0, 1, 2]), region: { x: 200, y: 120 } }]);
  witness.lines = [{ ...line, points: [[100, 200, 700], [120, 120, 120]] }];
  expect(match()[0]!.region).toBeUndefined();
  const area = { x: 300, y: 160, width: 500, height: 80 };
  witness.lines = [{ ...line, points: null, frame: "raw", area }];
  expect(match()[0]!.region).toEqual(area);
  expect(detail(witness.lines[0]!, 0, [600, 400])).toBeNull();
  witness.lines = [{ ...line, signs: ["LU", "MU", "MU"] }];
  expect(match).toThrow("Search line mismatch");
  witness.id = "B";
  expect(match).toThrow("Tablet mismatch");
});

test("a lone estimated sign uses the line height for scale", () => {
  const estimate = { x: [300], y: [200], confidence: [.9] };
  const area = { x: 300, y: 200, width: 450, height: 75 };
  expect(detail({ ...line, signs:["MU"], points:null, estimate, area }, 0, [600,400]))
    .toEqual({x:300,y:200,width:150});
});

test("uses the tablet overlay estimate without exposing raw coordinates", () => {
  const estimate = { x: [145, 240, 360], y: [95, 95, 95], confidence: [.7, .8, .9] };
  expect(detail({ ...line, frame: "raw", points: null, estimate }, 1, [600,400])).toMatchObject({x:240,y:95});
});

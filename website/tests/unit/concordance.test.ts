import { expect, test } from "vitest";
import { detail, occurrences, representative, signDetail, usableCrops, type SignEntry } from "../../src/lib/concordance";
import { matchingStrips } from "../../src/lib/search/strips";
import { concordanceFiles } from "../../src/lib/release/concordance";
import type { Line, Tablet } from "../../src/lib/release/model";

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

const photo = {
  read: [600, 400] as const, source: "CDLI", url: "", credit: null, page: null, display: "inline" as const,
  bytes: null, sha256: null, maxSide: null, cors: false, positionsWithheld: null,
};

test("whole-line crop availability agrees with the region actually shown", () => {
  for (const points of [
    [[100, 200, 300], [120, 120, 120]], [[600, 200, 300], [120, -1, 120]],
    [[100, 100.8, 101.8], [120, 120, 120]], [[100, 100.1, 101], [120, 120, 120]],
    [[100, 100, 100], [120, 121, 122]], [[0, 0, 600], [0, 0, 400]],
  ] as [number[], number[]][]) {
    const row = { ...line, points };
    const crops = usableCrops(row, photo);
    for (const i of [0, 1, 2]) expect(!!crops?.[i]).toBe(!!signDetail(row, i, photo));
  }
});

test("rank by best visible crop and displayed confidence, keeping all counts and periods", () => {
  const estimate = { x: [100, 200, 300], y: [80, 80, 80], confidence: [.3, .5, .95] };
  const hits = occurrences([{ ...line, estimate }], "MU");
  expect(representative(hits, hits.map(h => signDetail(h.line, h.i, photo)))).toBe(1);
  function tablet(tid: number, lines: Line[], display = "inline") {
    return {
      row: { id: `P${tid}`, tid, period: tid === 1 || tid === 6 ? "ob" : "ur3", model: "test",
        photo_read_width: 600, photo_read_height: 400, photo_source: "CDLI", photo_display: display },
      period: { period: "Example" }, lines,
    } as Tablet;
  }
  const result = concordanceFiles([
    tablet(1, [{ ...line, signP: [1, 1, 1] }], "link"),
    tablet(2, [{ ...line, signP: null }]),
    tablet(3, [line, line]),
    tablet(4, [{ ...line, estimate }]),
    tablet(6, [{ ...line, signP: [.2, .5, .3] }]),
    tablet(5, [{ ...line, surface: "envelope", signP: null }]),
  ]);
  const entries = JSON.parse(result.files.get(result.directory)!) as SignEntry[];
  const mu = entries.find(e => e.name === "MU")!;
  expect(mu.total).toBe(14);
  expect(JSON.parse(result.files.get(mu.key)!)).toEqual([
    [4, "ur3", 2], [6, "ob", 2], [3, "ur3", 4], [2, "ur3", 2], [1, "ob", 2], [5, "ur3", 2],
  ]);
});

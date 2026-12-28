import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test } from "vitest";
import { downloadsOf } from "../../src/lib/downloads";
import { AREAS, ESTIMATES, estimatedPoints, photoAreas } from "../../src/lib/release/photo-areas";
import { readRelease } from "../../src/lib/release/read";
import { makeRelease } from "../fixture";

test("photo areas require a unique line on the correct face of the same release", async () => {
  const release = await readRelease(await makeRelease(mkdtempSync(join(tmpdir(), "areas-"))));
  expect(photoAreas(release)).toBeUndefined();
  const files = release.info.files;
  const line = release.tables["lines.parquet"].find(l => l.tid === 0 && l.line === 1)!;
  const read = (areas: number[][], lines = files["lines.parquet"]!.sha256) => {
    const bytes = new TextEncoder().encode(JSON.stringify({ areas, lines, tablets: files["tablets.parquet"]!.sha256 }));
    files[AREAS] = { bytes: bytes.length, rows: areas.length, sha256: "a".repeat(64) };
    return photoAreas({ ...release, files: new Map(release.files).set(AREAS, bytes) });
  };
  const a = [0, 1, 120, 180];
  expect(read([a])?.get(line)).toEqual({ x: 500, y: 150, width: 800, height: 60 });
  expect(downloadsOf(release.info)).toContain(AREAS);
  const points = (x: number[], pin = files[AREAS]!.sha256) => {
    const data = { areas: pin, points: [[0, 1, x, [160, 160, 160], null]] };
    const body = new TextEncoder().encode(JSON.stringify(data));
    files[ESTIMATES] = { bytes: body.length, rows: 1, sha256: "b".repeat(64) };
    return estimatedPoints({ ...release, files: new Map(release.files).set(ESTIMATES, body) }, read([a]));
  };
  expect(points([110, 110, 125])?.get(line)?.confidence).toEqual(line.sign_p);
  expect(() => points([110])).toThrow(/Invalid sign estimates/);
  expect(() => points([110, 120, 999])).toThrow(/Invalid sign estimates/);
  expect(() => points([110, 120, 130], "stale")).toThrow(/do not match/);
  expect(() => read([a], "stale")).toThrow(/mismatched/);
  expect(() => read([a, a])).toThrow(/duplicate/);
  expect(() => read([[0, 1, 1200, 1300]])).toThrow(/invalid face/);
  expect(() => read([[0, 0, 120, 180]])).toThrow(/invalid face/);
  expect(() => read([[0, 100, 120, 180]])).toThrow(/missing line/);
});

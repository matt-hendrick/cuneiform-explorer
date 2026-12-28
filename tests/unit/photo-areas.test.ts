import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test } from "vitest";
import { downloadsOf } from "../../src/lib/downloads";
import { AREAS, photoAreas } from "../../src/lib/release/photo-areas";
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
  expect(() => read([a], "stale")).toThrow(/mismatched/);
  expect(() => read([a, a])).toThrow(/duplicate/);
  expect(() => read([[0, 1, 1200, 1300]])).toThrow(/invalid face/);
  expect(() => read([[0, 0, 120, 180]])).toThrow(/invalid face/);
  expect(() => read([[0, 100, 120, 180]])).toThrow(/missing line/);
});

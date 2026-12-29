import { expect, test } from "vitest";
import { buildIdShards } from "../../src/lib/search/build";
import { idShardOf, trigrams, ID_SHARDS, type IdShard } from "../../src/lib/search/data";
import { idManifest, idWriter, readIdShard } from "../../src/lib/search/id-shard";

test("ties keep overlapping substrings, smaller shards split runs and exact references remain literal", () => {
  const h = idShardOf("abc");
  const counts = Array<number>(ID_SHARDS).fill(2);
  counts[idShardOf("cde")] = 1;
  const rows: IdShard = [[0, "abcdefabc\nbcd", ["XB.00432", "XB 432"], "P123456"], [17, "abc"]];
  const file = idWriter(counts, "sample")(h, rows);
  expect(file.delta[0]![1]).toBe("abcd\ndefabc");
  const decoded = readIdShard(file, h, { idManifest: "sample", idShards: counts });
  expect(decoded[0]!.slice(2)).toEqual(rows[0]!.slice(2));
  expect(decoded[1]).toEqual(rows[1]);
  expect(decoded[0]![1]).not.toContain("abcddef");
});

test("catalogue, file and release must agree before interpreting TID differences", () => {
  const h = idShardOf("abc");
  const counts = Array<number>(ID_SHARDS).fill(3);
  const rows: IdShard = [[2, "abc"], [11, "abc"], [12, "abc"]];
  const file = idWriter(counts, "sample")(h, rows);
  const legacy = { idShards: counts };
  const current = { ...legacy, idManifest: "sample" };
  expect(file.delta.map(([gap]) => gap)).toEqual([2, 9, 1]);
  expect(readIdShard(rows, h, legacy)).toEqual(rows);
  expect(readIdShard(file, h, current)).toEqual(rows);
  expect(() => readIdShard(file, h, { ...current, idManifest: idManifest("sample") })).toThrow("Reload");
  expect(() => readIdShard(rows, h, current)).toThrow("Reload");
  expect(() => readIdShard(file, h, legacy)).toThrow("Reload");
  expect(() => readIdShard({ ...file, manifest: "old" }, h, current)).toThrow("Reload");
  expect(() => readIdShard(file, h + 1, current)).toThrow("Reload");
  expect(() => readIdShard({ ...file, delta: [] }, h, current)).toThrow("Reload");
  file.delta[1]![0] = 0;
  expect(() => readIdShard(file, h, current)).toThrow("Reload");
});

test("decoded postings retain every selectable substring, identifier and direct alias", () => {
  const ids = buildIdShards(["abcdabcda", "abcd", "abc", "cde"].map((id, tid) => ({
    tid, id, kind: 1, edited: 1, museum: null, designation: null, cdliId: null, url: null,
    cdliRef: "P654321", eblIds: ["BM.014"], period: null, genre: null, collection: null, provenience: null,
  })));
  const idShards = Array.from({ length: ID_SHARDS }, (_, h) => ids.get(h)?.length ?? 0);
  const pack = idWriter(idShards, "v");
  const catalog = { idManifest: "v", idShards };
  for (const [h, rows] of ids) {
    const decoded = readIdShard(pack(h, rows), h, catalog);
    for (const [i, [tid, original, ...refs]] of rows.entries()) {
      const [same, trimmed, ...aliases] = decoded[i]!;
      expect([same, ...aliases]).toEqual([tid, ...refs]);
      for (const run of trimmed.split("\n")) expect(original).toContain(run);
      for (let start = 0; start < original.length; start++) {
        for (let end = start + 3; end <= original.length; end++) {
          const q = original.slice(start, end);
          const options = trigrams(q).map(idShardOf);
          if (options.includes(h) && options.every((k) => idShards[k]! >= rows.length)) expect(trimmed).toContain(q);
        }
      }
    }
  }
});

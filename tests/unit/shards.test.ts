import { describe, expect, test } from "vitest";
import { encodeShard, gramsOf, parseShard, shardOf } from "../../src/lib/release/shards";

describe("shards", () => {
  test("a gram's shard is the first byte of SHA-1 of its UTF-8", async () => {
    expect(await shardOf("MU USZ SA")).toBe("35");
  });

  test("postings read back as written, sorted by text, line and position", () => {
    const bytes = encodeShard(3, "35", { "MU USZ SA": [{ tid: 70000, line: 3, pos: 2 }, { tid: 5, line: 0, pos: 0 }] });
    const shard = parseShard(bytes, "t");
    expect(shard.head).toMatchObject({ n: 3, shard: "35", postings: 2 });
    expect(shard.postings("MU USZ SA")).toEqual([{ tid: 5, line: 0, pos: 0 }, { tid: 70000, line: 3, pos: 2 }]);
    expect(shard.postings("KI")).toEqual([]);
  });

  test("a truncated or foreign shard is refused", () => {
    const bytes = encodeShard(2, "00", { "A B": [{ tid: 1, line: 1, pos: 1 }] });
    expect(() => parseShard(bytes.subarray(0, bytes.length - 1), "t")).toThrow(/7 posting bytes for 1 postings/);
    const foreign = new TextEncoder().encode(JSON.stringify({ format: "other", n: 2, shard: "00", postings: 0, grams: {} }));
    const head = new Uint8Array(4 + foreign.length);
    new DataView(head.buffer).setUint32(0, foreign.length, true);
    head.set(foreign, 4);
    expect(() => parseShard(head, "t")).toThrow(/shard format other/);
  });

  test("grams are runs of n consecutive signs with their positions", () => {
    expect(gramsOf(["A", "B", "C"], 2)).toEqual([[0, "A B"], [1, "B C"]]);
    expect(gramsOf(["A"], 2)).toEqual([]);
  });
});

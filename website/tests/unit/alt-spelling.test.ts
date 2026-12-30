import { encodeShard, parseShard } from "../../src/lib/release/shards";
import { readFileSync, writeFileSync } from "node:fs";
import { tempDir } from "../temp-dir";
import { join } from "node:path";
import { beforeAll, describe, expect, test } from "vitest";
import { readRelease, type Release } from "../../src/lib/release/read";
import {
  buildCatalog, buildDraftChunks, buildEditedChunks, buildFacts, buildIdShards, buildNameChunks, buildPairChecks, buildSameChunks, buildWordShards,
  catalogRows, secondPeriods, signNames,
} from "../../src/lib/search/build";
import { search, type Matches, type Request, type Source } from "../../src/lib/search/engine";
import { exportResults } from "../../src/lib/search/export";
import { SignKeys } from "../../src/lib/search/query";
import { readCatalog, writeCatalog, type Catalog, type CatalogFile } from "../../src/lib/search/data";
import { secondCovers } from "../../src/lib/search/second";
import { altInfoProblem, sameLinesProblem } from "../../src/lib/release/alt";
import { altSpelling, makeRelease } from "../fixture";

const fresh = () => tempDir("release-");

/** A search source over release R that records every fetch, by kind and file. */
async function sourceOf(r: Release) {
  const [drafts, edited, words, same] = [buildDraftChunks(r), buildEditedChunks(r), await buildWordShards(r), buildSameChunks(r)];
  const rows = catalogRows(r);
  const ids = buildIdShards(rows);
  const [catalog, names] = [buildCatalog(rows, ids, r.info), buildNameChunks(rows)];
  const fetched: string[] = [];
  const source: Source = {
    shard: (n, hh) => { fetched.push(`s${n}/${hh}`); return Promise.resolve(r.shards[n]!.get(hh)!); },
    ...(r.alt ? {
      alt: {
        periods: new Set(secondPeriods(r)),
        shard: (n: 2 | 3, hh: string) => { fetched.push(`a${n}/${hh}`); return Promise.resolve(r.alt!.shards[n]!.get(hh)!); },
        same: (c: number) => {
          fetched.push(`m${c}`);
          const chunk = same.get(c);
          return chunk ? Promise.resolve(chunk) : Promise.reject(new Error(`no same-lines chunk ${c}`));    // as the site: 404
        },
      },
    } : {}),
    checks: (hh) => Promise.resolve(buildPairChecks(r.shards[2]!.get(hh)!, drafts, edited)),
    drafts: (c) => Promise.resolve(drafts.get(c)!),
    editedLines: (c) => { fetched.push(`e${c}`); return Promise.resolve(edited.get(c)!); },
    words: (s) => Promise.resolve(words.get(s) ?? {}),
    catalog: () => Promise.resolve(readCatalog(JSON.parse(JSON.stringify(writeCatalog(catalog))) as CatalogFile)),
    facts: () => Promise.resolve(buildFacts(r)),
    names: (c) => Promise.resolve(names.get(c)!),
    ids: (s) => Promise.resolve(ids.get(s)!),
  };
  return { release: r, source, fetched, keys: new SignKeys(signNames(r)) };
}

const req = (over: Partial<Request>): Request => ({
  mode: "signs", text: "", scope: "line", floor: 0, facets: {}, texts: "all", edited: "any", facts: {}, ...over,
});

/** altDir's signgrams-alt/info.json. */
const goodInfo = () => JSON.parse(readFileSync(join(altDir, "signgrams-alt", "info.json"), "utf8")) as Record<string, unknown>;

let plain: Awaited<ReturnType<typeof sourceOf>>;
let alt: Awaited<ReturnType<typeof sourceOf>>;
let altDir: string;

beforeAll(async () => {
  plain = await sourceOf(await readRelease(await makeRelease(fresh())));
  altDir = await makeRelease(fresh(), altSpelling);
  alt = await sourceOf(await readRelease(altDir));
});

async function run(s: typeof alt, over: Partial<Request>) {
  s.fetched.length = 0;
  const out = await search(req(over), s.keys, s.source);
  if (!out.ok) throw new Error(out.error);
  return out;
}

/** OUT as the first spelling alone gives it: second-spelling hits, texts only they found, and their note dropped. */
const firstOnly = (out: Matches): Matches => ({
  ...out,
  results: out.results.map((r) => ({ ...r, hits: r.hits.filter((h) => !h.second) })).filter((r) => r.hits.length),
  notes: out.notes.filter((n) => !n.includes("alternate sign names")),
});

describe("the second spelling of sign names", () => {
  test("a release without the family reads and searches as before", async () => {
    expect(plain.release.alt).toBeUndefined();
    expect("alt" in plain.source).toBe(false);
    const out = await run(plain, { text: "mu usz sa" });
    expect(out.results.map((x) => x.tid)).toEqual([0, 1, 3, 4, 5]);
  });

  test("first-spelling results keep their order, hits and notes; a hit both families hold stays once", async () => {
    for (const text of ["mu usz sa", "mu usz", "ki mu", "mu usz *", "usz sa, lu sze"]) {
      for (const scope of ["line", "text"] as const) {
        const [a, b] = [await run(plain, { text, scope }), await run(alt, { text, scope })];
        expect(firstOnly(b), text).toEqual(a);
      }
    }
    // Edition 5 gains a second-only MU USZ on its second line; it keeps its place after editions 3 and 4.
    const out = await run(alt, { text: "mu usz", texts: "editions" });
    expect(out.results.map((r) => [r.tid, r.hits])).toEqual([
      [3, [{ line: 0, start: 0, length: 2 }]], [4, [{ line: 0, start: 1, length: 2 }]],
      [5, [{ line: 0, start: 0, length: 2 }, { line: 1, start: 0, length: 2, second: true }]],
    ]);
  });

  test("a sequence only the second spelling holds is found, marked, noted and exported as such", async () => {
    const out = await run(alt, { text: "mu usz u" });
    expect(out.results).toEqual([expect.objectContaining({ tid: 4, hits: [{ line: 0, start: 1, length: 3, second: true }] })]);
    expect(out.notes).toContain("One match in a text record required the alternate sign names used for photo readings.");
    const query = { sources: out.sources, notes: out.notes, site: "https://example.org", source: "digest", release: "t0", params: new URLSearchParams("mode=signs&q=mu+usz+u") };
    const file = await exportResults(out.results, await alt.source.catalog(), alt.source, query, "tsv", () => {});
    const [header, row] = (await file.text()).split("\r\n").map((line) => line.split("\t"));
    expect(row![header!.indexOf("search_notes")]).toMatch(/photo readings\. This match required alternate sign names\.$/);
  });

  test("no match is half one spelling and half the other", async () => {
    // KI MU USZ stands in the first spelling and MU USZ U in the second, at the right offsets of one line.
    expect((await run(alt, { text: "ki mu usz u" })).results).toEqual([]);
    expect((await run(alt, { text: "hi mu usz u" })).results.map((x) => x.tid)).toEqual([4]);
    expect((await run(alt, { text: "ki mu usz sa" })).results[0]!.hits).toEqual([{ line: 0, start: 0, length: 4 }]);
  });

  test("sequences of a text may stand on its family lines and its lines aligned as reading the same", async () => {
    // 5 reads MU USZ SA on line 0 in both spellings and MU USZ GUR on line 1 only in the second.
    const out = await run(alt, { text: "mu usz sa, mu usz gur", scope: "text", texts: "editions" });
    expect(out.results.map((r) => [r.tid, r.hits])).toEqual([[5, [{ line: 0, start: 0, length: 3 }, { line: 1, start: 0, length: 3, second: true }]]]);
    expect(out.notes).toContain("One match in a text record required the alternate sign names used for photo readings.");
    expect(out.notes).toContain("One text record matches all the sequences together only with alternate sign names.");
    expect(alt.fetched.filter((f) => f.startsWith("m"))).toEqual(["m0"]);       // once, for the texts in the family
    expect((await run(alt, { text: "mu usz sa, mu usz gur", texts: "editions" })).results).toEqual([]);     // two lines
    expect(alt.fetched.filter((f) => f.startsWith("m"))).toEqual([]);           // a line holds no aligned and family line both
    // A line the release did not align as the same (5:0 here) is read in the first spelling only.
    const unaligned = await sourceOf(await readRelease(await makeRelease(fresh(), (p) => { altSpelling(p); p.alt!.same = {}; })));
    expect((await run(unaligned, { text: "mu usz sa, mu usz gur", scope: "text", texts: "editions" })).results).toEqual([]);
    expect(unaligned.fetched.filter((f) => f.startsWith("m"))).toEqual(["m0"]);     // its family texts' chunk, empty
    // A text some sequence cannot reach in either spelling needs no chunk.
    await run(alt, { text: "hi mu, lugal sze", scope: "text", texts: "editions" });
    expect(alt.fetched.filter((f) => f.startsWith("m"))).toEqual([]);
  });

  test("an occurrence one sequence holds in the first spelling is not marked, whatever the other", async () => {
    const out = await run(alt, { text: "mu usz u, mu usz *", texts: "editions" });
    expect(out.results.find((r) => r.tid === 4)!.hits).toEqual([{ line: 0, start: 1, length: 3 }]);
  });

  test("only a sequence the first spelling lacks there is marked second", async () => {
    for (const scope of ["line", "text"] as const) {
      const out = await run(alt, { text: "mu usz, usz u", scope, texts: "editions" });
      const four = out.results.find((r) => r.tid === 4)!;
      expect(four.hits).toEqual([{ line: 0, start: 1, length: 2 }, { line: 0, start: 2, length: 2, second: true }]);
      expect(out.results.at(-1)!.tid).toBe(4);       // after every text the first spelling found
      expect(out.notes.filter((n) => n.includes("alternate sign names"))).toEqual([
        "One match in a text record required the alternate sign names used for photo readings.",
        `One text record matches all the sequences ${scope === "line" ? "on one line" : "together"} only with alternate sign names.`,
      ]);
    }
  });

  test("a wildcard match in the second spelling is checked against the line's coverage", async () => {
    const out = await run(alt, { text: "* mu usz u" });
    expect(out.results.map((x) => [x.tid, x.hits])).toEqual([[4, [{ line: 0, start: 0, length: 4, second: true }]]]);
    expect((await run(alt, { text: "usz u *" })).results).toEqual([]);
  });

  test("second-spelling shards load lazily and once", async () => {
    await run(alt, { text: "hi mu usz u" });
    const second = alt.fetched.filter((f) => f.startsWith("a"));
    expect(second.length).toBeGreaterThan(0);
    expect(new Set(second).size).toBe(second.length);
    await run(alt, { text: "mu usz", texts: "drafts" });
    expect(alt.fetched.filter((f) => f.startsWith("a"))).toEqual([]);
  });

  test("a release period's filter reaches the family's texts under its grouped labels", () => {
    const cat = { facets: { period: ["Unique", "Ur III", "Old Babylonian"] }, periodParents: { 0: 1 } } as unknown as Catalog;
    const unused = () => Promise.reject(new Error("unused"));
    const source = { alt: { periods: new Set(["Unique"]), shard: unused, same: unused } };
    expect(secondCovers(cat, "Ur III", source)).toBe(true);
    expect(secondCovers(cat, "Unique", source)).toBe(true);
    expect(secondCovers(cat, "Old Babylonian", source)).toBe(false);
    expect(secondCovers(cat, undefined, source)).toBe(true);
    expect(secondCovers(cat, undefined, {})).toBe(false);
  });

  test("a period filter outside the family's periods reads none of it", async () => {
    expect(secondPeriods(alt.release)).toEqual(["Ur III"]);
    const ob = await run(alt, { text: "mu usz", facets: { period: "Old Babylonian" } });
    expect(ob.results.map((r) => r.tid)).toEqual([3]);
    expect(alt.fetched.filter((f) => f.startsWith("a"))).toEqual([]);
    const ur3 = await run(alt, { text: "mu usz", facets: { period: "Ur III" } });
    expect(alt.fetched.filter((f) => f.startsWith("a")).length).toBeGreaterThan(0);
    expect(ur3.results.find((r) => r.tid === 5)!.hits.some((h) => h.second)).toBe(true);
  });

  test("a listed family file without its records, or a record with a bad field, stops the build", async () => {
    const path = join(altDir, "release.json");
    const saved = readFileSync(path, "utf8");
    for (const [file, error] of [["signgrams-alt/info.json", /lists signgrams-alt\/1\/00\.bin but not signgrams-alt\/info\.json/],
      ["signgrams-alt/same-lines.json", /lists signgrams-alt\/info\.json but not signgrams-alt\/same-lines\.json/]] as const) {
      const info = JSON.parse(saved) as { files: Record<string, unknown> };
      writeFileSync(path, JSON.stringify({ ...info, files: Object.fromEntries(Object.entries(info.files).filter(([f]) => f !== file)) }));
      try {
        await expect(readRelease(altDir)).rejects.toThrow(error);
      } finally {
        writeFileSync(path, saved);
      }
    }
    expect(altInfoProblem(goodInfo())).toBeUndefined();
    expect(altInfoProblem({ ...goodInfo(), bytes: { 1: -1 } })).toMatch(/^\/bytes\/1 must be >= 0/);
    expect(altInfoProblem({ ...goodInfo(), lines: { ur3: { differing: 1 } } })).toMatch(/^\/lines\/ur3 must have required property/);
    expect(altInfoProblem({ ...goodInfo(), periods: ["ur3", "ob"] })).toBe("lines: not one entry per period");
    expect(sameLinesProblem({ 5: [0, 2] })).toBeUndefined();
    expect(sameLinesProblem({ 5: [1, 0] })).toBe("5: lines not increasing");
    expect(sameLinesProblem({ x: [1] })).toMatch(/property name must be valid/);
  });

  test("a family line off its first spelling's slots, a bad pair or a same line outside the family stops the build", async () => {
    const bad = await makeRelease(fresh(), (p) => {
      altSpelling(p);
      p.alt!.lines[4] = { 0: ["HI", "MU", "USZ", "U", "X"] };
      p.alt!.extra = [[5, 1, 1, "USZ HI"]];
      p.alt!.same = { 3: [0], 4: [0], 5: [0] };
    });
    const error = await readRelease(bad).then(() => "", (e: unknown) => (e as Error).message);
    expect(error).toMatch(/signgrams-alt: line 4:0 is not an edited line with its first spelling's filled slots/);
    expect(error).toMatch(/signgrams-alt\/2: "USZ HI" at 5:1:1 is not its line's single signs/);
    expect(error).toMatch(/same-lines\.json: line 4:0 is not a line with signs of a second-spelling text outside its family lines/);
    expect(error).toMatch(/same-lines\.json: line 3:0 is not a line/);
    expect(error).not.toMatch(/line 5:0/);
  });

  test("a place the first spelling found is not read again for the second", async () => {
    alt.fetched.length = 0;
    await run(alt, { text: "* mu usz", texts: "editions" });
    expect(alt.fetched.filter((f) => f.startsWith("e"))).toEqual([]);
  });
});

test("repeated sign and word queries rank distinct passages first without hiding overlapping hits", async () => {
  const places = [0, 1, 2, 3].map(pos => ({ tid: 0, line: 0, pos }));
  places.push({ tid: 1, line: 0, pos: 0 }, { tid: 1, line: 0, pos: 2 });
  const pairs = parseShard(encodeShard(2, "00", { "MU MU": places }), "pairs");
  const loops: Source = {
    ...plain.source,
    shard: () => Promise.resolve(pairs),
    words: () => Promise.resolve({ mu: [0, 1, 2, 3, 4].map((i): [number, number, number, number, number] =>
      [0, 0, i, i, 1]).concat([[1, 0, 0, 0, 1], [1, 0, 1, 1, 1], [1, 1, 0, 0, 1], [1, 1, 1, 1, 1]]) }),
  };
  for (const mode of ["signs", "words"] as const) {
    const out = await search(req({ mode, text: "mu mu", texts: "drafts" }), plain.keys, loops);
    if (!out.ok) throw new Error(out.error);
    expect(out.results.map(r => [r.tid, r.hits.length])).toEqual([[1, 2], [0, 4]]);
  }
});

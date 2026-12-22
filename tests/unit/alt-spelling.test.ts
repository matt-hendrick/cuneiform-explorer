import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { beforeAll, describe, expect, test } from "vitest";
import { readRelease, ReleaseError, type Release } from "../../src/lib/release/read";
import {
  buildCatalog, buildDraftChunks, buildEditedChunks, buildFacts, buildIdShards, buildNameChunks, buildPairChecks, buildWordShards,
  catalogRows, signNames,
} from "../../src/lib/search/build";
import { search, type Request, type Source } from "../../src/lib/search/engine";
import { exportResults } from "../../src/lib/search/export";
import { SignKeys } from "../../src/lib/search/query";
import { readCatalog, writeCatalog, type CatalogFile } from "../../src/lib/search/data";
import { altSpelling, makeRelease } from "../fixture";

const fresh = () => mkdtempSync(join(tmpdir(), "release-"));

/** A search source over release R that counts every fetch, by kind and file. */
async function sourceOf(r: Release) {
  const [drafts, edited, words] = [buildDraftChunks(r), buildEditedChunks(r), await buildWordShards(r)];
  const rows = catalogRows(r);
  const ids = buildIdShards(rows);
  const [catalog, names] = [buildCatalog(rows, ids, r.info), buildNameChunks(rows)];
  const fetched: string[] = [];
  const source: Source = {
    shard: (n, hh) => { fetched.push(`s${n}/${hh}`); return Promise.resolve(r.shards[n]!.get(hh)!); },
    ...(r.alt ? { altShard: (n: 2 | 3, hh: string) => { fetched.push(`a${n}/${hh}`); return Promise.resolve(r.alt!.shards[n]!.get(hh)!); } } : {}),
    checks: (hh) => Promise.resolve(buildPairChecks(r.shards[2]!.get(hh)!, drafts, edited)),
    drafts: (c) => Promise.resolve(drafts.get(c)!),
    editedLines: (c) => Promise.resolve(edited.get(c)!),
    words: (s) => Promise.resolve(words.get(s) ?? {}),
    catalog: () => Promise.resolve(readCatalog(JSON.parse(JSON.stringify(writeCatalog(catalog))) as CatalogFile)),
    facts: () => Promise.resolve(buildFacts(r)),
    names: (c) => Promise.resolve(names.get(c)!),
    ids: (s) => Promise.resolve(ids.get(s)!),
  };
  return { source, fetched, keys: new SignKeys(signNames(r)) };
}

const req = (over: Partial<Request>): Request => ({
  mode: "signs", text: "", scope: "line", floor: 0, facets: {}, texts: "all", edited: "any", facts: {}, ...over,
});

let plain: Awaited<ReturnType<typeof sourceOf>>;
let alt: Awaited<ReturnType<typeof sourceOf>>;

beforeAll(async () => {
  plain = await sourceOf(await readRelease(await makeRelease(fresh())));
  alt = await sourceOf(await readRelease(await makeRelease(fresh(), altSpelling)));
});

async function run(s: typeof alt, over: Partial<Request>) {
  s.fetched.length = 0;
  const out = await search(req(over), s.keys, s.source);
  if (!out.ok) throw new Error(out.error);
  return out;
}

describe("the second spelling of sign names", () => {
  test("a release without the family reads and searches as before", async () => {
    const r = await readRelease(await makeRelease(fresh()));
    expect(r.alt).toBeUndefined();
    expect("altShard" in plain.source).toBe(false);
    const out = await run(plain, { text: "mu usz sa" });
    expect(out.results.map((x) => x.tid)).toEqual([0, 1, 3, 4, 5]);
    expect(out.results.flatMap((x) => x.hits).some((h) => h.second)).toBe(false);
  });

  test("first-spelling results keep their order, hits and notes", async () => {
    for (const text of ["mu usz sa", "mu usz", "ki mu", "mu usz *", "usz sa, lu sze"]) {
      for (const scope of ["line", "text"] as const) {
        const [a, b] = [await run(plain, { text, scope }), await run(alt, { text, scope })];
        expect(b, text).toEqual(a);
      }
    }
  });

  test("a sequence only the second spelling holds is found and marked, after first-spelling texts", async () => {
    const out = await run(alt, { text: "mu usz u" });
    expect(out.results).toEqual([expect.objectContaining({ tid: 4, hits: [{ line: 0, start: 1, length: 3, second: true }] })]);
    expect(out.notes).toContain("One match in a text record was found only under a second spelling of sign names, the one the photo readings of that period use.");
    const query = { sources: out.sources, notes: out.notes, site: "https://example.org", source: "digest", release: "t0", params: new URLSearchParams("mode=signs&q=mu+usz+u") };
    const file = await exportResults(out.results, await alt.source.catalog(), alt.source, query, "tsv", () => {});
    const [header, row] = (await file.text()).split("\r\n").map((line) => line.split("\t"));
    expect(row![header!.indexOf("search_notes")]).toMatch(/period use\. This match was found only under the second spelling of sign names\.$/);
    const both = await run(alt, { text: "hi mu" });
    expect(both.results.map((x) => x.tid)).toEqual([4]);
  });

  test("no match is half one spelling and half the other", async () => {
    // KI MU USZ stands in the first spelling and MU USZ U in the second, at the right offsets of one line.
    const out = await run(alt, { text: "ki mu usz u" });
    expect(out.results).toEqual([]);
    expect((await run(alt, { text: "hi mu usz u" })).results.map((x) => x.tid)).toEqual([4]);
    expect((await run(alt, { text: "ki mu usz sa" })).results[0]!.hits).toEqual([{ line: 0, start: 0, length: 4 }]);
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

  test("a listed shard without its record, or a record that disagrees, stops the build", async () => {
    const dir = await makeRelease(fresh(), altSpelling);
    const info = JSON.parse(readFileSync(join(dir, "release.json"), "utf8")) as { files: Record<string, unknown> };
    const record = info.files["signgrams-alt/info.json"];
    delete info.files["signgrams-alt/info.json"];
    writeFileSync(join(dir, "release.json"), JSON.stringify(info));
    await expect(readRelease(dir)).rejects.toThrow(/lists signgrams-alt\/1\/00\.bin but not signgrams-alt\/info\.json/);
    info.files["signgrams-alt/info.json"] = record;
    writeFileSync(join(dir, "release.json"), JSON.stringify(info));
    await expect(readRelease(dir)).resolves.toMatchObject({ alt: { info: { periods: ["ur3"] } } });
    const bad = await makeRelease(fresh(), (p) => { altSpelling(p); p.alt!.lines = { 4: { 0: ["HI", "MU", "USZ", "U", "X"] } }; });
    await expect(readRelease(bad)).rejects.toThrow(ReleaseError);
  });
});

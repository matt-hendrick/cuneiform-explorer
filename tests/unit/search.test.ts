import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { beforeAll, describe, expect, test } from "vitest";
import { readRelease } from "../../src/lib/release/read";
import {
  buildCatalog, buildDraftChunks, buildEditedChunks, buildFacts, buildIdShards, buildNameChunks, buildWordShards, catalogRows,
  signNames,
} from "../../src/lib/search/build";
import { resultNames, search, type Request, type Source } from "../../src/lib/search/engine";
import { SignKeys } from "../../src/lib/search/query";
import { readCatalog, writeCatalog, type CatalogFile } from "../../src/lib/search/data";
import { makeRelease } from "../fixture";

let source: Source;
let keys: SignKeys;

beforeAll(async () => {
  const r = await readRelease(await makeRelease(mkdtempSync(join(tmpdir(), "release-"))));
  const [drafts, edited, words] = [buildDraftChunks(r), buildEditedChunks(r), await buildWordShards(r)];
  const rows = catalogRows(r);
  const ids = buildIdShards(rows);
  const [catalog, names] = [buildCatalog(rows, ids), buildNameChunks(rows)];
  const must = <T>(v: T | undefined, what: string): T => {
    if (v === undefined) throw new Error(`fetched a file the build did not write: ${what}`);
    return v;
  };
  source = {
    shard: (n, hh) => Promise.resolve(must(r.shards[n]!.get(hh), `shard ${n}/${hh}`)),
    drafts: (c) => Promise.resolve(must(drafts.get(c), `drafts ${c}`)),
    editedLines: (c) => Promise.resolve(must(edited.get(c), `edited ${c}`)),
    words: (s) => Promise.resolve(words.get(s) ?? {}),
    catalog: () => Promise.resolve(readCatalog(JSON.parse(JSON.stringify(writeCatalog(catalog))) as CatalogFile)),
    facts: () => Promise.resolve(buildFacts(r)),
    names: (c) => Promise.resolve(must(names.get(c), `names ${c}`)),
    ids: (s) => Promise.resolve(must(ids.get(s), `ids ${s}`)),
  };
  keys = new SignKeys(signNames(r));
});

const req = (over: Partial<Request>): Request => ({
  mode: "signs", text: "", scope: "line", floor: 0, facets: {}, texts: "all", edited: "any", facts: {}, ...over,
});

async function tids(over: Partial<Request>) {
  const out = await search(req(over), keys, source);
  if (!out.ok) throw new Error(out.error);
  return out.results.map((r) => r.tid);
}

describe("search", () => {
  test("a sign sequence finds drafts and edited texts, drafts first", async () => {
    expect(await tids({ text: "mu usz sa" })).toEqual([0, 1, 3, 4, 5]);
  });

  test("the confidence floor applies to every matched drafted sign", async () => {
    expect(await tids({ text: "mu usz sa", floor: 0.65 })).toEqual([0, 3, 4, 5]);
  });

  test("a wildcard is one sign inside the line, on drafts and on edited texts", async () => {
    expect(await tids({ text: "mu usz sa *" })).toEqual([0, 3]);
    expect(await tids({ text: "* mu usz sa" })).toEqual([4]);
    expect(await tids({ text: "* usz sa" })).toEqual([0, 1, 3, 4, 5]);
  });

  test("several sequences share a line, or a text", async () => {
    expect(await tids({ text: "mu usz, sze gur" })).toEqual([]);
    expect(await tids({ text: "mu usz, sze gur", scope: "text" })).toEqual([0, 1, 5]);
  });

  test("a lone sign between wildcards is checked on drafts only, and the outcome says so", async () => {
    const out = await search(req({ text: "mu usz * ki" }), keys, source);
    expect(out.ok && out.results.map((r) => r.tid)).toEqual([0]);
    expect(out.ok && out.notes[0]).toMatch(/edited texts are left out/);
    expect(await tids({ text: "usz sa ki" })).toEqual([0]);
  });

  test("words, numbers, facets and facts", async () => {
    expect(await tids({ mode: "words", text: "udu niga" })).toEqual([1]);
    expect(await tids({ mode: "ids", text: "bm 1" })).toEqual([4]);
    expect(await tids({ mode: "ids", text: "P100002" })).toEqual([1, 5]);
    expect(await tids({ mode: "ids", text: "zzz9" })).toEqual([]);
    expect(await search(req({ mode: "ids", text: "p1" }), keys, source)).toEqual({ ok: false, error: "Type at least three characters of the number." });
    expect(await tids({ texts: "editions", edited: "edited" })).toEqual([3, 4, 5]);
    expect(await tids({ edited: "unedited" })).toEqual([0]);
    expect(await tids({ facts: { commodity: "SZE" } })).toEqual([0]);
  });

  test("a result's names and link come from its names chunk", async () => {
    const out = await search(req({ mode: "ids", text: "BM.1" }), keys, source);
    const names = await resultNames(out.ok ? out.results : [], source);
    expect(names.get(4)).toEqual({ id: "BM.1", designation: null, museum: null, cdliId: "P200001", url: "https://ebl.invalid/BM.1" });
  });

  test("an unknown sign is an error, not an empty result", async () => {
    expect(await search(req({ text: "udu niga" }), keys, source)).toEqual({ ok: false, error: "No sign is named UDU in this release." });
  });
});

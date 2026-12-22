import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { beforeAll, expect, test } from "vitest";
import { readRelease } from "../../src/lib/release/read";
import { buildCatalog, buildDraftChunks, buildEditedChunks, buildIdShards, buildNameChunks, buildPairChecks, catalogRows, signNames } from "../../src/lib/search/build";
import { search, type Request, type Source } from "../../src/lib/search/engine";
import { SignKeys } from "../../src/lib/search/query";
import { readCatalog, writeCatalog } from "../../src/lib/search/data";
import { makeRelease } from "../fixture";

// A confidence minimum above a period's highest sign confidence: the period is named and the reset offered.
let source: Source;
let keys: SignKeys;

beforeAll(async () => {
  const r = await readRelease(await makeRelease(mkdtempSync(join(tmpdir(), "release-"))));
  const [drafts, edited] = [buildDraftChunks(r), buildEditedChunks(r)];
  const rows = catalogRows(r);
  const catalog = writeCatalog(buildCatalog(rows, buildIdShards(rows), r.info));
  const names = buildNameChunks(rows);
  const unused = () => { throw new Error("Unexpected fetch"); };
  source = {
    shard: (n, hh) => Promise.resolve(r.shards[n]!.get(hh)!),
    checks: (hh) => Promise.resolve(buildPairChecks(r.shards[2]!.get(hh)!, drafts, edited)),
    drafts: (c) => Promise.resolve(drafts.get(c)!),
    editedLines: (c) => Promise.resolve(edited.get(c)!),
    catalog: () => Promise.resolve(readCatalog(catalog)),
    names: (c) => Promise.resolve(names.get(c)!),
    words: () => Promise.resolve({}), facts: unused, ids: unused,
  };
  keys = new SignKeys(signNames(r));
});

const req = (over: Partial<Request>): Request => ({
  mode: "signs", text: "", scope: "line", floor: 0, facets: {}, texts: "all", edited: "any", facts: {}, ...over,
});

test("a minimum above a period's highest sign confidence names the period and offers the reset", async () => {
  const cat = structuredClone(await source.catalog());
  cat.period[cat.tid.indexOf(1)] = cat.facets.period.push("Old Assyrian") - 1;
  const capped: Source = { ...source, catalog: () => Promise.resolve(cat), drafts: async (c) => {
    const chunk = structuredClone(await source.drafts(c));
    for (const line of chunk["1"]?.lines ?? []) line.p = line.p?.map(() => 0.5) ?? null;
    return chunk;
  } };
  const ceilings = new Map([["Old Assyrian", 0.5]]);
  const run = async (over: Partial<Request>) => {
    const out = await search(req({ text: "mu usz sa", ...over }), keys, capped, new Set(), ceilings);
    if (!out.ok) throw new Error(out.error);
    return out;
  };
  const below = await run({ floor: 0.5 });
  expect(below.results.some((r) => r.tid === 1)).toBe(true);
  expect(below.notes).toEqual([]);
  expect(below.excludedByFloor).toBe(false);
  const above = await run({ floor: 0.65 });
  expect(above.results.some((r) => r.tid === 1)).toBe(false);
  expect(above.results.some((r) => r.tid === 0)).toBe(true);
  expect(above.notes).toEqual(["This minimum excludes all photo readings from Old Assyrian: no sign there has a confidence above 50%."]);
  expect(above.excludedByFloor).toBe(true);
  expect(await run({ floor: 0.65, facets: { period: "Old Assyrian" } })).toMatchObject({ results: [], excludedByFloor: true });
  for (const over of [{ floor: 0 }, { floor: 0.65, texts: "editions" }, { floor: 0.65, facets: { period: "Ur III" } }, { floor: 0.65, text: "" }] as const) {
    expect(await run(over)).toMatchObject({ ok: true, excludedByFloor: false });
  }
});

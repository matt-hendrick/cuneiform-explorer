import { withheldIndex, withheldNotices } from "../../src/lib/search/withheld";
import { LIST_PAGE } from "../../src/lib/paging";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { beforeAll, expect, test } from "vitest";
import { readRelease, type Release } from "../../src/lib/release/read";
import { buildCatalog, buildIdShards, buildNameChunks, catalogRows, facetOptions, recordOnlyPeriods, signOnlyPeriods } from "../../src/lib/search/build";
import { idWriter, readIdShard } from "../../src/lib/search/id-shard";
import { readCatalog, writeCatalog } from "../../src/lib/search/data";
import { search, type Request, type Source } from "../../src/lib/search/engine";
import { exportResults } from "../../src/lib/search/export";
import { SignKeys } from "../../src/lib/search/query";
import { photoLookup, scopeConflict } from "../../src/client/search-scope";
import { makeRelease } from "../fixture";

let release: Release;
const keys = new SignKeys([]);
beforeAll(async () => {
  release = await readRelease(await makeRelease(mkdtempSync(join(tmpdir(), "release-"))));
});

const req = (over: Partial<Request>): Request => ({
  mode: "signs", text: "", scope: "line", floor: 0, facets: {}, texts: "all", edited: "any", facts: {}, ...over,
});

test("a release period includes its distinct text labels without altering links or exported periods", async () => {
  const period = "Early Dynastic III";
  const info = { ...release.info, periods: { ed3: { ...release.info.periods.ur3!, period, words: null } },
    edited: { ...release.info.edited, scope: {
      ed3: { cdli_periods: ["ED IIIa", "ED IIIb"], ebl_periods: ["Fara", "ED IIIb"], cdli_proveniences: [], ebl_sites: [] },
    } } };
  const rows = catalogRows(release).map((row) => ({ ...row, period: ["ED IIIa", "ED IIIb", "Fara"][row.tid - 3] ?? period }));
  const cat = readCatalog(writeCatalog(buildCatalog(rows, new Map(), info)));
  const names = buildNameChunks(rows);
  const unused = () => { throw new Error("Unexpected shard"); };
  const input: Source = {
    catalog: () => Promise.resolve(cat), names: (i) => Promise.resolve(names.get(i)!),
    words: () => Promise.resolve({}), shard: unused, checks: unused, drafts: unused, editedLines: unused, facts: unused, ids: unused,
  };
  const filter = (label: string, over: Partial<Request> = {}) => search(req({ facets: { period: label }, ...over }), keys, input);
  expect(facetOptions(cat, "period")[0]).toMatchObject({ v: period, n: rows.length });
  const result = await filter(period, { texts: "editions" });
  if (!result.ok) throw new Error(result.error);
  expect(result.results.map((r) => r.tid)).toEqual([3, 4, 5]);
  expect(result.notes.join(" ")).toContain("ED IIIa, ED IIIb, Fara");
  const query = { site: "https://example.org", source: "digest", release: "t0" };
  const file = await exportResults(result.results, cat, input,
    { ...query, sources: result.sources, notes: result.notes, params: new URLSearchParams({ period, texts: "editions" }) }, "tsv", () => {});
  const [header, ...records] = (await file.text()).trim().split("\r\n").map((line) => line.split("\t"));
  expect(records.map((r) => r[header!.indexOf("period")])).toEqual(["ED IIIa", "ED IIIb", "Fara"]);
  expect(records[0]![header!.indexOf("search_url")]).toContain("period=Early+Dynastic+III");
  expect(await filter("Fara")).toMatchObject({ results: [{ tid: 5 }] });
  expect(await filter(period, { texts: "drafts" })).toMatchObject({ results: rows.filter((r) => r.tid < 3).map(({ tid }) => ({ tid })) });
  const only = recordOnlyPeriods(cat);
  expect([...only]).toEqual(["ED IIIa", "ED IIIb", "Fara"]);
  const words = req({ mode: "words", text: "mu", facets: { period: "Fara" } });
  const signs = signOnlyPeriods(info);
  expect(scopeConflict(words, signs, only)?.message).toContain("Fara covers text records only");
  expect(scopeConflict({ ...words, texts: "editions" }, signs, only)).toMatchObject({ field: "texts", value: "drafts", clearPeriod: true });
  expect(scopeConflict({ ...words, facets: { period } }, signs, only)?.field).toBe("period");
  expect(scopeConflict({ ...words, mode: "signs" }, signs, only)).toBeUndefined();
  expect(scopeConflict({ ...words, text: "" }, signs, only)).toBeUndefined();
  expect(scopeConflict({ ...words, facets: { period } }, new Set(), only)).toBeUndefined();
});

test("restricted, conflicting and canonical labels stay separate even when named in another scope", () => {
  const scope = { cdli_periods: ["Shared", "Unique", "Other"], ebl_periods: ["Limited"], cdli_proveniences: [], ebl_sites: ["One site"] };
  const info = { ...release.info, periods: { ...release.info.periods, other: { ...release.info.periods.ur3!, period: "Other" } },
    edited: { ...release.info.edited, scope: { ur3: scope, other: { ...scope, cdli_periods: ["Shared"] } } } };
  const rows = ["Shared", "Unique", "Other", "Limited"].map((period) => ({ ...catalogRows(release)[0]!, period }));
  const cat = buildCatalog(rows, new Map(), info);
  expect(cat.periodParents).toEqual({ [cat.facets.period.indexOf("Unique")]: cat.facets.period.indexOf("Ur III") });
  expect(facetOptions(cat, "period").map(({ n }) => n)).toEqual([1, 1, 1, 1, 1]);
});

test("complete CDLI numbers match only their own rows in the packed number index", async () => {
  const rows = catalogRows(release);
  // P010000 used to retrieve P100001 and P100002. A museum field must not supply a CDLI identity either.
  rows[0]!.museum = "XP 010000 + BM 001";
  const lookup = () => {
    const ids = buildIdShards(rows);
    const cat = { ...buildCatalog(rows, ids, release.info), idManifest: "fixture" };
    const pack = idWriter(cat.idShards, cat.idManifest);
    const source = {
      catalog: () => Promise.resolve(cat),
      ids: (h: number) => Promise.resolve(readIdShard(pack(h, ids.get(h)!), h, cat)),
    } as Source;
    return async (text: string) => {
      const result = await search(req({ mode: "ids", text }), keys, source);
      if (!result.ok) throw new Error(result.error);
      return result.results.map((r) => r.tid);
    };
  };
  const before = lookup();
  expect(await before("P010000")).toEqual([]);
  expect(await before("XP 0100")).toEqual([0]);
  expect(await before("P100002")).toEqual([1, 5]);
  rows[0]!.id = "P010000";
  rows[1]!.id = "P000001";
  rows.find((r) => r.tid === 4)!.cdliId = "P000001";
  const after = lookup();
  expect(await after("p-010000")).toEqual([0]);
  expect(await after("P000001")).toEqual([1, 4]);
  expect(await after("P100002")).toEqual([5]);
});

test("a complete P-number under Signs offers Catalogue ID unless it names a sign", () => {
  const query = req({ text: "p010000" });
  expect(photoLookup(query, keys)?.href).toBe("/search/?mode=ids&q=P010000");
  expect(photoLookup(query, new SignKeys(["P010000"]))?.href).toBe("/concordance/?sign=P010000");
  expect(photoLookup(req({ text: "XP 010000" }), keys)).toBeUndefined();
});

test("withheld ID notices link to the sorted page and do not match partial IDs", () => {
  const t = release.tables["tablets.parquet"].find((row) => row.status === "withheld")!;
  const edited = { ...t, id: "P200002", edited: true, cdli_url: "https://cdli.invalid/P200002" };
  const others = Array.from({ length: LIST_PAGE - 1 }, (_, i) => ({ ...t, id: `P${110000 + i}` }));
  const file = withheldIndex({ release, withheld: [edited, ...others, t] });
  const notices = (text: string) => withheldNotices(file, release.manifestSha256, text);
  expect(notices(t.id)).toEqual([{ id: t.id, href: "/withheld/no-lines/#P100003", reason: release.info.withheld_reasons.no_lines }]);
  expect(notices("p 200002")).toMatchObject([{ id: edited.id, href: "/withheld/no-lines/2/#P200002" }]);
  expect(notices("20000")).toEqual([]);
  expect(notices("P010000")).toEqual([]);
  const short = withheldIndex({ release, withheld: [{ ...t, id: "P000001" }] });
  expect(withheldNotices(short, release.manifestSha256, "p 000001")).toMatchObject([{ id: "P000001" }]);
  expect(() => withheldNotices(file, "stale", t.id)).toThrow(/differs/);
});

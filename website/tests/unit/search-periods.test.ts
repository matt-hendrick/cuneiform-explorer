import { encodeShard, parseShard } from "../../src/lib/release/shards";
import { withheldIndex, withheldNotices } from "../../src/lib/search/withheld";
import { LIST_PAGE } from "../../src/lib/paging";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { beforeAll, expect, test } from "vitest";
import { readRelease, type Release } from "../../src/lib/release/read";
import { buildCatalog, buildIdShards, buildNameChunks, catalogRows, confidenceCeilings, facetOptions, recordOnlyPeriods, signOnlyPeriods } from "../../src/lib/search/build";
import { idManifest, idWriter, readIdShard } from "../../src/lib/search/id-shard";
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

test("catalogue runs preserve ID gaps, absent facets and every search field", () => {
  const rows = catalogRows(release).map((row, i) => ({
    ...row, tid: i < 2 ? i + 4 : i + 21, genre: i < 3 ? null : "Letter",
  }));
  const cat = buildCatalog(rows, buildIdShards(rows), release.info);
  const packed = writeCatalog(cat);
  expect(readCatalog(JSON.parse(JSON.stringify(packed)) as typeof packed)).toEqual(cat);
  packed.genre.counts.pop();
  expect(() => readCatalog(packed)).toThrow(/catalogue run/i);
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

test("both precise and broad dates find the same photo readings and editions", async () => {
  const period = "Late Babylonian";
  const date = "Hellenistic";
  const info = { ...release.info, periods: { ur3: { ...release.info.periods.ur3!, period } },
    edited: { ...release.info.edited, scope: {
      ur3: { cdli_periods: [date], ebl_periods: ["Parthian"], cdli_proveniences: [], ebl_sites: [] },
    } } };
  const r = { ...release, info, tables: { ...release.tables,
    "tablets.parquet": release.tables["tablets.parquet"].map(t => ({ ...t, catalogue_period: date })),
    "edited.parquet": release.tables["edited.parquet"].map(e => ({ ...e, period: e.tid === 3 ? date : "Parthian" })),
  } };
  const rows = catalogRows(r);
  const cat = readCatalog(writeCatalog(buildCatalog(rows, new Map(), info)));
  const input = { catalog: () => Promise.resolve(cat) } as Source;
  const filter = (label: string) => search(req({ facets: { period: label } }), keys, input);
  expect(await filter(date)).toMatchObject({ results: [{ tid: 0 }, { tid: 1 }, { tid: 3 }], notes: [] });
  expect(await filter(period)).toMatchObject({ results: rows.map(({ tid }) => ({ tid })) });
  expect([...recordOnlyPeriods(cat)]).toEqual(["Parthian"]);
  const ceilings = confidenceCeilings(r);
  expect(ceilings.get(date)).toBeGreaterThan(0);
  expect(ceilings.get(period)).toBe(ceilings.get(date));
  const missing = catalogRows({ ...r, tables: { ...r.tables,
    "tablets.parquet": r.tables["tablets.parquet"].map(t => ({ ...t, catalogue_period: null })),
  } });
  expect(missing[0]).toMatchObject({ period, cataloguePeriod: "Period unknown" });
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

function indexLookup(rows: ReturnType<typeof catalogRows>) {
  const ids = buildIdShards(rows);
  const cat = { ...buildCatalog(rows, ids, release.info), idManifest: idManifest("fixture") };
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
}

test("qualified BDTNS numbers match photo and edited references without adding bare digits", async () => {
  const lookup = indexLookup(catalogRows({
    ...release,
    bdtns: new Map([["P100001", "015742"]]),
    editedBdtns: new Map([["cdli:P100001", "015742"]]),
    tables: { ...release.tables, "edited.parquet": release.tables["edited.parquet"].map(e =>
      e.tid === 4 ? { ...e, edition: "cdli:P100001", cdli_id: null } : e) },
  }));
  expect(await lookup("BDTNS 015742")).toEqual([0, 4]);
  expect(await lookup("bdtns:15742")).toEqual([0, 4]);
  expect(await lookup("015742")).toEqual([]);
  expect(await lookup("BDTNS 015743")).toEqual([]);
});

test("complete CDLI numbers match only their own rows in the packed number index", async () => {
  const rows = catalogRows(release);
  // P010000 used to retrieve P100001 and P100002. A museum field must not supply a CDLI identity either.
  rows[0]!.museum = "XP 010000 + BM 001";
  const before = indexLookup(rows);
  expect(await before("P010000")).toEqual([]);
  expect(await before("XP 0100")).toEqual([0]);
  expect(await before("P100002")).toEqual([1, 5]);
  rows[0]!.id = "P010000";
  rows[1]!.id = "P000001";
  rows.find((r) => r.tid === 4)!.cdliId = "P000001";
  const after = indexLookup(rows);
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

test("official links use exact source references, including joined editions and linked photos", async () => {
  const base = "https://www.ebl.lmu.de/fragmentarium/";
  const r = { ...release, tables: structuredClone(release.tables) };
  const tablets = r.tables["tablets.parquet"];
  tablets[0]!.photo_page_url = base + "BM.11";
  tablets[0]!.museum_no = "BM.1";
  const joined = r.tables["edited.parquet"].find((e) => e.tid === 5)!;
  joined.ebl_ids.push("BM.1 + X/2", "P100001");
  joined.ebl_urls.push(base + "BM.1%20%2B%20X%2F2", base + "P100001");
  const find = indexLookup(catalogRows(r));
  expect(await find("https://cdli.earth/artifacts/100001")).toEqual([0]);
  expect(await find("https://cdli.earth/artifacts/010000")).toEqual([]);
  expect(await find(base + "BM.1")).toEqual([4]);
  expect(await find(base + "BM.11")).toEqual([0]);
  expect(await find(base + "BM.01")).toEqual([]);
  expect(await find(base + "P100001")).toEqual([1, 5]);
  expect(await find(joined.ebl_urls[0]!)).toEqual([1, 5]);
  expect(await find("bm 001")).toContain(0);
  expect(photoLookup(req({ text: joined.ebl_urls[0]! }), keys)?.href)
    .toBe("/search/?mode=ids&q=" + encodeURIComponent(joined.ebl_urls[0]!));
  const t = tablets.find((row) => row.status === "withheld")!;
  const file = withheldIndex({ release: r, withheld: [{ ...t, id: "P000001", photo_page_url: base + "BM.1" }] });
  for (const text of ["https://cdli.earth/artifacts/1", base + "BM.1"]) {
    expect(withheldNotices(file, r.manifestSha256, text)).toMatchObject([{ id: "P000001" }]);
  }
});

test("other hosts, routes and schemes cannot supply catalogue references", async () => {
  const lookup = indexLookup(catalogRows(release));
  const cdli = "https://cdli.earth";
  const ebl = "https://www.ebl.lmu.de/fragmentarium/";
  for (const text of ["http://cdli.earth/artifacts/100002", "javascript:alert(1)", "https://other@cdli.earth/artifacts/100002",
    cdli + ".invalid/artifacts/100002", cdli + "/other/../artifacts/100002", cdli + "/artifacts/100002/file",
    cdli + "/artifacts/100002?x=1", cdli + "/dl/photo/P100002.jpg", ebl + "BM.1/text", ebl + "%FE", ebl + "%00"]) {
    await expect(lookup(text)).rejects.toThrow("CDLI artifact");
    expect(photoLookup(req({ text }), keys)).toBeUndefined();
  }
});

test("a period's confidence ceiling is the highest sign confidence in its photo readings", () => {
  const period = new Map(release.tables["tablets.parquet"].map((t) => [t.tid, release.info.periods[t.period]!.period]));
  const expected = new Map<string, number>();
  for (const l of release.tables["lines.parquet"]) {
    for (const p of l.sign_p ?? []) expected.set(period.get(l.tid)!, Math.max(expected.get(period.get(l.tid)!) ?? 0, p));
  }
  expect(expected.size).toBeGreaterThan(0);
  expect(confidenceCeilings(release)).toEqual(expected);
  const blank = { ...release, tables: { ...release.tables, "lines.parquet": release.tables["lines.parquet"].map((l) => ({ ...l, sign_p: null })) } };
  expect(confidenceCeilings(blank).size).toBe(0);
});

test("word matches warn about partial numbers without treating reading indices as counts", async () => {
  const cat = buildCatalog(catalogRows(release), new Map(), release.info);
  const unused = () => { throw new Error("Unexpected shard"); };
  const indexed: Source = {
    catalog: () => Promise.resolve(cat), names: unused, shard: unused, checks: unused,
    drafts: unused, editedLines: unused, facts: unused, ids: unused,
    words: () => Promise.resolve({
      "1(disz)": [[1, 0, 1, 1, 1]], udu: [[1, 0, 2, 2, 1]], sila3: [[1, 0, 3, 3, 1]],
    }),
  };
  const lookup = (text: string) => search(req({ mode: "words", text }), keys, indexed);
  for (const text of ["1(disz) udu", "1(diš) udu"]) {
    expect(await lookup(text)).toMatchObject({
      ok: true, notes: [expect.stringContaining("part of a longer number")],
      results: [{ tid: 1, hits: [{ start: 1, length: 2 }] }],
    });
  }
  expect(await lookup("sila₃")).toMatchObject({ ok: true, notes: [], results: [{ tid: 1 }] });
  expect(await lookup("3(disz)")).toMatchObject({ ok: true, notes: [], results: [] });
});

test("long sign searches cover every position with the fewest triples", async () => {
  const signs = "MU USZ SA KI DU SZE GUR AN LU".split(" ");
  const rows = catalogRows(release);
  const cat = buildCatalog(rows, buildIdShards(rows), release.info);
  const unused = () => { throw new Error("Unexpected shard"); };
  for (let size = 3; size <= signs.length; size++) {
    const query = signs.slice(0, size);
    // Edition 3 matches. Edition 4 has the same triples displaced after the first sign.
    const grams = Object.fromEntries(query.slice(2).map((_, pos) => [
      query.slice(pos, pos + 3).join(" "),
      [{ tid: 3, line: 0, pos }, { tid: 4, line: 0, pos: pos ? pos + 1 : pos }],
    ]));
    const shard = parseShard(encodeShard(3, "00", grams), "triples");
    const requested: string[] = [];
    const input: Source = {
      catalog: () => Promise.resolve(cat), names: (i) => Promise.resolve(buildNameChunks(rows).get(i)!),
      shard: () => Promise.resolve({ ...shard, postings(gram: string) { requested.push(gram); return shard.postings(gram); } }),
      words: unused, checks: unused, drafts: unused, editedLines: unused, facts: unused, ids: unused,
    };
    const result = await search(req({ text: query.join(" ") }), new SignKeys(signs), input);
    if (!result.ok) throw new Error(result.error);
    expect(result.results.map((r) => r.tid)).toEqual(size === 3 ? [3, 4] : [3]);
    expect(requested).toHaveLength(Math.ceil(size / 3));
    expect(new Set(requested.flatMap((g) => g.split(" ")))).toEqual(new Set(query));
  }
});

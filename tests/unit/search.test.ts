import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { beforeAll, describe, expect, test } from "vitest";
import { encodeShard, parseShard, type Posting } from "../../src/lib/release/shards";
import { readRelease, type Release } from "../../src/lib/release/read";
import {
  buildCatalog, buildDraftChunks, buildPairChecks, buildEditedChunks, buildFacts, buildIdShards, buildNameChunks, buildWordShards, catalogRows,
  searchOptions, signNames, signOnlyPeriods,
} from "../../src/lib/search/build";
import { exportResults, record } from "../../src/lib/search/export";
import { resultNames, search, type Request, type Source } from "../../src/lib/search/engine";
import { SignKeys } from "../../src/lib/search/query";
import { idShardOf, trigrams, readCatalog, writeCatalog, type CatalogFile } from "../../src/lib/search/data";
import { describe as describeSearch, scopeConflict } from "../../src/client/search-scope";
import { EDITED_SIGNS, makeRelease, signOnlySecond } from "../fixture";

let release: Release;
let source: Source;
let keys: SignKeys;

beforeAll(async () => {
  const r = await readRelease(await makeRelease(mkdtempSync(join(tmpdir(), "release-"))));
  release = r;
  const [drafts, edited, words] = [buildDraftChunks(r), buildEditedChunks(r), await buildWordShards(r)];
  const rows = catalogRows(r);
  const ids = buildIdShards(rows);
  const [catalog, names] = [buildCatalog(rows, ids, r.info), buildNameChunks(rows)];
  const must = <T>(v: T | undefined, what: string): T => {
    if (v === undefined) throw new Error(`fetched a file the build did not write: ${what}`);
    return v;
  };
  source = {
    shard: (n, hh) => Promise.resolve(must(r.shards[n]!.get(hh), `shard ${n}/${hh}`)),
    checks: (hh) => Promise.resolve(buildPairChecks(r.shards[2]!.get(hh)!, drafts, edited)),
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
  test("word scope distinguishes a sign-only period from a word index with no hits", async () => {
    const { info } = await readRelease(await makeRelease(mkdtempSync(join(tmpdir(), "words-")), signOnlySecond));
    const only = signOnlyPeriods(info);
    const words = req({ mode: "words", text: "sze", facets: { period: "Old Assyrian" } });
    for (const floor of [0, 0.5]) {
      const problem = scopeConflict({ ...words, floor }, only);
      expect(problem?.message).toContain("Choose Signs");
      expect(problem).toMatchObject({ field: "period", value: "" });
    }
    expect(scopeConflict({ ...words, text: " " }, only)).toBeUndefined();
    expect(scopeConflict({ ...words, mode: "signs" }, only)).toBeUndefined();
    expect(scopeConflict({ ...words, facets: {} }, only)).toBeUndefined();
    expect(scopeConflict({ ...words, facets: { period: "Ur III" } }, only)).toBeUndefined();
    // Across periods the applied search names the periods whose photo readings it cannot match.
    expect(describeSearch({ ...words, facets: {} }, only)).toContain("not Old Assyrian (signs only)");
    expect(describeSearch({ ...words, facets: { period: "Ur III" } }, only)).not.toContain("signs only");
    expect(describeSearch({ ...words, mode: "signs", facets: {} }, only)).not.toContain("signs only");
    expect(scopeConflict({ ...words, texts: "editions" }, only)?.field).toBe("texts");
    info.periods.ur3!.period = "Old Assyrian";
    expect(signOnlyPeriods(info).size).toBe(0);
    expect(searchOptions(info).modes.map(([key]) => key)).toEqual(["signs", "words", "ids"]);
    info.periods.ur3!.words = null;
    expect(searchOptions(info).modes.map(([key]) => key)).toEqual(["signs", "ids"]);
  });

  test("an unknown collection cannot match rows without a collection", async () => {
    const out = await search(req({ facets: { collection: "Absent" } }), keys, source);
    expect(out).toEqual({ ok: false, error: "Unavailable collection: Absent" });
  });

  test("a sign sequence finds drafts and edited texts, drafts first", async () => {
    expect(await tids({ text: "mu usz sa" })).toEqual([0, 1, 3, 4, 5]);
  });

  test("a positive floor excludes uncalibrated sign hits only", async () => {
    const mixed: Source = { ...source, drafts: async (c) => {
      const chunk = structuredClone(await source.drafts(c));
      for (const line of chunk["1"]?.lines ?? []) line.p = null;
      return chunk;
    } };
    for (const floor of [0, 0.05]) {
      const result = await search(req({ text: "mu usz sa", floor }), keys, mixed);
      if (!result.ok) throw new Error(result.error);
      expect(result.results.some((r) => r.tid === 1)).toBe(floor === 0);
      expect(result.results.some((r) => r.tid === 0)).toBe(true);
    }
  });

  test("pair checks agree with scanning whole lines at and around confidence boundaries", async () => {
    const mixed = structuredClone(release.tables["lines.parquet"]);
    for (const l of mixed) if (l.tid === 1) l.sign_p = null;
    const drafts = buildDraftChunks({ ...release, tables: { ...release.tables, "lines.parquet": mixed } });
    const edited = buildEditedChunks(release);
    const noLines = (): never => { throw new Error("Pair verification fetched full lines"); };
    const index = { ...source, drafts: noLines, editedLines: noLines,
      checks: (hh: string) => Promise.resolve(buildPairChecks(release.shards[2]!.get(hh)!, drafts, edited)) };
    const lines = [
      ...mixed.map((l) => ({ tid: l.tid, line: l.line, signs: l.signs, p: l.sign_p })),
      ...Object.entries(EDITED_SIGNS).flatMap(([id, rows]) =>
        rows.map((signs, line) => ({ tid: Number(id), line, signs, p: undefined }))),
    ];
    for (const text of ["MU USZ", "* MU USZ", "MU USZ *", "* USZ SA *", "MU USZ * *"]) {
      for (const floor of [0, 0.72, 0.85, 0.92, 0.920000001]) {
        const terms = text.split(" ");
        const expected = lines.flatMap(({ tid, line, signs, p }) => signs.flatMap((_, start) => {
          const matches = start + terms.length <= signs.length && terms.every((term, i) =>
            term === "*" || (signs[start + i] === term && (!floor || p === undefined || (p && p[start + i]! >= floor))));
          return matches ? [[tid, line, start, terms.length]] : [];
        }));
        const out = await search(req({ text, floor }), keys, index);
        if (!out.ok) throw new Error(out.error);
        expect(out.results.flatMap((r) => r.hits.map((h) => [r.tid, h.line, h.start, h.length]))).toEqual(expected);
        expect(out.notes.length > 0).toBe(text === "MU USZ" && floor > 0 || text === "MU USZ *" && floor > 0);
      }
    }
    await expect(search(req({ text: "MU USZ *" }), keys, { ...index, checks: () => Promise.resolve([]) }))
      .rejects.toThrow("Missing pair check");
  });

  test("broad wildcard triples verify one pair at the right offset, including damage on either side", async () => {
    // A mixed draft and edition index. Each edition would otherwise need a separate file.
    const cat = await source.catalog();
    cat.tid = Array.from({ length: 41 }, (_, i) => i * 128);
    cat.kind = cat.tid.map((tid) => tid ? 1 : 0);
    cat.edited = cat.tid.map((tid) => tid ? 1 : 0);
    const places = cat.tid.map((tid) => ({ tid, line: 0, pos: 1 }));
    const triples = parseShard(encodeShard(3, "00", { "MU USZ SA": places }), "triples");
    const pairs = parseShard(encodeShard(2, "00", { "MU USZ": places }), "pairs");
    const checks = cat.tid.map((tid, i) => {
      if (!tid) return [5, null] as [number, null];
      // The triple itself is visible. Every other line has a visible sign on the left,
      // and every third line has one on the right.
      return (i % 2) * 65536 + 1 + Number(i % 3 === 0);
    });
    const noLines = (): never => { throw new Error("Fetched line chunks"); };
    const index: Source = {
      ...source, catalog: () => Promise.resolve(cat), shard: (n) => Promise.resolve(n === 2 ? pairs : triples),
      checks: () => Promise.resolve(checks), drafts: noLines, editedLines: noLines,
    };
    for (const [left, right] of [[1, 0], [0, 1], [1, 1]] as const) {
      const text = (left ? "* " : "") + "MU USZ SA" + (right ? " *" : "");
      const out = await search(req({ text }), keys, index);
      if (!out.ok) throw new Error(out.error);
      expect(out.results).toEqual(cat.tid.flatMap((tid, row) =>
        !tid || ((!left || row % 2) && (!right || row % 3 === 0))
          ? [{ row, tid, hits: [{ line: 0, start: 1 - left, length: 3 + left + right }] }] : []));
    }
    const query = req({ text: "MU USZ SA *" });
    // A confidence floor needs probabilities for all three signs. Check that
    // the draft with unknown probabilities stays out even on a broad query.
    const filtered = await search({ ...query, floor: 0.5 }, keys, {
      ...index,
      drafts: () => Promise.resolve({ 0: { id: "P100001", lines: [{
        line: 0, label: "1", surface: "obverse", column: "0", included: true, signs: ["AN", "MU", "USZ", "SA", "DU"], p: null,
      }] } }),
      editedLines: (chunk) => {
        const left = chunk % 2;
        const right = Number(chunk % 3 === 0);
        return Promise.resolve({ [chunk * 128]: [["obverse", "0", "1", 3 + left + right, 6 + left + right * 8]] });
      },
    });
    if (!filtered.ok) throw new Error(filtered.error);
    expect(filtered.results.map((r) => r.tid)).toEqual(cat.tid.filter((tid, row) => tid && row % 3 === 0));
    expect(filtered.notes.join(" ")).toContain("without calibrated sign probabilities");
    const incomplete = parseShard(encodeShard(2, "00", { "MU USZ": places.slice(1) }), "incomplete");
    await expect(search(query, keys, { ...index, shard: (n) => Promise.resolve(n === 2 ? incomplete : triples) }))
      .rejects.toThrow("Missing pair posting");
    await expect(search(query, keys, { ...index, checks: () => Promise.resolve([]) })).rejects.toThrow("Missing pair check");
  });

  test("the confidence floor applies to every matched drafted sign", async () => {
    expect(await tids({ text: "mu usz sa", floor: 0.65 })).toEqual([0, 3, 4, 5]);
  });

  test("a wildcard is one sign inside the line, on drafts and on edited texts", async () => {
    expect(await tids({ text: "mu usz sa *" })).toEqual([0, 3]);
    expect(await tids({ text: "* mu usz sa" })).toEqual([4]);
    expect(await tids({ text: "* usz sa" })).toEqual([0, 1, 3, 4, 5]);
  });

  test("edited wildcards require consecutive pairs at every slot, including gaps beyond a bitset word", async () => {
    // Pair starts at 0, 3, and 29..33. The two early pairs are separated
    // by damage. The last six signs are visible despite a large leading gap.
    const pairs: Record<string, Posting[]> = {};
    for (const [pos, gram] of [[0, "MU USZ"], [3, "SA DU"], [29, "MU USZ"], [30, "USZ SA"],
      [31, "SA DU"], [32, "DU KI"], [33, "KI LU"]] as const) {
      (pairs[gram] ??= []).push({ tid: 3, line: 0, pos });
    }
    const shard = parseShard(encodeShard(2, "00", pairs), "pairs");
    const chunks = buildEditedChunks({
      ...release,
      tables: { ...release.tables, "edited_lines.parquet": [
        { tid: 3, line: 0, surface: "reverse", column: "0", label: "2", n_signs: 10 },
      ] },
      shards: { 2: new Map([["00", shard]]) },
    });
    async function starts(text: string) {
      const result = await search(req({ text }), keys, {
        ...source, shard: () => Promise.resolve(shard),
        checks: () => Promise.resolve(buildPairChecks(shard, new Map(), chunks)),
        editedLines: (c) => {
          if (!text.includes("*")) throw new Error("Exact search fetched line coverage");
          return Promise.resolve(chunks.get(c)!);
        },
      });
      if (!result.ok) throw new Error(result.error);
      return result.results.flatMap((r) => r.hits.map((hit) => hit.start));
    }
    expect(await starts("MU USZ")).toEqual([0, 29]);
    expect(await starts("MU USZ *")).toEqual([29]);
    expect(await starts("* SA DU")).toEqual([30]);
    expect(await starts("MU USZ * SA DU")).toEqual([]);
    expect(await starts("MU USZ * * KI LU")).toEqual([29]);
    expect(await starts("* * MU USZ")).toEqual([]);
    expect(await starts("DU KI *")).toEqual([32]);
    expect(await starts("KI LU *")).toEqual([]);
  });

  test("several sequences share a line, or a text", async () => {
    expect(await tids({ text: "mu usz, sze gur" })).toEqual([]);
    expect(await tids({ text: "mu usz, sze gur", scope: "text" })).toEqual([0, 1, 5]);
  });

  test("a lone sign between wildcards is checked on drafts only, and the outcome says so", async () => {
    const out = await search(req({ text: "mu usz * ki" }), keys, source);
    expect(out.ok && out.results.map((r) => r.tid)).toEqual([0]);
    expect(out).toMatchObject({ ok: true, sources: "drafts", notes: [expect.stringContaining("Text records not searched")] });
    for (const text of ["mu usz * ki", "mu * sa ki", "mu usz * sa *", "mu usz, mu * sa ki"]) {
      for (const scope of ["line", "text"] as const) {
        const rejected = await search(req({ text, scope, texts: "editions" }), keys, source);
        expect(!rejected.ok && rejected.error).toContain("Text records not searched");
      }
    }
    expect(await search(req({ text: "mu usz *", texts: "editions" }), keys, source))
      .toMatchObject({ ok: true, sources: "editions", notes: [] });
    expect(await search(req({ text: "mu usz * ki", texts: "drafts" }), keys, source))
      .toMatchObject({ ok: true, sources: "drafts", notes: [] });
    expect(await tids({ text: "mu usz * ki", floor: 0.7 })).toEqual([0]);
    expect(await tids({ text: "mu usz * ki", floor: 0.71 })).toEqual([]);
    expect(await tids({ text: "usz sa ki" })).toEqual([0]);
  });

  test("only candidates needing verification fetch line chunks", async () => {
    const unexpected = (): never => { throw new Error("Unnecessary line request"); };
    const noLines = { ...source, drafts: unexpected, editedLines: unexpected };
    const drafts = await search(req({ text: "mu usz sa *", texts: "drafts" }), keys, { ...source, editedLines: unexpected });
    expect(drafts.ok && drafts.results.map((r) => r.tid)).toEqual([0]);
    const disjoint = await search(req({ text: "mu usz *, sze gur" }), keys, noLines);
    expect(disjoint.ok && disjoint.results).toEqual([]);
    const words = await search(req({ mode: "words", text: "udu niga" }), keys, noLines);
    expect(words.ok && words.results.map((r) => r.tid)).toEqual([1]);
    const filtered = await search(req({ mode: "words", text: "udu", floor: 0.5, edited: "unedited" }), keys, noLines);
    expect(filtered.ok && filtered.results).toEqual([]);
  });

  test("number shards keep only relevant aliases and still find every spelling", async () => {
    const rows = catalogRows(release);
    const first = rows[0]!;
    first.designation = "Šu.00073, 019";
    first.museum = "𒀭-šU.73";
    first.eblIds = ["XB.00432", "XB 432"];
    const ids = buildIdShards(rows);
    for (const [h, shard] of ids) {
      const entry = shard.find(([tid]) => tid === first.tid);
      if (!entry) continue;
      for (const alias of entry[1].split("\n").filter(Boolean)) {
        expect(trigrams(alias).map(idShardOf)).toContain(h);
      }
    }
    const local: Source = {
      ...source,
      catalog: () => Promise.resolve(buildCatalog(rows, ids, release.info)),
      ids: (s) => Promise.resolve(ids.get(s)!),
    };
    const lookup = (text: string) => search(req({ mode: "ids", text }), keys, local);
    for (const text of ["𒀭-Šu 073", "šu73", "Šu.073,19", "šU7"]) {
      expect(await lookup(text)).toMatchObject({ results: [{ tid: first.tid }] });
    }
    expect(await lookup("xb432")).toMatchObject({ results: [{ tid: first.tid, eblRefs: first.eblIds }] });
    expect(await lookup("XB-")).toMatchObject({ ok: false });
  });

  test("exact CDLI and eBL references retain each matching edition and its own attribution", async () => {
    const edited = structuredClone(release.tables["edited.parquet"]);
    for (const [tid, refs] of [[3, ["ISACM-A.30044", "ISACM-A.30044"]], [4, ["ISACM A030044"]]] as const) {
      const row = edited.find((e) => e.tid === tid)!;
      row.ebl_ids.push(...refs);
      row.ebl_urls.push(...refs.map((id) => `https://ebl.invalid/${id}`));
    }
    const fragment = edited.find((e) => e.tid === 4)!;
    const groups = () => catalogRows({ ...release, tables: { ...release.tables, "edited.parquet": edited } });
    Object.assign(fragment, { cdli_id: null, cdli_url: null, edition: "cdli:P654321" });
    const rows = groups();
    const names = buildNameChunks(rows);
    const ids = buildIdShards(rows);
    const local: Source = {
      ...source,
      catalog: () => Promise.resolve(buildCatalog(rows, ids, release.info)),
      ids: (s) => Promise.resolve(ids.get(s)!),
      names: (c) => Promise.resolve(names.get(c)!),
    };
    const lookup = (text: string) => search(req({ mode: "ids", text }), keys, local);
    const out = await lookup("isacm.a 30044");
    expect(out.ok && out.results).toMatchObject([
      { tid: 3, eblRefs: ["ISACM-A.30044"] }, { tid: 4, eblRefs: ["ISACM A030044"] },
    ]);
    const results = await resultNames(out.ok ? out.results : [], local);
    expect(results.get(3)?.url).toBe("https://cdli.invalid/P200002");
    expect(results.get(4)).toMatchObject({ id: "BM.1", cdliId: "P654321", url: "https://ebl.invalid/BM.1" });
    expect(await lookup("p 654321")).toMatchObject({ results: [{ tid: 4 }] });
    expect(await lookup("P65432")).toMatchObject({ results: [] });
    expect(await search(req({ mode: "ids", text: "P654321", texts: "drafts" }), keys, local)).toMatchObject({ results: [] });
    for (const edition of ["ebl:BM.1", "cdli:P654321-extra", "cdli:654321", "cdli:P000000", "cdli:P123"]) {
      fragment.edition = edition;
      expect(groups().find((r) => r.tid === 4)?.cdliRef).toBeUndefined();
    }
    expect(await lookup("isacm")).toMatchObject({ results: [] });
  });

  test("numbers, facets and facts", async () => {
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
    expect(await search(req({ text: "udu niga" }), keys, source)).toEqual({ ok: false, unknownSign: true, error: "No sign is named UDU in this release." });
  });
});

describe("search downloads", () => {
  test("quotes delimiters and embedded lines while neutralising formula prefixes", () => {
    expect(record(['ŠE, "A"', "b\nc", "+1", "  =2", "-3", "@x"], "csv"))
      .toBe('"ŠE, ""A""","b\nc",\'+1,\'  =2,\'-3,\'@x\r\n');
    expect(record(["a\tb", "\t=2", "ŠE"], "tsv")).toBe('"a\tb"\t"\'\t=2"\tŠE\r\n');
  });

  const query = { sources: "all" as const, notes: [], site: "https://example.org", source: "digest", release: "t0", params: new URLSearchParams("mode=signs&q=mu+usz") };
  test("exports each hit with its own photo, including absent envelope evidence", async () => {
    const result = await search(req({ text: "mu usz" }), keys, source);
    if (!result.ok) throw new Error(result.error);
    const withEnvelope = structuredClone(release.tables);
    const photo = {
      url: "https://cdli.earth/dl/photo/P100001_e.jpg", page_url: "https://cdli.earth/artifacts/100001",
      source: "CDLI" as const, credit: "Envelope photographer", sha256: "b".repeat(64), bytes: 12, width: 10, height: 8,
    };
    withEnvelope["tablets.parquet"][0]!.envelope_photo = photo;
    for (const line of withEnvelope["lines.parquet"]) {
      if (line.tid === 0 && line.surface === "reverse") line.surface = "envelope reverse";
    }
    const sample = { ...release, tables: withEnvelope };
    const drafts = buildDraftChunks(sample);
    const names = buildNameChunks(catalogRows(sample));
    for (const bound of [false, true]) {
      const input: Source = { ...source, drafts: (c) => Promise.resolve(drafts.get(c)!) };
      if (bound) input.names = (c) => Promise.resolve(names.get(c)!);
      const file = await exportResults(result.results, await input.catalog(), input, query, "tsv", () => {});
      const [header, main, env] = (await file.text()).split("\r\n").map((line) => line.split("\t"));
      expect(env![header!.indexOf("surface")]).toBe("envelope reverse");
      expect(main![header!.indexOf("source_url")]).not.toBe(photo.url);
      expect(env![header!.indexOf("source_url")]).toBe(bound ? photo.page_url : "");
      expect(env![header!.indexOf("photo_credit")]).toBe(bound ? photo.credit : "");
    }
  });

  test("preserves repeated lines and distinguishes indexed editions from readings", async () => {
    const result = await search(req({ text: "mu usz" }), keys, source);
    if (!result.ok) throw new Error(result.error);
    const file = await exportResults(result.results, await source.catalog(), source, query, "tsv", () => {});
    const [header, ...rows] = (await file.text()).split("\r\n").filter(Boolean).map((row) => row.split("\t"));
    expect(rows).toHaveLength(6);
    expect(rows.every((r) => r.length === header!.length)).toBe(true);
    const col = (name: string) => rows.map((r) => r[header!.indexOf(name)]);
    expect(col("line_label").slice(0, 2)).toEqual(["1", "1"]);
    expect(col("surface").slice(0, 2)).toEqual(["obverse", "reverse"]);
    expect(col("line_included").slice(0, 2)).toEqual(["1", "0"]);
    expect(col("matched_signs")).toEqual(["MU UŠ", "MU UŠ", "MU UŠ", "", "", ""]);
    expect(col("source")).toEqual(["CDLI", "CDLI", "CDLI", "CDLI", "eBL", "CDLI"]);
    expect(col("passage_url")[1]).toContain("from=2&to=2");
    expect(col("passage_url")[4]).toBe("");
    await expect(exportResults(result.results, await source.catalog(), { ...source, drafts: () => Promise.resolve({}) }, query, "csv", () => {}))
      .rejects.toThrow("Missing draft");
  });

  test("edition slots count gaps while draft sign bounds stay strict", async () => {
    const cat = await source.catalog();
    const download = (tid: number, start: number, line = 0) =>
      exportResults([{ row: cat.tid.indexOf(tid), tid, hits: [{ line, start, length: 3 }] }], cat, source, query, "tsv", () => {});
    // A gap before an indexed triple shifts its position beyond the four known signs.
    expect(await (await download(3, 2)).text()).toContain("index slot including gaps\t3\t5");
    await expect(download(0, 2)).rejects.toThrow("Invalid match");
    await expect(download(3, -1)).rejects.toThrow("Invalid match");
    await expect(download(3, 0.5)).rejects.toThrow("Invalid match");
    await expect(download(3, 2, 99)).rejects.toThrow("Missing line");
  });

  test("catalogue searches export one row per text without loading any lines", async () => {
    const result = await search(req({ texts: "editions" }), keys, source);
    if (!result.ok) throw new Error(result.error);
    const file = await exportResults(result.results, await source.catalog(),
      { ...source, editedLines: () => { throw new Error("unexpected lines"); } },
      { ...query, sources: result.sources, params: new URLSearchParams("mode=signs&texts=editions") }, "tsv", () => {});
    const [header, ...rows] = (await file.text()).split("\r\n").filter(Boolean).map((row) => row.split("\t"));
    expect(rows).toHaveLength(3);
    expect(rows.every((r) => r[header!.indexOf("searched_sources")] === "text records")).toBe(true);
    expect(rows.every((r) => r.length === header!.length && r[header!.indexOf("line_id")] === "")).toBe(true);
  });
});

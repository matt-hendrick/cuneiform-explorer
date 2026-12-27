import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { beforeAll, describe, expect, test } from "vitest";
import { oraccEditions } from "../../src/lib/release/oracc";
import { editionStatus, indexedEdition } from "../../src/lib/release/edition";
import { readRelease, type Release } from "../../src/lib/release/read";
import {
  buildCatalog, buildDraftChunks, buildPairChecks, buildEditedChunks, buildFacts, buildIdShards, buildNameChunks, buildWordShards, catalogRows,
} from "../../src/lib/search/build";
import { exportResults } from "../../src/lib/search/export";
import { resultNames, search, type Source } from "../../src/lib/search/engine";
import { readCatalog, writeCatalog, type CatalogFile } from "../../src/lib/search/data";
import { SignKeys } from "../../src/lib/search/query";
import { makeRelease } from "../fixture";

let release: Release;
let source: Source;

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
});

describe("ORACC project attribution", () => {
  const pid = "P100001";
  const edition = "oracc:" + pid;
  const projects = ["dcclt", "obel"].map((project, firstLine) => ({
    tid: 5, id: pid, project, url: `https://oracc.museum.upenn.edu/${project}/${pid}/html`,
    credit: "Test credit", firstLine, lines: 1,
  }));
  function withProjects(records = projects): Release {
    const tables = structuredClone(release.tables);
    Object.assign(tables["tablets.parquet"][0]!, { edited: true, edition });
    const row = tables["edited.parquet"].find(e => e.tid === 5)!;
    Object.assign(row, { edition, lines_from: edition, cdli_id: null, cdli_url: null, ebl_ids: [], ebl_urls: [], n_lines: 2 });
    const bytes = new TextEncoder().encode(JSON.stringify(records));
    return { ...release, tables, oracc: oraccEditions(bytes, 2, tables) };
  }

  test("a BDTNS catalogue number alone does not imply a searchable edition", () => {
    const bdtns = new Map([[pid, "123456"]]);
    const draft = catalogRows({ ...release, bdtns }).find(row => row.tid === 0)!;
    expect(draft.bdtns).toBe("123456");
    expect(editionStatus(!!draft.edited, draft.unindexed)).toBe("No indexed edition in this release");
    const r = withProjects();
    const indexed = catalogRows(r).find(row => row.tid === 0)!;
    expect(editionStatus(!!indexed.edited, indexed.unindexed)).toBe("Indexed edition");
    r.tables["edited.parquet"].find(e => e.tid === 5)!.n_signs = 0;
    const empty = catalogRows(r).find(row => row.tid === 0)!;
    expect(empty.unindexed).toBe(true);
  });

  test("an edition must account for every line exactly once and credit a matching project URL", () => {
    const [one, two] = [projects[0]!, projects[1]!];
    for (const changes of [{ firstLine: 0 }, { lines: 2 }, { credit: "" }, { url: one.url }, { tid: 4 }]) {
      expect(() => withProjects([one, { ...two, ...changes }])).toThrow("oracc-v1.json");
    }
  });

  test("search, related texts and downloads keep each matched line tied to its own project", async () => {
    const r = withProjects();
    const rows = catalogRows(r);
    const names = buildNameChunks(rows);
    const cat = buildCatalog(rows, buildIdShards(rows), r.info);
    const input: Source = { ...source, names: c => Promise.resolve(names.get(c)!),
      catalog: () => Promise.resolve(readCatalog(writeCatalog(cat))) };
    const both = await search({ mode: "signs", text: "mu usz, sze gur", scope: "text", texts: "editions",
      floor: 0, facets: {}, edited: "any", facts: {} }, new SignKeys(["MU", "USZ", "SZE", "GUR"]), input);
    expect(both).toMatchObject({ ok: true, results: [] });
    const row = cat.tid.indexOf(5);
    const results = [{ row, tid: 5, hits: [0, 1].map(line => ({ line, start: 0, length: 2 })) }];
    const group = (await resultNames(results, input)).get(5)!;
    expect(group.photoReadingId).toBe(pid);
    const text = r.tables["edited.parquet"].find(e => e.tid === 5)!;
    expect(indexedEdition(text, group.oracc, 1).url).toBe(projects[1]!.url);
    const query = { sources: "editions" as const, notes: [], site: "https://example.org", source: "digest",
      release: "t0", params: new URLSearchParams("mode=signs&q=mu+usz") };
    const download = await exportResults(results, cat, input, query, "tsv", () => {});
    const [header, ...hits] = (await download.text()).trim().split("\r\n").map(line => line.split("\t"));
    for (const field of ["source_url", "edition_url", "text_url"]) {
      expect(hits.map(h => h[header!.indexOf(field)])).toEqual(projects.map(p => p.url));
    }
    expect(hits.map(h => h[header!.indexOf("source")])).toEqual(["ORACC · DCCLT", "ORACC · OBEL"]);
  });
});

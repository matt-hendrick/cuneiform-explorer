import { readFileSync, unlinkSync, writeFileSync } from "node:fs";
import { tempDir } from "../temp-dir";
import { join } from "node:path";
import { describe, expect, test } from "vitest";
import { releaseChanged } from "../../scripts/dev-release.mjs";
import { coverageCue, mixedPanel } from "../../src/lib/photo-coverage";
import { readRelease } from "../../src/lib/release/read";
import { checkInvariants } from "../../src/lib/release/invariants";
import { exampleLocation, GramPool } from "../../src/lib/release/similar";
import { encodeShard, parseShard } from "../../src/lib/release/shards";
import { buildSite } from "../../src/lib/release/model";
import { witness } from "../../src/lib/concordance";
import { readingSource } from "../../src/lib/passage-link";
import { matchedRepeats } from "../../src/lib/search/engine";
import { buildDraftChunks, catalogRows } from "../../src/lib/search/build";
import { SignKeys } from "../../src/lib/search/query";
import { schemaDifference } from "../../src/lib/release/validate";
import { legacyMeasures, makeRelease, signOnlySecond, withAdvisories, type Parts } from "../fixture";

const fresh = (edit?: (p: Parts) => void) => makeRelease(tempDir("release-"), edit);

test("long runs stay on the matching draft line and refine a surface warning once", () => {
  const line = (n: number, signs: string[]) => ({
    line: n, label: String(n), surface: "reverse", column: "0", included: false, signs, p: null,
  });
  const lines = [
    line(1, ["U", ...Array<string>(289).fill("DISZ"), "U"]),
    line(2, Array<string>(10).fill("BAD")),
    line(3, Array<string>(9).fill("BAD")),
    line(4, ["x", "X", "n(DISZ)", "?", "...", "<unk>"].flatMap((s) => Array<string>(12).fill(s))),
  ];
  const draft = { id: "P000001", lines };
  expect(matchedRepeats(draft, new Set([3, 4]))).toEqual([]);
  expect(matchedRepeats(draft, new Set([2]))).toEqual(["reverse 2 · 10 consecutive BAD"]);
  expect(matchedRepeats({ ...draft, repeatSurfaces: ["reverse"] }, new Set([1, 2])))
    .toEqual(["reverse 1 · 289 consecutive DIŠ"]);
});

test("format 12 carries surface evidence on drafts and withheld photos", async () => {
  const release = await readRelease(await fresh(withAdvisories));
  const site = buildSite(release);
  expect(site.tablets.get("P100001")!.row.advisories?.map((a) => a.status)).toEqual(["flagged", "unchecked"]);
  const drafts = buildDraftChunks(release).get(0)!;
  expect(matchedRepeats(drafts[0]!, new Set([0, 1]))).toEqual([]);
  expect(matchedRepeats(drafts[0]!, new Set([0, 2]))).toEqual(["reverse"]);
  expect(drafts[1]!.repeatSurfaces).toBeUndefined();
  const cue = site.withheld[0]!.advisories![0]!;
  expect(cue.evidence.boxes).toBe(12);
  const empty = { edges: "recorded", surfaces: [{ surface: "obverse", state: "empty", lines: 0 }] } as const;
  const coverage = { edges: empty.edges, surfaces: [...empty.surfaces] };
  expect(coverageCue(coverage, [cue])).toBeNull();
  expect(coverageCue(coverage, [{ ...cue, status: "unchecked", evidence: { unchecked: "no_detector_report" } }]))
    .toContain("returned no lines");
  cue.evidence.signs = 1;
  expect(() => { checkInvariants(release); }).toThrow(/inconsistent surface advisories/);
});

test("format 12 accepts an explained gap in cutoff precision only for a calibrated period without facts", async () => {
  const release = await readRelease(await fresh((p) => {
    withAdvisories(p);
    signOnlySecond(p);
    Object.assign(p.info.periods.ur3!, {
      sign_precision: null, sign_precision_unavailable: "No lines scored at the cutoff.", facts: null,
    });
    p.tables["facts.parquet"] = [];
  }));
  expect(buildSite(release).tablets.get("P100001")!.lines[0]!.signP).not.toBeNull();
  const period = release.info.periods.ur3!;
  for (const change of [
    { sign_precision_unavailable: undefined }, { sign_precision_unavailable: " " }, { sign_precision_unavailable: null },
    { sign_precision: { value: 0.8 } }, { facts: {} }, { facts_info: {} }, { calibration: null },
    { words: null }, { doubt: null }, { line_threshold: null }, { measured: {} },
  ]) {
    Object.assign(release.info.periods, { ur3: { ...period, ...change } });
    expect(() => { checkInvariants(release); }).toThrow(/unavailable threshold precision|missing test measure/);
  }
  release.info.periods.ur3 = period;
  release.info.periods.oa!.sign_precision_unavailable = "No cutoff.";
  expect(() => { checkInvariants(release); }).toThrow(/unavailable threshold precision/);
  delete release.info.periods.oa!.sign_precision_unavailable;
  release.tables["facts.parquet"].push({ tid: 0, line: 1, kind: "commodity", quantity: [], value: ["SZE"], start: 0, end: 1, p: 0.9 });
  expect(() => { checkInvariants(release); }).toThrow(/unavailable threshold precision/);
});

test("the original format 12 schema still loads", async () => {
  await readRelease(await fresh((p) => {
    withAdvisories(p);
    const schema = p.schema as typeof import("../../contracts/release-12.schema.json");
    Reflect.deleteProperty(schema.files["release.json"].$defs.PeriodInfo.properties, "sign_precision_unavailable");
  }));
});

test("development notices a switched folder, a same-ID rebuild and a missing manifest", () => {
  const dir = tempDir("dev-release-");
  const path = join(dir, "release.json");
  const manifest = (hash: string) => JSON.stringify({ release: "t0", files: { lines: { sha256: hash } } });
  writeFileSync(path, manifest("aaa"));
  let configured = dir;
  const switched = releaseChanged(dir, () => configured);
  expect(switched()).toBe(false);
  configured = dir + "-next";
  expect(switched()).toBe(true);

  const rebuilt = releaseChanged(dir, () => dir);
  writeFileSync(path, manifest("bbb"));
  expect(rebuilt()).toBe(true);
  writeFileSync(path, manifest("aaa"));
  expect(rebuilt()).toBe(true); // A running server stays blocked until restart.
  const missing = releaseChanged(dir, () => dir);
  unlinkSync(path);
  expect(missing()).toBe(true);
});

describe("readRelease", () => {
  test("reads a sound release and builds the site's view of it", async () => {
    const dir = await fresh();
    const site = buildSite(await readRelease(dir));
    const lines = join(dir, "lines.parquet");
    const checked = new Uint8Array(readFileSync(lines));
    writeFileSync(lines, "replacement");
    expect(site.release.files.get("lines.parquet")).toEqual(checked);
    expect([...site.tablets.keys()]).toEqual(["P100001", "P100002"]);
    expect(site.withheld.map((t) => t.id)).toEqual(["P100003"]);
    const t = site.tablets.get("P100001")!;
    expect(t.lines[0]!.tokens.map((k) => k.reading)).toEqual(["mu", "usz-sa", "ki"]);
    expect(t.lines[2]!.tokens.map((k) => k.reading)).toEqual([null, null, null]);
    expect(t.facts).toHaveLength(1);
    expect(t.lines[0]!.signDoubt).toEqual([false, false, false, true]);
    expect(t.edition?.doubtful).toBe(2);
    // The edition of P100002 shares its rarest triple, so it ranks first.
    expect(site.tablets.get("P100002")!.similar[0]!.edited.edition).toBe("P100002");
  });

  test("count first-place ties before truncating and without rounding scores", () => {
    const ids = Array.from({ length: 100 }, (_, i) => i + 1);
    const posting = (tid: number) => ({ tid, line: 0, pos: 0 });
    const shard = parseShard(encodeShard(3, "00", {
      "A B C": [2, 1].map(posting),
      "D E F": ids.filter((id) => id !== 2).map(posting),
    }), "triples");
    const lines = ids.map((tid) => ({ tid, line: 0, surface: "obverse", column: "0", label: "", n_signs: 3 }));
    const pool = new GramPool([shard], new Set(ids), lines);
    const first = { ...lines[0]!, signs: ["A", "B", "C"] };
    expect(pool.rank([first], 1)).toMatchObject([{ tid: 1, topCount: 2 }]);
    expect(pool.rank([{ ...first, signs: ["D", "E", "F"] }], 5)[0]!.topCount).toBe(99);
    const [a, b] = pool.rank([first, { ...first, signs: ["D", "E", "F"] }], 2);
    expect(a!.score.toFixed(1)).toBe(b!.score.toFixed(1));
    expect(a!.score).toBeGreaterThan(b!.score);
    expect(a!.topCount).toBe(1);
  });

  test("link omitted leaders only when one exact search can recover their identities", () => {
    const line = (tid: number) => ({ tid, line: 0, surface: "obverse", column: "0", label: "", n_signs: 3 });
    const ids = [1, 2, 3, 4];
    const long = "A".repeat(1800);
    const posts = (...texts: number[]) => texts.map((tid) => ({ tid, line: 0, pos: 0 }));
    const pool = new GramPool([parseShard(encodeShard(3, "00", {
      "A B C": posts(1, 2, 3), "D E F": posts(1, 2, 4), "G H I": posts(3, 4),
      "01,10 G I": posts(1, 2), "2(U) G I": posts(1, 2), [`${long} G I`]: posts(1, 2),
    }), "triples")], new Set(ids), ids.map(line));
    const keys = new SignKeys([..."A B C D E F G H I 01,10 2(U)".split(" "), long]);
    const search = { keys, manifest: "a".repeat(64) };
    const rank = (grams: string[], limit = 1) => pool.rank(grams.map((g) => ({ ...line(5), signs: g.split(" ") })), limit, search)[0]!;
    const url = new URL(rank(["A B C", "D E F"]).tiesPath!, "https://example.org");
    expect(url.pathname).toBe("/search/");
    expect(Object.fromEntries(url.searchParams)).toEqual({ mode: "signs", texts: "editions", scope: "text", q: "A B C, D E F", tieIndex: search.manifest });
    expect(rank(["A B C", "D E F"], 2).tiesPath).toBeUndefined();
    expect(rank(["01,10 G I"]).tiesPath).toBeUndefined();
    expect(rank(["2(U) G I"]).tiesPath).toBeDefined();
    expect(rank([`${long} G I`]).tiesPath).toBeUndefined();
    const alias = new SignKeys(["A", "B", "C"], [["A", "B"]]);
    expect(pool.rank([{ ...line(5), signs: ["A", "B", "C"] }], 1, { ...search, keys: alias })[0]!.tiesPath).toBeUndefined();
    // Equal score, but different triples. Neither posting list describes both leaders.
    const split = rank(["2(U) G I", "G H I"]);
    expect(split.topCount).toBe(4);
    expect(split.tiesPath).toBeUndefined();
  });

  test("equal lengths prefer the rarest triple, preserving line boundaries and first occurrences", () => {
    const shard = parseShard(encodeShard(3, "00", {
      "A B C": [{ tid: 1, line: 0, pos: 0 }, { tid: 2, line: 0, pos: 0 }],
      "B C D": [{ tid: 1, line: 0, pos: 1 }],
      "D E F": [{ tid: 1, line: 2, pos: 1 }, { tid: 1, line: 2, pos: 5 }, { tid: 1, line: 4, pos: 0 }],
    }), "triples");
    const line = (tid: number, n: number) => ({ tid, line: n, surface: "reverse", column: "2", label: "", n_signs: 9 });
    const pool = new GramPool([shard], new Set([1, 2, 3]), [line(1, 0), line(2, 0), line(1, 4), line(1, 2)]);
    const ranked = pool.rank([
      { ...line(10, 0), signs: ["A", "B", "C"] },
      { ...line(10, 1), signs: ["D", "E", "F", "D", "E", "F"] },
    ], 5);
    expect(ranked).toMatchObject([
      { tid: 1, shared: 2, frequency: 1, draft: { line: 1 }, start: 0, indexed: line(1, 2) },
      { tid: 2, shared: 1, frequency: 2, draft: { line: 0 }, start: 0, indexed: line(2, 0) },
    ]);
    expect(ranked[0]!.score).toBeCloseTo(Math.log(3 / 2) + Math.log(3));
    expect(exampleLocation(ranked[0]!.indexed)).toBe("reverse col. 2 unlabelled line");
    expect(exampleLocation({ surface: "reverse", column: "2", label: "0" })).toBe("reverse col. 2 line 0");
    const incomplete = new GramPool([shard], new Set([1, 2]), [line(1, 0)]);
    expect(() => incomplete.rank([ranked[0]!.draft], 1)).toThrow("Missing indexed line");
  });

  test("lead with the longest passage even when its first triple occurred earlier", () => {
    const line = (line: number) => ({ tid: 2, line, surface: "reverse", column: "0", label: "", n_signs: 8 });
    const hit = (tid: number, line: number, pos: number) => ({ tid, line, pos });
    const shard = parseShard(encodeShard(3, "00", {
      "A B C": [hit(1, 0, 2), hit(2, 0, 1), hit(2, 1, 3), hit(3, 0, 1)],
      "B C D": [hit(2, 1, 4), hit(3, 1, 2)],
      "C D E": [hit(2, 1, 5), hit(3, 1, 7)],
      "X Y Z": [hit(2, 2, 0)],
    }), "triples");
    const pool = new GramPool([shard], new Set([1, 2, 3, 4]), [line(0), line(1), line(2)]);
    expect(shard.postings("A B C", 2)).toEqual([hit(2, 0, 1), hit(2, 1, 3)]);
    const [best] = pool.rank(["X Y Z", "A B C", "Q A B C D E"].map((s, i) =>
      ({ ...line(i), signs: s.split(" ") })), 1);
    expect(best).toMatchObject({ tid: 2, shared: 4, draft: { line: 2 }, start: 1, length: 5,
      indexed: { line: 1 }, others: [{ length: 3, draft: { line: 0 } }, { length: 3, draft: { line: 1 } }] });
  });

  test("the citation names the reader without implying the model setting dates a tablet", async () => {
    const release = await readRelease(await fresh((p) => {
      signOnlySecond(p);
      p.tables["tablets.parquet"][1]!.catalogue_period = "Ur III";
    }));
    const tablet = buildSite(release).tablets.get("P100002")!;
    const source = readingSource({...witness(tablet), model: "Cuneiform Reader-1.0"});
    expect(source).toMatch(/^Automated reading by Cuneiform Reader 1\.0\. Photograph via /);
    expect(source).not.toContain("reader group");
    expect(catalogRows(release).filter((r) => r.id === tablet.row.id)).toMatchObject([
      { period: "Old Assyrian", url: "https://cdli.invalid/P100002" },
      { period: "Ur III", url: "https://cdli.invalid/P100002" },
    ]);
  });

  test("sign-only and measured readings coexist without synthetic probabilities", async () => {
    const site = buildSite(await readRelease(await fresh(signOnlySecond)));
    expect(site.tablets.get("P100001")!.lines[0]!.signP).not.toBeNull();
    expect(site.tablets.get("P100002")!.lines[0]).toMatchObject({ signP: null, signDoubt: null, p: null, points: null });
    await expect(readRelease(await fresh((p) => {
      signOnlySecond(p);
      p.tables["lines.parquet"].find((l) => l.tid === 1)!.line_p = 0.91;
    }))).rejects.toThrow(/inconsistent sign-only line/);
  });

  test("keeps raw points separate from calibrated positions", async () => {
    const first = async (edit?: (p: Parts) => void) =>
      buildSite(await readRelease(await fresh(edit))).tablets.get("P100001")!.lines[0]!;
    expect((await first()).points).toEqual([[300, 400, 500, 600], [1200, 1200, 1200, 1200]]);
    expect(await first((p) => { p.tables["lines.parquet"][0]!.position_frame = "raw"; })).toMatchObject({ frame: "raw", points: null });
  });

  test("keeps envelope evidence distinct and rejects another tablet's envelope", async () => {
    const sample = (id: string) => fresh((p) => {
      p.tables["tablets.parquet"][0]!.envelope_photo = {
        url: `https://cdli.earth/dl/photo/${id}_e.jpg`, page_url: "https://cdli.earth/artifacts/100001",
        source: "CDLI", display: "link", display_basis: "Unknown licence", credit: "Separate image", sha256: "a".repeat(64), bytes: 122, width: 22, height: 11,
      };
    });
    const release = await readRelease(await sample("P100001"));
    release.tables["lines.parquet"][0]!.surface = "envelope obverse";
    const tablet = buildSite(release).tablets.get("P100001")!;
    expect(tablet.row.envelope_photo?.credit).toBe("Separate image");
    expect(tablet.lines[0]?.points).toBeNull();
    await expect(readRelease(await sample("P100002"))).rejects.toThrow(/invalid envelope evidence/);
  });

  test("the release policy controls the exact licence of each photo independently", async () => {
    const release = await readRelease(await fresh());
    const t = release.tables["tablets.parquet"][0]!;
    t.envelope_photo = {
      url: "https://cdli.earth/dl/photo/P100001_e.jpg", page_url: "https://cdli.earth/artifacts/100001",
      source: "CDLI", display: "inline", display_basis: "Verified caption", credit: "Separate image",
      licence: "CC-BY-NC-4.0", licence_url: "https://creativecommons.org/licenses/by-nc/4.0/",
      sha256: "b".repeat(64), bytes: 122, width: 22, height: 11,
    };
    const check = () => { checkInvariants(release); };
    expect(check).toThrow(/P100001 envelope licence not in inline_licences/);
    release.info.inline_licences = ["CC-BY-NC-4.0", "CC0-1.0"];
    expect(check).not.toThrow();
    t.envelope_photo.licence = null;
    t.envelope_photo.licence_url = null;
    expect(check).toThrow(/licence not in inline_licences/);
    t.envelope_photo.display_basis = "Noncommercial viewing from CDLI. The image stays at its source.";
    expect(check).not.toThrow();
    t.envelope_photo.display = "link";
    release.info.inline_licences = [];
    expect(check).toThrow(/P100001 licence not in inline_licences/);
    for (const row of release.tables["tablets.parquet"]) row.photo_display = "link";
    expect(check).not.toThrow();
    release.info.inline_licences = ["CC0-1.0", "CC0-1.0"];
    expect(check).toThrow(/sorted, distinct/);
  });

  test.each([3, 4, 5, 6, 7, 8, 10])("reads earlier format %i", async (version) => {
    const site = buildSite(await readRelease(await fresh((p) => {
      p.schema = JSON.parse(readFileSync(join(import.meta.dirname, `../../contracts/release-${version}.schema.json`), "utf8")) as Parts["schema"];
      p.info.format = p.schema.format as typeof p.info.format;
      if (version < 9) legacyMeasures(p);
      if (version < 5) delete p.info.periods.ur3!.sign_only_reason;
      for (const row of p.tables["tablets.parquet"]) {
        if (version < 7) delete row.surface_coverage;
        if (version < 6) delete row.positions_withheld;
      }
      if (version === 3) for (const row of p.tables["lines.parquet"]) delete row.position_frame;
    })));
    expect(site.release.catalogueViews.size).toBe(0);
    const line = site.tablets.get("P100001")!.lines[0]!;
    expect(line.frame).toBe(version === 3 ? "unknown" : "photo");
    expect(line.points !== null).toBe(version !== 3);
  });

  test("reads edge candidate regions, repeated, as skipped coverage entries", async () => {
    const edge = { surface: "Candidate region in edge selection", state: "skipped", lines: 0 };
    const site = buildSite(await readRelease(await fresh((p) => {
      p.tables["tablets.parquet"][0]!.surface_coverage = { edges: "recorded", surfaces: [
        { surface: "obverse", state: "text", lines: 2 }, { surface: "reverse", state: "text", lines: 1 }, edge, edge,
      ] };
    })));
    expect(site.tablets.get("P100001")!.row.surface_coverage!.surfaces.slice(2)).toEqual([edge, edge]);
  });

  test.each<[string, (p: Parts) => void, RegExp]>([
    ["empty surface with recorded lines", (p) => {
      p.tables["tablets.parquet"][0]!.surface_coverage = {
        edges: "unknown", surfaces: [{ surface: "obverse", lines: 0, state: "empty" }],
      };
    }, /invalid surface coverage/],
    ["an edge candidate region that was read", (p) => {
      p.tables["tablets.parquet"][1]!.surface_coverage = {
        edges: "recorded", surfaces: [{ surface: "obverse", lines: 2, state: "text" }, { surface: "Candidate region in edge selection", lines: 0, state: "text" }],
      };
    }, /edge candidate region that is not skipped/],
    ["an edge candidate region with lines", (p) => {
      p.tables["tablets.parquet"][1]!.surface_coverage = {
        edges: "recorded", surfaces: [{ surface: "obverse", lines: 2, state: "text" }, { surface: "Candidate region in edge selection", lines: 3, state: "skipped" }],
      };
    }, /edge candidate region that is not skipped/],
    ["a repeated named surface", (p) => {
      p.tables["tablets.parquet"][1]!.surface_coverage = {
        edges: "recorded", surfaces: [{ surface: "obverse", lines: 2, state: "text" }, { surface: "obverse", lines: 0, state: "skipped" }],
      };
    }, /invalid surface coverage/],
    ["withheld positions with coordinates", (p) => (p.tables["tablets.parquet"][0]!.positions_withheld = "Unknown photo."), /coordinates despite withheld positions/],
    ["withheld positions with faces", (p) => (p.tables["tablets.parquet"][1]!.faces = [{ surface: "obverse", x: 0, y: 0, w: 30, h: 40 }]), /face regions despite withheld positions/],
    ["a blank positions reason", (p) => (p.tables["tablets.parquet"][1]!.positions_withheld = " "), /blank positions_withheld/],
    ["coordinates without a frame", (p) => (p.tables["lines.parquet"][0]!.position_frame = null), /position frame and coordinates disagree/],
    ["an unknown format", (p) => ((p.info as { format: string }).format = "cuneiform-explorer-release-1"), /this site reads cuneiform-explorer-release-3/],
    ["a schema that is not the contract", (p) => delete (p.schema.files as Record<string, unknown>)["facts.parquet"], /not the contract.*facts\.parquet/],
    ["a row that breaks the schema", (p) => (p.tables["tablets.parquet"][0]!.status = "maybe"), /tablets\.parquet does not match schema\.json/],
    ["a row count that disagrees", (p) => (p.info.files["words.parquet"] = { bytes: 0, sha256: "", rows: 1 }), /words\.parquet: \d+ bytes/],
    ["coverage that disagrees with the tablets", (p) => (p.info.periods.ur3!.coverage.considered = 4), /coverage ur3: 3 tablets/],
    ["a word outside its line", (p) => (p.tables["words.parquet"][0]!.signs = [9]), /spans signs outside its line/],
    ["missing display decision", (p) => { p.tables["tablets.parquet"][0]!.photo_display = null; }, /lacks a photo display decision/],
    ["missing inline attribution", (p) => { p.tables["tablets.parquet"][0]!.photo_credit = null; }, /lacks inline photo attribution/],
    ["an edition whose ? marks disagree with its lines", (p) => (p.tables["editions.parquet"][0]!.doubtful = 5), /editions: P100001 marks 5 signs, its lines 2/],
    ["a drafted tablet with words but no edition", (p) => p.tables["editions.parquet"].pop(), /editions: P100002 has none/],
    ["gram counts that disagree", (p) => (p.info.signgrams.grams["3"] = 1), /signgrams\/3: \d+ grams/],
  ])("stops on %s", async (_, edit, message) => {
    await expect(readRelease(await fresh(edit))).rejects.toThrow(message);
  });

  test("stops on a file whose bytes changed after release.json was written", async () => {
    const dir = await fresh();
    const shard = join(dir, "signgrams", "3", "00.bin");
    const bytes = readFileSync(shard);
    bytes.writeUInt8(bytes.readUInt8(bytes.length - 1) ^ 1, bytes.length - 1);
    writeFileSync(shard, bytes);
    await expect(readRelease(dir)).rejects.toThrow(/00\.bin: its SHA-256 differs/);
  });

  test("stops when release.json is missing", async () => {
    await expect(readRelease(tempDir("empty-"))).rejects.toThrow(/schema\.json is missing/);
  });
});

describe("schemaDifference", () => {
  test("ignores titles, descriptions and the withheld reasons' sentences, and names the first real difference", () => {
    expect(schemaDifference({ type: "string", title: "A" }, { type: "string", description: "B" })).toBeNull();
    expect(schemaDifference({ format: "f" }, { format: "f", withheld_reasons: { no_lines: "None read." } })).toBeNull();
    expect(schemaDifference({ p: { type: "string" } }, { p: { type: "integer" } })).toBe('/p/type: "string" against "integer"');
    expect(schemaDifference({ a: 1 }, { a: 1, b: 2 })).toBe("/b: new in the release's schema");
  });
});

test("a mixed photo warning requires an explicit review of that panel", () => {
  expect(mixedPanel("# obverse: 6 lines read\n# reverse: not read (this panel shows a different tablet)\n")).toBe("reverse");
  expect(mixedPanel("# reverse: not read (selected view shows a scale or printed matter)")).toBeUndefined();
  expect(mixedPanel()).toBeUndefined();
});

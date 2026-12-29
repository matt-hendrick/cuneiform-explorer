import { mkdirSync, mkdtempSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test } from "vitest";
import { findBrokenLinks } from "../../scripts/check-links.mjs";
import { coverageRows, evidenceRows, listOf, periodSummary, photoGuide, searchCoverage, spelled } from "../../src/lib/guide";
import { buildSite } from "../../src/lib/release/model";
import { scoredOf } from "../../src/lib/release/types";
import { readRelease } from "../../src/lib/release/read";
import { makeRelease, signOnlySecond } from "../fixture";

const SRC = join(import.meta.dirname, "../../src");

test("links survive even when the record has no searchable pair and the photo has no words", async () => {
  const release = await readRelease(await makeRelease(mkdtempSync(join(tmpdir(), "scope-")), signOnlySecond));
  expect(searchCoverage(release)).toEqual({ records: 3, withSigns: 3, withPairs: 3, drafts: 2, draftPairs: 2, draftWords: 1 });
  release.shards[2]!.clear();
  expect(searchCoverage(release)).toMatchObject({ records: 3, withSigns: 3, withPairs: 0, draftPairs: 0, draftWords: 1 });
});

function files(dir: string): string[] {
  return readdirSync(dir).flatMap((n) => (statSync(join(dir, n)).isDirectory() ? files(join(dir, n)) : [join(dir, n)]));
}

test("the guide's period summary and coverage come from release.json", async () => {
  const { info } = await readRelease(await makeRelease(mkdtempSync(join(tmpdir(), "guide-")), signOnlySecond));
  expect(periodSummary(info).map(({ key, words, calibrated, test }) => [key, words, calibrated, test ? scoredOf(test) : undefined]))
    .toEqual([["ur3", true, true, scoredOf(info.periods.ur3!.measured.test!)], ["oa", false, false, undefined]]);
  const { rows, total } = coverageRows(info);
  expect(rows.map((r) => [r.key, r.considered, r.read, r.withheld, r.edited])).toEqual([
    ["ur3", 2, 1, Object.values(info.periods.ur3!.coverage.withheld).reduce((a, b) => a + b, 0), 0],
    ["oa", 1, 1, 0, 1],
  ]);
  expect(total.considered).toBe(3);
  expect(listOf(["A", "B", "C"])).toBe("A, B and C");
  expect([spelled(10), spelled(11)]).toEqual(["ten", "11"]);
});

test("the guide points to Photo coverage and inspectable withheld photos only when the release has them", async () => {
  const site = buildSite(await readRelease(await makeRelease(mkdtempSync(join(tmpdir(), "guide-")))));
  expect(photoGuide(site)).toEqual({
    coverageExample: "P100001",
    inspectLists: [{ href: "/withheld/no-lines/", text: site.release.info.withheld_reasons.no_lines, tablets: 1 }],
  });
  // A tablet with a surface that returned nothing is preferred to one whose surfaces all returned text.
  const [first, second] = [site.tablets.get("P100001")!.row, site.tablets.get("P100002")!.row];
  second.surface_coverage = first.surface_coverage ?? null;
  first.surface_coverage = { edges: "recorded", surfaces: [{ surface: "obverse", state: "text", lines: 2 }] };
  expect(photoGuide(site).coverageExample).toBe("P100002");
  for (const t of site.tablets.values()) t.row.surface_coverage = null;
  site.withheld.find((t) => t.id === "P100003")!.photo_url = null;
  expect(photoGuide(site)).toEqual({ coverageExample: null, inspectLists: [] });
});

test("evidence is keyed by period code: absent periods drop out, unknown or moved codes stop the build", async () => {
  const { info } = await readRelease(await makeRelease(mkdtempSync(join(tmpdir(), "guide-")), signOnlySecond));
  info.periods.oa!.period = "Old Assyrian (renamed)";
  expect(evidenceRows(info, [{ code: "oa" }, { code: "ach" }])).toEqual([{ code: "oa", period: "Old Assyrian (renamed)" }]);
  expect(() => evidenceRows(info, [{ code: "oass" }])).toThrow(/unknown period codes: oass/);
  info.periods.oa!.period = "Achaemenid";
  expect(() => evidenceRows(info, [{ code: "oa" }])).toThrow(/period oa is "Achaemenid", which the guide's evidence keys as ach/);
});

test("the link check follows fragments to other pages", () => {
  const dist = mkdtempSync(join(tmpdir(), "dist-"));
  mkdirSync(join(dist, "guide"));
  writeFileSync(join(dist, "guide/index.html"), '<h2 id="sign-only"></h2>');
  writeFileSync(join(dist, "index.html"), '<a href="/guide/#sign-only"></a><a href="/guide/#gone"></a>');
  expect(findBrokenLinks(dist)).toEqual(["/: /guide/#gone"]);
});

test("the benchmark viewer checks script files but ignores markup inside JavaScript strings", () => {
  const dist = mkdtempSync(join(tmpdir(), "report-"));
  writeFileSync(join(dist, "results.html"), `<script>const tag = '<a href="' + source[0] + '">';</script>
    <script src="/missing.js"></script><a href="/missing/">Example</a>`);
  expect(findBrokenLinks(dist)).toEqual(["/results.html: /missing.js", "/results.html: /missing/"]);
});

test("the guide pages hold no placeholder text", () => {
  const pages = [...files(join(SRC, "pages/guide")), join(SRC, "pages/release/notes.astro")];
  expect(pages.filter((f) => /\bTBD\b/.test(readFileSync(f, "utf8")))).toEqual([]);
});

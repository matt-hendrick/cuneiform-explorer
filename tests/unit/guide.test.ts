import { mkdirSync, mkdtempSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test } from "vitest";
import { findBrokenLinks } from "../../scripts/check-links.mjs";
import { findPlaceholders } from "../../scripts/check-tbd.mjs";
import { coverageRows, GUIDE_PAGES, listOf, periodSummary } from "../../src/lib/guide";
import { readRelease } from "../../src/lib/release/read";
import { makeRelease, signOnlySecond } from "../fixture";

const SRC = join(import.meta.dirname, "../../src");

function files(dir: string): string[] {
  return readdirSync(dir).flatMap((n) => (statSync(join(dir, n)).isDirectory() ? files(join(dir, n)) : [join(dir, n)]));
}

test("the guide's period summary and coverage come from release.json", async () => {
  const { info } = await readRelease(await makeRelease(mkdtempSync(join(tmpdir(), "guide-")), signOnlySecond));
  expect(periodSummary(info).map(({ key, words, calibrated, editions, test }) => [key, words, calibrated, editions, test?.tablets]))
    .toEqual([["ur3", true, true, true, info.periods.ur3!.measured.test!.tablets], ["oa", false, false, false, undefined]]);
  const { rows, total } = coverageRows(info);
  expect(rows.map((r) => [r.key, r.considered, r.read, r.withheld])).toEqual([
    ["ur3", 2, 1, Object.values(info.periods.ur3!.coverage.withheld).reduce((a, b) => a + b, 0)],
    ["oa", 1, 1, 0],
  ]);
  expect(total.considered).toBe(3);
  expect(listOf(["A", "B", "C"])).toBe("A, B and C");
});

test("every guide page and nav item is a page of the site", () => {
  const pages = new Set(files(join(SRC, "pages")).map((f) => f.slice(join(SRC, "pages").length).replaceAll("\\", "/")));
  const header = readFileSync(join(SRC, "components/SiteHeader.astro"), "utf8");
  const hrefs = [...GUIDE_PAGES.map((p) => p.href), ...[...header.matchAll(/href: "([^"]+)"/g)].map((m) => m[1]!)];
  expect(hrefs).toContain("/guide/");
  for (const href of hrefs) expect([`${href}index.astro`, `${href.slice(0, -1)}.astro`].some((p) => pages.has(p)), href).toBe(true);
});

test("the link check follows fragments to other pages, and the placeholder check lists every TBD", () => {
  const dist = mkdtempSync(join(tmpdir(), "dist-"));
  mkdirSync(join(dist, "guide"));
  writeFileSync(join(dist, "guide/index.html"), '<h2 id="sign-only"></h2><p><mark class="tbd" data-tbd>[TBD: <em>rights</em> page]</mark></p>');
  writeFileSync(join(dist, "index.html"), '<a href="/guide/#sign-only"></a><a href="/guide/#gone"></a><mark data-tbd>[TBD]</mark>');
  expect(findBrokenLinks(dist)).toEqual(["/: /guide/#gone"]);
  expect(findPlaceholders(dist)).toEqual([["/guide/", "[TBD: rights page]"], ["/", "[TBD]"]]);
});

// The TBD tally: a placeholder added or filled changes this count, so each change is deliberate. `npm run check:tbd`
// on a build lists them (two render once per sign-only period) and fails while any remain.
test("the guide's placeholders are counted", () => {
  const tbd = files(SRC).filter((f) => f.endsWith(".astro")).flatMap((f) => readFileSync(f, "utf8").match(/<Tbd[\s>/]/g) ?? []);
  expect(tbd).toHaveLength(57);
});

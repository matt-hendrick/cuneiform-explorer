// @vitest-environment happy-dom
import { expect, test } from "vitest";
import { resultPage } from "../../src/client/search-history";
import { fillForm } from "../../src/client/search-scope";
import { lineKey, occurrenceKey } from "../../src/lib/occurrence";
import { resolvePassage } from "../../src/lib/passage-link";
import { passageIdentity } from "../../src/lib/release/passage";
import { CHOOSE, PAIR, carryPair, choicePassage, keepPair, pairEligibility, pairPath, parseChoice, readPair, staleChoice, writePair } from "../../src/lib/search/pair";

test("restored result pages keep filters and comparison when a page is stale or malformed", () => {
  const before = location.href;
  try {
    const base = "?q=GAR+U&texts=editions&tieIndex=abc&pair=x&pair=y";
    for (const page of ["3", "NaN", "-1", "1.5", "2&page=1", ""]) {
      history.replaceState(null, "", base + "&page=" + page + "#results");
      expect(resultPage(51, 50)).toBeNull();
      expect(location.search + location.hash).toBe(base + "#results");
    }
    history.replaceState(null, "", base + "&page=2");
    expect(resultPage(51, 50)).toBe(1);
    expect(resultPage(50, 50)).toBeNull();
    expect(resultPage(0, 50)).toBe(0);
  } finally {
    history.replaceState(null, "", before);
  }
});

const file = (sha256: string) => ({ bytes: 1, rows: 1, sha256 });
const identity = passageIdentity({ release: "Ur III v0.1 #2", files: { "tablets.parquet": file("a"), "lines.parquet": file("b"), "words.parquet": file("c") } });
const key = (tablet: string, line: number, start: number, id = identity) =>
  occurrenceKey(id, tablet, lineKey(["MU", "USZ"]), { line, start, length: 1 });
const search = new URLSearchParams({ mode: "signs", q: "mu" });
const problem = (params: URLSearchParams) => {
  const pair = readPair(params);
  return pair.state === "invalid" ? pair.problem : pair.state;
};

test("a first choice survives the URL with its tablet, line, span and release identity", () => {
  const a = key("BM.130101", 0, 1);
  const url = new URL(`https://x.invalid/search/?${writePair(search, a)}`);
  const pair = readPair(url.searchParams);
  expect(pair).toEqual({ state: "chosen", first: { key: a, tablet: "BM.130101", line: 0, ...identity } });
  expect(url.searchParams.get("q")).toBe("mu");
  expect(readPair(writePair(search, CHOOSE))).toEqual({ state: "choosing" });
  expect(readPair(search)).toEqual({ state: "off" });
});

test("cancel and replace leave one choice; repeated or malformed choices are reported", () => {
  const replaced = writePair(writePair(search, key("P1", 2, 0)), key("P2", 3, 1));
  expect(replaced.getAll(PAIR)).toEqual([key("P2", 3, 1)]);
  expect(readPair(writePair(replaced, CHOOSE))).toEqual({ state: "choosing" });
  expect(writePair(replaced, null).toString()).toBe(search.toString());
  const repeated = new URLSearchParams(replaced);
  repeated.append(PAIR, key("P1", 2, 0));
  expect(problem(repeated)).toMatch(/more than one/);
  for (const bad of ["", "P1", key("P1", 2, 0).replace(identity.source, "abc")]) {
    expect(problem(new URLSearchParams({ [PAIR]: bad }))).toMatch(/malformed/);
  }
});

test("the choice is carried to other result pages and Back, and is not a form setting", () => {
  const current = writePair(search, key("P1", 2, 0));
  current.append(PAIR, "kept as written");
  const page2 = keepPair(current, new URLSearchParams({ mode: "signs", q: "mu", page: "2" }));
  expect(page2.getAll(PAIR)).toEqual(current.getAll(PAIR));
  document.body.innerHTML = '<form><input name="q"><input type="radio" name="mode" value="signs"></form>';
  // Back to an earlier page of the same comparison shows the latest choice; a page from before it stays off.
  const page1 = writePair(search, CHOOSE);
  expect(carryPair(page1, page2.getAll(PAIR))?.getAll(PAIR)).toEqual(page2.getAll(PAIR));
  expect(carryPair(page1, [])?.has(PAIR)).toBe(false);
  expect(carryPair(search, page2.getAll(PAIR))).toBeUndefined();
  expect(carryPair(page2, page2.getAll(PAIR))).toBeUndefined();
  expect(fillForm(document.querySelector("form")!, writePair(search, key("P1", 2, 0)), "current")).toEqual([]);
});

test("a tie search pauses after an index change and keeps the query for explicit reuse", () => {
  document.body.innerHTML = '<form><input name="q" /></form>';
  const form = document.querySelector("form")!;
  const params = new URLSearchParams({ q: "A B C", tieIndex: "original" });
  expect(fillForm(form, params, "original")).toEqual([]);
  form.reset();
  expect(fillForm(form, params, "changed")[0]).toContain("release has changed");
  expect(form.querySelector("input")!.value).toBe("A B C");
  params.append("tieIndex", "original");
  expect(fillForm(form, params, "original")).toHaveLength(1);
  params.delete("tieIndex");
  expect(fillForm(form, params, "changed")).toEqual([]);
});

test("the comparison link cites both exact occurrences in this release", () => {
  const a = parseChoice(key("P1", 2, 0))!;
  const b = parseChoice(key("BM.130101", 5, 1))!;
  const params = new URL(pairPath(a, b), "https://x.invalid").searchParams;
  expect([params.get("a"), params.get("start-a"), params.get("b"), params.get("start-b")]).toEqual(["P1", "2", "BM.130101", "5"]);
  const passageB = new URLSearchParams(params.get("passage-b")!);
  expect(passageB.toString()).toBe(choicePassage(b).toString());
  expect(passageB.get("hit")).toBe(b.key);
  expect(resolvePassage(passageB, identity, [{ line: 4 }, { line: 5 }])).toEqual({ start: 1, end: 1 });
});

test("only photo readings with a photo are candidates; choices from other data are stale", () => {
  expect([pairEligibility(true, true), pairEligibility(true, false), pairEligibility(false, false)]).toEqual(["eligible", "no-photo", "ineligible"]);
  const a = parseChoice(key("P1", 2, 0))!;
  expect(staleChoice(a, identity)).toBeUndefined();
  expect(staleChoice(a, { ...identity, release: "v2" })).toBe("A cites release Ur III v0.1 #2. This site serves v2.");
  expect(staleChoice(a, { ...identity, source: "f".repeat(64) })).toMatch(/source data that differ/);
});

// @vitest-environment happy-dom
import { expect, test } from "vitest";
import { draftPreview, draftSummary, previewGroups, signsView } from "../../src/client/search-occurrence";

const hit = (line: number, start: number) => ({ line, start, length: 2 });
const row = { line: 1, label: "2", column: "0", surface: "obverse", included: true, p: null };

test("two quantities on the same line leave room for the next line without dropping either position", () => {
  const hits = [hit(0, 0), hit(1, 0), hit(1, 3), hit(2, 0), hit(3, 0)];
  const preview = previewGroups(hits, true);
  expect(previewGroups(hits, false)).toEqual(hits.slice(0, 3).map((h) => [h]));
  expect(preview).toEqual([[hit(0, 0)], [hit(1, 0), hit(1, 3)], [hit(2, 0)]]);
  const signs = ["5(DISZ)", "SILA3", "SZE", "5(DISZ)", "SILA3"];
  const view = signsView({ ...row, signs }, preview[1]!);
  expect([...view.querySelectorAll(".hit")].map((s) => s.textContent)).toEqual(["5(DIŠ)", "SILA3", "5(DIŠ)", "SILA3"]);
  expect(view.querySelector(".sign:not(.hit)")?.textContent).toBe("ŠE");
  document.body.innerHTML = '<div data-export data-release="demo" data-source="test"></div>';
  const item = draftPreview("P100001", { ...row, signs, doubtful: [2, 3] }, preview[1]!, "ineligible");
  expect(item.querySelectorAll(".hit [aria-hidden]")).toHaveLength(1);
  expect(item.querySelectorAll(".sign")[3]!.querySelector("[aria-hidden]")?.textContent).toBe("?");
  const labels = [...item.querySelectorAll("a")].map((a) => a.ariaLabel);
  expect(labels[0]).not.toContain("uncertain");
  expect(labels[1]).toContain("uncertain reading");
  document.body.replaceChildren();
});

test("the summary distinguishes repeated matches from line count and requires known threshold evidence", () => {
  const hits = [hit(1, 0), hit(1, 1)];
  const low = { ...row, signs: ["U", "U", "U"], p: [0.1, 0.2, 0.3], included: false };
  const lines = new Map([["0:1", low]]);
  expect(draftSummary(0, hits, lines)).toBe("All 2 matches on 1 line · all on low-confidence lines");
  expect(draftSummary(0, hits, new Map([["0:1", { ...low, p: null }]]))).toBe("All 2 matches on 1 line");
  expect(draftSummary(0, [...hits, hit(2, 0)], lines)).toBe("All 3 matches on 2 lines");
  lines.set("0:2", { ...low, line: 2, included: true });
  expect(draftSummary(0, [hit(1, 0), hit(2, 0)], lines)).toBe("All 2 matches");
});

test("overlapping repeats preview three exact positions in bounded context without changing all matches", () => {
  const hits = Array.from({ length: 172 }, (_, i) => hit(1, i));
  const preview = previewGroups(hits, true);
  expect(preview).toEqual([[hit(1, 0), hit(1, 1), hit(1, 2)]]);
  const view = signsView({ ...row, signs: Array<string>(173).fill("U") }, preview[0]!);
  expect(view.querySelectorAll(".sign.hit")).toHaveLength(4);
  expect(view.querySelectorAll(".sign")).toHaveLength(7);
  expect(view.textContent).toMatch(/…$/);
  expect(hits).toHaveLength(172);
});

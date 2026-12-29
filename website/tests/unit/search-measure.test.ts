// @vitest-environment happy-dom
import { expect, test } from "vitest";
import { relatedMeasure } from "../../src/client/search-measure";
import { KIND } from "../../src/lib/search/data";
import type { Request } from "../../src/lib/search/engine";
import { SignKeys } from "../../src/lib/search/query";

const keys = new SignKeys(["DISZ", "MIN", "ILIMMU", "SILA3", "1(DISZ)", "2(DISZ)", "5(DISZ)", "9(DISZ)"]);
const request: Request = {
  text: "1(diš) sila₃", mode: "signs", texts: "all", facets: {}, scope: "line", floor: 0, edited: "any", facts: {},
};
const form = document.createElement("form");
form.innerHTML = '<input name="mode" value="words"><select name="period">' +
  '<option data-sign-only>Signs</option><option data-record-only>Texts</option></select>';
const cat = { kind: [KIND.drafted, KIND.cdli] };
function offer(overrides: Partial<Request> = {}, rows: number[] = [], names = keys) {
  const results = rows.map(row => ({ row, tid: row, hits: [] }));
  return relatedMeasure({ ...request, ...overrides }, names, results, cat, form);
}

test("edition-only hits offer distinct searches while keeping the original query and compatible filters", () => {
  history.replaceState(null, "", "/search/?mode=signs&q=1(DISZ)+SILA3&scope=text&period=Ur+III&floor=0.5&edited=edited&page=3&tieIndex=x");
  const original = location.href;
  const note = offer({ facets: { period: "Ur III" }, floor: 0.5, edited: "edited", scope: "text" }, [1])!;
  expect(note.textContent).toContain("No photo readings matched");
  const links = Array.from(note.querySelectorAll("a"), a => Object.fromEntries(new URL(a.href).searchParams));
  const filters = { period: "Ur III", floor: "0.5", edited: "edited" };
  expect(links).toEqual([
    { ...filters, scope: "text", mode: "signs", q: "DISZ SILA3" },
    { ...filters, mode: "words", q: "1(disz) sila3" },
  ]);
  expect(location.href).toBe(original);
});

test("only suggest distinct supported searches for the same written count", () => {
  history.replaceState(null, "", "/search/?mode=signs&texts=drafts&q=2(DISZ)+SILA3");
  const shape = offer({ texts: "drafts", text: "2(DISZ) SILA3", facets: {period: "Signs"} })!;
  expect(shape.querySelectorAll("a")).toHaveLength(1);
  expect(shape.querySelector("a")?.href).toContain("texts=drafts&q=MIN+SILA3");
  expect(offer({text: "5(DISZ) SILA3"})?.querySelector("a")?.textContent).toBe("Words · 5(diš) sila₃");
  expect(offer({text: "9(DISZ) SILA3"})?.querySelector("a")?.textContent).toContain("ILIMMU");
  expect(offer({}, [], new SignKeys(["SILA3", "1(DISZ)"]))?.querySelectorAll("a")).toHaveLength(1);
});

test("leave successful photo searches, other scopes and uncertain readings alone", () => {
  expect(offer({}, [0, 1])).toBeNull();
  expect(offer({ texts: "editions" })).toBeNull();
  expect(offer({ facets: {period: "Texts"} })).toBeNull();
  expect(offer({ mode: "words" })).toBeNull();
  for (const text of ["N(DISZ) SILA3", "1(U) SILA3", "1(DISZ) GIN2", "1(DISZ) DUN3@G", "1(DISZ) SILA3 *", "1(DISZ) SILA3, MU USZ", "01(DISZ) SILA3", "1/2(DISZ) SILA3"]) {
    expect(offer({ text })).toBeNull();
  }
});

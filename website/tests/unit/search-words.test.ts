// @vitest-environment happy-dom
import { expect, test } from "vitest";
import { searchData, urlParams } from "../../src/client/search-history";
import { readingHint, wordFilters } from "../../src/client/search-words";
import type { Request } from "../../src/lib/search/engine";

function setup() {
  const form = document.createElement("form");
  form.innerHTML = '<input id="q" name="q" value="udu niga"><input type="radio" name="mode" value="words">' +
    '<select name="texts"><option>all</option><option>editions</option><option>drafts</option></select>' +
    '<select name="period"><option>Ur III</option><option data-record-only>Texts</option><option data-sign-only>Signs</option></select>';
  const restore = wordFilters(form);
  const mode = form.querySelector<HTMLInputElement>("[name=mode]")!;
  const source = form.querySelector<HTMLSelectElement>("[name=texts]")!;
  const toggle = () => { mode.checked = !mode.checked; mode.dispatchEvent(new Event("input", {bubbles:true})); };
  return { form, mode, source, restore, toggle };
}

test("Words fixes the source to photos, keeps period, then restores the Signs source", () => {
  const { form, source, toggle } = setup();
  source.value = "editions";
  toggle();
  expect(source.disabled).toBe(true);
  expect(source.value).toBe("drafts");
  expect(searchData(form).get("texts")).toBe("drafts");
  expect(urlParams(form).get("period")).toBe("Ur III");
  expect(form.querySelectorAll("option:disabled")).toHaveLength(2);
  toggle();
  expect(source.disabled).toBe(false);
  expect(source.value).toBe("editions");
  expect(form.querySelectorAll("option:disabled")).toHaveLength(0);
});

test("a conflicting saved link still reaches the existing explicit correction", () => {
  const { form, mode, source, restore } = setup();
  mode.checked = true;
  source.value = "editions";
  restore();
  expect(urlParams(form).get("texts")).toBe("editions");
  source.value = "drafts";
  expect(urlParams(form).get("texts")).toBe("drafts");
  form.reset();
  expect(source.disabled).toBe(false);
});

test("suggest a word search only for a compatible source and plausible readings", () => {
  const { form } = setup();
  history.replaceState(null, "", "/search/?mode=signs&q=udu+niga&texts=drafts&period=Ur+III&page=3");
  const req: Request = { text:"udu niga", mode:"signs", facets:{period:"Ur III"}, facts:{}, floor:0, scope:"line", edited:"any", texts:"drafts" };
  const link = readingHint(req,form)!;
  expect(link.textContent).toBe("Search udu niga as words");
  expect(Object.fromEntries(new URL(link.href).searchParams)).toEqual({mode:"words",q:"udu niga",texts:"drafts",period:"Ur III"});
  expect(readingHint({...req,texts:"editions"},form)).toBeNull();
  expect(readingHint({...req,facets:{period:"Texts"}},form)).toBeNull();
  for (const text of ["UDU NIGA","udu *","udu, niga","1(disz) sila3","P001234","udu"]) {
    expect(readingHint({...req,text},form)).toBeNull();
  }
});

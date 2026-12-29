import type { Request } from "../lib/search/engine";
import { normaliseReading } from "../lib/search/query";
import { h } from "./result-header";

/** A blank query browses the catalogue. An actual word search needs photo readings. */
export function wordFilters(form: HTMLFormElement) {
  const source = form.querySelector<HTMLSelectElement>("select[name=texts]")!;
  const mode = form.querySelector<HTMLInputElement>('input[name=mode][value=words]');
  const input = form.querySelector<HTMLInputElement>("#q")!;
  const periods = form.querySelectorAll<HTMLOptionElement>("option[data-record-only], option[data-sign-only]");
  let prior: string | undefined;
  function sync(restoring = false) {
    const words = !!mode?.checked && !!input.value.trim();
    if (words && prior === undefined) {
      prior = source.value;
      // Keep an incompatible bookmark intact for the explicit recovery action.
      if (!restoring || prior !== "editions") source.value = "drafts";
    } else if (!words && prior !== undefined) {
      source.value = prior;
      prior = undefined;
    }
    source.disabled = words;
    // Selected periods must still reach scopeConflict, even if incompatible.
    for (const option of periods) option.disabled = words && !option.selected;
  }
  form.addEventListener("reset", () => {
    prior = undefined;
    source.disabled = false;
    for (const option of periods) option.disabled = false;
  });
  form.addEventListener("input", () => { sync(); });
  form.addEventListener("change", () => { sync(); });
  return () => { sync(true); };
}

export function selectedPeriod(form: HTMLFormElement, req: Request) {
  return Array.from(form.querySelectorAll<HTMLOptionElement>("select[name=period] option"))
    .find(o => o.value === req.facets.period);
}

export function wordLink(query: string, label: string) {
  const current = new URLSearchParams(location.search);
  current.set("mode", "words");
  current.set("q", query);
  for (const field of ["scope", "page", "tieIndex"]) current.delete(field);
  return h("a", { href: "/search/?" + current.toString(), className: "wrap-anywhere" }, label);
}

export function readingHint(req: Request, form: HTMLFormElement) {
  if (req.texts === "editions" || !form.querySelector('input[name=mode][value=words]')) return null;
  const text = req.text.trim();
  if (!/\s/.test(text) || text !== text.toLowerCase()) return null;
  if (!normaliseReading(text).split(/\s+/).every(w => /^[a-z]+\d*(?:-[a-z]+\d*)*$/.test(w))) return null;
  const period = selectedPeriod(form, req);
  if (period?.hasAttribute("data-record-only") || period?.hasAttribute("data-sign-only")) return null;
  return wordLink(text, "Search " + text + " as words");
}

import type { Outcome, Request } from "../lib/search/engine";
import { normaliseReading, type SignKeys } from "../lib/search/query";
import { h } from "./result-header";

/** A blank query browses the catalogue. An actual word search needs photo readings. */
export function wordFilters(form: HTMLFormElement) {
  const source = form.querySelector<HTMLSelectElement>("select[name=texts]")!;
  const mode = form.querySelector<HTMLInputElement>('input[name=mode][value=words]');
  const input = form.querySelector<HTMLInputElement>("#q")!;
  const periods = form.querySelectorAll<HTMLOptionElement>("option[data-record-only], option[data-sign-only]");
  for (const option of periods) {
    if (option.hasAttribute("data-record-only")) option.label = option.value + " (text records only)";
  }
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
    for (const option of periods) {
      const unavailable = source.value === "drafts" && option.hasAttribute("data-record-only");
      option.disabled = !option.selected && (words || unavailable);
    }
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

/** The search can switch to photos for isolated signs even with both sources selected. */
export function photoGap(form: HTMLFormElement, req: Request, keys: SignKeys, out: Outcome) {
  const period = req.facets.period;
  if (!period || !selectedPeriod(form, req)?.hasAttribute("data-record-only")) return;
  const single = req.mode === "signs" && keys.resolve(req.text);
  if (!single && (!out.ok || out.sources !== "drafts")) return;
  const message = `No photo readings are catalogued as ${period}.`;
  const pair = single ? " To search editions, enter at least two adjacent signs."
    : req.mode === "signs" && req.text.includes("*") ? " In editions, each sign needs an adjacent sign name." : "";
  const filters = req.edited === "unedited" ? " Set Edition coverage to Any." : "";
  const source = req.texts === "drafts" ? " Choose Text records only under Match source." : "";
  return message + source + filters + pair;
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

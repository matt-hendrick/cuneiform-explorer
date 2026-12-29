import { counted } from "../lib/format";
import { cdliNumber, type SignKeys } from "../lib/search/query";
import { catalogueLink } from "../lib/search/catalogue-link";
import { signName } from "../lib/translit";
import { KIND, type Catalog } from "../lib/search/data";
import type { Matches, Request } from "../lib/search/engine";
import { PAIR } from "../lib/search/pair";

/** Each period's highest sign confidence in its photo readings, from the period options. */
function ceilingsOf(form: HTMLFormElement): ReadonlyMap<string, number> {
  return new Map(Array.from(form.querySelectorAll<HTMLOptionElement>("option[data-ceiling]"),
    (o) => [o.value, Number(o.dataset.ceiling)] as const));
}

function signOnlyOf(form: HTMLFormElement): ReadonlySet<string> {
  return new Set(Array.from(form.querySelectorAll<HTMLOptionElement>("option[data-sign-only]"), (o) => o.value));
}

export function syncFilters(form: HTMLFormElement, req: Request) {
  const { mode, texts } = req;
  form.querySelector<HTMLElement>("[data-filter-summary]")!.textContent = filterLabels(req, signOnlyOf(form)).join(" · ");
  form.querySelector<HTMLElement>("[data-floor-controls]")!.hidden = mode === "ids" || texts === "editions";
  form.querySelector<HTMLElement>("[data-floor-label]")!.textContent =
    mode === "words" ? "Minimum confidence per sign in the word" : "Minimum confidence per named sign";
  form.querySelector<HTMLElement>("[data-floor-help]")!.textContent = mode === "words"
    ? "Only photo readings have word matches. A minimum above zero excludes uncalibrated signs."
    : "Applies to photo readings only. Wildcards and text records are exempt.";
}

export function wordScope(req: Request, signOnly: ReadonlySet<string>) {
  if (req.mode !== "words" || !req.text.trim() || req.texts === "editions" || req.facets.period || !signOnly.size) return;
  return "Photo readings with words, not " + [...signOnly].join(", ") + " (signs only)";
}

function sourceLabel(req: Request, words: boolean, signOnly: ReadonlySet<string>) {
  // A word search across periods cannot match photo readings without words: name them, never skip them silently.
  const limited = wordScope(req, signOnly);
  if (limited) return limited;
  if (words || req.texts === "drafts" || (req.texts === "all" && req.edited === "unedited")) return "Photo readings only";
  return req.texts === "editions" ? "Text records only" : "Photo readings and text records";
}

function queryLabel(req: Request) {
  const by = { ids: "Catalogue ID", signs: "Signs", words: "Words" }[req.mode];
  return req.text.trim() ? by + " “" + req.text.trim() + "”" : "Catalogue";
}

export function describe(req: Request, signOnly: ReadonlySet<string> = new Set()) {
  return [queryLabel(req), ...filterLabels(req, signOnly)].join(" · ");
}

export function hasMinimum(req: Request) {
  return req.floor > 0 && req.mode !== "ids" && !!req.text.trim() && req.texts !== "editions";
}

function filterLabels(req: Request, signOnly: ReadonlySet<string>) {
  const words = req.mode === "words" && !!req.text.trim() && req.texts !== "editions";
  const filters = [sourceLabel(req, words, signOnly)];
  if (req.edited !== "any") filters.push(req.edited === "edited" ? "Linked to a text record in the index" : "No linked text record in the index");
  if (req.mode === "signs" && req.scope === "text") filters.push("Across lines");
  if (hasMinimum(req)) {
    filters.push(`${Math.round(req.floor * 100)}% minimum on ${words ? "word signs" : "named photo signs"}`);
  }
  for (const [key, value] of Object.entries({ ...req.facets, ...req.facts })) {
    if (value) filters.push(key + " " + value);
  }
  return filters;
}

function factConflict(req: Request, signOnly: ReadonlySet<string>, recordOnly: ReadonlySet<string>) {
  const period = req.facets.period;
  if (period && (signOnly.has(period) || recordOnly.has(period)) && Object.values(req.facts).some(Boolean)) {
    return {
      message: "Year, month and commodity filters do not cover " + period + " in this release.",
      action: "Search without fact filters", field: "facts", value: "",
    };
  }
  return undefined;
}

export function scopeConflict(req: Request, signOnly: ReadonlySet<string>, recordOnly: ReadonlySet<string> = new Set()) {
  const period = req.facets.period;
  if (req.mode === "words" && req.text.trim()) {
    if (period && (recordOnly.has(period) || signOnly.has(period))) {
      const message = recordOnly.has(period)
        ? period + " covers text records only. To search these records, choose Signs, include text records and enter two or more sign names."
        : period + " photo readings have signs only. Choose Signs, enter two or more sign names and set the minimum confidence to 0%.";
      return req.texts === "editions"
        ? { message, action: "Search words in photo readings across all periods", field: "texts", value: "drafts", clearPeriod: true }
        : { message, action: "Search words across all periods", field: "period", value: "" };
    }
    if (req.texts === "editions") return {
      message: "Source text records have no word index. Search their signs or look up words in photo readings.",
      action: "Search words in photo readings", field: "texts", value: "drafts",
    };
  }
  const conflict = factConflict(req, signOnly, recordOnly);
  if (conflict) return conflict;
  if (req.texts !== "editions") return undefined;
  if (req.edited === "unedited") return {
    message: "The selected source contains only text records. You cannot exclude text records here.",
    action: "Include text records", field: "edited", value: "any",
  };
  return undefined;
}

export function searchScope(form: HTMLFormElement, status: HTMLElement, pager: HTMLElement, state: () => string) {
  const applied = document.querySelector<HTMLElement>("[data-applied]")!;
  const filters = form.querySelector<HTMLDetailsElement>("[data-filters]")!;
  const summary = form.querySelector<HTMLElement>("[data-filter-summary]")!;
  const scope = document.createElement("span");
  const pending = document.querySelector<HTMLElement>("[data-pending]")!;
  const fix = document.querySelector<HTMLButtonElement>("[data-fix-scope]")!;
  const signOnly = signOnlyOf(form);
  const ceilings = ceilingsOf(form);
  const recordOnly = new Set(Array.from(form.querySelectorAll<HTMLOptionElement>("option[data-record-only]"), (o) => o.value));
  let sameScope = false;
  let jumped = false;
  let hasResults = false;
  let submitted: string | undefined;
  const update = () => {
    const changed = submitted !== undefined && submitted !== state();
    const repeated = !changed && !filters.open && scope.textContent === " · " + summary.textContent;
    applied.hidden = sameScope && !changed && !jumped;
    summary.classList.toggle("sr-only", repeated && jumped);
    scope.classList.toggle("sr-only", repeated && !jumped);
    pending.hidden = !changed || (!hasResults && !!fix.onclick);
    // Paging would otherwise submit the unsent edits on a later result page.
    pager.hidden = !pending.hidden;
    fix.hidden = changed || !fix.onclick;
  };
  form.addEventListener("input", update);
  form.addEventListener("change", update);
  filters.addEventListener("toggle", update);
  // After a jump the form can be offscreen. Keep the scope with these results.
  status.addEventListener("focus", () => { jumped = true; update(); });
  return {
    signOnly,
    ceilings,
    forDownload(req: Request, matches: Matches) {
      const note = wordScope(req, signOnly);
      return note ? { ...matches, notes: [...matches.notes, note] } : matches;
    },
    restore: pending.querySelector("button")!,
    clear() {
      sameScope = false;
      jumped = document.activeElement === status;
      hasResults = false;
      submitted = undefined;
      fix.onclick = null;
      applied.textContent = "";
      update();
    },
    results(req: Request, { sources, results, excludedByFloor }: Matches, cat: Catalog) {
      scope.textContent = " · " + filterLabels({ ...req, texts: sources }, signOnly).join(" · ");
      applied.replaceChildren(queryLabel(req), scope);
      hasResults = results.length > 0;
      sameScope = sources === req.texts && hasResults && req.mode !== "words"
        && req.texts === "all" && filterLabels(req, signOnly).length === 1;
      update();
      const n = results.length;
      if ((!n || excludedByFloor) && hasMinimum(req)) {
        fix.textContent = "Search without the confidence minimum";
        fix.onclick = () => {
          const floor = form.querySelector<HTMLInputElement>("#floor")!;
          floor.value = "0";
          floor.dispatchEvent(new Event("input", { bubbles: true }));
          form.requestSubmit();
        };
        update();
      }
      if (!n) status.textContent = hasMinimum(req) ? "No match with the current confidence minimum" : "No match";
      else if (sources === "drafts") status.textContent = counted(n, "photo reading");
      else if (sources === "editions") status.textContent = counted(n, "text record");
      else {
        const read = results.filter((r) => cat.kind[r.row] === KIND.drafted).length;
        const photos = counted(read, "photo reading");
        const editions = counted(n - read, "text record");
        status.textContent = read === 0 ? editions : read === n ? photos : `${counted(n, "text")}: ${photos}, ${editions}`;
      }
    },
    apply(req: Request) {
      if (isEmpty(req)) {
        status.textContent = "";
        return false;
      }
      submitted = state();
      const problem = scopeConflict(req, signOnly, recordOnly);
      if (!problem) {
        applied.textContent = describe(req, signOnly);
        return true;
      }
      status.textContent = problem.message;
      fix.textContent = problem.action;
      fix.hidden = false;
      fix.onclick = () => {
        if ("clearPeriod" in problem && problem.clearPeriod) form.querySelector<HTMLSelectElement>("select[name=period]")!.value = "";
        const fields = problem.field === "facts" ? Object.keys(req.facts) : [problem.field];
        for (const field of fields) form.querySelector<HTMLSelectElement>(`select[name=${field}]`)!.value = problem.value;
        form.requestSubmit();
      };
      return false;
    },
  };
}

function tieProblems(params: URLSearchParams, manifest: string): string[] {
  const values = params.getAll("tieIndex");
  if (!values.length) return [];
  if (values.length !== 1 || !values[0]) return ["The tied-text link has an invalid release reference."];
  return values[0] === manifest ? [] : ["The release has changed. This search may no longer return the texts that tied."];
}

// Catalogue options come from this release. An absent select (e.g. year) is also unavailable.
export function fillForm(form: HTMLFormElement, params: URLSearchParams, manifest: string): string[] {
  const problems = tieProblems(params, manifest);
  for (const key of new Set(params.keys())) {
    // The page and the comparison are not form settings.
    if (["page", PAIR, "tieIndex"].includes(key)) continue;
    const values = params.getAll(key);
    const value = values[0]!;
    const field = form.elements.namedItem(key);
    if (values.length > 1) {
      problems.push(`Repeated ${key}: ${values.join(", ")}`);
      continue;
    }
    if (field instanceof HTMLSelectElement || field instanceof HTMLInputElement || field instanceof RadioNodeList) {
      const initial = field.value;
      field.value = value;
      if (field.value === value || (key === "floor" && value.trim() && Number(field.value) === Number(value))) continue;
      field.value = initial;
    }
    problems.push(key === "mode" && value === "words"
      ? "This release has no word index. Check the sign names or enter a catalogue ID before searching."
      : `Unavailable ${key}: ${value}`);
  }
  return problems;
}

function isEmpty(req: Request): boolean {
  return req.text.trim() === "" && !Object.keys(req.facets).length && !Object.keys(req.facts).length &&
    req.texts === "all" && req.edited === "any";
}

// The collection menu can have hundreds of entries. Keep the native select,
// loading its labels and counts only when the filters or the URL need them.
export function collectionMenu(form: HTMLFormElement, status: HTMLElement, restore: () => void,
  load: () => Promise<{ v: string; n: number }[]>) {
  const filters = form.querySelector<HTMLDetailsElement>("[data-filters]")!;
  const collection = form.querySelector<HTMLSelectElement>("select[name=collection]")!;
  const retry = form.querySelector<HTMLButtonElement>("[data-retry-collections]")!;
  let loadingCollections = false;
  let linkedCollection = false;
  // A saved selection must be checked before running the query. A later
  // history navigation can supersede that request while the list loads.
  async function loadCollections() {
    if (!collection.disabled || loadingCollections) return;
    loadingCollections = true;
    const retrying = !retry.hidden;
    retry.hidden = true;
    const option = collection.options[0]!;
    option.text = "Loading collections…";
    try {
      const rows = await load();
      collection.append(...rows.map(({ v, n }) => new Option(`${v} (${n.toLocaleString("en-US")})`, v)));
      option.text = "Any";
      collection.disabled = false;
    } catch {
      option.text = "Collections unavailable";
      retry.textContent = linkedCollection ? "Retry linked search" : "Retry collections";
      retry.hidden = false;
      if (linkedCollection) {
        form.inert = false;
        filters.open = true;
        status.textContent = "Search paused. Retry the linked collection or clear the form.";
      }
      return;
    } finally {
      loadingCollections = false;
    }
    if (linkedCollection) restore();
    else if (retrying) collection.focus();
  }
  filters.open = window.matchMedia("(min-width: 64rem)").matches;
  filters.addEventListener("toggle", () => {
    if (filters.open && retry.hidden) void loadCollections();
  });
  retry.onclick = () => {
    if (linkedCollection) restore();
    else void loadCollections();
  };
  return (params?: URLSearchParams) => {
    linkedCollection = collection.disabled && !!params?.get("collection");
    form.inert = linkedCollection;
    retry.textContent = "Retry collections";
    if (linkedCollection) {
      status.textContent = "Checking the linked collection…";
      void loadCollections();
    }
    return linkedCollection;
  };
}

// These lookups run independently of the sequence search and its filters.
export function photoLookup(req: Request, keys: SignKeys) {
  if (req.mode !== "signs") return;
  const sign = keys.resolve(req.text);
  if (sign) return {
    href: "/concordance/?sign=" + encodeURIComponent(sign),
    label: `Find ${signName(sign)} in the sign concordance`,
    scope: "The concordance searches all photo readings. It excludes edited texts and ignores search filters.",
  };
  const link = catalogueLink(req.text);
  const number = link?.id ?? cdliNumber(req.text);
  if (number) return {
    href: "/search/?mode=ids&q=" + encodeURIComponent(link ? req.text.trim() : number),
    label: "Search Catalogue ID for " + number,
    scope: "Check photo readings, text records and withheld tablets without filters.",
  };
  const gap = /^([^,\s*]+)\s+\*(?:\s+\*)?\s+([^,\s*]+)$/.exec(req.text.trim());
  if (!gap) return;
  const first = keys.resolve(gap[1]!);
  const last = keys.resolve(gap[2]!);
  if (!first || !last) return;
  return {
    href: "/between/?" + new URLSearchParams({ first, last }).toString(),
    label: `Search photo readings for ${signName(first)} and ${signName(last)} with zero to two signs between them`,
    scope: "Sequence search needs two adjacent sign names. This broader lookup searches all photo readings on one line, without filters or edited texts.",
  };
}

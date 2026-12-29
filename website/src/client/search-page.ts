// The search page island: reads the form (and the URL, so a search can be linked), runs the search over the files
// the build wrote (src/lib/search/engine.ts), and shows a page of results at a time.
import { getJson, querySource } from "./search-source";
import { collectionMenu, fillForm, hasMinimum, photoLookup, searchScope, syncFilters } from "./search-scope";
import { bindJump, onHistory, rememberResult, restoreResult, resultPage, readForm, signLookup, submitQuery, urlParams } from "./search-history";
import { pageSource, shared } from "./search-chunks";
import { draftPreview, draftSummary, previewGroups } from "./search-occurrence";
import { projectAt, projectName } from "../lib/release/edition";
import { h, resultHeader } from "./result-header";
import { pairEligibility } from "../lib/search/pair";
import { lineReference } from "../lib/passage-link";
import { signName } from "../lib/translit";
import type { Matches, Request, Result, Source } from "../lib/search/engine";
import { photoGap, readingHint, wordFilters } from "./search-words";
import { relatedMeasure } from "./search-measure";
import { suggestSigns } from "../lib/search/suggestion";
import { SignKeys, type QueryError } from "../lib/search/query";
import { HIT_PREVIEW, KIND, SECOND_HIT, type Catalog, type DraftLine } from "../lib/search/data";
import { lookupWithheld, showWithheld } from "./search-withheld";
import { isEnvelope } from "../lib/envelope";
import { resultSurface } from "./search-photo";

const PAGE = 50;
const FIRST = 10;

const signNames = shared(() => getJson<string[]>("/data/search/signs.json"));
const signKeys = shared(() => signNames().then((n) => new SignKeys(n)));

const HELP: Record<string, [string, string]> = {
  signs: ["Sign names", "* matches one indexed sign position, including an unknown count in a photo reading. Use the sign names in this release. Check numbers against the full line. A comma requires both sequences. Use š or sz, ₂ or 2."],
  words: ["Words", "udu niga, kišib₃ or kiszib3. Consecutive words on one line. Word search covers only photo readings where the Reader identified word boundaries."],
  ids: ["Catalogue ID", ""],
};

function appendPhotoStrips(item: HTMLElement, id: string, result: Result, drafts: Map<string, DraftLine>, lookup: string) {
  if (!result.hits.length) return;
  const summary = draftSummary(result.tid, result.hits, drafts);
  const panel = h("details", { className: "mt-1 text-sm" },
    h("summary", { className: "cursor-pointer text-link" }, summary));
  const content = h("div", { className: "mt-2 border-l-2 border-rule pl-3" });
  panel.dataset.stripTablet = id;
  panel.append(content);
  panel.ontoggle = async () => {
    if (!panel.open) return;
    panel.ontoggle = null;
    content.textContent = "Checking line positions…";
    try {
      const { showStrips } = await import("./search-strips");
      if (!panel.isConnected) return;
      await showStrips(content, lookup, id, result, drafts, await signKeys());
      if (panel.isConnected && panel.open) restoreResult(item);
    } catch (error) {
      item.dataset.expand = "";
      content.textContent = `Photo details unavailable: ${(error as Error).message}`;
    }
  };
  item.append(panel);
}

// A preview can hide further hits on this tablet, in a later batch or on another page.
function hasTwoDraftHits(results: Result[], cat: Catalog): boolean {
  let count = 0;
  for (const result of results) {
    if (cat.kind[result.row] === KIND.drafted) count += result.hits.length;
    if (count > 2) return false;
  }
  return count === 2;
}

// Comparison controls load after the results, outside the page's first download.
function showPair(list: HTMLElement) {
  const { release, source } = document.querySelector<HTMLElement>("[data-export]")!.dataset;
  import("./search-pair").then((m) => m.renderPair(list, { release: release!, source: source! })).catch((error: unknown) => {
    const bar = document.querySelector<HTMLElement>("[data-pair]")!;
    bar.hidden = false;
    bar.querySelector("[data-pair-note]")!.textContent = `Comparison unavailable: ${(error as Error).message}`;
  });
}

async function appendResults(shown: Result[], cat: Catalog, list: HTMLElement, source: Source, signal: AbortSignal): Promise<void> {
  const { hitLines, resultNames } = await import("../lib/search/engine");
  if (signal.aborted) return;
  const [lines, names] = await Promise.all([
    hitLines(shown.map((r) => cat.kind[r.row] === KIND.drafted ? r : { ...r, hits: r.hits.slice(0, HIT_PREVIEW) }), cat, source),
    resultNames(shown, source),
  ]);
  if (signal.aborted) return;
  list.append(
    ...shown.map((r) => {
      const drafted = cat.kind[r.row] === KIND.drafted;
      const n = names.get(r.tid)!;
      const id = n.id;
      const surface = drafted ? resultSurface(r.hits.map(hit => lines.drafts.get(`${r.tid}:${hit.line}`)?.surface)) : undefined;
      const head = resultHeader(r, n, cat, drafted, surface);
      const hits = h("ul", { className: "mt-1 space-y-0.5" });
      for (const group of previewGroups(r.hits, drafted)) {
        const hit = group[0]!;
        const key = `${r.tid}:${hit.line}`;
        const d = lines.drafts.get(key);
        const e = lines.edited.get(key);
        if (d) {
          hits.append(draftPreview(id, d, group, pairEligibility(drafted, isEnvelope(d.surface) ? !!n.envelope : !!n.photo)));
        } else if (e) {
          const project = projectAt(n.oracc, hit.line);
          const link = project && n.oracc!.length > 1 ? [h("a", { href: project.url }, projectName(project.project)), " · "] : [];
          hits.append(h("li", { className: "mono text-xs text-muted" }, ...link, `${lineReference({ surface: e[0], column: e[1], label: e[2] })}, positions ${hit.start + 1}–${hit.start + hit.length}${hit.second ? SECOND_HIT : ""}`));
        }
      }
      if (!drafted && r.hits.length > HIT_PREVIEW) hits.append(h("li", { className: "text-xs text-muted" }, `${r.hits.length - HIT_PREVIEW} more`));
      const item = h("li", { className: "border-b border-rule py-2" }, head, hits);
      if (drafted) {
        const repeats = lines.repeats.get(r.tid);
        if (repeats) hits.before(h("p", { className: "text-xs text-muted" }, `Check the repeated reading against the photo (${repeats.join(", ")}).`));
        // Distinct objects need distinct evidence. Never fold an envelope into a tablet preview.
        if (!surface) item.dataset.expand = "";
        appendPhotoStrips(item, id, r, lines.drafts, list.dataset.lookup!);
      }
      return item;
    }),
  );
  restoreResult(list);
  showPair(list);
}

function renderPager(nav: HTMLElement, total: number, page: number, go: (p: number) => void): void {
  const pages = Math.ceil(total / PAGE);
  nav.replaceChildren();
  if (pages <= 1) return;
  const btn = (label: string, p: number) => {
    const b = h("button", { type: "button", className: "border border-muted px-2 py-0.5 disabled:opacity-40", disabled: p < 0 || p >= pages }, label);
    b.addEventListener("click", () => { go(p); });
    return b;
  };
  nav.append(btn("Previous", page - 1), h("span", { className: "text-sm" }, `Page ${page + 1} of ${pages}`), btn("Next", page + 1));
}

function offerDownload(panel: HTMLDetailsElement, matches: Matches, cat: Catalog, params: URLSearchParams, source: Source, signal: AbortSignal) {
  const { results, sources, notes } = matches;
  if (!results.length) return;
  const buttons = panel.querySelectorAll<HTMLButtonElement>("[data-format]");
  const progress = panel.querySelector<HTMLElement>("[data-progress]")!;
  const total = results.reduce((n, r) => n + Math.max(1, r.hits.length), 0);
  const label = `${total.toLocaleString("en-US")} ${total === 1 ? "row" : "rows"}`;
  panel.querySelector("[data-total]")!.textContent = label;
  panel.hidden = false;
  progress.textContent = "";
  for (const button of buttons) {
    button.disabled = false;
    button.onclick = async () => {
      buttons.forEach((b) => b.disabled = true);
      progress.textContent = "Preparing download…";
      try {
        const { exportResults } = await import("../lib/search/export");
        if (signal.aborted) return;
        const format = button.dataset.format === "csv" ? "csv" : "tsv";
        const { release, source: digest, site } = panel.dataset;
        const query = { params, sources, notes, release: release!, source: digest!, site: site! };
        const file = await exportResults(results, cat, source, query, format, (done) => {
          if (signal.aborted) throw new Error("Search changed");
          progress.textContent = `${done.toLocaleString("en-US")} of ${label}`;
        });
        if (signal.aborted) return;
        const href = URL.createObjectURL(file);
        h("a", { href, download: `explorer-${query.release}.${format}` }).click();
        setTimeout(() => { URL.revokeObjectURL(href); }, 30000);
        progress.textContent = `Prepared ${label}.`;
      } catch (error) {
        if (!signal.aborted) progress.textContent = `Export failed: ${(error as Error).message}`;
      } finally {
        if (!signal.aborted) buttons.forEach((b) => b.disabled = false);
      }
    };
  }
}

function coverageHelp() {
  return h("li", {}, h("a", { href: "/guide/#search-coverage" }, "Check sign spellings and search coverage"));
}

function showQueryError(form: HTMLFormElement, req: Request, keys: SignKeys, failure: QueryError, status: HTMLElement, notes: HTMLElement) {
  const lookup = photoLookup(req, keys);
  if (!lookup) {
    status.textContent = failure.error;
    if (failure.unknownSign) {
      const wordsLink = readingHint(req, form);
      if (wordsLink) notes.append(h("li", {}, wordsLink));
      const suggestion = suggestSigns(req.text, keys);
      if (suggestion) {
        const sequence = suggestion.includes(" ");
        const href = sequence ? signLookup(suggestion, new URLSearchParams(location.search))
          : "/concordance/?sign=" + encodeURIComponent(suggestion);
        const label = sequence ? "Search signs " : "Compare photos of ";
        notes.append(h("li", {}, h("a", { href, className: "wrap-anywhere" }, label + signName(suggestion))));
        return;
      }
      if (wordsLink) return;
      if (/\d+\(/.test(req.text)) {
        notes.append(h("li", {}, "Count spellings vary. Check the sign list, then verify the whole number and unit in context. ",
          h("a", { href: "/guide/#numerals" }, "How to check a number")));
        return;
      }
      const words = req.texts !== "editions" && document.querySelector('input[name="mode"][value="words"]');
      notes.append(h("li", {}, words
        ? "Separate sign names with spaces. For readings like ᵈšul-gi, try Words in photo readings."
        : "Separate sign names with spaces, e.g. MU UŠ SA."));
      notes.append(coverageHelp());
    }
    return;
  }
  status.replaceChildren(h("a", { href: lookup.href }, lookup.label));
  notes.append(h("li", {}, lookup.scope));
}

function showRecovery(req: Request, count: number, notes: HTMLElement, related: HTMLElement | null): number {
  const page = resultPage(count, PAGE);
  if (page === null && count) notes.append(h("li", {}, "That page is unavailable. Showing the first page."));
  if (related) notes.append(related);
  else if (!count && req.mode === "signs" && req.text.trim() && !hasMinimum(req)) {
    notes.append(coverageHelp());
  }
  return page ?? 0;
}

export function initSearch(): void {
  const form = document.querySelector<HTMLFormElement>("#search-form")!;
  const status = document.querySelector<HTMLElement>("[data-status]")!;
  const loading = document.querySelector<HTMLElement>("[data-loading]")!;
  const jump = document.querySelector<HTMLButtonElement>("[data-jump]")!;
  const finishJump = bindJump(jump, status);
  const list = document.querySelector<HTMLElement>("[data-results]")!;
  rememberResult(list);
  const notes = document.querySelector<HTMLElement>("[data-notes]")!;
  const downloads = document.querySelector<HTMLDetailsElement>("[data-export]")!;
  const pager = document.querySelector<HTMLElement>("[data-pager]")!;
  const floorOut = document.querySelector<HTMLOutputElement>("[data-floor-out]")!;
  const q = form.querySelector<HTMLInputElement>("#q")!;

  const compare = form.querySelector<HTMLAnchorElement>("[data-compare]")!;
  const syncCompare = () => {
    const mode = (form.elements.namedItem("mode") as RadioNodeList).value;
    const term = mode === "signs" ? q.value.trim() : "";
    compare.href = term && !/[\s,*]/.test(term) ? `/concordance/?sign=${encodeURIComponent(term)}` : "/concordance/";
  };
  q.addEventListener("input", syncCompare);
  const syncMode = () => {
    syncCompare();
    const mode = (form.elements.namedItem("mode") as RadioNodeList).value;
    const [label, help] = HELP[mode]!;
    form.querySelector("[data-q-label]")!.textContent = label;
    form.querySelector("[data-q-help]")!.textContent = mode === "ids" ? form.dataset.idHelp! : help;
    form.querySelector<HTMLElement>("[data-sign-options]")!.hidden = mode !== "signs";
    q.classList.toggle("mono", mode !== "words");
    if (mode === "signs") q.setAttribute("list", "sign-names");
    else q.removeAttribute("list");
  };
  const syncFloor = () => (floorOut.value = `${Math.round(Number((form.elements.namedItem("floor") as HTMLInputElement).value) * 100)}%`);

  const apply = form.querySelector<HTMLButtonElement>("[data-apply-filters]")!;
  const buttons = form.querySelectorAll<HTMLButtonElement>("button[type=submit]");
  const pause = (paused: boolean) => { buttons.forEach((button) => { button.disabled = paused; }); };
  const warning = form.querySelector<HTMLElement>("[data-link-problems]")!;
  const recover = form.querySelector<HTMLButtonElement>("[data-recover]")!;
  const recoverLabel = recover.textContent;
  let active: AbortController | undefined;
  const appendRest = async (rest: Result[], cat: Catalog, chunks: Source, signal: AbortSignal) => {
    if (!rest.length) return;
    loading.textContent = `Loading the remaining ${rest.length} on this page…`;
    try {
      await appendResults(rest, cat, list, chunks, signal);
      if (!signal.aborted) loading.textContent = "Page loaded.";
    } catch (e) {
      if (!signal.aborted) loading.textContent = `Only the first ${FIRST} results on this page loaded: ${(e as Error).message}`;
    }
  };
  const restoreSource = wordFilters(form);
  const updateFilters = () => { syncFilters(form, readForm(form)); };
  form.addEventListener("input", updateFilters);
  form.addEventListener("change", updateFilters);
  const scope = searchScope(form, status, pager, () => urlParams(form).toString());
  const clearResults = () => {
    scope.clear();
    active?.abort();
    downloads.hidden = true;
    jump.hidden = true;
    [list, notes, pager, loading].forEach((e) => { e.replaceChildren(); });
    showPair(list);
  };
  const go = async (push: boolean, page = 0, fromPager = false) => {
    if (apply.disabled) return;
    const req = readForm(form);
    syncFilters(form, req);
    const query = submitQuery(form, push, page, fromPager);
    clearResults();
    active = new AbortController();
    const { signal } = active;
    const source = querySource(signal, downloads.dataset.manifest!, downloads.dataset.alt);
    if (!scope.apply(req)) return;
    jump.hidden = false;
    status.textContent = "Searching";
    if (fromPager) status.focus();
    try {
      const [cat, k, { search }] = await Promise.all([source.catalog(), signKeys(), import("../lib/search/engine")]);
      if (signal.aborted) return;
      const [out, notices] = await Promise.all([search(req, k, source, scope.signOnly, scope.ceilings), lookupWithheld(req, downloads.dataset.manifest!)]);
      if (signal.aborted) return;
      const gap = photoGap(form, req, k, out);
      if (gap) { status.textContent = gap; return; }
      notes.replaceChildren(...(out.ok ? out.notes : []).map((n) => h("li", {}, n)));
      if (!out.ok) { showQueryError(form, req, k, out, status, notes); return; }
      const related = relatedMeasure(req, k, out.results, cat, form);
      const currentPage = showRecovery(req, out.results.length, notes, related);
      // Keep the supporting lines together when the query can match across lines.
      list.toggleAttribute("data-compact", req.scope === "line");
      list.toggleAttribute("data-two-hits", hasTwoDraftHits(out.results, cat));
      scope.results(req, out, cat);
      showWithheld(notices, status, notes, out.results.length);
      const shown = out.results.slice(currentPage * PAGE, (currentPage + 1) * PAGE);
      const chunks = pageSource(source);
      await appendResults(shown.slice(0, FIRST), cat, list, chunks, signal);
      if (signal.aborted) return;
      finishJump();
      offerDownload(downloads, scope.forDownload(req, out), cat, query, source, signal);
      renderPager(pager, out.results.length, currentPage, (p) => void go(true, p, true));
      await appendRest(shown.slice(FIRST), cat, chunks, signal);
    } catch (e) {
      if (signal.aborted) return;
      status.textContent = `Search failed: ${(e as Error).message}`;
    }
  };

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    void go(true);
    if (e.submitter === apply && status.textContent) status.focus();
  });
  const clearWarning = () => {
    pause(false);
    warning.hidden = true;
  };
  recover.onclick = () => {
    clearWarning();
    void go(true);
  };
  const waitingForCollection = collectionMenu(form, status, restore,
    () => getJson("/data/search/collections.json", AbortSignal.timeout(15000)));
  let restoring = false;
  form.addEventListener("reset", () => {
    if (restoring) return;
    pending = undefined;
    waitingForCollection();
    clearWarning();
    active?.abort();
    setTimeout(() => {
      syncMode();
      syncFloor();
      void go(true);
    });
  });
  form.querySelectorAll("input[name='mode']").forEach((r) => { r.addEventListener("change", syncMode); });
  form.querySelector("#floor")!.addEventListener("input", syncFloor);
  q.addEventListener("focus", () => {
    const dl = document.querySelector("#sign-names")!;
    if (dl.childElementCount) return;
    void signNames().then((all) => {
      if (!dl.childElementCount) dl.append(...all.map((n) => h("option", { value: signName(n) })));
    }).catch((error: unknown) => {
      // Suggestions are optional. A submitted search reports its own failure in the result status.
      console.warn("Sign suggestions unavailable", error);
    });
  });
  // The search form is usable before the module arrives. Keep an unfinished
  // query across startup (including collection loading), never on navigation.
  const mode = form.querySelector<HTMLInputElement>("input[name=mode]:checked")!;
  let pending = q.value !== q.defaultValue || !mode.defaultChecked ? { text: q.value, mode } : undefined;
  function restore() {
    const params = new URLSearchParams(location.search);
    if (waitingForCollection(params)) {
      clearResults();
      pause(true);
      warning.hidden = true;
      return;
    }
    restoring = true;
    form.reset();
    restoring = false;
    const problems = fillForm(form, params, downloads.dataset.manifest!);
    const edited = pending && (!pending.mode.checked || (pending.text && pending.text !== q.value));
    if (pending) {
      if (pending.text) q.value = pending.text;
      pending.mode.checked = true;
      pending = undefined;
    }
    restoreSource();
    syncMode();
    syncFloor();
    if (problems.length) {
      updateFilters();
      clearResults();
      status.textContent = "Search paused. Check the settings in the form.";
      warning.querySelector("ul")!.replaceChildren(...problems.map((p) => h("li", {}, p)));
      recover.textContent = params.has("tieIndex") ? "Search this release instead" : recoverLabel;
      warning.hidden = false;
      pause(true);
      return;
    }
    clearWarning();
    if (edited) {
      updateFilters();
      status.textContent = "";
      return;
    }
    void go(false);
  }
  scope.restore.onclick = restore;
  onHistory(() => { pending = undefined; restore(); });
  restore();
}

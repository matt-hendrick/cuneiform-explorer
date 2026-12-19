// The search page island: reads the form (and the URL, so a search can be linked), runs the search over the files
// the build wrote (src/lib/search/engine.ts), and shows a page of results at a time.
import { assetPath } from "./asset-path";
import { fillForm, searchScope, syncFilters } from "./search-scope";
import { bindJump, onHistory, rememberResult, restoreResult } from "./search-history";
import { pageSource, shared } from "./search-chunks";
import { sha256Hex } from "./load-photo";
import { pairSlot, searchOccurrence, signsView } from "./search-occurrence";
import { keepPair, pairEligibility } from "../lib/search/pair";
import { lineReference, signReference } from "../lib/passage-link";
import { signName } from "../lib/translit";
import type { Hit, Request, Result, Source } from "../lib/search/engine";
import { SignKeys } from "../lib/search/query";
import { FACETS, HIT_PREVIEW, KIND, readCatalog, type Catalog, type CatalogFile, type CheckShard, type DraftLine } from "../lib/search/data";
import { isEnvelope } from "../lib/envelope";

const PAGE = 50;
const FIRST = 10;
const FACT_KINDS = ["year", "month", "commodity"];

async function getJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  const res = await fetch(assetPath(path), { signal: signal ?? null });
  if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
  return (await res.json()) as T;
}

// The catalog and sign keys are shared across queries. Only cancel query-specific fetches.
const getCatalog = shared(() => getJson<CatalogFile>("/data/search/catalog.json").then(readCatalog));
function querySource(signal: AbortSignal, manifest: string): Source {
  const pairs = new Map<string, Promise<string>>();
  return {
    async shard(n, hh) {
      const path = `/data/signgrams/${n}/${hh}.bin`;
      const [res, { parseShard }] = await Promise.all([fetch(assetPath(path), { signal }), import("../lib/release/shards")]);
      if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
      const bytes = await res.arrayBuffer();
      if (n === 2) pairs.set(hh, sha256Hex(bytes));
      return parseShard(new Uint8Array(bytes), path);
    },
    async checks(hh) {
      const [file, digest] = await Promise.all([
        getJson<CheckShard>(`/data/search/checks/${hh}.json`, signal),
        pairs.get(hh)!,
      ]);
      if (file.manifest !== manifest || file.pairs !== digest) throw new Error("Pair index differs from this release. Reload the page.");
      return file.checks;
    },
    drafts: (c) => getJson(`/data/search/drafts/${c}.json`, signal),
    editedLines: (c) => getJson(`/data/search/edited-lines/${c}.json`, signal),
    words: (s) => getJson(`/data/search/words/${s}.json`, signal),
    catalog: getCatalog,
    facts: () => getJson("/data/search/facts.json", signal),
    names: (c) => getJson(`/data/search/names/${c}.json`, signal),
    ids: (s) => getJson(`/data/search/ids/${s}.json`, signal),
  };
}

const signNames = shared(() => getJson<string[]>("/data/search/signs.json"));
const signKeys = shared(() => signNames().then((n) => new SignKeys(n)));

const HELP: Record<string, [string, string]> = {
  signs: ["Sign names", "* one visible sign, never a gap; a comma starts another sequence; š or sz, ₂ or 2."],
  words: ["Words", "udu niga, kišib₃ or kiszib3. Consecutive words on one line. Word search covers only photo readings with word splits."],
  ids: ["Catalogue ID", "P-number, museum number or eBL number: P105641, CBS 11188, BM.130101."],
};

function h<K extends keyof HTMLElementTagNameMap>(tag: K, props: Partial<HTMLElementTagNameMap[K]> = {}, ...kids: (Node | string)[]) {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...kids);
  return e;
}

/** The form's non-default fields, for the URL. */
const DEFAULTS: Record<string, string> = { floor: "0", texts: "all", edited: "any", scope: "line" };
function urlParams(form: HTMLFormElement, page: number): URLSearchParams {
  const params = new URLSearchParams();
  for (const [k, v] of new FormData(form)) {
    if (typeof v === "string" && v !== "" && DEFAULTS[k] !== v) params.set(k, v);
  }
  if (page) params.set("page", String(page + 1));
  return params;
}

function summary(results: Result[], cat: Catalog): string {
  const n = results.length;
  if (n === 0) return "No match";
  const read = results.filter((r) => cat.kind[r.row] === KIND.drafted).length;
  const f = (x: number) => x.toLocaleString("en-US");
  return `${f(n)} ${n === 1 ? "text" : "texts"}: ${f(read)} read here, ${f(n - read)} text records`;
}

function readForm(form: HTMLFormElement): Request {
  const d = new FormData(form);
  const s = (k: string) => {
    const v = d.get(k);
    return typeof v === "string" ? v : "";
  };
  const pick = (names: readonly string[]) =>
    Object.fromEntries(names.flatMap((n) => (s(n) ? [[n, s(n)]] : []))) as Record<string, string>;
  return {
    mode: s("mode") as Request["mode"],
    text: s("q"),
    scope: s("scope") === "text" ? "text" : "line",
    floor: Number(s("floor") || 0),
    facets: pick(FACETS),
    texts: s("texts") as Request["texts"],
    edited: s("edited") as Request["edited"],
    facts: pick(FACT_KINDS),
  };
}

function appendPhotoStrips(item: HTMLElement, id: string, result: Result, drafts: Map<string, DraftLine>, lookup: string) {
  if (!result.hits.length) return;
  const summary = result.hits.length > HIT_PREVIEW ? `All ${result.hits.length} matches and photo strips` : "Photo strips";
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
      await showStrips(content, lookup, id, result, drafts);
      if (panel.isConnected && panel.open) restoreResult(item);
    } catch (error) {
      content.textContent = `Photo strips unavailable: ${(error as Error).message}`;
    }
  };
  item.append(panel);
}

// A matched line of a photo reading, with its comparison slot when it is a candidate.
function draftHit(id: string, d: DraftLine, hit: Hit, eligible: ReturnType<typeof pairEligibility>) {
  const href = searchOccurrence(id, d.signs, hit);
  const label = lineReference(d);
  const reference = `${label}, ${signReference({ start: hit.start, end: hit.start + hit.length })}`;
  const view = signsView(d, hit);
  const note = d.included ? "" : "Below line threshold";
  if (note) view.append(h("strong", { className: "ml-1 self-center text-xs text-muted" }, note));
  return h("li", { className: "flex items-start gap-3" },
    h("a", { href, ariaLabel: note ? `${reference}, ${note}` : reference, className: "mono inline-block min-h-6 w-20 shrink-0 text-xs leading-6" }, label),
    eligible === "ineligible" ? view : h("div", { className: "min-w-0" }, view, pairSlot(href, `${id} ${reference}`, eligible === "eligible")));
}

function resultLabel(designation: string | null, museum: string | null, refs?: string[]): string {
  if (!refs) return designation ?? museum ?? "";
  return [designation, `eBL cross-reference ${refs.join(", ")}`, museum && `Museum number ${museum}`].filter(Boolean).join(" · ");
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
      const href = drafted ? `/tablets/${id}/` : n.url!;
      const where = drafted ? "read here" : cat.kind[r.row] === KIND.cdli ? "CDLI text record" : "eBL text record";
      const period = cat.facets.period[cat.period[r.row]!] ?? "Period unknown";
      const facets = [cat.facets.provenience[cat.provenience[r.row]!], cat.facets.genre[cat.genre[r.row]!]];
      const head = h("p", { className: "flex flex-wrap items-baseline gap-x-3" },
        h("a", { href, className: "mono" }, id),
        h("span", {}, resultLabel(n.designation, n.museum, r.eblRefs)),
        h("span", { className: "text-sm text-muted" }, [where, period, ...facets].filter(Boolean).join(", ")),
        ...(drafted && n.url ? [h("a", { href: n.url, className: "text-xs" }, "text record")] : []));
      const hits = h("ul", { className: "mt-1 space-y-0.5" });
      for (const hit of r.hits.slice(0, HIT_PREVIEW)) {
        const key = `${r.tid}:${hit.line}`;
        const d = lines.drafts.get(key);
        const e = lines.edited.get(key);
        if (d) {
          hits.append(draftHit(id, d, hit, pairEligibility(drafted, isEnvelope(d.surface) ? !!n.envelope : !!n.photo)));
        } else if (e) {
          hits.append(h("li", { className: "mono text-xs text-muted" }, `${lineReference({ surface: e[0], column: e[1], label: e[2] })}, index slot ${hit.start + 1}`));
        }
      }
      if (!drafted && r.hits.length > HIT_PREVIEW) hits.append(h("li", { className: "text-xs text-muted" }, `${r.hits.length - HIT_PREVIEW} more`));
      const item = h("li", { className: "border-b border-rule py-2" }, head, hits);
      if (drafted) appendPhotoStrips(item, id, r, lines.drafts, list.dataset.lookup!);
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
    b.addEventListener("click", () => go(p));
    return b;
  };
  nav.append(btn("Previous", page - 1), h("span", { className: "text-sm" }, `Page ${page + 1} of ${pages}`), btn("Next", page + 1));
}

function offerDownload(panel: HTMLDetailsElement, results: Result[], cat: Catalog, params: URLSearchParams, source: Source, signal: AbortSignal) {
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
        const query = { params, release: release!, source: digest!, site: site! };
        const file = await exportResults(results, cat, source, query, format, (done) => {
          if (signal.aborted) throw new Error("Search changed");
          progress.textContent = `${done.toLocaleString("en-US")} of ${label}`;
        });
        if (signal.aborted) return;
        const href = URL.createObjectURL(file);
        h("a", { href, download: `explorer-${release}.${format}` }).click();
        setTimeout(() => URL.revokeObjectURL(href), 30000);
        progress.textContent = `Prepared ${label}.`;
      } catch (error) {
        if (!signal.aborted) progress.textContent = `Export failed: ${(error as Error).message}`;
      } finally {
        if (!signal.aborted) buttons.forEach((b) => b.disabled = false);
      }
    };
  }
}

function showQueryError(req: Request, keys: SignKeys, error: string, status: HTMLElement, notes: HTMLElement) {
  const sign = req.mode === "signs" && keys.resolve(req.text);
  if (!sign) {
    status.textContent = error;
    return;
  }
  status.replaceChildren(h("a", { href: `/concordance/?sign=${encodeURIComponent(sign)}` },
    `Find ${signName(sign)} in the sign concordance`));
  notes.append(h("li", {}, "The concordance searches all photo readings. It excludes edited texts and ignores search filters."));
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
    const term = q.value.trim();
    compare.href = term && !/[\s,*]/.test(term) ? `/concordance/?sign=${encodeURIComponent(term)}` : "/concordance/";
  };
  q.addEventListener("input", syncCompare);
  const syncMode = () => {
    syncCompare();
    const mode = (form.elements.namedItem("mode") as RadioNodeList).value;
    const [label, help] = HELP[mode]!;
    form.querySelector("[data-q-label]")!.textContent = label;
    form.querySelector("[data-q-help]")!.textContent = help;
    form.querySelector<HTMLElement>("[data-sign-options]")!.hidden = mode !== "signs";
    q.classList.toggle("mono", mode !== "words");
    if (mode === "signs") q.setAttribute("list", "sign-names");
    else q.removeAttribute("list");
  };
  const syncFloor = () => (floorOut.value = `${Math.round(Number((form.elements.namedItem("floor") as HTMLInputElement).value) * 100)}%`);

  const submit = form.querySelector<HTMLButtonElement>("button[type=submit]")!;
  const warning = form.querySelector<HTMLElement>("[data-link-problems]")!;
  const recover = form.querySelector<HTMLButtonElement>("[data-recover]")!;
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
  const filters = form.querySelector<HTMLDetailsElement>("[data-filters]")!;
  filters.open = window.matchMedia("(min-width: 64rem)").matches;
  const updateFilters = () => syncFilters(form, readForm(form));
  form.addEventListener("input", updateFilters);
  form.addEventListener("change", updateFilters);
  const scope = searchScope(form, status, pager, () => urlParams(form, 0).toString());
  const clearResults = () => {
    scope.clear();
    active?.abort();
    downloads.hidden = true;
    jump.hidden = true;
    [list, notes, pager, loading].forEach((e) => e.replaceChildren());
    showPair(list);
  };
  const go = async (push: boolean, page = 0, fromPager = false) => {
    if (submit.disabled) return;
    const req = readForm(form);
    syncFilters(form, req);
    const query = urlParams(form, 0);
    clearResults();
    // A comparison in progress stays on later pages and new searches until cancelled.
    if (push) history.pushState(null, "", `?${keepPair(new URLSearchParams(location.search), urlParams(form, page))}`);
    active = new AbortController();
    const { signal } = active;
    const source = querySource(signal, downloads.dataset.manifest!);
    if (!scope.apply(req)) return;
    jump.hidden = false;
    status.textContent = "Searching";
    if (fromPager) status.focus();
    try {
      const [cat, k, { search }] = await Promise.all([source.catalog(), signKeys(), import("../lib/search/engine")]);
      if (signal.aborted) return;
      const out = await search(req, k, source);
      if (signal.aborted) return;
      notes.replaceChildren(...(out.ok ? out.notes : []).map((n) => h("li", {}, n)));
      if (!out.ok) {
        showQueryError(req, k, out.error, status, notes);
        return;
      }
      status.textContent = summary(out.results, cat);
      const shown = out.results.slice(page * PAGE, (page + 1) * PAGE);
      const chunks = pageSource(source);
      await appendResults(shown.slice(0, FIRST), cat, list, chunks, signal);
      if (signal.aborted) return;
      finishJump();
      offerDownload(downloads, out.results, cat, query, source, signal);
      renderPager(pager, out.results.length, page, (p) => void go(true, p, true));
      await appendRest(shown.slice(FIRST), cat, chunks, signal);
    } catch (e) {
      if (signal.aborted) return;
      status.textContent = `Search failed: ${(e as Error).message}`;
    }
  };

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    void go(true);
  });
  const clearWarning = () => {
    submit.disabled = false;
    warning.hidden = true;
  };
  recover.onclick = () => {
    clearWarning();
    void go(true);
  };
  let restoring = false;
  form.addEventListener("reset", () => {
    if (restoring) return;
    clearWarning();
    active?.abort();
    setTimeout(() => {
      syncMode();
      syncFloor();
      void go(true);
    });
  });
  form.querySelectorAll("input[name='mode']").forEach((r) => r.addEventListener("change", syncMode));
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
  const restore = () => {
    restoring = true;
    form.reset();
    restoring = false;
    const params = new URLSearchParams(location.search);
    const problems = fillForm(form, params);
    syncMode();
    syncFloor();
    if (problems.length) {
      updateFilters();
      clearResults();
      status.textContent = "Search paused. Check the settings in the form.";
      warning.querySelector("ul")!.replaceChildren(...problems.map((p) => h("li", {}, p)));
      warning.hidden = false;
      submit.disabled = true;
      return;
    }
    clearWarning();
    void go(false, Math.max(0, Number(params.get("page") ?? 1) - 1));
  };
  scope.restore.onclick = restore;
  onHistory(restore);
  restore();
}

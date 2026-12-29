import { FACETS } from "../lib/search/data";
import type { Request } from "../lib/search/engine";
import { PAIR, carryPair, keepPair } from "../lib/search/pair";

/** Start a different lookup with the applied filters, independent of unsent form edits. */
export function signLookup(text: string, current: URLSearchParams): string {
  const next = new URLSearchParams(current);
  next.set("mode", "signs");
  next.set("q", text);
  next.delete("page");
  next.delete("tieIndex");
  return "/search/?" + next.toString();
}

/** Disabled controls are omitted by FormData. Keep the fixed Words source in URLs and exports. */
export function searchData(form: HTMLFormElement) {
  const data = new FormData(form);
  const source = form.querySelector<HTMLSelectElement>("select[name=texts]");
  if (source?.disabled) data.set("texts", source.value);
  return data;
}

/** The form's non-default fields, for the URL. */
const DEFAULTS: Record<string, string> = { floor: "0", texts: "all", edited: "any", scope: "line" };
export function urlParams(form: HTMLFormElement): URLSearchParams {
  const params = new URLSearchParams();
  for (const [k, v] of searchData(form)) {
    if (typeof v === "string" && v !== "" && DEFAULTS[k] !== v) params.set(k, v);
  }
  return params;
}

export function submitQuery(form: HTMLFormElement, push: boolean, page: number, fromPager: boolean) {
  const current = new URLSearchParams(location.search);
  const query = urlParams(form);
  // Keep the verified index for restored links, exports and paging. New submissions use this release.
  const index = current.get("tieIndex");
  if ((!push || fromPager) && index) query.set("tieIndex", index);
  if (push) {
    const next = new URLSearchParams(query);
    if (page) next.set("page", String(page + 1));
    history.pushState(null, "", `?${keepPair(current, next)}`);
  }
  return query;
}

// A bookmark can outlive the results it paged through. Keep the current filters and comparison.
export function resultPage(total: number, size: number): number | null {
  const url = new URL(location.href);
  const values = url.searchParams.getAll("page");
  if (!values.length) return 0;
  const value = values[0]!;
  const page = Number(value);
  if (values.length === 1 && /^[1-9][0-9]*$/.test(value) && page <= Math.max(1, Math.ceil(total / size))) {
    return page - 1;
  }
  url.searchParams.delete("page");
  history.replaceState(history.state, "", url);
  return null;
}

// A jump during search can only scroll as far as the empty list. Finish
// the scroll when the first batch arrives if focus is still on results.
export function bindJump(jump: HTMLButtonElement, status: HTMLElement) {
  const finish = () => {
    if (document.activeElement === status) status.scrollIntoView({ block: "start" });
  };
  jump.onclick = () => {
    status.focus({ preventScroll: true });
    finish();
  };
  return finish;
}

// On a cold Back navigation, native scroll restoration can happen while the
// results list is still empty. Remember the exact link in this history entry.
let interacted = false;

export function rememberResult(list: HTMLElement) {
  // Native restoration can scroll partway before the rows exist. Only
  // explicit user input should cancel our pending restoration.
  for (const event of ["pointerdown", "keydown", "wheel", "touchstart"]) {
    window.addEventListener(event, () => { interacted = true; }, { once: true, passive: true });
  }
  list.addEventListener("click", (event) => {
    const link = event.target instanceof Element && event.target.closest("a");
    if (!link || event.defaultPrevented || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    const searchPanel = link.closest("details")?.dataset.stripTablet;
    history.replaceState({ ...history.state, searchHref: link.href, searchPanel }, "");
  });
}

export function restoreResult(list: HTMLElement) {
  const { searchHref: href, searchPanel } = (history.state as { searchHref?: string; searchPanel?: string } | null) ?? {};
  if (!href || document.activeElement !== document.body || interacted) return;
  // A strip can share its URL with a preview, or be the only link to a later hit.
  // Reopen just that tablet. Its toggle handler retries once the links exist.
  if (searchPanel) {
    const panel = Array.from(list.querySelectorAll("details")).find((el) => el.dataset.stripTablet === searchPanel);
    if (!panel) return;
    panel.open = true;
    list = panel;
  }
  const link = Array.from(list.querySelectorAll("a")).find((a) => a.href === href);
  if (link) {
    // A compact preview may hide the second or third line after leaving comparison mode.
    link.closest("ul > li")?.setAttribute("data-restored", "");
    link.focus({ preventScroll: true });
    link.scrollIntoView({ block: "center" });
  }
}

// Back and Forward restore the search; within a comparison they keep its latest choice (carryPair).
export function onHistory(restore: () => void) {
  const current = () => new URLSearchParams(location.search).getAll(PAIR);
  let latest = current();
  window.addEventListener("pairchange", () => (latest = current()));
  window.addEventListener("popstate", () => {
    const carried = carryPair(new URLSearchParams(location.search), latest);
    if (carried) history.replaceState(history.state, "", `?${carried}`);
    latest = current();
    restore();
  });
}

const FACT_KINDS = ["year", "month", "commodity"];

export function readForm(form: HTMLFormElement): Request {
  const d = searchData(form);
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

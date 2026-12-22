import type { Line } from "../lib/release/model";
import { literalSequence } from "../lib/search/literal";
import { signName } from "../lib/translit";

function validRange(restore: string, first: HTMLSelectElement, last: HTMLSelectElement) {
  const span = /^#records=([1-9]\d*)-([1-9]\d*)$/.exec(restore);
  const has = (select: HTMLSelectElement, value: string) => Array.from(select.options).some(o => o.value === value);
  if (!span || !has(first, span[1]!) || !has(last, span[2]!) || Number(span[1]) >= Number(span[2])) return;
  return span;
}

function recordState() {
  return history.state as { recordRange?: { url: string; range: unknown } } | null;
}

function initialRange() {
  if (location.hash) return location.hash;
  const saved = recordState()?.recordRange;
  return saved?.url === location.href && typeof saved.range === "string" ? saved.range : "";
}

// The cited hit remains fixed. Only the exact search window can grow around it.
export function recordSearch(root: HTMLElement) {
  const panel = root.querySelector<HTMLElement>("[data-records]")!;
  const form = panel.querySelector("form")!;
  const [first, last] = Array.from(form.querySelectorAll("select")) as [HTMLSelectElement, HTMLSelectElement];
  const all = panel.querySelector<HTMLAnchorElement>("[data-search-all]")!;
  const status = panel.querySelector<HTMLElement>("[role=status]")!;
  const found = panel.querySelector<HTMLElement>("[data-found]")!;
  let pending: AbortController | undefined;
  const replay = location.hash.startsWith("#records=");
  let initial = initialRange();
  function clear() {
    pending?.abort();
    found.replaceChildren();
    status.textContent = "";
    if (location.hash || recordState()?.recordRange) {
      const state = { ...recordState() };
      delete state.recordRange;
      history.replaceState(state, "", location.pathname + location.search);
    }
  }
  return (line?: Line, match?: { start: number; end: number }) => {
    clear();
    const restore = initial;
    initial = "";
    all.hidden = true;
    all.removeAttribute("href");
    panel.hidden = !line || line.signs.length < 2;
    if (!line || panel.hidden) return;
    const signs = line.signs;
    const option = (i: number) => new Option(`${i + 1} · ${signName(signs[i]!)}`, String(i + 1));
    first.replaceChildren(...signs.slice(0, Math.min(signs.length - 1, (match?.start ?? signs.length) + 1)).map((_, i) => option(i)));
    const minEnd = Math.max(2, match?.end ?? 2);
    last.replaceChildren(...signs.slice(minEnd - 1).map((_, i) => option(minEnd - 1 + i)));
    first.value = String(Math.min(signs.length - 1, (match?.start ?? 0) + 1));
    last.value = String(Math.max(minEnd, Number(first.value) + 1, match?.end ?? Math.min(signs.length, 5)));
    const selected = () => signs.slice(Number(first.value) - 1, Number(last.value));
    function preview() {
      clear();
      if (Number(last.value) <= Number(first.value)) last.value = String(Number(first.value) + 1);
      for (const opt of last.options) opt.disabled = Number(opt.value) <= Number(first.value);
      const span = selected();
      panel.querySelector("[data-sequence]")!.textContent = span.map(signName).join(" ");
      const q = literalSequence(span);
      const path = q && `/search/?${new URLSearchParams({ mode: "signs", q, texts: "all", scope: "line" })}`;
      all.hidden = !path || path.length > 1800;
      if (path && !all.hidden) all.href = path;
      else all.removeAttribute("href");
    }
    form.onchange = preview;
    function rememberRange() {
      const recordRange = { url: location.href, range: `#records=${first.value}-${last.value}` };
      history.replaceState({ ...recordState(), recordRange }, "");
    }
    all.onclick = event => {
      if (location.hash || event.defaultPrevented || event.button || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
      rememberRange();
    };
    async function run() {
      clear();
      pending = new AbortController();
      const { signal } = pending;
      const hash = `#records=${first.value}-${last.value}`;
      history.replaceState(null, "", hash);
      status.textContent = "Searching edited texts…";
      try {
        const { findRecords } = await import("./record-results");
        if (signal.aborted) return;
        const result = await findRecords(selected(), root.dataset.manifest!, signal, root.dataset.alt);
        if (signal.aborted) return;
        status.textContent = result.message;
        found.append(result.content);
      } catch (err) {
        if (!signal.aborted) status.textContent = `Search failed: ${(err as Error).message}`;
      }
    }
    form.onsubmit = event => { event.preventDefault(); void run(); };
    preview();
    function restoreSelection() {
      if (!restore.startsWith("#records=")) return;
      const span = validRange(restore, first, last);
      if (!span) {
        all.hidden = true;
        all.removeAttribute("href");
        status.textContent = "The linked search range is unavailable.";
        return;
      }
      first.value = span[1]!;
      last.value = span[2]!;
      preview();
      if (replay) void run();
      else rememberRange();
    }
    restoreSelection();
  };
}

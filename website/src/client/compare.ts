import { selectedPassage } from "../lib/passage-link";
import { asset, fetchWitness } from "./concordance-asset";
import { passage } from "./passage";

type Side = "a" | "b";
type Pane = ReturnType<typeof passage>;
const sides = ["a", "b"] as const;

async function openSide(side: Side, form: HTMLFormElement, ids: Map<string, number>, params: URLSearchParams) {
  const section = document.querySelector<HTMLElement>(`[data-side="${side}"]`)!;
  const id = params.get(side)?.trim() ?? "";
  if (!id) return;
  try {
    const tid = ids.get(id);
    if (tid === undefined) throw new Error("Choose a tablet ID read here.");
    const { lookup, source, release } = form.dataset;
    const witness = await fetchWitness(lookup!, tid);
    if (witness.id !== id) throw new Error("Tablet mismatch");
    if (!witness.lines.length) throw new Error("No lines available.");
    const line = params.get(`start-${side}`);
    const first = line === null ? 0 : witness.lines.findIndex((l) => String(l.line) === line);
    if (first < 0) throw new Error("Unknown starting line. Submit the tablet IDs again to reset.");
    const refs = params.getAll(`passage-${side}`);
    if (refs.length > 1 || params.getAll(side).length > 1 || params.getAll(`start-${side}`).length > 1) {
      throw new Error("Ambiguous comparison link.");
    }
    const selected = refs.length ? selectedPassage(new URLSearchParams(refs[0]), { source: source!, release: release! }, witness) : undefined;
    return passage(section, witness, first, selected);
  } catch (error) {
    section.querySelector("p")!.textContent = `${id} · ${(error as Error).message}`;
    return;
  }
}

// A cold Back rebuilds both scroll regions after native scroll restoration.
// Keep the reading positions in this history entry only. The URL still names the starts.
function rememberComparison(panes: Pane[], sync: HTMLInputElement, source: string) {
  interface Saved { source: string; sync: boolean; positions: ReturnType<Pane["position"]>[] }
  function takePosition() {
    const state = history.state as { comparisonReturn?: Saved } | null;
    if (!state?.comparisonReturn) return;
    const rest = { ...state };
    delete rest.comparisonReturn;
    history.replaceState(rest, "");
    return state.comparisonReturn;
  }
  const saved = takePosition();
  if (saved?.source === source && document.activeElement === document.body) {
    sync.checked = saved.sync;
    panes.forEach((pane, i) => { pane.resume(saved.positions[i]!); });
  }
  // A cached document already has the right positions. Discard the snapshot on return.
  window.addEventListener("pageshow", (event) => { if (event.persisted) takePosition(); });
  document.querySelector<HTMLElement>(".pair")!.addEventListener("click", (event) => {
    if (event.defaultPrevented || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    const link = event.target instanceof Element && event.target.closest(".passage a");
    if (!(link instanceof HTMLAnchorElement)) return;
    const comparisonReturn = { source, sync: sync.checked, positions: panes.map((pane) => pane.position(link)) };
    history.replaceState({ ...history.state, comparisonReturn }, "");
  });
}

function connect(panes: (Pane | undefined)[], params: URLSearchParams, source: string) {
  const sync = document.querySelector<HTMLInputElement>("[data-sync]")!;
  const reset = document.querySelector<HTMLButtonElement>("[data-reset]")!;
  const complete = panes.every((pane) => pane !== undefined);
  const chooser = document.querySelector<HTMLDetailsElement>("[data-chooser]")!;
  if (complete && !chooser.contains(document.activeElement)) chooser.open = false;
  if (complete) chooser.querySelector("summary")!.textContent = "Change tablets";
  document.querySelector<HTMLElement>("[data-navigation]")!.hidden = !panes.some(Boolean);
  if (complete) {
    // A long reading can put dozens of line links between the two selectors.
    const skip = document.createElement("button");
    skip.type = "button";
    skip.className = "sr-only focus:not-sr-only focus:underline";
    skip.textContent = "Jump to tablet B starting line";
    skip.onclick = () => {
      const target = document.getElementById("start-b")!;
      target.focus();
      target.scrollIntoView({ block: "center" });
    };
    document.getElementById("start-a")!.after(skip);
  }
  sync.disabled = !complete;
  reset.disabled = !panes.some(Boolean);
  function restore() { panes.forEach((p) => p?.reset()); }
  reset.onclick = restore;
  sync.onchange = restore;
  sides.forEach((side, i) => {
    const other = panes[1 - i];
    panes[i]?.listen((index, start) => {
      if (sync.checked) other?.follow(index, start);
    }, (line) => {
      params.set(`start-${side}`, line);
      history.replaceState(history.state, "", `?${params}`);
      if (sync.checked) other?.reset();
    });
  });
  if (complete) rememberComparison(panes, sync, source);
}

export async function initComparison() {
  const form = document.querySelector<HTMLFormElement>("[data-ids]")!;
  const message = document.querySelector<HTMLElement>("[data-message]")!;
  const params = new URLSearchParams(location.search);
  for (const side of sides) {
    const input = form.querySelector<HTMLInputElement>(`[name="${side}"]`)!;
    input.defaultValue = params.get(side) ?? "";
  }
  try {
    const entries = await asset<[string, number][]>(form.dataset.ids!);
    const ids = new Map(entries);
    const options = form.querySelector("datalist")!;
    form.addEventListener("focusin", () => {
      options.append(...entries.map(([id]) => new Option(id, id)));
    }, { once: true });
    message.textContent = "Opening readings…";
    document.querySelector<HTMLElement>(".pair")!.hidden = !sides.some((side) => params.get(side)?.trim());
    const panes = await Promise.all(sides.map((side) => openSide(side, form, ids, params)));
    connect(panes, params, form.dataset.source!);
    // Preserve a selected start when replacing the tablet on the other side.
    form.addEventListener("formdata", ({ formData }) => {
      sides.forEach((side, i) => {
        const value = formData.get(side);
        if (typeof value !== "string") return;
        const id = value.trim();
        formData.set(side, id);
        if (!panes[i] || id !== params.get(side)?.trim()) return;
        for (const key of [`start-${side}`, `passage-${side}`]) {
          const value = params.get(key);
          if (value !== null) formData.set(key, value);
        }
      });
    });
    form.querySelector("button")!.disabled = false;
    message.textContent = "";
  } catch (error) {
    message.textContent = `Comparison unavailable: ${(error as Error).message}`;
  }
}

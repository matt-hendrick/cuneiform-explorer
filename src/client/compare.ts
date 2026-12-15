import { asset, fetchWitness } from "./concordance-asset";
import { passage } from "./passage";

type Side = "a" | "b";
type Pane = ReturnType<typeof passage>;
const sides = ["a", "b"] as const;

async function openSide(side: Side, lookup: string, ids: Map<string, number>, params: URLSearchParams) {
  const section = document.querySelector<HTMLElement>(`[data-side="${side}"]`)!;
  const id = params.get(side)?.trim() ?? "";
  if (!id) return;
  try {
    const tid = ids.get(id);
    if (tid === undefined) throw new Error("Choose a tablet ID read here.");
    const witness = await fetchWitness(lookup, tid);
    if (witness.id !== id) throw new Error("Tablet mismatch");
    if (!witness.lines.length) throw new Error("No lines available.");
    const line = params.get(`start-${side}`);
    const first = line === null ? 0 : witness.lines.findIndex((l) => String(l.line) === line);
    if (first < 0) throw new Error("Unknown starting line. Submit the tablet IDs again to reset.");
    return passage(section, witness, first);
  } catch (error) {
    section.querySelector("p")!.textContent = `${id} · ${(error as Error).message}`;
    return;
  }
}

function connect(panes: (Pane | undefined)[], params: URLSearchParams) {
  const sync = document.querySelector<HTMLInputElement>("[data-sync]")!;
  const reset = document.querySelector<HTMLButtonElement>("[data-reset]")!;
  sync.disabled = !panes.every(Boolean);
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
      history.replaceState(null, "", `?${params}`);
      if (sync.checked) other?.reset();
    });
  });
}

export async function initComparison() {
  const form = document.querySelector<HTMLFormElement>("[data-ids]")!;
  const message = document.querySelector<HTMLElement>("[data-message]")!;
  const params = new URLSearchParams(location.search);
  for (const side of sides) {
    const input = form.querySelector<HTMLInputElement>(`[name="${side}"]`)!;
    input.value = params.get(side) ?? "";
  }
  try {
    const entries = await asset<[string, number][]>(form.dataset.ids!);
    const ids = new Map(entries);
    const options = form.querySelector("datalist")!;
    form.addEventListener("focusin", () => {
      options.append(...entries.map(([id]) => new Option(id, id)));
    }, { once: true });
    message.textContent = "Opening readings…";
    const panes = await Promise.all(sides.map((side) => openSide(side, form.dataset.lookup!, ids, params)));
    connect(panes, params);
    // Preserve a selected start when replacing the tablet on the other side.
    form.addEventListener("formdata", ({ formData }) => {
      sides.forEach((side, i) => {
        const start = params.get(`start-${side}`);
        if (panes[i] && start !== null && formData.get(side) === params.get(side)) formData.set(`start-${side}`, start);
      });
    });
    message.textContent = "";
  } catch (error) {
    message.textContent = `Comparison unavailable: ${(error as Error).message}`;
  }
}

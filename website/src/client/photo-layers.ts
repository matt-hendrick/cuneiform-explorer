// The photo overlay's layer switches: each hides its layer of the overlay; their state is kept for the next page.
// Shared by the tablet page and the browser Reader.

const LAYERS_KEY = "photo-layers";
const LAYERS = ["dots", "paths", "confidence", "faces"];

function hidden(): Set<string> {
  try {
    const v: unknown = JSON.parse(localStorage.getItem(LAYERS_KEY) ?? "[]");
    return new Set(Array.isArray(v) ? v.filter((x): x is string => typeof x === "string") : []);
  } catch {
    return new Set();
  }
}

/** Sets FIG's switches and its overlay's classes from the stored state. */
export function applyLayers(fig: HTMLElement): void {
  const off = hidden();
  fig.querySelectorAll<HTMLInputElement>("[data-layer]").forEach((box) => (box.checked = !off.has(box.dataset.layer!)));
  const svg = fig.querySelector(".overlay");
  for (const layer of LAYERS) svg?.classList.toggle(`no-${layer}`, off.has(layer));
}

export function initLayers(fig: HTMLElement): void {
  fig.querySelectorAll<HTMLInputElement>("[data-layer]").forEach((box) => {
    box.addEventListener("change", () => {
      const off = hidden();
      if (box.checked) off.delete(box.dataset.layer!);
      else off.add(box.dataset.layer!);
      localStorage.setItem(LAYERS_KEY, JSON.stringify([...off]));
      applyLayers(fig);
    });
  });
  applyLayers(fig);
}

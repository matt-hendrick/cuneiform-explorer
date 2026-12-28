// The photo panel: loads the photo from its source when asked (or when small and in view), checks it is the photo
// the model read (src/lib/photo-check.ts), and draws the sign positions over it.
import { checkMessage, type PhotoRecord } from "../lib/photo-check";
import { confidenceClass } from "../lib/confidence";
import { loadPhoto, sha256Hex } from "./load-photo";
import { photoView, type Region } from "./photo-view";
import { linkReading, markSigns, photoMark } from "./link-reading";
import { clear, light, onHover } from "./highlight";
import { traceRuns, traceScale } from "../lib/trace";

/** Photos up to this size load when they scroll into view; larger ones wait for the button. */
const AUTO_LOAD_BYTES = 2_500_000;
const SVG = "http://www.w3.org/2000/svg";

interface Positions {
  tablet: string;
  release: string;
  frame: "photo";
  areas: [number, Region][];
  /** [line, x, y, P(right)] per line, in the pixels of the photo the model read. */
  lines: [number, number[], number[], number[]][];
  faces: { surface: string; x: number; y: number; w: number; h: number }[] | null;
}

// Reject stale caches, including the old endpoint that mixed raw and photo
// coordinates. Match every calibrated line on the page before drawing anything.
async function positions(fig: HTMLElement): Promise<Positions> {
  const { positions: url, tablet, release } = fig.dataset;
  const res = await fetch(url!);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const bytes = await res.arrayBuffer();
  const digest = await sha256Hex(bytes);
  if (url !== `/data/tablets/${tablet!}.${digest}.json`) throw new Error("Position digest mismatch");
  const data = JSON.parse(new TextDecoder().decode(bytes)) as Positions;
  const rows = document.querySelectorAll<HTMLElement>('.line:is([data-frame="photo"], [data-frame="estimate"])');
  if (data.frame !== "photo" || data.tablet !== tablet || data.release !== release ||
      !Array.isArray(data.lines) || data.lines.length !== rows.length) throw new Error("Position source mismatch");
  rows.forEach(({ dataset }, i) => {
    const [line, ...values] = data.lines[i]!;
    if (values.length !== 3) throw new Error("Invalid position record");
    if (line !== Number(dataset.line) ||
        values.some((v) => !Array.isArray(v) || v.length !== Number(dataset.count) || !v.every(Number.isFinite))) {
      throw new Error("Position line mismatch");
    }
  });
  return data;
}

function record(fig: HTMLElement): PhotoRecord {
  const d = fig.dataset;
  return {
    read: [Number(d.readW), Number(d.readH)],
    maxSide: d.maxSide ? Number(d.maxSide) : null,
    sha256: d.sha256 || null,
    cors: d.cors === "1",
    positionsWithheld: d.positionsWithheld ?? null,
  };
}

function el<K extends keyof SVGElementTagNameMap>(name: K, attrs: Record<string, string | number>): SVGElementTagNameMap[K] {
  const e = document.createElementNS(SVG, name);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, String(v));
  return e;
}

function overlay(pos: Positions, natural: [number, number], scale: readonly [number, number]): SVGSVGElement {
  const [sx, sy] = scale;
  const svg = el("svg", { class: "overlay", viewBox: `0 0 ${natural[0]} ${natural[1]}`, "aria-hidden": "true" });
  for (const { surface, x, y, w, h } of pos.faces ?? []) {
    if (!(w > 0 && h > 0 && x >= 0 && y >= 0 && (x + w) * sx <= natural[0] && (y + h) * sy <= natural[1])) continue;
    svg.append(el("rect", { class: "face", x: x * sx, y: y * sy, width: w * sx, height: h * sy }));
    if (surface !== "obverse" && surface !== "reverse") continue;
    const label = el("text", { class: "face-name", x: x * sx, y: y * sy, dx: "0.45em", dy: "1.2em" });
    label.textContent = surface === "obverse" ? "Obverse" : "Reverse";
    svg.append(label);
  }
  const r = Math.max(natural[0], natural[1]) / 170;
  const traceSize = traceScale(pos.lines.map(([, xs, ys]) => ({ xs, ys })));
  for (const [line, xs, ys, ps] of pos.lines) {
    for (const run of traceRuns(xs, ys, traceSize)) {
      const pts = run.map((i) => `${xs[i]! * sx},${ys[i]! * sy}`).join(" ");
      svg.append(el("polyline", { class: "path", points: pts, "data-line": line }));
    }
    xs.forEach((x, i) => {
      const dot = el("circle", { class: "dot", cx: x * sx, cy: ys[i]! * sy, r, "data-line": line, "data-i": i,
        fill: `var(--conf-${confidenceClass(ps[i]!).key})`, "data-confidence": Math.round(100 * ps[i]!) });
      const title = el("title", {});
      const sign = document.querySelector<HTMLElement>(`.line[data-line="${line}"] .sign[data-i="${i}"]`);
      title.textContent = `${sign?.textContent ?? ""} · ${dot.dataset.confidence!}%`;
      dot.append(title);
      dot.style.pointerEvents = "all";
      svg.append(dot);
    });
  }
  onHover(svg, photoMark, (mark) => {
    if (mark) light(Number(mark.dataset.line), markSigns(mark));
    else clear();
  });
  return svg;
}

function navigation(pos: Positions, natural: readonly [number, number], scale: readonly [number, number]) {
  const [sx, sy] = scale;
  const areas = new Map(pos.areas.map(([i, a]) => [i, {
    x: a.x * sx, y: a.y * sy, width: a.width * sx, height: a.height * sy,
  }]));
  const faces = new Map<string, Region>();
  for (const f of pos.faces ?? []) {
    if (pos.faces!.filter(g => g.surface === f.surface).length !== 1 ||
        !(f.w > 0 && f.h > 0 && f.x >= 0 && f.y >= 0 &&
          (f.x + f.w) * sx <= natural[0] && (f.y + f.h) * sy <= natural[1])) continue;
    faces.set(f.surface, { x: (f.x + f.w / 2) * sx, y: (f.y + f.h / 2) * sy, width: f.w * sx, height: f.h * sy });
  }
  return { areas, faces };
}

function enableFaceZoom(fig: HTMLElement, faces: Map<string, Region>, view: ReturnType<typeof photoView>) {
  for (const button of fig.querySelectorAll<HTMLButtonElement>("[data-face-zoom]")) {
    const face = faces.get(button.dataset.faceZoom!);
    if (!face) continue;
    button.onclick = () => { view.focusFace(face); };
    button.hidden = false;
  }
}

function explainLayers(controls: HTMLFieldSetElement, pos: Positions, status: HTMLElement) {
  const available: Record<string, boolean> = {
    dots: pos.lines.length > 0,
    paths: pos.lines.some(([, xs]) => xs.length > 1),
    faces: !!pos.faces?.length,
    confidence: pos.lines.some(([, , , ps]) => !!ps),
  };
  for (const box of controls.querySelectorAll<HTMLInputElement>("[data-layer]")) {
    box.disabled = !available[box.dataset.layer!];
  }
  if (!available.dots) status.textContent = "No sign positions for this photo.";
  else if (!available.confidence) status.textContent = "No confidence scores for these signs.";
}

async function load(fig: HTMLElement): Promise<void> {
  if (fig.dataset.state) return;
  fig.dataset.state = "loading";
  const status = fig.querySelector<HTMLElement>("[data-photo-status]")!;
  const stage = fig.querySelector<HTMLElement>(".stage")!;
  const rec = record(fig);
  // The photo's space is reserved from here on, so the page does not jump when it arrives.
  stage.style.aspectRatio = `${fig.dataset.readW!} / ${fig.dataset.readH!}`;
  stage.dataset.sized = "";
  stage.querySelector("[data-load-photo]")?.setAttribute("disabled", "");
  let loaded;
  try {
    loaded = await loadPhoto(fig.dataset.src!, rec);
  } catch {
    fig.dataset.state = "failed";
    stage.style.aspectRatio = "";
    delete stage.dataset.sized;
    stage.querySelector<HTMLButtonElement>("[data-load-photo]")!.disabled = false;
    status.textContent = "The photo did not load from its source.";
    return;
  }
  const { img, natural, check } = loaded;
  stage.style.aspectRatio = `${natural[0]} / ${natural[1]}`;
  stage.style.setProperty("--ar", String(natural[0] / natural[1]));
  const checkText = fig.querySelector<HTMLElement>("[data-photo-check]")!;
  (check.ok ? checkText : status).textContent = checkMessage(check, rec);
  fig.dataset.state = check.ok ? "checked" : "changed";
  if (!check.ok) {
    stage.hidden = true;
    return;
  }
  const view = photoView(fig, img);
  if (rec.positionsWithheld) return;
  try {
    const pos = await positions(fig);
    const svg = overlay(pos, natural, check.scale);
    view.plane.append(svg);
    const controls = fig.querySelector<HTMLFieldSetElement>("[data-layers]")!;
    controls.disabled = false;
    explainLayers(controls, pos, status);
    applyLayers(fig);
    const { areas, faces } = navigation(pos, natural, check.scale);
    linkReading(fig, view, natural, areas, faces);
    if (check.how === "sha256") enableFaceZoom(fig, faces, view);
  } catch (error) {
    view.plane.querySelector(".overlay")?.remove();
    fig.querySelector<HTMLFieldSetElement>("[data-layers]")!.disabled = true;
    status.textContent += " Photo positions could not be loaded.";
    console.error(error);
  }
}

/** The layer switches: each hides its layer of the overlay; their state is kept for the next page. */
const LAYERS_KEY = "photo-layers";

function hidden(): Set<string> {
  try {
    const v: unknown = JSON.parse(localStorage.getItem(LAYERS_KEY) ?? "[]");
    return new Set(Array.isArray(v) ? v.filter((x): x is string => typeof x === "string") : []);
  } catch {
    return new Set();
  }
}

function applyLayers(fig: HTMLElement): void {
  const off = hidden();
  fig.querySelectorAll<HTMLInputElement>("[data-layer]").forEach((box) => (box.checked = !off.has(box.dataset.layer!)));
  const svg = fig.querySelector(".overlay");
  for (const layer of ["dots", "paths", "confidence", "faces"]) svg?.classList.toggle(`no-${layer}`, off.has(layer));
}

function initLayers(fig: HTMLElement): void {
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

export function initPhoto(): void {
  document.querySelectorAll<HTMLElement>("[data-photo][data-src]").forEach((fig) => {
    initLayers(fig);
    fig.querySelector("[data-load-photo]")?.addEventListener("click", () => {
      if (fig.dataset.state === "failed") delete fig.dataset.state;
      void load(fig);
    });
    const size = Number(fig.dataset.bytes || NaN);
    if (size <= AUTO_LOAD_BYTES) {
      const io = new IntersectionObserver((entries) => {
        if (entries.some((e) => e.isIntersecting)) {
          io.disconnect();
          void load(fig);
        }
      });
      io.observe(fig);
    }
  });
}

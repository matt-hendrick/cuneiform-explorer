// The photo panel: loads the photo from its source when asked (or when small and in view), checks it is the photo
// the model read (src/lib/photo-check.ts), and draws the sign positions over it.
import { checkMessage, checksBytes, photoCheck, type PhotoRecord } from "../lib/photo-check";
import { confidenceClass } from "../lib/confidence";
import { photoView } from "./photo-view";
import { linkReading } from "./link-reading";
import { clear, light } from "./highlight";
import { traceRuns, traceScale } from "../lib/trace";

/** Photos up to this size load when they scroll into view; larger ones wait for the button. */
const AUTO_LOAD_BYTES = 2_500_000;
const SVG = "http://www.w3.org/2000/svg";

interface Positions {
  tablet: string;
  release: string;
  frame: "photo";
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
  if (url !== `/data/tablets/${tablet}.${digest}.json`) throw new Error("Position digest mismatch");
  const data = JSON.parse(new TextDecoder().decode(bytes)) as Positions;
  const rows = document.querySelectorAll<HTMLElement>('.line[data-frame="photo"]');
  if (data.frame !== "photo" || data.tablet !== tablet || data.release !== release ||
      !Array.isArray(data.lines) || data.lines.length !== rows.length) throw new Error("Position source mismatch");
  rows.forEach(({ dataset }, i) => {
    const [line, ...values] = data.lines[i]!;
    if (line !== Number(dataset.line) || values.length !== 3 ||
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
  };
}

async function sha256Hex(bytes: ArrayBuffer): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

function el<K extends keyof SVGElementTagNameMap>(name: K, attrs: Record<string, string | number>): SVGElementTagNameMap[K] {
  const e = document.createElementNS(SVG, name);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, String(v));
  return e;
}

function overlay(pos: Positions, natural: [number, number], scale: readonly [number, number]): SVGSVGElement {
  const [sx, sy] = scale;
  const svg = el("svg", { class: "overlay", viewBox: `0 0 ${natural[0]} ${natural[1]}`, "aria-hidden": "true" });
  for (const f of pos.faces ?? []) svg.append(el("rect", { class: "face", x: f.x * sx, y: f.y * sy, width: f.w * sx, height: f.h * sy }));
  const r = Math.max(natural[0], natural[1]) / 170;
  const traceSize = traceScale(pos.lines.map(([, xs, ys]) => ({ xs, ys })));
  for (const [line, xs, ys, ps] of pos.lines) {
    for (const run of traceRuns(xs, ys, traceSize)) {
      const pts = run.map((i) => `${xs[i]! * sx},${ys[i]! * sy}`).join(" ");
      svg.append(el("polyline", { class: "path", points: pts, "data-line": line }));
    }
    xs.forEach((x, i) => {
      const dot = el("circle", { class: "dot", cx: x * sx, cy: ys[i]! * sy, r, "data-line": line, "data-i": i,
        fill: `var(--conf-${confidenceClass(ps[i]!).key})` });
      dot.style.pointerEvents = "all";
      svg.append(dot);
    });
  }
  svg.addEventListener("pointerover", (e) => {
    const t = e.target as SVGElement;
    if (t.classList.contains("dot")) light(Number(t.dataset.line), [Number(t.dataset.i)]);
    else if (t.classList.contains("path")) light(Number(t.dataset.line), null);
    else clear();
  });
  svg.addEventListener("pointerleave", clear);
  return svg;
}

async function load(fig: HTMLElement): Promise<void> {
  if (fig.dataset.state) return;
  fig.dataset.state = "loading";
  const status = fig.querySelector<HTMLElement>("[data-photo-status]")!;
  const stage = fig.querySelector<HTMLElement>(".stage")!;
  const rec = record(fig);
  // The photo's space is reserved from here on, so the page does not jump when it arrives.
  stage.style.aspectRatio = `${fig.dataset.readW} / ${fig.dataset.readH}`;
  stage.dataset.sized = "";
  stage.querySelector("[data-load-photo]")?.setAttribute("disabled", "");
  const img = new Image();
  img.alt = "Photo of the tablet";
  let sha: string | null = null;
  try {
    if (checksBytes(rec)) {
      const res = await fetch(fig.dataset.src!);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const buf = await res.arrayBuffer();
      sha = await sha256Hex(buf);
      img.src = URL.createObjectURL(new Blob([buf]));
    } else {
      img.src = fig.dataset.src!;
    }
    await img.decode();
  } catch {
    fig.dataset.state = "failed";
    stage.style.aspectRatio = "";
    delete stage.dataset.sized;
    stage.querySelector<HTMLButtonElement>("[data-load-photo]")!.disabled = false;
    status.textContent = "The photo did not load from its source.";
    return;
  }
  const natural: [number, number] = [img.naturalWidth, img.naturalHeight];
  stage.style.aspectRatio = `${natural[0]} / ${natural[1]}`;
  stage.style.setProperty("--ar", String(natural[0] / natural[1]));
  const check = photoCheck(rec, natural, sha);
  status.textContent = checkMessage(check, rec);
  fig.dataset.state = check.ok ? "checked" : "changed";
  const view = photoView(fig, img);
  if (!check.ok) {
    fig.querySelector<HTMLElement>("[data-layers]")!.hidden = true;
    return;
  }
  try {
    const svg = overlay(await positions(fig), natural, check.scale);
    view.plane.append(svg);
    applyLayers(fig);
    linkReading(fig, view, natural);
  } catch (error) {
    view.plane.querySelector(".overlay")?.remove();
    fig.querySelector<HTMLElement>("[data-layers]")!.hidden = true;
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
  for (const layer of ["dots", "paths", "faces"]) svg?.classList.toggle(`no-${layer}`, off.has(layer));
}

function initLayers(fig: HTMLElement): void {
  fig.querySelectorAll<HTMLInputElement>("[data-layer]").forEach((box) =>
    box.addEventListener("change", () => {
      const off = hidden();
      if (box.checked) off.delete(box.dataset.layer!);
      else off.add(box.dataset.layer!);
      localStorage.setItem(LAYERS_KEY, JSON.stringify([...off]));
      applyLayers(fig);
    }),
  );
  applyLayers(fig);
}

export function initPhoto(): void {
  document.querySelectorAll<HTMLElement>("[data-photo]").forEach((fig) => {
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

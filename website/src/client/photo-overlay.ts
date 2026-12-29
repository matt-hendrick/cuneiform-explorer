// The overlay drawn over a tablet photo: inferred face boxes, line traces and sign positions coloured by confidence.
// Shared by the tablet page and the browser Reader. Positions arrive in the pixels of the image the model read and are
// drawn in the photo's own pixels (SCALE).
import { confidenceClass } from "../lib/confidence";
import { traceRuns, traceScale } from "../lib/trace";

const SVG = "http://www.w3.org/2000/svg";

export interface OverlayLine {
  line: number;
  xs: readonly number[];
  ys: readonly number[];
  /** P(right) per position; null where a sign (or the whole line) has no score. */
  ps: readonly (number | null)[] | null;
  /** The text index of each position, when some signs of the line have none (the Reader); else its position. */
  signs?: readonly number[];
}

export interface OverlayFace {
  surface: string;
  x: number;
  y: number;
  w: number;
  h: number;
}

function el<K extends keyof SVGElementTagNameMap>(doc: Document, name: K, attrs: Record<string, string | number>): SVGElementTagNameMap[K] {
  const e = doc.createElementNS(SVG, name);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, String(v));
  return e;
}

/** The overlay for a photo of NATURAL pixels. SIGN names sign I of LINE for its tooltip. */
export function drawOverlay(doc: Document, natural: readonly [number, number], scale: readonly [number, number],
                            lines: readonly OverlayLine[], faces: readonly OverlayFace[],
                            sign: (line: number, i: number) => string): SVGSVGElement {
  const [sx, sy] = scale;
  const svg = el(doc, "svg", { class: "overlay", viewBox: `0 0 ${natural[0]} ${natural[1]}`, "aria-hidden": "true" });
  for (const { surface, x, y, w, h } of faces) {
    if (!(w > 0 && h > 0 && x >= 0 && y >= 0 && (x + w) * sx <= natural[0] && (y + h) * sy <= natural[1])) continue;
    svg.append(el(doc, "rect", { class: "face", x: x * sx, y: y * sy, width: w * sx, height: h * sy }));
    if (surface !== "obverse" && surface !== "reverse") continue;
    const label = el(doc, "text", { class: "face-name", x: x * sx, y: y * sy, dx: "0.45em", dy: "1.2em" });
    label.textContent = surface === "obverse" ? "Obverse" : "Reverse";
    svg.append(label);
  }
  const r = Math.max(natural[0], natural[1]) / 170;
  const traceSize = traceScale(lines);
  for (const { line, xs, ys, ps, signs } of lines) {
    for (const run of traceRuns(xs, ys, traceSize)) {
      const pts = run.map((i) => `${xs[i]! * sx},${ys[i]! * sy}`).join(" ");
      svg.append(el(doc, "polyline", { class: "path", points: pts, "data-line": line }));
    }
    xs.forEach((x, i) => {
      const p = ps?.[i] ?? null;
      const dot = el(doc, "circle", { class: p === null ? "dot unscored" : "dot", cx: x * sx, cy: ys[i]! * sy, r, "data-line": line, "data-i": signs?.[i] ?? i });
      if (p !== null) {
        dot.setAttribute("fill", `var(--conf-${confidenceClass(p).key})`);
        dot.dataset.confidence = String(Math.round(100 * p));
      }
      const title = el(doc, "title", {});
      const name = sign(line, signs?.[i] ?? i);
      title.textContent = p === null ? name : `${name} · ${dot.dataset.confidence!}%`;
      dot.append(title);
      dot.style.pointerEvents = "all";
      svg.append(dot);
    });
  }
  return svg;
}

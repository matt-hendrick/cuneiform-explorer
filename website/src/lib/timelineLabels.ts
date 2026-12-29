import type {Entry} from "./timeline";

// Fit labels into the empty space around each branch without covering other findings.
interface Box {x: number; y: number; w: number; h: number}
type Mark = HTMLButtonElement;
const overlaps = (a: Box, b: Box) => a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;

function place(target: Mark, label: HTMLElement, graph: HTMLElement, avoid: Box[]) {
  const w = label.offsetWidth, h = label.offsetHeight;
  const width = graph.offsetWidth, height = graph.offsetHeight;
  const cx = target.offsetLeft+target.offsetWidth/2, cy = target.offsetTop+target.offsetHeight/2;
  const options: {box: Box; length: number; dx: number; dy: number}[] = [];
  for (let y = Math.max(44, cy - h - 84); y < Math.min(height - h, cy + 84); y += 5) {
    for (let x = Math.max(2, cx - w - 84); x < Math.min(width - w, cx + 84); x += 5) {
      const dx = Math.max(x, Math.min(cx,x + w)) - cx;
      const dy = Math.max(y, Math.min(cy,y + h)) - cy;
      const length = Math.sqrt(dx * dx + dy * dy);
      if (length > 84 || length < 21) continue;
      const box = {x, y, w, h};
      if (!avoid.some(r => overlaps(r,box))) options.push({box, length, dx, dy});
    }
  }
  // Keep a leader from pointing through a different mark or an earlier label.
  const chosen = options.sort((a,b) => a.length - b.length).find(({ length, dx, dy }) => {
    for (let t = 16; t < length; t += 5) {
      const x = cx + dx * t / length, y = cy + dy * t / length;
      if (avoid.some(r => r.x < x && x < r.x + r.w && r.y < y && y < r.y + r.h)) return false;
    }
    return true;
  });
  if (!chosen) return false;
  const {box, dx, dy, length} = chosen;
  avoid.push({x:box.x-5, y:box.y-5, w:w+10, h:h+10});
  label.style.left = String(box.x) + "px";
  label.style.top = String(box.y) + "px";
  label.style.setProperty("--lead-x", String(cx - box.x) + "px");
  label.style.setProperty("--lead-y", String(cy - box.y) + "px");
  label.style.setProperty("--lead-angle", String(Math.atan2(dy,dx)) + "rad");
  label.style.setProperty("--lead-length", String(length) + "px");
  return true;
}

export function drawLabels(graph: HTMLElement, points: Mark[], selected: Mark, peers: ReadonlyMap<Mark,Entry>, select: (id: string) => void) {
  graph.querySelectorAll(".annotation").forEach(el => {el.remove();});
  if (!graph.offsetWidth || !graph.closest("section")!.querySelector<HTMLInputElement>(".labels-toggle input")!.checked) return;
  if (graph.closest("section")!.querySelector<HTMLElement>(".labels-toggle")!.offsetWidth === 0) return;
  const avoid = points.map(p => {
    const half=Math.max(11,p.firstElementChild!.clientHeight/2+3);
    return {x:p.offsetLeft+p.offsetWidth/2-10,y:p.offsetTop+p.offsetHeight/2-half,w:20,h:2*half};
  });
  const visible = [...peers.keys()];
  const milestones: Record<string, string> = {
    "L-0003": "Claude’s first guesses",
    "L-0037": "Whole faces",
    "L-0046": "Sign height",
    "F-0634": "Ten periods",
    "L-0022": "A trained line reader",
    "F-0197": "Line endings",
    "F-0194": "Unfamiliar phrases",
    "F-0206": "One reader, five periods",
    "F-0294": "Locating signs",
    "F-1179": "Ur III word readings",
    "F-1330": "Reader 1.0",
    "F-1372": "Photo swap",
  };
  const highlights = selected.dataset.ref === "L-0022"
    ? points.filter(p => Object.hasOwn(milestones, p.dataset.ref ?? "") && p !== selected && !peers.has(p))
    : [];
  for (const p of [selected, ...visible, ...highlights]) {
    if (graph.querySelectorAll(".annotation").length >= 5) break;
    const label = document.createElement("button");
    label.type = "button";
    label.tabIndex = -1;
    label.className = "annotation" + (p === selected ? " focus" : "");
    const linked = peers.get(p);
    const id = linked?.id ?? p.dataset.ref!;
    const title = linked?.title ?? p.dataset.title!;
    label.onclick = () => {
      if (p === selected) graph.closest("section")!.querySelector<HTMLAnchorElement>(".results a")!.click();
      else select(id);
    };
    label.textContent = milestones[id] ?? title;
    label.setAttribute("aria-label", title);
    graph.append(label);
    if (!place(p,label,graph,avoid)) label.remove();
  }
}

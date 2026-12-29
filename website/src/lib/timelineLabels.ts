// Fit labels into the empty space around each branch without covering other findings.
interface Box {x: number; y: number; w: number; h: number}
type Mark = HTMLButtonElement;
const overlaps = (a: Box, b: Box) => a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;

function place(target: Mark, label: HTMLElement, graph: HTMLElement, avoid: Box[]) {
  const w = label.offsetWidth, h = label.offsetHeight;
  const cx = target.offsetLeft, cy = target.offsetTop;
  const options: {box: Box; length: number; dx: number; dy: number}[] = [];
  for (let y = 2; y < graph.offsetHeight - h; y += 5) {
    for (let x = 2; x < graph.offsetWidth - w; x += 5) {
      const dx = Math.max(x, Math.min(cx,x + w)) - cx;
      const dy = Math.max(y, Math.min(cy,y + h)) - cy;
      const length = Math.sqrt(dx * dx + dy * dy);
      if (length > 95 || length < 16) continue;
      const box = {x, y, w, h};
      if (!avoid.some(r => overlaps(r,box))) options.push({box, length, dx, dy});
    }
  }
  const chosen = options.sort((a,b) => a.length - b.length)[0];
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

export function drawLabels(graph: HTMLElement, points: Mark[], selected: Mark, peers: Mark[]) {
  graph.querySelectorAll(".annotation").forEach(el => {el.remove();});
  if (!graph.offsetWidth || !graph.closest("section")!.querySelector<HTMLInputElement>(".labels-toggle input")!.checked) return;
  const avoid = points.map(p => ({x:p.offsetLeft-11,y:p.offsetTop-11,w:22,h:22}));
  const visible = peers.filter(p => !p.classList.contains("dim"));
  for (const p of [selected, ...visible]) {
    const label = document.createElement("button");
    label.type = "button";
    label.tabIndex = -1;
    label.className = "annotation" + (p === selected ? " focus" : "");
    label.onclick = () => {
      if (p === selected) graph.closest("section")!.querySelector<HTMLAnchorElement>(".open")!.click();
      else p.click();
    };
    label.textContent = p.dataset.title!;
    graph.append(label);
    if (!place(p,label,graph,avoid)) label.remove();
  }
}

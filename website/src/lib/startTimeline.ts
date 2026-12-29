import { drawLabels } from "./timelineLabels";
import { outcomes } from "./timeline";

type Mark = HTMLButtonElement;
function caption(graph: HTMLElement, pan: HTMLElement) {
  const label = graph.querySelector<HTMLElement>(".caption")!;
  return (point?: Mark) => {
    label.hidden = !point;
    if (!point) return;
    const d = point.dataset;
    label.querySelector("span")!.textContent = [d.when, d.lane, outcomes[d.kind as keyof typeof outcomes]].join(" · ");
    label.querySelector("strong")!.textContent = d.title!;
    const left = pan.scrollLeft;
    const right = left + pan.clientWidth - label.offsetWidth - 30;
    label.style.left = String(Math.max(left, Math.min(point.offsetLeft - label.offsetWidth / 2, right))) + "px";
    const y = point.offsetTop;
    label.style.top = String(y > label.offsetHeight + 20 ? y - label.offsetHeight - 18 : y + 18) + "px";
  };
}

export function startTimeline(root: HTMLElement) {
  const points = Array.from(root.querySelectorAll<Mark>(".point"));
  const edges = Array.from(root.querySelectorAll<SVGPathElement>("path"));
  const pan = root.querySelector<HTMLElement>(".pan")!;
  const graph = root.querySelector<HTMLElement>(".graph")!;
  const tooltip = caption(graph, pan);
  const keys = Array.from(root.querySelectorAll<Mark>("[data-show]"));
  const list = root.querySelector(".connections ol")!;
  const thread = root.querySelector<HTMLElement>(".thread")!;
  const steps = Array.from(root.querySelectorAll<Mark>("[data-step]"));
  const active = (button: Mark) => button.getAttribute("aria-pressed") === "true";
  let current = points.find(active)!;
  let filter = "";
  const visible = () => points.filter(p => !filter || p.dataset.kind === filter);
  function step(direction: number) {
    const choices = visible();
    return choices[choices.indexOf(current) + direction];
  }
  function branch(peer: Mark, mobile = false) {
    const entry = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    const date = document.createElement("time");
    date.dateTime = peer.dataset.date!;
    date.textContent = peer.dataset.when!;
    button.append(date, document.createTextNode(peer.dataset.title!));
    button.onclick = () => {
      select(peer);
      root.querySelector<HTMLAnchorElement>(".open")!.focus({preventScroll:true});
      if (mobile) thread.querySelector("button:disabled")?.scrollIntoView({block: "center"});
    };
    if (mobile) {
      const icon = document.createElement("span");
      icon.className = "mark " + peer.dataset.kind!;
      button.prepend(icon);
      date.textContent = [peer.dataset.when, peer.dataset.lane, outcomes[peer.dataset.kind as keyof typeof outcomes]].join(" · ");
      button.disabled = peer === current;
    }
    button.onmouseenter = () => { tooltip(peer); };
    button.onmouseleave = () => { tooltip(); };
    entry.append(button);
    return entry;
  }
  function detail(point: Mark, related: Mark[]) {
    const d = point.dataset;
    const text = document.getElementById(d.ref!)!.querySelector("[data-result]")!.textContent;
    root.querySelector(".stamp")!.textContent = [d.when, d.lane, outcomes[d.kind as keyof typeof outcomes]].join(" · ");
    root.querySelector("h3")!.textContent = d.title!;
    root.querySelector(".selected p")!.textContent = text;
    const currentLink = root.querySelector<HTMLAnchorElement>("[data-current]")!;
    currentLink.textContent = `${d.ref!} · ${points.indexOf(point) + 1} of ${points.length}`;
    currentLink.setAttribute("aria-label", "Read " + d.ref! + ": " + d.title!);
    currentLink.href = "#" + d.ref!;
    const link = root.querySelector<HTMLAnchorElement>(".open")!;
    link.href = "#" + d.ref!;
    link.textContent = "Read " + d.ref! + " →";
    list.replaceChildren(...related.map(peer => branch(peer)));
    thread.replaceChildren(...points.filter(p => p === current || related.includes(p)).map(peer => branch(peer, true)));
    drawLabels(graph, points, point, related);
  }
  function select(point: Mark) {
    tooltip();
    current = point;
    if (filter !== point.dataset.kind) filter = "";
    const peers = new Set(point.dataset.near!.split(" "));
    for (const p of points) {
      p.classList.toggle("linked", peers.has(p.dataset.ref!));
      p.classList.toggle("dim", filter !== "" && p.dataset.kind !== filter);
      p.setAttribute("aria-pressed", String(p === point));
      p.tabIndex = p === point ? 0 : -1;
    }
    for (const edge of edges) {
      const linked = [edge.dataset.from, edge.dataset.to].includes(point.dataset.ref);
      edge.classList.toggle("lit", linked);
      if (linked) edge.ownerSVGElement!.append(edge);
    }
    for (const key of keys) key.setAttribute("aria-pressed", String(filter === key.dataset.show));
    for (const button of steps) button.disabled = !step(Number(button.dataset.step));
    detail(point, points.filter(p => peers.has(p.dataset.ref!)));
    pan.scrollLeft = point.offsetLeft - pan.clientWidth / 2;
  }
  function navigate(event: KeyboardEvent) {
    const direction: Record<string, number> = {ArrowLeft: -1, ArrowRight: 1};
    const delta = direction[event.key];
    if (!delta) return;
    event.preventDefault();
    const next = step(delta);
    if (next) {
      select(next);
      next.focus();
    }
  }
  for (const p of points) {
    p.onclick = () => {
      select(p);
      if (thread.offsetWidth) tooltip(p);
    };
    p.onkeydown = navigate;
    p.onmouseenter = () => { tooltip(p); };
    p.onmouseleave = () => { tooltip(); };
    p.onfocus = () => { if (p.matches(":focus-visible")) tooltip(p); };
    p.onblur = () => { tooltip(); };
  }
  for (const key of keys) {
    key.onclick = () => {
      filter = active(key) ? "" : key.dataset.show!;
      const distance = (p: Mark) => Math.abs(points.indexOf(p) - points.indexOf(current));
      const nearest = visible().sort((a,b) => distance(a) - distance(b));
      select(nearest[0] ?? current);
    };
  }
  for (const button of steps) button.onclick = () => { select(step(Number(button.dataset.step))!); };
  const refresh = () => { drawLabels(graph, points, current, points.filter(p => p.classList.contains("linked"))); };
  new ResizeObserver(() => {
    pan.scrollLeft = current.offsetLeft - pan.clientWidth / 2;
    refresh();
  }).observe(pan);
  root.querySelector(".labels-toggle input")!.addEventListener("change", refresh);
  select(current);
}

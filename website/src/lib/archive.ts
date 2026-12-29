import { matchesTerms, searchTerms, type Notebook, type Finding } from "./notebook";

interface RecordEntry {
  id: string;
  title: string;
  date: string;
  topic?: string;
  summary?: Finding;
  methods?: string;
  citations?: {id:string;title:string}[];
  decision: string;
  evidence: string;
  status: string;
  successor: string | null;
  cards: string[];
  related: string[];
  models: string[];
  runs: string[];
  sets: string[];
  periods: string[];
}
export interface Archive {
  version: 1;
  findings: RecordEntry[];
  studies: { id: string; title: string }[];
}

export const outcomes = {
  positive: "Improved", negative: "Setbacks", mixed: "Tradeoff", inconclusive: "Inconclusive", unclassified: "Unclassified",
};

export function unifyArchive(archive: Archive, book: Notebook, topics: Record<string,string>, reports: Set<string>): Archive {
  if (archive.version !== 1 || !archive.findings.length || book.version !== 1 || !book.findings.length)
    throw new Error("Incomplete research archive");
  const records = new Map(archive.findings.map(f => [f.id, f]));
  const titles = new Map(book.literature.map(s => [s.id, s.title]));
  const supplements = new Map([["F-1372", "F-1367"], ["F-1383", "F-1367"], ["F-1333", "F-1331"]]);
  for (const f of book.findings) {
    let r = records.get(f.id);
    if (!r) {
      r = {id:f.id, date:f.date, title:f.title, status:"current", decision:"", evidence:"", successor:null,
        cards:[], related:[], periods:[], models:[], sets:[], runs:[]};
      records.set(f.id, r);
    }
    r.summary = f;
    r.related = [...new Set([...r.related, ...f.related])];
    r.citations = f.sources.map(id => ({id,title:titles.get(id)!}));
    const methods = reports.has(f.id) ? f.id : supplements.get(f.id);
    if (methods && reports.has(methods)) r.methods = methods;
  }
  for (const f of records.values()) f.topic = topics[f.id]!;
  return {...archive, findings:[...records.values()]};
}

const pageSize = 8;
const compact = new Intl.DateTimeFormat("en-GB", { day:"numeric", month:"short", timeZone:"UTC" });
const full = new Intl.DateTimeFormat("en-GB", { day:"numeric", month:"short", year:"numeric", timeZone:"UTC" });
const when = (date: string) => compact.format(Date.parse(date));
const count = (n: number) => n.toLocaleString("en-US") + (n === 1 ? " finding" : " findings");

function el<K extends keyof HTMLElementTagNameMap>(tag: K, text = "", cls = "") {
  const node = document.createElement(tag);
  node.textContent = text;
  if (cls) node.className = cls;
  return node;
}
function link(text: string, href: string) {
  const a = el("a", text);
  a.href = href;
  return a;
}

function heading(f: RecordEntry, back: string) {
  const go = link("← All results", back);
  go.className = "return";
  const line = el("div", "", "eyebrow");
  line.append(el("time", full.format(Date.parse(f.date))));
  if (f.summary) line.append(el("span", outcomes[f.summary.outcome]));
  line.append(link(f.id, "#" + f.id));
  const parts: HTMLElement[] = [go, line];
  if (f.successor || f.status === "superseded") {
    const correction = el("p", "Superseded", "correction");
    if (f.successor) {
      correction.append(" by ", link(f.successor, "#" + f.successor));
    }
    parts.push(correction);
  }
  const s = f.summary;
  parts.push(el("h2", s?.title ?? f.title));
  if (s) {
    parts.push(el("p", s.hypothesis), el("p", s.result), el("p", s.implication, "decision"));
  }
  if (f.methods) parts.push(link("Methods and measurements", "/research/" + f.methods + "/"));
  return parts;
}

function evidence(f: RecordEntry) {
  const parts: HTMLElement[] = [];
  const decision = f.status === "superseded" ? f.decision.replace(/^Superseded\.\s*/u,"") : f.decision;

  if (f.evidence) {
    parts.push(el("h3", "Evidence"));
    for (const para of f.evidence.split(/\n\s*\n/u)) parts.push(el("p", para));
  }
  if (decision && decision !== f.title && decision !== f.summary?.implication) {
    if (f.summary) parts.push(el("h3", "Decision"));
    parts.push(el("p", decision, f.summary ? "" : "decision"));
  }
  if (f.citations?.length) {
    parts.push(el("h3", "Literature"));
    for (const c of f.citations) {
      const p = el("p");
      p.append(link(c.title, "/research/literature/#" + c.id));
      parts.push(p);
    }
  }
  return parts;
}

function detail(f: RecordEntry, records: Map<string, RecordEntry>, studies: Map<string,string>, back: string) {
  const parts = heading(f, back);
  const refs = (heading: string, links: [string, string, string][]) => {
    if (!links.length) return;
    parts.push(el("h3", heading));
    for (const [id, label, title] of links) {
      const row = el("div", "", "crossref");
      row.append(el("span", label), link(title, "#" + id));
      parts.push(row);
    }
  };
  refs(f.cards.length > 1 ? "Studies" : "Study", f.cards.map(id => [id, id, studies.get(id) ?? id]));
  parts.push(...evidence(f));
  const related = f.related.map(id => records.get(id)).filter(r => r !== undefined);
  refs("Related findings", related.map(r => [r.id, r.id, when(r.date) + " · " + (r.summary?.title ?? r.title)]));
  const details = el("details"), list = el("dl");
  for (const [label, items] of [["Periods",f.periods],["Models",f.models],["Sets",f.sets],["Runs",f.runs]] as const) {
    if (items.length) list.append(el("dt", label), el("dd", items.join(" · ")));
  }
  if (list.childElementCount) {
    details.append(el("summary", "Experiment details"), list);
    parts.push(details);
  }
  return parts;
}

// Keep the bars in place as the result set changes, including days with no entries.
function histogram(root: HTMLElement, days: string[], choose: (date: string) => void) {
  const panel = root.querySelector<HTMLElement>(".activity")!;
  const note = root.querySelector<HTMLElement>("#day")!;
  let selected = "";
  function caption(date: string) {
    note.textContent = date || selected || when(days[0]!) + " – " + full.format(Date.parse(days.at(-1)!));
  }
  const buttons = days.map((d, i) => {
    const b = el("button");
    b.type = "button";
    if ((i % 7 === 0 && i + 3 < days.length) || i === days.length - 1) b.append(el("time", when(d)));
    b.onclick = () => { choose(d); };
    b.onfocus = b.onmouseenter = () => { caption(b.title); };
    b.onblur = b.onmouseleave = () => { caption(""); };
    panel.append(b);
    return b;
  });
  return (rows: RecordEntry[], active: string, first: string | undefined) => {
    const totals = new Map<string,number>();
    for (const f of rows) totals.set(f.date, (totals.get(f.date) ?? 0) + 1);
    const peak = Math.max(1, ...totals.values());
    selected = "";
    buttons.forEach((b,i) => {
      const d = days[i]!;
      const n = totals.get(d) ?? 0;
      b.disabled = !n && d !== active;
      b.style.setProperty("--h", String(n * 100 / peak) + "%");
      b.title = when(d) + " · " + count(n);
      b.setAttribute("aria-label", b.title);
      b.setAttribute("aria-pressed", String(d === active));
      if (d === active) selected = when(d);
    });
    caption("");
    const target = buttons[days.indexOf(active || first || "")];
    if (target && panel.scrollWidth > panel.clientWidth) panel.scrollLeft = target.offsetLeft - panel.clientWidth / 2;
  };
}

interface State {topic:string; outcome:string; methods:boolean; q: string; study: string; day: string; page: number; id: string}
function address(state: State) {
  const params = new URLSearchParams();
  if (state.topic) params.set("topic", state.topic);
  if (state.outcome) params.set("outcome", state.outcome);
  if (state.methods) params.set("methods", "1");
  if (state.q) params.set("q", state.q);
  if (state.study) params.set("study", state.study);
  if (state.day) params.set("day", state.day);
  if (state.page > 1) params.set("page", String(state.page));
  return location.pathname + (params.size ? "?" + params.toString() : "") + (state.id ? "#" + state.id : "");
}

export function startArchive(root: HTMLElement, data: Archive) {
  const studies = new Map(data.studies.map(s => [s.id, s.title]));
  const ordered = data.findings.sort((a,b) => b.date.localeCompare(a.date) || b.id.localeCompare(a.id));
  const records = new Map(ordered.map(f => [f.id,f]));
  const index = ordered.map(f => searchTerms([
    f.topic,f.summary?.title,f.summary?.hypothesis,f.summary?.result,f.summary?.implication,
    ...(f.citations ?? []).map(c => c.title),
    f.id,f.date,f.title,f.decision,f.evidence,...f.cards,...f.cards.map(id => studies.get(id)),
    ...f.models,...f.sets,...f.periods,...f.runs,
  ].join(" ")).join(" "));
  const input = root.querySelector<HTMLInputElement>('[type="search"]')!;
  const topic = root.querySelector<HTMLSelectElement>('[name="topic"]')!;
  const outcome = root.querySelector<HTMLSelectElement>('[name="outcome"]')!;
  const methods = root.querySelector<HTMLInputElement>('[name="methods"]')!;
  const article = root.querySelector("article")!;
  const list = root.querySelector<HTMLElement>("#list")!;
  const paging = root.querySelector<HTMLElement>("#paging")!;
  const scope = root.querySelector<HTMLElement>("#scope")!;
  const spread = root.querySelector<HTMLElement>(".spread")!;
  const status = root.querySelector<HTMLElement>("#count")!;
  const days: string[] = [];
  for (let d = Date.parse(ordered.at(-1)!.date); d <= Date.parse(ordered[0]!.date); d += 86400000) {
    days.push(new Date(d).toISOString().slice(0,10));
  }
  const bars = histogram(root, days, day => {
    const state = read();
    navigate(address({ ...state, day: state.day === day ? "" : day, id:"", page:1 }));
  });

  function read(): State {
    const hash = location.hash.slice(1);
    const params = new URLSearchParams(location.search);
    if (studies.has(hash)) return { topic:"",outcome:"",methods:false,q:"",study:hash,day:"",page:1,id:"" };
    return { topic:params.get("topic") ?? "", outcome:params.get("outcome") ?? "", methods:params.get("methods")==="1",
      q: params.get("q") ?? "", study: params.get("study") ?? "", day: params.get("day") ?? "",
      id:hash, page: Math.max(1, Number.parseInt(params.get("page") ?? "", 10) || 1) };
  }
  function showList(state:State, batch:RecordEntry[], current:RecordEntry|undefined, page:number, pages:number) {
    list.replaceChildren();
    for (const f of batch) {
      const a = link("", address({ ...state, id:f.id, page:1 }));
      a.append(el("span", [when(f.date), f.id, f.topic, f.status === "superseded" ? "Superseded" : ""].filter(Boolean).join(" · "), "meta"),
        el("span", f.summary?.title ?? f.title, "title"));
      if (current === f) a.setAttribute("aria-current","true");
      list.append(a);
    }
    paging.replaceChildren();
    if (pages > 1) {
      const pageLink = (text: string, n: number) => link(text,address({ ...state, page:n, id:"" }));
      paging.append(page > 1 ? pageLink("← Newer", page-1) : el("span"), el("span", String(page)+" / "+String(pages)),
        page < pages ? pageLink("Older →",page+1) : el("span"));
    }
  }
  function render() {
    const state = read();
    input.value = state.q;
    topic.value = state.topic;
    outcome.value = state.outcome;
    methods.checked = state.methods;
    const terms = searchTerms(state.q);
    const query = state.q.trim().toUpperCase();
    const exactId = /^[FL]-\d{4}$/.test(query);
    const rows = ordered.filter((f,i) => (!state.study || f.cards.includes(state.study)) &&
      (!state.topic || f.topic === state.topic) && (!state.methods || !!f.methods) &&
      (!state.outcome || (f.summary?.outcome ?? "unclassified") === state.outcome) &&
      (exactId ? f.id === query : matchesTerms(index[i]!, terms)));
    bars(rows, state.day, rows.find(r => r.id === state.id)?.date ?? rows[0]?.date);
    const filtered = state.day ? rows.filter(f => f.date === state.day) : rows;
    const at = filtered.findIndex(f => f.id === state.id);
    const pages = Math.max(1, Math.ceil(filtered.length / pageSize));
    const page = at >= 0 ? Math.floor(at / pageSize) + 1 : Math.min(pages, state.page);
    const batch = filtered.slice((page-1)*pageSize, page*pageSize);
    const current = state.id ? records.get(state.id) : batch[0];
    const back = address({ ...state, id:"", page });
    status.textContent = state.id && !current ? "Finding unavailable" : filtered.length ? count(filtered.length) : "No matching findings";
    scope.replaceChildren();
    if (state.study) scope.append(el("strong", state.study + " · " + (studies.get(state.study) ?? "Unknown study")),
      link("All studies", address({ ...state, study:"", id:"", page:1 })));
    showList(state, batch, current, page, pages);
    spread.classList.toggle("opened", !!state.id && !!current);
    article.hidden = !current;
    article.replaceChildren(...(current ? detail(current, records, studies, back) : []));
  }
  function navigate(href: string) {
    history.pushState(null,"",href);
    render();
  }
  root.addEventListener("click", event => {
    const a = event.target instanceof Element ? event.target.closest("a") : null;
    if (a?.origin !== location.origin || a.pathname !== location.pathname || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    // Study and evidence cross-references start a new view, independent of active filters.
    navigate(a.getAttribute("href")!.startsWith("#") ? location.pathname + a.hash : a.href);
    const destination = read().id ? article : list.querySelector("a");
    destination?.focus({preventScroll:true});
    if (spread.getBoundingClientRect().top < 0) spread.scrollIntoView();
  });
  for (const control of [topic, outcome, methods]) control.addEventListener("change", () => {
    navigate(address({ ...read(), topic:topic.value, outcome:outcome.value, methods:methods.checked, id:"", page:1 }));
  });
  input.addEventListener("input", () => {
    history.replaceState(null,"",address({ ...read(), q:input.value, id:"", page:1 }));
    render();
  });
  root.querySelector("#reset")!.addEventListener("click", () => {
    navigate(location.pathname);
    input.focus();
  });
  window.addEventListener("popstate", render);
  render();
}

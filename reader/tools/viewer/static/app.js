// Tablet Run Viewer: plain JS, no build step. Five tabs (GROUPS), some with pages of their own (the second row):
//   Explorer  #explore?run=R&pid=P&cmp=R2  model output vs photo and gold, sign diff from the project scorer
//             #review?run=R&pid=P          line-by-line accept / reject / edit / add, saved to corrections/
//   Results   #results                     each set's read of record and every run's scores (was Runs + Headlines)
//   Training  #training?models=A,B         static/dash.js
//   Corpus    #corpus (pivot), #tablet?id= (a text's card)                     static/dash.js
//   Notebook  #work (queue), #ideas?id=, #findings?id=                         static/dash.js
// Old links: #overview and #headlines open #results, #curves opens #training. IDEAS I-246, I-304, I-333.
"use strict";

const $ = (s, el = document) => el.querySelector(s);
// escaping, the confidence colours and the photo marks: static/shared.js (IDEAS I-495)
const { esc, confColor, confInk, rampCss, confLegend, positionsNote, faceBoxes, signPaths } = ViewerShared;
const fmt = (v, d = 3) => (v == null || Number.isNaN(v) ? "—" : Number(v).toFixed(d).replace(/^0\./, "."));
// A 202 answer is the registry being built (tools/viewer/regstore.py): the header says how far it is, and the request
// is asked again every second until it is answered; the page keeps what it already shows.
const BUILDING = new Map();     // request id -> progress message
let buildingSeq = 0;
function showBuilding() {
  const el = $("#building"), msgs = [...BUILDING.values()];
  if (!el) return;
  el.classList.toggle("hidden", !msgs.length);
  el.textContent = msgs.length ? msgs[msgs.length - 1] : "";
  el.title = msgs.length ? "the registry tables this page needs are being built in the background; the page fills in when they are ready" : "";
}
const sleep = (ms) => new Promise((ok) => setTimeout(ok, ms));
// A read belongs to the navigation it was made in (route() counts them: ROUTE_SEQ). Its answer arriving after another
// navigation is dropped: the promise never settles, so no page's late answer draws over the page now shown, and a
// 202 poll of a page left behind stops (2026-12-02: the corpus pivot, polled while the registry built its table,
// drew the corpus explorer over whatever tab was open a minute later). A write (any method but GET) always settles,
// and so does a read made with { anyNav: true }: background data that outlives a navigation and draws only where its
// page is shown (the tablet list's registry filters, the Results page's pending run metrics).
const DROPPED = () => new Promise(() => {});
const api = async (path, opt, { anyNav = false } = {}) => {
  const id = ++buildingSeq, nav = ROUTE_SEQ, read = !opt || !opt.method || opt.method === "GET";
  const left = () => read && !anyNav && nav !== ROUTE_SEQ;
  try {
    for (;;) {
      const r = await fetch(path, opt);
      const j = await r.json().catch(() => ({}));
      if (left()) return DROPPED();
      if (r.status === 202 && j.building) {
        BUILDING.set(id, j.building.message); showBuilding();
        await sleep(1000);
        if (left()) return DROPPED();
        continue;
      }
      if (!r.ok) throw Object.assign(new Error(j.error || r.statusText), { status: r.status });
      return j;
    }
  } finally { if (BUILDING.delete(id)) showBuilding(); }
};
const lsGet = (k, d) => { try { return localStorage.getItem(k) ?? d; } catch { return d; } };
const lsSet = (k, v) => { try { localStorage.setItem(k, v); } catch { /* private mode */ } };


const S = {
  view: "explore", runs: [], runInfo: {}, run: null, cmp: "", pid: null,
  tablets: [], sort: lsGet("sort", "pid"), filter: lsGet("filter", "all"), lowThr: Number(lsGet("lowThr", "0.5")), q: "",
  issueFilt: lsGet("issueFilt", "all"), kindFilt: lsGet("kindFilt", "all"),
  genreFilt: lsGet("genreFilt", "all"), objFilt: lsGet("objFilt", "all"), registry: null,  // the registry (cuneiform.registry, via /api/tablets)
  data: null, cmpData: null, overlay: null, opacity: 1, colour: lsGet("colour", "diff"),   // read through colourNow
  vocab: null, vocabSet: null, corr: null, progress: null, cursor: 0, showGold: lsGet("showGold", "0") === "1",
  reviewer: lsGet("reviewer", ""), editing: null, hl: null,
  chg: null, showChg: lsGet("showChg", "1") === "1", textView: ["signs", "translit", "both"].includes(lsGet("textView", "translit")) ? lsGet("textView", "translit") : "translit", uni: lsGet("uni", "1") === "1",
  atfOpen: lsGet("atfOpen", "0") === "1",   // the ATF edition panel under the reading
  allRuns: false, showArchived: false, resOpen: false, // archived sets: no read of record; none of the three is remembered
  // show every run, not only the best of each evaluation set; never remembered: a page left on "all"
  // made every later visit compute every run (minutes)
  ovData: null, ov: { open: new Set(), sort: lsGet("ov:sort", "run"), dir: Number(lsGet("ov:dir", "1")), group: lsGet("ov:group", "1") === "1", set: lsGet("ov:set", "all"), q: "" },
};

// ------------------------------------------------------------------ routing
// tab -> its pages [view, label] (the second row when there are several); a view's tab lights up for all its pages
const GROUPS = {
  explore: [["explore", "Read"], ["review", "Review"]],
  results: [["results", "Results"]],
  training: [["training", "Training"]],
  corpus: [["corpus", "Pivot"], ["tablet", "Text card"]],
  notebook: [["work", "Queue"], ["ideas", "Ideas"], ["findings", "Findings"]],
};
const GROUP_OF = Object.fromEntries(Object.entries(GROUPS).flatMap(([g, vs]) => vs.map(([v]) => [v, g])));
const OLD_VIEWS = { overview: "results", headlines: "results", curves: "training" };   // old links keep working
function parseHash() {
  const [v, qs] = location.hash.replace(/^#/, "").split("?");
  const p = new URLSearchParams(qs || "");
  return { view: GROUP_OF[v] ? v : "explore", old: OLD_VIEWS[v] ? v : null, run: p.get("run"), pid: p.get("pid"), cmp: p.get("cmp") || "", params: p };
}
function subnavHref(v) {
  if ((v === "explore" || v === "review") && S.run) return `#${v}?run=${encodeURIComponent(S.run)}${S.pid ? `&pid=${encodeURIComponent(S.pid)}` : ""}`;
  return "#" + v;
}
function renderNav() {
  const g = GROUP_OF[S.view];
  document.querySelectorAll("#tabs a").forEach((a) => {
    a.classList.toggle("on", a.dataset.group === g);
    a.classList.toggle("hidden", !!CONFIG.groups && !CONFIG.groups.includes(a.dataset.group));
  });
  const sep = $("#tabs .tabsep"); if (sep) sep.classList.toggle("hidden", !!CONFIG.groups);
  const sub = $("#subnav"), pages = GROUPS[g] || [];
  sub.classList.toggle("hidden", pages.length < 2);
  sub.innerHTML = pages.length < 2 ? "" : pages.map(([v, l]) => `<a href="${subnavHref(v)}" class="${v === S.view ? "on" : ""}">${esc(l)}</a>`).join("")
    ;
}
// the server's configuration (/api/config): which tabs it serves (a lite viewer: the Explorer only, IDEAS I-333)
const CONFIG = { groups: null, lite: false };

// The lite viewer's words (IDEAS I-383): the one map from the research viewer's terms to plain ones, applied to every
// text and tooltip the page shows when the server runs --lite (liteWatch: a MutationObserver over the page, so no
// render path is missed). Longer phrases come first.
const LITE_WORDS = [
  [/\bModel vs gold\b/g, "Reading"],
  [/\bhas gold\b/g, "has a published transliteration"],
  [/\bwith gold\b/g, "with a published transliteration"],
  [/\bno gold\b/g, "no published transliteration"],
  [/\bGold\b/g, "Published transliteration"],
  [/\bgold\b/g, "published transliteration"],
  [/\b(?:eBL )?DETR (?:sign )?(?:boxes|detector)\b/g, (m) => (m.endsWith("detector") ? "sign detector" : "signs found")],
  [/\bface model \(FaceCTC\)/g, "sign reader"],
  [/\bFaceCTC\b/g, "sign reader"],
  [/\(runs with words(?:: add_words\.py, or an edition\.json)?\)/g, "(reads with words)"],
  [/\bc (\d?\.\d+)\b/g, (_m, v) => `model score ${Number(v).toFixed(2)}`],
];
function liteText(t) {
  let out = t;
  for (const [re, to] of LITE_WORDS) out = out.replace(re, to);
  return out;
}
function liteNode(n) {
  if (n.nodeType === Node.TEXT_NODE) {
    const t = liteText(n.nodeValue);
    if (t !== n.nodeValue) n.nodeValue = t;
    return;
  }
  if (n.nodeType !== Node.ELEMENT_NODE) return;
  const all = [n, ...n.querySelectorAll("[title]")];
  for (const el of all) if (el.title) { const t = liteText(el.title); if (t !== el.title) el.title = t; }
  const w = document.createTreeWalker(n, NodeFilter.SHOW_TEXT);
  for (let x = w.nextNode(); x; x = w.nextNode()) liteNode(x);
}
function liteWatch() {
  liteNode(document.body);
  new MutationObserver((ms) => {
    for (const m of ms) {
      if (m.type === "attributes") liteNode(m.target);
      else if (m.type === "characterData") liteNode(m.target);
      else m.addedNodes.forEach(liteNode);
    }
  }).observe(document.body, { childList: true, subtree: true, characterData: true, attributes: true, attributeFilter: ["title"] });
}
function setHash(replace = false) {
  const p = new URLSearchParams();
  if (S.run) p.set("run", S.run);
  if (S.pid) p.set("pid", S.pid);
  if (S.view === "explore" && S.cmp) p.set("cmp", S.cmp);
  const h = `#${S.view}?${p}`;
  if (location.hash === h) return false;
  if (replace) history.replaceState(null, "", h);
  else location.hash = h; // fires hashchange -> route()
  return true;
}
window.addEventListener("hashchange", () => route().catch((e) => toast(e.message)));

// Each route() is one navigation; a newer one (the run picker changed again, a link) supersedes it: after every await
// an older one stops (ROUTE_SEQ), so a slow answer for the run left behind never draws over the run picked (IDEAS I-351:
// picking a run whose tablet list took seconds to score left the old run on screen, then a stale route could bring
// it back).
let ROUTE_SEQ = 0;
async function route() {
  const seq = ++ROUTE_SEQ, stale = () => seq !== ROUTE_SEQ;
  if (!CONFIG.loaded) {
    Object.assign(CONFIG, await api("/api/config"), { loaded: true });
    if (CONFIG.lite) { document.body.classList.add("lite"); liteWatch(); }
  }
  if (stale()) return;
  const h = parseHash();
  if (h.old) return location.replace(location.hash.replace(new RegExp("^#" + h.old), "#" + OLD_VIEWS[h.old]));
  if (CONFIG.groups && !CONFIG.groups.includes(GROUP_OF[h.view])) return location.replace("#explore");
  const runChanged = h.run && h.run !== S.run;
  S.view = h.view;
  renderNav();
  document.body.classList.toggle("ov-mode", S.view === "results" || DASH_VIEWS.includes(S.view));
  if (DASH_VIEWS.includes(S.view)) return renderDash(S.view, h.params);   // static/dash.js (IDEAS I-246)
  if (S.view === "results") return renderResults();
  if (!S.runs.length || (h.run && !S.runInfo[h.run])) {       // first visit, or a run made since the list was read
    const j = await api("/api/runs");
    if (stale()) return;
    S.runs = j.runs; S.runsDir = j.runs_dir;
    S.runs.forEach((r) => (S.runInfo[r.run] = r));
  }
  // no run to show (an empty runs folder, a portable home with no reads yet): say so and where it looked; never ask
  // for a tablet list without a run (/api/tablets/null)
  if (!S.runs.length) { S.run = null; S.tablets = []; S.tabletsRun = null; return renderNoRuns(); }
  if (h.run && !S.runInfo[h.run]) toast(`no run ${h.run} in the runs folder: showing ${S.run || pickDefaultRun()}`, { sticky: true });
  S.run = h.run && S.runInfo[h.run] ? h.run : S.run || pickDefaultRun();
  if (!S.run) return renderIncompleteReads();
  S.cmp = h.cmp && S.runInfo[h.cmp] ? h.cmp : "";
  if (runChanged || !S.tablets.length || S.tabletsRun !== S.run) {
    // the old run's view goes at once: the new run's tablet list can take seconds (its tablets scored the first time)
    S.data = null; S.overlay = null;
    $("#main").innerHTML = CONFIG.lite ? `<p class="pad muted">Loading ${esc(S.run)}…</p>`
      : `<p class="pad muted">Loading ${esc(S.run)}: its tablet list${S.runInfo[S.run]?.n_tablets ? ` (${S.runInfo[S.run].n_tablets} tablets)` : ""}… the first visit to a run scores its tablets (seconds); later ones are cached.</p>`;
    if ($("#runSel")) $("#runSel").value = S.run;
    if (!(await loadTablets(S.run)) || stale()) return;
  }
  const prevPid = S.pid;
  const pidFound = !h.pid || S.tablets.some((t) => t.pid === h.pid);
  S.pid = h.pid && pidFound ? h.pid : S.pid && S.tablets.some((t) => t.pid === S.pid) ? S.pid : (visibleTablets()[0] || {}).pid;
  if (!pidFound) toast(`${h.pid} is not in ${S.run}: showing ${S.pid || "no tablet (Find or the filters hide them all)"}`, { sticky: true });   // a link's tablet is never swapped silently
  if (S.pid !== prevPid || runChanged) S.cursor = 0;
  setHash(true);
  renderNav();
  renderSide();
  await loadTablet();
}
function pickDefaultRun() {   // a headline run (viewer_core.group_runs "headline"): Ur III test150's, else the first;
  const cur = S.runs.filter((r) => r.headline);      // whatever the toggle says: the default is a headline run
  if (everyRun()) return newestRun();                // the lite viewer, a portable home (IDEAS I-388): the latest read
  return ((cur.find((r) => r.set === "ur3-t150") || cur[0] || S.runs[0] || {}).run) ?? null;
}
function newestRun() {
  return S.runs.filter((r) => !r.read_issue).sort(newestFirst)[0]?.run ?? null;
}
function renderIncompleteReads() {
  $("#side").innerHTML = "";
  const links = shownRuns().map((r) => `<li><a href="#explore?run=${encodeURIComponent(r.run)}">Inspect ${esc(r.run)}</a> — ${esc(r.read_issue)}</li>`);
  $("#main").innerHTML = `<div class="pad"><h2>These reads may be incomplete</h2>
    <p>These folders contain predictions. Check the reader's terminal output before using them.
    Reload when the read finishes.</p><ul>${links.join("")}</ul></div>`;
}
// The Explorer with no run at all: the runs folder the server reads (/api/runs runs_dir) and how a run gets there
function renderNoRuns() {
  $("#side").innerHTML = "";
  const where = S.runsDir ? ` in <code>${esc(S.runsDir)}</code>` : "";
  $("#main").innerHTML = CONFIG.lite
    ? `<div class="pad"><p>No reads yet${where}.</p><p class="muted">Read a tablet with <code>uv run --no-sync cuneiform read &lt;photo or P-number&gt; --period &lt;period&gt;</code>, then reload this page.</p></div>`
    : `<div class="pad"><p>No runs${where}.</p><p class="muted">A run is a folder with its predictions (<code>tablets/&lt;pid&gt;/pred.json</code>). If this is not the runs folder you meant, start the viewer with <code>CUNEIFORM_RUNS</code> set to it; if it is, check that this page comes from the server you started (its window prints the runs folder).</p></div>`;
}

// ------------------------------------------------------------------ tablet list
async function loadTablets(run = S.run) {       // false when another run was picked meanwhile (its list is not this one)
  if (!run) throw new Error("no run to list");   // route gates this; never /api/tablets/null
  const j = await api(`/api/tablets/${encodeURIComponent(run)}`);
  if (run !== S.run) return false;
  S.tablets = j.tablets;
  S.registry = j.registry || null;
  S.tabletsRun = S.run;
  S.listN = 0;
  await loadProgress();
  if (run !== S.run) return false;
  if (S.registry && S.registry.building) annotateLater(S.run);
  return true;
}
// the list is shown at once; its issue and kind filters come when the registry tables are built (a 202 is not waited for)
async function annotateLater(run) {
  for (let i = 0; i < 600 && S.run === run && S.registry && S.registry.building; i++) {
    BUILDING.set("tablets", S.registry.message); showBuilding();
    await sleep(2000);
    if (S.run !== run) break;
    const j = await api(`/api/tablets/${encodeURIComponent(run)}`, undefined, { anyNav: true }).catch(() => null);
    if (!j || S.run !== run) break;
    if (!(j.registry && j.registry.building)) {
      const at = new Map(j.tablets.map((t) => [t.pid, t]));
      S.tablets = S.tablets.map((t) => ({ ...t, ...(at.get(t.pid) || {}) }));
      S.registry = j.registry;
      if (S.view === "explore" || S.view === "review") renderSide();
    } else S.registry = j.registry;
  }
  if (BUILDING.delete("tablets")) showBuilding();
}
async function loadProgress() {
  S.progress = await api(`/api/progress/${encodeURIComponent(S.run)}`).catch(() => null);
}
function visibleTablets() {
  let t = S.tablets.slice();
  const f = S.filter;
  if (f === "gold") t = t.filter((x) => x.has_gold);
  if (f === "nogold") t = t.filter((x) => !x.has_gold);
  if (f === "low") t = t.filter((x) => x.mean_conf != null && x.mean_conf < S.lowThr);
  if (f === "nosigns") t = t.filter((x) => x.n_lines === 0);   // no predicted line (unreadNote says the same)
  if (f === "unreviewed") t = t.filter((x) => !(S.progress?.per_tablet?.[x.pid]));
  if (f === "reviewed") t = t.filter((x) => S.progress?.per_tablet?.[x.pid]);
  if (S.registry?.available) {   // without the registry the rows carry no issues / text_kind: the filters are off
    const i = S.issueFilt, k = S.kindFilt;
    if (i === "any") t = t.filter((x) => x.issues.length);
    else if (i === "none") t = t.filter((x) => !x.issues.length);
    else if (i !== "all") t = t.filter((x) => x.issues.some((e) => e.kind === i));
    if (k === "unknown") t = t.filter((x) => x.text_kind == null);
    else if (k !== "all") t = t.filter((x) => x.text_kind === k);
    if (S.genreFilt !== "all") t = t.filter((x) => (x.genre ?? "(not labelled)") === S.genreFilt);
    if (S.objFilt !== "all") t = t.filter((x) => (x.object ?? "(not labelled)") === S.objFilt);
  }
  if (S.q) t = t.filter((x) => x.pid.toLowerCase().includes(S.q.toLowerCase()));
  const num = (v, d) => (v == null ? d : v);
  const by = {
    pid: (a, b) => a.pid.localeCompare(b.pid),
    f1_asc: (a, b) => num(a.f1, 9) - num(b.f1, 9),
    f1_desc: (a, b) => num(b.f1, -9) - num(a.f1, -9),
    conf_asc: (a, b) => num(a.mean_conf, 9) - num(b.mean_conf, 9),
    conf_desc: (a, b) => num(b.mean_conf, -9) - num(a.mean_conf, -9),
    exp_desc: (a, b) => num(b.exp_err, -9) - num(a.exp_err, -9),
  }[S.sort] || ((a, b) => a.pid.localeCompare(b.pid));
  return t.sort(by);
}

// Runs come grouped by evaluation set (viewer_core.group_runs: same tablets = same set). By default only the headline
// runs are listed (group_runs "headline": the reads of record of the README headline rows, cuneiform.records; IDEAS
// I-368), plus the open run and the comparison run so links never break (the picker then says the open run is outside
// the headline set). "show all runs" lists every run; sets with no read of record ("archived") need "show sets with no
// read of record" too. Neither choice is remembered. A portable home (every run read by `cuneiform read`, marked by
// its portable.json: viewer_core.list_runs "portable") has no reads of record to choose among: every run is listed
// and neither toggle is shown (IDEAS I-388).
const setOrder = (a, b) => (a.startsWith("_") - b.startsWith("_")) || a.localeCompare(b);
// a read made with a provisional checkpoint (cuneiform setup --provisional, IDEAS I-518): marked wherever it is listed
const provTag = (r) => (r.provisional ? `[PROVISIONAL ${esc(r.provisional)}] ` : "");
const portableHome = () => S.runs.length > 0 && S.runs.every((r) => r.portable);
// The lite viewer (IDEAS I-383) and a portable home list every run, newest first, with no toggle
const everyRun = () => CONFIG.lite || portableHome();
const newestFirst = (a, b) => (b.written || "").localeCompare(a.written || "") || a.run.localeCompare(b.run);
// The backlog reads (about.json role "drafts", jobs.backlogread): one picker group of their own, listed by default
const DRAFTS = "drafts: backlog reads, no gold";
const isDraft = (r) => r.role === "drafts";
const pickerGroup = (r) => (isDraft(r) ? DRAFTS : r.set);
function shownRuns(keep = []) {
  const every = portableHome();
  if (CONFIG.lite) return S.runs.slice().sort(newestFirst);
  return S.runs.filter((r) => keep.includes(r.run) || every || isDraft(r) || (S.allRuns ? (S.showArchived || !r.archived) : r.headline))
    .sort((a, b) => isDraft(a) - isDraft(b) || setOrder(a.set || "", b.set || "") || (a.rank ?? 0) - (b.rank ?? 0) || a.run.localeCompare(b.run));
}
function runOptions(sel, withNone) {
  if (CONFIG.lite) {        // one list, newest first: name, tablets, when it was read
    const opts = shownRuns().map((r) => `<option value="${esc(r.run)}"${r.run === sel ? " selected" : ""}>${r.read_issue ? "[Check run] " : ""}${provTag(r)}${esc(r.run)} · ${r.n_tablets} tablet${r.n_tablets === 1 ? "" : "s"}${r.written ? " · " + esc(r.written) : ""}</option>`);
    return (withNone ? [`<option value="">— none —</option>`] : []).concat(opts).join("");
  }
  const groups = new Map();
  for (const r of shownRuns([S.run, S.cmp, sel])) {
    if (!groups.has(pickerGroup(r))) groups.set(pickerGroup(r), []);
    groups.get(pickerGroup(r)).push(r);
  }
  const n = (s) => S.runs.filter((r) => pickerGroup(r) === s).length;
  const tip = (r) => r.record ? (RECORD_TAGS[r.record] || [])[1] + " (benchmark/reads_of_record.json)" : r.best ? `the highest-F1 run of ${r.set}${r.set_record ? `; the set's read of record is ${r.set_record}` : ", which has no read of record"}` : `${r.set} · rank ${r.rank + 1}`;
  const opt = (r) => `<option value="${esc(r.run)}"${r.run === sel ? " selected" : ""} title="${esc(tip(r))}">${provTag(r)}${r.record ? `[${esc(r.record === "headline" && !r.readme ? "test record" : RECORD_TAGS[r.record]?.[0] || r.record)}] ` : ""}${esc(r.run)}${r.sign?.f1 != null ? " · F1 " + fmt(r.sign.f1) : ""} · ${r.n_tablets}${r.written ? " · " + esc(r.written) : ""}</option>`;
  const body = [...groups].map(([s, rs]) => `<optgroup label="${esc(s)}${n(s) > rs.length ? ` (${rs.length === 1 ? (rs[0].archived ? "best" : "current") : rs.length + " shown"} of ${n(s)})` : ` (${rs.length})`}">${rs.map(opt).join("")}</optgroup>`);
  return (withNone ? [`<option value="">— none —</option>`] : []).concat(body).join("");
}
function setAllRuns(on) { S.allRuns = on; }
// what the picker lists by default, said on its toggle (IDEAS I-368)
function runToggleLabel() {
  const nHead = S.runs.filter((r) => r.headline).length, nDraft = S.runs.filter(isDraft).length;
  return `headline runs (${nHead})${nDraft ? ` and drafts (${nDraft})` : ""} <span class="muted">· show all ${S.runs.length} runs</span>`;
}

// The tablet list's number (Explore and Review share this list; IDEAS I-368): the tablet's sign F1 when it has one,
// the value the bar draws, the list sorts by and the card leads with; else (no gold, or not scored) its mean sign
// confidence, marked "c" and said in the tooltip, so a confidence is never read as an F1.
function listNumber(t) {
  if (t.f1 != null) return { html: fmt(t.f1), title: `sign F1 ${fmt(t.f1)} (mean sign confidence ${fmt(t.mean_conf, 2)})` };
  if (t.n_lines === 0) return { html: '<span class="warn" style="white-space:nowrap">unread</span>', title: "no signs read: open it to see whether the reader found rows it could not read" };
  if (t.mean_conf == null) return { html: "—", title: "no F1 (no gold) and no sign confidences" };
  return { html: `<span class="muted">c ${fmt(t.mean_conf, 2)}</span>`,
           title: `no F1 (${t.has_gold ? "not scored" : "no gold"}): c = mean sign confidence ${fmt(t.mean_conf, 2)}` };
}
const FILTERS = [["all", "all"], ["gold", "has gold"], ["nogold", "no gold"], ["low", "low confidence"], ["nosigns", "no signs read"], ["unreviewed", "unreviewed"], ["reviewed", "reviewed"]];
// What narrows the list now (remembered choices carry across runs): said beside the count, so a short list is never
// mistaken for a short run
function activeFilters() {
  const out = [];
  if (S.filter !== "all") out.push(`filter: ${(FILTERS.find(([v]) => v === S.filter) || [, S.filter])[1]}`);
  if (S.registry?.available) {
    for (const [k, l] of [["issueFilt", "issue"], ["kindFilt", "kind"], ["genreFilt", "genre"], ["objFilt", "object"]]) if (S[k] !== "all") out.push(`${l}: ${S[k]}`);
  }
  if (S.q) out.push(`Find: ${S.q}`);
  return out;
}
function renderSide() {
  const vt = visibleTablets();
  const per = S.progress?.per_tablet || {};
  const ri = S.runInfo[S.run] || {};
  $("#side").innerHTML = `
    <div class="controls">
      <label>Run <select id="runSel">${runOptions(S.run)}</select></label>
      ${!everyRun() ? `<label class="chk" title="off: the headline runs only (the reads of record of the README headline rows, benchmark/reads_of_record.json), plus the open and compared runs"><input type="checkbox" id="allRuns"${S.allRuns ? " checked" : ""}> ${runToggleLabel()}</label>` : ""}
      ${!everyRun() && S.allRuns ? `<label class="chk" title="sets with no read of record (benchmark/reads_of_record.json): superseded, probe, target-pool and subset sets, and inputs"><input type="checkbox" id="showArch"${S.showArchived ? " checked" : ""}> show sets with no read of record</label>` : ""}
      ${!everyRun() && S.run && !S.allRuns && !(S.runInfo[S.run] || {}).headline && !isDraft(S.runInfo[S.run] || {}) ? `<div class="warn small">${esc(S.run)} is outside the headline set (opened by its link); tick "show all runs" to pick among all runs</div>` : ""}
      <div class="muted" style="font-size:11.5px">${CONFIG.lite ? "" : esc(ri.reader || "") + " · "}${esc(kindName(ri.kind))} · ${ri.words ? (CONFIG.lite ? "signs and words" : "words ✓") : "no words (signs only)"}</div>
      ${S.view === "explore" ? `<label>Compare with <select id="cmpSel">${runOptions(S.cmp, true)}</select></label>` : ""}
      <div class="row2">
        <label>Sort <select id="sortSel">
          ${[["pid", "P-number"], ["f1_asc", "F1 ↑ (worst first)"], ["f1_desc", "F1 ↓"], ["conf_asc", "confidence ↑"], ["conf_desc", "confidence ↓"], ["exp_desc", "most to check first"]]
            .filter(([v]) => showScores() || !v.startsWith("f1")).map(([v, l]) => `<option value="${v}"${S.sort === v ? " selected" : ""}>${l}</option>`).join("")}
        </select></label>
        <label>Filter <select id="filtSel">
          ${FILTERS
            .filter(([v]) => showScores() || !v.includes("gold")).map(([v, l]) => `<option value="${v}"${S.filter === v ? " selected" : ""}>${l}</option>`).join("")}
        </select></label>
      </div>
      ${registryControls()}
      <div class="row2">
        <label>Low-conf. below <input type="number" id="lowThr" min="0" max="1" step="0.05" value="${S.lowThr}"></label>
        <label>Find <input type="text" id="q" placeholder="P1001…" value="${esc(S.q)}"></label>
      </div>
    </div>
    <div class="count">${vt.length} of ${S.tablets.length} tablets${activeFilters().length ? ` <b class="warn">(${esc(activeFilters().join(" · "))})</b>` : ""}${!showScores() ? " · number = mean sign confidence" : CONFIG.lite ? ` · <span class="dot gold"></span> published transliteration · bar and number = sign F1, else the mean sign confidence` : ` · <span class="dot gold"></span> gold · bar and number = sign F1 (no gold: <span class="muted">c</span> = mean sign confidence)`}${S.registry?.available ? ` · <span class="tb issue">!</span> issue · <span class="tb kind">L</span> long · <span class="tb kind">MC</span> multi-column` : ""}</div>
    <div class="tlist" id="tlist">${vt.slice(0, listShown(vt)).map((t) => `
      <div class="trow${t.pid === S.pid ? " on" : ""}" data-pid="${t.pid}" title="F1 ${fmt(t.f1)} · P ${fmt(t.precision)} · R ${fmt(t.recall)} · mean sign confidence ${fmt(t.mean_conf, 2)} · ${t.n_lines} lines">
        <span class="mono">${t.pid}</span>
        <span class="bar"${showScores() ? "" : ' style="visibility:hidden"'}><i style="width:${t.f1 == null ? 0 : Math.round(t.f1 * 100)}%"></i></span>
        <span class="tbs">${rowBadges(t)}</span>
        <span class="mono" style="font-size:11.5px;text-align:right" title="${esc(listNumber(t).title)}">${listNumber(t).html}</span>
        <span>${t.has_gold ? '<span class="dot gold"></span>' : '<span class="dot"></span>'}${per[t.pid] ? `<span title="${per[t.pid]}/${t.n_lines} lines reviewed" style="font-size:10px;color:var(--accept)">✓</span>` : ""}</span>
      </div>`).join("")}${!vt.length && S.tablets.length ? `<p class="pad muted small">No tablet of this run matches ${esc(activeFilters().join(" · "))}.</p>` : ""}${vt.length > listShown(vt) ? `<button class="b small" id="listMore">show ${Math.min(LIST_PAGE, vt.length - listShown(vt))} more of ${vt.length - listShown(vt)}</button>` : ""}</div>`;
  if ($("#listMore")) $("#listMore").onclick = (e) => { e.stopPropagation(); S.listN = listShown(vt) + LIST_PAGE; renderSide(); };
  // a new run is a navigation of its own (route): the old run's view is cleared there, not left on screen
  $("#runSel").onchange = (e) => { S.pid = null; location.hash = `#${S.view}?run=${encodeURIComponent(e.target.value)}${S.view === "explore" && S.cmp && S.cmp !== e.target.value ? `&cmp=${encodeURIComponent(S.cmp)}` : ""}`; };
  if ($("#allRuns")) $("#allRuns").onchange = (e) => { setAllRuns(e.target.checked); renderSide(); };
  if ($("#showArch")) $("#showArch").onchange = (e) => { S.showArchived = e.target.checked; renderSide(); };
  if ($("#cmpSel")) $("#cmpSel").onchange = (e) => { S.cmp = e.target.value; setHash(); };
  $("#sortSel").onchange = (e) => { S.sort = e.target.value; lsSet("sort", S.sort); renderSide(); };
  $("#filtSel").onchange = (e) => { S.filter = e.target.value; lsSet("filter", S.filter); renderSide(); };
  if ($("#issueSel")) $("#issueSel").onchange = (e) => { S.issueFilt = e.target.value; lsSet("issueFilt", S.issueFilt); renderSide(); };
  if ($("#genreSel")) $("#genreSel").onchange = (e) => { S.genreFilt = e.target.value; lsSet("genreFilt", S.genreFilt); renderSide(); };
  if ($("#objSel")) $("#objSel").onchange = (e) => { S.objFilt = e.target.value; lsSet("objFilt", S.objFilt); renderSide(); };
  if ($("#kindSel")) $("#kindSel").onchange = (e) => { S.kindFilt = e.target.value; lsSet("kindFilt", S.kindFilt); renderSide(); };
  $("#lowThr").onchange = (e) => { S.lowThr = Number(e.target.value); lsSet("lowThr", S.lowThr); renderSide(); };
  $("#q").oninput = (e) => { S.q = e.target.value; renderSideList(); };
  $("#tlist").onclick = (e) => { const r = e.target.closest(".trow"); if (r) { S.pid = r.dataset.pid; setHash(); } };
  const on = $(".trow.on"); if (on) on.scrollIntoView({ block: "nearest" });
}
// Issue and kind-of-text filters (IDEAS I-102), from the registry's issues and tablets tables. Kind of text as
// scripts/metrics/by_kind.py: long = most gold on faces over 24 lines, multicol = most on multi-column faces, other.
const TEXT_KINDS = [["long", "L", "long: most gold on faces over 24 lines"], ["multicol", "MC", "multi-column: most gold on multi-column faces"],
  ["other", "", "other"]];
// Scores and their controls show when a tablet of the run has a published transliteration; the lite viewer hides them
// otherwise (IDEAS I-383: nothing to score against), the research viewer always shows them.
const showScores = () => !CONFIG.lite || S.tablets.some((t) => t.has_gold);
function registryControls() {
  if (CONFIG.lite) return "";
  const reg = S.registry;
  if (!reg) return "";
  if (!reg.available) return `<div class="regwarn" id="regWarn">${esc(reg.message)}</div>`;
  const n = new Map();
  for (const t of S.tablets) for (const k of new Set(t.issues.map((e) => e.kind))) n.set(k, (n.get(k) || 0) + 1);
  const kinds = [...n.keys()].sort();
  if (!["all", "any", "none"].includes(S.issueFilt) && !n.has(S.issueFilt)) kinds.push(S.issueFilt);  // kept, shown as 0
  const nAny = S.tablets.filter((t) => t.issues.length).length;
  const nk = (k) => S.tablets.filter((t) => (k === "unknown" ? t.text_kind == null : t.text_kind === k)).length;
  const opt = (v, l, sel) => `<option value="${esc(v)}"${sel === v ? " selected" : ""}>${esc(l)}</option>`;
  return `<div class="row2">
        <label title="issues from benchmark/tablet_issues.jsonl and the list files, via the registry (built ${esc(reg.built || "?")})">Issue <select id="issueSel">
          ${opt("all", "all", S.issueFilt)}${opt("any", `any issue (${nAny})`, S.issueFilt)}${opt("none", `no issue (${S.tablets.length - nAny})`, S.issueFilt)}
          ${kinds.map((k) => opt(k, `${k} (${n.get(k) || 0})`, S.issueFilt)).join("")}
        </select></label>
        <label title="as scripts/metrics/by_kind.py: long = most gold on faces over 24 lines; multicol = most on multi-column faces (not long)">Kind of text <select id="kindSel">
          ${opt("all", "all", S.kindFilt)}${TEXT_KINDS.map(([k]) => opt(k, `${k} (${nk(k)})`, S.kindFilt)).join("")}${opt("unknown", `not in registry (${nk("unknown")})`, S.kindFilt)}
        </select></label>
        ${labelSelect("genreSel", "Genre", "genre", S.genreFilt, opt)}${labelSelect("objSel", "Object", "object", S.objFilt, opt)}
      </div>`;
}
// Genre and object type per tablet from benchmark/set_labels_v0.json via the registry (IDEAS I-116).
function labelSelect(id, name, key, sel, opt) {
  const n = new Map();
  for (const t of S.tablets) { const v = t[key] ?? "(not labelled)"; n.set(v, (n.get(v) || 0) + 1); }
  const vals = [...n.keys()].sort();
  if (sel !== "all" && !n.has(sel)) vals.push(sel);   // kept, shown as 0
  return `<label title="${name.toLowerCase()} from the CDLI catalogue / eBL (benchmark/set_labels_v0.json, via the registry)">${name} <select id="${id}">
          ${opt("all", "all", sel)}${vals.map((v) => opt(v, `${v} (${n.get(v) || 0})`, sel)).join("")}
        </select></label>`;
}
function rowBadges(t) {
  if (!S.registry?.available) return "";
  const k = TEXT_KINDS.find(([v]) => v === t.text_kind);
  const kb = t.text_kind == null ? `<span class="tb unk" title="not in the registry's tablets (no gold, or in no evaluation set)">?</span>`
    : k[1] ? `<span class="tb kind" title="${esc(k[2])}">${k[1]}</span>` : "";
  const ib = t.issues.length ? `<span class="tb issue" title="${esc(t.issues.map((e) => e.kind + (e.note ? ": " + e.note : "") + " [" + e.source + "]").join("\n"))}">!${t.issues.length > 1 ? t.issues.length : ""}</span>` : "";
  return ib + kb;
}
// the tablet list is drawn LIST_PAGE rows at a time (a run of 1,700 tablets drew them all on every keystroke), always
// down to the open tablet
const LIST_PAGE = 300;
function listShown(vt) {
  const at = vt.findIndex((t) => t.pid === S.pid);
  return Math.max(S.listN || LIST_PAGE, at + 1);
}
function renderSideList() { const pos = $("#q").selectionStart; renderSide(); const q = $("#q"); q.focus(); q.setSelectionRange(pos, pos); }
const kindName = (k) => ({ line: "line model (CRNN)", face: "face model (FaceCTC)", detr: "eBL DETR sign detector", other: "VLM reader / other" }[k] || "");

function stepTablet(d) {
  const vt = visibleTablets();
  const i = vt.findIndex((t) => t.pid === S.pid);
  const n = vt[Math.max(0, Math.min(vt.length - 1, (i < 0 ? 0 : i) + d))];
  if (n && n.pid !== S.pid) { S.pid = n.pid; S.cursor = 0; setHash(); }
}

// ------------------------------------------------------------------ tablet load
async function loadTablet() {
  if (!S.pid) { $("#main").innerHTML = `<p class="pad muted">No tablets match.</p>`; return; }
  const run = S.run, pid = S.pid;
  const two = S.view === "explore" && S.cmp && S.cmp !== run;
  const [d, c, corr, chg] = await Promise.all([
    api(`/api/tablet/${encodeURIComponent(run)}/${pid}`),
    two ? api(`/api/tablet/${encodeURIComponent(S.cmp)}/${pid}`).catch(() => ({ missing: true })) : null,
    S.view === "review" ? api(`/api/corrections/${encodeURIComponent(run)}/${pid}`) : null,
    two ? api(`/api/compare/${encodeURIComponent(run)}/${encodeURIComponent(S.cmp)}/${pid}`).catch(() => null) : null,
  ]);
  if (run !== S.run || pid !== S.pid) return;
  S.data = d; S.cmpData = c; S.corr = corr; S.chg = chg; S.overlay = null; S.editing = null;
  if (S.view === "review") { S.cursor = Math.min(S.cursor, Math.max(0, reviewLines().length - 1)); if (!S.vocab) loadVocab(); }
  render();
  if (d.has_photo) {
    api(`/api/overlay/${encodeURIComponent(run)}/${pid}`).then((o) => {
      if (run !== S.run || pid !== S.pid) return;
      S.overlay = o; renderImages();
    }).catch((e) => {
      if (run !== S.run || pid !== S.pid) return;
      const el = $("#images");
      // 502: the source's photo could not be had (viewer_core.PhotoUnavailable); the message says why
      if (el) el.innerHTML = `<p class="img-warn">${e.status === 502 ? "The photo could not be loaded" : "The images could not be drawn"}: ${esc(e.message)}</p>`;
    });
  }
}
async function loadVocab() {
  const j = await api("/api/vocab").catch(() => ({ vocab: [] }));
  S.vocab = j.vocab; S.vocabSet = new Set(j.vocab.map((v) => v.toUpperCase()));
}
function render() { (S.view === "review" ? renderReview : renderExplore)(); }

// ------------------------------------------------------------------ shared rendering
// Diff mode: "line" = scorer's line-aligned diff (sign field st); "seq" = surface sequence
// (sign field sq, as cuneiform-lab metrics surface-sequence). Default: seq for face-model runs, else line;
// a toggle (key d) is remembered per run.
function diffMode(d = S.data) {
  const o = S.run ? lsGet("diff:" + S.run, "") : "";
  if (o === "line" || o === "seq") return o;
  return d && d.kind === "face" ? "seq" : "line";
}
// Colour (key c): each predicted sign by the model's confidence, or by the diff against gold. A diff needs a
// transliteration to compare with: a tablet with one opens on the diff (unless "confidence" was chosen and
// remembered); a tablet without one is coloured by confidence and shows no diff switch or diff legend. In Review the
// diff also needs the gold shown (g; hidden by default, to review blind) (IDEAS I-388).
function hasDiff(d = S.data) { return !!(d && d.has_gold) && (S.view !== "review" || S.showGold); }
function colourNow(d = S.data) { return hasDiff(d) ? S.colour : "conf"; }
const stOf = (s) => (diffMode() === "seq" && s.sq !== undefined ? s.sq : s.st);
const BRK = { missing: ["↵ missing", "gold breaks the line here; the model reads on without a break"], extra: ["↵ extra", "the model breaks the line here; gold does not"] };
// "changed by" classes (viewer_core.change_diff): B's signs vs A's, judged against gold in the diff mode.
const CHG = {
  fixed: ["fixed", "A wrong, B right"], broke: ["broke", "A right, B wrong"], both_wrong: ["changed, both wrong", "A and B differ; neither matches gold"],
  both_right: ["changed, both right", "A and B differ; both match gold (different gold signs)"], changed: ["changed", "A and B differ (no gold to judge)"],
  added: ["added", "sign only B has"], removed: ["removed", "sign only A has (B dropped it)"],
};
function chips(signs, kind, marks = null, ri = null, d = S.data) {   // d: the tablet the signs are of (its gold decides the colour)
  if (!signs || !signs.length) return `<span class="empty">${kind === "gold" ? "no gold line" : "no predicted line"}</span>`;
  const seq = diffMode() === "seq";
  return signs.map((s, k) => {
    const sv = stOf(s);
    const cg = marks && S.showChg ? marks[`${ri}:${k}`] : null;
    const st = (sv ? ` st-${sv}` : "") + (cg ? ` chg chg-${cg}` : "") + (kind === "pred" && s.flag ? " flag" : "");
    const style = kind === "pred" && colourNow(d) === "conf" && s.conf != null ? ` style="background:${confColor(s.conf)};color:${confInk(s.conf)}"` : "";
    const tip = kind === "pred"
      ? `${s.s} (written ${s.r})${s.conf != null ? " · conf " + s.conf.toFixed(3) : ""}${s.p != null ? " · " + likely(s.p) : ""}${s.flag ? " · doubtful: worth checking" : ""}${sv ? " · " + diffName(sv) : ""}`
      : `${s.s} (gold ${s.r})${sv ? " · " + diffName(sv) : ""}${s.vis ? "" : " · restored/omitted"}`;
    const tipc = cg && CHG[cg] ? `${tip} · B vs A: ${CHG[cg][0]} (${CHG[cg][1]})` : tip;
    const brk = seq && kind === "pred" && s.brk && BRK[s.brk] ? `<span class="brk brk-${s.brk}" title="${esc(BRK[s.brk][1])}">${BRK[s.brk][0]}</span> ` : "";
    return `${brk}<span class="chip${st}" data-k="${k}"${style} title="${esc(tipc)}">${esc(uni(s.s, s.su))}</span>`;
  }).join(" ");
}
function seqNote(d) {
  if (!d || !d.has_gold || diffMode() !== "seq") return "";
  const per = {};
  for (const r of d.rows) {
    for (const side of ["pred", "gold"]) {
      const L = r[side]; if (!L) continue;
      const c = (per[L.surface] ??= { match: 0, ins: 0, miss: 0, brk: 0 });
      for (const s of L.signs) {
        if (side === "pred" && (s.sq === "match" || s.sq === "ins")) c[s.sq]++;
        if (side === "gold" && s.sq === "miss") c.miss++;
        if (side === "pred" && s.brk) c.brk++;
      }
    }
  }
  const faces = Object.entries(per).map(([f, c]) => `<span><b>${esc(f)}</b> ${c.match} matched · ${c.ins} inserted · ${c.miss} missed${c.brk ? ` · ${c.brk} line-break disagreement${c.brk > 1 ? "s" : ""}` : ""}</span>`).join("");
  return `<div class="diffnote"><b>Surface sequence diff.</b> Each surface's gold signs and predicted signs are joined in line order and aligned once
    (as <code>cuneiform-lab metrics surface-sequence</code>), so a gold line the model splits in two, or several gold lines it merges, still counts as read
    when the signs are right and in order. Rows are still paired by the line aligner, for layout only. No substitutions in this mode: unmatched signs are inserted or missed.
    <span class="brk brk-missing">↵ missing</span> / <span class="brk brk-extra">↵ extra</span> mark a gold line break the model lacks / a model line break gold lacks.
    <div class="faces">${faces}</div></div>`;
}
const diffName = (st) => ({ match: "matched", sub: "substituted", ins: "inserted (no gold counterpart)", miss: "missed (gold sign not read)", restored: "restored in gold (not required)", x: "unreadable x (unscored)" }[st] || st);

function scoreStats(d) {
  const s = d.score, seq = diffMode(d) === "seq", dc = seq ? d.diff_counts_seq : d.diff_counts;
  if (!s && CONFIG.lite && !d.has_gold) return "";
  if (!s) return `<div class="stats"><div class="stat"><div class="k">score</div><div class="v muted">${d.has_gold ? "not scored" : "no gold"}</div></div></div>`;
  const st = (k, v, t = "") => `<div class="stat" title="${esc(t)}"><div class="k">${k}</div><div class="v">${v}</div></div>`;
  return `<div class="stats">
    ${st("F1", fmt(s.f1))}${st("precision", fmt(s.precision), `${s.matched_pred}/${s.pred_signs} predicted signs matched`)}
    ${st("recall", fmt(s.recall), `${s.matched_visible}/${s.gold_visible} visible gold signs found`)}
    ${st("CER", fmt(s.cer))}${st("chrF", fmt(s.chrf, 1))}
    ${st("fabrication", fmt(s.fabrication_rate), `${s.fabricated_lines}/${s.confident_lines} confident lines mostly wrong`)}
    ${st("lines P/G", `${s.n_pred_lines}/${s.n_gold_lines}`)}
    ${dc && !seq ? st("diff · line-aligned", `<span style="color:var(--match)">${dc.match}</span> · <span style="color:var(--sub)">${dc.sub}</span> · <span style="color:var(--ins)">${dc.ins}</span> · <span style="color:var(--miss)">${dc.miss}</span>`, "line-aligned diff: matched · substituted · inserted · missed (signs)") : ""}
    ${dc && seq ? st("diff · surface seq.", `<span style="color:var(--match)">${dc.match}</span> · <span style="color:var(--ins)">${dc.ins}</span> · <span style="color:var(--miss)">${dc.miss}</span> · ↵ ${dc.brk_missing}/${dc.brk_extra}`, "surface-sequence diff: matched · inserted · missed (signs) · line breaks missing/extra") : ""}
  </div>`;
}

// The signs | transliteration | both switch, shown on every run's tablets; a run without words has only Signs, and
// wordsNote says why and names the command that adds them (viewer_core.words_status, cuneiform.runwords).
// The greyed choices stay clickable (aria-disabled, not disabled: a disabled button gets no click) and say why on
// hover and on click.
function viewSwitch(d) {
  const w = hasWords(d), v = textView(d);
  const off = (k) => !w && k !== "signs";
  return `<span class="seg" id="viewBtn"${w ? ' title="switch view (w)"' : ""}>${TEXT_VIEWS.map(([k, l]) => `<button class="b${v === k ? " on" : ""}${off(k) ? " dis" : ""}" data-v="${k}"${off(k) ? ` aria-disabled="true" title="${esc(noWordsWhy(d))}"` : ""}>${l}</button>`).join("")}<kbd>w</kbd></span>`;
}
function noWordsWhy(d) {
  const ws = d && d.words_status;
  if (ws && ws.has) return `This run's words.json has no words for this tablet: see the note below`;
  const why = ws && ws.why ? ws.why : ws && ws.command ? `add them with ${ws.command}` : "see the note below";
  return `No words for this run, only signs: ${why}`;
}
function onViewClick(e) {
  const b = e.target.closest("button");
  if (!b) return;
  if (b.getAttribute("aria-disabled") === "true") return toast(noWordsWhy(S.data));
  if (b.dataset.v !== textView(S.data)) setTextView(b.dataset.v);
}
function wordsNote(d) {
  const ws = d && d.words_status;
  if (CONFIG.lite && S.runInfo[d?.run]?.read_issue) return "";
  if (!ws || hasWords(d)) return "";
  if (CONFIG.lite && !ws.command && !ws.why) return '<div class="wnote">No words saved for this tablet.</div>';
  if (ws.how === "portable.json" && !ws.has) return `<div class="wnote">${esc(ws.why)}</div>`;
  if (ws.has) return `<div class="wnote">This run's words.json has no words for this tablet (the prediction changed after the words were added?). Re-add them: <code>${esc(ws.command)}</code></div>`;
  const why = ws.why ? `${esc(ws.why.charAt(0).toUpperCase() + ws.why.slice(1))}.` : `Add them with <code>${esc(ws.command)}</code> (the ${esc(ws.period)} word model of record, <span class="mono">${esc(ws.record_model || "")}</span>), then reload.`;
  return `<div class="wnote"><b>No words for this run</b>, only signs. ${why}</div>`;
}
function wordsStale(d) {
  const ws = d && d.words_status;
  return ws && ws.has && ws.current === false ? `<span class="warn" title="the period's word model of record is now ${esc(ws.record_model)}">words from an older word model: <code>${esc(ws.command)}</code></span>` : "";
}
function legend() {
  const d = S.data, ed = d && d.edition, v = textView(d);
  const panels = S.cmp && S.cmp !== S.run ? [d, S.cmpData] : [d];
  const unverified = panels.some(panel => textView(panel) !== "signs" &&
    panel.rows.some(r => r.pred?.words?.some(w => w.parts.some(pt => pt.t.endsWith("?")))));
  const views = viewSwitch(d) + (unverified ? '<span>A plain ? marks an unverified word reading.</span>' : "");
  const script = `<span class="seg" id="uniBtn" title="switch script (u)"><button class="b${S.uni ? " on" : ""}" data-u="1">Unicode</button><button class="b${S.uni ? "" : " on"}" data-u="0">ASCII</button><kbd>u</kbd></span>`;
  const doubt = ed && ed.budget != null ? `<span title="Calibrated on ${esc(ed.fitted_on)}. Signs the model missed entirely cannot be marked."><span class="sp doubt">ba<sup class="q">?</sup></span> doubtful sign: checking these (${share(ed.budget)} signs)${ed.errors_caught != null ? ` finds ${share(ed.errors_caught)} of the misreadings` : ""}</span>` : "";
  const src = ed && ed.word_model ? `<span class="muted" title="the word model that gave the words">words: <span class="mono">${esc(ed.word_model.split("/").pop())}</span></span>` : "";
  const wordKey = `${d && d.has_gold ? `<span><span class="sw" style="background:var(--match)"></span>word matches gold</span><span><span class="sw" style="background:var(--sub)"></span>differs from gold</span>` : ""}
      <span class="muted">hover a word for its signs</span>`;
  if (v === "translit") {
    return `<div class="legend">${views}${script}${doubt}${src}${wordsStale(d)}
      ${wordKey}</div>${wordsNote(d)}`;
  }
  return `<div class="legend">${views}${v === "both" ? "" : script}${doubt}${v === "both" ? script + src + wordsStale(d) : ""}
    ${hasDiff(d) ? `<span>Colour <button class="b" id="colourBtn">${colourNow(d) === "conf" ? "confidence" : "diff"}<kbd>c</kbd></button></span>
    <span class="seg" id="diffBtn" title="toggle diff mode (d)">diff: <button class="b${diffMode() === "line" ? " on" : ""}" data-m="line">line-aligned</button><button class="b${diffMode() === "seq" ? " on" : ""}" data-m="seq">surface sequence</button><kbd>d</kbd></span>` : ""}
    ${colourNow(d) === "conf" ? confLegend() : ""}
    ${hasDiff(d) ? `<span><span class="sw" style="background:var(--match)"></span>matched</span>
    ${diffMode() === "seq" ? "" : `<span><span class="sw" style="background:var(--sub)"></span>substituted</span>`}
    <span><span class="sw" style="background:var(--ins)"></span>inserted</span>
    <span><span class="sw" style="border:1px dashed var(--miss)"></span>missed (gold)</span>
    <span><span class="sw" style="border:1px dotted var(--restored)"></span>restored (not required)</span>
    <span class="muted">underline = ${diffMode() === "seq" ? "surface-sequence diff (one alignment per surface)" : "scorer diff (cuneiform.score line alignment)"}</span>` : ""}
    ${v === "both" ? wordKey : ""}
  </div>${wordsNote(d)}`;
}

function chgMode() { return S.chg?.modes?.[diffMode()] || null; }
function changeSummary() {
  const m = chgMode();
  if (!m) return "";
  const c = m.counts, g = S.chg.has_gold;
  const sw = (k) => `<span class="chip chg chg-${k}">${k === "removed" ? "A" : "B"}</span>`;
  const leg = (g ? ["fixed", "broke", "both_wrong", "added", "removed"] : ["changed", "added", "removed"])
    .map((k) => `<span title="${esc(CHG[k][1])}">${sw(k)} ${CHG[k][0]}</span>`).join("");
  const other = [g && `${c.both_wrong} changed, both wrong`, c.both_right && `${c.both_right} changed, both right`, !g && `${c.changed} changed`,
    `${c.added} added${g ? ` (${c.added_right} right)` : ""}`, `${c.removed} removed${g ? ` (${c.removed_right} were right)` : ""}`].filter(Boolean).join(" · ");
  return `<div class="chgnote">
    <span class="seg"><button class="b${S.showChg ? " on" : ""}" id="chgBtn" title="highlight what B changed (h)">changed by B<kbd>h</kbd></button></span>
    ${g ? `<span class="cnt fixed" title="A wrong, B right">fixed ${c.fixed}</span><span class="cnt broke" title="A right, B wrong">broke ${c.broke}</span>` : ""}
    <span class="cnt" title="${esc(other)}">other ${c.other}</span>
    <span class="muted">${esc(other)} · ${c.unchanged} unchanged · right = ${diffMode() === "seq" ? "surface-sequence" : "line-aligned"} match</span>
    <div class="legend">${leg}</div></div>`;
}
// ------------------------------------------------------------------ transliteration view (IDEAS 7e)
// The model's signs as words (cuneiform.reading), in columns over the gold line's words (viewer_core.align_words).
// A word is right when its column holds the identical gold word. A doubtful sign (the least confident fifth,
// calibrated on other tablets) carries a superscript ?, as an uncertain reading does in an edition.
const uni = (a, u) => (S.uni && u != null ? u : a);
const likely = (p) => `${Math.round(p * 100)}% likely correct`;
function share(x) {
  const r = Math.round(1 / x);
  return Math.abs(1 / x - r) < 0.06 ? `1 in ${r}` : `about ${Math.round(x * 10)} in 10`;
}
// The text view (IDEAS I-306): signs | translit | both, remembered across pages and runs (localStorage "textView").
// A run without words shows signs, whatever was chosen, and says so (wordsNote).
const TEXT_VIEWS = [["signs", "Signs"], ["translit", "Transliteration"], ["both", "Both"]];
const hasWords = (d) => !!(d && d.edition && d.edition.words);
const textView = (d) => (hasWords(d) ? S.textView : "signs");
const isTranslit = (d) => textView(d) === "translit";
const detText = (t, det) => (det ? (S.uni ? `<sup class="det">${esc(t)}</sup>` : `{${esc(t)}}`) : esc(t));
const goldText = (w) => (S.uni ? esc(w.tu).replace(/\{([^}]*)\}/g, '<sup class="det">$1</sup>') : esc(w.t));
function modelPart(pt, s) {
  const text = detText(uni(pt.t, pt.tu), pt.det);
  return s.flag && !pt.t.endsWith("?") ? text + '<sup class="q">?</sup>' : text;
}
function modelWord(L, w) {
  return w.parts.map((pt) => {
    const s = L.signs[pt.k] || {};
    return `${pt.sep}<span class="sp${s.flag ? " doubt" : ""}" data-k="${pt.k}">${modelPart(pt, s)}</span>`;
  }).join("");
}
function wordPop(L, w) {
  const rows = w.parts.map((pt) => {
    const s = L.signs[pt.k] || {};
    return `<tr><td>${modelPart(pt, s)}</td><td class="muted">${esc(uni(s.s, s.su) || "")}</td><td>${s.p != null ? likely(s.p) : ""}</td></tr>`;
  }).join("");
  const verdict = w.ok === true ? "matches gold" : w.ok === false ? "differs from gold" : "";
  return `<table>${rows}</table>${verdict ? `<div class="muted">${verdict}</div>` : ""}`;
}
// Side names in full, as the edition (@obverse, @left) and the Explorer line references (surface, col., line) give them
const EDGE_NAMES = { top: "top edge", bottom: "bottom edge", left: "left edge", right: "right edge" };
const sideName = (s) => EDGE_NAMES[s] || s;
function ilLab(r) {
  const p = r.pred, g = r.gold, face = (p || g).surface;
  return `<div class="lab">${esc(sideName(face))} ${esc(p ? p.label : g.label)}${p && g && g.label !== p.label ? `<br><span class="muted" title="gold line label">gold ${esc(g.label)}</span>` : ""}</div>`;
}
function ilBody(d, r) {
  const p = r.pred, g = r.gold;
  const gw = (g && g.words) || [];
  const cols = r.cols || (p && p.words ? p.words.map((_, k) => [k, null]) : gw.map((_, j) => [null, j]));
  const cells = cols.map(([mi, gi]) => {
    const w = mi != null ? p.words[mi] : null, gd = gi != null ? gw[gi] : null;
    const cls = w ? (w.ok === true ? " ok" : w.ok === false ? " bad" : "") : " gap-m";
    return `<div class="il-col${cls}" data-m="${mi ?? ""}"><div class="il-m">${w ? `<span class="wd">${modelWord(p, w)}</span>` : '<span class="gap">·</span>'}</div>${
      d.has_gold ? `<div class="il-g">${gd ? goldText(gd) : '<span class="gap">·</span>'}</div>` : ""}</div>`;
  }).join("");
  return `<div class="il"><div class="il-who"><div>model</div>${d.has_gold ? "<div>gold</div>" : ""}</div><div class="il-cols">${cells}</div></div>`;
}
function seqLab(r) {
  const p = r.pred, g = r.gold, face = (p || g).surface;
  const lab = `${sideName(face)} ${p ? p.label : "–"}${g ? ` / ${g.label}` : ""}`;
  return `<div class="lab" title="prediction line / gold line${r.sim != null ? " · line similarity " + r.sim : ""}">${esc(lab)}${p && p.conf != null ? `<br><span title="line confidence">c ${fmt(p.conf, 2)}</span>` : ""}</div>`;
}
function seqBody(d, r, i, marks) {
  const p = r.pred, g = r.gold;
  return `<div class="seqs">
        <div class="seq pred"><span class="who">M</span>${chips(p && p.signs, "pred", marks, i, d)}</div>
        ${d.has_gold ? `<div class="seq gold"><span class="who">G</span>${chips(g && g.signs, "gold")}</div>` : ""}
      </div>`;
}
// one line pair in the view chosen (textView: signs | translit | both); "both" puts the words over the sign chips
function lineRow(d, r, i, view, marks) {
  const p = r.pred;
  const attrs = `data-row="${i}" data-face="${esc(p ? p.surface : "")}" data-label="${esc(p ? p.label : "")}"`;
  if (view === "translit") return `<div class="lrow il-row" ${attrs}>${ilLab(r)}${ilBody(d, r)}</div>`;
  if (view === "both") return `<div class="lrow il-row both-row" ${attrs}>${ilLab(r)}<div class="both">${ilBody(d, r)}${seqBody(d, r, i, marks)}</div></div>`;
  return `<div class="lrow" ${attrs}>${seqLab(r)}${seqBody(d, r, i, marks)}</div>`;
}
let popEl;
function showPop(anchor, html) {
  popEl = popEl || Object.assign(document.createElement("div"), { id: "wpop" });
  if (!popEl.isConnected) document.body.appendChild(popEl);
  popEl.innerHTML = html; popEl.style.display = "block";
  const b = anchor.getBoundingClientRect(), w = popEl.offsetWidth, h = popEl.offsetHeight;
  popEl.style.left = `${Math.max(8, Math.min(b.left, innerWidth - w - 8))}px`;
  popEl.style.top = `${b.bottom + 6 + h > innerHeight ? b.top - h - 6 : b.bottom + 6}px`;
}
function hidePop() { if (popEl) popEl.style.display = "none"; }
// What the read left empty (viewer_drafts.rows_empty, cuneiform.unread): rows the reader found and decoded to nothing are
// not a blank surface. A draft with no signs says so plainly, and says when the read cannot tell (it predates the record).
const surfaceCounts = (re) => Object.entries(re).map(([s, n]) => `${n} on the ${s}`).join(", ");
function unreadNote(d) {
  const re = d.rows_empty, nRead = d.rows.some((r) => r.pred), nEmpty = re ? Object.values(re).reduce((a, n) => a + n, 0) : 0;
  if (nRead) return nEmpty ? `<p class="pad muted small">Also ${nEmpty} row${nEmpty === 1 ? "" : "s"} found but read empty (${esc(surfaceCounts(re))}): not read, not shown as text; counted on single-column obverse and reverse only.</p>` : "";
  if (re == null) return `<div class="wnote">No signs read. This read predates the record of empty rows, so it cannot tell unread writing from a blank surface: check the photo.</div>`;
  if (nEmpty) return `<div class="wnote">No signs read. The reader found ${nEmpty} row${nEmpty === 1 ? "" : "s"} (${esc(surfaceCounts(re))}) and decoded nothing on them: writing not read, not evidence of a blank surface.</div>`;
  return `<div class="wnote">No signs read, and the read recorded no empty rows on its obverse or reverse (edges, multi-column and banded faces are not recorded): check the photo before taking the surface as blank.</div>`;
}
// The lite viewer's line for a tablet with no predicted line: the Review link to add a missed line, and the "no lines
// recognized" wording only when unreadNote (NOTE) says nothing, so the panel never carries two empty messages
function emptyHint(d, note) {
  if (!CONFIG.lite || d.rows.some((r) => r.pred)) return "";
  const review = `<a href="#review?run=${encodeURIComponent(d.run)}&pid=${encodeURIComponent(d.pid)}">Review</a>`;
  return note ? `<p class="pad">${review} and press <kbd>n</kbd> to add a missed line.</p>`
    : `<p class="pad">No lines recognized. Check the photo for missed writing.
       ${review} and press <kbd>n</kbd> to add a line.</p>`;
}
function readDetails(run) {
  const info = S.runInfo[run];
  if (!CONFIG.lite || !info) return "";
  const identity = info.period ? `<span class="kv">Period ${esc(info.period)} · ${esc(info.model)} · release ${esc(info.release)}</span>` : "";
  const warning = info.read_issue ? `<p class="warn pad"><b>Completion unverified.</b> ${esc(info.read_issue)}</p>` : "";
  return identity + warning;
}
function readingPanel(d, title, marks = null) {
  if (!d || d.missing) return `<div class="reading"><h3>${esc(title)}</h3><p class="pad muted">This tablet is not in that run.</p></div>`;
  const v = textView(d), words = v !== "signs";
  const note = unreadNote(d), rows = d.rows.map((r, i) => lineRow(d, r, i, v, marks)).join("") + note;
  const empty = emptyHint(d, note);
  // each run's panel is coloured by its own tablet's gold (compare mode: A may have gold where B has none)
  return `<div class="reading${colourNow(d) === "diff" ? " mode-diff" : ""}" data-run="${esc(d.run)}"><h3><span>${esc(title)}</span><span class="muted">${CONFIG.lite ? "" : esc(d.reader)}</span>
    ${d.score ? `<span>F1 ${fmt(d.score.f1)} · P ${fmt(d.score.precision)} · R ${fmt(d.score.recall)}</span>` : ""}
    ${words && v !== "both" ? (d.has_gold ? "" : '<span class="muted">no gold for this tablet</span>') : `<span class="muted">M = model, G = gold${d.has_gold ? "" : " (none for this tablet)"}</span>`}</h3>${empty}${rows}</div>`;
}

// ------------------------------------------------------------------ images
const LEGACY_PROOF = "legacy: crop set verified, per-crop bytes not recorded";
function faceSvg(pid, face, f, opts = {}) {
  if (!f || !f.w) return "";
  // the crop to fetch: segment_faces (seg, the default), the DETR input the run records (detr:<run>), the saved crop
  // the run read (run:<run>) or the run's recorded crop (box:x,y,w,h) of the photo shown (viewer_images.face_image)
  // v: the version the marks were proven on (viewer_images.overlay): a crop of the photo is served only from the
  // photo's version, a saved crop (run:, detr:) only from its own file's version (f.v)
  const fromPhoto = !f.src || f.src === "seg" || f.src.startsWith("box:");
  const v = fromPhoto ? S.overlay?.photo?.v : f.v;
  const qs = [f.src && f.src !== "seg" ? `src=${encodeURIComponent(f.src)}` : "", v ? `v=${v}` : ""].filter(Boolean);
  const src = qs.length ? `?${qs.join("&")}` : "";
  const vb = opts.viewBox || `0 0 ${f.w} ${f.h}`;
  let ov = "";
  if (f.paths) {
    ov = signPaths(f.paths, face, Math.max(3, f.h / 120));
  } else if (f.bands) {
    ov = f.bands.map(([y0, y1], i) => `<rect class="band${i % 2 ? " alt" : ""}" data-face="${face}" data-label="${esc(f.labels[i])}" x="0" y="${y0}" width="${f.w}" height="${y1 - y0}"/>
      <text class="blabel" x="6" y="${(y0 + y1) / 2 + 5}">${esc(f.labels[i])}</text>`).join("");
  } else if (f.boxes) {
    ov = f.boxes.map((b) => `<rect class="box" data-face="${face}" data-line="${b.line ?? ""}" data-sign="${b.sign ?? ""}" x="${b.x}" y="${b.y}" width="${b.w}" height="${b.h}" style="stroke:${confColor(b.score)}"><title>${esc(b.label)} ${b.score} · line ${b.line ?? "–"}</title></rect>`).join("");
  }
  const img = `<image href="/img/face/${pid}/${face}.jpg${src}" x="0" y="0" width="${f.w}" height="${f.h}"/>`;
  return `<svg viewBox="${vb}" ${opts.style ? `style="${opts.style}"` : ""} preserveAspectRatio="xMidYMid meet" overflow="hidden">
    ${img}
    <g class="ov" style="opacity:${S.opacity}">${ov}</g></svg>`;
}
// ------------------------------------------------------------------ image provenance (credit, source, mismatch)
// d.image = viewer_core.image_info: {provenance, credit, source, page_url, from (local | remote), remote_url, fetched,
// photo_url (always this server: the local photo, else the source's fetched into its cache), mismatch}
function photoUrl(pid) {
  const u = (S.data?.pid === pid && S.data.image?.photo_url) || `/img/photo/${pid}.jpg`;
  const v = S.data?.pid === pid ? S.overlay?.photo?.v : null;          // the version the marks were proven on (I-705)
  return v ? `${u}?v=${v}` : u;
}
function imageNoun() { return String(S.data?.image?.provenance?.kind || "").startsWith("lineart") ? "line art" : "photo"; }
function creditHtml(derived) {
  const im = S.data?.image;
  if (!im) return "";
  const txt = esc(im.credit || "Image source not recorded");
  const body = im.page_url ? `<a href="${esc(im.page_url)}" target="_blank" rel="noopener">${txt}</a>` : txt;
  const inf = im.provenance?.inferred ? ` <span class="muted" title="provenance reconstructed after download, not recorded at download time">(inferred)</span>` : "";
  return `<div class="credit" title="${esc(im.credit || "")}">${derived ? "Crop · " : ""}${body}${inf}</div>`;
}
function mismatchHtml() {
  const m = S.data?.image?.mismatch;
  return m ? `<div class="img-warn" role="alert"><b>Image mismatch:</b> ${esc(m.message)} <span class="muted">(differs in ${esc(m.fields.join(", "))})</span></div>` : "";
}
function photoSvg(pid, ph) {
  if (!ph) return "";
  const [W, H] = ph.size;
  const boxes = faceBoxes(Object.fromEntries(Object.entries(ph.faces).filter(([n]) => n === "obverse" || n === "reverse")));
  return `<svg viewBox="0 0 ${W} ${H}"><image href="${esc(photoUrl(pid))}" width="${W}" height="${H}" preserveAspectRatio="none"/><g class="ov" style="opacity:${S.opacity}">${boxes}</g></svg>`;
}
function renderImages() {
  const el = $("#images");
  if (!el) return;
  const d = S.data, o = S.overlay;
  if (!d.has_photo) { el.innerHTML = `<p class="muted">No photo of ${d.pid}: none in data/img, and no source (CDLI, eBL) is known for this id.</p>`; return; }
  const im = d.image || {};
  if (!o) { el.innerHTML = `<p class="muted">${im.from === "remote" && !im.fetched ? `Fetching the photo from ${esc(im.source || "its source")} (once: then it is kept in the viewer's cache)…` : "Segmenting faces…"}</p>`; return; }
  if (S.view === "review") return renderZoom();
  const label = [im.source, imageNoun()].filter(Boolean).join(" ") + (im.from === "remote" ? " (no local copy: fetched from the source)" : "");
  // One short caption per figure (details in its tooltip), one legend line under all of them.
  const cap = (text, tip, extra = "") => `<div class="cap"><span class="ct" title="${esc(tip)}">${text}</span>${extra}</div>`;
  const figs = [`<figure class="fig photo">${cap(`${esc(label)} · faces`, `${label}; yellow boxes: obverse and reverse from imaging.segment_faces`,
    `<a href="${esc(photoUrl(d.pid))}" target="_blank" rel="noopener">full size</a>`)}${photoSvg(d.pid, o.photo)}${creditHtml(false)}</figure>`];
  const notes = new Set();
  for (const face of ["obverse", "reverse"]) {
    const f = o.faces[face];
    if (!f || (!f.w && !f.error)) continue;
    if (f.error) { figs.push(`<figure class="fig">${cap(`${face}`, f.error)}<p class="img-warn">${esc(f.error)}</p></figure>`); continue; }
    let what = "crop", tip = f.recorded ? `${face}: the region the run cut (its recorded crop)` : `${face} crop (imaging.crop, pad 10)`, tag = "";
    if (f.paths) {
      what = "sign positions";
      tip = `${face}: estimated sign positions, ${f.paths.length} line${f.paths.length === 1 ? "" : "s"}; one dot per predicted sign, colour = confidence`;
      for (const line of f.paths) notes.add(line.frame === "photo" ? "calibrated" : "paths");
    } else if (f.boxes) {
      what = `DETR boxes (${f.boxes.length})`;
      tip = `${face}: ${f.boxes.length} DETR sign boxes on the crop DETR saw; stroke = score`;
      notes.add("boxes");
    } else if (f.bands) {
      what = `line bands (${f.bands.length})`;
      tip = `${face}: ${f.bands.length} line bands, n = predicted lines on this face`;
      if (f.approximate) {
        tip += `; lineseg.segment(face, n) recomputed now on the deskewed face (${f.deskew_deg}°), not the model's own positions`;
        tag = `<span class="tag-approx" title="${esc(tip)}">approx.</span>`;
      }
      notes.add("bands");
    }
    // the proof level of a saved crop shown (photo_identity.legacy_crop_proof): a fact, in the legend
    if (f.proof === "legacy") { tag += `<span class="tag-approx" title="${esc(LEGACY_PROOF)}">legacy</span>`; notes.add("legacy"); }
    figs.push(`<figure class="fig">${cap(`${face} · ${what}`, tip, tag)}${faceSvg(d.pid, face, f)}${creditHtml(true)}</figure>`);
  }
  const NOTE = {
    paths: positionsNote(),
    calibrated: '<span>Estimated sign centres use model calibration and nearby matching detections. Dot colour shows reading confidence.</span>',
    boxes: `<span><span class="ramp" style="background:${rampCss}"></span> DETR boxes: stroke colour = detection score; hover a predicted sign to find its box</span>`,
    bands: "<span>line bands: recomputed with lineseg.segment for the predicted line count, approximate, not the model's own positions</span>",
    legacy: `<span>${LEGACY_PROOF}</span>`,
  };
  const legendLine = notes.size ? `<div class="imgnote">${[...notes].map((k) => NOTE[k]).join("")}</div>` : "";
  if (figs.length === 1 && o.kind !== "other") figs.push(`<p class="muted">Faces not found by segment_faces.</p>`);
  // sides read beyond the two faces drawn (edges): their lines are in the reading but nowhere on the photo
  const edges = Object.entries(d.lines_per_face || {}).filter(([s]) => s !== "obverse" && s !== "reverse");
  const edgeNote = edges.length ? `<div class="imgnote"><span>Also read: ${edges.map(([s, n]) => `${esc(sideName(s))} (${n} line${n === 1 ? "" : "s"})`).join(", ")}. These lines have no positions on the photo: only the obverse and reverse are marked.</span></div>` : "";
  el.innerHTML = `${mismatchHtml()}${o.note ? `<div class="img-warn">${esc(o.note)}</div>` : ""}<div class="figs">${figs.join("")}</div>${legendLine}${edgeNote}`;
}

function highlight(face, label, sign) {
  document.querySelectorAll("svg .hl").forEach((e) => e.classList.remove("hl"));
  if (!face) return;
  if (S.overlay?.kind === "detr") {
    const sel = `svg .box[data-face="${face}"][data-line="${label}"]` + (sign != null ? `[data-sign="${sign}"]` : "");
    document.querySelectorAll(sel).forEach((e) => e.classList.add("hl"));
  } else {
    document.querySelectorAll(`svg .band[data-face="${face}"][data-label="${CSS.escape(label)}"]`).forEach((e) => e.classList.add("hl"));
  }
}

// ------------------------------------------------------------------ ATF edition (IDEAS I-239)
// The tablet's draft edition as edition_atf.py wrote it (runs/<run>/atf/<id>.atf), fetched when the panel opens; each
// sign marked '?' on the confidence ramp of the reading above (its confidence from the sidecar, atf/signs.tsv).
async function loadAtf(d) {
  const el = $("#atfBody");
  if (!el || el.dataset.pid === d.pid) return;
  el.dataset.pid = d.pid;
  const j = await api(`/api/atf/${encodeURIComponent(d.run)}/${encodeURIComponent(d.pid)}`).catch((e) => ({ why: e.message }));
  if ($("#atfBody") !== el) return;
  if (!j.lines) { el.innerHTML = `<div class="wnote">${esc(j.why)}</div>`; return; }
  const seg = (s) => s.c == null ? esc(s.t) : `<span class="sp doubt" style="background:${confColor(s.c)};color:${confInk(s.c)}" title="confidence ${s.c.toFixed(2)}">${esc(s.t)}</span>`;
  // what the reader did not read (IDEAS I-240, cuneiform.unread): `$ (... not read)` / `$ (no text read)` lines
  const unread = (t) => /^\$ \(.*(not read|no text read|no signs read)/.test(t);
  const cls = (t) => t.startsWith("#") ? "muted" : unread(t) ? "unread" : "";
  const body = j.lines.map((L) => L.segs ? `${esc(L.n)}. ${L.segs.map(seg).join("")}` : `<span class="${cls(L.text)}">${esc(L.text)}</span>`).join("\n");
  const nUnread = j.lines.filter((L) => !L.segs && unread(L.text)).length;
  el.innerHTML = `<div class="legend">${confLegend()}<span>${j.doubtful} signs marked ? (the least confident fifth, as calibrated on the period's val read)</span>
    <span><span class="unread">$ (...)</span> ${nUnread} mark${nUnread === 1 ? "" : "s"}: rows and surfaces the reader did not read</span>
    <span class="muted mono">runs/${esc(j.run)}/${esc(j.file)}</span></div><pre class="atf">${body}</pre>`;
}

// ------------------------------------------------------------------ explorer
function cdliLink(pid) {
  // A local photo ID contains its filename and part of its hash. Keep it off external links.
  return /^P\d{6}$/.test(pid)
    ? `<a href="https://cdli.earth/${pid}" target="_blank" rel="noopener">CDLI ↗</a>`
    : "";
}

function renderExplore() {
  const d = S.data;
  const two = S.cmp && S.cmp !== S.run;
  $("#main").innerHTML = `
    <div class="thead"><h2 class="mono">${d.pid}</h2>
      <span class="kv"><b>run</b> ${esc(d.run)}</span>${CONFIG.lite ? readDetails(d.run) : `<span class="kv"><b>reader</b> ${esc(d.reader)}</span>`}
      ${CONFIG.lite ? (d.has_gold ? `<span class="kv">compared with its published transliteration</span>` : "")
        : `<span class="kv">${d.has_gold ? "gold: data/gold/" + d.pid + ".atf" : "<i>no gold</i>"}</span>`}
      ${cdliLink(d.pid)}
      <a href="#review?run=${encodeURIComponent(d.run)}&pid=${d.pid}">review this tablet →</a>
</div>
    ${two && CONFIG.lite ? `<div class="thead">B · ${esc(S.cmp)} ${readDetails(S.cmp)}</div>` : ""}
    ${scoreStats(d)}
    <div class="toolbar"><button class="b" id="prevBtn">◀ prev<kbd>k</kbd></button><button class="b" id="nextBtn">next ▶<kbd>j</kbd></button>
      <button class="b" id="opBtn">overlay ${Math.round(S.opacity * 100)}%<kbd>o</kbd></button></div>
    <div class="images" id="images"></div>
    ${legend()}
    ${isTranslit(d) ? "" : seqNote(d)}
    ${two ? changeSummary() : ""}
    <div class="cmpgrid${two ? " two" : ""}">
      ${readingPanel(d, two ? "A · " + d.run : d.has_gold ? "Model vs gold" : "Model", two ? chgMode()?.a : null)}
      ${two ? readingPanel(S.cmpData, "B · " + S.cmp, chgMode()?.b) : ""}
    </div>
    <details class="atfed" id="atfEd"${S.atfOpen ? " open" : ""}><summary>ATF edition</summary><div id="atfBody"></div></details>`;
  const ae = $("#atfEd");
  ae.ontoggle = () => { S.atfOpen = ae.open; lsSet("atfOpen", ae.open ? "1" : "0"); if (ae.open) loadAtf(d); };
  if (S.atfOpen) loadAtf(d);
  const cb = $("#chgBtn");
  if (cb) cb.onclick = toggleChg;
  $("#prevBtn").onclick = () => stepTablet(-1);
  $("#nextBtn").onclick = () => stepTablet(1);
  $("#opBtn").onclick = cycleOpacity;
  const colBtn = $("#colourBtn");
  if (colBtn) colBtn.onclick = toggleColour;
  const vb = $("#viewBtn");
  if (vb) vb.onclick = onViewClick;
  const ub = $("#uniBtn");
  if (ub) ub.onclick = (e) => { const b = e.target.closest("button"); if (b && (b.dataset.u === "1") !== S.uni) toggleUni(); };
  document.querySelectorAll(".reading").forEach((panel, pi) => {
    const D = pi === 0 ? S.data : S.cmpData;
    panel.addEventListener("mouseover", (e) => {
      const c = e.target.closest(".il-col"), r = e.target.closest(".lrow");
      if (!c || !r || c.dataset.m === "" || !D) return hidePop();
      const L = D.rows[Number(r.dataset.row)].pred;
      showPop(c, wordPop(L, L.words[Number(c.dataset.m)]));
    });
    panel.addEventListener("mouseleave", hidePop);
  });
  const db = $("#diffBtn");
  if (db) db.onclick = (e) => { const b = e.target.closest("button"); if (b && b.dataset.m !== diffMode()) toggleDiff(); };
  const first = $(".reading");
  if (first) {
    first.addEventListener("mouseover", (e) => {
      const r = e.target.closest(".lrow"); if (!r || !r.dataset.face) return highlight(null);
      const chip = e.target.closest(".seq.pred .chip, .il-m [data-k]");
      highlight(r.dataset.face, r.dataset.label, chip ? Number(chip.dataset.k) : null);
    });
    first.addEventListener("mouseleave", () => highlight(null));
  }
  renderImages();
}

// ------------------------------------------------------------------ the runs table (Results page, below the records)
// Rows from /api/overview (tools/viewer/overview.py: metrics imported from scripts/metrics, cached per run).
// Set order, labels and periods come with the rows (o.test_sets: viewer_core.eval_sets, built from the frozen sets, the
// recipe's periods and the reads of record); a run on any other code is "unregistered set: <code>" and sorts last.
const OV_COLS = [
  ["run", "run", "s", "run directory (click: open in Explorer)"],
  ["written", "run at", "s", 'when the run was made: config.json "written", else when its predictions were written'],
  ["reader", "reader / model", "s", 'the "reader" field of the predictions'],
  ["test_set", "test set", "s", "the run name's set code (<set>.<model>.<settings>): a frozen set, a listed probe set, or unregistered"],
  ["n_tablets", "tablets", "n", "tablets with a prediction (tooltip: with gold)"],
  ["p", "P", "n", "line-aligned sign precision (summary.json)"],
  ["r", "R", "n", "line-aligned sign recall (summary.json)"],
  ["f1", "F1", "n", "line-aligned sign F1 (summary.json)"],
  ["seq_f1", "reading F1", "n", "surface-sequence F1: cuneiform-lab metrics surface-sequence"],
  ["brk_f1", "line-break F1", "n", "line-break F1 over consecutive matched signs: cuneiform-lab metrics surface-sequence"],
  ["mis_f1", "mismatched F1", "n", "wrong-tablet control: each prediction vs the next tablet's gold, surface sequence (cuneiform-lab metrics surface-sequence)"],
  ["unseen_f1", "unseen-line F1", "n", "F1 on gold lines never seen in the LM's line table (bucket 0): cuneiform-lab metrics by-formula"],
  ["words", "words", "s", "runs/<run>/words.json: the run's transliteration words (python -m cuneiform.word_layer, IDEAS I-306); open the run for the command that adds them"],
  ["status", "status", "s", "runs/README.md"],
  ["findings", "FINDINGS", "s", "runs/README.md"],
];
// ------------------------------------------------------------------ results (#results: was Runs and Headlines)
// One page (IDEAS I-351): the README's headline results first, then the validation reads of record (both from
// /api/dash/headlines, drawn by dash.js drawRecords), then every run behind an explicit opt-in (a closed <details>
// with the count): the runs table (/api/overview) is asked for only when it is opened.
async function renderResults(refresh = false) {
  $("#side").innerHTML = "";
  if (!$("#resRecords") || refresh) {
    $("#main").innerHTML = `<section class="ressec" id="resRecords"><p class="pad muted">Loading the headline results…</p></section>
      <details class="ressec" id="resAll"${S.resOpen ? " open" : ""}><summary><b>All runs</b> <span class="muted" id="resCount">(every run's scores, grouped by evaluation set)</span></summary>
        <section id="resRuns"><p class="pad muted">Opening…</p></section></details>`;
    $("#resAll").ontoggle = (e) => { S.resOpen = e.target.open; if (S.resOpen) renderOverview(); };
    countRuns();
  }
  if (S.resOpen) renderOverview(refresh);
  if (!DX.head || refresh) {
    try { DX.head = await api("/api/dash/headlines"); }
    catch (e) { if ($("#resRecords")) $("#resRecords").innerHTML = `<p class="pad">The headline results failed: ${esc(e.message)}</p>`; return; }
  }
  resRedraw();
}
async function countRuns() {     // the opt-in's count: the run list is the Explorer's (cheap once scanned)
  if (!S.runs.length) {
    const j = await api("/api/runs").catch(() => null);
    if (!j) return;
    S.runs = j.runs; S.runs.forEach((r) => (S.runInfo[r.run] = r));
  }
  const el = $("#resCount");
  if (el) el.textContent = `(${S.runs.length} runs in ${new Set(S.runs.map((r) => r.set)).size} groups of tablets: every run's scores; opens on click)`;
}
function ovByRun() {
  if (!S.ovData) return null;
  const by = {}; S.ovData.rows.forEach((r) => (by[r.run] = r));
  return by;
}
function resRedraw() {
  if (S.view !== "results") return;
  if (DX.head && $("#resRecords")) drawRecords(DX.head);
  if (S.ovData && $("#resRuns") && S.resOpen) drawOverview();
}
async function renderOverview(refresh = false) {
  if (!S.ovData || refresh) {
    // Without "show all runs" only each set's first run is computed now; the rest load when shown (ovLoadRest).
    const q = [refresh && "refresh=1", !S.allRuns && "best=1"].filter(Boolean).join("&");
    const box = $("#resRuns");
    if (box) box.innerHTML = `<p class="pad muted">${refresh ? "Recomputing" : "Loading"} run metrics… ${S.allRuns ? "a cold computation over all runs takes minutes" : "only the first run of each set is computed now"}; afterwards it is cached.</p>`;
    try { S.ovData = await api("/api/overview" + (q ? "?" + q : "")); }
    catch (e) { if ($("#resRuns")) $("#resRuns").innerHTML = `<p class="pad">Run metrics failed: ${esc(e.message)}</p>`; return; }
  }
  resRedraw();
}
// Rows the page shows but whose metrics were not computed yet (pending): compute only those, then redraw. (Asking for
// the full overview here computed every pending run, minutes, when one set was opened.)
async function ovLoadRest(names) {
  S.ovTried = S.ovTried || new Set();
  names = names.filter((n) => !S.ovTried.has(n));     // each run is asked for once: no request loop if one stays pending
  if (S.ovLoading || !names.length) return;
  names.forEach((n) => S.ovTried.add(n));
  S.ovLoading = true;
  try { S.ovData = await api("/api/overview?best=1&runs=" + encodeURIComponent(names.join(",")), undefined, { anyNav: true }); }
  catch (e) { toast("Run metrics failed: " + e.message); }
  finally { S.ovLoading = false; }
  resRedraw();
}
function ovSorted(rows) {
  const { sort, dir } = S.ov, col = OV_COLS.find((c) => c[0] === sort) || OV_COLS[0];
  return rows.slice().sort((a, b) => {
    const x = a[sort], y = b[sort];
    if (x == null && y == null) return a.run.localeCompare(b.run);
    if (x == null) return 1;            // missing values last, whatever the direction
    if (y == null) return -1;
    const c = col[2] === "n" ? x - y : String(x).localeCompare(String(y));
    return (c || a.run.localeCompare(b.run)) * (c ? dir : 1);
  });
}
function ovCell(r, [k, , type]) {
  const v = r[k];
  if (k === "run") return `<td class="mono">${recordTag(r)}<a href="#explore?run=${encodeURIComponent(r.run)}" title="${esc(r.what || "")}">${esc(r.run)}</a>${r.variant ? ` <span class="variant" title="same tablets as ${esc(r.set)}, named ${esc(r.run.split(".")[0])}">${esc(r.variant)}</span>` : ""}${r.in_readme ? "" : ' <span class="muted" title="not in runs/README.md">*</span>'}</td>`;
  if (k === "reader") return `<td class="mono small" title="${esc(kindName(r.kind))}">${esc(v || "")}</td>`;
  if (k === "test_set") return `<td class="nw" title="${esc(r.test_set_label)}">${esc(v)}</td>`;
  if (k === "written") return `<td class="nw small">${esc(v ?? "")}</td>`;
  if (k === "n_tablets") return `<td class="num" title="${r.n_gold ?? 0} with gold · ${r.n_scored ?? "—"} scored in summary.json">${v}</td>`;
  if (k === "words") return `<td class="nw" title="${v ? "words.json: the Explorer shows Signs, Transliteration or Both" : "no words.json: signs only"}">${v ? "✓" : '<span class="muted">—</span>'}</td>`;
  if (k === "status") return `<td><span class="status st-${esc(String(v || "").split(/[ (]/)[0])}">${esc(v || "—")}</span></td>`;
  if (k === "findings") return `<td class="small" title="${esc(r.notes || "")}">${esc(v || "")}</td>`;
  if (type === "n") {
    let tip = "";
    if (k === "seq_f1" && v != null) tip = `surface sequence P ${fmt(r.seq_p)} · R ${fmt(r.seq_r)}`;
    if (k === "brk_f1" && v != null) tip = `line-break P ${fmt(r.brk_p)} · R ${fmt(r.brk_r)}`;
    if (k === "unseen_f1" && v != null) tip = `P ${fmt(r.unseen_p)} · R ${fmt(r.unseen_r)} · ${r.unseen_lines} gold lines (${Math.round(100 * r.unseen_share)}% of lines) · mismatched ${fmt(r.unseen_mis_f1)} · LM ${r.lm}`;
    if (k === "unseen_f1" && v == null && r.n_gold) tip = "no LM line table for this test set";
    if (r.error && v == null) tip = r.error;
    if (r.pending && v == null && !["p", "r", "f1"].includes(k)) return `<td class="num muted" title="not computed yet">…</td>`;
    const bar = v != null && k !== "p" && k !== "r" ? ` style="background:linear-gradient(90deg,var(--barfill) ${Math.round(v * 100)}%,transparent 0)"` : "";
    const extra = k === "unseen_f1" && v != null ? ` <span class="muted small">/${fmt(r.unseen_mis_f1)}</span>` : "";
    return `<td class="num"${bar} title="${esc(tip)}">${fmt(v)}${extra}</td>`;
  }
  return `<td>${esc(v ?? "")}</td>`;
}
// A run's read-of-record mark (r.record: viewer_core.record_runs, from benchmark/reads_of_record.json; IDEAS I-351
// replaced the old star, which marked benchmark/current_sets.json's stale picks). The one legend: RECORD_LEGEND.
const RECORD_TAGS = { headline: ["headline", "a README headline read: a test set's read of record"], val: ["val record", "a validation set's read of record: new comparisons on the set start from it"], comparison: ["compared", "another system the README reports on the same test set"] };
const RECORD_LEGEND = "headline / val record / compared: the run is a read of record (benchmark/reads_of_record.json); each set lists its read of record first, else its highest-F1 run";
function recordTag(r) {
  const t = RECORD_TAGS[r.record];
  if (!t) return "";
  const lab = r.record === "headline" && !r.readme ? "test record" : t[0];
  return `<span class="status rc-on" title="${esc(r.record === "headline" && !r.readme ? "a test set's read of record that is no longer a README row" : t[1])}">${esc(lab)}</span> `;
}
// Groups are evaluation sets (r.set: runs over identical tablets, viewer_core.group_runs), ordered by their set code's
// place in o.test_sets (period, then frozen before probe sets); unregistered codes last, under their own heading.
// Without "show all runs" a group shows only its best run (r.best); its header expands the rest.
function ovLmNote(sets) {   // which LM buckets which sets (viewer_core.UNSEEN_LMS and PROBE_SETS)
  const by = {};
  for (const t of sets) if (t.lm_path) (by[t.lm_path] = by[t.lm_path] || []).push(t.code);
  const parts = Object.entries(by).map(([lm, cs]) => `with <code>${esc(lm.split("/").pop().replace(/\.pkl$/, ""))}</code> on ${cs.map(esc).join(", ")}`);
  return parts.length ? parts.join("; ") + " (no other set has an LM known to leave it out)" : "no set has an LM known to leave it out";
}
function drawOverview() {
  const o = S.ovData, ov = S.ov;
  const vis0 = (r) => S.showArchived || !r.archived;
  const order = new Map((o.test_sets || []).map((t, i) => [t.code, i]));
  const setRow = new Map();     // group label -> a row of it (its set code, label and period)
  for (const r of o.rows) if (!setRow.has(r.set) || r.run.split(".")[0] === r.set.split(" (")[0]) setRow.set(r.set, r);  // prefer a run named as its group
  const rank = (s) => { const i = order.get((setRow.get(s) || {}).test_set); return i == null ? order.size : i; };
  const sets = [...new Set(o.rows.filter(vis0).map((r) => r.set))].sort((a, b) => rank(a) - rank(b) || a.localeCompare(b));
  const periodOf = (s) => { const r = setRow.get(s) || {}; return r.set_kind === "unregistered" ? "unregistered sets" : r.period_name || "probe sets of no single period"; };
  if (ov.set !== "all" && !sets.includes(ov.set)) ov.set = "all";
  let rows = S.showArchived ? o.rows : o.rows.filter((r) => !r.archived);
  if (ov.set !== "all") rows = rows.filter((r) => r.set === ov.set);
  if (ov.q) rows = rows.filter((r) => (r.run + " " + (r.reader || "") + " " + (r.status || "")).toLowerCase().includes(ov.q.toLowerCase()));
  rows = ovSorted(rows);
  const shown = (r) => vis0(r) && (S.allRuns || r.best || r.record || ov.open.has(r.set) || !!ov.q);   // a search finds hidden runs too
  const head = `<tr>${OV_COLS.map(([k, l, t, tip]) => `<th data-k="${k}" class="${t === "n" ? "num" : ""}${ov.sort === k ? " on" : ""}" title="${esc(tip)}">${esc(l)}${ov.sort === k ? (ov.dir > 0 ? " ▲" : " ▼") : ""}</th>`).join("")}</tr>`;
  const tr = (r) => `<tr class="${r.best ? "isbest" : ""}">${OV_COLS.map((c) => ovCell(r, c)).join("")}</tr>`;
  let body = "";
  if (ov.group) {
    let period = null;
    for (const s of sets) {
      const g = rows.filter((r) => r.set === s);
      if (!g.length) continue;
      if (periodOf(s) !== period) { period = periodOf(s); body += `<tr class="grp pgrp"><td colspan="${OV_COLS.length}"><b>${esc(period)}</b></td></tr>`; }
      const vis = [...g.filter((r) => r.best), ...g.filter((r) => !r.best && shown(r))];  // best first
      const hidden = g.length - vis.length;
      const lab = (setRow.get(s) || g[0]).test_set_label;  // viewer_core.set_of: the set code's label, or "unregistered set: <code>"
      const tog = S.allRuns || ov.q || g.length < 2 ? "" : ov.open.has(s)
        ? `<button class="b small ovtog" data-set="${esc(s)}">hide others</button>`
        : `<button class="b small ovtog" data-set="${esc(s)}">show ${hidden} more</button>`;
      body += `<tr class="grp"><td colspan="${OV_COLS.length}">${esc(s)} <span class="muted">${lab ? `· ${esc(lab)} ` : ""}· ${g.length} run${g.length > 1 ? "s" : ""}</span> ${tog}</td></tr>`;
      body += vis.map(tr).join("");
    }
  } else body = rows.filter(shown).map(tr).join("");
  const nBest = o.rows.filter((r) => r.best && !r.archived).length, nArch = new Set(o.rows.filter((r) => r.archived).map((r) => r.set)).size;
  const needRest = o.rows.some((r) => r.pending && shown(r));
  const pend = o.pending ? ` · ${o.pending} not computed yet${needRest || S.ovLoading ? ": computing them now (minutes when cold)…" : " (computed when shown)"}` : "";
  const box = $("#resRuns");
  if (!box) return;
  box.innerHTML = `
    <p class="legend small">${RECORD_LEGEND}. ${o.rows.length} runs (inputs and _diag reads are not listed here) · ${o.computed.length ? `computed ${o.computed.length} now` : "all from cache"} (${o.seconds} s)${pend}</p>
    <div class="toolbar ovbar">
      <label>Test set <select id="ovSet"><option value="all">all</option>${[...new Set(sets.map(periodOf))].map((p) => `<optgroup label="${esc(p)}">${sets.filter((s) => periodOf(s) === p).map((s) => `<option value="${esc(s)}"${ov.set === s ? " selected" : ""}>${esc(s)}</option>`).join("")}</optgroup>`).join("")}</select></label>
      <label><input type="checkbox" id="ovGroup"${ov.group ? " checked" : ""}> group by test set</label>
      <label title="off: each set's read of record (else its highest-F1 run); a set's header shows the rest"><input type="checkbox" id="ovAll"${S.allRuns ? " checked" : ""}> show every run of each set <span class="muted">(${nBest} shown of ${o.rows.length})</span></label>
      <label title="sets with no read of record (benchmark/reads_of_record.json): superseded, probe, target-pool and subset sets"><input type="checkbox" id="ovArch"${S.showArchived ? " checked" : ""}> show sets with no read of record <span class="muted">(${nArch})</span></label>
      <label>Find <input type="text" id="ovQ" value="${esc(ov.q)}" placeholder="run, reader, status"></label>
      <button class="b" id="ovRefresh" title="ignore the cache and recompute every run">recompute</button>
    </div>
    <div class="ovwrap"><table class="ovt"><thead>${head}</thead><tbody>${body || `<tr><td colspan="${OV_COLS.length}" class="muted">No runs match.</td></tr>`}</tbody></table></div>
    <p class="muted small">Reading F1 and line-break F1: <code>cuneiform-lab metrics surface-sequence</code>. Mismatched F1: the same scorer with each prediction against the next tablet's gold.
      Unseen-line F1 (/ its mismatched control): <code>cuneiform-lab metrics by-formula</code> bucket 0, ${ovLmNote(o.test_sets || [])}.
      P / R / F1: line-aligned, from <code>summary.json</code>. Metrics are cached in <code>${esc(o.cache)}</code>, keyed by the runs' prediction files' mtimes. * = not in runs/README.md.</p>`;
  box.querySelector("thead").onclick = (e) => {
    const th = e.target.closest("th"); if (!th) return;
    const k = th.dataset.k, isNum = OV_COLS.find((c) => c[0] === k)[2] === "n";
    if (ov.sort === k) ov.dir = -ov.dir; else { ov.sort = k; ov.dir = isNum ? -1 : 1; }
    lsSet("ov:sort", ov.sort); lsSet("ov:dir", ov.dir); drawOverview();
  };
  $("#ovSet").onchange = (e) => { ov.set = e.target.value; lsSet("ov:set", ov.set); drawOverview(); };
  $("#ovGroup").onchange = (e) => { ov.group = e.target.checked; lsSet("ov:group", ov.group ? "1" : "0"); drawOverview(); };
  $("#ovAll").onchange = (e) => { setAllRuns(e.target.checked); drawOverview(); };
  $("#ovArch").onchange = (e) => { S.showArchived = e.target.checked; drawOverview(); };
  box.querySelectorAll(".ovtog").forEach((b) => (b.onclick = () => {
    const k = b.dataset.set; if (ov.open.has(k)) ov.open.delete(k); else ov.open.add(k); drawOverview();
  }));
  $("#ovQ").oninput = (e) => { ov.q = e.target.value; const pos = e.target.selectionStart; drawOverview(); const q = $("#ovQ"); q.focus(); q.setSelectionRange(pos, pos); };
  $("#ovRefresh").onclick = () => { S.ovTried = new Set(); renderOverview(true); };
  if (needRest) ovLoadRest(o.rows.filter((r) => r.pending && shown(r)).map((r) => r.run));
}

// ------------------------------------------------------------------ review
function reviewLines() {
  // pred lines in reading order, with lines the reviewer added after their anchor
  const d = S.data, ls = S.corr?.lines || {};
  const preds = d.rows.filter((r) => r.pred).map((r) => ({ key: "p" + r.pred.idx, pred: r.pred, gold: r.gold, rec: ls["p" + r.pred.idx] }));
  const added = Object.values(ls).filter((r) => r.action === "add");
  const out = [];
  const pushAdded = (after) => added.filter((a) => (a.after ?? -1) === after).sort((a, b) => +a.key.slice(1) - +b.key.slice(1))
    .forEach((a) => out.push({ key: a.key, pred: null, gold: null, rec: a, surface: a.surface }));
  pushAdded(-1);
  for (const p of preds) { out.push(p); pushAdded(p.pred.idx); }
  return out;
}
function renderReview() {
  const d = S.data, lines = reviewLines(), pr = S.progress;
  const cur = lines[S.cursor];
  const done = lines.filter((l) => l.pred && l.rec).length, nPred = lines.filter((l) => l.pred).length;
  const pc = pr ? pr.counts : {};
  const tot = pr ? Math.max(1, pr.lines_total) : 1;
  const seg = (k) => `<i style="width:${(100 * (pc[k] || 0)) / tot}%;background:var(--${k})" title="${k} ${pc[k] || 0}"></i>`;
  $("#main").innerHTML = `
    <div class="thead"><h2 class="mono">${d.pid}</h2><span class="kv"><b>run</b> ${esc(d.run)}</span>
      ${CONFIG.lite ? readDetails(d.run) : `<span class="kv"><b>reader</b> ${esc(d.reader)}</span>`}
      <span class="kv"><b>this tablet</b> ${done}/${nPred} lines reviewed</span>
      <a href="#explore?run=${encodeURIComponent(d.run)}&pid=${d.pid}">← explorer</a>
      <label class="reviewer muted">reviewer <input type="text" id="reviewer" value="${esc(S.reviewer)}" placeholder="optional"></label></div>
    <div class="progress">
      ${pr ? `<span><b>run progress</b> ${pr.lines_reviewed}/${pr.lines_total} lines · ${pr.tablets_done}/${pr.tablets} tablets complete · ${pr.tablets_touched} started</span>
      <span class="pbar">${seg("accept")}${seg("edit")}${seg("reject")}</span>
      <span><span style="color:var(--accept)">✓ ${pc.accept || 0}</span> · <span style="color:var(--edit)">✎ ${pc.edit || 0}</span> · <span style="color:var(--reject)">✗ ${pc.reject || 0}</span> · <span style="color:var(--add)">+ ${pc.add || 0}</span></span>` : ""}
      <span>export <a href="/api/export/${encodeURIComponent(d.run)}.atf" target="_blank">ATF</a> · <a href="/api/export/${encodeURIComponent(d.run)}.jsonl" target="_blank">JSONL</a></span>
    </div>
    ${CONFIG.lite ? '<p class="muted small">Edits stay on this computer. Exports include only accepted, edited and added lines across this run.</p>' : ""}
    <div class="rv-top"><div id="images" class="fig zoom"></div><div class="fig" id="faceMini"></div></div>
    <div class="toolbar">
      <button class="b accept" data-act="accept">accept<kbd>a</kbd></button>
      <button class="b reject" data-act="reject">reject<kbd>x</kbd></button>
      <button class="b edit" data-act="edit">edit<kbd>e</kbd></button>
      <button class="b add" data-act="add">add line after<kbd>n</kbd></button>
      <button class="b" data-act="clear">clear<kbd>u</kbd></button>
      <span class="muted">line <kbd>j</kbd>/<kbd>k</kbd> · tablet <kbd>]</kbd>/<kbd>[</kbd> · gold <kbd>g</kbd> (${S.showGold ? "shown" : "hidden"})</span>
      ${viewSwitch(d)}
    </div>
    ${wordsNote(d)}
    <div id="editorSlot"></div>
    <div class="reading ${colourNow(d) === "diff" ? "mode-diff" : ""}" id="rlist">
      <h3><span>Lines</span><span class="muted">${colourNow(d) === "conf" ? `colour = model confidence${hasDiff(d) ? "; underline = diff vs gold" : ""}` : "colour = diff vs gold (c: confidence)"}</span>
      ${colourNow(d) === "conf" ? `<span class="muted">confidence 0 <span class="ramp" style="background:${rampCss};width:80px"></span> 1</span>` : ""}</h3>
      ${lines.map((l, i) => rlineHtml(l, i)).join("") || `<p class="pad muted">No predicted lines. Press <kbd>n</kbd> to add one.</p>`}
    </div>`;
  $("#reviewer").onchange = (e) => { S.reviewer = e.target.value.trim(); lsSet("reviewer", S.reviewer); };
  document.querySelectorAll("[data-act]").forEach((b) => (b.onclick = () => act(b.dataset.act)));
  const vb = $("#viewBtn");
  if (vb) vb.onclick = onViewClick;
  $("#rlist").onclick = (e) => { const r = e.target.closest(".rline"); if (r) { S.cursor = +r.dataset.i; S.editing = null; renderReview(); } };
  if (S.editing) openEditor();
  renderImages();
  const c = $(".rline.cur"); if (c && !S.editing) c.scrollIntoView({ block: "nearest" });
}
function rlineHtml(l, i) {
  const a = l.rec?.action;
  const surface = l.pred ? l.pred.surface : l.surface;
  const signs = l.pred ? (S.showGold ? l.pred.signs : l.pred.signs.map((s) => ({ ...s, st: null }))) : null;
  const v = textView(S.data), w = l.pred && l.pred.words && v !== "signs";
  const words = (ws) => ws.map((x) => `<span class="wd">${modelWord(l.pred, x)}</span>`).join(" ");
  const gwords = (g) => (g && g.words ? g.words.map(goldText).join(" ") : "");
  return `<div class="rline${i === S.cursor ? " cur" : ""}${a === "reject" ? " rejected" : ""}" data-i="${i}">
    <span class="lab">${esc(sideName(surface))} ${esc(l.pred ? l.pred.label : "new")}${l.pred?.conf != null ? `<br>c ${fmt(l.pred.conf, 2)}` : ""}</span>
    <div class="seqs">
      ${w ? `<div class="seq words il-m"><span class="who">W</span>${words(l.pred.words)}</div>` : ""}
      ${w && S.showGold && v === "translit" ? `<div class="seq words il-g"><span class="who">G</span>${gwords(l.gold)}</div>` : ""}
      ${l.pred && (v !== "translit" || !w) ? `<div class="seq pred">${chips(signs, "pred")}</div>` : ""}
      ${l.rec?.corrected ? `<div class="corr">→ ${esc(l.rec.corrected)}</div>` : ""}
      ${S.showGold && l.pred && (v !== "translit" || !w) ? `<div class="seq gold"><span class="who">G</span>${chips(l.gold?.signs, "gold")}</div>` : ""}
    </div>
    <span class="badge ${a || "none"}">${a || "unreviewed"}</span></div>`;
}
function renderZoom() {
  const o = S.overlay, d = S.data, l = reviewLines()[S.cursor];
  const el = $("#images"), mini = $("#faceMini");
  if (!el) return;
  const face = l ? (l.pred ? l.pred.surface : l.surface) : "obverse";
  const f = o.faces[face];
  if (!f || !f.w) { el.innerHTML = `${mismatchHtml()}<p class="muted pad">No ${face} crop.</p>`; if (mini) mini.innerHTML = photoSvg(d.pid, o.photo) + creditHtml(false); return; }
  let vb = null, note = "";
  if (l && l.pred && f.bands) {
    const i = f.labels.indexOf(l.pred.label);
    if (i >= 0) {
      const [y0, y1] = f.bands[i], pad = Math.round((y1 - y0) * 0.6);
      vb = `0 ${Math.max(0, y0 - pad)} ${f.w} ${Math.min(f.h, y1 + pad) - Math.max(0, y0 - pad)}`;
      note = `<span class="tag-approx" title="band from lineseg.segment(face, n), recomputed; not the model's own position">approximate band</span>`;
    }
  } else if (l && l.pred && f.boxes) {
    const bs = f.boxes.filter((b) => String(b.line) === l.pred.label);
    if (bs.length) {
      const x0 = Math.min(...bs.map((b) => b.x)), y0 = Math.min(...bs.map((b) => b.y));
      const x1 = Math.max(...bs.map((b) => b.x + b.w)), y1 = Math.max(...bs.map((b) => b.y + b.h)), pad = (y1 - y0) * 0.5;
      vb = `0 ${Math.max(0, y0 - pad)} ${f.w} ${Math.min(f.h, y1 + pad) - Math.max(0, y0 - pad)}`;
      note = `DETR boxes of line ${esc(l.pred.label)}`;
    }
  }
  const cr = creditHtml(true);
  if (!note && f.paths) {
    const frames = new Set(f.paths.map((p) => p.frame));
    note = [...frames].map((fr) => (fr === "photo" ? "calibrated photo positions" : "raw reader emissions")).join(" · ");
  }
  el.innerHTML = `${mismatchHtml()}<div class="cap"><span>${face}${l?.pred ? " · line " + esc(l.pred.label) : ""} · zoom</span>${note}</div>${faceSvg(d.pid, face, f, { viewBox: vb || undefined })}${cr}`;
  if (mini) mini.innerHTML = `<div class="cap"><span>${face} face</span></div>${faceSvg(d.pid, face, f, { style: "max-height:260px;width:100%" })}${cr}`;
  if (l?.pred) highlight(face, l.pred.label, null);
}

async function act(a) {
  const lines = reviewLines(), l = lines[S.cursor];
  if (a === "add") { S.editing = { mode: "add", after: l ? (l.pred ? l.pred.idx : l.rec.after ?? -1) : -1, surface: l ? (l.pred ? l.pred.surface : l.surface) : "obverse", text: "" }; return renderReview(); }
  if (!l) return;
  if (a === "edit") { S.editing = { mode: "edit", key: l.key, text: l.rec?.corrected || (l.pred ? l.pred.atf : "") }; return renderReview(); }
  if (a === "clear") return save({ key: l.key, action: null }, 0);
  if (!l.pred) return; // added lines can only be edited or cleared
  return save({ key: l.key, action: a }, 1);
}
async function save(body, advance) {
  body.reviewer = S.reviewer;
  const run = S.run, pid = S.pid;
  let corr;
  try {
    corr = await api(`/api/corrections/${encodeURIComponent(run)}/${pid}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  } catch (e) { return toast("Save failed: " + e.message); }
  toast(body.action ? `saved: ${body.action}` : "cleared");
  if (run !== S.run || pid !== S.pid || S.view !== "review") return;   // saved; another page is shown now
  S.corr = corr;
  S.editing = null;
  const n = reviewLines().length;
  if (advance) {
    if (S.cursor + 1 < n) S.cursor++;
    else toast("last line of this tablet: press ] for the next tablet");
  }
  loadProgress().then(() => { if (S.view === "review") { renderReview(); renderSide(); } });
  renderReview();
}

// editor with sign-name autocomplete over data/models/ur3-crnn-05b/vocab.json
function openEditor() {
  const ed = S.editing;
  $("#editorSlot").innerHTML = `<div class="editor">
    <div class="muted" style="font-size:12px">${ed.mode === "add" ? "New line (inserted after the current line)" : "Corrected sign sequence"}: sign names separated by spaces, e.g. <code>3(disz) UDU NIGA</code>.
      <kbd>Tab</kbd> completes · <kbd>Enter</kbd> saves · <kbd>Esc</kbd> cancels${ed.mode === "add" ? ` · face <select id="edFace">${["obverse", "reverse", "bottom", "top", "left", "right"].map((f) => `<option${f === ed.surface ? " selected" : ""}>${f}</option>`).join("")}</select>` : ""}</div>
    <input type="text" id="edInput" value="${esc(ed.text)}" autocomplete="off" spellcheck="false">
    <div class="sugg hidden" id="sugg"></div><div class="warn" id="oov"></div></div>`;
  const inp = $("#edInput");
  inp.focus(); inp.setSelectionRange(inp.value.length, inp.value.length);
  let sel = 0, list = [];
  const lastTok = () => { const v = inp.value.slice(0, inp.selectionStart); const m = v.match(/(\S+)$/); return m ? m[1] : ""; };
  const update = () => {
    ed.text = inp.value;
    const t = lastTok().toUpperCase();
    const V = S.vocab || [];
    list = t ? V.filter((v) => v.toUpperCase().startsWith(t)).concat(V.filter((v) => !v.toUpperCase().startsWith(t) && v.toUpperCase().includes(t))).slice(0, 8) : [];
    sel = 0;
    const sg = $("#sugg");
    sg.classList.toggle("hidden", !list.length);
    sg.style.display = list.length ? "" : "none";
    sg.innerHTML = list.map((v, i) => `<div class="${i === sel ? "on" : ""}" data-v="${esc(v)}">${esc(v)}</div>`).join("");
    const oov = S.vocabSet ? inp.value.split(/\s+/).filter((x) => x && !S.vocabSet.has(x.toUpperCase().replace(/[#?!]/g, "")) && x !== "x" && !/^\[|\]$/.test(x)) : [];
    $("#oov").textContent = oov.length ? `not in recogniser vocabulary: ${oov.join(" ")} (allowed, but check)` : "";
  };
  const complete = (v) => {
    const pos = inp.selectionStart, before = inp.value.slice(0, pos).replace(/(\S+)$/, ""), after = inp.value.slice(pos);
    inp.value = before + v + " " + after.replace(/^\S*\s?/, "");
    const p = (before + v + " ").length; inp.setSelectionRange(p, p); update();
  };
  inp.oninput = update;
  inp.onkeydown = (e) => {
    if (e.key === "Tab" && list.length) { e.preventDefault(); complete(list[sel]); }
    else if (e.key === "ArrowDown" && list.length) { e.preventDefault(); sel = (sel + 1) % list.length; markSel(); }
    else if (e.key === "ArrowUp" && list.length) { e.preventDefault(); sel = (sel - 1 + list.length) % list.length; markSel(); }
    else if (e.key === "Escape") { e.preventDefault(); S.editing = null; renderReview(); }
    else if (e.key === "Enter") {
      e.preventDefault();
      const text = inp.value.trim();
      if (!text) return toast("empty: use reject (x) instead");
      if (ed.mode === "edit") save({ key: ed.key, action: "edit", corrected: text }, 1);
      else {
        const used = Object.keys(S.corr?.lines || {}).filter((k) => k[0] === "a").map((k) => +k.slice(1));
        const key = "a" + (used.length ? Math.max(...used) + 1 : 1);
        const surface = $("#edFace") ? $("#edFace").value : ed.surface;
        save({ key, action: "add", corrected: text, after: ed.after, surface }, 1);
      }
    }
  };
  const markSel = () => document.querySelectorAll("#sugg div").forEach((d, i) => d.classList.toggle("on", i === sel));
  $("#sugg").onmousedown = (e) => { const d = e.target.closest("[data-v]"); if (d) { e.preventDefault(); complete(d.dataset.v); } };
  update();
}

// ------------------------------------------------------------------ keys, misc
function cycleOpacity() {
  S.opacity = S.opacity === 1 ? 0.5 : S.opacity === 0.5 ? 0 : 1;
  document.querySelectorAll("svg .ov").forEach((g) => (g.style.opacity = S.opacity));
  const b = $("#opBtn"); if (b) b.innerHTML = `overlay ${Math.round(S.opacity * 100)}%<kbd>o</kbd>`;
}
function toggleDiff() {
  if (!S.data || !S.data.has_gold) return;
  lsSet("diff:" + S.run, diffMode() === "seq" ? "line" : "seq");
  render(); if (S.overlay) renderImages();
  toast(`diff: ${diffMode() === "seq" ? "surface sequence" : "line-aligned"}`);
}
function toggleChg() {
  if (!S.chg) return;
  S.showChg = !S.showChg; lsSet("showChg", S.showChg ? "1" : "0");
  render(); if (S.overlay) renderImages();
}
function setTextView(v) { S.textView = v; lsSet("textView", v); hidePop(); render(); if (S.overlay) renderImages(); }
function toggleTextView() {   // w: signs -> transliteration -> both -> signs
  if (!hasWords(S.data)) return toast(noWordsWhy(S.data));
  const order = TEXT_VIEWS.map(([v]) => v);
  setTextView(order[(order.indexOf(S.textView) + 1) % order.length]);
}
function toggleUni() { S.uni = !S.uni; lsSet("uni", S.uni ? "1" : "0"); render(); }
function toggleColour() {
  if (!hasDiff()) return toast(S.data && S.data.has_gold ? "show the gold first (g) to colour by the diff" : "no transliteration to compare with: coloured by confidence");
  S.colour = colourNow() === "conf" ? "diff" : "conf"; lsSet("colour", S.colour); render(); if (S.overlay) renderImages();
}
// Toasts stack (two in one tick both show). A sticky one (a link that could not be followed) stays until clicked.
function toast(msg, { sticky = false } = {}) {
  let box = $(".toasts"); if (!box) { box = document.createElement("div"); box.className = "toasts"; document.body.appendChild(box); }
  const t = document.createElement("div");
  t.className = "toast" + (sticky ? " sticky" : ""); t.setAttribute("role", "status"); t.textContent = msg;
  if (sticky) { t.title = "click to close"; t.onclick = () => t.remove(); } else setTimeout(() => t.remove(), 2400);
  box.appendChild(t);
}
const KEYS = {
  explore: [["j / →", "next tablet"], ["k / ←", "previous tablet"], ["c", "colour by diff / confidence (diff only when the tablet has a transliteration; default diff)"], ["d", "diff: line-aligned / surface sequence (default: surface sequence for face-model runs)"], ["h", "compare mode: highlight what run B changed vs A (fixed / broke / other)"], ["w", "Signs / Transliteration / Both (runs with words: add_words.py, or an edition.json)"], ["u", "Unicode / ASCII transliteration"], ["o", "overlay opacity 100 / 50 / 0 %"], ["r", "review this tablet"], ["?", "this help"]],
  results: [["click a record", "its notes and the history of the read of record"], ["click a header", "sort the runs (again: reverse)"], ["click a run", "open it in the Explorer"], ["?", "this help"]],
  corpus: [["click a row name", "filter on it"], ["click a cell", "list its texts below"], ["click a text", "open its tablet card"], ["click a header", "sort by it"], ["?", "this help"]],
  tablet: [["Enter", "look up"], ["click a read", "open the tablet in the Explorer on that run"], ["?", "this help"]],
  work: [["refresh", "re-read the queue, the logs and the process list"], ["?", "this help"]],
  training: [["show", "a model's whole chain, and its curves against a control (default: its job's control, else its parent)"], ["hover a stage", "its data, LR and kept epoch"], ["?", "this help"]],
  ideas: [["click an id", "read its card"], ["?", "this help"]],
  findings: [["click an id", "read the finding"], ["Open", "a reference: F-0012, §86 item 12, §90"], ["?", "this help"]],
  review: [["w", "Signs / Transliteration / Both (runs with words)"], ["a", "accept line"], ["x", "reject line"], ["e", "edit line (Enter saves, Esc cancels, Tab completes)"], ["n", "add a missing line after the current one"], ["u", "clear decision"], ["j / ↓", "next line"], ["k / ↑", "previous line"], ["] / [", "next / previous tablet"], ["g", "show / hide gold (hidden by default: review blind)"], ["c", "colour by diff / confidence (gold shown)"], ["o", "overlay opacity"], ["v", "back to explorer"], ["?", "this help"]],
};
function showHelp() {
  const m = $("#help");
  m.innerHTML = `<div class="card"><h3 style="margin-top:0">Keyboard shortcuts · ${S.view}</h3><div class="keys">${KEYS[S.view].map(([k, v]) => `<kbd>${k}</kbd><span>${v}</span>`).join("")}</div>
    <p class="muted" style="font-size:12px">Corrections are saved to <code>corrections/&lt;run&gt;/&lt;pid&gt;.json</code>; <code>runs/</code> is never modified.</p></div>`;
  m.classList.remove("hidden");
}
$("#helpBtn").onclick = showHelp;
$("#help").onclick = () => $("#help").classList.add("hidden");
document.addEventListener("keydown", (e) => {
  const tag = e.target.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || e.ctrlKey || e.metaKey || e.altKey) return;
  if (!$("#help").classList.contains("hidden")) { $("#help").classList.add("hidden"); if (e.key !== "?") return; }
  const k = e.key;
  if (k === "?") return showHelp();
  if (S.view === "results" || DASH_VIEWS.includes(S.view)) return;
  if (k === "o") return cycleOpacity();
  if (k === "c") return toggleColour();
  if (S.view === "explore") {
    if (k === "j" || k === "ArrowRight") stepTablet(1);
    else if (k === "k" || k === "ArrowLeft") stepTablet(-1);
    else if (k === "r") { S.view = "review"; S.cursor = 0; setHash(); }
    else if (k === "d") toggleDiff();
    else if (k === "h") toggleChg();
    else if (k === "w") toggleTextView();
    else if (k === "u") toggleUni();
    else return;
  } else {
    const n = reviewLines().length;
    if (k === "j" || k === "ArrowDown") { S.cursor = Math.min(n - 1, S.cursor + 1); renderReview(); }
    else if (k === "k" || k === "ArrowUp") { S.cursor = Math.max(0, S.cursor - 1); renderReview(); }
    else if (k === "]") stepTablet(1);
    else if (k === "[") stepTablet(-1);
    else if (k === "a") act("accept");
    else if (k === "x") act("reject");
    else if (k === "e") act("edit");
    else if (k === "n") act("add");
    else if (k === "u") act("clear");
    else if (k === "g") { S.showGold = !S.showGold; lsSet("showGold", S.showGold ? "1" : "0"); renderReview(); }
    else if (k === "v") { S.view = "explore"; setHash(); }
    else if (k === "w") toggleTextView();
    else return;
  }
  e.preventDefault();
});

route().catch((e) => { $("#main").innerHTML = `<p class="pad">Failed to load: ${esc(e.message)}</p>`; });

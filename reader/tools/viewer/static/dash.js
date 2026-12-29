// Dashboards over the registry (IDEAS I-246; server side: tools/viewer/dash.py). Loaded before app.js, whose helpers
// ($, esc, api, toast) it uses only when a page is drawn:
//   #corpus?rows=period&cols=&measure=texts&show=count&stack=status&f.<dim>=<key>&x.<dim>=<key>&has=<measure>&cell=...
//   #tablet?id=P123456 | #tablet?q=BM 47185      #work      #training?models=a,b      #ideas?id=I-246
//   #findings?id=F-0012 (or a reference: #findings?id=%C2%A786%20item%2012; IDEAS I-304)
//   and drawRecords, the headline results and the val reads of record on app.js's Results page (#results)
"use strict";

const DASH_VIEWS = ["corpus", "tablet", "work", "training", "ideas", "findings"];
const DX = { meta: null, pivot: null, slots: {}, workTimer: null };
const nf = (v) => (v == null ? "—" : Number(v).toLocaleString("en-US"));
const pct = (x, d = 1) => (x == null || !isFinite(x) ? "—" : `${(100 * x).toFixed(d)}%`);
const f3 = (v) => (v == null ? "—" : Number(v).toFixed(3).replace(/^0\./, "."));
// categorical slots (the dataviz reference palette, fixed order; never cycled): a stack key keeps its slot
const CAT = ["var(--c1)", "var(--c2)", "var(--c3)", "var(--c4)", "var(--c5)", "var(--c6)", "var(--c7)"];
const FIXED_ORDER = {
  status: ["trained", "held out", "excluded", "free", "not usable yet"],
  photo_kind: ["main", "detail", "lineart", "photo", "none", "unknown", "no CDLI record"],
  photo_state: ["confirmed", "photo record, unconfirmed", "no record, unchecked", "checked, none", "no CDLI record"],
  translit: ["cdli", "both", "ebl", "none"],
  source: ["CDLI 2022 + 2026", "CDLI 2026 only", "CDLI 2022 only", "eBL only"],
};
function slotColor(dim, key) {
  if (key === "(other)") return "var(--c-other)";
  const fixed = FIXED_ORDER[dim];
  if (fixed && fixed.includes(key)) return CAT[fixed.indexOf(key) % CAT.length];
  const m = (DX.slots[dim] = DX.slots[dim] || {});
  if (!(key in m)) m[key] = Object.keys(m).length + (fixed ? fixed.length : 0);
  return m[key] < CAT.length ? CAT[m[key]] : "var(--c-other)";
}
// heat: one hue (sequential blue), share 0..1 -> background alpha; ink turns light on the dark end
function heat(t) {
  if (t == null || !isFinite(t) || t <= 0) return "";
  const a = 0.04 + 0.66 * Math.min(1, t);
  return ` style="background:rgba(var(--heat-rgb),${a.toFixed(3)});${a > 0.5 ? "color:var(--heat-ink)" : ""}"`;
}

async function renderDash(view, params) {
  clearInterval(DX.workTimer);
  $("#side").innerHTML = "";
  if (view === "corpus" || view === "tablet") { if (!DX.meta) DX.meta = await api("/api/dash/meta"); }   // the pivot's labels
  if (view === "corpus") return renderCorpus(params);
  if (view === "tablet") return renderTabletPage(params);
  if (view === "work") return renderWork();
  if (view === "training") return renderTraining(params);
  if (view === "ideas") return renderIdeas(params);
  if (view === "findings") return renderFindings(params);
}
// a finding reference as a link to the findings page (F-0012, §86 item 12, §90)
const findingLink = (ref, title) => `<a class="mono" href="#findings?id=${encodeURIComponent(ref)}"${title ? ` title="${esc(title)}"` : ""}>${esc(ref)}</a>`;
const findingChips = (fs) => (fs && fs.length ? fs.map((f) => findingLink(f.id, f.title + (f.via ? ` (names its ${f.via})` : ""))).join(" ") : '<span class="muted small">—</span>');

// ------------------------------------------------------------------ corpus explorer
const PV_DEFAULT = { rows: "period", cols: "", measure: "texts", show: "count", stack: "status", limit: "30", sort: "texts" };
const PV_KEYS = ["rows", "cols", "measure", "show", "stack", "limit", "sort"];
const MEASURE_GROUPS = [["texts", "transliterated", "untransliterated", "signs"],
  ["main", "detail", "lineart", "photo", "ebl", "none", "no_cdli", "record", "unknown", "unchecked", "usable_photo"],
  ["both", "photo_untranslit", "downloaded"],
  ["trained", "held_out", "excluded", "free", "same_object_used", "new_trainable", "new_photo_only"]];
function pvState(params) {
  const st = { ...PV_DEFAULT, f: [], x: [], has: [], cell: params.get("cell") || "" };
  for (const k of PV_KEYS) if (params.get(k) != null) st[k] = params.get(k);
  for (const [k, v] of params.entries()) {
    if (k.startsWith("f.")) st.f.push([k.slice(2), v]);
    else if (k.startsWith("x.")) st.x.push([k.slice(2), v]);
    else if (k === "has") st.has.push(v);
  }
  return st;
}
function pvParams(st, extra = {}) {
  const p = new URLSearchParams();
  for (const k of PV_KEYS) if (st[k] !== PV_DEFAULT[k]) p.set(k, st[k]);
  st.f.forEach(([d, v]) => p.append("f." + d, v));
  st.x.forEach(([d, v]) => p.append("x." + d, v));
  st.has.forEach((m) => p.append("has", m));
  if (st.cell) p.set("cell", st.cell);
  for (const [k, v] of Object.entries(extra)) p.set(k, v);
  return p;
}
function pvGo(st) { location.hash = "#corpus?" + pvParams(st); }
// the server query of a pivot (the page's own keys: show, cell are not sent)
function pvQuery(st) {
  const p = new URLSearchParams();
  p.set("rows", st.rows); if (st.cols) { p.set("cols", st.cols); p.set("measure", st.measure); }
  p.set("limit", st.limit); p.set("sort", st.sort); if (st.stack) p.set("stack", st.stack);
  st.f.forEach(([d, v]) => p.append("f." + d, v)); st.x.forEach(([d, v]) => p.append("x." + d, v));
  st.has.forEach((m) => p.append("has", m));
  return p;
}
const dimLabel = (d) => DX.meta.dims[d]?.label || d;
const mLabel = (m) => DX.meta.measures[m]?.label || m;
function selectHtml(id, cur, opts, none) {
  return `<select id="${id}">${none ? `<option value="">${esc(none)}</option>` : ""}${opts.map(([v, l]) => `<option value="${esc(v)}"${v === cur ? " selected" : ""}>${esc(l)}</option>`).join("")}</select>`;
}

async function renderCorpus(params, refresh = false) {
  const st = pvState(params);
  const q = pvQuery(st);
  if (refresh) q.set("refresh", "1");
  if (!DX.pivot || refresh) $("#main").innerHTML = `<p class="pad muted">Building the corpus table from the registry… (seconds when its cache is warm; a minute or more after a source changed)</p>`;
  let res;
  try { res = await api("/api/dash/pivot?" + q); } catch (e) { $("#main").innerHTML = `<p class="pad">Corpus explorer failed: ${esc(e.message)}</p>`; return; }
  DX.pivot = res;
  drawCorpus(st, res);
  if (st.cell) loadCellList(st);
}

function drawCorpus(st, res) {
  const dims = Object.keys(DX.meta.dims), ms = Object.keys(DX.meta.measures);
  const dimOpts = dims.map((d) => [d, dimLabel(d)]);
  const showOpts = st.cols ? [["count", "values"], ["row", "% of row"], ["col", "% of column"], ["all", "% of total"], ["cell", "% of the cell's texts"]]
    : [["count", "values"], ["row", "% of the row's texts"]];
  if (!showOpts.some(([v]) => v === st.show)) st.show = "count";
  const store = res.store || {};
  const chips = [...st.f.map(([d, v], i) => `<span class="fchip">${esc(dimLabel(d))} = <b>${esc(v)}</b><button data-rf="${i}" title="remove">×</button></span>`),
    ...st.x.map(([d, v], i) => `<span class="fchip neg">${esc(dimLabel(d))} ≠ <b>${esc(v)}</b><button data-rx="${i}" title="remove">×</button></span>`)].join("");
  const hasBoxes = ["transliterated", "untransliterated", "usable_photo", "both", "photo_untranslit", "downloaded", "trained", "held_out", "excluded", "free", "new_trainable"].map((m) =>
    `<label class="hasbox" title="${esc(DX.meta.measures[m].what)}"><input type="checkbox" data-has="${m}"${st.has.includes(m) ? " checked" : ""}> ${esc(mLabel(m))}</label>`).join("");
  $("#main").innerHTML = `
    <div class="thead"><h2>Corpus explorer</h2>
      <span class="muted">${nf((res.total || {}).texts ?? res.grand_texts)} texts${st.f.length || st.x.length || st.has.length ? " under the filters" : ""} · registry corpus table built ${esc(store.built || "")} (${store.build_s} s)${res.cached ? " · cached query" : ` · query ${res.seconds} s`}${store.refreshing ? " · rebuilding in the background…" : ""}${store.error ? ` · <span class="warn">${esc(store.error)}</span>` : ""}</span>
      <button class="b small" id="pvReload" title="rebuild the corpus table from the registry now (re-reads changed sources)">reload</button></div>
    <div class="toolbar ovbar">
      <label>Rows ${selectHtml("pvRows", st.rows, dimOpts)}</label>
      <label>Columns ${selectHtml("pvCols", st.cols, dimOpts.filter(([d]) => d !== st.rows), "measures")}</label>
      ${st.cols ? `<label>Measure ${selectHtml("pvMeasure", st.measure, ms.map((m) => [m, mLabel(m)]))}</label>` : ""}
      <label>Show ${selectHtml("pvShow", st.show, showOpts)}</label>
      <label>Sort ${selectHtml("pvSort", st.sort, [["texts", "texts"], ["key", "name"], ...(st.cols ? [[st.measure, mLabel(st.measure)]] : ms.filter((m) => m !== "texts").map((m) => [m, mLabel(m)]))])}</label>
      <label>Bars by ${selectHtml("pvStack", st.stack, dimOpts.filter(([d]) => d !== st.rows), "no bars")}</label>
      <label>Rows shown ${selectHtml("pvLimit", st.limit, ["10", "20", "30", "50", "100", "200", "500"].map((x) => [x, x]))}</label>
      <a class="small" href="/api/dash/tablets.csv?${pvQuery({ ...st, cols: "" })}" title="every text under the filters, as CSV">CSV of these texts</a>
    </div>
    <div class="toolbar filters">
      <span class="muted small">Filters</span>${chips || '<span class="muted small">none (click a row name to filter on it)</span>'}
      <span class="addf">${selectHtml("pvFdim", "", dimOpts, "+ filter on…")}<select id="pvFval" class="hidden"></select></span>
      <span class="sep"></span><span class="muted small">Only</span>${hasBoxes}
    </div>
    <div id="pvLegend"></div>
    <div class="ovwrap pvwrap">${st.cols ? crossTable(st, res) : measureTable(st, res)}</div>
    <p class="muted small">${res.n_keys} ${esc(dimLabel(st.rows))} values${res.other ? `, ${res.limit} shown and ${res.other.n_keys} folded into "other"` : ""}. Every cell opens its texts below; a text opens its <a href="#tablet">tablet card</a>. Free = transliterated, a usable photo, and not trained, held out or excluded (not checked for near-copies beyond the frozen lists). New trainable = free, a tablet, in a period with a reader, and no other record of the same object trained or held out (new photo only: the same, untransliterated). Never checked shows its share of the row: a low photo count beside a high share means "not looked", not "absent"; a photo record, unconfirmed predicted a photo 94–100% of the time in the photo check. The same counts as <code>reg.py coverage</code> (tested); hover a header for its definition.</p>
    <div id="pvCell"></div>`;
  drawLegend(st, res);
  const go = (ch) => { Object.assign(st, ch); st.cell = ""; pvGo(st); };
  $("#pvRows").onchange = (e) => go({ rows: e.target.value, cols: st.cols === e.target.value ? "" : st.cols, stack: st.stack === e.target.value ? "" : st.stack });
  $("#pvCols").onchange = (e) => go({ cols: e.target.value, show: "count", sort: "texts" });
  if ($("#pvMeasure")) $("#pvMeasure").onchange = (e) => go({ measure: e.target.value, sort: st.sort === st.measure ? e.target.value : st.sort });
  $("#pvShow").onchange = (e) => go({ show: e.target.value });
  $("#pvSort").onchange = (e) => go({ sort: e.target.value });
  $("#pvStack").onchange = (e) => go({ stack: e.target.value });
  $("#pvLimit").onchange = (e) => go({ limit: e.target.value });
  $("#pvReload").onclick = () => renderCorpus(pvParams(st), true);
  $("#main").querySelectorAll("[data-rf]").forEach((b) => (b.onclick = () => { st.f.splice(+b.dataset.rf, 1); go({}); }));
  $("#main").querySelectorAll("[data-rx]").forEach((b) => (b.onclick = () => { st.x.splice(+b.dataset.rx, 1); go({}); }));
  $("#main").querySelectorAll("[data-has]").forEach((b) => (b.onchange = () => {
    const m = b.dataset.has; st.has = b.checked ? [...st.has, m] : st.has.filter((x) => x !== m); go({});
  }));
  $("#pvFdim").onchange = async (e) => {
    const d = e.target.value, sel = $("#pvFval");
    if (!d) { sel.classList.add("hidden"); return; }
    const p = pvQuery(st); p.set("dim", d);
    const v = await api("/api/dash/values?" + p);
    sel.innerHTML = `<option value="">${esc(dimLabel(d))}: pick a value (${v.values.length}${v.values.length >= 500 ? "+" : ""})</option>` + v.values.map(([k, n]) => `<option value="${esc(k)}">${esc(k)} (${nf(n)})</option>`).join("");
    sel.classList.remove("hidden");
    sel.onchange = () => { if (sel.value) { st.f.push([d, sel.value]); go({}); } };
  };
  $("#main").querySelectorAll("[data-rowkey]").forEach((a) => (a.onclick = (e) => { e.preventDefault(); st.f.push([st.rows, a.dataset.rowkey]); go({}); }));
  $("#main").querySelectorAll("td[data-cell]").forEach((td) => (td.onclick = () => { st.cell = td.dataset.cell; history.replaceState(null, "", "#corpus?" + pvParams(st)); loadCellList(st); }));
  $("#main").querySelectorAll(".pvt th[data-sort]").forEach((th) => (th.onclick = () => go({ sort: th.dataset.sort })));
}

// a cell: "r=<key or ''>|c=<key or ''>|m=<measure>"; r/c "(other)" -> the keys not shown; "" -> any
function cellCode(r, c, m) { return JSON.stringify([r, c, m]); }
function cellFilters(st, code) {
  const [r, c, m] = JSON.parse(code);
  const p = pvQuery({ ...st, cols: "" });
  ["rows", "limit", "sort", "stack"].forEach((k) => p.delete(k));
  const res = DX.pivot;
  const add = (dim, key, shown) => {
    if (key == null || key === "") return;
    if (key === "(other)") shown.forEach((k) => p.append("x." + dim, k));
    else p.append("f." + dim, key);
  };
  add(st.rows, r, (res.rows || []).map((x) => x.key));
  if (st.cols) add(st.cols, c, (res.cols || []).filter((k) => k !== "(other)"));
  if (m && DX.meta.measures[m]?.cond) p.append("has", m);
  return { p, label: [r && `${dimLabel(st.rows)} = ${r === "(other)" ? "the others" : r}`, c && `${dimLabel(st.cols)} = ${c === "(other)" ? "the others" : c}`, m && m !== "texts" && mLabel(m)].filter(Boolean).join(" · ") || "all texts" };
}
async function loadCellList(st, page = 1) {
  const el = $("#pvCell"); if (!el || !st.cell) return;
  const { p, label } = cellFilters(st, st.cell);
  p.set("page", page); p.set("per", 100);
  el.innerHTML = `<p class="muted pad">Loading the texts of ${esc(label)}…</p>`;
  let res; try { res = await api("/api/dash/tablets?" + p); } catch (e) { el.innerHTML = `<p class="pad">${esc(e.message)}</p>`; return; }
  const pages = Math.max(1, Math.ceil(res.total / res.per));
  const cols = ["id", "designation", "museum_no", "period", "provenience", "collection", "genre", "translit", "signs", "photo_kind", "status", "local_photos"];
  p.delete("page"); p.delete("per");
  el.innerHTML = `<div class="thead"><h3>${esc(label)}</h3><span class="muted">${nf(res.total)} texts · page ${res.page} of ${pages}</span>
      ${res.page > 1 ? '<button class="b small" id="cPrev">← previous</button>' : ""}${res.page < pages ? '<button class="b small" id="cNext">next →</button>' : ""}
      <a class="small" href="/api/dash/tablets.csv?${p}">CSV</a> <button class="b small" id="cClose">close</button></div>
    <div class="ovwrap"><table class="ovt"><thead><tr>${cols.map((c) => `<th>${esc(c.replace("_", " "))}</th>`).join("")}</tr></thead><tbody>
    ${res.rows.map((r) => `<tr>${cols.map((c) => c === "id" ? `<td class="mono"><a href="#tablet?id=${encodeURIComponent(r.id)}">${esc(r.id)}</a></td>`
      : c === "signs" ? `<td class="num">${r.translit ? nf(r.signs) : ""}</td>` : `<td class="small">${esc(r[c] ?? "")}</td>`).join("")}</tr>`).join("") || `<tr><td colspan="${cols.length}" class="muted">none</td></tr>`}
    </tbody></table></div>`;
  if ($("#cPrev")) $("#cPrev").onclick = () => loadCellList(st, page - 1);
  if ($("#cNext")) $("#cNext").onclick = () => loadCellList(st, page + 1);
  $("#cClose").onclick = () => { st.cell = ""; history.replaceState(null, "", "#corpus?" + pvParams(st)); el.innerHTML = ""; };
  el.scrollIntoView({ behavior: "smooth", block: "start" });
}

function stackBar(st, res, key, width) {
  const s = res.stack; if (!s) return "";
  const seg = s.rows[key] || {}, tot = Object.values(seg).reduce((a, b) => a + b, 0);
  if (!tot) return "";
  const parts = s.keys.filter((k) => seg[k]).map((k) => `<i style="flex:${seg[k]};background:${slotColor(s.dim, k)}" title="${esc(k)}: ${nf(seg[k])} (${pct(seg[k] / tot)})"></i>`).join("");
  return `<div class="sbar" style="width:${Math.max(2, width * 100).toFixed(1)}%">${parts}</div>`;
}
function drawLegend(st, res) {
  const el = $("#pvLegend"); if (!el) return;
  const s = res.stack;
  el.innerHTML = s ? `<div class="legend small"><span class="muted">${st.cols ? "" : "Shading: the share of the row's texts. "}Bars: texts by ${esc(dimLabel(s.dim))}${st.cols ? "" : " (length: the row's texts)"}</span>${s.keys.map((k) => `<span class="lg"><i style="background:${slotColor(s.dim, k)}"></i>${esc(k)}</span>`).join("")}</div>` : "";
}
function rowHead(st, key, other) {
  if (other) return `<th class="rk muted" title="${other.n_keys} values not shown">other (${nf(other.n_keys)} values)</th>`;
  return `<th class="rk"><a href="#" data-rowkey="${esc(key)}" title="filter on ${esc(dimLabel(st.rows))} = ${esc(key)}">${esc(key)}</a></th>`;
}
function measureTable(st, res) {
  const groups = MEASURE_GROUPS;
  const cols = groups.flat();
  const maxTexts = Math.max(1, ...res.rows.map((r) => r.m.texts), res.other ? res.other.m.texts : 0);
  const share = st.show === "row";
  const cell = (key, m, row, isTotal) => {
    const v = row[m];
    const denom = m === "signs" ? null : row.texts;
    const t = m === "texts" || !denom ? null : v / denom;      // shading: the share of the row's texts, in both modes
    // never checked: the count and its share of the row's texts, so a low photo count reads as "not looked" (I-297)
    const txt = share && m !== "texts" && denom != null ? pct(v / denom)
      : m === "unchecked" && denom ? `${nf(v)} <span class="muted small">${pct(v / denom, 0)}</span>` : nf(v);
    const tip = `${mLabel(m)}: ${nf(v)}${denom && m !== "texts" ? ` (${pct(v / denom)} of ${nf(denom)} texts)` : ""}`;
    return `<td class="num${isTotal ? " tot" : ""}" data-cell="${esc(cellCode(key, "", m === "signs" ? "transliterated" : m))}" title="${esc(tip)}"${isTotal ? "" : heat(t)}>${txt}</td>`;
  };
  const head1 = `<tr><th rowspan="2" class="rk">${esc(dimLabel(st.rows))}</th>${res.stack ? '<th rowspan="2" class="bars">composition</th>' : ""}${["texts", "photos (by best kind)", "", "local status"].map((g, i) => `<th colspan="${groups[i].length}" class="grp-h">${esc(g)}</th>`).join("")}</tr>`;
  const head2 = `<tr>${cols.map((m) => `<th class="num${st.sort === m ? " on" : ""}" data-sort="${m}" title="${esc(DX.meta.measures[m].what)} (click: sort)">${esc(mLabel(m))}</th>`).join("")}</tr>`;
  const body = res.rows.map((r) => `<tr>${rowHead(st, r.key)}${res.stack ? `<td class="bars">${stackBar(st, res, r.key, r.m.texts / maxTexts)}</td>` : ""}${cols.map((m) => cell(r.key, m, r.m)).join("")}</tr>`).join("");
  const oth = res.other ? `<tr class="oth">${rowHead(st, "", res.other)}${res.stack ? `<td class="bars">${stackBar(st, res, "(other)", res.other.m.texts / maxTexts)}</td>` : ""}${cols.map((m) => cell("(other)", m, res.other.m)).join("")}</tr>` : "";
  const tot = `<tr class="totrow"><th class="rk">total</th>${res.stack ? "<td></td>" : ""}${cols.map((m) => cell("", m, res.total, true)).join("")}</tr>`;
  return `<table class="ovt pvt"><thead>${head1}${head2}</thead><tbody>${body}${oth}${tot}</tbody></table>`;
}
function crossTable(st, res) {
  const cols = res.cols, m = st.measure;
  const shareOf = (v, n, rowTot, colTot) => ({ count: null, row: rowTot ? v / rowTot : null, col: colTot ? v / colTot : null, all: res.grand ? v / res.grand : null, cell: n ? v / n : null }[st.show]);
  const allRows = [...res.rows, ...(res.other ? [{ key: "(other)", ...res.other }] : [])];
  const maxV = Math.max(1, ...allRows.flatMap((r) => cols.map((c) => (r.cells[c] || [0])[0])));
  const maxTexts = Math.max(1, ...allRows.map((r) => r.texts));
  const td = (rk, ck, v, n, rowTot, colTot, isTotal) => {
    const sh = shareOf(v, n, rowTot, colTot);
    const t = st.show === "count" ? Math.sqrt(v / maxV) : sh;
    const tip = `${mLabel(m)}: ${nf(v)} · ${nf(n)} texts${n && m !== "texts" && m !== "signs" ? ` (${pct(v / n)} of them)` : ""}`;
    return `<td class="num${isTotal ? " tot" : ""}" data-cell="${esc(cellCode(rk, ck, m === "signs" ? "transliterated" : m))}" title="${esc(tip)}"${isTotal ? "" : heat(t)}>${n ? (st.show === "count" ? nf(v) : pct(sh)) : ""}</td>`;
  };
  const head = `<tr><th class="rk">${esc(dimLabel(st.rows))} \\ ${esc(dimLabel(st.cols))}</th>${res.stack ? '<th class="bars">composition</th>' : ""}${cols.map((c) => `<th class="num colk" title="${esc(c)}">${esc(c)}</th>`).join("")}<th class="num${st.sort === m ? " on" : ""}" data-sort="${m}">total</th><th class="num${st.sort === "texts" ? " on" : ""}" data-sort="texts">texts</th></tr>`;
  const tr = (r, other) => `<tr class="${other ? "oth" : ""}">${rowHead(st, r.key, other ? r : null)}${res.stack ? `<td class="bars">${stackBar(st, res, r.key, r.texts / maxTexts)}</td>` : ""}${cols.map((c) => { const [v, n] = r.cells[c] || [0, 0]; return td(r.key, c, v, n, r.total, res.col_totals[c]); }).join("")}${td(r.key, "", r.total, r.texts, r.total, res.grand, true)}<td class="num tot">${nf(r.texts)}</td></tr>`;
  const tot = `<tr class="totrow"><th class="rk">total</th>${res.stack ? "<td></td>" : ""}${cols.map((c) => td("", c, res.col_totals[c], res.col_texts[c], res.grand, res.col_totals[c], true)).join("")}${td("", "", res.grand, res.grand_texts, res.grand, res.grand, true)}<td class="num tot">${nf(res.grand_texts)}</td></tr>`;
  return `<table class="ovt pvt"><thead>${head}</thead><tbody>${res.rows.map((r) => tr(r)).join("")}${res.other ? tr({ key: "(other)", ...res.other }, true) : ""}${tot}</tbody></table>
    ${res.other_cols ? `<p class="muted small pad0">${res.other_cols} more ${esc(dimLabel(st.cols))} values are in the "(other)" column.</p>` : ""}`;
}

// ------------------------------------------------------------------ tablet lookup
async function renderTabletPage(params) {
  const id = params.get("id"), q = params.get("q");
  const form = `<form class="toolbar" id="tlForm"><label class="grow">Find a tablet <input type="text" id="tlQ" value="${esc(q || id || "")}" placeholder="P-number, museum number (BM 47185, CBS 1234), eBL id (BM.47185) or designation"></label><button class="b">look up</button></form>`;
  $("#main").innerHTML = `<div class="thead"><h2>Text card</h2><span class="muted">everything the registry knows about one text</span></div>${form}<div id="tlBody">${id || q ? '<p class="muted">Loading…</p>' : '<p class="muted">Search above, or open a text from the corpus explorer.</p>'}</div>`;
  $("#tlForm").onsubmit = (e) => { e.preventDefault(); const v = $("#tlQ").value.trim(); if (v) location.hash = "#tablet?q=" + encodeURIComponent(v); };
  const body = $("#tlBody");
  try {
    if (q && !id) {
      const r = await api("/api/dash/lookup?q=" + encodeURIComponent(q));
      if (r.matches.length === 1) { history.replaceState(null, "", "#tablet?id=" + encodeURIComponent(r.matches[0].id)); return renderTabletPage(new URLSearchParams("id=" + encodeURIComponent(r.matches[0].id))); }
      body.innerHTML = r.matches.length ? `<p>${r.matches.length} matches for <b>${esc(q)}</b>:</p><div class="ovwrap"><table class="ovt"><thead><tr><th>id</th><th>matched by</th><th>designation</th><th>museum no.</th><th>period</th></tr></thead><tbody>${r.matches.map((m) => `<tr><td class="mono"><a href="#tablet?id=${encodeURIComponent(m.id)}">${esc(m.id)}</a></td><td class="small">${esc(m.how)}</td><td>${esc(m.designation || "")}</td><td>${esc(m.museum_no || "")}</td><td>${esc(m.period || "")}</td></tr>`).join("")}</tbody></table></div>` : `<p>No text matches <b>${esc(q)}</b> (P-number, museum number, eBL id or designation).</p>`;
      return;
    }
    const c = await api("/api/dash/tablet/" + encodeURIComponent(id));
    body.innerHTML = tabletCard(c);
  } catch (e) { body.innerHTML = `<p>${esc(id || q)}: ${esc(e.message)}</p>`; }
}
const kv = (k, v) => (v == null || v === "" ? "" : `<div class="kvrow"><span class="k">${esc(k)}</span><span class="v">${v}</span></div>`);
function tabletCard(c) {
  const r = c.row;
  const isP = /^P\d{6}$/.test(c.id);
  const ext = [isP && `<a href="https://cdli.earth/${esc(c.id)}" target="_blank" rel="noopener">CDLI</a>`,
    ...(r.ebl_ids || (r.id_kind === "ebl" ? r.id : "")).split("; ").filter(Boolean).map((e) => `<a href="https://www.ebl.lmu.de/fragmentarium/${encodeURIComponent(e)}" target="_blank" rel="noopener">eBL ${esc(e)}</a>`)].filter(Boolean).join(" · ");
  const status = `<span class="status st-${esc(String(r.status).split(" ")[0])}">${esc(r.status)}</span>`;
  const head = `<div class="thead"><h2 class="mono">${esc(c.id)}</h2><span>${esc(r.designation || "")}</span>${status}<span class="muted small">${ext}</span></div>
    <div class="cardgrid">
      <div class="panel">${kv("museum no.", esc(r.museum_no))}${kv("collection", `${esc(r.collection)} <span class="muted small">(${esc(r.collection_from || "")})</span>`)}${kv("period", esc(r.period))}${kv("provenience", esc(r.provenience))}${kv("genre", esc([r.genre, r.subgenre].filter(Boolean).join(" / ")))}${kv("language", esc(r.language))}${kv("object type", esc(r.object_type))}
        ${kv("catalogues", esc([r.in_2022 && "CDLI 2022", r.in_2026 && "CDLI 2026", r.id_kind === "ebl" && "eBL only"].filter(Boolean).join(", ")))}${kv("linked ids", c.linked.map((x) => `<span class="mono">${esc(x)}</span>`).join(", "))}</div>
      <div class="panel">${kv("transliteration", esc(r.translit || "none"))}${kv("signs (CDLI)", r.atf_signs != null ? `${nf(r.atf_signs)} (2022: ${nf(r.atf_signs_2022)}, 2026: ${nf(r.atf_signs_2026)})` : "")}${kv("signs (eBL)", r.ebl_signs != null ? nf(r.ebl_signs) : "")}
        ${kv("language shares", r.words ? `Sumerian ${pct(r.sux_share, 0)}, Akkadian ${pct(r.akk_share, 0)} of tagged words (${pct(r.tagged_share, 0)} tagged; from ${esc(r.lang_from)})` : "")}
        ${kv("photo kind", `${esc(r.photo_kind)}${r.usable_photo ? " · usable" : ""}${r.ebl_photo ? ` · eBL photo: ${esc(r.ebl_photo)}` : ""}`)}${kv("photo check", esc(r.photo_state))}
        ${kv("new trainable", r.new_trainable ? "yes" : r.new_photo_only ? "photo only (untransliterated)" : "")}${kv("same object used", esc(r.same_object_used))}${kv("downloaded", r.downloaded ? esc(r.local_photos) : "no")}
        ${kv("held out", r.held_out ? `<b>${esc(r.held_out)}</b>` : "")}${kv("excluded", r.exclusion ? esc(r.exclusion) : "")}
        ${kv("face / line sets", esc([r.face_sets, r.line_sets].filter(Boolean).join(", ")))}</div>
    </div>`;
  const loc = c.photos.filter((p) => p.local), rem = c.photos.filter((p) => !p.local);
  const photos = `<h3>Photos <span class="muted small">(photo_evidence: every URL check and download we hold)</span></h3>
    <div class="thumbs">${loc.map((p) => `<figure class="fig thumb">${p.exists ? `<a href="${esc(p.url || "#")}" target="_blank" rel="noopener"><img loading="lazy" src="/api/dash/photo/${encodeURIComponent(p.source)}/${encodeURIComponent(p.kind)}/${encodeURIComponent(p.id)}.jpg" alt="${esc(p.kind)} photo"></a>` : '<div class="nothumb">file missing</div>'}
      <figcaption><b>${esc(p.kind)}</b> · ${esc(p.source)}${p.kb ? ` · ${nf(p.kb)} KB` : ""}<br><span class="mono small">${esc(p.path || "")}</span><br>${p.url ? `<a class="small" href="${esc(p.url)}" target="_blank" rel="noopener">${esc(p.url)}</a> <span class="muted small">(${esc(p.url_how)})</span>` : '<span class="muted small">URL not recorded</span>'}${p.credit ? `<br><span class="muted small">${esc(p.credit)}</span>` : ""}<br><span class="muted small">${esc(p.why || "")}</span></figcaption></figure>`).join("") || '<p class="muted">No photo of it on disk here.</p>'}</div>
    ${rem.length ? `<table class="ovt small"><thead><tr><th>id</th><th>kind</th><th>outcome</th><th>source</th><th>note</th><th>URL</th></tr></thead><tbody>${rem.map((p) => `<tr><td class="mono">${esc(p.id)}</td><td>${esc(p.kind)}</td><td>${esc(p.outcome)}</td><td title="${esc(p.why || "")}">${esc(p.source)}</td><td>${esc(p.note || "")}</td><td>${p.url ? `<a href="${esc(p.url)}" target="_blank" rel="noopener">${esc(p.url)}</a>` : ""}</td></tr>`).join("")}</tbody></table>` : ""}`;
  const texts = `<h3>Transliterations</h3>${c.texts.map((t) => `<details class="atf"><summary><b>${esc(t.source)}</b> <span class="mono">${esc(t.id)}</span> · ${t.lines != null ? `${nf(t.lines)} lines, ${nf(t.signs)} signs (${nf(t.visible)} visible)` : ""}${t.lang ? ` · lang ${esc(t.lang)}` : ""}${t.error ? ` · <span class="warn">${esc(t.error)}</span>` : ""}${t.genre ? ` · ${esc(t.genre)}` : ""}</summary><pre>${esc(t.atf || "(text not found in its source file)")}</pre></details>`).join("") || '<p class="muted">No transliteration in either CDLI snapshot or eBL.</p>'}`;
  const copies = `<h3>Twins and near-copies</h3>${c.copies.length ? `<table class="ovt small"><thead><tr><th>list</th><th>evaluation text</th><th>copy</th><th>source</th></tr></thead><tbody>${c.copies.map((x) => `<tr><td>${esc(x.list)}</td><td class="mono"><a href="#tablet?id=${encodeURIComponent(x.eval_id)}">${esc(x.eval_id)}</a></td><td class="mono"><a href="#tablet?q=${encodeURIComponent(x.copy_id)}">${esc(x.copy_id)}</a></td><td class="small">${esc(x.source)}</td></tr>`).join("")}</tbody></table>` : '<p class="muted">On no near-copy, twin or museum-twin list.</p>'}`;
  const frozen = c.sets.filter((s) => s.role !== "train_face");
  const sets = `<h3>Sets</h3>${frozen.length ? `<p>Frozen evaluation sets: ${frozen.map((s) => `<b>${esc(s.set_code)}</b> (${esc(s.role)}, <span class="small">${esc(s.source)}</span>)`).join("; ")}</p>` : '<p class="muted">In no frozen evaluation set.</p>'}
    ${r.held_out ? `<p>Still held out by: <b>${esc(r.held_out)}</b></p>` : ""}${r.exclusion ? `<p>Excluded from training: ${esc(r.exclusion)}</p>` : ""}
    ${c.faces.length ? `<table class="ovt small"><thead><tr><th>face set</th><th>face</th><th>col</th><th>band</th><th>lines</th><th>signs</th><th>h × w</th></tr></thead><tbody>${c.faces.map((f) => `<tr><td>${esc(f.face_set)}</td><td>${esc(f.face)}</td><td>${esc(f.col ?? "")}</td><td>${esc(f.band ?? "")}</td><td class="num">${nf(f.n_lines)}</td><td class="num">${nf(f.n_signs)}</td><td class="num">${f.h} × ${f.w}</td></tr>`).join("")}</tbody></table>` : '<p class="muted">In no face training set.</p>'}
    ${c.line_sets.length ? `<p>Line sets: ${c.line_sets.map((l) => `${esc(l.line_set)} (${l.rows} strips)`).join(", ")}</p>` : ""}
    <div class="thumbs crops">${c.crops.map((x) => `<figure class="fig thumb sm">${x.exists ? `<img loading="lazy" src="/api/dash/crop/${encodeURIComponent(x.set)}/${encodeURIComponent(x.file)}" alt="${esc(x.kind)} crop">` : `<div class="nothumb" title="the set keeps its index only (see data/${esc(x.set)}/SOURCE.txt)">crop not kept</div>`}<figcaption class="small">${esc(x.set)} · ${esc(x.face || "")}${x.n_lines ? ` · ${x.n_lines} lines` : ""}${x.signs ? `<br><span class="mono">${esc(x.signs)}</span>` : ""}</figcaption></figure>`).join("")}</div>`;
  const mGroups = {}; c.models.forEach((m) => (mGroups[m.how] = mGroups[m.how] || []).push(m));
  const mOrder = Object.keys(mGroups).sort((a, b) => (b.startsWith("trained on") - a.startsWith("trained on")) || (a === "descends from") - (b === "descends from") || a.localeCompare(b));
  const models = `<h3>Models <span class="muted small">(whose data dirs hold one of its face or line sets, judged by evalsets.lineage_exposure's rule: a model's val split and EXCLUDE_PIDS are not trained on; and the models descending from one trained on it)</span></h3>${c.models.length ? mOrder.map((h) => `<p class="small"><b>${esc(h)}</b> (${mGroups[h].length}): ${mGroups[h].map((m) => `<span class="mono" title="via ${esc(m.via.join(", "))}">${esc(m.model)}</span>`).join(", ")}</p>`).join("") : '<p class="muted">No model trained on it.</p>'}`;
  const reads = `<h3>Reads that scored it</h3>${c.reads.length ? `<table class="ovt small"><thead><tr><th>run</th><th>kind</th><th class="num">P</th><th class="num">R</th><th class="num">F1</th><th class="num">gold matched</th></tr></thead><tbody>${c.reads.map((s) => `<tr><td class="mono">${s.explore ? `<a href="#explore?run=${encodeURIComponent(s.run)}&pid=${encodeURIComponent(s.pid)}">${esc(s.run)}</a>` : esc(s.run)}</td><td>${esc(s.kind)}</td><td class="num">${f3(s.p)}</td><td class="num">${f3(s.r)}</td><td class="num" style="background:linear-gradient(90deg,var(--barfill) ${Math.round(s.f1 * 100)}%,transparent 0)">${f3(s.f1)}</td><td class="num">${s.matched_visible}/${s.gold_visible}</td></tr>`).join("")}</tbody></table>` : '<p class="muted">No scored read holds it.</p>'}${(c.unscored || []).length ? `<p class="warn small">${c.unscored.length} run(s) could not be scored, so whether they read it is not shown (the registry's unscored table): ${c.unscored.slice(0, 5).map((u) => `<span class="mono" title="${esc(u.reason)}">${esc(u.run)}</span>`).join(", ")}${c.unscored.length > 5 ? " …" : ""}. ${esc(c.unscored[0].reason)}</p>` : ""}`;
  return head + photos + texts + copies + sets + models + reads;
}

// ------------------------------------------------------------------ reads of record (app.js's Results page)
function spark(hist) {
  const pts = hist.filter((x) => x.f1 != null);
  if (pts.length < 2) return "";
  const W = 120, H = 28, lo = Math.min(...pts.map((p) => p.f1)), hi = Math.max(...pts.map((p) => p.f1));
  const y = (v) => (hi > lo ? H - 4 - ((v - lo) / (hi - lo)) * (H - 8) : H / 2);
  const x = (i) => 4 + (i * (W - 8)) / (pts.length - 1);
  const d = pts.map((p, i) => `${i ? "H" : "M"}${x(i).toFixed(1)}${i ? `V${y(p.f1).toFixed(1)}` : `,${y(p.f1).toFixed(1)}`}`).join("");
  return `<svg class="spark" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="F1 of the read of record over time"><path d="${d}" fill="none" stroke="var(--c1)" stroke-width="2"/>${pts.map((p, i) => `<circle cx="${x(i).toFixed(1)}" cy="${y(p.f1).toFixed(1)}" r="3" fill="var(--c1)" stroke="var(--panel)" stroke-width="2"><title>${esc(p.date)} ${esc(p.run)}: ${f3(p.f1)}</title></circle>`).join("")}</svg>`;
}
// The Results page's first two sections (IDEAS I-351): the README's headline results, by period, then the validation
// reads of record; one row per read, plain labels, one legend line. All from /api/dash/headlines (dash.py headlines:
// benchmark/reads_of_record.json, the README's headline table and each run's summary.json / ser.json), so nothing
// waits for the runs table, which is opt-in below them.
function recordRow(h, r, i, kind) {
  const pc = (x) => (x == null ? "—" : `${(100 * x).toFixed(1)}%`);
  const rm = r.readme || {};
  const label = kind === "headline" ? (rm.label || r.set_code) : (r.set_label || r.set_code);
  const cmp = r.role === "also_reported";
  const model = rm.system || r.model || "";
  const f1ctl = rm.control_f1;
  const ctl = [f1ctl != null ? `F1 ${f3(f1ctl)}` : null, r.ser_control != null ? `SER ${pc(r.ser_control)}` : null].filter(Boolean).join(" · ") || '<span class="muted">—</span>';
  const ext = r.external;      // iclr34: their scorer, no sign F1 of ours
  return `<tr class="hl${cmp ? " cmp" : ""}" data-i="${i}">
      <td>${esc(label)}<div class="muted small mono">${esc(r.set_code)}</div></td>
      <td>${esc(model)}${r.error ? `<div class="warn">${esc(r.error)}</div>` : ""}<div class="small mono"><a href="#explore?run=${encodeURIComponent(r.run)}" title="open this read in the Explorer">${esc(r.run)}</a></div></td>
      <td class="num">${ext ? `<span class="muted" title="${esc(rm.external_ser == null ? "" : `SER ${(100 * rm.external_ser).toFixed(2)}%, published ${(100 * rm.published_ser).toFixed(2)}%, without verifier ${(100 * rm.without_verifier_ser).toFixed(2)}%`)}">their scorer</span>` : `<b>${f3(r.f1)}</b>${r.ci ? `<div class="muted small" title="${esc(h.ci_how)}">[${f3(r.ci[0])}, ${f3(r.ci[1])}]</div>` : ""}`}</td>
      <td class="num">${f3(r.r)}</td>
      <td class="num" title="${esc(h.ser_how)}">${r.ser != null ? `${pc(r.ser)}<div class="muted small">[${pc(r.ser_lo)}, ${pc(r.ser_hi)}]</div>` : '<span class="muted">—</span>'}</td>
      <td class="num small" title="the same read scored against other tablets' gold: F1 from the recorded job log, SER from its ser.json">${ctl}</td>
      <td class="num">${r.tablets ?? "—"}${r.subset ? `<div class="muted small" title="this result is scored on this subset of the run's tablets (ser.json subsets)">${esc(r.subset.replace(/_/g, " "))}</div>` : ""}</td>
      <td class="small nw">${esc(r.since || "")}</td>
      <td class="small">${fewFindings(r)}</td></tr>
    <tr class="hldet hidden" data-d="${i}"><td colspan="9"><div class="small">
      <p><b>Run:</b> <span class="mono">${esc(r.run)}</span> · <b>Decode:</b> ${esc(r.decode || "")} · <b>LM:</b> <span class="mono">${esc(r.lm || "—")}</span> · P ${f3(r.p)}${r.cer != null ? ` · transliteration CER ${pc(r.cer)} [${pc(r.cer_lo)}, ${pc(r.cer_hi)}], control ${pc(r.cer_control)}` : ""}</p>
      ${r.metric_as_written ? `<p><b>As written (about.json):</b> ${esc(r.metric_as_written)}</p>` : ""}
      ${r.about_notes ? `<p><b>Notes (about.json):</b> ${esc(r.about_notes)}</p>` : ""}
      ${r.note ? `<p><b>Record note:</b> ${esc(r.note)}</p>` : ""}
      ${r.recipe ? `<p><b>Recipe:</b> ${esc(r.recipe.status)}${["deviations", "predates", "after", "same_day", "unknown"].filter((k) => r.recipe[k]).map((k) => ` · ${k.replace("_", " ")}: ${esc(r.recipe[k])}`).join("")}</p>` : ""}
      <p><b>History of this set's read of record</b> (benchmark/reads_of_record.json, ${h.history_commits} commits) ${spark(r.history)}</p>
      <table class="ovt small"><thead><tr><th>since commit</th><th>date</th><th>run</th><th class="num">F1</th></tr></thead><tbody>${r.history.map((x) => `<tr><td class="mono">${esc(x.commit)}</td><td>${esc(x.date)}</td><td class="mono">${esc(x.run || "(not in the file)")}</td><td class="num">${f3(x.f1)}</td></tr>`).join("") || '<tr><td colspan="4" class="muted">no history</td></tr>'}</tbody></table>
    </div></td></tr>`;
}
// the finding that made the record first, then the newest others naming the run or its model; the rest in a tooltip
function fewFindings(r, n = 3) {
  const fs = r.findings || [];
  if (fs.length <= n) return findingChips(fs);
  const rest = fs.slice(n);
  return `${findingChips(fs.slice(0, n))} <span class="muted" title="${esc(rest.map((f) => f.id + " " + f.title).join("\n"))}">+${rest.length}</span>`;
}
const REC_HEAD = `<tr><th>test set</th><th>model · run</th><th class="num">F1 [95% CI]</th><th class="num">recall</th><th class="num">sign error rate [95% CI]</th><th class="num">wrong-tablet control</th><th class="num">tablets</th><th>since</th><th>finding</th></tr>`;
function drawRecords(h) {
  const grp = (t) => `<tr class="grp pgrp"><td colspan="9"><b>${esc(t)}</b></td></tr>`;
  let i = 0;
  // headline: the README's rows (README order), by period (the recipe's order), the external benchmark last
  const readme = h.rows.filter((r) => r.readme).sort((a, b) => a.readme.index - b.readme.index);
  const periodRows = (p) => readme.filter((r) => !r.external && r.period === p);
  let head = "";
  for (const [p, name] of Object.entries(h.periods || {})) {
    const rs = periodRows(p);
    head += grp(name);
    if (rs.length) head += rs.map((r) => recordRow(h, r, i++, "headline")).join("");
    else {
      const v = h.rows.filter((r) => r.period === p && r.role === "record" && r.set_role === "val");
      head += `<tr><td colspan="9" class="muted">No test read yet${v.length ? `: the period's validation read of record is ${v.map((r) => `<b>${esc(r.set_code)}</b> F1 ${f3(r.f1)} (${esc(r.model || "")})`).join(", ")}, below` : ""}.</td></tr>`;
    }
  }
  const ext = readme.filter((r) => r.external);
  if (ext.length) head += grp("External benchmark") + ext.map((r) => recordRow(h, r, i++, "headline")).join("");
  // val: the validation reads of record, by period; a test set's record that is no longer a README row (its row moved
  // to a newer version of the set) is named on one line
  const others = h.rows.filter((r) => !r.readme && r.role === "record" && r.set_role === "val");
  const former = h.rows.filter((r) => !r.readme && r.role === "record" && r.set_role !== "val");
  let val = "";
  for (const [p, name] of Object.entries(h.periods || {})) {
    const rs = others.filter((r) => r.period === p);
    if (rs.length) val += grp(name) + rs.map((r) => recordRow(h, r, i++, "val")).join("");
  }
  const rest = others.filter((r) => !(r.period in (h.periods || {})));
  if (rest.length) val += grp("Other sets") + rest.map((r) => recordRow(h, r, i++, "val")).join("");
  const pend = (h.pending || []).map((p) => `<span class="mono" title="${esc(p.note || "")}">${esc(p.set_code)}</span>`).join(", ");
  $("#resRecords").innerHTML = `<div class="thead"><h2>Headline results</h2><span class="muted">Earlier readers on each period's test sets</span></div>
    ${h.history_error ? `<p class="warn">${esc(h.history_error)}</p>` : ""}
    <p class="legend small">F1: line-aligned sign F1 with its 95% tablet-bootstrap interval · sign error rate: edits per visible gold sign (lower is better) · wrong-tablet control: the same read scored against other tablets' gold (what a read with no tablet-specific information gets) · click a row for its run, decode, notes and history.</p>
    <div class="ovwrap"><table class="ovt hlt"><thead>${REC_HEAD}</thead><tbody>${head}</tbody></table></div>
    <div class="thead"><h2>Validation reads of record</h2><span class="muted">the run each new comparison on a validation set starts from (benchmark/reads_of_record.json, <code>reg.py records</code>)</span></div>
    <div class="ovwrap"><table class="ovt hlt"><thead>${REC_HEAD}</thead><tbody>${val || '<tr><td colspan="9" class="muted">none</td></tr>'}</tbody></table></div>
    ${former.length ? `<p class="muted small">Test reads of record no longer in the comparison (their row moved to a newer version of the set): ${former.map((r) => `<a class="mono" href="#explore?run=${encodeURIComponent(r.run)}">${esc(r.set_code)}</a> F1 ${f3(r.f1)}`).join(", ")}.</p>` : ""}
    ${pend ? `<p class="muted small">Frozen, not read yet: ${pend}.</p>` : ""}`;
  $("#resRecords").querySelectorAll("tr.hl").forEach((tr) => (tr.onclick = (e) => { if (e.target.closest("a")) return; $(`#resRecords tr[data-d="${tr.dataset.i}"]`).classList.toggle("hidden"); }));
}

// ------------------------------------------------------------------ work
function ownerReviews(rows) {
  if (rows === undefined) return '<p class="warn">Restart the viewer to see pending owner reviews. The current list is in <code>notebook/IDEAS.md</code>.</p>';
  if (!rows.length) return '<p class="muted small">No pending owner decisions.</p>';
  const opened = new Set([...document.querySelectorAll("#ownerReviews details[open]")].map((el) => el.dataset.card));
  const entries = rows.map((r) => `<details data-card="${esc(r.id)}"${opened.has(r.id) ? " open" : ""}>
    <summary><strong>${esc(r.id)}</strong> &middot; ${esc(r.date)} &middot; ${esc(r.recommendation)}</summary>
    <ul><li><b>Evidence</b> &mdash; ${esc(r.evidence)}</li>
      <li><b>Counterargument</b> &mdash; ${esc(r.counter)}</li>
      <li><b>Revisit</b> &mdash; ${esc(r.revisit)}</li></ul>
    <a href="#ideas?id=${encodeURIComponent(r.id)}">Open ${esc(r.id)}</a>
  </details>`).join("");
  return `<section id="ownerReviews"><h3>Pending owner review (${rows.length})</h3>${entries}</section>`;
}

async function renderWork(refresh = false) {
  if (!refresh) $("#main").innerHTML = '<p class="pad muted">Reading QUEUE.md, the runner\'s records, the logs and the process list…</p>';
  let w; try { w = await api("/api/dash/work" + (refresh ? "?refresh=1" : "")); } catch (e) { $("#main").innerHTML = `<p class="pad">Work page failed: ${esc(e.message)}</p>`; return; }
  if (!location.hash.startsWith("#work")) return;
  const lvl = { critical: "✖", serious: "▲", warning: "!" };
  const alerts = w.alerts.length ? w.alerts.map((a) => `<div class="alert al-${a.level}"><span class="ico">${lvl[a.level] || "!"}</span><b>${esc(a.level)}</b> ${esc(a.text)} <span class="muted small">(${esc(a.source)})</span></div>`).join("") : '<div class="alert al-good"><span class="ico">✓</span><b>no alerts</b> <span class="muted small">(logs/ALERT, pueue, failed runs of the last 3 days)</span></div>';
  const gpu = w.queue.gpu.map((g, i) => `<tr><td class="num">${i + 1}</td><td><span class="status qs-${esc(g.state)}">${esc(g.state)}</span></td><td class="nw"><a href="#ideas?id=${esc(g.idea)}">${esc(g.idea)}</a></td><td class="mono small">${esc(g.name)}</td><td class="small">${esc(g.note)}${g.now ? `<br><span class="muted">${esc(g.now)}</span>` : ""}</td></tr>`).join("");
  const lanes = ["execution", "research"];
  const cpu = w.queue.cpu.some(c => !lanes.includes(c.lane))
    ? '<p class="alert al-warning">Restart the viewer to load the separate CPU queues.</p>'
    : lanes.map(lane => {
      const items = w.queue.cpu.filter(c => c.lane === lane);
      const title = lane === "execution" ? "Execution" : "Research";
      const rows = items.map((c, i) => `<tr><td class="num">${i + 1}</td>
        <td class="nw"><a href="#ideas?id=${esc(c.idea)}">${esc(c.idea)}</a></td>
        <td>${c.running ? `<span class="status qs-running">running ${esc(c.running)}</span> ` : ""}${esc(c.note)}</td></tr>`).join("");
      return `<section class="cpuLane"><h3>${title} <span class="muted small">${items.length} queued &middot; ${items.filter(c => c.running).length} running</span></h3>
        <div class="ovwrap"><table class="ovt" aria-label="${title} queue"><thead><tr><th>#</th><th>card</th><th>task</th></tr></thead>
        <tbody>${rows || '<tr><td colspan="3" class="muted">No tasks queued</td></tr>'}</tbody></table></div></section>`;
    }).join("");
  const outside = w.queue.outside.length ? `<h3>Running, not in QUEUE.md</h3><ul>${w.queue.outside.map((o) => `<li class="mono small">${esc(o.name)} <span class="muted">no GPU line names it</span></li>`).join("")}</ul>` : "";
  const top = w.by_card.slice(0, 20), maxH = Math.max(0.01, ...top.map((c) => c.gpu_hours));
  const bars = top.map((c) => `<div class="hbar" title="${esc(c.card)}: ${c.gpu_hours.toFixed(2)} GPU-h · ${c.runs} run(s): ${c.done} done, ${c.failed} failed${c.running ? `, ${c.running} running` : ""}"><span class="hk">${c.card === "(none)" ? "(no card)" : `<a href="#ideas?id=${esc(c.card)}">${esc(c.card)}</a>`}</span><span class="ht"><i style="width:${((100 * c.gpu_hours) / maxH).toFixed(1)}%"></i></span><span class="hv">${c.gpu_hours.toFixed(1)} h${c.failed ? ` <span class="muted">· ${c.failed} failed</span>` : ""}</span></div>`).join("");
  const jobs = w.jobs.map((j) => `<tr><td class="small nw">${esc(j.started || "")}</td><td class="small nw">${esc(j.ended || "")}</td><td class="num">${j.hours != null ? j.hours.toFixed(2) : "—"}</td><td><span class="status qs-${esc(j.status)}">${esc(j.status)}</span></td><td class="num">${j.exit ?? ""}</td><td class="nw">${j.card ? `<a href="#ideas?id=${esc(j.card)}">${esc(j.card)}</a>` : ""}</td><td class="mono small">${esc(j.name)}</td></tr>`).join("");
  $("#main").innerHTML = `<div class="thead"><h2>Queue</h2><span class="muted">notebook/QUEUE.md and the GPU runner at ${esc(w.at)} (processes: ${esc(w.processes)}; root ${esc(w.root)})${w.cached ? " · cached" : ""}</span><button class="b small" id="wkRefresh">refresh</button><span class="muted small">auto-refresh every 60 s</span></div>
    ${alerts}
    ${ownerReviews(w.owner_reviews)}
    <div class="workgrid">
      <section class="workWide"><h3>GPU queue <span class="muted small">The runner starts the first unfinished job.</span></h3>
      <div class="ovwrap"><table class="ovt"><thead><tr><th>#</th><th>state</th><th>card</th><th>job</th><th>note · progress</th></tr></thead><tbody>${gpu || '<tr><td colspan="5" class="muted">no GPU line</td></tr>'}</tbody></table></div>${outside}</section>
      <div class="workWide muted small">CPU tasks running &middot; ${Object.entries(w.queue.cpu_running).map(([g, n]) => `${esc(g)} ${n}`).join(" &middot; ")}</div>
      ${cpu}
      <div class="workWide workHistory">
        <section><h3>Latest runner jobs</h3><div class="ovwrap"><table class="ovt"><thead><tr><th>started</th><th>ended</th><th class="num">hours</th><th>status</th><th class="num">exit</th><th>card</th><th>job</th></tr></thead><tbody>${jobs}</tbody></table></div></section>
        <section><h3>GPU-hours by card <span class="muted small">${w.total_gpu_hours.toFixed(1)} h total including active jobs</span></h3>
          <div class="hbars">${bars || '<p class="muted">No runner jobs</p>'}</div></section>
      </div>
    </div>
    <p class="muted small">States from <code>scripts/docs/workqueue_view.py</code> (the runner's records, the logs and the process list). ETA: training steps only, from the last s/step lines of <code>logs/train_&lt;model&gt;.log</code>; validation passes and the job's later steps are not counted.</p>`;
  $("#wkRefresh").onclick = () => renderWork(true);
  clearInterval(DX.workTimer);
  DX.workTimer = setInterval(() => { if (location.hash.startsWith("#work") && !document.hidden) renderWork(true); else clearInterval(DX.workTimer); }, 60000);
}

// ------------------------------------------------------------------ training runs (#training, formerly #curves; I-305)
async function renderTraining(params) {
  const want = (params.get("models") || "").split(",").filter(Boolean);
  if (!DX.models) {
    $("#main").innerHTML = '<p class="pad muted">Loading the models with epochs…</p>';
    DX.models = (await api("/api/dash/curves")).models;
  }
  const opts = DX.models.map((m) => `<option value="${esc(m.model)}">${m.epochs} ep, best val SER ${f3(m.best)}</option>`).join("");
  $("#main").innerHTML = `<div class="thead"><h2>Training</h2><span class="muted">a model's training runs: its whole chain of stages, val SER and loss per epoch against a control, the recipe difference and the epochs (the registry's lineage, epochs, models and comparisons tables; <code>reg.py lineage</code> / <code>reg.py epochs</code> / <code>reg.py diff</code>)</span></div>
    <form class="toolbar ovbar" id="cvForm"><datalist id="cvModels">${opts}</datalist>
      <label>Model <input type="text" list="cvModels" id="cvA" value="${esc(want[0] || "")}" placeholder="e.g. na-face-01"></label>
      <label>against control <input type="text" list="cvModels" id="cvB" value="${esc(want[1] || "")}" placeholder="default: its job's control, else its parent"></label><button class="b">show</button></form><div id="cvBody">${want.length ? '<p class="muted">Loading…</p>' : `<p class="muted">${DX.models.length} models have epochs. Pick one; the control defaults to the one its job compared it with, else its parent.</p>`}</div>`;
  $("#cvForm").onsubmit = (e) => { e.preventDefault(); const ms = [$("#cvA").value.trim(), $("#cvB").value.trim()].filter(Boolean); if (ms.length) location.hash = "#training?models=" + ms.map(encodeURIComponent).join(","); };
  if (!want.length) return;
  let c; try { c = await api("/api/dash/curves?models=" + want.map(encodeURIComponent).join(",")); } catch (e) { $("#cvBody").innerHTML = `<p>${esc(e.message)}</p>`; return; }
  const ser = Object.entries(c.series), model = want[0], ctl = c.control;
  const fnd = Object.entries(c.findings || {}).map(([m, fs]) => `<p class="small"><b class="mono">${esc(m)}</b>: findings that name it ${findingChips(fs)}</p>`).join("");
  const alt = (ctl.alternatives || []).map((a) => `<li><a href="#training?models=${encodeURIComponent(model)},${encodeURIComponent(a.model)}" class="mono">${esc(a.model)}</a>: ${esc(a.why)}</li>`).join("");
  const ctlHtml = `<div class="panel ctlnote" id="cvCtl"><b>Control:</b> ${ctl.model ? `<span class="mono">${esc(ctl.model)}</span>` : "none"}${ctl.how === "given" ? " (named on the page)" : ` <span class="muted">(the default: ${ctl.how === "job" ? "a job's control" : ctl.how === "parent" ? "its parent" : "none found"})</span>`}. ${ctl.how === "given" ? "" : esc(ctl.why) + "."}
    <span class="muted small">The default is the first control a job compared the model with (in a job log: a traced <code>reg.py diff CONTROL MODEL</code>, a traced epoch gate <code>epoch_gate.py CONTROL MODEL</code>, or the spec's curve_vs line: the comparisons table; its own training job first; a replicate diff allowing only seed / init is never the default), else its parent (the model it was initialised from: the lineage table; a parent it took only the heads of is said), never an unrelated model.</span>${alt ? `<div class="small">Other candidates:<ul>${alt}</ul></div>` : ""}</div>`;
  const per = ser.filter(([, rows]) => rows.some((r) => r.val_by_period));
  const perCharts = per.map(([m, rows]) => {
    const ps = [...new Set(rows.flatMap((r) => Object.keys(r.val_by_period || {})))].sort();
    return lineChart(ps.map((p) => [p, rows.filter((r) => r.val_by_period && r.val_by_period[p] != null).map((r) => ({ epoch: r.epoch, v: r.val_by_period[p] }))]), "v", `${m}: val SER by period (each period's own val tablets)`);
  }).join("");
  const stat = Object.entries(c.status || {}).filter(([, s]) => s.unfinished).map(([m, s]) => `<div class="panel ctlnote"><b>${esc(m)} is unfinished</b>: ${esc(s.unfinished)}. ${s.lineage_source === "state.pt" ? "Its data, inits, val split and best val SER here are read from its state.pt (the lineage record train_face.py keeps there until it writes meta.json at the end), its options from its traced training command" : "Its recipe is read from its traced training command only"}; what is recorded at the end (n_train, the kept epoch) is not yet, so a recipe difference with it is provisional.</div>`).join("");
  const own = (c.status || {})[model] || {};
  const carried = own.carried ? `<p class="small"><b class="mono">${esc(model)}</b> from its init: ${esc(own.carried)}.</p>` : "";
  const gates = (c.gates || []).length ? `<div class="small"><b>Epoch gates</b> its jobs ran: <ul>${c.gates.map((g) => `<li>against <a class="mono" href="#training?models=${encodeURIComponent(model)},${encodeURIComponent(g.control)}">${esc(g.control)}</a> (${esc(g.log)}:${g.line}): ${esc(g.verdict || "no verdict file yet")}</li>`).join("")}</ul></div>` : "";
  const provisional = c.diff && c.diff.lines.some((l) => l.startsWith("RESULT: PROVISIONAL"));
  $("#cvBody").innerHTML = `${ctlHtml}${stat}${carried}${gates}${fnd}<div id="cvChain"></div>
    <h3>${esc(model)}${ctl.model || want[1] ? ` against ${esc(want[1] || ctl.model)}` : ""}: this stage only</h3>
    <div class="charts">${lineChart(ser, "val_ser", "val SER (lower is better)")}${lineChart(ser, "loss", "training loss")}${perCharts}</div>
    ${c.diff ? `<h3>Recipe difference (<code>reg.py diff ${esc(c.diff.control)} ${esc(c.diff.arm)}</code>)${provisional ? " <span class=\"muted small\">provisional: a model is unfinished (above); a field it records only at the end is marked, not counted</span>" : ""}</h3><pre class="diffpre">${esc(c.diff.lines.join("\n"))}</pre>` : ""}
    <div class="ovwrap"><table class="ovt"><thead><tr><th>model</th><th class="num">epoch</th><th class="num">loss</th><th class="num">val SER</th><th>val SER by period</th><th class="num">train s</th><th class="num">steps</th><th class="num">s/step</th><th>source</th></tr></thead><tbody>${ser.flatMap(([m, rows]) => rows.map((r) => `<tr><td class="mono small">${esc(m)}</td><td class="num">${r.epoch}</td><td class="num">${r.loss != null ? r.loss.toFixed(3) : "—"}</td><td class="num">${r.val_ser != null ? r.val_ser.toFixed(4) : "—"}</td><td class="small">${r.val_by_period ? Object.entries(r.val_by_period).map(([p, v]) => `${esc(p)} ${f3(v)}`).join(" · ") : ""}</td><td class="num">${r.train_s != null ? Math.round(r.train_s) : "—"}</td><td class="num">${r.steps ?? "—"}</td><td class="num">${r.s_per_step != null ? r.s_per_step.toFixed(3) : "—"}</td><td class="small">${esc(r.source)}</td></tr>`)).join("")}</tbody></table></div>`;
  const drawChain = () => {
    $("#cvChain").innerHTML = chainView(c.chain, !!DX.chainLine, !!DX.chainHeads);
    const t = $("#cvLine"); if (t) t.onchange = (e) => { DX.chainLine = e.target.checked; drawChain(); };
    const h = $("#cvHeads"); if (h) h.onchange = (e) => { DX.chainHeads = e.target.checked; drawChain(); };
  };
  drawChain();
}

// the whole chain: every stage's epochs end to end on one cumulative epoch axis, stage boundaries marked (IDEAS I-305).
// A stage that took only the heads of the one before (a new encoder: chain heads_boundary) starts a new trunk: the
// stages before it (heads_only) are its heads' ancestry, hidden unless asked for and then drawn apart, never as the
// model's trunk (2026-12-02: mp-face-20, a ConvNeXt trunk with ur3-face-00's heads, was drawn as ur3-face-00's heir).
function chainView(ch, withLine, withHeads) {
  const all = ch.stages, hasLine = all.some((s) => s.kind === "crnn" && s.model !== ch.model && !s.heads_only);
  const hb = ch.heads_boundary, hasHeads = all.some((s) => s.heads_only);
  const stages = [];
  let at = 0;
  for (const s of all) {
    if (s.heads_only ? !withHeads || (!withLine && s.kind === "crnn") : !withLine && s.kind === "crnn" && s.model !== ch.model) continue;
    stages.push({ ...s, start: at }); at += s.n || 0;
  }
  const head = `<h3>Whole chain of ${esc(ch.model)}: ${stages.length} stage${stages.length === 1 ? "" : "s"}, ${at} epochs</h3>`;
  const hbNote = hb ? `<p class="small ctlnote"><b>Heads only:</b> <span class="mono">${esc(hb.model)}</span> took only the heads (BiLSTMs, fc) and vocabulary of <span class="mono">${esc(hb.from)}</span>; its encoder${hb.encoder ? ` (${esc(hb.encoder)})` : ""} starts from ${esc(hb.encoder_from)}. The stages before it are the ancestry of its heads, not of its trunk${withHeads ? ": drawn grey, dashed" : ""}.</p>` : "";
  const toggle = (hasHeads ? `<label class="small"><input type="checkbox" id="cvHeads"${withHeads ? " checked" : ""}> include the stages its heads came from (not its trunk's)</label> ` : "")
    + (hasLine ? `<label class="small"><input type="checkbox" id="cvLine"${withLine ? " checked" : ""}> include the line-model (CRNN) stages the first face model was initialised from</label>` : "");
  if (stages.length < 2) return `${head}${hbNote}${toggle}<p class="muted small">${esc(ch.lineage)}: ${esc(ch.model)} is the only stage${hasLine || hasHeads ? " shown" : ""}.</p>`;
  const W = 1000, H = 300, L = 48, R = 16, T = 40, B = 30;
  const pts = stages.map((s) => s.rows.filter((r) => r.val_ser != null).map((r) => [s.start + r.epoch, r.val_ser, r.epoch]));
  const vals = pts.flat().map((p) => p[1]);
  let y0 = vals.length ? Math.min(...vals) : 0, y1 = vals.length ? Math.max(...vals) : 1;
  const pad = (y1 - y0) * 0.08 || 0.01; y0 -= pad; y1 += pad;
  const X = (v) => L + (at > 0 ? (v / at) * (W - L - R) : 0);
  const Y = (v) => T + (1 - (v - y0) / (y1 - y0)) * (H - T - B);
  const lr = (s) => (s.lr_scale == null ? "LR_SCALE unknown" : `LR ×${s.lr_scale}`);
  const tip = (s) => `${s.model}: chain epochs ${s.start + 1}–${s.start + s.n} (${s.n} epochs, ${s.n_how})\ndata: ${(s.data || []).join(", ") || "unknown"}\n${lr(s)}; keep ${s.keep ?? "unknown"}${s.kept_epoch ? `, kept epoch ${s.kept_epoch}` : ""}${s.from ? `\ninitialised from ${s.from} (${s.via})${s.carried ? `: ${s.carried}` : ""}` : ""}${s.heads_only ? "\nthe ancestry of the heads only: not this model's trunk" : ""}${s.unfinished ? `\nunfinished: ${s.unfinished}` : ""}\nval tablets ${s.val_pids_n ?? "?"}; best val SER ${f3(s.best_ser)}`;
  const yt = [...Array(5)].map((_, i) => y0 + ((y1 - y0) * i) / 4);
  const step = at > 60 ? 10 : 5, xt = [...Array(Math.floor(at / step) + 1)].map((_, i) => i * step);
  const bands = stages.map((s, i) => {
    const x = X(s.start), w = Math.max(0, X(s.start + s.n) - x), mine = s.model === ch.model;
    const lab = w > 46 ? `<text x="${(x + w / 2).toFixed(1)}" y="${i % 2 ? 26 : 14}" class="tick" text-anchor="middle">${esc(s.model.length * 6 > w ? s.model.replace(/^[a-z0-9]+-(face|crnn)-/, "") : s.model)}</text>` : "";
    const edge = hb && s.model === hb.model && i ? `<line x1="${x.toFixed(1)}" x2="${x.toFixed(1)}" y1="${T - 4}" y2="${H - B}" class="stedge heads"/><text x="${(x + 4).toFixed(1)}" y="${H - B - 6}" class="tick">heads only; new trunk</text>` : i ? `<line x1="${x.toFixed(1)}" x2="${x.toFixed(1)}" y1="${T - 4}" y2="${H - B}" class="stedge"/>` : "";
    return `<g><rect x="${x.toFixed(1)}" y="${T}" width="${w.toFixed(1)}" height="${H - T - B}" class="stband${i % 2 ? " odd" : ""}${mine ? " mine" : ""}${s.heads_only ? " headsonly" : ""}"><title>${esc(tip(s))}</title></rect>${lab}${edge}</g>`;
  }).join("");
  const lines = stages.map((s, i) => {
    const p = pts[i]; if (!p.length) return "";
    const col = s.model === ch.model ? CAT[1] : s.heads_only ? "var(--muted)" : CAT[0];
    const d = p.map(([a, b], k) => `${k ? "L" : "M"}${X(a).toFixed(1)},${Y(b).toFixed(1)}`).join("");
    return `<path d="${d}" fill="none" stroke="${col}" stroke-width="2"${s.heads_only ? ' stroke-dasharray="5 4"' : ""}/>${p.map(([a, b, e]) => `<circle cx="${X(a).toFixed(1)}" cy="${Y(b).toFixed(1)}" r="${e === s.kept_epoch ? 6 : 4}" fill="${e === s.kept_epoch ? "var(--panel)" : col}" stroke="${e === s.kept_epoch ? col : "var(--panel)"}" stroke-width="2"><title>${esc(`${s.model} epoch ${e} (chain epoch ${a}): val SER ${b.toFixed(4)}${e === s.kept_epoch ? " (the kept epoch)" : ""}\n${lr(s)}; data: ${(s.data || []).join(", ")}`)}</title></circle>`).join("")}`;
  }).join("");
  const unknown = stages.filter((s) => !s.rows.length);
  const svg = `<figure class="fig chart chainfig"><figcaption>val SER over the whole chain (lower is better; hover a stage for its data and LR)</figcaption><div class="legend small"><span class="lg"><i style="background:${CAT[0]}"></i>ancestor stages</span>${stages.some((s) => s.heads_only) ? `<span class="lg"><i style="background:var(--muted)"></i>its heads' ancestry only (dashed; not its trunk)</span>` : ""}<span class="lg"><i style="background:${CAT[1]}"></i>${esc(ch.model)}</span><span class="lg"><i style="background:var(--panel);border:2px solid var(--muted);box-sizing:border-box"></i>kept epoch (the weights the next stage started from)</span></div>
    <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="val SER over the cumulative epochs of ${esc(ch.model)}'s chain">${bands}
    ${yt.map((v) => `<line x1="${L}" x2="${W - R}" y1="${Y(v).toFixed(1)}" y2="${Y(v).toFixed(1)}" class="grid"/><text x="${L - 6}" y="${(Y(v) + 4).toFixed(1)}" class="tick" text-anchor="end">${v.toFixed(3)}</text>`).join("")}
    <line x1="${L}" x2="${W - R}" y1="${H - B}" y2="${H - B}" class="axis"/>
    ${xt.map((v) => `<text x="${X(v).toFixed(1)}" y="${H - B + 16}" class="tick" text-anchor="middle">${v}</text>`).join("")}
    <text x="${(L + W - R) / 2}" y="${H - 2}" class="tick" text-anchor="middle">epoch of the chain (cumulative)</text>${lines}</svg></figure>`;
  const rows = stages.map((s, i) => `<tr class="${s.model === ch.model ? "isbest" : ""}${s.heads_only ? " muted" : ""}"><td class="num">${i + 1}</td><td class="mono"><a href="#training?models=${encodeURIComponent(s.model)}">${esc(s.model)}</a>${s.heads_only ? ' <span class="small">(heads\' ancestry)</span>' : ""}</td><td class="small">${s.from ? `${esc(s.from)} <span class="muted">(${esc(s.via || "")})</span>${s.carried && s.init_carries !== "all" ? `<br><b>${esc(s.init_carries === "heads" ? "heads only" : s.init_carries)}</b>: ${esc(s.carried)}` : ""}` : "—"}</td><td class="num">${s.n ? `${s.start + 1}–${s.start + s.n}` : "—"}</td><td class="num">${s.n ?? "—"}${s.n_how === "recorded" ? "" : ` <span class="muted small">${esc(s.n_how)}</span>`}</td><td class="small">${esc((s.data || []).join(", ") || "unknown")}</td><td class="num">${s.lr_scale ?? "?"}</td><td>${esc(s.keep ?? "?")}${s.kept_epoch ? ` (${s.kept_epoch})` : ""}</td><td class="num">${f3(s.best_ser)}</td><td class="num">${s.val_pids_n ?? "?"}</td><td class="small" title="${esc(s.job || "")}">${esc(String(s.job || "").length > 70 ? String(s.job).slice(0, 70) + "…" : s.job || "")}</td></tr>`).join("");
  return `${head}${hbNote}${toggle}${svg}
    <p class="muted small">Each stage's val SER is measured on that stage's own validation tablets (its data's val split), so a step at a boundary is a change of yardstick as much as of the model. Stages come from ${esc(ch.lineage)} (<code>reg.py lineage ${esc(ch.model)}</code>), epochs from the epochs table (meta.json and the training logs).${unknown.length ? ` No epoch values recorded for ${unknown.map((s) => esc(s.model)).join(", ")}: drawn ${unknown.some((s) => s.n) ? "at their planned length" : ""}${unknown.some((s) => !s.n) ? " 0 wide where the length is unknown" : ""}, without points.` : ""}</p>
    <div class="ovwrap"><table class="ovt"><thead><tr><th class="num">stage</th><th>model</th><th>initialised from</th><th class="num">chain epochs</th><th class="num">epochs</th><th>data</th><th class="num">LR ×</th><th>keep (epoch)</th><th class="num">best val SER</th><th class="num">val tablets</th><th>job</th></tr></thead><tbody>${rows}</tbody></table></div>`;
}
function lineChart(series, key, title) {
  const W = 520, H = 240, L = 48, R = 110, T = 14, B = 30;
  const pts = series.map(([m, rows]) => [m, rows.filter((r) => r[key] != null).map((r) => [r.epoch, r[key]])]);
  const all = pts.flatMap(([, p]) => p);
  if (!all.length) return `<figure class="fig chart"><figcaption>${esc(title)}</figcaption><p class="muted pad">no values</p></figure>`;
  const x0 = Math.min(...all.map((p) => p[0])), x1 = Math.max(...all.map((p) => p[0]));
  let y0 = Math.min(...all.map((p) => p[1])), y1 = Math.max(...all.map((p) => p[1]));
  const pad = (y1 - y0) * 0.08 || 0.01; y0 -= pad; y1 += pad;
  const X = (v) => L + (x1 > x0 ? ((v - x0) / (x1 - x0)) * (W - L - R) : (W - L - R) / 2);
  const Y = (v) => T + (1 - (v - y0) / (y1 - y0)) * (H - T - B);
  const ticks = 4, yt = [...Array(ticks + 1)].map((_, i) => y0 + ((y1 - y0) * i) / ticks);
  const xt = [...new Set(all.map((p) => p[0]))].sort((a, b) => a - b);
  const xstep = Math.max(1, Math.ceil(xt.length / 10));
  const lines = pts.map(([m, p], i) => {
    if (!p.length) return "";
    const col = CAT[i % CAT.length];
    const d = p.map(([a, b], k) => `${k ? "L" : "M"}${X(a).toFixed(1)},${Y(b).toFixed(1)}`).join("");
    const last = p[p.length - 1];
    return `<path d="${d}" fill="none" stroke="${col}" stroke-width="2"/>${p.map(([a, b]) => `<circle cx="${X(a).toFixed(1)}" cy="${Y(b).toFixed(1)}" r="4" fill="${col}" stroke="var(--panel)" stroke-width="2"><title>${esc(m)} epoch ${a}: ${b.toFixed(4)}</title></circle>`).join("")}<text x="${(X(last[0]) + 8).toFixed(1)}" y="${(Y(last[1]) + 4 + i * 2).toFixed(1)}" class="dlab">${esc(m)}</text>`;
  }).join("");
  const legend = pts.map(([m], i) => `<span class="lg"><i style="background:${CAT[i % CAT.length]}"></i>${esc(m)}</span>`).join("");
  return `<figure class="fig chart"><figcaption>${esc(title)}</figcaption><div class="legend small">${legend}</div><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(title)} by epoch">
    ${yt.map((v) => `<line x1="${L}" x2="${W - R}" y1="${Y(v).toFixed(1)}" y2="${Y(v).toFixed(1)}" class="grid"/><text x="${L - 6}" y="${(Y(v) + 4).toFixed(1)}" class="tick" text-anchor="end">${v.toFixed(3)}</text>`).join("")}
    <line x1="${L}" x2="${W - R}" y1="${H - B}" y2="${H - B}" class="axis"/>
    ${xt.filter((_, i) => i % xstep === 0).map((v) => `<text x="${X(v).toFixed(1)}" y="${H - B + 16}" class="tick" text-anchor="middle">${v}</text>`).join("")}
    <text x="${(L + W - R) / 2}" y="${H - 2}" class="tick" text-anchor="middle">epoch</text>${lines}</svg></figure>`;
}

// ------------------------------------------------------------------ ideas
async function renderIdeas(params) {
  if (!DX.ideas) DX.ideas = (await api("/api/dash/ideas")).ideas;
  const st = DX.ideaF = DX.ideaF || { status: "open", tier: "", kind: "", q: "" };
  const uniq = (k) => [...new Set(DX.ideas.map((i) => String(i[k] ?? "")))].sort();
  const sel = (id, k) => `<select id="${id}"><option value="">all</option>${k === "status" ? '<option value="open"' + (st.status === "open" ? " selected" : "") + ">open (not done / killed)</option>" : ""}${uniq(k).map((v) => `<option${st[k] === v ? " selected" : ""}>${esc(v)}</option>`).join("")}</select>`;
  const shown = DX.ideas.filter((i) => (!st.status || (st.status === "open" ? !["done", "killed"].includes(i.status) : i.status === st.status))
    && (!st.tier || String(i.tier) === st.tier) && (!st.kind || i.kind === st.kind)
    && (!st.q || (i.id + " " + i.title).toLowerCase().includes(st.q.toLowerCase())))
    .sort((a, b) => (String(a.tier).localeCompare(String(b.tier))) || ((a.rank ?? 999) - (b.rank ?? 999)));
  const open = params.get("id");
  $("#main").innerHTML = `<div class="thead"><h2>Ideas</h2><span class="muted">${shown.length} of ${DX.ideas.length} cards (notebook/ideas/, by tier and rank; edit them with <code>scripts/docs/nb.py</code>)</span></div>
    <div class="toolbar ovbar"><label>Status ${sel("idS", "status")}</label><label>Tier ${sel("idT", "tier")}</label><label>Kind ${sel("idK", "kind")}</label><label>Find <input type="text" id="idQ" value="${esc(st.q)}" placeholder="id or title"></label></div>
    <div class="ideagrid"><div class="ovwrap"><table class="ovt"><thead><tr><th>id</th><th>tier</th><th class="num">rank</th><th>status</th><th>kind</th><th>title</th><th>findings</th></tr></thead><tbody>
    ${shown.map((i) => `<tr class="${i.id === open ? "isbest" : ""}"><td class="mono"><a href="#ideas?id=${esc(i.id)}">${esc(i.id)}</a></td><td>${esc(i.tier)}</td><td class="num">${i.rank ?? ""}</td><td><span class="status qs-${esc(i.status)}" title="${esc(i.state || "")}">${esc(i.status)}</span></td><td>${esc(i.kind)}</td><td class="small">${esc(String(i.title || "").slice(0, 160))}</td><td class="small">${(i.findings || []).map((f) => findingLink(f)).join(", ")}</td></tr>`).join("")}
    </tbody></table></div><div id="idCard" class="panel idcard">${open ? '<p class="muted">Loading…</p>' : '<p class="muted">Click an id to read its card.</p>'}</div></div>`;
  const go = () => renderIdeas(params);
  $("#idS").onchange = (e) => { st.status = e.target.value; go(); };
  $("#idT").onchange = (e) => { st.tier = e.target.value; go(); };
  $("#idK").onchange = (e) => { st.kind = e.target.value; go(); };
  $("#idQ").onchange = (e) => { st.q = e.target.value; go(); };
  if (open) {
    try { const t = await api("/api/dash/idea/" + encodeURIComponent(open)); $("#idCard").innerHTML = `<pre class="cardtext">${esc(t.text)}</pre>`; }
    catch (e) { $("#idCard").innerHTML = `<p>${esc(open)}: ${esc(e.message)}</p>`; }
  }
}

// ------------------------------------------------------------------ findings (IDEAS I-304)
async function renderFindings(params) {
  if (!DX.findings) DX.findings = await api("/api/dash/findings");
  const all = DX.findings.findings;
  const st = DX.findF = DX.findF || { status: "current", period: "", q: "" };
  const shown = all.filter((f) => (!st.status || f.status === st.status) && (!st.period || (f.periods || []).includes(st.period))
    && (!st.q || [f.id, f.title, (f.cards || []).join(" "), (f.models || []).join(" "), (f.runs || []).join(" "), (f.sets || []).join(" "), f.replaces || ""].join(" ").toLowerCase().includes(st.q.toLowerCase())))
    .slice().reverse();
  const open = params.get("id");
  const opt = (v, cur, label) => `<option value="${esc(v)}"${cur === v ? " selected" : ""}>${esc(label || v || "all")}</option>`;
  $("#main").innerHTML = `<div class="thead"><h2>Findings</h2><span class="muted">${shown.length} of ${all.length} findings, newest first (one result each: notebook/findings/F-NNNN.md; <code>nb.py finding new / show / query</code>, <code>reg.py findings</code>). The legacy sections §0–§${DX.findings.sections.length - 1} open by reference.</span></div>
    <div class="toolbar ovbar"><label>Status <select id="fdS">${opt("", st.status)}${opt("current", st.status)}${opt("superseded", st.status)}</select></label>
      <label>Period <select id="fdP">${opt("", st.period)}${DX.findings.periods.map((p) => opt(p, st.period)).join("")}</select></label>
      <label>Find <input type="text" id="fdQ" value="${esc(st.q)}" placeholder="id, title, card, model, run, set"></label>
      <form id="fdGo" class="inline"><label>Open <input type="text" id="fdR" placeholder="F-0012, §86 item 12, §90"></label></form></div>
    <div class="ideagrid"><div class="ovwrap"><table class="ovt"><thead><tr><th>id</th><th>date</th><th>periods</th><th>title</th><th>cards</th></tr></thead><tbody>
    ${shown.map((f) => `<tr class="${f.id === open ? "isbest" : ""}"><td class="nw">${findingLink(f.id)}${f.status === "superseded" ? `<br><span class="muted small">superseded by ${findingLink(f.superseded_by)}</span>` : ""}</td><td class="nw small">${esc(f.date)}</td><td class="small">${esc((f.periods || []).join(", "))}</td><td class="small">${esc(String(f.title || "").slice(0, 220))}</td><td class="small">${(f.cards || []).map((c) => `<a href="#ideas?id=${esc(c)}">${esc(c)}</a>`).join(" ")}</td></tr>`).join("")}
    </tbody></table></div><div id="fdCard" class="panel idcard">${open ? '<p class="muted">Loading…</p>' : '<p class="muted">Click an id to read the finding.</p>'}</div></div>`;
  const go = () => renderFindings(params);
  $("#fdS").onchange = (e) => { st.status = e.target.value; go(); };
  $("#fdP").onchange = (e) => { st.period = e.target.value; go(); };
  $("#fdQ").onchange = (e) => { st.q = e.target.value; go(); };
  $("#fdGo").onsubmit = (e) => { e.preventDefault(); const r = $("#fdR").value.trim(); if (r) location.hash = "#findings?id=" + encodeURIComponent(r); };
  if (!open) return;
  let t; try { t = await api("/api/dash/finding/" + encodeURIComponent(open)); } catch (e) { $("#fdCard").innerHTML = `<p>${esc(open)}: ${esc(e.message)}</p>`; return; }
  const meta = t.legacy ? "" : `<p class="small">${["models", "runs", "sets"].filter((k) => (t[k] || []).length).map((k) => `<b>${k}:</b> ${t[k].map((x) => k === "runs" ? `<a class="mono" href="#explore?run=${encodeURIComponent(x)}">${esc(x)}</a>` : k === "models" ? `<a class="mono" href="#training?models=${encodeURIComponent(x)}">${esc(x)}</a>` : `<span class="mono">${esc(x)}</span>`).join(", ")}`).join(" · ")}</p>
    ${t.superseded_by ? `<p class="warn">Superseded by ${findingLink(t.superseded_by)}.</p>` : ""}${(t.supersedes || []).length ? `<p class="small">Supersedes ${t.supersedes.map((x) => findingLink(x)).join(", ")}.</p>` : ""}
    ${(t.cited_by || []).length ? `<p class="small"><b>cited in the findings of</b> ${(t.cited_by || []).map((c) => `<a href="#ideas?id=${esc(c)}">${esc(c)}</a>`).join(" ")}</p>` : ""}
    ${t.numbers.length ? `<p class="small"><b>Numbers from its records</b> (sources; rendered, not copied):</p><pre class="diffpre">${esc(t.numbers.join("\n"))}</pre>` : ""}`;
  $("#fdCard").innerHTML = `<p class="muted small">${esc(t.file)}</p>${meta}<pre class="cardtext">${esc(t.text)}</pre>`;
}

import { assetPath } from "./asset-path";
import { parseEdition, readingProblem, reviseEdition, type Edition, type EditionSource, type Reading } from "../lib/atf";
import { asset } from "./concordance-asset";
import { sha256Hex } from "./load-photo";
import { element, link } from "./photo-controls";
import { initRevisedParallels } from "./revised-parallels";

function download(name: string, text: string, type: string) {
  const file = new Blob([text], { type: `${type};charset=utf-8` });
  const link = element("a");
  link.href = URL.createObjectURL(file);
  link.download = name;
  link.click();
  setTimeout(() => { URL.revokeObjectURL(link.href); }, 30000);
}

function rowEditor(line: Reading, onEdit: (value: string, invalid: boolean) => void) {
  const row = element("div", "", "revision");
  const label = element("label", `${line.label}.`, "mono");
  const original = element("p", line.original, "mono wrap-anywhere text-muted");
  const controls = element("div", "", "col-start-2 md:col-start-3");
  const field = element("textarea", "", "mono");
  field.id = `row-${line.row}`;
  field.ariaLabel = `${line.section} ${line.label}. Revised reading`;
  field.rows = 1;
  field.autocomplete = "off";
  field.spellcheck = false;
  field.autocapitalize = "off";
  field.setAttribute("autocorrect", "off");
  field.value = line.original;
  label.htmlFor = field.id;
  const reset = element("button", "Revert", "text-xs");
  reset.type = "button";
  reset.hidden = true;
  const warning = element("p", "", "text-xs font-semibold");
  warning.id = `issue-${line.row}`;
  field.setAttribute("aria-describedby", warning.id);
  function update() {
    const changed = field.value !== line.original;
    const problem = changed ? readingProblem(field.value) : null;
    warning.textContent = problem ?? "";
    field.setAttribute("aria-invalid", String(!!problem));
    row.toggleAttribute("data-changed", changed);
    reset.hidden = !changed;
    onEdit(field.value, !!problem);
  }
  field.oninput = update;
  reset.onclick = () => {
    field.value = line.original;
    update();
    field.focus();
  };
  controls.append(field, warning, reset);
  row.append(label, original, controls);
  return row;
}

function setupEditor(root: HTMLElement, edition: Edition, source: EditionSource, onChange: () => void) {
  const rows = root.querySelector<HTMLElement>("[data-readings]")!;
  const summary = root.querySelector<HTMLElement>("[data-summary]")!;
  const save = root.querySelector<HTMLButtonElement>("[data-save]")!;
  const log = root.querySelector<HTMLButtonElement>("[data-log]")!;
  const edits = new Map<number, string>();
  const problems = new Set<number>();
  let dirty = false;
  function refresh() {
    const count = edits.size;
    save.disabled = log.disabled = !!problems.size;
    const changed = count ? `${count} changed` : "Unchanged";
    summary.textContent = problems.size ? `${changed} · ${problems.size} to fix` : changed;
    dirty = count > 0;
    onChange();
  }
  const readings = new Map(edition.readings.map((line) => [line.row, line]));
  edition.rows.forEach((raw, i) => {
    if (raw.startsWith("@")) rows.append(element("h3", raw.trim().slice(1), "mt-3 font-semibold"));
    if (raw.startsWith("$")) rows.append(element("p", raw.trim(), "mono text-muted"));
    const line = readings.get(i);
    if (!line) return;
    rows.append(rowEditor(line, (value, invalid) => {
      if (value === line.original) edits.delete(i);
      else edits.set(i, value);
      if (invalid) problems.add(i);
      else problems.delete(i);
      refresh();
    }));
  });
  refresh();
  save.onclick = () => {
    const { atf } = reviseEdition(edition, source, edits);
    download(`${source.tablet}.${edits.size ? "revised." : ""}atf`, atf, "text/plain");
    dirty = false;
    summary.textContent = "Download requested. Check the file before leaving.";
  };
  log.onclick = () => {
    const { record } = reviseEdition(edition, source, edits);
    download(`${source.tablet}.changes.json`, JSON.stringify(record, null, 2), "application/json");
  };
  window.addEventListener("beforeunload", (event) => {
    if (dirty) event.preventDefault();
  });
  return { edits, problems };
}

export async function findEdition(directory: string, tablet: string) {
  // The release also includes museum numbers such as BM.37287 and 1880,1112.2204.
  const missing = "Choose a tablet with a released ATF edition.";
  if (!/^(?:P\d{6}|[A-Za-z0-9][A-Za-z0-9,_-]*(?:\.[A-Za-z0-9,_-]+)+)$/.test(tablet)) throw new Error(missing);
  const prefix = (await sha256Hex(new TextEncoder().encode(tablet).buffer)).slice(0, 2);
  const digest = (await asset<Record<string, string>>(directory))[prefix];
  if (!digest) throw new Error(missing);
  const rows = await asset<[string, string, number, string, number][]>(digest);
  const entry = rows.find(([id]) => id === tablet);
  if (!entry) throw new Error(missing);
  return entry;
}

export async function initEditor() {
  const root = document.querySelector<HTMLElement>("[data-edit]")!;
  const status = root.querySelector<HTMLElement>("[data-status]")!;
  try {
    const { release, editions, site } = root.dataset;
    const tablet = new URLSearchParams(location.search).get("tablet") ?? "";
    const [, sha256, count, photo, tid] = await findEdition(editions!, tablet);
    const path = assetPath(`/tablets/${tablet}.atf`);
    const res = await fetch(path);
    if (!res.ok) throw new Error(`Original ATF unavailable (HTTP ${res.status}).`);
    const bytes = await res.arrayBuffer();
    if (await sha256Hex(bytes) !== sha256) throw new Error("Original ATF differs from the release.");
    const text = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(bytes);
    const edition = parseEdition(text, tablet, count);
    const source = { tablet, release: release!, photo, url: new URL(path, site).href, sha256 };
    root.querySelector<HTMLElement>("[data-heading]")!.textContent = `${tablet} · ${count} lines · Release ${source.release}`;
    root.querySelector<HTMLElement>("[data-photo-source]")!.textContent = `Photo source · ${photo}`;
    const check = link("Check the tablet in a new tab", `/tablets/${tablet}/`);
    check.target = "_blank";
    check.rel = "noopener";
    const original = link("Download original ATF", path);
    original.download = "";
    root.querySelector("[data-edition-links]")!.replaceChildren(check, original);
    root.querySelector<HTMLElement>("[data-raw]")!.textContent = text;
    let changed = () => {};
    const state = setupEditor(root, edition, source, () => { changed(); });
    changed = initRevisedParallels(root, { tablet, tid, edition, ...state });
    root.querySelector<HTMLElement>("[data-editor]")!.hidden = false;
    status.textContent = "";
  } catch (error) {
    status.textContent = `Cannot edit this copy. ${(error as Error).message}`;
  }
}

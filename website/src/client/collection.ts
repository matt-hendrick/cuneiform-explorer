import {
  parseCollection, previewCollection, resolveEntry, sameReference, serializeCollection,
  type Catalogue, type Entry,
} from "../lib/collection";
import { resolvePassage } from "../lib/passage-link";
import { collectionIndex, type Index } from "./collection-index";
import { setupRecovery } from "./recovery";
import { copyButton } from "./copy";
import { element, link } from "./photo-controls";

function describe(cat: Catalogue, entry: Entry) {
  const item = element("li");
  const resolved = resolveEntry(cat, entry);
  const title = element("p", "", "font-semibold");
  if (resolved) {
    const open = link([entry.tablet, resolved.label].filter(Boolean).join(" · "), resolved.path);
    open.target = "_blank";
    open.rel = "noopener";
    title.append(open);
  } else {
    title.append(entry.tablet, " · Unavailable in this release");
  }
  title.append(` · Release ${entry.release}`);
  item.append(title);
  if (resolved && resolved.citation !== entry.citation) {
    item.append(element("p", "The saved citation differs from the current citation."));
  }
  const details = element("details", "", "mt-1");
  details.append(element("summary", "Saved citation", "cursor-pointer text-link"), element("p", entry.citation, "my-2 select-all"));
  item.append(details);
  return item;
}

function setupAdd(root: HTMLElement, cat: Catalogue & Index, add: (entry: Entry, passage?: string) => void) {
  const form = root.querySelector("form")!;
  const input = root.querySelector<HTMLInputElement>("[data-id]")!;
  const from = root.querySelector<HTMLSelectElement>("[data-from]")!;
  const to = root.querySelector<HTMLSelectElement>("[data-to]")!;
  const status = root.querySelector<HTMLElement>("[data-status]")!;
  const list = root.querySelector("datalist")!;
  const ids = Array.from(cat.directory.keys()).sort();
  function suggest() {
    const prefix = input.value.trim().toUpperCase();
    list.replaceChildren();
    if (!prefix || prefix.length > 30) return;
    for (const id of ids) {
      if (id.startsWith(prefix)) list.append(new Option(id, id));
      if (list.options.length === 20) break;
    }
  }
  const submit = form.querySelector<HTMLButtonElement>('[type="submit"]')!;
  let generation = 0;
  let listed: string | undefined;
  function selectLines() {
    to.disabled = !from.value;
    to.selectedIndex = from.selectedIndex;
    for (const option of to.options) option.disabled = option.index < from.selectedIndex;
  }
  async function populate() {
    const current = ++generation;
    const id = input.value.trim();
    listed = undefined;
    from.length = to.length = 1;
    selectLines();
    submit.disabled = false;
    submit.textContent = "Add";
    if (status.dataset.lookup) {
      status.textContent = "";
      delete status.dataset.lookup;
    }
    if (!cat.directory.has(id)) return;
    if (!cat.tablets.has(id)) {
      status.dataset.lookup = "loading";
      status.textContent = "Loading lines…";
      submit.disabled = true;
      try {
        await cat.lookupTablet(id);
      } catch {
        if (current === generation) {
          status.textContent = "Could not load lines.";
          submit.textContent = "Retry";
        }
        return;
      } finally {
        if (current === generation) submit.disabled = false;
      }
      if (current !== generation) return;
      status.textContent = "";
      delete status.dataset.lookup;
    }
    listed = id;
    const lines = cat.tablets.get(id)?.[2] ?? [];
    for (const field of [from, to]) {
      lines.forEach(([n, label], i) => { field.add(new Option(`${i + 1} · ${label}`, String(n))); });
    }
    selectLines();
  }
  from.onchange = selectLines;
  input.oninput = () => { suggest(); void populate(); };
  input.defaultValue = new URLSearchParams(location.search).get("tablet") ?? "";
  void populate();
  function entryFor(value: string, start = "", end = "") {
    const ref = parseReference(value, start, end, cat);
    const resolved = resolveEntry(cat, ref);
    if (!resolved && ref.hit !== null) throw new Error("The cited sign range is unavailable.");
    if (!resolved) throw new Error("Choose a tablet ID or passage available in this release.");
    return { entry: { ...ref, citation: resolved.citation, note: "" }, label: resolved.label };
  }
  // A passage forwarded in the fragment stays local until the reader confirms.
  const pending = root.querySelector<HTMLElement>("[data-pending]")!;
  async function showPending() {
    const hash = location.hash;
    pending.replaceChildren();
    pending.hidden = !hash.startsWith("#/passage/");
    if (pending.hidden) return;
    pending.textContent = "Checking passage…";
    try {
      await cat.privateIndex();
      if (location.hash !== hash) return;
      pending.replaceChildren();
      const { entry, label } = entryFor(hash.slice(1));
      const passage = `${entry.tablet} · ${label}`;
      const button = element("button", "Add passage", "mt-2");
      button.type = "button";
      button.onclick = () => {
        // The URL can change just before its hashchange event arrives.
        if (location.hash !== hash) return;
        add(entry, passage);
        history.replaceState(null, "", location.pathname + location.search);
        void showPending();
        status.focus();
      };
      pending.append(element("h2", "Passage to add"), element("p", passage, "mt-1 font-semibold"),
        element("p", "Confirm to add this passage to the collection in this tab."), button);
    } catch (error) {
      if (location.hash === hash) pending.textContent = (error as Error).message;
    }
  }
  window.addEventListener("hashchange", () => { void showPending(); });
  void showPending();
  form.onsubmit = async (event) => {
    event.preventDefault();
    const current = generation;
    const id = input.value.trim();
    if (cat.directory.has(id) && listed !== id) {
      await populate();
      return;
    }
    try {
      if (id.includes("/passage/")) {
        submit.disabled = true;
        status.dataset.lookup = "loading";
        status.textContent = "Checking passage…";
        await cat.privateIndex();
      }
      if (current !== generation || input.matches(":disabled")) return;
      delete status.dataset.lookup;
      add(entryFor(id, from.value, to.value).entry);
    } catch (error) {
      if (current === generation && !input.matches(":disabled")) status.textContent = (error as Error).message;
    } finally {
      if (current === generation) submit.disabled = false;
    }
  };
}

function parseReference(value: string, start: string, end: string, cat: Catalogue) {
  const { release, source } = cat;
  if (cat.tablets.has(value)) {
    return { tablet: value, release, source, hit: null, from: start ? Number(start) : null, to: end ? Number(end) : null };
  }
  // Read identifiers only. Never follow an address pasted by the user.
  const url = new URL(value, location.origin);
  const tablet = url.searchParams.get("tablet") ?? "";
  const info = cat.tablets.get(tablet);
  if (!info || url.pathname !== "/passage/") throw new Error("Enter a tablet ID or a passage link from this release.");
  const lines = info[2].map(([line]) => ({ line }));
  const range = resolvePassage(url.searchParams, cat, lines);
  if (url.searchParams.getAll("hit").length > 1) throw new Error("The cited sign range is ambiguous.");
  return { tablet, release, source, hit: url.searchParams.get("hit"), from: lines[range.start]!.line, to: lines[range.end]!.line };
}

function setupEditor(root: HTMLElement, cat: Catalogue & Index) {
  const entries: Entry[] = [];
  const list = root.querySelector<HTMLElement>("[data-entries]")!;
  const count = root.querySelector<HTMLElement>("[data-count]")!;
  const status = root.querySelector<HTMLElement>("[data-status]")!;
  const download = root.querySelector<HTMLButtonElement>("[data-download]")!;
  const editor = root.querySelector<HTMLFieldSetElement>("[data-editor]")!;
  let dirty = false;
  window.addEventListener("beforeunload", (event) => {
    if (dirty) event.preventDefault();
  });
  function notify(complete: boolean) {
    dirty = !complete;
    status.textContent = complete ? "" : "Unsaved changes. Download to keep a copy.";
    count.textContent = `${entries.length} ${entries.length === 1 ? "entry" : "entries"}`;
    download.disabled = false;
  }
  const autosave = setupRecovery(root, entries, append, notify, cat.privateIndex);
  function changed() { notify(autosave()); }
  function append(entry: Entry) {
    entries.push(entry);
    const item = describe(cat, entry);
    const label = element("label", "Private note", "mt-3 block");
    const note = element("textarea");
    note.rows = 2;
    note.autocomplete = "off";
    note.spellcheck = false;
    note.value = entry.note;
    note.oninput = () => { entry.note = note.value; changed(); };
    label.append(note);
    const actions = element("div", "", "mt-2 flex flex-wrap gap-2 text-xs");
    const copy = element("button", "Copy citation");
    copyButton(copy, () => entry.citation);
    const remove = element("button", "Remove");
    remove.onclick = () => {
      if (entry.note && !confirm("Remove this entry and its private note?")) return;
      entries.splice(entries.indexOf(entry), 1);
      item.remove();
      changed();
    };
    actions.append(copy, remove);
    item.append(label, actions);
    list.append(item);
  }
  setupAdd(root, cat, (entry, passage) => {
    const existing = entries.findIndex((other) => sameReference(entry, other));
    if (existing >= 0) {
      status.textContent = "Already in this collection." + (dirty ? " Download to keep a copy." : "");
      if (!passage) list.children[existing]!.querySelector("textarea")!.focus();
      return;
    }
    append(entry);
    changed();
    if (passage) {
      status.textContent = `Added ${passage} to this tab. ` + (dirty ? "Download to keep a copy." : "Saved in this browser.");
    } else list.lastElementChild!.querySelector("textarea")!.focus();
  });
  download.onclick = () => {
    const blob = new Blob([serializeCollection(entries)], { type: "application/json" });
    const href = URL.createObjectURL(blob);
    const save = link("", href);
    save.download = "cuneiform-collection.json";
    save.click();
    setTimeout(() => { URL.revokeObjectURL(href); }, 30000);
    dirty = false;
    status.textContent = "Download requested. Check your file before leaving.";
  };
  editor.disabled = false;
  setupImport(root, cat, entries, (additions) => {
    additions.forEach(append);
    changed();
  });
}

function setupImport(root: HTMLElement, cat: Catalogue & Index, entries: Entry[], merge: (incoming: Entry[]) => void) {
  const file = root.querySelector<HTMLInputElement>("[data-file]")!;
  const status = root.querySelector<HTMLElement>("[data-status]")!;
  const preview = root.querySelector<HTMLElement>("[data-preview]")!;
  const proposed = root.querySelector<HTMLElement>("[data-proposed]")!;
  const apply = root.querySelector<HTMLButtonElement>("[data-merge]")!;
  const cancel = root.querySelector<HTMLButtonElement>("[data-cancel]")!;
  const editor = root.querySelector<HTMLFieldSetElement>("[data-editor]")!;
  const recovery = root.querySelector<HTMLElement>("[data-recovery]")!;
  const pending = root.querySelector<HTMLElement>("[data-pending]")!;
  function close() {
    pending.inert = recovery.inert = false;
    editor.disabled = file.disabled = false;
    preview.hidden = true;
    proposed.replaceChildren();
    apply.onclick = null;
    file.value = "";
    file.focus();
  }
  cancel.onclick = () => {
    close();
    status.textContent = "Import cancelled. Collection unchanged.";
  };
  const prepare = root.querySelector<HTMLButtonElement>("[data-import]")!;
  const progress = root.querySelector<HTMLElement>("[data-import-status]")!;
  prepare.disabled = false;
  prepare.onclick = async () => {
    prepare.disabled = true;
    progress.textContent = "Loading references for offline checking…";
    try {
      await cat.privateIndex();
      progress.textContent = "";
      prepare.hidden = true;
      root.querySelector<HTMLElement>("[data-picker]")!.hidden = false;
      file.disabled = false;
      file.focus();
    } catch {
      progress.textContent = "Could not load references. Try importing again.";
      prepare.disabled = false;
    }
  };
  file.onchange = async () => {
    const selected = file.files?.[0];
    if (!selected) return;
    pending.inert = recovery.inert = true;
    file.disabled = editor.disabled = true;
    try {
      const text = new TextDecoder("utf-8", { fatal: true }).decode(await selected.arrayBuffer());
      const rows = previewCollection(entries, parseCollection(text));
      const additions = rows.filter((row) => row.status !== "duplicate").map((row) => row.entry);
      for (const row of rows) {
        const item = describe(cat, row.entry);
        const label = row.status === "duplicate" ? "Duplicate · skip" : row.status === "conflict" ? "Conflict · keep both" : "New";
        item.prepend(element("strong", label));
        item.append(element("p", row.entry.note, "mt-1 whitespace-pre-wrap"));
        proposed.append(item);
      }
      status.textContent = `${rows.length} in file · ${additions.length} to add · ${rows.length - additions.length} duplicates`;
      apply.textContent = `Import ${additions.length}`;
      apply.disabled = !additions.length;
      apply.onclick = () => { close(); merge(additions); };
      preview.hidden = false;
      proposed.focus();
    } catch (error) {
      close();
      status.textContent = `${(error as Error).message} Collection unchanged.`;
    }
  };
}

export async function initCollection() {
  const root = document.querySelector<HTMLElement>("[data-collection]")!;
  const status = root.querySelector<HTMLElement>("[data-status]")!;
  try {
    const { release, source, site, built } = root.dataset;
    const index = await collectionIndex(root);
    status.textContent = "";
    setupEditor(root, { release: release!, source: source!, site: site!, built: built!, ...index });
  } catch (error) {
    status.textContent = `Could not load references. ${(error as Error).message}`;
  }
}

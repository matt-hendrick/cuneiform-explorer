import { previewCollection, type Entry } from "../lib/collection";
import { inspectCopy, RECOVERY_KEY, recoveryText, updateCopy } from "../lib/recovery";

export function setupRecovery(root: HTMLElement, entries: Entry[], append: (entry: Entry) => void,
  notify: (complete: boolean) => void, loadReferences: () => Promise<void>) {
  const controls = root.querySelector<HTMLFieldSetElement>("[data-recovery]")!;
  const message = root.querySelector<HTMLElement>("[data-recovery-status]")!;
  const auto = controls.querySelector<HTMLButtonElement>("[data-auto]")!;
  const restore = controls.querySelector<HTMLButtonElement>("[data-resume]")!;
  const clear = controls.querySelector<HTMLButtonElement>("[data-clear-copy]")!;
  const notes = controls.querySelector<HTMLInputElement>("[data-save-notes]")!;
  let expected: string | null = null;
  let restored = false;
  let release: (() => void) | undefined;
  let invalid = false;
  // Browsers may restore a checkbox state on reload; private notes are autosaved only when chosen again.
  notes.checked = false;

  function render(text: string) {
    controls.disabled = false;
    auto.textContent = release ? "Stop autosave" : "Start autosave";
    auto.disabled = !navigator.locks || invalid || (expected !== null && !restored);
    restore.hidden = expected === null || restored || invalid;
    clear.hidden = expected === null;
    clear.disabled = !navigator.locks;
    notes.disabled = auto.disabled;
    message.textContent = text;
  }
  function stop() {
    release?.();
    release = undefined;
    notes.checked = false;
  }
  function refresh(prefix = "") {
    stop();
    restored = false;
    invalid = false;
    try {
      expected = localStorage.getItem(RECOVERY_KEY);
    } catch {
      controls.disabled = true;
      message.textContent = "Browser storage unavailable. Download a file to keep your work.";
      return;
    }
    try {
      const saved = inspectCopy(expected);
      const state = saved ? `Saved copy available${saved.notes ? " with private notes" : ""}. Restore to merge it into this tab.` : "Autosave off.";
      render(prefix + state + (navigator.locks ? "" : " This browser cannot safely update the copy across tabs."));
    } catch {
      invalid = true;
      render("Unreadable browser copy. Autosave is off. Clear this copy to start again.");
    }
  }
  function fail() {
    refresh("Autosave stopped. Storage may be full or the copy changed. Download a file. ");
    if (entries.length) notify(false);
  }
  function save() {
    if (!release) return false;
    try {
      const text = recoveryText(entries, notes.checked);
      updateCopy(localStorage, expected, text);
      expected = text;
      restored = true;
      render(notes.checked ? "Saving bookmarks and private notes in this browser." : "Saving bookmarks only. Notes stay in this tab.");
      return notes.checked || entries.every((entry) => !entry.note);
    } catch {
      fail();
      return false;
    }
  }
  function erase() {
    updateCopy(localStorage, expected, null);
    refresh("Browser copy cleared. The current tab is unchanged. ");
    if (entries.length) notify(false);
  }
  // Keep one writer until it stops or leaves. A second tab can still restore,
  // edit and download its own copy. Never queue it to overwrite the first.
  async function acquire(remove: boolean) {
    controls.disabled = true;
    try {
      await navigator.locks.request(RECOVERY_KEY, { ifAvailable: true }, async (lock) => {
        if (!lock) {
          render("Another tab is saving this collection. Stop autosave there before changing the browser copy.");
          return;
        }
        if (remove) {
          erase();
          return;
        }
        await new Promise<void>((finish) => {
          release = finish;
          notify(save());
        });
      });
    } catch {
      fail();
    }
  }
  auto.onclick = () => {
    if (release) {
      stop();
      render("Autosave stopped. The saved browser copy remains.");
      return;
    }
    if (!notes.checked && inspectCopy(expected)?.notes && !confirm("Remove private notes from the browser copy? They will remain in this tab.")) return;
    void acquire(false);
  };
  notes.onchange = () => {
    if (release) notify(save());
  };
  clear.onclick = () => {
    if (!confirm("Clear the saved collection and its notes from this browser? The open tab will keep its entries.")) return;
    if (!release) void acquire(true);
    else {
      try { erase(); } catch { fail(); }
    }
  };
  restore.onclick = async () => {
    const copy = expected;
    controls.disabled = true;
    message.textContent = "Checking saved references…";
    try {
      await loadReferences();
    } catch {
      if (copy === expected) render("Could not load references. Try restoring again.");
      return;
    } finally {
      controls.disabled = false;
    }
    if (copy !== expected) return;
    const saved = inspectCopy(expected)!;
    const empty = !entries.length;
    const additions = empty ? saved.entries : previewCollection(entries, saved.entries)
      .filter((row) => row.status !== "duplicate").map((row) => row.entry);
    additions.forEach(append);
    restored = true;
    notify(empty);
    render(`Restored ${additions.length} entries. Existing entries kept. Autosave off.`);
  };
  window.addEventListener("storage", (event) => {
    if (event.key !== null && event.key !== RECOVERY_KEY) return;
    refresh("Browser copy changed elsewhere. This tab is unchanged. ");
    if (entries.length) notify(false);
  });
  window.addEventListener("pagehide", stop);
  window.addEventListener("pageshow", (event) => {
    if (event.persisted) refresh();
  });
  refresh();
  return save;
}

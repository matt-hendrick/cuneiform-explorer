// The tablet view: the signs-and-words / signs / words switch, lighting a word's (or a line's) signs here and on the
// photo, and arrow-key movement between words (one tab stop).
import { clear, initPassageSelection, light, onHover, select } from "./highlight";

function words(root: HTMLElement): HTMLElement[] {
  return [...root.querySelectorAll<HTMLElement>(".tok")];
}

function lineOf(el: HTMLElement): number {
  return Number(el.closest<HTMLElement>(".line")?.dataset.line);
}

function lightToken(tok: HTMLElement): void {
  light(lineOf(tok), (tok.dataset.signs ?? "").split(",").map(Number));
}

function move(root: HTMLElement, from: HTMLElement, key: string): HTMLElement | undefined {
  const all = words(root);
  const i = all.indexOf(from);
  const line = from.closest(".line");
  switch (key) {
    case "ArrowRight": return all[i + 1];
    case "ArrowLeft": return all[i - 1];
    case "Home": return all[0];
    case "End": return all.at(-1);
    case "ArrowDown": return all.slice(i + 1).find((t) => t.closest(".line") !== line);
    case "ArrowUp": {
      const prev = all.slice(0, i).reverse().find((t) => t.closest(".line") !== line);
      return prev && all.find((t) => t.closest(".line") === prev.closest(".line"));
    }
    default: return undefined;
  }
}

function setMode(root: HTMLElement, mode: string): void {
  root.classList.remove("mode-both", "mode-signs", "mode-words");
  root.classList.add(`mode-${mode}`);
}

// Resizing the lines between the mode switch and the reader's line can push that line off screen. Below the wide
// layout, where the switch scrolls with the text, a switch keeps that line where it was, if it was in view. A reader
// scrolled elsewhere keeps the browser's scroll. Wide screens keep the browser's scroll unchanged.
const wide = window.matchMedia("(min-width: 64rem)");

/** The reader's line (the selection, else the line a #line-N link opened at) and its top, if in view. */
function placeInView(): { line: HTMLElement; top: number } | null {
  const line = document.querySelector<HTMLElement>(".line[data-selected]")
    ?? (/^#line-\d+$/.test(location.hash) ? document.getElementById(location.hash.slice(1)) : null);
  const box = line?.getBoundingClientRect();
  return line && box!.top < window.innerHeight && box!.bottom > 0 ? { line, top: box!.top } : null;
}

function roving(root: HTMLElement): void {
  const all = words(root);
  if (!all.some((t) => t.tabIndex === 0)) {
    all.forEach((t, i) => (t.tabIndex = i === 0 ? 0 : -1));
  }
}

// Text selection is available even before an image loads or if it never
// does. The photo controls take over once a specific row is registered.
function bindTextSelection(root: HTMLElement) {
  for (const tok of words(root)) {
    tok.role = "button";
    tok.ariaDescription = tok.ariaLabel;
    tok.removeAttribute("aria-label");
    tok.querySelector(".signs")!.removeAttribute("aria-hidden");
  }
  function activate(target: Element) {
    const tok = target.closest<HTMLElement>(".line:not([data-linked]) .tok");
    if (!tok) return;
    const sign = target.closest<HTMLElement>(".sign");
    const indices = sign ? [Number(sign.dataset.i)] : tok.dataset.signs!.split(",").map(Number);
    select(lineOf(tok), indices);
    root.dispatchEvent(new Event("unlinked-selection"));
  }
  root.addEventListener("click", (e) => {
    if (window.getSelection()?.isCollapsed) activate(e.target as Element);
  });
  root.addEventListener("keydown", (e) => {
    const target = e.target as Element;
    if ((e.key === "Enter" || e.key === " ") && target.matches(".line:not([data-linked]) .tok")) {
      e.preventDefault();
      activate(target);
    }
  });
}

export function initTabletView(): void {
  const root = document.querySelector<HTMLElement>("[data-tablet-text]");
  if (!root) return;
  document.querySelectorAll<HTMLInputElement>("input[name='view-mode']").forEach((input) => {
    input.addEventListener("change", () => {
      // Keyboard focus stays on the switch, so the page follows it as before.
      const keep = wide.matches || input.matches(":focus-visible") ? null : placeInView();
      setMode(root, input.value);
      if (keep) window.scrollBy({ top: keep.line.getBoundingClientRect().top - keep.top, behavior: "instant" });
    });
  });
  const setEntry = (tok: HTMLElement) => {
    root.querySelector<HTMLElement>('.tok[tabindex="0"]')?.setAttribute("tabindex", "-1");
    tok.tabIndex = 0;
  };
  root.addEventListener("focusin", (e) => {
    const tok = (e.target as HTMLElement).closest<HTMLElement>(".tok");
    if (tok) {
      setEntry(tok);
      lightToken(tok);
    }
  });
  root.addEventListener("focusout", clear);
  onHover(root, (e) => e.target as HTMLElement, (t) => {
    const tok = t.closest<HTMLElement>(".tok");
    if (tok) lightToken(tok);
    else if (t.closest("[data-line-label]")) light(lineOf(t), null);
    else clear();
  });
  root.addEventListener("keydown", (e) => {
    const from = (e.target as HTMLElement).closest<HTMLElement>(".tok");
    if (!from || e.shiftKey) return;
    const to = move(root, from, e.key);
    if (!to) return;
    e.preventDefault();
    from.tabIndex = -1;
    to.tabIndex = 0;
    to.focus();
  });
  bindTextSelection(root);
  roving(root);
  // Keep the full match highlighted until the visitor moves focus.
  initPassageSelection((row) => {
    const tok = row.querySelector<HTMLElement>(".tok.lit") ?? row.querySelector<HTMLElement>(".tok");
    if (tok) setEntry(tok);
  });
}

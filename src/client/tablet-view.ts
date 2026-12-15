// The tablet view: the signs-and-words / signs / words switch, lighting a word's (or a line's) signs here and on the
// photo, and arrow-key movement between words (one tab stop).
import { clear, light } from "./highlight";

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

function roving(root: HTMLElement): void {
  const all = words(root);
  if (!all.some((t) => t.tabIndex === 0)) {
    all.forEach((t, i) => (t.tabIndex = i === 0 ? 0 : -1));
  }
}

export function initTabletView(): void {
  const root = document.querySelector<HTMLElement>("[data-tablet-text]");
  if (!root) return;
  document.querySelectorAll<HTMLInputElement>("input[name='view-mode']").forEach((input) =>
    input.addEventListener("change", () => setMode(root, input.value)),
  );
  root.addEventListener("focusin", (e) => {
    const tok = (e.target as HTMLElement).closest<HTMLElement>(".tok");
    if (tok) {
      root.querySelector<HTMLElement>('.tok[tabindex="0"]')?.setAttribute("tabindex", "-1");
      tok.tabIndex = 0;
      lightToken(tok);
    }
  });
  root.addEventListener("focusout", clear);
  root.addEventListener("pointerover", (e) => {
    const t = e.target as HTMLElement;
    const tok = t.closest<HTMLElement>(".tok");
    if (tok) lightToken(tok);
    else if (t.closest("[data-line-label]")) light(lineOf(t), null);
    else clear();
  });
  root.addEventListener("pointerleave", clear);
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
  roving(root);
}

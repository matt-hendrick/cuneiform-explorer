import { PAIR, carryPair } from "../lib/search/pair";

// A jump during search can only scroll as far as the empty list. Finish
// the scroll when the first batch arrives if focus is still on results.
export function bindJump(jump: HTMLButtonElement, status: HTMLElement) {
  const finish = () => {
    if (document.activeElement === status) status.scrollIntoView({ block: "start" });
  };
  jump.onclick = () => {
    status.focus({ preventScroll: true });
    finish();
  };
  return finish;
}

// On a cold Back navigation, native scroll restoration can happen while the
// results list is still empty. Remember the exact link in this history entry.
let interacted = false;

export function rememberResult(list: HTMLElement) {
  // Native restoration can scroll partway before the rows exist. Only
  // explicit user input should cancel our pending restoration.
  for (const event of ["pointerdown", "keydown", "wheel", "touchstart"]) {
    window.addEventListener(event, () => { interacted = true; }, { once: true, passive: true });
  }
  list.addEventListener("click", (event) => {
    const link = event.target instanceof Element && event.target.closest("a");
    if (!link || event.defaultPrevented || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    history.replaceState({ ...history.state, searchHref: link.href }, "");
  });
}

export function restoreResult(list: HTMLElement) {
  const href = (history.state as { searchHref?: string } | null)?.searchHref;
  if (!href || document.activeElement !== document.body || interacted) return;
  const link = Array.from(list.querySelectorAll("a")).find((a) => a.href === href);
  if (link) {
    link.focus({ preventScroll: true });
    link.scrollIntoView({ block: "center" });
  }
}

// Back and Forward restore the search; within a comparison they keep its latest choice (carryPair).
export function onHistory(restore: () => void) {
  const current = () => new URLSearchParams(location.search).getAll(PAIR);
  let latest = current();
  window.addEventListener("pairchange", () => (latest = current()));
  window.addEventListener("popstate", () => {
    const carried = carryPair(new URLSearchParams(location.search), latest);
    if (carried) history.replaceState(history.state, "", `?${carried}`);
    latest = current();
    restore();
  });
}

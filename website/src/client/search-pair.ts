import { isEnvelope } from "../lib/envelope";
// Choosing two search occurrences to compare. The state lives only in the
// search URL (src/lib/search/pair.ts); each result line's slot is rendered
// from it, so pagination, Back, reload and shared links show the same choice.
import { lineReference, selectedPassage, signReference, type PassageIdentity } from "../lib/passage-link";
import { CHOOSE, choicePassage, pairPath, parseChoice, readPair, staleChoice, writePair, type Choice, type Pair } from "../lib/search/pair";
import { asset, fetchWitness } from "./concordance-asset";
import { element, link } from "./photo-controls";
import { restoreResult } from "./search-history";

type Status = { ok: true; label: string } | { ok: false; problem: string };

let ids: Promise<Map<string, number>> | undefined;
const resolved = new Map<string, Promise<Status>>();

async function resolveChoice(first: Choice, identity: PassageIdentity, digests: DOMStringMap): Promise<Status> {
  const stale = staleChoice(first, identity);
  if (stale) return { ok: false, problem: stale };
  ids ??= asset<[string, number][]>(digests.ids!).then((entries) => new Map(entries), (error: unknown) => {
    ids = undefined;
    throw error;
  });
  const tid = (await ids).get(first.tablet);
  if (tid === undefined) return { ok: false, problem: `${first.tablet} has no photo reading in this release.` };
  const witness = await fetchWitness(digests.lookup!, tid);
  try {
    const { start, match } = selectedPassage(choicePassage(first), identity, witness);
    if (isEnvelope(witness.lines[start]!.surface) && !witness.envelope) {
      return { ok: false, problem: `${first.tablet} has no envelope photo in this release.` };
    }
    return { ok: true, label: `${first.tablet} ${lineReference(witness.lines[start]!)}, ${signReference(match!)}` };
  } catch (error) {
    return { ok: false, problem: `${first.tablet} · ${(error as Error).message}` };
  }
}

function button(text: string, label: string, onclick: () => void) {
  const b = element("button", text, "pair-action min-h-7 underline text-link");
  b.type = "button";
  b.ariaLabel = label;
  b.onclick = onclick;
  return b;
}

type Chosen = { first: Choice; label: string } | { first?: undefined; problem?: string };
type Update = (value: string | null, focus?: () => HTMLElement | null) => void;

async function checkChoice(pair: Pair, identity: PassageIdentity, digests: DOMStringMap): Promise<Chosen> {
  if (pair.state === "invalid") return { problem: pair.problem };
  if (pair.state !== "chosen") return {};
  const { key } = pair.first;
  try {
    if (!resolved.has(key)) resolved.set(key, resolveChoice(pair.first, identity, digests));
    const status = await resolved.get(key)!;
    return status.ok ? { first: pair.first, label: status.label } : { problem: status.problem };
  } catch (error) {
    // A failed fetch is retried on the next render; only answers are kept.
    resolved.delete(key);
    return { problem: `A could not be checked (${(error as Error).message}).` };
  }
}

function fillSlot(slot: HTMLElement, chosen: Chosen, set: Update, list: HTMLElement) {
  // Later batches of the same page render again: keep unchanged controls, and focus, in place.
  const state = chosen.first?.key ?? "choose";
  if (slot.dataset.state === state) return;
  slot.dataset.state = state;
  const key = slot.dataset.pairKey;
  const where = slot.dataset.label!;
  if (!key) {
    slot.textContent = "No photo in this release. This line cannot be compared.";
    return;
  }
  // The same slot's action keeps focus when its state changes.
  const action = () => list.querySelector<HTMLElement>(`.pair-slot[data-pair-key="${CSS.escape(key)}"] .pair-action`);
  if (chosen.first?.key === key) {
    slot.replaceChildren(element("strong", "A", "mr-3"), button("Clear A", `Clear A · ${where}`, () => { set(CHOOSE, action); }));
    return;
  }
  const verb = chosen.first ? "Use as A" : "Choose as A";
  const choose = button(verb, `${verb} · ${where}`, () => { set(key, action); });
  if (!chosen.first) {
    choose.className = "pair-action my-1 min-h-9 border border-link px-2 text-sm font-semibold text-link";
    slot.replaceChildren(choose);
    return;
  }
  const second = parseChoice(key);
  if (!second) throw new Error(`Invalid occurrence key on ${where}`);
  const open = link("Compare with A", pairPath(chosen.first, second));
  // The accessible name starts with the visible text (WCAG 2.5.3).
  open.className = "mr-3 my-1 inline-block bg-link px-2 py-2 text-sm font-semibold text-white";
  open.ariaLabel = `Compare with A · B ${where} · A ${chosen.label}`;
  slot.replaceChildren(open, choose);
}

let rendering = 0;

export async function renderPair(list: HTMLElement, identity: PassageIdentity) {
  const run = ++rendering;
  const bar = document.querySelector<HTMLElement>("[data-pair]")!;
  const toggle = bar.querySelector<HTMLButtonElement>("[data-pair-toggle]")!;
  const note = bar.querySelector<HTMLElement>("[data-pair-note]")!;
  const slots = list.querySelectorAll<HTMLElement>(".pair-slot");
  const pair = readPair(new URLSearchParams(location.search));
  const set: Update = (value, focus) => {
    history.replaceState(history.state, "", `?${writePair(new URLSearchParams(location.search), value)}`);
    window.dispatchEvent(new Event("pairchange"));
    void renderPair(list, identity).then(() => focus?.()?.focus());
  };
  const [a, b] = pair.state === "off" && list.hasAttribute("data-two-hits")
    ? Array.from(list.querySelectorAll<HTMLElement>("[data-pair-key]"), (slot) => parseChoice(slot.dataset.pairKey!))
    : [];
  if (a && b) {
    toggle.removeAttribute("aria-expanded");
    toggle.onclick = () => { location.assign(pairPath(a, b)); };
  } else {
    toggle.setAttribute("aria-expanded", String(pair.state !== "off"));
    toggle.onclick = () => {
      set(pair.state === "off" ? CHOOSE : null);
      // Keep keyboard focus on Cancel while revealing the instructions and first action on phones.
      if (pair.state === "off") bar.scrollIntoView({ block: "start" });
    };
  }

  if (pair.state === "off") {
    const focused = bar.contains(document.activeElement);
    bar.hidden = !list.querySelector("[data-pair-key]");
    // Cancelling on a page with nothing to compare hides the bar: keep focus on the results.
    if (bar.hidden && focused) document.querySelector<HTMLElement>("[data-status]")!.focus();
    toggle.textContent = "Compare two occurrences";
    note.textContent = "";
    slots.forEach((slot) => {
      delete slot.dataset.state;
      slot.replaceChildren();
    });
    return;
  }
  bar.hidden = false;
  toggle.textContent = "Cancel comparison";
  if (pair.state === "chosen") note.textContent = "Checking A…";
  const chosen = await checkChoice(pair, identity, list.dataset);
  if (run !== rendering) return;
  note.textContent = chosen.first ? `A · ${chosen.label}. Choose “Compare with A” on a second match.`
    : chosen.problem ? `A is unavailable. ${chosen.problem} Choose another A or cancel.`
      : `${list.querySelector("[data-pair-key]") ? "Select “Choose as A” below, then “Compare with A” on another match." : "No line on this page can be compared."} Only photo readings can be compared. Edition text is unavailable in this release.`;
  slots.forEach((slot) => { fillSlot(slot, chosen, set, list); });
  // Back to a page whose links only appear here: finish focus restoration now.
  restoreResult(list);
}

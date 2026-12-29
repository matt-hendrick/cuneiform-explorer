import { isEnvelope } from "../lib/envelope";
import { envelopeLink } from "./photo-controls";
import type { Witness } from "../lib/concordance";
import { confidenceClass } from "../lib/confidence";
import { pct } from "../lib/format";
import { lineBounds } from "../lib/line-bounds";
import { lineKey, tabletPath, wholeLineKey, type resolveOccurrence } from "../lib/occurrence";
import { lineReference as label, readerGroup, signReference, type PassageIdentity, type selectedPassage } from "../lib/passage-link";
import { linkedLine } from "../lib/passages";
import type { Line } from "../lib/release/model";
import { reading, signName } from "../lib/translit";
import { element, link, photoControls } from "./photo-controls";
import { stripCanvas } from "./strip-canvas";

export function passageTabletPath(id: string, line: Line, identity?: PassageIdentity, hit?: string) {
  return tabletPath(id, line.line, hit ?? (identity && wholeLineKey(identity, id, line.line, lineKey(line.signs))));
}

function signLabel(line: Line, i: number, uncovered = false) {
  const sign = element("span", signName(line.signs[i]!));
  if (line.signDoubt?.[i]) {
    const mark = element("span", "?");
    mark.setAttribute("aria-hidden", "true");
    sign.append(mark, element("span", ", marked with a question mark", "sr-only select-none"));
  }
  if (uncovered) sign.append(element("span", ", no word reading", "sr-only select-none"));
  return sign;
}

export function rowFor(id: string, line: Line, identity?: PassageIdentity, match?: ReturnType<typeof resolveOccurrence>) {
  const row = element("div");
  row.append(link(label(line), passageTabletPath(id, line, identity, match?.key)));
  if (match) row.append(` · ${signReference(match)}`);
  if (!line.included) row.append(element("span", " · Below line threshold", "text-xs text-muted"));
  if (line.tokens.some((token) => token.reading !== null)) {
    // Leave uncovered signs visible between words, in their original order.
    const words = element("p", "", "mono");
    const parts = line.tokens.flatMap((token): (string | HTMLElement)[] => token.reading === null
      ? token.signs.map((i) => signLabel(line, i, true))
      : [reading(token.reading)]);
    parts.forEach((part, i) => { words.append(i ? " " : "", part); });
    row.append(words);
  }
  const signs = element("p", "", "mt-1 flex flex-wrap gap-1");
  line.signs.forEach((_, i) => {
    const p = line.signP?.[i];
    const sign = signLabel(line, i);
    sign.classList.add("sign");
    if (p !== undefined) sign.classList.add(confidenceClass(p).key);
    sign.title = p === undefined ? "Confidence unavailable" : `${pct(p, 0)} estimated accuracy`;
    if (match && i >= match.start && i < match.end) {
      sign.classList.add("hit");
    }
    signs.append(sign);
  });
  row.append(signs);
  return row;
}

function showPhoto(detail: HTMLElement, img: HTMLImageElement, witness: Witness, index: number, href: string) {
  const line = witness.lines[index]!;
  const { points } = line;
  const region = line.frame === "photo" && points
    ? lineBounds(points[0].map((x, i) => [x, points[1][i]!]), witness.photo.read)
    : undefined;
  const caption = region ? "Estimated line" : "Full photo";
  const visual = region ? stripCanvas(img, witness.photo.read, region) : img;
  const preview = link("", href);
  preview.append(visual, element("span", `${caption} · View ${label(line)}`));
  detail.replaceChildren(preview);
}

export function passage(section: HTMLElement, witness: Witness, start: number, selected?: ReturnType<typeof selectedPassage>) {
  const { id, period, provenience, lines, photo } = witness;
  const title = element("h2", "", "flex flex-wrap items-baseline gap-x-3 py-1");
  title.append(element("span", section.dataset.side!.toUpperCase(), "text-sm text-clay"), link(id, `/tablets/${id}/`), element("span", [readerGroup(period), provenience].filter(Boolean).join(" · "), "text-sm font-normal"));
  const source = element("div", "", "source");
  const detail = element("div", "", "detail");
  const header = element("div", "", "my-1 flex flex-wrap items-center justify-between gap-x-3");
  const controls = element("div", "", "flex flex-wrap items-center gap-2");
  const select = element("select", "", "max-w-full border border-muted p-1");
  select.disabled = true;
  select.id = `start-${section.dataset.side!}`;
  const caption = element("label", "Start");
  caption.htmlFor = select.id;
  const note = element("strong", "", "text-xs");
  note.ariaLive = "polite";
  controls.append(caption, select, note);
  const pane = element("div", "", "passage");
  pane.tabIndex = 0;
  pane.role = "region";
  pane.ariaLabel = `Reading of ${id}`;
  const rows = lines.map((line, i) => {
    select.add(new Option(label(line), String(line.line)));
    const row = rowFor(id, line, selected?.identity, selected?.start === i ? selected.match : undefined);
    if (selected && i >= selected.start && i <= selected.end) row.classList.add("bg-shade");
    return row;
  });
  pane.append(...rows);
  header.append(title, controls);
  section.replaceChildren(header, source, detail, pane);

  let image: HTMLImageElement | undefined;
  let current = start;
  function refreshPhoto() {
    source.hidden = isEnvelope(lines[current]!.surface);
    if (source.hidden) {
      detail.replaceChildren(envelopeLink(witness.envelope));
      return;
    }
    if (!image) detail.replaceChildren();
    if (image) showPhoto(detail, image, witness, current, rows[current]!.querySelector("a")!.href);
  }
  source.append(...photoControls(photo, [(img) => {
    image = img;
    refreshPhoto();
  }], "", "compare"));
  refreshPhoto();
  function mark(index: number) {
    rows[start]!.removeAttribute("data-start");
    start = index;
    select.selectedIndex = start;
    rows[start]!.dataset.start = "";
  }
  function display(index: number) {
    if (index === current) return;
    current = index;
    refreshPhoto();
  }

  // Ignore the scroll event produced by moving the follower. Native wheel,
  // keyboard and touch scrolling in either pane can still lead the next move.
  let programmed = -1;
  function jump(index: number, message = "", offset = 0) {
    note.textContent = message;
    pane.scrollTop = rows[index]!.offsetTop + offset;
    programmed = pane.scrollTop;
    display(index);
  }
  function reset() { jump(start); }
  function position(link: HTMLAnchorElement) {
    return {
      index: current, offset: pane.scrollTop - rows[current]!.offsetTop,
      message: note.textContent, focus: rows.findIndex((row) => row.contains(link)),
    };
  }
  function resume(saved: ReturnType<typeof position>) {
    if (!rows[saved.index]) return;
    jump(saved.index, saved.message, saved.offset);
    rows[saved.focus]?.querySelector("a")?.focus({ preventScroll: true });
  }
  function follow(index: number, otherStart: number) {
    const target = linkedLine(index, otherStart, start, rows.length);
    jump(target.index, target.note);
  }
  function listen(onScroll: (index: number, anchor: number) => void, onStart: (line: string) => void) {
    select.disabled = false;
    pane.onscroll = () => {
      if (pane.scrollTop === programmed) return;
      programmed = -1;
      note.textContent = "";
      const index = Math.max(0, rows.findLastIndex((row) => row.offsetTop <= pane.scrollTop + 1));
      display(index);
      onScroll(index, start);
    };
    select.onchange = () => {
      mark(select.selectedIndex);
      reset();
      onStart(select.value);
    };
  }
  mark(start);
  reset();
  return { reset, listen, follow, position, resume };
}

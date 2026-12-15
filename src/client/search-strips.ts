import type { Witness } from "../lib/concordance";
import { draftChunkOf, type DraftLine } from "../lib/search/data";
import type { Result } from "../lib/search/engine";
import { matchingStrips } from "../lib/search/strips";
import { signName } from "../lib/translit";
import { asset } from "./concordance-asset";
import { element, link, photoControls } from "./photo-controls";

async function lookupKey(digest: string, index: number) {
  const key = (await asset<Record<number, string>>(digest))[index];
  if (!key) throw new Error("Missing tablet key");
  return key;
}

export async function showStrips(content: HTMLElement, lookup: string, id: string, result: Result, drafts: Map<string, DraftLine>) {
  const chunk = await lookupKey(lookup, draftChunkOf(result.tid));
  const key = await lookupKey(chunk, result.tid);
  const witness = await asset<Witness>(key);
  if (!content.isConnected) return;
  const { photo } = witness;
  const draws: ((img: HTMLImageElement) => void)[] = [];
  const figures = matchingStrips(witness, id, result, drafts).map(({ line, selected, region }) => {
    const figure = element("figure", "", "mt-2");
    const caption = element("figcaption", "", "flex flex-wrap items-baseline gap-2");
    const label = [line.surface, line.column === "0" ? "" : `col. ${line.column}`, line.label].filter(Boolean).join(" ");
    const href = `/tablets/${id}/#line-${line.line}`;
    caption.append(link(label, href));
    if (!line.included) caption.append(element("strong", "Below line threshold"));
    const text = element("span", "", "mono wrap-anywhere");
    line.signs.forEach((s, i) => {
      const name = signName(s) + (line.signDoubt[i] ? "?" : "");
      text.append(i ? " " : "", selected.has(i) ? element("mark", name, "bg-shade font-semibold underline") : name);
    });
    caption.append(text);
    figure.append(caption);
    if (!region) {
      figure.append(element("p", "No distinct calibrated positions for this match.", "text-muted"));
      return figure;
    }
    draws.push((img) => {
      const canvas = element("canvas", "", "mt-1 block max-h-72 max-w-full bg-shade");
      const scale = Math.min(1400 / region.width, 700 / region.height);
      canvas.width = Math.max(1, Math.round(region.width * scale));
      canvas.height = Math.max(1, Math.round(region.height * scale));
      canvas.setAttribute("aria-hidden", "true");
      const ctx = canvas.getContext("2d")!;
      ctx.drawImage(img, canvas.width / 2 - region.x * scale, canvas.height / 2 - region.y * scale,
        photo.read[0] * scale, photo.read[1] * scale);
      const open = link("", href);
      open.className = "block w-fit max-w-full";
      open.ariaLabel = `Open ${id}, ${label} on the tablet`;
      open.append(canvas);
      figure.append(open);
    });
    return figure;
  });
  const note = "Strips show estimated line positions. A size check alone cannot confirm photo identity.";
  content.replaceChildren(...photoControls(photo, draws, note), ...figures);
}

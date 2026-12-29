import { literalSequence } from "../lib/search/literal";
import type { SignKeys } from "../lib/search/query";
import { signLookup } from "./search-history";
import { isEnvelope } from "../lib/envelope";
import { searchOccurrence } from "./search-occurrence";
import type { Line } from "../lib/release/model";
import type { DraftLine } from "../lib/search/data";
import type { Result } from "../lib/search/engine";
import { matchingStrips } from "../lib/search/strips";
import { reading, signName } from "../lib/translit";
import { fetchWitness } from "./concordance-asset";
import { stripCanvas } from "./strip-canvas";
import { element, envelopeLink, link, photoControls } from "./photo-controls";

// Keep signs without a word reading visible in their original position.
function wordContext(line: Line, selected: Set<number>) {
  const words = element("span", "", "block w-full wrap-anywhere");
  line.tokens.forEach(({ reading: value, signs }, index) => {
    const text = value === null
      ? signs.map(i => signName(line.signs[i]!) + (line.signDoubt?.[i] ? "?" : "")).join(" ")
      : reading(value);
    const match = value !== null && signs.every(i => selected.has(i));
    words.append(index ? " " : "", match ? element("mark", text, "bg-shade font-semibold underline") : text);
  });
  return words;
}

export async function showStrips(content: HTMLElement, lookup: string, id: string, result: Result, drafts: Map<string, DraftLine>, keys: SignKeys) {
  const witness = await fetchWitness(lookup, result.tid);
  if (!content.isConnected) return;
  const { photo } = witness;
  const draws: ((img: HTMLImageElement) => void)[] = [];
  const matches = matchingStrips(witness, id, result, drafts);
  const params = new URLSearchParams(location.search);
  const sequences = new Set<string>();
  const figures = matches.map(({ line, selected, region }) => {
    const figure = element("figure", "", "mt-2");
    const caption = element("figcaption", "", "flex flex-wrap items-baseline gap-2");
    const label = [line.surface, line.column === "0" ? "" : `col. ${line.column}`, line.label].filter(Boolean).join(" ");
    const hits = result.hits.filter((hit) => hit.line === line.line);
    const href = hits.length === 1 ? searchOccurrence(id, line.signs, hits[0]!) : `/tablets/${id}/#line-${line.line}`;
    caption.append(link(label, href));
    if (!line.included) caption.append(element("strong", "Low line confidence"));
    const text = element("span", "", "mono wrap-anywhere");
    line.signs.forEach((s, i) => {
      const name = signName(s) + (line.signDoubt?.[i] ? "?" : "");
      text.append(i ? " " : "", selected.has(i) ? element("mark", name, "bg-shade font-semibold underline") : name);
    });
    if (hits[0]?.words) {
      caption.append(wordContext(line, selected));
      for (const hit of hits) {
        const query = literalSequence(line.signs.slice(hit.start, hit.start + hit.length), keys);
        if (query) sequences.add(query);
      }
    }
    caption.append(text);
    if (hits.length > 1) {
      for (const hit of hits) {
        caption.append(link(`Signs ${hit.start + 1}-${hit.start + hit.length}`, searchOccurrence(id, line.signs, hit)));
      }
    }
    figure.append(caption);
    if (isEnvelope(line.surface)) {
      figure.append(envelopeLink(witness.envelope));
      return figure;
    }
    if (line.area) caption.append(element("span", "Approximate area", "text-muted"));
    if (!region) {
      if (photo.display === "inline") figure.append(element("p", "Open the tablet to inspect the full photo.", "text-muted"));
      return figure;
    }
    draws.push((img) => {
      const canvas = stripCanvas(img, photo.read, region);
      const open = link("", href);
      open.className = "block w-fit max-w-full";
      open.ariaLabel = `Open ${id}, ${label} on the tablet`;
      open.append(canvas);
      figure.append(open);
    });
    return figure;
  });
  const note = "Explorer crops and resizes the photo around each estimated line.";
  const related = Array.from(sequences, q => {
    const a = link("Search signs " + q, signLookup(q, params));
    a.className = "block w-fit max-w-full py-1.5 wrap-anywhere";
    return a;
  });
  content.replaceChildren(...related, ...(matches.some(({ line }) => !isEnvelope(line.surface)) ? photoControls(photo, draws, note) : []), ...figures);
}

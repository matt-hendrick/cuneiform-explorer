import { isEnvelope } from "../lib/envelope";
import { lineKey, occurrenceKey, tabletPath } from "../lib/occurrence";
import { lineReference, readerGroup, type PassageIdentity } from "../lib/passage-link";
import { detail, occurrences, type SignEntry, type Witness } from "../lib/concordance";
import { count, pct } from "../lib/format";
import { SignKeys } from "../lib/search/query";
import { reading, signName } from "../lib/translit";
import { element, envelopeLink, link, photoControls } from "./photo-controls";
import { asset } from "./concordance-asset";

const PAGE = 12;

function card({ id, period, provenience, photo, envelope, lines }: Witness, name: string, identity: PassageIdentity) {
  const article = element("article", "", "text-sm");
  const title = element("h3", "", "font-semibold");
  title.append(link(id, `/tablets/${id}/`), " · ", [readerGroup(period), provenience].filter(Boolean).join(" · "));
  article.append(title);

  const draws: ((image: HTMLImageElement) => void)[] = [];
  const hits = occurrences(lines, name);
  for (const { line, i, words } of hits) {
    const figure = element("figure");
    const label = lineReference(line);
    const hit = occurrenceKey(identity, id, lineKey(line.signs), { line: line.line, start: i, length: 1 });
    const caption = element("figcaption");
    caption.append(link(label, tabletPath(id, line.line, hit)), ` · sign ${i + 1} · ${line.signP ? pct(line.signP[i]!, 0) + " estimated accuracy" : "confidence unavailable"}`);
    if (!line.included) caption.append(element("strong", " · Below line threshold"));
    const context = element("p", "", "mono my-1");
    line.signs.forEach((value, j) => {
      const text = signName(value) + (line.signDoubt?.[j] ? "?" : "");
      context.append(j ? " " : "", j === i ? element("mark", text) : text);
    });
    const word = words.length ? "Word · " + words.map(reading).join(", ") : "No word reading";
    figure.append(caption, context, element("p", word, "text-muted"));
    article.append(figure);
    if (isEnvelope(line.surface)) {
      figure.append(envelopeLink(envelope));
      continue;
    }
    const region = detail(line, i, photo.read);
    if (!region) {
      figure.append(element("p", "No distinct calibrated position.", "text-muted"));
      continue;
    }
    draws.push((img) => {
      const canvas = element("canvas");
      canvas.width = 800;
      canvas.height = 400;
      canvas.role = "img";
      canvas.ariaLabel = `${id}, ${label}, sign ${i + 1}. Estimated position of ${signName(name)} at centre.`;
      const ctx = canvas.getContext("2d")!;
      const scale = canvas.width / region.width;
      ctx.drawImage(img, canvas.width / 2 - region.x * scale, canvas.height / 2 - region.y * scale,
        photo.read[0] * scale, photo.read[1] * scale);
      figure.append(canvas);
    });
  }
  if (hits.some(({ line }) => !isEnvelope(line.surface))) title.after(...photoControls(photo, draws, "Explorer crops and resizes the photo around each estimated sign position."));
  return article;
}

const url = (name: string, page = 1) => `?sign=${encodeURIComponent(name)}&page=${page}`;

async function showResults(entry: SignEntry, params: URLSearchParams, status: HTMLElement, identity: PassageIdentity) {
  const { name } = entry;
  const keys = await asset<string[]>(entry.key);
  const pages = Math.ceil(keys.length / PAGE);
  const n = Number(params.get("page"));
  const page = Number.isInteger(n) && n >= 1 && n <= pages ? n : 1;
  const results = await Promise.all(keys.slice((page - 1) * PAGE, page * PAGE).map((key) => asset<Witness>(key)));
  const witnesses = document.querySelector("[data-witnesses]")!;
  witnesses.append(...results.map((w) => card(w, name, identity)));
  document.querySelector<HTMLElement>("[data-detail-help]")!.hidden = !witnesses.querySelector("[data-load-photo]");
  status.textContent = `${signName(name)} · ${count(entry.total)} ${entry.total === 1 ? "occurrence" : "occurrences"} on ${count(keys.length)} ${keys.length === 1 ? "tablet" : "tablets"}`;
  if (pages > 1) {
    const pager = document.querySelector("[data-pages]")!;
    if (page > 1) pager.append(link("Previous", url(name, page - 1)));
    pager.append(`Page ${page} of ${pages}`);
    if (page < pages) pager.append(link("Next", url(name, page + 1)));
  }
}

export async function initConcordance() {
  const form = document.querySelector<HTMLFormElement>("[data-directory]")!;
  const input = form.querySelector("input")!;
  const status = document.querySelector<HTMLElement>("[data-status]")!;
  const params = new URLSearchParams(location.search);
  const requested = params.get("sign")?.trim() ?? "";
  input.value = requested;
  try {
    const signs = await asset<SignEntry[]>(form.dataset.directory!);
    const names = signs.map((s) => s.name);
    const options = form.querySelector("datalist")!;
    options.append(...names.map((name) => new Option(signName(name), name)));
    if (!requested) {
      const suggestions = document.querySelector<HTMLElement>("[data-suggestions]")!;
      suggestions.classList.add("mb-3");
      suggestions.append("Frequent signs");
      for (const name of names.slice(0, 8)) suggestions.append(" · ", link(signName(name), url(name)));
      status.textContent = `${count(names.length)} sign names`;
      return;
    }
    const name = names.includes(requested) ? requested : new SignKeys(names).resolve(requested);
    const entry = signs.find((s) => s.name === name);
    if (!name || !entry) {
      status.textContent = "No such sign in the tablets read here.";
      return;
    }
    await showResults(entry, params, status, { release: form.dataset.release!, source: form.dataset.source! });
  } catch (error) {
    status.textContent = `Concordance failed: ${(error as Error).message}`;
  }
}

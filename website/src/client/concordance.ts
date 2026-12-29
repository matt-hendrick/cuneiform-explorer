import { isEnvelope } from "../lib/envelope";
import { lineKey, occurrenceKey, tabletPath } from "../lib/occurrence";
import { lineReference, readerGroup, type PassageIdentity } from "../lib/passage-link";
import { signDetail, representative, occurrences, type SignKey, type SignEntry, type Witness } from "../lib/concordance";
import { count, pct } from "../lib/format";
import { SignKeys } from "../lib/search/query";
import { reading, signName } from "../lib/translit";
import { element, envelopeLink, link, photoControls } from "./photo-controls";
import { asset, fetchWitness } from "./concordance-asset";

const PAGE = 12;

// Request a source photo only when its tablet comes into view.
const visible = new IntersectionObserver((entries, observer) => {
  for (const {target, isIntersecting} of entries) {
    if (!isIntersecting) continue;
    observer.unobserve(target);
    target.querySelector<HTMLButtonElement>("[data-load-photo]")?.click();
  }
});

function extraMatches(n:number) {
  const more = element("details");
  more.append(element("summary", n === 2 ? "1 more occurrence" : count(n - 1)+" more occurrences"));
  return more;
}

function card({ id, period, provenience, photo, envelope, lines }: Witness, name: string, identity: PassageIdentity) {
  const article = element("article", "", "text-sm");
  const title = element("h3", "", "font-semibold");
  title.append(link(id, `/tablets/${id}/`), " · ", [readerGroup(period), provenience].filter(Boolean).join(" · "));
  article.append(title);

  const draws: ((image: HTMLImageElement) => void)[] = [];
  const hits = occurrences(lines, name);
  const regions = hits.map(({line,i}) => signDetail(line, i, photo));
  const first = representative(hits, regions);
  const more = extraMatches(hits.length);
  for (const [index, { line, i, words }] of hits.entries()) {
    const figure = element("figure");
    const label = lineReference(line);
    const hit = occurrenceKey(identity, id, lineKey(line.signs), { line: line.line, start: i, length: 1 });
    const caption = element("figcaption");
    const confidence = line.estimate?.confidence ?? line.signP;
    caption.append(link(label, tabletPath(id, line.line, hit)), ` · sign ${i + 1} · ${confidence ? pct(confidence[i]!, 0) + " estimated accuracy" : "confidence unavailable"}`);
    if (!line.included) caption.append(element("strong", " · Low line confidence"));
    const context = element("p", "", "mono my-1");
    line.signs.forEach((value, j) => {
      const text = signName(value) + (line.signDoubt?.[j] ? "?" : "");
      context.append(j ? " " : "", j === i ? element("mark", text) : text);
    });
    const word = words.length ? "Word · " + words.map(reading).join(", ") : "No word reading";
    figure.append(caption, context, element("p", word, "text-muted"));
    (index === first ? article : more).append(figure);
    if (isEnvelope(line.surface)) {
      figure.append(envelopeLink(envelope));
      continue;
    }
    const region = regions[index];
    if (!region) {
      if (photo.display === "inline") figure.append(element("p", "Sign position unavailable", "text-muted"));
      continue;
    }
    const crop = element("div", "", "crop");
    draws.push((img) => {
      figure.prepend(crop);
      // A single tablet can have hundreds of matches. Keep only visible crops in memory.
      const observer = new IntersectionObserver(([entry]) => {
        crop.replaceChildren();
        if (!entry?.isIntersecting) return;
        const canvas = element("canvas");
        canvas.width = 640;
        canvas.height = 320;
        canvas.role = "img";
        canvas.ariaLabel = `${id}, ${label}, sign ${i + 1}. Estimated position of ${signName(name)} at centre.`;
        const ctx = canvas.getContext("2d")!;
        const scale = canvas.width / region.width;
        ctx.drawImage(img, canvas.width / 2 - region.x * scale, canvas.height / 2 - region.y * scale,
          photo.read[0] * scale, photo.read[1] * scale);
        crop.replaceChildren(canvas);
      });
      observer.observe(crop);
    });
  }
  if (hits.length > 1) article.append(more);
  if (hits.some(({ line }) => !isEnvelope(line.surface))) {
    const controls = photoControls(photo, draws, "", "compare");
    article.append(...controls);
    if (draws.length) visible.observe(article);
  }
  return article;
}

const url = (name: string, period: string, page = 1) => `?sign=${encodeURIComponent(name)}&period=${encodeURIComponent(period)}&page=${page}`;

async function showResults(entry: SignEntry, params: URLSearchParams, status: HTMLElement, identity: PassageIdentity) {
  const { name } = entry;
  const period = params.get("period") || "";
  const rows = await asset<SignKey[]>(entry.key);
  const keys = period ? rows.filter(([, key]) => key === period) : rows;
  if (!keys.length) {
    status.textContent = "No readings of " + signName(name) + " in this period.";
    return;
  }
  const total = period ? keys.reduce((sum, row) => sum + row[2], 0) : entry.total;
  const lookup = document.querySelector<HTMLElement>("[data-directory]")!.dataset.lookup!;
  const pages = Math.ceil(keys.length / PAGE);
  const n = Number(params.get("page"));
  const page = Number.isInteger(n) && n >= 1 && n <= pages ? n : 1;
  const batch = new Map<string, Promise<Record<number, string>>>();
  const results = await Promise.all(keys.slice((page - 1) * PAGE, page * PAGE).map(([tid]) => fetchWitness(lookup, tid, batch)));
  const witnesses = document.querySelector("[data-witnesses]")!;
  witnesses.append(...results.map((w) => card(w, name, identity)));
  document.querySelector<HTMLElement>("[data-detail-help]")!.hidden = !witnesses.querySelector("[data-load-photo]");
  status.textContent = `${signName(name)} · ${count(total)} ${total === 1 ? "occurrence" : "occurrences"} on ${count(keys.length)} ${keys.length === 1 ? "tablet" : "tablets"}`;
  if (pages > 1) {
    const pager = document.querySelector("[data-pages]")!;
    if (page > 1) pager.append(link("Previous", url(name, period, page - 1)));
    pager.append(`Page ${page} of ${pages}`);
    if (page < pages) pager.append(link("Next", url(name, period, page + 1)));
  }
}

export async function initConcordance() {
  const form = document.querySelector<HTMLFormElement>("[data-directory]")!;
  const input = form.querySelector("input")!;
  const status = document.querySelector<HTMLElement>("[data-status]")!;
  const params = new URLSearchParams(location.search);
  const requested = params.get("sign")?.trim() ?? "";
  input.value = requested;
  const period = params.get("period") || "";
  const filter = form.querySelector("select")!;
  filter.value = period;
  if (filter.value !== period) {
    status.textContent = "Unknown period. Choose a period and select Compare.";
    return;
  }
  try {
    const signs = await asset<SignEntry[]>(form.dataset.directory!);
    const names = signs.map((s) => s.name);
    const options = form.querySelector("datalist")!;
    options.append(...names.map((name) => new Option(signName(name), name)));
    if (!requested) {
      const suggestions = document.querySelector<HTMLElement>("[data-suggestions]")!;
      suggestions.classList.add("mb-3");
      const example = signs.find(s => s.name === "AN") ?? signs[0];
      if (!example) throw new Error("No sign readings available");
      input.value = example.name;
      suggestions.append("Example signs");
      for (const name of names.slice(0, 8)) suggestions.append(" · ", link(signName(name), url(name, period)));
      await showResults(example, params, status, { release: form.dataset.release!, source: form.dataset.source! });
      status.prepend("Example · ");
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
    status.textContent = `Could not compare signs: ${(error as Error).message}`;
  }
}

import { detail, occurrences, type SignEntry, type Witness } from "../lib/concordance";
import { bytes, count, pct } from "../lib/format";
import { checkMessage } from "../lib/photo-check";
import { SignKeys } from "../lib/search/query";
import { reading, signName } from "../lib/translit";
import { loadPhoto, sha256Hex } from "./load-photo";

const PAGE = 12;

async function asset<T>(digest: string): Promise<T> {
  const res = await fetch(`/data/concordance/${digest}.json`);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const data = await res.arrayBuffer();
  if (await sha256Hex(data) !== digest) throw new Error("Concordance digest mismatch");
  return JSON.parse(new TextDecoder().decode(data)) as T;
}

function element<K extends keyof HTMLElementTagNameMap>(tag: K, text = "", className = "") {
  return Object.assign(document.createElement(tag), { textContent: text, className });
}
function link(text: string, href: string) {
  return Object.assign(element("a", text), { href });
}

function card({ id, period, provenience, photo, lines }: Witness, name: string) {
  const article = element("article", "", "text-sm");
  const title = element("h3", "", "font-semibold");
  title.append(link(id, `/tablets/${id}/`), " · ", [period, provenience].filter(Boolean).join(" · "));
  const source = element("p", "", "text-muted");
  source.append(photo.page ? link(photo.source, photo.page) : photo.source,
    " · ", photo.bytes === null ? "size not recorded" : bytes(photo.bytes));
  if (photo.credit) source.append(" · ", photo.credit);
  const control = element("div", "", "mt-2");
  const status = element("p", "", "text-muted");
  status.ariaLive = "polite";
  article.append(title, source, control, status);

  const draws: ((image: HTMLImageElement) => void)[] = [];
  for (const { line, i, words } of occurrences(lines, name)) {
    const figure = element("figure");
    const label = [line.surface, line.column === "0" ? "" : `col. ${line.column}`, line.label].filter(Boolean).join(" ");
    const caption = element("figcaption");
    caption.append(link(label, `/tablets/${id}/#line-${line.line}`), ` · sign ${i + 1} · ${pct(line.signP[i]!, 0)} chance right`);
    if (!line.included) caption.append(element("strong", " · Below line threshold"));
    const context = element("p", "", "mono my-1");
    line.signs.forEach((value, j) => {
      const text = signName(value) + (line.signDoubt[j] ? "?" : "");
      context.append(j ? " " : "", j === i ? element("mark", text) : text);
    });
    const word = words.length ? "Word · " + words.map(reading).join(", ") : "No word reading";
    figure.append(caption, context, element("p", word, "text-muted"));
    article.append(figure);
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
  if (draws.length) {
    const button = element("button", "Load photo", "border border-muted px-3 py-1");
    button.type = "button";
    button.onclick = async () => {
      button.disabled = true;
      status.textContent = "Loading photo…";
      try {
        const { img, check } = await loadPhoto(photo.url, photo);
        status.textContent = checkMessage(check, photo);
        if (check.ok) {
          for (const draw of draws) draw(img);
          status.append(" Estimated position at centre.");
        }
        button.remove();
      } catch {
        button.disabled = false;
        status.textContent = "The photo did not load from its source.";
      }
    };
    control.append(button);
  }
  return article;
}

const url = (name: string, page = 1) => `?sign=${encodeURIComponent(name)}&page=${page}`;

async function showResults(entry: SignEntry, params: URLSearchParams, status: HTMLElement) {
  const { name } = entry;
  const keys = await asset<string[]>(entry.key);
  const pages = Math.ceil(keys.length / PAGE);
  const n = Number(params.get("page"));
  const page = Number.isInteger(n) && n >= 1 && n <= pages ? n : 1;
  const results = await Promise.all(keys.slice((page - 1) * PAGE, page * PAGE).map((key) => asset<Witness>(key)));
  document.querySelector("[data-witnesses]")!.append(...results.map((w) => card(w, name)));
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
    await showResults(entry, params, status);
  } catch (error) {
    status.textContent = `Concordance failed: ${(error as Error).message}`;
  }
}

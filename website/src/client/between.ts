import type { Witness } from "../lib/concordance";
import { pct } from "../lib/format";
import { lineKey, occurrenceKey, tabletPath } from "../lib/occurrence";
import { lineReference, passagePath, type PassageIdentity } from "../lib/passage-link";
import { checkedLine, groupMatches, parsePair, type Directory, type Match, type Pairs } from "../lib/search/between";
import { witnessChunkOf } from "../lib/search/data";
import { signName } from "../lib/translit";
import { asset } from "./concordance-asset";
import { sha256Hex } from "./load-photo";
import { element, link } from "./photo-controls";

const PAGE = 12;

function counts(hits: Match[]) {
  const n = new Set(hits.map(([tid]) => tid)).size;
  return `${hits.length} occurrence${hits.length === 1 ? "" : "s"} on ${n} tablet${n === 1 ? "" : "s"}`;
}

function label(inside: string) {
  return inside ? signName(inside) : "No sign read between";
}

// Only load the current page. Repeated spans share both lookup chunks and witness requests.
async function witnesses(lookup: string, hits: Match[]) {
  const chunks = await asset<Record<number, string>>(lookup);
  const pages = new Map<number, Promise<Record<number, string>>>();
  const readings = new Map<number, Promise<Witness>>();
  return Promise.all(hits.map(async ([tid]) => {
    const page = witnessChunkOf(tid);
    const key = chunks[page];
    if (!key) throw new Error("Missing tablet list.");
    if (!pages.has(page)) pages.set(page, asset(key));
    const digest = (await pages.get(page)!)[tid];
    if (!digest) throw new Error("Missing reading.");
    if (!readings.has(tid)) readings.set(tid, asset(digest));
    return readings.get(tid)!;
  }));
}

function context(identity: PassageIdentity, pair: readonly [string, string], hit: Match, witness: Witness) {
  const line = checkedLine(witness.lines, pair, hit);
  const [, number, start, inside] = hit;
  const end = start + inside.length + 2;
  const { id } = witness;
  const key = occurrenceKey(identity, id, lineKey(line.signs), { start, length: end - start, line: number });
  const item = element("li", "", "border-t border-rule py-3");
  const head = element("p", "", "flex flex-wrap items-baseline gap-x-3 gap-y-1 text-sm");
  const name = `${id} · ${lineReference(line)} · signs ${start + 1}–${end}`;
  head.append(link(name, tabletPath(id, number, key)), link("Cite", passagePath(identity, id, number, number, key)));
  if (!line.included) head.append(element("strong", "Low line confidence"));
  const row = element("p", "", "mono mt-1 flex flex-wrap gap-x-2 gap-y-1");
  line.signs.forEach((sign, i) => {
    const text = signName(sign) + (line.signDoubt?.[i] ? "?" : "");
    row.append(i >= start && i < end ? element("mark", text, "bg-shade font-semibold underline") : element("span", text));
  });
  const probabilities = line.signP?.slice(start, end).map((p) => pct(p, 0)).join(" · ");
  item.append(head, row, element("p", probabilities ? "Estimated accuracy per marked sign: " + probabilities : "Confidence unavailable", "mt-1 text-xs text-muted"));
  return item;
}

function choosePage(params: URLSearchParams, choices: ReturnType<typeof groupMatches>) {
  const selected = params.get("inside") ?? choices[0]![0];
  const matches = choices.find(([name]) => name === selected)?.[1];
  const page = params.get("page") ?? "1";
  const offset = (Number(page) - 1) * PAGE;
  if (!matches || !/^[1-9]\d*$/.test(page) || offset >= matches.length ||
      ["inside", "page"].some((k) => params.getAll(k).length > 1)) throw new Error("Unknown group or page.");
  return { selected, matches, page, offset };
}

export async function initBetween() {
  const root = document.querySelector<HTMLElement>("[data-between]")!;
  const status = root.querySelector<HTMLElement>("[role=status]")!;
  const groups = root.querySelector<HTMLElement>("[data-groups]")!;
  const result = root.querySelector<HTMLElement>("[data-context]")!;
  const params = new URLSearchParams(location.search);
  for (const input of root.querySelectorAll("input")) input.defaultValue = params.get(input.name) ?? "";
  const { release, source, lookup, between } = root.dataset;
  try {
    const directory = await asset<Directory>(between!);
    root.querySelector("datalist")!.append(...directory.names.map((n) => new Option(signName(n))));
    if (!params.size) return;
    status.textContent = "Finding passages…";
    const pair = parsePair(params, directory.names);
    const key = pair.join(" ");
    const prefix = (await sha256Hex(new TextEncoder().encode(key).buffer)).slice(0, 2);
    const digest = directory.shards[prefix];
    const hits = digest ? (await asset<Pairs>(digest))[key] ?? [] : [];
    const choices = groupMatches(hits);
    const title = pair.map(signName).join(" … ");
    status.textContent = title + " · " + counts(hits);
    if (!choices.length) return;
    const { selected, matches, page, offset } = choosePage(params, choices);
    const select = element("select", "", "mt-1 block max-w-full border border-muted py-1 font-normal");
    select.id = "group";
    for (const [inside, rows] of choices) select.add(new Option(`${label(inside)} · ${counts(rows)}`, inside));
    select.value = selected;
    const caption = element("label", "Reading between the signs", "text-sm font-semibold");
    caption.htmlFor = select.id;
    function url(inside: string, n: number) {
      return "/between/?" + new URLSearchParams({ first: pair[0], last: pair[1], inside, page: String(n) }).toString();
    }
    const choose = element("button", "Show group", "mt-2 border border-muted px-3 py-1 text-sm");
    choose.onclick = () => { location.assign(url(select.value, 1)); };
    groups.append(caption, select, choose);
    const rows = matches.slice(offset, offset + PAGE);
    const data = await witnesses(lookup!, rows);
    const list = element("ul");
    list.append(...rows.map((hit, i) => context({ release: release!, source: source! }, pair, hit, data[i]!)));
    const nav = element("nav", "", "my-3 flex flex-wrap items-center gap-4 text-sm");
    nav.ariaLabel = "Occurrence pages";
    nav.append(`${label(selected)} · ${offset + 1}–${offset + rows.length} of ${matches.length}`);
    if (offset) nav.append(link("Previous", url(selected, Number(page) - 1)));
    if (offset + PAGE < matches.length) nav.append(link("Next", url(selected, Number(page) + 1)));
    result.append(nav, element("p", "Open a line for the reading and photo source. Sign positions may be unavailable.", "mb-3 text-sm"), list);
  } catch (error) {
    status.textContent = "Cannot show passages. " + (error as Error).message;
  }
}

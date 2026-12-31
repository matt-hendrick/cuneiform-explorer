// "Find similar texts" on the edit page: the reader's parallels search, run on the revised reading in this tab.
// Requests carry no reading text: the browser fetches the pinned photo reading, the sign tables and index shards
// named by hashes of sign sequences, as the Reader does. Nothing is stored or added to the address.
import { editionLines, onlyInRevision, searchLines, type SignList } from "../lib/atf-signs";
import type { Edition } from "../lib/atf";
import type { ReaderParallel } from "../lib/search/reader-parallels";
import { fetchWitness } from "./concordance-asset";
import { shared } from "./search-chunks";
import { getJson } from "./search-source";

interface Editing {
  tablet: string;
  tid: number;
  edition: Edition;
  edits: ReadonlyMap<number, string>;
  problems: ReadonlySet<number>;
}

const signList = shared(async (): Promise<SignList> => {
  const [values, names] = await Promise.all([
    getJson<Record<string, string | null>>("/data/search/sign-values.json"),
    getJson<string[]>("/data/search/signs.json"),
  ]);
  return { values: new Map(Object.entries(values)), names: new Set(names) };
});

/** Sets up the panel; returns the function the editor calls after every edit. */
export function initRevisedParallels(root: HTMLElement, { tablet, tid, edition, edits, problems }: Editing) {
  const panel = root.querySelector<HTMLElement>("[data-parallels]")!;
  const button = panel.querySelector("button")!;
  const status = panel.querySelector<HTMLElement>("[role=status]")!;
  const list = panel.querySelector("ul")!;
  const template = panel.querySelector("template")!;
  const photo = shared(() => fetchWitness(panel.dataset.lookup!, tid).then((w) => editionLines(edition.readings, w.lines)));
  const name = (i: number) => {
    const { section, label } = edition.readings[i]!;
    return `${section} ${label}`.trim();
  };
  let pending: AbortController | undefined;
  let shown = false;

  function append(match: ReaderParallel, checked: number, revised: boolean) {
    const item = template.content.cloneNode(true) as DocumentFragment;
    const link = item.querySelector("a")!;
    link.href = match.href;
    item.querySelector("strong")!.textContent = match.id;
    const source = match.source === "OCR" ? "Photo reading" : match.source + " edition";
    item.querySelector(".meta")!.textContent = `${match.period} · ${source}`;
    item.querySelector(".count")!.textContent = `${match.shared} of ${checked}`;
    item.querySelector(".where")!.textContent = name(match.line - 1);
    item.querySelector(".phrase")!.textContent = match.example;
    item.querySelector<HTMLElement>(".revised")!.hidden = !revised;
    list.append(item);
  }

  async function search() {
    pending?.abort();
    const request = new AbortController();
    pending = request;
    list.replaceChildren();
    shown = true;
    if (problems.size) {
      status.textContent = "Fix the marked lines before searching.";
      return;
    }
    status.textContent = "Looking for shared sign sequences…";
    try {
      const [lines, signs] = await Promise.all([photo(), signList()]);
      if (request.signal.aborted) return;
      if (!lines) {
        status.textContent = "Similar texts are unavailable: this edition’s lines do not match its photo reading.";
        return;
      }
      const parsed = searchLines(edition.readings, lines, edits, signs);
      if (!parsed.ok) {
        status.textContent = `Similar texts are unavailable for this revision. ${name(parsed.line)}: ${parsed.reason}`;
        return;
      }
      const [{ readerParallels }, { querySource }] = await Promise.all([
        import("../lib/search/reader-parallels"), import("./search-source"),
      ]);
      const source = querySource(request.signal, panel.dataset.manifest!);
      const { matches, checked, total } = await readerParallels(parsed.lines, source, new Set([tablet]));
      if (request.signal.aborted) return;
      const original = lines.map((l) => l.signs);
      for (const match of matches) append(match, checked, onlyInRevision(match.example, original));
      const scope = parsed.revised.length
        ? `Searched with ${parsed.revised.length} revised ${parsed.revised.length === 1 ? "line" : "lines"}.`
        : "No lines revised: these are the photo reading’s own matches.";
      const sample = checked < total ? ` Checked ${checked} of ${total} distinct three-sign sequences.` : "";
      status.textContent = (matches.length ? "Ranked by shared sequences of three signs. " : "No close parallels found. ") + scope + sample;
    } catch {
      if (request.signal.aborted) return;
      status.textContent = "Couldn’t load the search index. Check your connection and try again.";
    }
  }

  button.addEventListener("click", () => { void search(); });
  return () => {
    if (!shown) return;
    pending?.abort();
    shown = false;
    list.replaceChildren();
    status.textContent = "Your reading changed. Search again to update similar texts.";
  };
}

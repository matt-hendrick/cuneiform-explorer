import type { ReaderParallel } from "../lib/search/reader-parallels";

type Lines = readonly (readonly string[])[];

export function initParallels() {
  const app = document.querySelector<HTMLElement>("#browser-reader")!;
  const panel = document.querySelector<HTMLElement>("#parallels")!;
  const toggle = panel.querySelector("button")!;
  const results = panel.querySelector<HTMLElement>("#parallel-results")!;
  const message = results.querySelector("p")!;
  const list = results.querySelector("ul")!;
  const template = panel.querySelector("template")!;
  app.querySelector(".output")!.append(panel);

  let lines: Lines = [];
  let pending: AbortController | undefined;
  let complete = false;

  function append(match: ReaderParallel, checked: number) {
    const item = template.content.cloneNode(true) as DocumentFragment;
    item.querySelector("strong")!.textContent = match.id;
    const link = item.querySelector("a")!;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.href = match.href;
    const source = match.source === "OCR" ? "Photo reading" : match.source + " edition";
    item.querySelector(".meta")!.textContent = [match.period, source].filter(Boolean).join(" · ");
    const button = item.querySelector<HTMLButtonElement>(".line")!;
    button.textContent = "Line " + String(match.line);
    const first = match.example.split(" ");
    const line = lines[match.line - 1] ?? [];
    const start = line.findIndex((_, i) => first.every((sign, j) => sign === line[i + j]));
    const sign = app.querySelector<HTMLElement>(`.sign[data-line="${match.line}"][data-i="${start}"]`);
    if (sign) {
      button.setAttribute("aria-label", "Line " + String(match.line) + " in your reading, shared with " + match.id);
      button.onclick = () => { sign.focus(); };
    } else {
      button.replaceWith(button.textContent);
    }
    item.querySelector(".phrase")!.textContent = match.example;
    item.querySelector(".count")!.textContent = `${match.shared} of ${checked}`;
    list.append(item);
  }

  function close() {
    pending?.abort();
    pending = undefined;
    toggle.setAttribute("aria-expanded", "false");
    toggle.textContent = "Find similar texts";
    results.hidden = true;
  }

  app.addEventListener("reader:lines", event => {
    close();
    lines = (event as CustomEvent<{lines: Lines}>).detail.lines;
    list.replaceChildren();
    complete = false;
    message.textContent = "";
    panel.hidden = !lines.some(line => line.length >= 4);
  });

  toggle.addEventListener("click", () => { void search(); });
  async function search() {
    if (toggle.getAttribute("aria-expanded") === "true") { close(); return; }
    toggle.setAttribute("aria-expanded", "true");
    toggle.textContent = "Similar texts";
    results.hidden = false;
    if (complete) return;
    const request = new AbortController();
    pending = request;
    message.textContent = "Looking for shared sign sequences…";
    try {
      const [{readerParallels}, {querySource}] = await Promise.all([
        import("../lib/search/reader-parallels"), import("./search-source"),
      ]);
      if (request.signal.aborted) return;
      const source = querySource(request.signal, panel.dataset.manifest!);
      const {matches, checked, total} = await readerParallels(lines, source);
      if (request.signal.aborted) return;
      for (const match of matches) append(match, checked);
      const sample = checked < total ? ` Checked ${checked} of ${total} distinct three-sign sequences.` : "";
      message.textContent = (matches.length
        ? "Ranked by shared sequences of three signs. Longer and rarer matches count more."
        : "No close parallels found for these signs.") + sample;
      complete = true;
      if (document.activeElement === toggle) panel.scrollIntoView({ block: "start" });
    } catch {
      if (request.signal.aborted) return;
      list.replaceChildren();
      close();
      toggle.textContent = "Retry search for similar texts";
      results.hidden = false;
      message.textContent = "Couldn’t load the search index. Check your connection.";
    }
  }
}

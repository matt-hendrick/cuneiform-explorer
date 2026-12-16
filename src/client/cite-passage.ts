import { tabletPath } from "../lib/occurrence";
import type { Witness } from "../lib/concordance";
import { comparisonPath, lineReference, passageCitation, passagePath, selectedPassage, signReference } from "../lib/passage-link";
import { asset, fetchWitness } from "./concordance-asset";
import { copyButton } from "./copy";
import { rowFor } from "./passage";
import { link } from "./photo-controls";

function showPassage(root: HTMLElement, witness: Witness, params: URLSearchParams) {
  const { release, source, built, site } = root.dataset;
  const identity = { release: release!, source: source! };
  const { lines, id } = witness;
  const { start, end, match: occurrence } = selectedPassage(params, identity, witness);
  const { model, periodKey, photo } = witness;
  root.querySelector("[data-attribution]")!.append(
    `Automated reading by ${model} · `, link(`Release ${release}`, `/release/#model-${periodKey}`),
    " · Photo from ", link(photo.source, photo.page ?? photo.url));
  root.querySelector<HTMLElement>(lines[start]!.signP ? "[data-calibrated]" : "[data-uncalibrated]")!.hidden = false;
  const from = root.querySelector<HTMLSelectElement>('[name="from"]')!;
  const through = root.querySelector<HTMLSelectElement>('[name="through"]')!;
  const selected = root.querySelector<HTMLElement>("[data-lines]")!;
  const citation = root.querySelector<HTMLElement>("[data-citation]")!;
  const permalink = root.querySelector<HTMLAnchorElement>("[data-permalink]")!;
  for (const select of [from, through]) {
    lines.forEach((line, i) => select.add(new Option(`${i + 1} · ${lineReference(line)}`, String(line.line))));
  }
  from.selectedIndex = start;
  through.selectedIndex = end;
  function update() {
    const a = from.selectedIndex;
    const b = through.selectedIndex;
    for (const option of through.options) option.disabled = option.index < a;
    const first = lines[a]!, last = lines[b]!;
    const match = a === start && b === end ? occurrence : undefined;
    const path = passagePath(identity, id, first.line, last.line, match?.key);
    const where = match ? `, ${signReference(match)}` : "";
    const tablet = root.querySelector<HTMLAnchorElement>("[data-tablet] a")!;
    tablet.href = tabletPath(id, first.line, match?.key);
    permalink.href = new URL(path, site).href;
    citation.textContent = passageCitation(witness, first, last, identity.release, built!, permalink.href, where);
    selected.replaceChildren(...lines.slice(a, b + 1).map((line) => rowFor(id, line, match)));
    root.querySelector<HTMLAnchorElement>("[data-compare-passage]")!.href = comparisonPath(new URL(permalink.href).searchParams);
    root.querySelector<HTMLAnchorElement>("[data-save-passage]")!.href = `/collection/#${path}`;
    history.replaceState(null, "", path);
  }
  from.onchange = () => {
    through.selectedIndex = from.selectedIndex;
    update();
  };
  through.onchange = update;
  update();
  copyButton(root.querySelector("[data-copy-citation]")!, () => citation.textContent);
  copyButton(root.querySelector("[data-copy-link]")!, () => permalink.href);
  root.querySelector<HTMLElement>("[data-resolved]")!.hidden = false;
}

export async function initPassage() {
  const root = document.querySelector<HTMLElement>("[data-passage]")!;
  const message = root.querySelector<HTMLElement>("[data-message]")!;
  const params = new URLSearchParams(location.search);
  const id = params.get("tablet");
  try {
    if (!id || params.getAll("tablet").length !== 1) throw new Error("Choose a tablet to cite.");
    const ids = new Map(await asset<[string, number][]>(root.dataset.ids!));
    const tid = ids.get(id);
    if (tid === undefined) throw new Error(`${id} has no reading in this release.`);
    const tablet = root.querySelector<HTMLElement>("[data-tablet]")!;
    tablet.append(link(`Open tablet ${id}`, `/tablets/${id}/`));
    const witness = await fetchWitness(root.dataset.lookup!, tid);
    if (witness.id !== id) throw new Error("Tablet mismatch.");
    showPassage(root, witness, params);
    tablet.append(" · ", [witness.period, witness.provenience].filter(Boolean).join(" · "));
    message.textContent = "";
  } catch (error) {
    message.textContent = `Cannot open the cited passage. ${(error as Error).message}`;
  }
}

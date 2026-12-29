import { readerName } from "../lib/public-version";
import type { Witness } from "../lib/concordance";
import { comparisonPath, lineReference, passageCitation, passagePath, readerGroup, selectedPassage, signReference } from "../lib/passage-link";
import { asset, fetchWitness } from "./concordance-asset";
import { copyButton } from "./copy";
import { passageTabletPath, rowFor } from "./passage";
import { isEnvelope } from "../lib/envelope";
import { recordSearch } from "./record-search";
import { envelopeLink, link } from "./photo-controls";

function showPassage(root: HTMLElement, witness: Witness, params: URLSearchParams) {
  const { release, source, built, site } = root.dataset;
  const identity = { release: release!, source: source! };
  const { lines, id } = witness;
  const { start, end, match: occurrence } = selectedPassage(params, identity, witness);
  const { model, periodKey, photo } = witness;
  const attribution = root.querySelector("[data-attribution]")!;
  attribution.append("Automated reading · ", link(`Release ${identity.release}`, `/release/#model-${periodKey}`));
  root.querySelector("[data-model]")!.textContent = readerName(model);
  const credit = root.querySelector("[data-source-links]")!;
  const records = recordSearch(root);
  root.querySelector<HTMLElement>(lines[start]!.signP ? "[data-calibrated]" : "[data-uncalibrated]")!.hidden = false;
  const from = root.querySelector<HTMLSelectElement>('[name="from"]')!;
  const through = root.querySelector<HTMLSelectElement>('[name="through"]')!;
  const selected = root.querySelector<HTMLElement>("[data-lines]")!;
  const citation = root.querySelector<HTMLElement>("[data-citation]")!;
  const permalink = root.querySelector<HTMLAnchorElement>("[data-permalink]")!;
  for (const select of [from, through]) {
    lines.forEach((line, i) => { select.add(new Option(`${i + 1} · ${lineReference(line)}`, String(line.line))); });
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
    tablet.href = passageTabletPath(id, first, identity, match?.key);
    permalink.href = new URL(path, site).href;
    citation.textContent = passageCitation(witness, first, last, identity.release, built!, permalink.href, where);
    selected.replaceChildren(...lines.slice(a, b + 1).map((line) => rowFor(id, line, identity, match)));
    root.querySelector<HTMLAnchorElement>("[data-compare-passage]")!.href = comparisonPath(new URL(permalink.href).searchParams);
    root.querySelector<HTMLAnchorElement>("[data-save-passage]")!.href = `/collection/#${path}`;
    const range = lines.slice(a, b + 1);
    credit.replaceChildren();
    if (range.some(l => !isEnvelope(l.surface))) {
      credit.append(link("Photo at " + photo.source, photo.page ?? photo.url));
      if (photo.display !== "inline") credit.append(" ↗");
      if (photo.positionsWithheld) credit.append(" · ", photo.positionsWithheld);
    }
    if (range.some(l => isEnvelope(l.surface))) credit.append(envelopeLink(witness.envelope));
    history.replaceState(null, "", path);
    records(a === b ? first : undefined, match);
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
    const open = link(id, `/tablets/${id}/`);
    open.setAttribute("aria-label", `Open tablet ${id}`);
    tablet.replaceChildren(open);
    const witness = await fetchWitness(root.dataset.lookup!, tid);
    if (witness.id !== id) throw new Error("Tablet mismatch.");
    showPassage(root, witness, params);
    const info = [readerGroup(witness.period), witness.provenience].filter(Boolean).join(" · ");
    if (info) tablet.append(" · ", info);
    message.textContent = "";
  } catch (error) {
    message.textContent = `Cannot open the cited passage. ${(error as Error).message}`;
  }
}

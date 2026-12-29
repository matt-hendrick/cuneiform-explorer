import { bdtnsUrl } from "../lib/search/catalogue-link";
import { projectAt, projectName } from "../lib/release/edition";
import { KIND, type Catalog, type Names } from "../lib/search/data";
import type { Result } from "../lib/search/engine";
import { previewPhoto } from "./search-photo";

export function h<K extends keyof HTMLElementTagNameMap>(tag: K, props: Partial<HTMLElementTagNameMap[K]> = {}, ...kids: (Node | string)[]) {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...kids);
  return e;
}

function resultLabel({ id, designation, museum, cdliId }: Names, ebl: boolean, refs?: string[]): string {
  const cross = ebl && cdliId ? `CDLI cross-reference ${cdliId}` : null;
  if (!refs || (ebl && refs.length === 1 && refs[0] === id)) return [designation ?? museum, cross].filter(Boolean).join(" · ");
  return [designation, `eBL cross-reference ${refs.join(", ")}`, cross, museum && `Museum number ${museum}`].filter(Boolean).join(" · ");
}

function heading(r: Result, n: Names, cat: Catalog, drafted: boolean) {
  if (drafted) return { href: `/tablets/${n.id}/`, where: "Automated reading" };
  const project = projectAt(n.oracc, r.hits[0]?.line ?? 0);
  if (!project) return { href: n.url!, where: cat.kind[r.row] === KIND.cdli ? "CDLI text record" : "eBL text record" };
  const multi = n.oracc!.length > 1;
  return { href: multi && !r.hits.length ? `/tablets/${n.id}/#oracc` : project.url,
    where: multi ? "ORACC" : projectName(project.project) };
}

// Header links meet the 24px minimum target size when the header wraps onto stacked lines.
const SMALL_LINK = "min-h-6 text-xs leading-6";

function sourceLinks(r: Result, n: Names, drafted: boolean) {
  const multi = (n.oracc?.length ?? 0) > 1;
  return [
    ...(drafted || (multi && !r.hits.length) ? (n.oracc ?? []).map(p =>
      h("a", { href: p.url, className: SMALL_LINK }, projectName(p.project))) : []),
    ...(drafted && n.url && !n.oracc ? [h("a", { href: n.url, className: SMALL_LINK }, "text record")] : []),
  ];
}

export function resultHeader(r: Result, n: Names, cat: Catalog, drafted: boolean, surface?: string) {
  const { href, where } = heading(r, n, cat, drafted);
  const label = cat.facets.period[cat.period[r.row]!];
  const period = label === "Hellenistic" && cat.facets.period[cat.periodParents?.[cat.period[r.row]!] ?? -1] === "Late Babylonian"
    ? "Late Babylonian (Hellenistic)"
    : n.cataloguePeriod ?? label ?? "Period unknown";
  const facets = [cat.facets.provenience[cat.provenience[r.row]!], cat.facets.genre[cat.genre[r.row]!]];
  const name = resultLabel(n, cat.kind[r.row] === KIND.ebl, r.eblRefs);
  const items: HTMLElement[] = [
    h("a", { href, className: "mono font-semibold" }, n.id),
    ...(name ? [h("span", { className: "text-sm wrap-anywhere" }, name)] : []),
    h("span", { className: "text-sm text-muted" }, [period, ...facets, where].filter(Boolean).join(" · ")),
    ...(n.bdtns ? [h("a", { href: bdtnsUrl(n.bdtns), className: SMALL_LINK }, `BDTNS catalogue ${n.bdtns}`)] : []),
    ...(n.photoReadingId ? [h("a", { href: `/tablets/${n.photoReadingId}/`, className: SMALL_LINK }, "View photo reading")] : []),
    ...sourceLinks(r, n, drafted),
  ];
  const photo = drafted ? previewPhoto(n, surface) : undefined;
  if (photo) items.push(h("a", {
    href: photo.href, target: "_blank", rel: "noopener", className: "ml-auto min-h-6 text-sm leading-6 font-semibold",
    title: photo.credit ?? photo.label,
    ariaLabel: [photo.label, n.id, photo.credit, "opens in new tab"].filter(Boolean).join(", "),
  }, photo.label + " ↗"));
  // Spaces keep the items apart in copied text and for assistive technology; the flex layout ignores them.
  return h("p", { className: "flex flex-wrap items-baseline gap-x-3" }, ...items.flatMap((item, i) => i ? [" ", item] : [item]));
}

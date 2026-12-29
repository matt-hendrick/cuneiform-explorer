import type { Site } from "../release/model";
import type { Link } from "../release/external";
import { listPages, pageHref } from "../paging";
import { slugify } from "../slug";
import { normaliseId } from "./query";
import { catalogueLink, tabletFragments } from "./catalogue-link";

// These tablets have no photo reading. Keep notices outside the text catalogue,
// result counts and downloads, even when an edition of the same tablet exists.
export function withheldPages({ withheld, release }: Pick<Site, "withheld" | "release">) {
  return Object.entries(release.info.withheld_reasons).flatMap(([key, text]) => {
    const tablets = withheld.filter((t) => t.withheld === key);
    if (!tablets.length) return [];
    const reason = slugify(key);
    return listPages(tablets, `/withheld/${reason}/`).map(({ page, list }) => ({ reason, text, page, list }));
  });
}

export function withheldIndex(site: Pick<Site, "withheld" | "release">) {
  const pages = withheldPages(site).map(({ text, list }) => ({
    reason: text, page: pageHref(list.base, list.page), ids: list.rows.map((t) => t.id),
  }));
  const fragments: Record<string, string[]> = {};
  const editions: Record<string, Link[]> = {};
  const linked = tabletFragments(site.release);
  for (const t of site.withheld) {
    const ids = linked(t);
    if (ids.length) fragments[t.id] = ids;
    const links = site.release.external?.get(t.id);
    if (links?.length) editions[t.id] = links;
  }
  return { manifest: site.release.manifestSha256, pages, fragments, ...(Object.keys(editions).length && { editions }) };
}

export type WithheldIndex = ReturnType<typeof withheldIndex>;

export function withheldNotices(file: WithheldIndex, manifest: string, text: string) {
  if (file.manifest !== manifest) throw new Error("Withheld list differs from this release. Reload the page.");
  const link = catalogueLink(text);
  if (link?.source === "ebl" && !file.fragments) throw new Error("Missing fragment links. Reload the page.");
  const exact = normaliseId(text);
  return file.pages.flatMap(({ page, ids, reason }) => ids
    .filter((id) => link?.source === "ebl" ? file.fragments[id]?.includes(link.id)
      : link ? id === link.id : normaliseId(id) === exact)
    .map((id) => ({ id, reason, href: page + "#" + encodeURIComponent(id), editions: file.editions?.[id] })));
}

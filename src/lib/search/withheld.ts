import type { Site } from "../release/model";
import { listPages, pageHref } from "../paging";
import { slugify } from "../slug";
import { normaliseId } from "./query";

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
  return { manifest: site.release.manifestSha256, pages };
}

export type WithheldIndex = ReturnType<typeof withheldIndex>;

export function withheldNotices(file: WithheldIndex, manifest: string, text: string) {
  if (file.manifest !== manifest) throw new Error("Withheld list differs from this release. Reload the page.");
  const exact = normaliseId(text);
  return file.pages.flatMap(({ page, ids, reason }) => ids
    .filter((id) => normaliseId(id) === exact)
    .map((id) => ({ id, reason, href: page + "#" + encodeURIComponent(id) })));
}

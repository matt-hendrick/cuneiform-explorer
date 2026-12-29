import type { Release } from "../release/read";
import type { TabletRow } from "../release/types";

interface Reference { source: "cdli" | "ebl"; id: string }

/** The short BDTNS permalink redirects through plain HTTP. */
export function bdtnsUrl(number: string) {
  return `https://bdtns.cesga.es/catalogo_directo_new.php?numBDTS=${encodeURIComponent(number)}`;
}

/** Only single-record links written by the catalogue. Never follow a submitted URL. */
export function catalogueLink(input: string): Reference | undefined {
  const text = input.trim();
  if (!/^https:\/\//i.test(text)) return;
  let url: URL;
  try { url = new URL(text); } catch { return; }
  // Compare the submitted path too: URL resolves dot segments and backslashes.
  if (text !== url.origin + url.pathname) return;
  if (url.origin === "https://cdli.earth") {
    const digits = /^\/artifacts\/(\d{1,6})$/.exec(url.pathname)?.[1];
    if (digits && Number(digits)) return { source: "cdli", id: "P" + digits.padStart(6, "0") };
  }
  if (url.origin === "https://www.ebl.lmu.de") {
    const part = /^\/fragmentarium\/((?:[\w.~-]|%[\da-fA-F]{2})+)$/.exec(url.pathname)?.[1];
    if (!part) return;
    let id: string;
    try { id = decodeURIComponent(part); } catch { return; }
    if (id.trim() && !/\p{Cc}/u.test(id)) return { source: "ebl", id };
  }
  return undefined;
}

/** Use explicit photo pages and edition membership, never a museum-number resemblance. */
export function tabletFragments(release: Release) {
  const editions = new Map(release.tables["edited.parquet"].map((e) => [e.edition, e.ebl_ids]));
  return (t: TabletRow) => {
    const ids = new Set(t.edition ? editions.get(t.edition) : undefined);
    for (const url of [t.ebl_url, t.photo_page_url]) {
      const link = url && catalogueLink(url);
      if (link && link.source === "ebl") ids.add(link.id);
    }
    return [...ids];
  };
}

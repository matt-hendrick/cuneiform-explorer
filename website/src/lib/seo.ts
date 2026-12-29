// Page metadata: titles, descriptions, the citation tags reference managers read (Highwire Press citation_* and
// Dublin Core <meta>, a COinS span), and schema.org JSON-LD.

export const SITE_NAME = "Cuneiform Explorer";

export const META_DESCRIPTION_MAX_LENGTH = 155;

/** Collapses whitespace and shortens TEXT to at most MAX characters at a word boundary, with an ellipsis. */
export function truncateDescription(text: string, max = META_DESCRIPTION_MAX_LENGTH): string {
  const s = text.replace(/\s+/g, " ").trim();
  if (s.length <= max) return s;
  const cut = s.slice(0, max - 1);
  const space = cut.lastIndexOf(" ");
  return (space > 0 ? cut.slice(0, space) : cut).replace(/[\s.,;:!?-]+$/, "") + "…";
}

export interface Citation {
  title: string;
  /** ISO date of the release. */
  date: string;
  url: string;
  release: string;
  /** Other identifiers of the object: P-number, museum number. */
  identifiers: string[];
  /** The source's page of the object (CDLI, eBL). */
  sourceUrl: string | null;
}

/** [name, content] pairs of the <meta> tags of a citable page. */
export function citationMeta(c: Citation): [string, string][] {
  const day = c.date.slice(0, 10);
  return [
    ["citation_title", c.title],
    ["citation_publisher", SITE_NAME],
    ["citation_publication_date", day.replaceAll("-", "/")],
    ["citation_online_date", day.replaceAll("-", "/")],
    ["citation_public_url", c.url],
    ["citation_technical_report_number", `Release ${c.release}`],
    ["DC.title", c.title],
    ["DC.publisher", SITE_NAME],
    ["DC.date", day],
    ["DC.type", "Dataset"],
    ["DC.identifier", c.url],
    ...c.identifiers.map((id): [string, string] => ["DC.identifier", id]),
    ...(c.sourceUrl ? [["DC.relation", c.sourceUrl] as [string, string]] : []),
  ];
}

/** The title attribute of a COinS span (OpenURL 1.0 KEV, Dublin Core format), which Zotero and others read. */
export function coins(c: Citation): string {
  const kv: [string, string][] = [
    ["ctx_ver", "Z39.88-2004"],
    ["rft_val_fmt", "info:ofi/fmt:kev:mtx:dc"],
    ["rft.type", "dataset"],
    ["rft.title", c.title],
    ["rft.publisher", SITE_NAME],
    ["rft.date", c.date.slice(0, 10)],
    ["rft.identifier", c.url],
    ...c.identifiers.map((id): [string, string] => ["rft.identifier", id]),
  ];
  return kv.map(([k, v]) => `${k}=${encodeURIComponent(v)}`).join("&");
}

/** The citation line shown on the page and copied by its button. */
export function citationText(c: Citation): string {
  return `${c.title}. ${SITE_NAME}, release ${c.release} (${c.date.slice(0, 10)}). ${c.url}`;
}

/** schema.org JSON-LD for a tablet page: a Dataset about the object, part of the release, with its breadcrumbs. */
export function tabletJsonLd(c: Citation, crumbs: { name: string; url: string }[]): Record<string, unknown> {
  return {
    "@context": "https://schema.org",
    "@graph": [
      {
        "@type": "Dataset",
        "@id": `${c.url}#dataset`,
        name: c.title,
        url: c.url,
        datePublished: c.date.slice(0, 10),
        publisher: { "@type": "Organization", name: SITE_NAME },
        identifier: c.identifiers,
        version: c.release,
        ...(c.sourceUrl ? { isBasedOn: c.sourceUrl } : {}),
      },
      {
        "@type": "BreadcrumbList",
        itemListElement: crumbs.map((b, i) => ({ "@type": "ListItem", position: i + 1, name: b.name, item: b.url })),
      },
    ],
  };
}

/** JSON for a <script type="application/ld+json">, safe inside HTML. */
export const serializeJsonLd = (data: unknown): string => JSON.stringify(data).replace(/</g, "\\u003c");

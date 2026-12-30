// The release files the site serves for download, as they are in the release folder.
import { readerDownloadRoot } from "./reader-downloads";
import { TABLE_FILES, type ReleaseInfo } from "./release/types";
import { AREAS, ESTIMATES } from "./release/photo-areas";
import { EXTERNAL } from "./release/external";
import { ORACC } from "./release/oracc";
import { BDTNS, BDTNS_EDITED } from "./release/bdtns";
import { CATALOGUE_VIEWS } from "./release/catalogue-views";

export const DOWNLOADS = ["release.json", "schema.json", ...TABLE_FILES] as const;

/** The release's sources, credits and terms: only the files listed in release.json are served. */
const NOTICE = "NOTICE.md";
const OPTIONAL_FILES = [NOTICE, "NOTICES.json", CATALOGUE_VIEWS, BDTNS, BDTNS_EDITED, ORACC, EXTERNAL, AREAS, ESTIMATES];
/** The notices for the third-party code and fonts the site itself ships, written by the build (scripts/notices.mjs). */
export const SITE_NOTICES = "/THIRD-PARTY-NOTICES.txt";

export const downloadsOf = (info: ReleaseInfo): string[] => [
  ...DOWNLOADS, ...OPTIONAL_FILES.filter((file) => file in info.files),
];

/** The notice's address in the downloads, or null when the release lists none. */
export const noticeHref = (info: ReleaseInfo): string | null => (NOTICE in info.files ? readerDownloadRoot(info.release) + NOTICE : null);

/** The Content-Type a download is served with. */
export const downloadType = (file: string): string =>
  file.endsWith(".json") ? "application/json" : file.endsWith(".md") ? "text/markdown; charset=utf-8" : "application/vnd.apache.parquet";

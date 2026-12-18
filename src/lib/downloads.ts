// The release files the site serves for download, as they are in the release folder.
import { TABLE_FILES, type ReleaseInfo } from "./release/types";

export const DOWNLOADS = ["release.json", "schema.json", ...TABLE_FILES] as const;

/** The release's sources, credits and terms: served, linked and listed only when release.json lists it. */
export const NOTICE = "NOTICE.md";
/** The notices for the third-party code and fonts the site itself ships, written by the build (scripts/notices.mjs). */
export const SITE_NOTICES = "/THIRD-PARTY-NOTICES.txt";

/** Whether the release lists its notice file. */
export const hasNotice = (info: ReleaseInfo): boolean => NOTICE in info.files;

/** The files a release offers for download: the fixed ones, and its notice when it lists one. */
export const downloadsOf = (info: ReleaseInfo): string[] => [...DOWNLOADS, ...(hasNotice(info) ? [NOTICE] : [])];

/** The notice's address in the downloads, or null when the release lists none. */
export const noticeHref = (info: ReleaseInfo): string | null => (hasNotice(info) ? `/downloads/${info.release}/${NOTICE}` : null);

/** The Content-Type a download is served with. */
export const downloadType = (file: string): string =>
  file.endsWith(".json") ? "application/json" : file.endsWith(".md") ? "text/markdown; charset=utf-8" : "application/vnd.apache.parquet";

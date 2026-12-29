// The release's own files, byte for byte (their SHA-256 is on the release page and in release.json), and its notice
// of sources, credits and terms when release.json lists one.
import type { APIRoute, GetStaticPaths } from "astro";
import { extname } from "node:path";
import { TYPES } from "../../../../scripts/r2.mjs";
import { browserReader } from "../../../lib/browser-reader";
import { getSite } from "../../../lib/release/model";
import { downloadsOf, downloadType } from "../../../lib/downloads";
import { readerDownloadId, readerDownloads, readerResponse, RESULTS, SUMS } from "../../../lib/reader-downloads";

export const getStaticPaths = (async () => {
  const site = await getSite();
  const { info } = site.release;
  const paths = downloadsOf(info).map((file) => ({ params: { release: info.release, file } }));
  const reader = readerDownloads(info.periods);
  if (reader) {
    const release = readerDownloadId(info.release);
    const files = [SUMS, ...reader.zips.map((z) => z.file)];
    if (reader.resultsHash) files.push(RESULTS);
    for (const file of files) paths.push({ params: { release, file } });
  }
  const browser = browserReader();
  if (browser) {
    for (const file of browser.assets) paths.push({ params: { release: browser.version, file } });
  }
  return paths;
}) satisfies GetStaticPaths;

export const GET: APIRoute = async ({ params }) => {
  const site = await getSite();
  const file = params.file!;
  const browser = browserReader();
  if (browser && params.release === browser.version) {
    const type = TYPES.get(extname(file));
    if (!type || !browser.assets.includes(file)) throw new Error("Unexpected browser asset: " + file);
    return new Response(browser.read(file), { headers: { "Content-Type": type } });
  }
  // Extra manifest entries must never shadow the independently checked reader files.
  const bytes = downloadsOf(site.release.info).includes(file) ? site.release.files.get(file) : undefined;
  if (!bytes) {
    const reader = readerDownloads(site.release.info.periods);
    if (reader) return readerResponse(reader, file);
    throw new Error(`Missing release download: ${file}`);
  }
  return new Response(bytes, { headers: { "Content-Type": downloadType(file) } });
};

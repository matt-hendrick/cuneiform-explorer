// The release's own files, byte for byte (their SHA-256 is on the release page and in release.json), and its notice
// of sources, credits and terms when release.json lists one.
import type { APIRoute, GetStaticPaths } from "astro";
import { getSite } from "../../../lib/release/model";
import { downloadsOf, downloadType } from "../../../lib/downloads";
import { readerDownloads, readerResponse, SUMS } from "../../../lib/reader-downloads";

export const getStaticPaths = (async () => {
  const site = await getSite();
  const { info } = site.release;
  const files = downloadsOf(info);
  const reader = readerDownloads(info.periods);
  if (reader) files.push(SUMS, ...reader.zips.map((z) => z.file));
  return files.map((file) => ({ params: { release: info.release, file } }));
}) satisfies GetStaticPaths;

export const GET: APIRoute = async ({ params }) => {
  const site = await getSite();
  const file = params.file!;
  const bytes = site.release.files.get(file);
  if (!bytes) {
    const reader = readerDownloads(site.release.info.periods);
    if (reader) return readerResponse(reader, file);
    throw new Error(`Missing release download: ${file}`);
  }
  return new Response(bytes, { headers: { "Content-Type": downloadType(file) } });
};

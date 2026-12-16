// The release's own files, byte for byte (their SHA-256 is on the release page and in release.json).
import type { APIRoute, GetStaticPaths } from "astro";
import { getSite } from "../../../lib/release/model";
import { DOWNLOADS } from "../../../lib/downloads";

export const getStaticPaths = (async () => {
  const site = await getSite();
  return DOWNLOADS.map((file) => ({ params: { release: site.release.info.release, file } }));
}) satisfies GetStaticPaths;

export const GET: APIRoute = async ({ params }) => {
  const site = await getSite();
  const file = params.file!;
  const type = file.endsWith(".json") ? "application/json" : "application/vnd.apache.parquet";
  const bytes = site.release.files.get(file);
  if (!bytes) throw new Error(`Missing release download: ${file}`);
  return new Response(bytes, { headers: { "Content-Type": type } });
};

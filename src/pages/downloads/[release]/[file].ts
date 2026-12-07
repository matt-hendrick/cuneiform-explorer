// The release's own files, byte for byte (their SHA-256 is on the release page and in release.json).
import type { APIRoute, GetStaticPaths } from "astro";
import { readFileSync } from "node:fs";
import { join } from "node:path";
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
  return new Response(readFileSync(join(site.release.dir, file)), { headers: { "Content-Type": type } });
};

// The second-spelling pair and triple shards, byte for byte as the release wrote them; none for a release without
// them. Search reads only pairs and triples, so the single-sign shards are not served.
import type { APIRoute, GetStaticPaths } from "astro";
import { getSite } from "../../../../lib/release/model";

export const getStaticPaths = (async () => {
  const site = await getSite();
  return Object.entries(site.release.alt?.shardBytes ?? {}).filter(([n]) => n !== "1").flatMap(([n, shards]) =>
    [...shards.keys()].map((hh) => ({ params: { n, hh } })),
  );
}) satisfies GetStaticPaths;

export const GET: APIRoute = async ({ params }) => {
  const site = await getSite();
  const bytes = site.release.alt?.shardBytes[Number(params.n)]?.get(params.hh!);
  if (!bytes) throw new Error(`no second-spelling shard ${params.n!}/${params.hh!}`);
  return new Response(new Uint8Array(bytes), { headers: { "Content-Type": "application/octet-stream" } });
};

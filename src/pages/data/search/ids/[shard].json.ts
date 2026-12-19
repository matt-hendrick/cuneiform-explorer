import type { APIRoute, GetStaticPaths } from "astro";
import { json, searchFiles } from "../../../../lib/search/files";

export const getStaticPaths = (async () =>
  [...(await searchFiles()).ids.keys()].map((shard) => ({ params: { shard: String(shard) } }))) satisfies GetStaticPaths;

export const GET: APIRoute = async ({ params }) => {
  const { ids, writeIds } = await searchFiles();
  const shard = Number(params.shard);
  return json(writeIds(shard, ids.get(shard)!));
};

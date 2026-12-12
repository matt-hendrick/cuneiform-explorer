import type { APIRoute, GetStaticPaths } from "astro";
import { json, searchFiles } from "../../../../lib/search/files";

export const getStaticPaths = (async () =>
  [...(await searchFiles()).ids.keys()].map((shard) => ({ params: { shard: String(shard) } }))) satisfies GetStaticPaths;

export const GET: APIRoute = async ({ params }) => json((await searchFiles()).ids.get(Number(params.shard)));

import type { APIRoute, GetStaticPaths } from "astro";
import { json, searchFiles } from "../../../../lib/search/files";
import { WORD_SHARDS, wordShardName } from "../../../../lib/search/data";

// Every shard is written, an empty one too, so the search page never meets a missing file.
export const getStaticPaths = (() =>
  Array.from({ length: WORD_SHARDS }, (_, k) => ({ params: { shard: wordShardName(k) } }))) satisfies GetStaticPaths;

export const GET: APIRoute = async ({ params }) => json((await searchFiles()).words.get(params.shard!) ?? {});

import type { APIRoute, GetStaticPaths } from "astro";
import { getSite } from "../../../../lib/release/model";
import { buildPairChecks } from "../../../../lib/search/build";
import type { CheckShard } from "../../../../lib/search/data";
import { json, searchFiles } from "../../../../lib/search/files";

export const getStaticPaths = (async () =>
  [...(await getSite()).release.shards[2]!.keys()].map((shard) => ({ params: { shard } }))) satisfies GetStaticPaths;

export const GET: APIRoute = async ({ params }) => {
  const { release } = await getSite();
  const { drafts, edited } = await searchFiles();
  return json({
    manifest: release.manifestSha256,
    pairs: release.info.files[`signgrams/2/${params.shard!}.bin`]!.sha256,
    checks: buildPairChecks(release.shards[2]!.get(params.shard!)!, drafts, edited),
  } satisfies CheckShard);
};

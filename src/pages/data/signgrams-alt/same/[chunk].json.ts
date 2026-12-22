// The second-spelling texts' lines that read the same under both spellings, by edited chunk; none for a release
// without the family.
import type { APIRoute, GetStaticPaths } from "astro";
import { json, searchFiles } from "../../../../lib/search/files";

export const getStaticPaths = (async () =>
  [...(await searchFiles()).same.keys()].map((chunk) => ({ params: { chunk: String(chunk) } }))) satisfies GetStaticPaths;

export const GET: APIRoute = async ({ params }) => {
  const chunk = (await searchFiles()).same.get(Number(params.chunk));
  if (!chunk) throw new Error(`no same-lines chunk ${params.chunk!}`);
  return json(chunk);
};

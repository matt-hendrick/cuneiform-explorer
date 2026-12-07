import type { APIRoute, GetStaticPaths } from "astro";
import { json, searchFiles } from "../../../../lib/search/files";

export const getStaticPaths = (async () =>
  [...(await searchFiles()).edited.keys()].map((chunk) => ({ params: { chunk: String(chunk) } }))) satisfies GetStaticPaths;

export const GET: APIRoute = async ({ params }) => json((await searchFiles()).edited.get(Number(params.chunk)));

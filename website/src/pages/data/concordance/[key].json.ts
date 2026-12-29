import type { APIRoute, GetStaticPaths } from "astro";
import { getConcordance } from "../../../lib/release/concordance";

export const getStaticPaths = (async () => {
  const { files } = await getConcordance();
  return [...files].map(([key, body]) => ({ params: { key }, props: { body } }));
}) satisfies GetStaticPaths;

export const GET: APIRoute<{ body: string }> = ({ props }) =>
  new Response(props.body, { headers: { "Content-Type": "application/json" } });

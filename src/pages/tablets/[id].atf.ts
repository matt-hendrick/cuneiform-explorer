// A drafted tablet's draft edition, as the release writes it: C-ATF, "?" after the signs the release marks doubtful.
import type { APIRoute, GetStaticPaths } from "astro";
import { getSite, type Tablet } from "../../lib/release/model";

export const getStaticPaths = (async () => {
  const site = await getSite();
  return [...site.tablets.values()]
    .filter((t) => t.edition !== null)
    .map((tablet) => ({ params: { id: tablet.row.id }, props: { tablet } }));
}) satisfies GetStaticPaths;

export const GET: APIRoute<{ tablet: Tablet }> = ({ props }) =>
  new Response(props.tablet.edition!.atf, { headers: { "Content-Type": "text/plain; charset=utf-8" } });

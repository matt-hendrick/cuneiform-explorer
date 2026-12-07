// A drafted tablet's sign positions, fetched by the photo panel once the photo has passed its check.
import type { APIRoute, GetStaticPaths } from "astro";
import { getSite, type Tablet } from "../../../lib/release/model";

export const getStaticPaths = (async () => {
  const site = await getSite();
  return [...site.tablets.values()].map((tablet) => ({ params: { id: tablet.row.id }, props: { tablet } }));
}) satisfies GetStaticPaths;

export const GET: APIRoute<{ tablet: Tablet }> = async ({ props }) => {
  const site = await getSite();
  const rows = site.release.tables["lines.parquet"].filter((l) => l.tid === props.tablet.row.tid && l.sign_x !== null);
  const body = {
    lines: rows.map((l) => [l.line, l.sign_x, l.sign_y, l.sign_p]),
    faces: props.tablet.row.faces,
  };
  return new Response(JSON.stringify(body), { headers: { "Content-Type": "application/json" } });
};

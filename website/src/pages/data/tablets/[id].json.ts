// The tablet page and the overlay share a content-addressed URL.
import type { APIRoute, GetStaticPaths } from "astro";
import { getSite } from "../../../lib/release/model";
import { positionAsset } from "../../../lib/release/position-asset";

export const getStaticPaths = (async () => {
  const site = await getSite();
  return [...site.tablets.values()].filter(({ row }) => !row.positions_withheld).map(({ row, lines }) => {
    const { key, body } = positionAsset(site.release.info, row, lines);
    return { params: { id: key }, props: { body } };
  });
}) satisfies GetStaticPaths;

export const GET: APIRoute<{ body: string }> = ({ props }) =>
  new Response(props.body, { headers: { "Content-Type": "application/json" } });

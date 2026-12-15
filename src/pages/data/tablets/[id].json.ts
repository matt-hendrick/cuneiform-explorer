// A drafted tablet's sign positions, fetched by the photo panel once the photo has passed its check.
import type { APIRoute, GetStaticPaths } from "astro";
import { getSite, type Tablet } from "../../../lib/release/model";
import type { LineRow } from "../../../lib/release/types";

let byTid: Promise<Map<number, LineRow[]>> | undefined;

/** The lines with sign positions, grouped by tablet once per build. */
const positioned = (): Promise<Map<number, LineRow[]>> =>
  (byTid ??= getSite().then((site) => {
    const out = new Map<number, LineRow[]>();
    for (const l of site.release.tables["lines.parquet"]) {
      if (l.position_frame !== "photo" || l.sign_x === null) continue;
      const rows = out.get(l.tid);
      if (rows) rows.push(l);
      else out.set(l.tid, [l]);
    }
    return out;
  }));

export const getStaticPaths = (async () => {
  const site = await getSite();
  return [...site.tablets.values()].map((tablet) => ({ params: { id: tablet.row.id }, props: { tablet } }));
}) satisfies GetStaticPaths;

export const GET: APIRoute<{ tablet: Tablet }> = async ({ props }) => {
  const rows = (await positioned()).get(props.tablet.row.tid) ?? [];
  const body = {
    lines: rows.map((l) => [l.line, l.sign_x, l.sign_y, l.sign_p]),
    faces: props.tablet.row.faces,
  };
  return new Response(JSON.stringify(body), { headers: { "Content-Type": "application/json" } });
};

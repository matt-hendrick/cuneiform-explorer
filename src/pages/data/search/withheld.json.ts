import type { APIRoute } from "astro";
import { getSite } from "../../../lib/release/model";
import { json } from "../../../lib/search/files";
import { withheldIndex } from "../../../lib/search/withheld";

export const GET: APIRoute = async () => json(withheldIndex(await getSite()));

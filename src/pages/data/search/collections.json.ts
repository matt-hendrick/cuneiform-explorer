import type { APIRoute } from "astro";
import { facetOptions } from "../../../lib/search/build";
import { json, searchFiles } from "../../../lib/search/files";

export const GET: APIRoute = async () => json(facetOptions((await searchFiles()).catalog, "collection"));

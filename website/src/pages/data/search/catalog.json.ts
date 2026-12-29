import type { APIRoute } from "astro";
import { json, searchFiles } from "../../../lib/search/files";
import { writeCatalog } from "../../../lib/search/data";

export const GET: APIRoute = async () => json(writeCatalog((await searchFiles()).catalog));

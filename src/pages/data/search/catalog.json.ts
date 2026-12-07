import type { APIRoute } from "astro";
import { json, searchFiles } from "../../../lib/search/files";

export const GET: APIRoute = async () => json((await searchFiles()).catalog);

import type { APIRoute } from "astro";
import { json } from "../../../lib/search/files";
import { signValuesFile } from "../../../lib/search/sign-values";

export const GET: APIRoute = async () => json(await signValuesFile());

// The search files of the release being built, made once per build.
import { getSite } from "../release/model";
import { buildCatalog, buildDraftChunks, buildEditedChunks, buildFacts, buildWordShards, signNames } from "./build";

let files: ReturnType<typeof make> | undefined;

async function make() {
  const { release } = await getSite();
  return {
    catalog: buildCatalog(release),
    drafts: buildDraftChunks(release),
    edited: buildEditedChunks(release),
    words: await buildWordShards(release),
    facts: buildFacts(release),
    signs: signNames(release),
  };
}

export function searchFiles(): ReturnType<typeof make> {
  files ??= make();
  return files;
}

export const json = (data: unknown): Response =>
  new Response(JSON.stringify(data), { headers: { "Content-Type": "application/json" } });

// The search files of the release being built, made once per build.
import { idManifest, idWriter } from "./id-shard";
import { getSite } from "../release/model";
import {
  buildCatalog, buildDraftChunks, buildEditedChunks, buildFacts, buildIdShards, buildNameChunks, buildSameChunks, buildWordShards,
  catalogRows, secondPeriods, signNames,
} from "./build";

let files: ReturnType<typeof make> | undefined;

async function make() {
  const { release } = await getSite();
  const rows = catalogRows(release);
  const ids = buildIdShards(rows);
  const catalog = buildCatalog(rows, ids, release.info);
  catalog.idManifest = idManifest(release.manifestSha256);
  return {
    catalog,
    writeIds: idWriter(catalog.idShards, catalog.idManifest),
    names: buildNameChunks(rows),
    ids,
    drafts: buildDraftChunks(release),
    edited: buildEditedChunks(release),
    words: await buildWordShards(release),
    facts: buildFacts(release),
    signs: signNames(release),
    same: buildSameChunks(release),
    /** The pages' data-alt: the second-spelling texts' catalogue periods as JSON, without the family undefined. */
    alt: release.alt ? JSON.stringify(secondPeriods(release)) : undefined,
  };
}

export function searchFiles(): ReturnType<typeof make> {
  files ??= make();
  return files;
}

export const json = (data: unknown): Response =>
  new Response(JSON.stringify(data), { headers: { "Content-Type": "application/json" } });

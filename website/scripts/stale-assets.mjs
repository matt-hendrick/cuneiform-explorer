// Offline inventory only. Supply every stage still serving users or needed for rollback.
import assert from "node:assert/strict";
import { pathToFileURL } from "node:url";
import { plan } from "./transfer-r2.mjs";

export async function staleAssets(previous, keep) {
  assert(previous && keep.length >= 2, "Expected OLD LIVE ROLLBACK [OTHER_RETAINED...]");
  const { origin, objects } = await plan(previous);
  const candidates = new Map(objects.filter(row =>
    row.cacheControl !== "no-store" && /^(assets|_astro)\//.test(row.key)
  ).map(row => [row.key, row]));
  for (const directory of keep) {
    const retained = await plan(directory);
    assert(origin && origin === retained.origin, "Missing or different canonical origins");
    for (const row of retained.objects) candidates.delete(row.key);
  }
  const files = [...candidates.values()].map(({key,bytes,sha256}) => ({key,bytes,sha256}));
  return {origin, bytes:files.reduce((n,row) => n + row.bytes,0), files};
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  console.log(JSON.stringify(await staleAssets(process.argv[2], process.argv.slice(3))));
}

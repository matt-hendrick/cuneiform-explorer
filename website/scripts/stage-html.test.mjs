import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { gzipSync } from "node:zlib";
import { patchResearch } from "./patch-research.mjs";
import { objectOf } from "./r2.mjs";
import { applyDifference, checkDifference, difference, plan, transfer } from "./transfer-r2.mjs";

test("compact HTML keeps decoded identity through upload, patch and rollback", async t => {
  const root = await mkdtemp(join(tmpdir(), "compact-"));
  t.after(() => rm(root, { recursive:true, force:true }));
  const full = join(root, "full"), next = join(root, "patch");
  const home = "index.html", page = "research/index.html", asset = "assets/a/data/signgrams/2/ab.bin.gz";
  const files = [
    [home, Buffer.from('<link rel="canonical" href="https://example.org/">')],
    [page, Buffer.from("clay tablet ".repeat(200))],
    [asset, gzipSync("signs")],
  ];
  const objects = [];
  for (const [file, raw] of files) {
    objects.push({ file, ...objectOf("a", file), bytes: raw.length,
      sha256: createHash("sha256").update(raw).digest("hex") });
    const path = join(full, "site", file);
    await mkdir(join(path, ".."), { recursive:true });
    await writeFile(path, file === asset ? raw : gzipSync(raw, {level:1}));
  }
  await writeFile(join(full, "manifest.json"), JSON.stringify({ id:"a", objects }));
  const store = new Map();
  store.put = ({Key, Body, ...headers}) => store.set(Key, { ...headers, Body:[Body], ETag:'"tag"' });
  const stage = await plan(full);
  assert.equal(stage.origin, "https://example.org/");
  await transfer(full, stage, store, true);
  for (const [file] of files) {
    assert.deepEqual(store.get(file).Body[0], await readFile(join(full, "site", file)));
    assert.equal(store.get(file).ContentEncoding, file === asset ? undefined : "gzip");
  }
  await transfer(full, stage, store, false);
  await patchResearch(full, next, async ({outDir}) => {
    await mkdir(join(outDir, "research"), {recursive:true});
    await writeFile(join(outDir, page), "new");
  });
  assert.deepEqual(await readFile(join(next, "site", home)), store.get(home).Body[0]);
  const change = await difference(next, full);
  assert.equal((await applyDifference(change, store)).written, 1);
  await checkDifference(change, store);
  assert.equal(store.get(page).Body[0].toString(), "new");
  const rollback = await difference(full, next);
  await applyDifference(rollback, store);
  await checkDifference(rollback, store);
  assert.deepEqual(store.get(page).Body[0], await readFile(join(full, "site", page)));
  await writeFile(join(full, "site", page), gzipSync("wrong"));
  await assert.rejects(transfer(full, stage, store, true), /Changed file/);
});

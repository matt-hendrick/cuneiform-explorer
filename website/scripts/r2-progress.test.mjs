import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { concurrency, progress } from "./r2-progress.mjs";
import { applyDifference, transfer } from "./transfer-r2.mjs";

test("bounded workers and recoverable pause, including changed remote after a checkpoint", async t => {
  assert.equal(concurrency("96"), 96);
  for (const invalid of ["0", "97", "3.5", ""]) assert.throws(() => concurrency(invalid));
  const previous = "unused";
  const events = [], oldPage = "other.html";
  const stage = { objects: ["index.html", oldPage, "last.html"].map(key => ({
    key, bytes: 1, sha256: createHash("sha256").update(key[0]).digest("hex"),
  })) };
  const data = new Map(stage.objects.map(({ key }) => [key, { Body: [Buffer.from(key[0])], ETag: key }]));
  const store = { get(key) { events.push("get " + key); return data.get(key); } };
  const dir = await mkdtemp(join(tmpdir(), "resume-"));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const time = new Date(10000);
  for (const item of data.values()) item.LastModified = time;
  store.destination = "first";
  store.limit = 1;
  store.list = async function* () {
    for (const [Key, value] of data) yield { Key, Size: value.Body[0].length, ...value };
  };
  const open = (mode = "verify", rows = stage.objects) => progress(mode, rows, store, ["id"], dir);
  store.progress = await open();
  const get = store.get;
  store.get = key => {
    if (key === oldPage) store.paused = true;
    return get(key);
  };
  await assert.rejects(transfer(previous, stage, store, false), /Paused/);
  assert.equal(store.progress.snapshot().etaSeconds, null);
  assert.equal(store.progress.snapshot().storedBytes, 2);
  store.progress.finish(false);
  store.paused = false;
  store.get = get;
  store.destination = "second";
  const other = await open();
  assert.equal(other.has(stage.objects[0]), false);
  other.finish(true);
  store.destination = "first";
  const upload = await open("upload");
  assert(!upload.has(stage.objects[0]));
  upload.finish(true);
  const otherStage = await open("verify", stage.objects.slice(0, 2));
  assert(!otherStage.has(stage.objects[0]));
  otherStage.finish(true);
  data.get(oldPage).LastModified = new Date(20000);
  store.progress = await open();
  events.length = 0;
  await transfer(previous, stage, store, false);
  assert(!events.includes("get index.html"));
  assert(events.includes("get " + oldPage));
  assert.equal(store.progress.snapshot().storedBytes, 3);
  assert.equal(store.progress.snapshot().etaSeconds, 0);
  store.progress.finish(true);
  const fresh = await open();
  assert(!fresh.has(stage.objects[0]));
  fresh.finish(true);
});

test("progress counts encoded sizes independently of logical bytes", async t => {
  const dir = await mkdtemp(join(tmpdir(), "compressed-"));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const rows = Array.from({ length: 21 }, (_, i) => ({ key: String(i), bytes: 1000 }));
  const state = await progress("verify", rows, { destination: "site" }, [], dir);
  t.after(() => state.finish(true));
  for (const row of rows.slice(0, 20)) state.mark(row, { size: 150 });
  const sample = state.snapshot();
  assert.equal(sample.bytes, 20000);
  assert.equal(sample.storedBytes, 3000);
  assert(sample.etaSeconds > 0);
});

test("apply reports checks before writes, excluding resumed and already-current files from writes", async t => {
  const directory = await mkdtemp(join(tmpdir(), "phases-"));
  t.after(() => rm(directory, { recursive: true, force: true }));
  await mkdir(join(directory, "site"));
  const body = Buffer.from("test"), time = new Date(10000);
  const rows = Array.from({ length: 24 }, (_, i) => ({
    file: String(i), key: String(i), bytes: body.length, sha256: createHash("sha256").update(body).digest("hex"),
  }));
  const retired = { ...rows[0], key: "old.html", cacheControl: "no-store" };
  const stamp = { etag: '"a"', size: body.length, modified: time.getTime() };
  const current = { Body: [body], ETag: stamp.etag, LastModified: time };
  const data = new Map([[rows[1].key, current], [retired.key, { ...current, CacheControl: "no-store" }]]);
  const seen = new Map();
  const store = {
    destination: "offline", limit: 1,
    async *list() {
      yield { Key: rows[0].key, ETag: stamp.etag, LastModified: time, Size: stamp.size };
      yield { Key: rows[1].key, ETag: stamp.etag, LastModified: time, Size: stamp.size };
    },
    get(key) {
      assert.notEqual(key, rows[0].key);
      const sample = store.progress.snapshot();
      if (sample.phase === "preflight") assert(data.has(key), "unnecessary missing-key GET");
      seen.set(sample.phase, sample);
      return data.get(key);
    },
    put({ Key, Body }) { data.set(Key, { ...current, Body: [Body] }); },
    delete({ Key }) { data.delete(Key); },
  };
  const open = () => progress("apply", rows, store, ["same"], directory);
  const first = await open();
  first.mark(rows[0], stamp);
  first.finish(false);
  store.progress = await open();
  t.after(() => store.progress.finish(true));
  for (const row of rows.slice(2)) await writeFile(join(directory, "site", row.file), body);
  const delta = { directory, changes: rows.map(row => ({ row })), removed: [retired] };
  assert.equal((await applyDifference(delta, store)).written, 22);
  const checks = seen.get("preflight"), writes = seen.get("write and verify");
  assert.deepEqual([checks.resumed, checks.files, checks.totalFiles, checks.bytes, checks.storedBytes], [1, 23, 24, 92, 4]);
  assert.deepEqual([writes.files, writes.totalFiles, writes.bytes, writes.totalBytes], [21, 22, 84, 88]);
  assert(checks.etaSeconds > 0 && writes.etaSeconds > 0);
  const last = store.progress.snapshot();
  assert.deepEqual([last.phase, last.files, last.totalFiles, last.etaSeconds], ["remove and verify", 1, 1, 0]);
});

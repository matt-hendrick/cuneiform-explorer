import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { concurrency, progress } from "./r2-progress.mjs";
import { transfer } from "./transfer-r2.mjs";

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

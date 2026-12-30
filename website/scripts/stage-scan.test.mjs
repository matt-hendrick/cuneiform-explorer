import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdtemp, mkdir, writeFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { objectOf } from "./r2.mjs";
import { plan, transfer } from "./transfer-r2.mjs";
import { linkChecker } from "./check-links.mjs";
import { stageObjects } from "./stage-objects.mjs";

test("query links into the current tablet use its in-memory line IDs", () => {
  const root = join(tmpdir(), "memory-only");
  const links = linkChecker(root, undefined, new Set(["tablets/P1/index.html"]));
  links.check(join(root, "tablets/P1/index.html"), '<p id="line-3"></p><a href="/tablets/P1/?hit=x#line-3">line</a><a href="?hit=x#line-4">missing</a>');
  assert.deepEqual(links.broken, ["/tablets/P1/: ?hit=x#line-4"]);
});

test("one stage scan preserves the manifest and checks files and fragments", async t => {
  const root = await mkdtemp(join(tmpdir(), "stage-scan-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const files = {
    "guide/index.html": '<a href="/">Home</a><h2 id="read">Read</h2>',
    "index.html": '<a href="/guide/#read">Guide</a><a href="/downloads/1/model.zip">Model</a>',
    "downloads/1/model.zip": Buffer.alloc(300000, 123),
  };
  for (const [file, body] of Object.entries(files)) {
    await mkdir(join(root, file, ".."), { recursive: true });
    await writeFile(join(root, file), body);
  }
  const expected = Object.keys(files).sort().map(file => ({
    file, key: file, bytes: Buffer.byteLength(files[file]),
    sha256: createHash("sha256").update(files[file]).digest("hex"),
    ...objectOf("v1", file),
  }));
  assert.equal(JSON.stringify(await stageObjects(root, "v1", "v1")), JSON.stringify(expected));
  await writeFile(join(root, "index.html"), '<a href="/guide/#gone">Gone</a><img src="/missing.svg">');
  await assert.rejects(stageObjects(root, "v1", "v1"), /guide\/#gone[\s\S]*missing\.svg/);
});

test("resume without overwriting or serving gzipped indexes as decoded bytes", async t => {
  const root = await mkdtemp(join(tmpdir(), "stage-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  async function stage(id, text) {
    const dir = join(root, id);
    const objects = [];
    for (const [file, body] of [["index.html", id], ["downloads/v1/SHA256SUMS", text],
      ["assets/" + id + "/data/1.bin.gz", "index"]]) {
      const path = join(dir, "site", file);
      await mkdir(join(path, ".."), { recursive: true });
      await writeFile(path, body);
      objects.push({ file, ...objectOf(id, file), bytes: body.length,
        sha256: createHash("sha256").update(body).digest("hex") });
    }
    await writeFile(join(dir, "manifest.json"), JSON.stringify({ id, objects }));
    return dir;
  }
  const previous = await stage("a", "same");
  const dir = await stage("b", "same");
  const next = await plan(dir, [previous]);
  assert.equal(next.reused, 1);
  await assert.rejects(plan(await stage("c", "changed"), [dir]), /Immutable key conflict/);
  const data = new Map();
  let interrupt = true;
  const store = {
    get: key => data.get(key),
    put({ Key, IfNoneMatch, Body, ...headers }) {
      assert.equal(IfNoneMatch, "*");
      if (data.has(Key)) throw Object.assign(Error("Already present"), { $metadata: { httpStatusCode: 412 } });
      if (interrupt && Key.endsWith(".gz")) throw Error("offline");
      data.set(Key, { ...headers, Body: [Body] });
    },
  };
  await assert.rejects(transfer(dir, next, store, false), /Missing remote/);
  assert.equal(data.size, 0);
  await assert.rejects(transfer(dir, next, store, true), /offline/);
  assert(!data.has("index.html")); // No pages until all assets are ready.
  interrupt = false;
  assert.deepEqual(await transfer(dir, next, store, true), { processed: 3, written: 2 });
  assert.deepEqual(await transfer(dir, next, store, false), { verified: 3, written: 0 });
  const index = data.get("assets/b/data/1.bin.gz");
  assert.equal(index.ContentType, "application/gzip");
  index.ContentEncoding = "gzip";
  await assert.rejects(transfer(dir, next, store, true), /headers differ/);
  delete index.ContentEncoding;
  index.Body = [Buffer.from("stale")];
  await assert.rejects(transfer(dir, next, store, true), /bytes differ/);
});

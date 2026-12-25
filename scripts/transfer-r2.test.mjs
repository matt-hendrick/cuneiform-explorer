import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdtemp, mkdir, writeFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { objectOf } from "./r2.mjs";
import { plan, transfer } from "./transfer-r2.mjs";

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
      assert(!data.has(Key));
      if (interrupt && Key.endsWith(".gz")) throw Error("offline");
      data.set(Key, { ...headers, Body: [Body] });
    },
  };
  await assert.rejects(transfer(dir, next, store, false), /Missing remote/);
  assert.equal(data.size, 0);
  await assert.rejects(transfer(dir, next, store, true), /offline/);
  interrupt = false;
  assert.deepEqual(await transfer(dir, next, store, true), { verified: 3, written: 1 });
  assert.deepEqual(await transfer(dir, next, store, false), { verified: 3, written: 0 });
  const index = data.get("assets/b/data/1.bin.gz");
  assert.equal(index.ContentType, "application/gzip");
  index.ContentEncoding = "gzip";
  await assert.rejects(transfer(dir, next, store, true), /headers differ/);
  delete index.ContentEncoding;
  index.Body = [Buffer.from("stale")];
  await assert.rejects(transfer(dir, next, store, true), /bytes differ/);
});

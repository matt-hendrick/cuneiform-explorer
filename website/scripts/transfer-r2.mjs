// Operate on trusted, read-only stage:r2 directories. Plan and diff are offline.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { assetPrefix, objectOf } from "./r2.mjs";

const digest = bytes => createHash("sha256").update(bytes).digest("hex");

// Older stages use the page ID for all three namespaces.
async function manifest(dir) {
  const { id, objects, patch, assets = id, downloads = id } =
    JSON.parse(await readFile(join(dir, "manifest.json"), "utf8"));
  for (const version of [id, assets, downloads]) {
    assert(typeof version === "string", "Missing stage ID");
    assetPrefix(version);
  }
  return { id, objects, patch, assets, downloads };
}

export async function plan(directory, retained = []) {
  const known = new Map();
  const builds = new Set();
  for (const [index, dir] of [...retained, directory].entries()) {
    const { id, objects, patch, assets, downloads } = await manifest(dir);
    assert(id && !builds.has(id), "Missing or reused build ID");
    builds.add(id);
    const seen = new Set();
    let reused = 0;
    for (const row of objects) {
      const { file, key, bytes, sha256 } = row;
      assert(!/[\\:]/.test(file) && file.split("/").every(s => s && s !== "." && s !== ".."), file);
      assert(Number.isSafeInteger(bytes) && bytes >= 0 && /^[0-9a-f]{64}$/.test(sha256), file);
      const expected = objectOf(id, file, assets);
      for (const field of Object.keys(expected)) assert.equal(row[field], expected[field], file);
      assert(!seen.has(key), "Duplicate key " + key);
      seen.add(key);
      const old = known.get(key);
      if (old) {
        for (const field of ["sha256", "bytes", "contentType", "cacheControl"]) {
          assert.equal(row[field], old[field], "Immutable key conflict " + key);
        }
        reused++;
      }
      known.set(key, row);
    }
    assert(seen.has("pages/" + id + "/index.html"), "Missing home page");
    if (index === retained.length) {
      const home = await readFile(join(directory, "site", "index.html"), "utf8");
      const origin = home.match(/<link rel="canonical" href="([^"]+)"/)?.[1];
      return { id, assets, downloads, origin, objects, reused, patch: patch || false };
    }
  }
}

async function localBytes(directory, row) {
  const bytes = await readFile(join(directory, "site", row.file));
  assert(bytes.length === row.bytes && digest(bytes) === row.sha256, "Changed file " + row.file);
  return bytes;
}

async function remoteFingerprint(store, row) {
  const result = await store.get(row.key);
  if (!result) return null;
  const hash = createHash("sha256");
  let count = 0;
  for await (const chunk of result.Body) {
    count += chunk.length;
    hash.update(chunk);
  }
  assert(result.ContentType === row.contentType && result.CacheControl === row.cacheControl &&
    !result.ContentEncoding, "Remote headers differ " + row.key);
  return { bytes: count, sha256: hash.digest("hex"), etag: result.ETag };
}

const same = (a, b) => a.bytes === b.bytes && a.sha256 === b.sha256;

async function checkRemote(store, row) {
  const remote = await remoteFingerprint(store, row);
  if (!remote) return false;
  assert(same(remote, row), "Remote bytes differ " + row.key);
  return true;
}

async function batch(items, visit) {
  let cursor = 0, failure;
  async function worker() {
    while (!failure && cursor < items.length) {
      try {
        await visit(items[cursor++]);
      } catch (error) {
        failure ??= error;
      }
    }
  }
  await Promise.all(Array.from({ length: 8 }, worker));
  if (failure) throw failure;
}

async function write(directory, row, store, condition) {
  const bytes = await localBytes(directory, row);
  await store.put({ Key: row.key, Body: bytes, ContentType: row.contentType,
    CacheControl: row.cacheControl, ...condition });
  assert(await checkRemote(store, row), "Upload missing " + row.key);
}

export async function transfer(directory, stage, store, upload) {
  let written = 0, verified = 0;
  await batch(stage.objects, async row => {
    if (!await checkRemote(store, row)) {
      assert(upload, "Missing remote key " + row.key);
      await write(directory, row, store, { IfNoneMatch: "*" });
      written++;
    }
    if (++verified % 10000 === 0) console.log({ verified, written });
  });
  return { verified, written };
}

export const guidePage = file => file === "index.html" || file.startsWith("guide/");

function checkScope(before, after, changes, remaining) {
  if (!before.patch && !after.patch) return;
  assert.equal(before.assets, after.assets, "Sparse update changed asset ID");
  assert.equal(before.downloads, after.downloads, "Sparse update changed download ID");
  const scopes = new Set([before.patch, after.patch]);
  const pages = changes.filter(c => c.old).map(c => c.row.file);
  // Either direction may be a rollback. Never reverse a different edit in the same step.
  const research = scopes.has(true) && pages.every(file => file.startsWith("research/"));
  const guide = scopes.has("guide") && pages.every(guidePage);
  assert(research || guide, "Changed pages outside scoped patch or mixed patches");
  const added = changes.filter(c => !c.old).map(c => c.row);
  for (const row of [...added, ...remaining.values()]) {
    assert(row.file.startsWith("_astro/"), "Sparse update changed release data " + row.file);
  }
}

// Same routing slot. Keep the page set identical so swapping the arguments permits rollback.
export async function difference(directory, previous) {
  assert(resolve(directory) !== resolve(previous), "Expected two different stage directories");
  const before = await plan(previous);
  const after = await plan(directory);
  const { id, origin, objects } = after;
  assert.equal(id, before.id, "Different page slots");
  assert(origin && origin === before.origin, "Missing or different canonical origins");
  const remaining = new Map(before.objects.map(row => [row.key, row]));
  const changes = [];
  for (const row of objects) {
    const old = remaining.get(row.key);
    remaining.delete(row.key);
    if (old && same(old, row)) continue;
    if (row.cacheControl === "no-store") {
      assert(old, "Added page requires a fresh slot " + row.key);
    } else {
      assert(!old, "Immutable key conflict " + row.key);
    }
    changes.push({ row, old });
  }
  for (const row of remaining.values()) {
    assert(row.cacheControl !== "no-store", "Removed page requires a fresh slot " + row.key);
  }
  checkScope(before, after, changes, remaining);
  return { id, origin, directory, previous, changes, retained: remaining.size };
}

// Check both directions offline, including the pages needed for rollback.
async function checkPair(delta, { row, old }) {
  await localBytes(delta.directory, row);
  if (old) await localBytes(delta.previous, old);
}

export async function applyDifference(delta, store) {
  const assets = [], pages = [];
  // Read every candidate before writing anything. Already-current objects allow
  // resuming or reversing a partially completed update without a separate journal.
  await batch(delta.changes, async ({ row, old }) => {
    await checkPair(delta, { row, old });
    const remote = await remoteFingerprint(store, row);
    if (remote && same(remote, row)) return;
    if (!old) {
      assert(!remote, "Immutable key conflict " + row.key);
      assets.push(row);
      return;
    }
    assert(remote && same(remote, old), "Expected previous page " + row.key);
    assert(/^"[^"\s]+"$/.test(remote.etag), "Missing strong ETag " + row.key);
    pages.push({ row, etag: remote.etag });
  });
  await batch(assets, row => write(delta.directory, row, store, { IfNoneMatch: "*" }));
  await batch(pages, ({ row, etag }) => write(delta.directory, row, store, { IfMatch: etag }));
  return { verified: delta.changes.length, written: assets.length + pages.length };
}

async function bucket() {
  const { R2_ACCOUNT_ID: account, R2_BUCKET: Bucket, R2_ACCESS_KEY_ID: accessKeyId,
    R2_SECRET_ACCESS_KEY: secretAccessKey } = process.env;
  assert(/^[a-f0-9]{32}$/.test(account) && Bucket && accessKeyId && secretAccessKey, "Missing R2 settings");
  const { S3Client, GetObjectCommand, PutObjectCommand } = await import("@aws-sdk/client-s3");
  const client = new S3Client({ region: "auto", forcePathStyle: true, maxAttempts: 4,
    endpoint: "https://" + account + ".r2.cloudflarestorage.com",
    credentials: { accessKeyId, secretAccessKey }, requestChecksumCalculation: "WHEN_REQUIRED" });
  return {
    async get(Key) {
      try {
        return await client.send(new GetObjectCommand({ Bucket, Key }));
      } catch (e) {
        if (e.name === "NoSuchKey" && e.$metadata?.httpStatusCode === 404) return null;
        throw e;
      }
    },
    put: input => client.send(new PutObjectCommand({ ...input, Bucket })),
  };
}

async function main([mode, directory, ...retained]) {
  const patch = ["diff", "apply", "check-diff"].includes(mode);
  assert(directory && (patch ? retained.length === 1 : ["plan", "verify", "upload"].includes(mode)),
    "Usage: node scripts/transfer-r2.mjs plan|verify|upload STAGE [RETAINED ...] or diff|apply|check-diff NEXT PREVIOUS");
  const stage = patch ? await difference(directory, retained[0]) : await plan(directory, retained);
  if (mode === "diff") await batch(stage.changes, change => checkPair(stage, change));
  assert(mode !== "upload" || !stage.patch, "Sparse stages require apply NEXT PREVIOUS");
  const objects = patch ? stage.changes.map(c => c.row) : stage.objects;
  console.log({ id: stage.id, origin: stage.origin, keys: objects.length,
    ...(patch ? { pages: stage.changes.filter(c => c.old).length, retained: stage.retained } : { shared: stage.reused }),
    bytes: objects.reduce((n, item) => n + item.bytes, 0) });
  if (mode === "plan" || mode === "diff") return;
  assert(stage.origin && new URL(stage.origin).protocol === "https:" &&
    stage.origin === process.env.SITE_URL?.replace(/\/$/, "") + "/", "Expected public HTTPS origin");
  const store = await bucket();
  console.log(mode === "apply" ? await applyDifference(stage, store) :
    await transfer(directory, { objects }, store, mode === "upload"));
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) await main(process.argv.slice(2));

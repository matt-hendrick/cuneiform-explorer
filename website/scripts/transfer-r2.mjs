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
  for (const [index, dir] of [...retained, directory].entries()) {
    const { id, objects, patch, assets, downloads } = await manifest(dir);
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
      if (row.cacheControl === "no-store") continue;
      const old = known.get(key);
      if (old) {
        for (const field of ["sha256", "bytes", "contentType", "cacheControl"]) {
          assert.equal(row[field], old[field], "Immutable key conflict " + key);
        }
        reused++;
      }
      known.set(key, row);
    }
    assert(seen.has("index.html"), "Missing home page");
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
  const visit = async row => {
    if (!await checkRemote(store, row)) {
      assert(upload, "Missing remote key " + row.key);
      await write(directory, row, store, { IfNoneMatch: "*" });
      written++;
    }
    if (++verified % 10000 === 0) console.log({ verified, written });
  };
  if (upload) {
    await batch(stage.objects.filter(row => !mutable(row)), visit);
    await batch(stage.objects.filter(mutable), visit);
  } else await batch(stage.objects, visit);
  return { verified, written };
}

const mutable = row => row.cacheControl === "no-store";
export const guidePage = file => file === "index.html" || file.startsWith("guide/");

function checkScope(before, after, changes, remaining) {
  if (!after.patch) return;
  assert.equal(before.assets, after.assets, "Sparse update changed asset ID");
  assert.equal(before.downloads, after.downloads, "Sparse update changed download ID");
  const scopes = new Set([before.patch, after.patch]);
  const pages = changes.filter(c => c.old).map(c => c.row.file);
  // A sparse target can only change one section. Full stages may supersede patches.
  const research = scopes.has(true) && pages.every(file => file.startsWith("research/"));
  const guide = scopes.has("guide") && pages.every(guidePage);
  assert(research || guide, "Changed pages outside scoped patch or mixed patches");
  const added = changes.filter(c => !c.old).map(c => c.row);
  for (const row of [...added, ...remaining.values()]) {
    assert(row.file.startsWith("_astro/"), "Sparse update changed release data " + row.file);
  }
}

// A sparse stage carries these files plus a complete manifest. To restore it
// over a later full release, verify its inherited rows against the original.
const carried = file => guidePage(file) || file.startsWith("research/") || file.startsWith("_astro/");

async function checkBase(base, target) {
  const original = await plan(base);
  assert(target.patch && !original.patch && original.origin === target.origin &&
    original.assets === target.assets && original.downloads === target.downloads, "Expected the original full stage");
  const remaining = new Map(original.objects.map(row => [row.key, row]));
  for (const row of target.objects) {
    const old = remaining.get(row.key);
    remaining.delete(row.key);
    if (old && same(old, row)) continue;
    assert(old ? mutable(row) && carried(row.file) : row.file.startsWith("_astro/"),
      "Patch does not inherit original stage " + row.key);
  }
  assert.equal(remaining.size, 0, "Patch dropped original stage files");
}

export async function difference(directory, previous, base) {
  assert(resolve(directory) !== resolve(previous), "Expected two different stage directories");
  const before = await plan(previous);
  const after = await plan(directory);
  const { id, origin, objects } = after;
  assert(origin && origin === before.origin, "Missing or different canonical origins");
  const remaining = new Map(before.objects.map(row => [row.key, row]));
  const changes = [];
  for (const row of objects) {
    const old = remaining.get(row.key);
    remaining.delete(row.key);
    if (old && same(old, row)) continue;
    assert(!old || mutable(row), "Immutable key conflict " + row.key);
    changes.push({ row, old });
  }
  if (base) await checkBase(base, after);
  else checkScope(before, after, changes, remaining);
  const removed = [...remaining.values()].filter(mutable);
  return { id, origin, directory, previous, base, sparsePrevious: before.patch, changes, removed,
    retained: remaining.size - removed.length };
}

const source = (delta, row) => delta.base && !carried(row.file) ? delta.base : delta.directory;

async function checkPrevious(delta, row) {
  if (!delta.sparsePrevious || carried(row.file)) await localBytes(delta.previous, row);
}

async function checkPair(delta, { row, old }) {
  await localBytes(source(delta, row), row);
  if (old) await checkPrevious(delta, old);
}

function previousTag(row, remote) {
  assert(remote && same(remote, row), "Expected previous page " + row.key);
  assert(/^"[^"\s]+"$/.test(remote.etag), "Missing strong ETag " + row.key);
  return remote.etag;
}

async function absent(store, row) {
  assert(!await remoteFingerprint(store, row), "Obsolete page still present " + row.key);
}

export async function applyDifference(delta, store) {
  const assets = [], additions = [], updates = [], obsolete = [];
  // Read every candidate before writing anything. Already-current objects allow
  // resuming or reversing a partially completed update without a separate journal.
  await batch(delta.changes, async change => {
    await checkPair(delta, change);
    const { row, old } = change;
    const remote = await remoteFingerprint(store, row);
    if (remote && same(remote, row)) return;
    if (old) {
      updates.push({ row, etag: previousTag(old, remote) });
    } else {
      assert(!remote, (mutable(row) ? "Unexpected page " : "Immutable key conflict ") + row.key);
      (mutable(row) ? additions : assets).push(row);
    }
  });
  await batch(delta.removed, async row => {
    assert(mutable(row), "Cannot remove an immutable key");
    await checkPrevious(delta, row);
    const remote = await remoteFingerprint(store, row);
    if (remote) obsolete.push({ row, etag: previousTag(row, remote) });
  });
  const add = row => write(source(delta, row), row, store, { IfNoneMatch: "*" });
  await batch(assets, add);
  await batch(additions, add);
  await batch(updates, ({ row, etag }) => write(source(delta, row), row, store, { IfMatch: etag }));
  // Only retire old routes after successful readback. Recheck the old bytes,
  // headers and tag immediately before a single conditional delete.
  await batch(obsolete, async ({ row, etag }) => {
    assert.equal(previousTag(row, await remoteFingerprint(store, row)), etag, "Page changed " + row.key);
    await store.delete({ Key: row.key, IfMatch: etag });
    await absent(store, row);
  });
  return { verified: delta.changes.length + delta.removed.length,
    written: assets.length + additions.length + updates.length, removed: obsolete.length };
}

export async function checkDifference(delta, store) {
  await transfer(delta.directory, { objects: delta.changes.map(c => c.row) }, store, false);
  await batch(delta.removed, row => absent(store, row));
  return { verified: delta.changes.length + delta.removed.length };
}

async function bucket() {
  const { R2_ACCOUNT_ID: account, R2_BUCKET: Bucket, R2_ACCESS_KEY_ID: accessKeyId,
    R2_SECRET_ACCESS_KEY: secretAccessKey } = process.env;
  assert(/^[a-f0-9]{32}$/.test(account) && Bucket && accessKeyId && secretAccessKey, "Missing R2 settings");
  const { S3Client, GetObjectCommand, PutObjectCommand, DeleteObjectCommand } = await import("@aws-sdk/client-s3");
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
    delete: input => client.send(new DeleteObjectCommand({ ...input, Bucket })),
  };
}

function argumentsFor([mode, directory, ...retained]) {
  const patch = ["diff", "apply", "check-diff"].includes(mode);
  assert(directory && (patch ? retained.length === 1 || (retained.length === 3 && retained[1] === "--base" && retained[2]) : ["plan", "verify", "upload"].includes(mode)),
    "Usage: node scripts/transfer-r2.mjs plan|verify|upload STAGE [RETAINED ...] or diff|apply|check-diff NEXT PREVIOUS [--base ORIGINAL_FULL]");
  return { mode, directory, retained, patch };
}

async function main(args) {
  const { mode, directory, retained, patch } = argumentsFor(args);
  const stage = patch ? await difference(directory, retained[0], retained[2]) : await plan(directory, retained);
  if (mode === "diff") {
    await batch(stage.changes, change => checkPair(stage, change));
    await batch(stage.removed, row => checkPrevious(stage, row));
  }
  assert(mode !== "upload" || !stage.patch, "Sparse stages require apply NEXT PREVIOUS");
  const objects = patch ? stage.changes.map(c => c.row) : stage.objects;
  console.log({ id: stage.id, origin: stage.origin, keys: objects.length,
    ...(patch ? { changedPages: stage.changes.filter(c => c.old).length,
      addedPages: stage.changes.filter(c => !c.old && mutable(c.row)).length,
      removedPages: stage.removed.length, retained: stage.retained } : { shared: stage.reused }),
    bytes: objects.reduce((n, item) => n + item.bytes, 0) });
  if (mode === "plan" || mode === "diff") return;
  assert(stage.origin && new URL(stage.origin).protocol === "https:" &&
    stage.origin === process.env.SITE_URL?.replace(/\/$/, "") + "/", "Expected public HTTPS origin");
  const store = await bucket();
  if (mode === "apply") console.log(await applyDifference(stage, store));
  else if (mode === "check-diff") console.log(await checkDifference(stage, store));
  else console.log(await transfer(directory, stage, store, mode === "upload"));
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) await main(process.argv.slice(2));

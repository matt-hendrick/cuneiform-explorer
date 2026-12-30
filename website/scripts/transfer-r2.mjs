// Operate on trusted, read-only stage:r2 directories. Plan and diff are offline.
import { decodeHtml, isGzip } from "./stage-html.mjs";
import { gzipSync, gunzipSync } from "node:zlib";
import { concurrency, progress } from "./r2-progress.mjs";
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
      const home = decodeHtml(await readFile(join(directory, "site", "index.html"))).toString("utf8");
      const origin = home.match(/<link rel="canonical" href="([^"]+)"/)?.[1];
      return { id, assets, downloads, origin, objects, reused, patch: patch || false };
    }
  }
}

async function localBytes(directory, row) {
  const stored = await readFile(join(directory, "site", row.file));
  const bytes = page(row) ? decodeHtml(stored) : stored;
  assert(bytes.length === row.bytes && digest(bytes) === row.sha256, "Changed file " + row.file);
  return stored;
}

// The manifest hashes the decoded site files. Downloads and index archives
// are byte-exact. Only HTML pages can use transport compression.
const page = row => row.key.endsWith(".html") && row.cacheControl === "no-store";
async function remoteFingerprint(store, row) {
  const result = await store.get(row.key);
  if (!result) return null;
  const hash = createHash("sha256");
  let size = 0, count = 0;
  const compressed = result.ContentEncoding === "gzip" && page(row);
  const chunks = [];
  for await (const chunk of result.Body) {
    size += chunk.length;
    if (compressed) chunks.push(chunk);
    else hash.update(chunk);
  }
  assert(result.ContentType === row.contentType && result.CacheControl === row.cacheControl &&
    (!result.ContentEncoding || compressed), "Remote headers differ " + row.key);
  if (compressed) {
    const decoded = gunzipSync(Buffer.concat(chunks));
    hash.update(decoded);
    count = decoded.length;
  } else count = size;
  return { bytes: count, sha256: hash.digest("hex"), etag: result.ETag, size, modified: result.LastModified?.getTime() };
}

const same = (a, b) => a.bytes === b.bytes && a.sha256 === b.sha256;

async function checkRemote(store, row) {
  const remote = await remoteFingerprint(store, row);
  if (!remote) return false;
  assert(same(remote, row), "Remote bytes differ " + row.key);
  store.progress?.mark(row, remote);
  return true;
}

async function batch(items, visit, store) {
  let failure;
  const limit = store?.limit ?? 8;
  async function run(rows, width) {
    let cursor = 0;
    async function worker() {
      while (!failure && !store?.paused && cursor < rows.length) {
        try {
          await visit(rows[cursor++]);
        } catch (error) {
          failure ??= error;
        }
      }
    }
    await Promise.all(Array.from({ length: Math.min(rows.length, width) }, worker));
  }
  const large = item => (item.row?.bytes ?? item.bytes) >= 2 * 1024 * 1024;
  await run(items.filter(item => !large(item)), limit);
  await run(items.filter(large), 1);
  if (failure) throw failure;
  if (store?.paused) throw Error("Paused. Repeat the same command to resume.");
}

async function put(directory, row, store, condition) {
  const bytes = await localBytes(directory, row);
  const compressed = page(row) && isGzip(bytes);
  const gzip = compressed || (page(row) && bytes.length >= 512);
  const Body = gzip && !compressed ? gzipSync(bytes) : bytes;
  const response = await store.put({ Key: row.key, Body, ContentType: row.contentType,
    ...(gzip ? { ContentEncoding: "gzip" } : {}), CacheControl: row.cacheControl, ...condition });
  return { etag: response?.ETag, size: Body.length };
}

async function write(directory, row, store, condition) {
  await put(directory, row, store, condition);
  assert(await checkRemote(store, row), "Upload missing " + row.key);
}

export async function transfer(directory, stage, store, upload) {
  let written = 0;
  const visit = async row => {
    if (store.progress?.has(row)) return;
    if (!upload) {
      assert(await checkRemote(store, row), "Missing remote key " + row.key);
      return;
    }
    if (store.progress?.existing.has(row.key) && await checkRemote(store, row)) return;
    try {
      const stamp = await put(directory, row, store, { IfNoneMatch: "*" });
      store.progress?.mark(row, stamp);
      written++;
    } catch (e) {
      if (e.$metadata?.httpStatusCode !== 412 || !await checkRemote(store, row)) throw e;
    }
  };
  if (upload) {
    await batch(stage.objects.filter(row => !mutable(row)), visit, store);
    await batch(stage.objects.filter(mutable), visit, store);
  } else await batch(stage.objects, visit, store);
  return upload ? { processed: stage.objects.length, written } : { verified: stage.objects.length, written };
}

const mutable = row => row.cacheControl === "no-store";
export const guidePage = file => file === "index.html" || file.startsWith("guide/");

// A single existing page needs just its own route and the generated JS and CSS.
export const pageFile = name => name === "index" ? "index.html" : name + "/index.html";
export const singlePage = file => file === "index.html" || /^[a-z0-9-]+\/index\.html$/.test(file);

function checkScope(before, after, changes, remaining) {
  if (!after.patch) return;
  assert.equal(before.assets, after.assets, "Sparse update changed asset ID");
  assert.equal(before.downloads, after.downloads, "Sparse update changed download ID");
  if (after.patch === "pages") {
    for (const row of [...changes.map(c => c.row), ...remaining.values()]) {
      assert(mutable(row) || row.file.startsWith("_astro/"), "Page build changed release data " + row.file);
    }
    return;
  }
  const scopes = new Set([before.patch, after.patch]);
  const pages = changes.filter(c => c.old).map(c => c.row.file);
  // A sparse target can only change one section. Full stages may supersede patches.
  const research = scopes.has(true) && pages.every(file => file.startsWith("research/"));
  const guide = scopes.has("guide") && pages.every(guidePage);
  const single = [...scopes].some(s => typeof s === "string" && s.startsWith("page:") &&
    pages.every(file => singlePage(file) && file === pageFile(s.slice(5))));
  assert(single || research || guide, "Changed pages outside scoped patch or mixed patches");
  const added = changes.filter(c => !c.old).map(c => c.row);
  for (const row of [...added, ...remaining.values()]) {
    assert(row.file.startsWith("_astro/"), "Sparse update changed release data " + row.file);
  }
}

// A sparse stage carries these files plus a complete manifest. To restore it
// over a later full release, verify its inherited rows against the original.
const carried = file => singlePage(file) || guidePage(file) || file.startsWith("research/") || file.startsWith("_astro/");

function suppliedByPatch(target, row, old) {
  const supplied = target.patch === "pages" || (old && carried(row.file));
  return (mutable(row) && supplied) || (!old && row.file.startsWith("_astro/"));
}

async function checkBase(base, target) {
  const original = await plan(base);
  assert(target.patch && !original.patch && original.origin === target.origin &&
    original.assets === target.assets && original.downloads === target.downloads, "Expected the original full stage");
  const remaining = new Map(original.objects.map(row => [row.key, row]));
  for (const row of target.objects) {
    const old = remaining.get(row.key);
    remaining.delete(row.key);
    if (old && same(old, row)) continue;
    assert(suppliedByPatch(target, row, old),
      "Patch does not inherit original stage " + row.key);
  }
  for (const row of remaining.values()) {
    assert(target.patch === "pages" && (mutable(row) || row.file.startsWith("_astro/")), "Patch dropped original stage files");
  }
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
  return { id, origin, directory, base, pages: after.patch === "pages", changes, removed,
    retained: remaining.size - removed.length };
}

const source = (delta, row) => delta.base && !delta.pages && !carried(row.file) ? delta.base : delta.directory;

function previousTag(row, remote) {
  assert(remote && same(remote, row), "Expected previous page " + row.key);
  assert(/^"[^"\s]+"$/.test(remote.etag), "Missing strong ETag " + row.key);
  return remote.etag;
}

async function absent(store, row) {
  assert(!await remoteFingerprint(store, row), "Obsolete page still present " + row.key);
}

function listedAbsent(progress, key) {
  return progress?.listed && !progress.existing.has(key);
}

export async function applyDifference(delta, store) {
  const assets = [], additions = [], updates = [], obsolete = [];
  store.progress?.startPhase("preflight", delta.changes, delta.removed);
  // Compare the remote copy with the two manifests. Resuming a completed
  // write needs neither the old payload nor another read of the new one.
  await batch(delta.changes, async change => {
    if (store.progress?.has(change.row)) return;
    const { row, old } = change;
    // A newly listed absence needs no separate GET. The write still requires If-None-Match.
    const absentInList = !old && listedAbsent(store.progress, row.key);
    const remote = absentInList ? null : await remoteFingerprint(store, row);
    if (remote && same(remote, row)) { store.progress?.mark(row, remote); return; }
    // Reject damaged pages before publishing any part of the update. Immutable
    // assets are checked once by put() and must all succeed before pages switch.
    if (mutable(row)) await localBytes(source(delta, row), row);
    if (old) {
      updates.push({ row, etag: previousTag(old, remote) });
    } else {
      assert(!remote, (mutable(row) ? "Unexpected page " : "Immutable key conflict ") + row.key);
      (mutable(row) ? additions : assets).push(row);
    }
    store.progress?.advance(row, remote);
  }, store);
  await batch(delta.removed, async row => {
    assert(mutable(row), "Cannot remove an immutable key");
    const remote = await remoteFingerprint(store, row);
    if (remote) obsolete.push({ row, etag: previousTag(row, remote) });
    store.progress?.advance(row, remote);
  }, store);
  store.progress?.startPhase("write and verify", assets, additions, updates);
  const add = row => write(source(delta, row), row, store, { IfNoneMatch: "*" });
  await batch(assets, add, store);
  await batch(additions, add, store);
  await batch(updates, ({ row, etag }) => write(source(delta, row), row, store, { IfMatch: etag }), store);
  // Only retire old routes after successful readback. Recheck the old bytes,
  // headers and tag immediately before a single conditional delete.
  if (obsolete.length) store.progress?.startPhase("remove and verify", obsolete);
  await batch(obsolete, async ({ row, etag }) => {
    const remote = await remoteFingerprint(store, row);
    assert.equal(previousTag(row, remote), etag, "Page changed " + row.key);
    await store.delete({ Key: row.key, IfMatch: etag });
    await absent(store, row);
    store.progress?.advance(row, remote);
  }, store);
  return { verified: delta.changes.length + delta.removed.length,
    written: assets.length + additions.length + updates.length, removed: obsolete.length };
}

export async function checkDifference(delta, store) {
  await transfer(delta.directory, { objects: delta.changes.map(c => c.row) }, store, false);
  await batch(delta.removed, row => absent(store, row), store);
  return { verified: delta.changes.length + delta.removed.length };
}

async function bucket(mode) {
  const { R2_ACCOUNT_ID: account, R2_BUCKET: Bucket, R2_ACCESS_KEY_ID: accessKeyId,
    R2_SECRET_ACCESS_KEY: secretAccessKey } = process.env;
  assert(/^[a-f0-9]{32}$/.test(account) && Bucket && accessKeyId && secretAccessKey, "Missing R2 settings");
  const limit = concurrency(process.env.R2_CONCURRENCY ?? (mode === "upload" ? "96" : "64"));
  const { S3Client, ListObjectsV2Command, GetObjectCommand, PutObjectCommand, DeleteObjectCommand } = await import("@aws-sdk/client-s3");
  const client = new S3Client({ region: "auto", forcePathStyle: true, maxAttempts: 4,
    requestHandler: { httpsAgent: { maxSockets: limit } },
    endpoint: "https://" + account + ".r2.cloudflarestorage.com",
    credentials: { accessKeyId, secretAccessKey }, requestChecksumCalculation: "WHEN_REQUIRED" });
  let retries = 0;
  async function send(command) {
    const result = await client.send(command);
    retries += result.$metadata.attempts - 1;
    return result;
  }
  return {
    limit, destination: [account, Bucket],
    get retries() { return retries; },
    async *list() {
      let token;
      do {
        const page = await send(new ListObjectsV2Command({ Bucket, ContinuationToken: token }));
        yield* page.Contents ?? [];
        token = page.NextContinuationToken;
      } while (token && !this.paused);
    },
    async get(Key) {
      try {
        return await send(new GetObjectCommand({ Bucket, Key }));
      } catch (e) {
        if (e.name === "NoSuchKey" && e.$metadata?.httpStatusCode === 404) return null;
        throw e;
      }
    },
    put: input => send(new PutObjectCommand({ ...input, Bucket })),
    delete: input => send(new DeleteObjectCommand({ ...input, Bucket })),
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
  const store = await bucket(mode);
  const pause = () => { store.paused = true; console.log("Pausing after active requests finish"); };
  process.once("SIGINT", pause);
  const identity = [stage.origin, stage.id, stage.removed, stage.changes?.map(c => c.old)];
  // For bulk additions a listing replaces thousands of individual probes for missing keys.
  const listNew = mode === "apply" && stage.changes.filter(c => !c.old).length >= 1000;
  const state = store.progress = await progress(mode, objects, store, identity, undefined, listNew);
  const checkpoint = setInterval(() => {
    try { state.save(); }
    catch (error) { console.error(error.message); pause(); }
  }, 15000);
  let success = false;
  try {
    if (mode === "apply") console.log(await applyDifference(stage, store));
    else if (mode === "check-diff") console.log(await checkDifference(stage, store));
    else console.log(await transfer(directory, stage, store, mode === "upload"));
    success = true;
  } finally {
    clearInterval(checkpoint);
    process.off("SIGINT", pause);
    state.finish(success);
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) await main(process.argv.slice(2));

// Operate on trusted, read-only stage:r2 directories. No credentials needed for plan.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { assetPrefix, objectOf } from "./r2.mjs";

const digest = bytes => createHash("sha256").update(bytes).digest("hex");

export async function plan(directory, retained = []) {
  const known = new Map();
  const builds = new Set();
  for (const [index, dir] of [...retained, directory].entries()) {
    const { id, objects } = JSON.parse(await readFile(join(dir, "manifest.json"), "utf8"));
    assert(id && !builds.has(id), "Missing or reused build ID");
    assetPrefix(id);
    builds.add(id);
    const seen = new Set();
    let reused = 0;
    for (const row of objects) {
      const { file, key, bytes, sha256 } = row;
      assert(!/[\\:]/.test(file) && file.split("/").every(s => s && s !== "." && s !== ".."), file);
      assert(Number.isSafeInteger(bytes) && bytes >= 0 && /^[0-9a-f]{64}$/.test(sha256), file);
      const expected = objectOf(id, file);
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
      return { id, origin, objects, reused };
    }
  }
}

async function localBytes(directory, row) {
  const bytes = await readFile(join(directory, "site", row.file));
  assert(bytes.length === row.bytes && digest(bytes) === row.sha256, "Changed file " + row.file);
  return bytes;
}

async function checkRemote(store, row) {
  const result = await store.get(row.key);
  if (!result) return false;
  const hash = createHash("sha256");
  let count = 0;
  for await (const chunk of result.Body) {
    count += chunk.length;
    hash.update(chunk);
  }
  assert(count === row.bytes && hash.digest("hex") === row.sha256, "Remote bytes differ " + row.key);
  assert(result.ContentType === row.contentType && result.CacheControl === row.cacheControl &&
    !result.ContentEncoding, "Remote headers differ " + row.key);
  return true;
}

export async function transfer(directory, stage, store, upload) {
  let cursor = 0, written = 0, verified = 0, failure;
  async function worker() {
    while (!failure && cursor < stage.objects.length) {
      const row = stage.objects[cursor++];
      try {
        if (!await checkRemote(store, row)) {
          assert(upload, "Missing remote key " + row.key);
          const bytes = await localBytes(directory, row);
          await store.put({ Key: row.key, Body: bytes, ContentType: row.contentType,
            CacheControl: row.cacheControl, IfNoneMatch: "*" });
          written++;
          assert(await checkRemote(store, row), "Upload missing " + row.key);
        }
        if (++verified % 10000 === 0) console.log({ verified, written });
      } catch (error) {
        failure ??= error;
      }
    }
  }
  await Promise.all(Array.from({ length: 8 }, worker));
  if (failure) throw failure;
  return { verified, written };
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
  assert(["plan", "verify", "upload"].includes(mode) && directory,
    "Usage: node scripts/transfer-r2.mjs plan|verify|upload STAGE [RETAINED ...]");
  const stage = await plan(directory, retained);
  console.log({ id: stage.id, origin: stage.origin, keys: stage.objects.length, shared: stage.reused,
    bytes: stage.objects.reduce((n, item) => n + item.bytes, 0) });
  if (mode === "plan") return;
  assert(stage.origin && new URL(stage.origin).protocol === "https:" &&
    stage.origin === process.env.SITE_URL?.replace(/\/$/, "") + "/", "Expected public HTTPS origin");
  console.log(await transfer(directory, stage, await bucket(), mode === "upload"));
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) await main(process.argv.slice(2));

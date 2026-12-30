import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";

export function concurrency(value = "64") {
  assert(/^(?:[1-9]|[1-8][0-9]|9[0-6])$/.test(value), "R2_CONCURRENCY must be 1 to 96");
  return Number(value);
}

function unchanged(mode, stamp, item) {
  return stamp?.etag && stamp.etag === item.ETag && stamp.size === item.Size &&
    (mode === "upload" || (stamp.modified && stamp.modified === item.LastModified?.getTime()));
}

// Only resume completed work against the same inputs and destination. Object listings
// revalidate the saved stamps without issuing a separate request per completed file.
export async function progress(mode, rows, store, identity, folder = join(homedir(), ".cuneiform-r2")) {
  const hash = createHash("sha256").update(JSON.stringify([1, mode, store.destination, identity]));
  for (const row of rows) hash.update(JSON.stringify(row));
  const path = join(folder, hash.digest("hex") + ".json");
  const saved = existsSync(path) ? JSON.parse(readFileSync(path, "utf8")) : [];
  const stamps = new Map(), indices = new Map(rows.map((r, i) => [r.key, i]));
  const total = rows.reduce((n, row) => n + row.bytes, 0);
  let count = 0, bytes = 0, dirty = false;
  function mark(row, stamp) {
    const index = indices.get(row.key);
    assert(index !== undefined);
    if (stamps.has(index)) return;
    stamps.set(index, { etag: stamp.etag, size: stamp.size, modified: stamp.modified });
    count++;
    bytes += row.bytes;
    dirty = true;
  }
  const existing = new Set();
  if (saved.length || mode === "upload") {
    const prior = new Map(saved);
    console.log(mode, "Checking bucket inventory");
    for await (const item of store.list()) {
      const index = indices.get(item.Key);
      if (index === undefined) continue;
      existing.add(item.Key);
      const stamp = prior.get(index);
      if (unchanged(mode, stamp, item)) {
        mark(rows[index], stamp);
      }
    }
  }
  function save() {
    if (!dirty) return;
    mkdirSync(folder, { recursive: true });
    const temp = path + "." + process.pid + ".tmp";
    writeFileSync(temp, JSON.stringify([...stamps]), { mode: 0o600 });
    renameSync(temp, path);
    dirty = false;
  }
  const resumed = count;
  let last = Date.now(), lastCount = count, lastBytes = bytes;
  function report() {
    const now = Date.now(), seconds = Math.max(0.001, (now - last) / 1000);
    const rate = (count - lastCount) / seconds;
    console.log({ phase: mode, files: count, totalFiles: rows.length, bytes, totalBytes: total, resumed,
      filesPerSecond: +rate.toFixed(1), bytesPerSecond: Math.round((bytes - lastBytes) / seconds),
      retries: store.retries, etaSeconds: count === rows.length ? 0 : rate ? Math.ceil((rows.length - count) / rate) : null });
    last = now; lastCount = count; lastBytes = bytes;
  }
  console.log({ mode, resumed, existing: existing.size, concurrency: store.limit });
  const timer = setInterval(report, 30000);
  return {
    existing,
    has: row => stamps.has(indices.get(row.key)),
    mark,
    save,
    finish(success) {
      clearInterval(timer);
      report();
      if (success) rmSync(path, { force: true });
      else save();
    }
  };
}

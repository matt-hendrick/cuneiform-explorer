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
export async function progress(mode, rows, store, identity, folder = join(homedir(), ".cuneiform-r2"), listNew = false) {
  const hash = createHash("sha256").update(JSON.stringify([1, mode, store.destination, identity]));
  for (const row of rows) hash.update(JSON.stringify(row));
  const path = join(folder, hash.digest("hex") + ".json");
  const saved = existsSync(path) ? JSON.parse(readFileSync(path, "utf8")) : [];
  const stamps = new Map(), indices = new Map(rows.map((r, i) => [r.key, i]));
  let phase = mode, totalFiles = rows.length, totalBytes = rows.reduce((n, row) => n + row.bytes, 0);
  const has = row => stamps.has(indices.get(row.key));
  let count = 0, bytes = 0, storedBytes = 0, dirty = false;
  // Preflight can complete without a remote object. Only verified results get a resume stamp.
  function advance(row, remote) {
    count++;
    bytes += row.bytes;
    storedBytes += remote?.size ?? 0;
  }
  function mark(row, stamp) {
    const index = indices.get(row.key);
    assert(index !== undefined);
    if (stamps.has(index)) return;
    stamps.set(index, { etag: stamp.etag, size: stamp.size, modified: stamp.modified });
    advance(row, stamp);
    dirty = true;
  }
  const existing = new Set();
  const listed = listNew || saved.length > 0 || mode === "upload";
  if (listed) {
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
  function snapshot(now) {
    const seconds = Math.max(0.001, (now - last) / 1000);
    const completed = count - lastCount;
    const rate = completed / seconds;
    // A lone model archive can take longer than thousands of small pages.
    const remaining = totalFiles - count;
    const estimate = completed >= 20 ? Math.ceil(remaining / rate) : null;
    return { phase, files: count, totalFiles, bytes, storedBytes, totalBytes, resumed,
      filesPerSecond: +rate.toFixed(2), bytesPerSecond: Math.round((bytes - lastBytes) / seconds),
      retries: store.retries, etaSeconds: remaining ? estimate : 0 };
  }
  function report() {
    const now = Date.now();
    console.log(snapshot(now));
    last = now; lastCount = count; lastBytes = bytes;
  }
  function startPhase(name, ...groups) {
    if (phase !== mode) report();
    phase = name;
    count = bytes = storedBytes = lastCount = lastBytes = totalFiles = totalBytes = 0;
    for (const group of groups) {
      for (const item of group) {
        const row = item.row ?? item;
        if (has(row)) continue;
        totalFiles++;
        totalBytes += row.bytes;
      }
    }
    last = Date.now();
    console.log({ phase, totalFiles, totalBytes, resumed });
  }
  console.log({ mode, resumed, existing: existing.size, concurrency: store.limit });
  const timer = setInterval(report, 30000);
  return {
    existing, listed,
    snapshot: () => snapshot(Date.now()),
    has,
    advance,
    startPhase,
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

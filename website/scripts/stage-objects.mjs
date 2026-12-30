import { createHash } from "node:crypto";
import { createReadStream } from "node:fs";
import { gzip } from "node:zlib";
import { promisify } from "node:util";
import { readdir, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { linkChecker } from "./check-links.mjs";
import { objectOf } from "./r2.mjs";

const compress = promisify(gzip);

// Bound outstanding reads even when the corpus contains hundreds of thousands of files.
async function parallel(items, visit) {
  let next = 0;
  async function worker() {
    while (next < items.length) {
      const i = next++;
      await visit(items[i], i);
    }
  }
  await Promise.all(Array.from({ length: Math.min(8, items.length) }, worker));
}

export async function stageObjects(root, id, assets, { retained, compact = false } = {}) {
  const files = [];
  let dirs = [""];
  while (dirs.length) {
    const level = dirs;
    dirs = [];
    await parallel(level, async dir => {
      for (const entry of await readdir(join(root, dir), { withFileTypes: true })) {
        const file = dir + entry.name;
        if (entry.isDirectory()) dirs.push(file + "/");
        else files.push(file);
      }
    });
  }
  files.sort();
  const links = linkChecker(root, retained, new Set(files), compact);
  const objects = new Array(files.length);
  await parallel(files, async (file, i) => {
    const path = join(root, file);
    const hash = createHash("sha256");
    let bytes = 0;
    if (file.startsWith("downloads/") && !file.endsWith(".html")) {
      // Stream model archives so concurrent reads never buffer several models.
      for await (const chunk of createReadStream(path, { highWaterMark: 256 * 1024 })) {
        hash.update(chunk);
        bytes += chunk.length;
      }
    } else {
      const data = await readFile(path);
      bytes = data.length;
      hash.update(data);
      if (file.endsWith(".html")) {
        links.check(path, data.toString("utf8"));
        if (compact && !file.startsWith("downloads/") && data.length >= 512) {
          const body = await compress(data);
          if (body.length < bytes) await writeFile(path, body);
        }
      }
    }
    const { key, contentType, cacheControl } = objectOf(id, file, assets);
    objects[i] = { file, key, bytes, sha256: hash.digest("hex"), contentType, cacheControl };
  });
  if (links.broken.length) throw new Error("Broken internal links:\n  " + links.broken.sort().slice(0, 50).join("\n  "));
  return objects;
}

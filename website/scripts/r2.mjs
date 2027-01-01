import { existsSync, mkdirSync, readdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { extname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { gzipSync } from "node:zlib";

export function assetPrefix(id) {
  if (id === undefined) return "";
  if (!/^[a-z0-9][a-z0-9_-]{0,63}$/.test(id)) throw new Error("Invalid R2 build ID");
  return "/assets/" + id;
}

export const TYPES = new Map(Object.entries({
  ".html": "text/html; charset=utf-8", ".atf": "text/plain; charset=utf-8", ".xml": "application/xml",
  ".wasm": "application/wasm", ".mjs": "text/javascript", ".onnx": "application/octet-stream", ".pkl": "application/octet-stream",
  ".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml", ".json": "application/json",
  ".woff": "font/woff", ".woff2": "font/woff2", ".bin": "application/octet-stream", ".gz": "application/gzip", ".parquet": "application/vnd.apache.parquet",
  ".zip": "application/zip", ".md": "text/markdown; charset=utf-8", ".txt": "text/plain; charset=utf-8",
}));
// Keep URLs stable across deployments. Only versioned assets are immutable.
const PAGE_FILES = ["favicon.svg", "robots.txt", "THIRD-PARTY-NOTICES.txt"];

export function objectOf(id, file, assets = id) {
  const prefix = assetPrefix(assets);
  const contentType = file.endsWith("/SHA256SUMS") ? TYPES.get(".txt") : TYPES.get(extname(file));
  if (!contentType) throw new Error("Unknown MIME type: " + file);
  const immutable = [prefix.slice(1), "_astro", "downloads", "data/tablets", "data/concordance"]
    .some(p => file.startsWith(p + "/"));
  if (!immutable && (!/\.(html|xml)$/.test(file) && !PAGE_FILES.includes(file) || file.startsWith("assets/"))) {
    throw new Error("Unversioned asset: " + file);
  }
  return {
    key: file, contentType,
    cacheControl: immutable ? "public, max-age=31536000, immutable" : "no-store",
  };
}

/** The single directory index rewrite. Ordinary files already have their public keys. */
export function rewriteKey(_id, path) {
  return path.slice(1) + (path.endsWith("/") ? "index.html" : "");
}

// The data folders the client reads lazily through assetPath: the second-spelling family only in releases with it.
const PINNED = ["search", "signgrams"];
const PINNED_IF_BUILT = ["signgrams-alt"];

/** Moves the lazily read files of the build in ROOT under PREFIX (an asset prefix such as "/assets/<id>"). */
export function pinBuild(root, prefix) {
  const target = join(root, prefix);
  mkdirSync(join(target, "data"), { recursive: true });
  mkdirSync(join(target, "tablets"));
  const folders = [...PINNED, ...PINNED_IF_BUILT.filter((f) => existsSync(join(root, "data", f)))];
  for (const folder of folders) {
    const dir = join(target, "data", folder);
    renameSync(join(root, "data", folder), dir);
    // Store gzip files explicitly. The CDN may leave application/octet-stream uncompressed.
    if (folder === "search") continue;
    for (const name of readdirSync(dir, { recursive: true })) {
      if (!name.endsWith(".bin")) continue;
      const file = join(dir, name);
      const compressed = gzipSync(readFileSync(file));
      renameSync(file, file + ".gz");
      writeFileSync(file + ".gz", compressed);
    }
  }
  for (const file of readdirSync(join(root, "tablets"))) {
    if (file.endsWith(".atf")) renameSync(join(root, "tablets", file), join(target, "tablets", file));
  }
}

// Keep the normal preview tree and move lazy reads before Astro verifies internal links.
export function pinFiles(prefix) {
  return {
    name: "pin-files",
    hooks: {
      "astro:build:done": ({ dir }) => {
        if (prefix) pinBuild(fileURLToPath(dir), prefix);
      },
    },
  };
}

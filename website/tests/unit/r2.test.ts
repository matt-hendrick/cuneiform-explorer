import { createHash } from "node:crypto";
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, relative, sep } from "node:path";
import { afterEach, expect, test, vi } from "vitest";
import { objectOf, pinBuild, rewriteKey } from "../../scripts/r2.mjs";
import { encodeShard } from "../../src/lib/release/shards";
import { querySource } from "../../src/client/search-source";

test("root notices and favicon stay mutable while downloads and indexes are immutable", () => {
  expect(objectOf("b1", "downloads/t0/NOTICE.md")).toEqual({
    key: "downloads/t0/NOTICE.md", contentType: "text/markdown; charset=utf-8", cacheControl: "public, max-age=31536000, immutable",
  });
  expect(objectOf("b1", "THIRD-PARTY-NOTICES.txt")).toEqual({
    key: "THIRD-PARTY-NOTICES.txt", contentType: "text/plain; charset=utf-8", cacheControl: "no-store",
  });
  expect(objectOf("b1", "assets/b1/data/signgrams/2/0a.bin.gz").contentType).toBe("application/gzip");
  expect(objectOf("b1", "assets/v1/data/terms.json", "v1").key).toBe("assets/v1/data/terms.json");
  expect(() => objectOf("b1", "assets/v11/data/terms.json", "v1")).toThrow("Unversioned");
  expect(objectOf("b1", "favicon.svg").key).toBe("favicon.svg");
  expect(() => objectOf("b1", "notes.txt")).toThrow("Unversioned asset: notes.txt");
  expect(objectOf("b1", "downloads/t0/reader.zip").contentType).toBe("application/zip");
  const viewer = "downloads/t0/results.html";
  expect(objectOf("b1", viewer)).toEqual({
    key: viewer, contentType: "text/html; charset=utf-8", cacheControl: "public, max-age=31536000, immutable",
  });
  expect(objectOf("b1", "downloads/t0/SHA256SUMS").contentType).toBe("text/plain; charset=utf-8");
  expect(() => objectOf("b1", "downloads/t0/x.unknown")).toThrow("Unknown MIME type");
});

test("one rewrite appends index.html to directories and leaves files unchanged", () => {
  expect(rewriteKey("b1", "/")).toBe("index.html");
  expect(rewriteKey("b1", "/tablets/P1/")).toBe("tablets/P1/index.html");
  expect(rewriteKey("b2", "/read/")).toBe("read/index.html");
  expect(rewriteKey("b2", "/read")).toBe("read");
  expect(objectOf("b2", "read/index.html").key).toBe("read/index.html");
  for (const f of ["favicon.svg", "THIRD-PARTY-NOTICES.txt", "404.html", "sitemap-index.xml", "sitemap-0.xml"]) {
    expect(rewriteKey("b1", "/" + f)).toBe(f);
    expect(rewriteKey("b1", "/" + f)).toBe(objectOf("b1", f).key);
  }
  expect(rewriteKey("b1", "/assets/b0/data/search/catalog.json")).toBe("assets/b0/data/search/catalog.json");
  for (const name of ["NOTICE.md", "SHA256SUMS", "reader.zip", "benchmark-v1-public.zip", "results.html"]) {
    const file = "downloads/t0/" + name;
    expect(rewriteKey("b1", "/" + file)).toBe(file);
    expect(objectOf("b1", file).key).toBe(file);
  }
  expect(rewriteKey("b1", "/data/sitemap-0.xml")).toBe("data/sitemap-0.xml");
});

/** A built site in a new folder with FILES (paths under it), pinned for build ID as the build hook pins it; returns
 * the staged objects' keys. */
function staged(id: string, files: string[]): Set<string> {
  const root = mkdtempSync(join(tmpdir(), "r2-"));
  for (const f of files) {
    mkdirSync(dirname(join(root, f)), { recursive: true });
    writeFileSync(join(root, f), "");
  }
  pinBuild(root, `/assets/${id}`);
  const walk = (dir: string): string[] => readdirSync(dir).flatMap((e) => {
    const path = join(dir, e);
    return statSync(path).isDirectory() ? walk(path) : [relative(root, path).split(sep).join("/")];
  });
  return new Set(walk(root).map((f) => (objectOf(id, f) as { key: string }).key));
}

/** The R2 keys a deployed tab of build ID fetches for a first- and a second-spelling pair shard. */
async function shardKeys(id: string, alt: string | undefined): Promise<string[]> {
  const urls: string[] = [];
  vi.stubGlobal("fetch", (url: string) => { urls.push(url); return Promise.resolve(new Response(null, { status: 404 })); });
  vi.stubGlobal("document", { documentElement: { dataset: { assets: `/assets/${id}` } } });
  const source = querySource(new AbortController().signal, "m", alt);
  await expect(source.shard(2, "0a")).rejects.toThrow("HTTP 404");
  if (source.alt) await expect(source.alt.shard(2, "0a")).rejects.toThrow("HTTP 404");
  return urls.map((u) => rewriteKey("b2", u));     // a later build is live: the tab keeps its own
}

afterEach(() => { vi.unstubAllGlobals(); });

const BUILT = ["index.html", "data/search/catalog.json", "data/signgrams/2/0a.bin", "tablets/P1.atf", "tablets/P1/index.html"];

test("a deployed build serves both spellings' shards at the versioned paths its tabs fetch", async () => {
  const keys = staged("b1", [...BUILT, "data/signgrams-alt/2/0a.bin"]);
  const fetched = await shardKeys("b1", '["Ur III"]');
  expect(fetched).toEqual(["assets/b1/data/signgrams/2/0a.bin.gz", "assets/b1/data/signgrams-alt/2/0a.bin.gz"]);
  for (const k of fetched) expect(keys).toContain(k);
});

test("a build of a release without the second spelling stages and fetches only the first", async () => {
  const keys = staged("b1", BUILT);
  expect([...keys].some((k) => k.includes("signgrams-alt"))).toBe(false);
  const fetched = await shardKeys("b1", undefined);
  expect(fetched).toEqual(["assets/b1/data/signgrams/2/0a.bin.gz"]);
  expect(keys).toContain(fetched[0]);
});

test("both spellings decode staged bytes and pair checks still hash the original", async () => {
  const root = mkdtempSync(join(tmpdir(), "r2-"));
  const postings = [{ tid: 7, line: 2, pos: 3 }];
  const raw = encodeShard(2, "0a", { "MU SA": postings });
  for (const dir of ["signgrams", "signgrams-alt"]) {
    mkdirSync(join(root, "data", dir, "2"), { recursive: true });
    writeFileSync(join(root, "data", dir, "2", "0a.bin"), raw);
  }
  mkdirSync(join(root, "data", "search", "checks"), { recursive: true });
  const pairs = createHash("sha256").update(raw).digest("hex");
  writeFileSync(join(root, "data", "search", "checks", "0a.json"), JSON.stringify({ manifest: "m", pairs, checks: [] }));
  mkdirSync(join(root, "tablets"));
  pinBuild(root, "/assets/b1");
  vi.stubGlobal("document", { documentElement: { dataset: { assets: "/assets/b1" } } });
  vi.stubGlobal("fetch", (url: string) => Promise.resolve(new Response(readFileSync(join(root, url)))));
  const source = querySource(new AbortController().signal, "m", '["Ur III"]');
  expect((await source.shard(2, "0a")).postings("MU SA")).toEqual(postings);
  expect((await source.alt!.shard(2, "0a")).postings("MU SA")).toEqual(postings);
  expect(await source.checks("0a")).toEqual([]);
});

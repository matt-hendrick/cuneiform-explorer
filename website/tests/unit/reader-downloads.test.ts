import { createHash } from "node:crypto";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test, vi } from "vitest";
import { BENCHMARK, readerDownloadRoot, readerDownloads, readerResponse, RESULTS, SUMS } from "../../src/lib/reader-downloads";
import { getStaticPaths } from "../../src/pages/downloads/[release]/[file]";

vi.mock("../../src/lib/release/model", () => ({
  getSite: () => ({ release: { info: { release: "v1", periods, files: { "NOTICE.md": {} } } } }),
}));

const periods = { ob: { model: "Cuneiform Reader-1.0" } };
const names = ["reader.zip", "cuneiform-release-1.0.zip", "cuneiform-release-1.0-torch.zip"];

function fixture(files: string[]) {
  const dir = mkdtempSync(join(tmpdir(), "reader-"));
  const lines = files.map((name) => {
    writeFileSync(join(dir, name), name);
    return createHash("sha256").update(name).digest("hex") + "  " + name;
  });
  return { dir, lines };
}

test("optional reader downloads verify the bytes served and reject unlisted files", async () => {
  const { dir, lines } = fixture(names);
  const sums = lines.join("\r\n");
  expect(() => readerDownloads(periods, dir)).toThrow(/SHA256SUMS/);
  writeFileSync(join(dir, SUMS), sums);
  const reader = readerDownloads(periods, dir)!;
  expect(await readerResponse(reader, SUMS).text()).toBe(sums);
  for (const name of names) {
    const response = readerResponse(reader, name);
    expect(response.headers.get("Content-Type")).toBe("application/zip");
    expect(await response.text()).toBe(name);
  }
  expect(() => readerResponse(reader, "../reader.zip")).toThrow(/Unexpected/);
  writeFileSync(join(dir, names[0]!), "changed");
  expect(() => readerResponse(reader, "reader.zip")).toThrow(/SHA-256 mismatch/);
  writeFileSync(join(dir, SUMS), sums.replace("reader.zip", names[1]!));
  expect(() => readerDownloads(periods, dir)).toThrow(/Invalid SHA256SUMS/);
  writeFileSync(join(dir, SUMS), sums);
  writeFileSync(join(dir, "private.zip"), "");
  expect(() => readerDownloads(periods, dir)).toThrow(/must contain only/);
});

test("the optional benchmark needs its own checksum and is verified before download", async () => {
  const { dir, lines } = fixture([...names, BENCHMARK]);
  writeFileSync(join(dir, SUMS), lines.slice(0, -1).join("\n"));
  expect(() => readerDownloads(periods, dir)).toThrow(/Invalid SHA256SUMS/);
  writeFileSync(join(dir, SUMS), lines.join("\n"));
  const reader = readerDownloads(periods, dir)!;
  expect(reader.resultsHash).toBeNull();
  expect(await readerResponse(reader, BENCHMARK).text()).toBe(BENCHMARK);
  writeFileSync(join(dir, BENCHMARK), "changed");
  expect(() => readerResponse(reader, BENCHMARK)).toThrow(/SHA-256 mismatch/);
});

test("the standalone viewer needs the benchmark and its own matching checksum", async () => {
  const orphan = fixture([...names, RESULTS]);
  writeFileSync(join(orphan.dir, SUMS), orphan.lines.join("\n"));
  expect(() => readerDownloads(periods, orphan.dir)).toThrow(/must contain only/);

  const { dir, lines } = fixture([...names, BENCHMARK, RESULTS]);
  writeFileSync(join(dir, SUMS), lines.slice(0, -1).join("\n"));
  expect(() => readerDownloads(periods, dir)).toThrow(/Invalid SHA256SUMS/);
  writeFileSync(join(dir, SUMS), lines.join("\n"));
  const reader = readerDownloads(periods, dir)!;
  expect(reader.zips.map((z) => z.file)).toEqual([...names, BENCHMARK]);
  const response = readerResponse(reader, RESULTS);
  expect(response.headers.get("Content-Type")).toBe("text/html; charset=utf-8");
  expect(await response.text()).toBe(RESULTS);
  writeFileSync(join(dir, RESULTS), "changed");
  expect(() => readerResponse(reader, RESULTS)).toThrow(/SHA-256 mismatch/);
});

test("only explicitly configured compatible releases offer the reader", () => {
  vi.stubEnv("EXPLORER_READER_DIR", undefined);
  try {
    expect(readerDownloads(periods)).toBeNull();
    expect(() => readerDownloads(periods, "")).toThrow(/empty/);
    expect(() => readerDownloads({ ...periods, nb: { model: "Other" } }, ".")).toThrow(/across all periods/);
  } finally {
    vi.unstubAllEnvs();
  }
});

test("Reader and corpus downloads share the same immutable URLs across a stage", async () => {
  const files = [...names, BENCHMARK, RESULTS];
  const { dir, lines } = fixture(files);
  writeFileSync(join(dir, SUMS), lines.join("\n"));
  const bundle = [...files, SUMS];
  vi.stubEnv("EXPLORER_READER_DIR", dir);
  try {
    for (const build of [undefined, "build-a", "build-b"]) {
      vi.stubEnv("EXPLORER_R2_BUILD", build);
      const expected = build ? "v1." + build : "v1";
      const paths = (await getStaticPaths()).map(({ params }) => params);
      expect(readerDownloadRoot("v1")).toBe("/downloads/" + expected + "/");
      expect(paths.filter(p => bundle.includes(p.file))).toEqual(
        expect.arrayContaining(bundle.map(file => ({ release: expected, file }))),
      );
      expect(paths.filter(p => bundle.includes(p.file))).toHaveLength(bundle.length);
      const corpus = paths.filter(p => !bundle.includes(p.file));
      expect(corpus.map(p => p.file)).toEqual(expect.arrayContaining(["release.json", "NOTICE.md"]));
      expect(corpus.every(p => p.release === expected)).toBe(true);
    }
  } finally {
    vi.unstubAllEnvs();
  }
});

test("corpus and Reader downloads share an independent version across page updates", async () => {
  vi.stubEnv("EXPLORER_R2_BUILD", "catalogue");
  try {
    vi.stubEnv("EXPLORER_DOWNLOAD_ID", "bundle-b");
    expect(readerDownloadRoot("v1")).toBe("/downloads/v1.bundle-b/");
    expect(await getStaticPaths()).toContainEqual({ params: { release: "v1.bundle-b", file: "release.json" } });
    vi.stubEnv("EXPLORER_DOWNLOAD_ID", "../unsafe");
    expect(() => readerDownloadRoot("v1")).toThrow("Invalid download ID");
  } finally {
    vi.unstubAllEnvs();
  }
});

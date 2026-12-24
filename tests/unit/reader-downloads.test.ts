import { createHash } from "node:crypto";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test, vi } from "vitest";
import { readerDownloads, readerResponse, SUMS } from "../../src/lib/reader-downloads";

const periods = { ob: { model: "Cuneiform Reader-1.0" } };
const names = ["reader.zip", "cuneiform-release-1.0.zip", "cuneiform-release-1.0-torch.zip"];

test("optional reader downloads verify the bytes served and reject unlisted files", async () => {
  const dir = mkdtempSync(join(tmpdir(), "reader-"));
  const sums = names.map((name) => {
    writeFileSync(join(dir, name), name);
    return createHash("sha256").update(name).digest("hex") + "  " + name;
  }).join("\r\n");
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

// Server only. ZIPs are read only for their own download routes, never as page props.
import { createHash } from "node:crypto";
import { readFileSync, readdirSync, statSync } from "node:fs";
import { join } from "node:path";
import type { PeriodInfo } from "./release/types";
import { ReleaseError } from "./release/validate";

export const SUMS = "SHA256SUMS";
export const RESULTS = "results.html";
export const BENCHMARK = "benchmark-v1-public.zip";
const packages = [
  ["reader.zip", "Reader source"],
  ["cuneiform-release-1.0.zip", "ONNX models"],
  ["cuneiform-release-1.0-torch.zip", "Optional PyTorch supplement"],
] as const;

// Staged bundles can change without changing the corpus cited by scholars.
// The stage command validates both IDs before generating routes.
export function readerDownloadId(release: string): string {
  const build = process.env.EXPLORER_R2_BUILD;
  if (build === undefined) return release;
  const version = process.env.EXPLORER_DOWNLOAD_ID ?? build;
  if (!/^[a-z0-9][a-z0-9_-]{0,63}$/.test(version)) throw new ReleaseError("Invalid download ID");
  return release + "." + version;
}

export const readerDownloadRoot = (release: string): string => "/downloads/" + readerDownloadId(release) + "/";

export function readerDownloads(periods: Record<string, Pick<PeriodInfo, "model">>, dir = process.env.EXPLORER_READER_DIR) {
  if (dir === undefined) return null;
  if (!dir.trim()) throw new ReleaseError("CUNEIFORM_READER_DIR is empty");
  const models = Object.values(periods);
  if (!models.length || models.some(({ model }) => model !== "Cuneiform Reader-1.0")) {
    throw new ReleaseError("Reader downloads require Cuneiform Reader-1.0 across all periods");
  }
  const entries = readdirSync(dir, { withFileTypes: true });
  const archives = entries.some((e) => e.name === BENCHMARK)
    ? [...packages, [BENCHMARK, "Ten-period photo benchmark"] as const]
    : packages;
  const names = [SUMS, ...archives.map(([file]) => file)];
  const viewer = names.includes(BENCHMARK) && entries.some((e) => e.name === RESULTS);
  if (viewer) names.push(RESULTS);
  if (entries.length !== names.length || entries.some((e) => !e.isFile() || !names.includes(e.name))) {
    throw new ReleaseError("CUNEIFORM_READER_DIR must contain only " + names.join(", "));
  }
  const sums = readFileSync(join(dir, SUMS), "utf8");
  const lines = sums.replace(/\r?\n$/, "").split(/\r?\n/);
  function checksum(file: string) {
    const line = lines.find((s) => s.slice(64) === "  " + file);
    if (lines.length !== names.length - 1 || !line || !/^[a-f0-9]{64}  /.test(line)) {
      throw new ReleaseError("Invalid SHA256SUMS entry for " + file);
    }
    return line.slice(0, 64);
  }
  const zips = archives.map(([file, label]) => ({
    file, label, size: statSync(join(dir, file)).size, hash: checksum(file),
  }));
  return { dir, sums, zips, resultsHash: viewer ? checksum(RESULTS) : null };
}

export function readerResponse(reader: NonNullable<ReturnType<typeof readerDownloads>>, file: string) {
  if (file === SUMS) return new Response(reader.sums, { headers: { "Content-Type": "text/plain; charset=utf-8" } });
  const hash = file === RESULTS ? reader.resultsHash : reader.zips.find((z) => z.file === file)?.hash;
  if (!hash) throw new ReleaseError("Unexpected reader download");
  const data = readFileSync(join(reader.dir, file));
  if (createHash("sha256").update(data).digest("hex") !== hash) {
    throw new ReleaseError("Reader SHA-256 mismatch for " + file);
  }
  return new Response(data, { headers: { "Content-Type": file === RESULTS ? "text/html; charset=utf-8" : "application/zip" } });
}

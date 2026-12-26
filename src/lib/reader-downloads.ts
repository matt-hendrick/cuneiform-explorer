// Server only. ZIPs are read only for their own download routes, never as page props.
import { createHash } from "node:crypto";
import { readFileSync, readdirSync, statSync } from "node:fs";
import { join } from "node:path";
import type { PeriodInfo } from "./release/types";
import { ReleaseError } from "./release/validate";

export const SUMS = "SHA256SUMS";
export const BENCHMARK = "benchmark-v1-public.zip";
const packages = [
  ["reader.zip", "Reader source"],
  ["cuneiform-release-1.0.zip", "ONNX models"],
  ["cuneiform-release-1.0-torch.zip", "Optional PyTorch supplement"],
] as const;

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
  if (entries.length !== names.length || entries.some((e) => !e.isFile() || !names.includes(e.name))) {
    throw new ReleaseError("CUNEIFORM_READER_DIR must contain only " + names.join(", "));
  }
  const sums = readFileSync(join(dir, SUMS), "utf8");
  const lines = sums.replace(/\r?\n$/, "").split(/\r?\n/);
  const zips = archives.map(([file, label]) => {
    const line = lines.find((s) => s.slice(64) === "  " + file);
    if (lines.length !== archives.length || !line || !/^[a-f0-9]{64}  /.test(line)) {
      throw new ReleaseError("Invalid SHA256SUMS entry for " + file);
    }
    return { file, label, size: statSync(join(dir, file)).size, hash: line.slice(0, 64) };
  });
  return { dir, sums, zips };
}

export function readerResponse(reader: NonNullable<ReturnType<typeof readerDownloads>>, file: string) {
  if (file === SUMS) return new Response(reader.sums, { headers: { "Content-Type": "text/plain; charset=utf-8" } });
  const zip = reader.zips.find((z) => z.file === file);
  if (!zip) throw new ReleaseError("Unexpected reader download");
  const data = readFileSync(join(reader.dir, zip.file));
  if (createHash("sha256").update(data).digest("hex") !== zip.hash) {
    throw new ReleaseError("Reader SHA-256 mismatch for " + file);
  }
  return new Response(data, { headers: { "Content-Type": "application/zip" } });
}

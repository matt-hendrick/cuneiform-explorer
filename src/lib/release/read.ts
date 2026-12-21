// Reads a release folder and checks it, failing loudly on anything the site cannot trust: an unknown format, a
// schema that is not the contract the site was written for, a file whose size or SHA-256 differs from release.json,
// a row or a shard head that does not match schema.json, or tables that disagree with each other (invariants.ts).
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { parquetReadObjects } from "hyparquet";
import { compressors } from "hyparquet-compressors";
import contract from "../../../contracts/release-11.schema.json";
import setContract from "../../../contracts/release-10.schema.json";
import measureContract from "../../../contracts/release-9.schema.json";
import envelopeContract from "../../../contracts/release-8.schema.json";
import coverageContract from "../../../contracts/release-7.schema.json";
import photoContract from "../../../contracts/release-6.schema.json";
import signOnlyContract from "../../../contracts/release-5.schema.json";
import frameContract from "../../../contracts/release-4.schema.json";
import legacyContract from "../../../contracts/release-3.schema.json";
import { checkInvariants } from "./invariants";
import { CATALOGUE_VIEWS, catalogueViews } from "./catalogue-views";
import { parseShard, type Shard } from "./shards";
import {
  GRAM_SIZES,
  GRAMS_FORMAT,
  PHOTO_FORMAT, COVERAGE_FORMAT, ENVELOPE_FORMAT, MEASURE_FORMAT, SET_FORMAT, RELEASE_FORMAT,
  LEGACY_FORMAT, FRAME_FORMAT, SIGN_ONLY_FORMAT,
  SHARD_SCHEMA_KEY,
  TABLE_FILES,
  type ReleaseInfo,
  type Tables,
} from "./types";
import { schemaDifference, validator, ReleaseError } from "./validate";

export { ReleaseError };

const contracts = new Map<string, object>([
  [LEGACY_FORMAT, legacyContract], [FRAME_FORMAT, frameContract],
  [SIGN_ONLY_FORMAT, signOnlyContract], [PHOTO_FORMAT, photoContract], [COVERAGE_FORMAT, coverageContract],
  [ENVELOPE_FORMAT, envelopeContract], [MEASURE_FORMAT, measureContract], [SET_FORMAT, setContract], [RELEASE_FORMAT, contract],
]);

export interface Release {
  catalogueViews: ReadonlyMap<string, string>;
  /** Exact input bytes, including the manifest used to validate the other files. */
  files: ReadonlyMap<string, Uint8Array<ArrayBuffer>>;
  manifestSha256: string;
  info: ReleaseInfo;
  tables: Tables;
  /** Shard bytes by n, then by shard name ("00" to "ff"). */
  shardBytes: Record<number, Map<string, Uint8Array>>;
  shards: Record<number, Map<string, Shard>>;
}

function readJson(path: string) {
  if (!existsSync(path)) throw new ReleaseError(`${path} is missing`);
  try {
    const bytes = readFileSync(path);
    return { bytes, value: JSON.parse(bytes.toString("utf8")) as unknown };
  } catch (e) {
    throw new ReleaseError(`${path} is not valid JSON: ${(e as Error).message}`);
  }
}

/** Integers arrive from Parquet as BigInt; the contract's integers all fit a double, and must. */
function toPlain(value: unknown, where: string): unknown {
  if (typeof value === "bigint") {
    if (value > BigInt(Number.MAX_SAFE_INTEGER) || value < BigInt(Number.MIN_SAFE_INTEGER)) {
      throw new ReleaseError(`${where}: integer ${value} is out of range`);
    }
    return Number(value);
  }
  if (Array.isArray(value)) return value.map((v) => toPlain(v, where));
  if (value !== null && typeof value === "object") {
    return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, toPlain(v, where)]));
  }
  return value;
}

async function readTable(path: string, bytes: Uint8Array<ArrayBuffer>): Promise<unknown[]> {
  const rows = await parquetReadObjects({ file: bytes.buffer, compressors });
  return rows.map((r) => toPlain(r, path));
}

function sha256(bytes: Uint8Array): string {
  return createHash("sha256").update(bytes).digest("hex");
}

function expectedFiles(info: ReleaseInfo): string[] {
  const shards = GRAM_SIZES.flatMap((n) =>
    Array.from({ length: info.signgrams.shards }, (_, k) => `signgrams/${n}/${k.toString(16).padStart(2, "0")}.bin`),
  );
  return ["schema.json", ...TABLE_FILES, ...shards];
}

/** Reads every file release.json lists, checking its size and SHA-256; returns the bytes by path. */
function readListedFiles(dir: string, info: ReleaseInfo, schema: Buffer<ArrayBuffer>) {
  const missing = expectedFiles(info).filter((f) => !(f in info.files));
  if (missing.length) throw new ReleaseError(`release.json does not list ${missing.slice(0, 5).join(", ")}`);
  const out = new Map<string, Uint8Array<ArrayBuffer>>();
  for (const [rel, entry] of Object.entries(info.files)) {
    const path = join(dir, rel);
    if (!existsSync(path)) throw new ReleaseError(`${path} is listed in release.json but missing`);
    const bytes = new Uint8Array(rel === "schema.json" ? schema : readFileSync(path));
    if (bytes.byteLength !== entry.bytes) {
      throw new ReleaseError(`${path}: ${bytes.byteLength} bytes, release.json says ${entry.bytes}`);
    }
    if (sha256(bytes) !== entry.sha256) throw new ReleaseError(`${path}: its SHA-256 differs from release.json's`);
    out.set(rel, bytes);
  }
  return out;
}

function checkRows(file: string, rows: unknown[], schema: object, expected: number | null): void {
  if (expected !== null && rows.length !== expected) {
    throw new ReleaseError(`${file}: ${rows.length} rows, release.json says ${expected}`);
  }
  const validate = validator(schema);
  const errors: string[] = [];
  rows.forEach((row, i) => {
    if (errors.length < 10 && !validate.check(row)) errors.push(`row ${i}: ${validate.message()}`);
  });
  if (errors.length) throw new ReleaseError(`${file} does not match schema.json:\n  ${errors.join("\n  ")}`);
}

function readShards(info: ReleaseInfo, files: Map<string, Uint8Array>, headSchema: object) {
  const validate = validator(headSchema);
  const shardBytes: Record<number, Map<string, Uint8Array>> = {};
  const shards: Record<number, Map<string, Shard>> = {};
  for (const n of GRAM_SIZES) {
    shardBytes[n] = new Map();
    shards[n] = new Map();
    let grams = 0;
    let postings = 0;
    for (let k = 0; k < info.signgrams.shards; k++) {
      const hh = k.toString(16).padStart(2, "0");
      const rel = `signgrams/${n}/${hh}.bin`;
      const bytes = files.get(rel)!;
      const shard = parseShard(bytes, rel);
      if (!validate.check(shard.head)) throw new ReleaseError(`${rel}: its head does not match schema.json: ${validate.message()}`);
      if (shard.head.n !== n || shard.head.shard !== hh) {
        throw new ReleaseError(`${rel}: its head says n=${shard.head.n}, shard ${shard.head.shard}`);
      }
      grams += Object.keys(shard.head.grams).length;
      postings += shard.head.postings;
      shardBytes[n].set(hh, bytes);
      shards[n].set(hh, shard);
    }
    const want = { grams: info.signgrams.grams[String(n)], postings: info.signgrams.postings[String(n)] };
    if (grams !== want.grams || postings !== want.postings) {
      throw new ReleaseError(
        `signgrams/${n}: ${grams} grams and ${postings} postings, release.json says ${String(want.grams)} and ${String(want.postings)}`,
      );
    }
  }
  return { shardBytes, shards };
}

/** Reads and checks the release in DIR. */
export async function readRelease(dir: string): Promise<Release> {
  const contractFile = readJson(join(dir, "schema.json"));
  const schema = contractFile.value as { format?: unknown; files?: Record<string, object> };
  const manifest = readJson(join(dir, "release.json"));
  const raw = manifest.value as { format?: unknown };
  for (const [name, format] of [["schema.json", schema.format], ["release.json", raw.format]] as const) {
    if (typeof format !== "string" || !contracts.has(format)) {
      throw new ReleaseError(`${join(dir, name)}: format ${String(format)}; this site reads ${[...contracts.keys()].join(", ")}`);
    }
  }
  if (schema.format !== raw.format) throw new ReleaseError("schema.json and release.json formats disagree");
  const diff = schemaDifference(contracts.get(String(schema.format))!, schema);
  if (diff) {
    throw new ReleaseError(
      `${join(dir, "schema.json")} is not the contract this site was written for (${String(schema.format)}): ${diff}`,
    );
  }
  const files = schema.files!;
  const check = validator(files["release.json"]!);
  if (!check.check(raw)) throw new ReleaseError(`release.json does not match schema.json: ${check.message()}`);
  const info = raw as ReleaseInfo;
  if (info.signgrams.format !== GRAMS_FORMAT) {
    throw new ReleaseError(`release.json: signgrams format ${info.signgrams.format}; this site reads ${GRAMS_FORMAT}`);
  }
  const bytes = readListedFiles(dir, info, contractFile.bytes);
  bytes.set("release.json", manifest.bytes);
  const tables = {} as Record<string, unknown[]>;
  for (const file of TABLE_FILES) {
    const rows = await readTable(join(dir, file), bytes.get(file)!);
    checkRows(file, rows, files[file]!, info.files[file]!.rows);
    tables[file] = rows;
  }
  const { shardBytes, shards } = readShards(info, bytes, files[SHARD_SCHEMA_KEY]!);
  const checked = tables as unknown as Tables;
  const views = info.files[CATALOGUE_VIEWS];
  const release: Release = {
    files: bytes, manifestSha256: sha256(manifest.bytes), info, tables: checked, shardBytes, shards,
    catalogueViews: views ? catalogueViews(bytes.get(CATALOGUE_VIEWS)!, views, checked["tablets.parquet"]) : new Map(),
  };
  checkInvariants(release);
  return release;
}

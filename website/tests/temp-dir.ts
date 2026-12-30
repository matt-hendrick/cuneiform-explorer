import { mkdtempSync } from "node:fs";
import { rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll } from "vitest";

const directories: string[] = [];

// Some release fixtures are shared across the file through beforeAll.
afterAll(async () => {
  await Promise.all(directories.splice(0).map(dir => rm(dir, { recursive: true, force: true, maxRetries: 3 })));
});

export function tempDir(prefix: string): string {
  const dir = mkdtempSync(join(tmpdir(), prefix));
  directories.push(dir);
  return dir;
}

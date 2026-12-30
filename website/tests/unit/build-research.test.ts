import { mkdtemp, mkdir, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test } from "vitest";
import { buildResearch, researchFooter } from "../../scripts/build-research.mjs";

const origin = "https://example.org";
const footer = '<footer class="muted"><a href="/release/">Release 3</a><time datetime="2026-01-02">2 January</time></footer>';
const page = `<link rel="canonical" href="${origin}/research/"><main>Prior research</main>${footer}`;

test("reuse only the release footer from the staged research page", () => {
  expect(researchFooter(page, origin)).toBe(footer);
  expect(() => researchFooter(page, "https://other.example.org")).toThrow(/origin/);
  expect(() => researchFooter(page + footer, origin)).toThrow(/footer/);
  expect(() => researchFooter(page.replace("/release/", "/other/"), origin)).toThrow(/footer/);
});

test("never write a scoped build over an existing stage", async () => {
  const previous = await mkdtemp(join(tmpdir(), "research-stage-"));
  try {
    const outDir = join(previous, "site");
    await mkdir(join(outDir, "research"), { recursive: true });
    await writeFile(join(outDir, "research/index.html"), page);
    await expect(buildResearch({ previous, origin, outDir, assetPrefix: "/assets/old", assets: "old", downloads: "models" })).rejects.toThrow(/empty/);
  } finally {
    await rm(previous, { recursive: true, force: true });
  }
});

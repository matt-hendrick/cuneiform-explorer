import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test, vi } from "vitest";
import { noticesText, packageOf, packagesOfOutput } from "../../scripts/notices.mjs";
import { downloadsOf, downloadType, noticeHref } from "../../src/lib/downloads";
import { readRelease, searchDigest } from "../../src/lib/release/read";
import { withheldIndex, withheldNotices } from "../../src/lib/search/withheld";
import { makeRelease } from "../fixture";

const NOTICE_TEXT = "# Sources, credits and terms\n\nA test notice.\n";

test("a release that lists NOTICE.md offers it for download and links it; one without it does neither", async () => {
  const withNotice = await readRelease(await makeRelease(mkdtempSync(join(tmpdir(), "notice-")), (p) => { p.extra = { "NOTICE.md": NOTICE_TEXT }; }));
  expect(downloadsOf(withNotice.info)).toContain("NOTICE.md");
  expect(downloadsOf(withNotice.info)).not.toContain("NOTICES.json");
  expect(noticeHref(withNotice.info)).toBe(`/downloads/${withNotice.info.release}/NOTICE.md`);
  try {
    vi.stubEnv("EXPLORER_R2_BUILD", "assets");
    vi.stubEnv("EXPLORER_DOWNLOAD_ID", "1");
    expect(noticeHref(withNotice.info)).toBe(`/downloads/${withNotice.info.release}.1/NOTICE.md`);
  } finally {
    vi.unstubAllEnvs();
  }
  expect(new TextDecoder().decode(withNotice.files.get("NOTICE.md"))).toBe(NOTICE_TEXT);
  expect(downloadType("NOTICE.md")).toBe("text/markdown; charset=utf-8");

  const without = await readRelease(await makeRelease(mkdtempSync(join(tmpdir(), "no-notice-"))));
  expect(downloadsOf(without.info)).not.toContain("NOTICE.md");
  expect(noticeHref(without.info)).toBeNull();
});

test("search accepts corrected notices but rejects a different tablet catalogue", async () => {
  const folder = mkdtempSync(join(tmpdir(), "search-notice-"));
  const release = await readRelease(await makeRelease(folder, p => {
    p.extra = { "NOTICE.md": NOTICE_TEXT, "NOTICES.json": "{}" };
  }));
  const index = withheldIndex({ release, withheld: [] });
  const revised = structuredClone(release.info);
  revised.built = "2026-12-03T10:00:00";
  delete revised.files["NOTICE.md"];
  delete revised.files["NOTICES.json"];
  expect(searchDigest(revised)).toBe(release.searchSha256);
  revised.files["tablets.parquet"]!.sha256 = "f".repeat(64);
  expect(() => withheldNotices(index, searchDigest(revised), "P100003")).toThrow(/differs/);
});

test("machine-readable notices use the exact release bytes and require a matching digest", async () => {
  const file = "NOTICES.json";
  const json = JSON.stringify({ format: "cuneiform-notices-1" }) + "\n";
  const dir = await makeRelease(mkdtempSync(join(tmpdir(), "notices-")), (p) => {
    p.extra = { "NOTICE.md": NOTICE_TEXT, [file]: json };
  });
  const release = await readRelease(dir);
  expect(downloadsOf(release.info)).toEqual(expect.arrayContaining(["NOTICE.md", file]));
  expect(new TextDecoder().decode(release.files.get(file))).toBe(json);
  expect(downloadType(file)).toBe("application/json");

  writeFileSync(join(dir, file), json.replace("-1", "-2"));
  await expect(readRelease(dir)).rejects.toThrow(/NOTICES\.json: its SHA-256 differs/);
});

test("the shipped packages come from the emitted files' modules, assets, banners and Vite's inlined preload helper", () => {
  expect(packageOf("C:/x/node_modules/@fontsource/ibm-plex-mono/files/a.woff2")).toBe("@fontsource/ibm-plex-mono");
  expect(packageOf("/x/node_modules/.pnpm/node_modules/hyparquet/src/a.js")).toBe("hyparquet");
  expect(packageOf("\0vite/preload-helper.js")).toBe("vite");
  expect(packageOf("node_modules/@fontsource/public-sans/files/b.woff2")).toBe("@fontsource/public-sans");
  expect(packageOf("/x/src/lib/a.ts")).toBeNull();
  expect(packageOf("src/lib/a.ts")).toBeNull();
  expect(packagesOfOutput({ type: "chunk", modules: { "\0vite/preload-helper.js": {}, "/x/src/a.ts": {} } })).toEqual(new Set(["vite"]));
  expect(packagesOfOutput({ type: "asset", originalFileNames: ["/x/node_modules/@fontsource/public-sans/files/b.woff"], source: new Uint8Array() }))
    .toEqual(new Set(["@fontsource/public-sans"]));
  expect(packagesOfOutput({ type: "asset", originalFileNames: ["node_modules/@fontsource/ibm-plex-mono/files/a.woff2"], source: new Uint8Array() }))
    .toEqual(new Set(["@fontsource/ibm-plex-mono"]));
  expect(packagesOfOutput({ type: "asset", originalFileNames: [], source: "/*! tailwindcss v4.3.5 | MIT License | https://tailwindcss.com */ a{}" }))
    .toEqual(new Set(["tailwindcss"]));
});

test("each shipped package's notice gives its lockfile version, its licence (Vite's core part) and the files it ships in", () => {
  const lock = { packages: { "node_modules/vite": { version: "8.4.1" }, "node_modules/tailwindcss": { version: "4.3.5" } } };
  const licences: Record<string, [string, string]> = {
    vite: ["LICENSE.md", "# Vite core license\nMIT License\n\n# Licenses of bundled dependencies\nrollup ..."],
    tailwindcss: ["LICENSE", "MIT License\n\nCopyright (c) Tailwind Labs, Inc."],
  };
  const text = noticesText(new Map([["vite", new Set(["_astro/s.js"])], ["tailwindcss", new Set(["_astro/l.css"])]]), lock, (n: string) => licences[n] ?? null);
  expect(text).toContain("tailwindcss 4.3.5\nShipped in:\n  _astro/l.css\nLicence (tailwindcss/LICENSE):\n\nMIT License");
  expect(text).toContain("vite 8.4.1\nShipped in:\n  _astro/s.js\nLicence (vite/LICENSE.md):\n\n# Vite core license\nMIT License\n");
  expect(text).not.toContain("rollup");
  expect(() => noticesText(new Map([["hyparquet", new Set(["a.js"])]]), lock, () => ["LICENSE", "MIT"])).toThrow(/no version/);
  expect(() => noticesText(new Map([["vite", new Set(["a.js"])]]), lock, () => null)).toThrow(/no licence file/);
});

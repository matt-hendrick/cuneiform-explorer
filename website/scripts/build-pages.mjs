import { lstatSync } from "node:fs";
import { cp, mkdir, mkdtemp, rename, rm, symlink } from "node:fs/promises";
import { dirname, isAbsolute, join, resolve } from "node:path";
import { loadEnv } from "vite";
import { notices } from "./notices.mjs";
import { assetPrefix } from "./r2.mjs";

async function stageSources(root) {
  // The .ts routes generate only corpus assets and downloads.
  await cp("src/pages", join(root, "src/pages"), {
    recursive: true, filter: file => !file.endsWith(".ts"),
  });
  for (const path of ["components", "layouts", "lib"]) {
    await cp(join("src", path), join(root, "src", path), { recursive: true });
  }
  // Keep original client paths for chunk hashing and the Tailwind source scan.
  for (const path of ["client", "styles"]) {
    await symlink(resolve("src", path), join(root, "src", path), "junction");
  }
  for (const path of ["contracts", "public", "package-lock.json", "../notebook/experiments"]) {
    await cp(path, join(root, path), { recursive: true });
  }
  await symlink(resolve("node_modules"), join(root, "node_modules"), "junction");
}

/** Build from website/. Keep source paths identical for Astro component and bundle hashes.
 * The caller checks links against the combined manifest including the retained data files. */
export async function buildPages({ outDir, origin, assets, downloads }) {
  if (!isAbsolute(outDir) || !assets || !downloads) throw new Error("Expected absolute output and staged IDs");
  const prefix = assetPrefix(assets);
  assetPrefix(downloads);
  const env = loadEnv("production", process.cwd(), "CUNEIFORM_");
  if (!env.CUNEIFORM_RELEASE) throw new Error("Expected CUNEIFORM_RELEASE");
  if (lstatSync(outDir, { throwIfNoEntry: false })) throw new Error("Page output already exists");
  await mkdir(dirname(outDir), { recursive: true });

  const settings = {
    EXPLORER_RELEASE_DIR: resolve(env.CUNEIFORM_RELEASE),
    EXPLORER_READER_DIR: env.CUNEIFORM_READER_DIR && resolve(env.CUNEIFORM_READER_DIR),
    EXPLORER_BROWSER_DIR: env.CUNEIFORM_BROWSER_DIR && resolve(env.CUNEIFORM_BROWSER_DIR),
    EXPLORER_R2_BUILD: assets,
    EXPLORER_ASSET_PREFIX: prefix,
    EXPLORER_DOWNLOAD_ID: downloads,
  };
  const saved = Object.keys(settings).map(key => [key, process.env[key]]);
  const cache = resolve(".astro");
  await mkdir(cache, { recursive: true });
  const work = await mkdtemp(join(cache, "pages-"));
  const root = join(work, "website");
  try {
    await stageSources(root);
    for (const [key, value] of Object.entries(settings)) {
      if (value) process.env[key] = value;
      else delete process.env[key];
    }
    const { build } = await import("astro");
    const { default: tailwind } = await import("@tailwindcss/vite");
    const { default: sitemap } = await import("@astrojs/sitemap");
    await build({
      root, configFile: false, site: origin, trailingSlash: "always", output: "static",
      markdown: { syntaxHighlight: false }, build: { format: "directory" },
      integrations: [sitemap(), notices()],
      vite: { plugins: [tailwind()], cacheDir: join(root, ".vite") },
    });
    const dist = join(root, "dist");
    try {
      await rename(dist, outDir);
    } catch (error) {
      if (error.code !== "EXDEV") throw error;
      await cp(dist, outDir, { recursive: true, force: false, errorOnExist: true });
    }
  } finally {
    for (const [key, value] of saved) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
    await rm(work, { recursive: true, force: true, maxRetries: 3 });
  }
}

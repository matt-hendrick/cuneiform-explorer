// @ts-check
import { existsSync } from "node:fs";
import { join } from "node:path";
import { defineConfig } from "astro/config";
import { loadEnv } from "vite";
import tailwindcss from "@tailwindcss/vite";
import sitemap from "@astrojs/sitemap";
import { devRelease } from "./scripts/dev-release.mjs";
import { pinFiles, assetPrefix } from "./scripts/r2.mjs";
import { linkCheck } from "./scripts/check-links.mjs";
import { notices } from "./scripts/notices.mjs";

// The two settings the site cannot guess, from the environment or .env (see .env.example). A missing one stops the
// build here, before any page is made.
const mode = process.env.NODE_ENV ?? "production";
const env = { ...loadEnv(mode, process.cwd(), ""), ...process.env };
const release = env.CUNEIFORM_RELEASE;
if (!release) throw new Error("CUNEIFORM_RELEASE is not set: point it at a release folder (see README, .env.example)");
if (!existsSync(join(release, "release.json"))) throw new Error(`CUNEIFORM_RELEASE=${release} holds no release.json`);
if (!env.SITE_URL) throw new Error("SITE_URL is not set: the origin the site is served from (see README, .env.example)");
// Keep the original environment intact so a change in .env remains observable.
process.env.EXPLORER_RELEASE_DIR = release;
if (env.CUNEIFORM_READER_DIR === undefined) delete process.env.EXPLORER_READER_DIR;
else process.env.EXPLORER_READER_DIR = env.CUNEIFORM_READER_DIR;

if (env.CUNEIFORM_BROWSER_DIR === undefined) delete process.env.EXPLORER_BROWSER_DIR;
else process.env.EXPLORER_BROWSER_DIR = env.CUNEIFORM_BROWSER_DIR;

const prefix = assetPrefix(process.env.EXPLORER_R2_BUILD);
process.env.EXPLORER_ASSET_PREFIX = prefix;

export default defineConfig({
  site: env.SITE_URL,
  markdown: { syntaxHighlight: false },
  output: "static",
  trailingSlash: "always",
  build: { format: "directory" },
  devToolbar: { enabled: false },
  // The R2 stage checks links as it hashes pages, after Astro releases the corpus.
  integrations: [sitemap(), pinFiles(prefix), notices(), prefix ? [] : linkCheck(), devRelease(release, mode)],
  vite: {
    plugins: [tailwindcss()],
    // Nested checkouts can produce thousands of build events and restart the parent preview.
    server: { watch: { ignored: ["**/.claude/worktrees/**"] } },
  },
});

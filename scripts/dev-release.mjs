// @ts-check
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { loadEnv } from "vite";

// Check before routing: search, concordance and static path props have independent caches.
// Compare manifest bytes, including all file digests, even for a rebuild under the same name.
/** @param {string} dir @param {() => string | undefined} configured */
export function releaseChanged(dir, configured) {
  const manifest = join(dir, "release.json");
  const loaded = readFileSync(manifest);
  let stale = false;
  return () => {
    try {
      stale ||= configured() !== dir || !loaded.equals(readFileSync(manifest));
    } catch {
      stale = true;
    }
    return stale;
  };
}

/** @param {string} dir @param {string} mode @returns {import("astro").AstroIntegration} */
export function devRelease(dir, mode) {
  return {
    name: "dev-release",
    hooks: {
      "astro:config:setup": ({ command, updateConfig }) => {
        // Astro treats downloads/[release]/[file] as a page-like path, even for ZIPs.
        // Match the static files' slashless URLs in dev without changing built page URLs.
        if (command === "dev") updateConfig({ trailingSlash: "ignore" });
      },
      "astro:server:setup": ({ server }) => {
        const stale = releaseChanged(dir, () => loadEnv(mode, process.cwd(), "CUNEIFORM_RELEASE").CUNEIFORM_RELEASE);
        server.middlewares.use((_req, res, next) => {
          res.setHeader("Cache-Control", "no-store");
          if (!stale()) return next();
          res.writeHead(503, { "Content-Type": "text/plain; charset=utf-8" });
          res.end("The release changed or is unavailable. Check CUNEIFORM_RELEASE and release.json, restart npm run dev and reload the page.");
        });
      },
    },
  };
}

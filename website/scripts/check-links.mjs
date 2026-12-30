// Checks that every internal link and asset reference in a built site points at a file that exists, and that every
// fragment link names an id on the page it points to. Runs at the end of `astro build` (astro.config.mjs) and on its own:
// node scripts/check-links.mjs [dist].
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const ATTR = /\s(?:href|src)="([^"]*)"|\ssrcset="([^"]*)"/g;
const ORIGIN = "http://site.invalid";

function htmlFiles(dir) {
  const out = [];
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const name = entry.name;
    const path = join(dir, name);
    if (entry.isDirectory()) out.push(...htmlFiles(path));
    else if (name.endsWith(".html")) out.push(path);
  }
  return out;
}

function targetExists(root, pathname) {
  const file = join(root, decodeURIComponent(pathname));
  if (pathname.endsWith("/")) return existsSync(join(file, "index.html"));
  return existsSync(file) && statSync(file).isFile();
}

// Ignore JavaScript strings that contain markup. Keep the opening tag to check its src.
function markup(html) {
  return html.replace(/(<script\b[^>]*>)[\s\S]*?<\/script\s*>/gi, "$1</script>");
}

export const idsOf = (html) => new Set([...html.matchAll(/\sid="([^"]+)"/g)].map((m) => m[1]));

/** Whether URL, a link on PAGE (whose ids are IDS), resolves; OTHER(file) gives another page's ids. */
function resolves(root, page, ids, url, other, retained, exists) {
  if (url.startsWith("#")) return url.length === 1 || ids.has(decodeURIComponent(url.slice(1)));
  const resolved = new URL(url, ORIGIN + page);
  if (resolved.origin !== ORIGIN) return true;
  if (!exists(resolved.pathname)) {
    const file = decodeURIComponent(resolved.pathname).slice(1);
    return retained?.has(file.endsWith("/") || !file ? file + "index.html" : file) ?? false;
  }
  if (resolved.hash.length <= 1 || !resolved.pathname.endsWith("/")) return true;
  // Tablet links with a hit query often point back to a line on the current page.
  const fragment = decodeURIComponent(resolved.hash.slice(1));
  if (resolved.pathname === page) return ids.has(fragment);
  return other(join(root, decodeURIComponent(resolved.pathname), "index.html")).has(fragment);
}

/** Share target lookups across pages, whether supplied by Astro or the staging pass. */
export function linkChecker(root, retained, inventory, compact = false) {
  const broken = [];
  const targets = new Map();
  const exists = (path) => {
    if (inventory) return inventory.has(decodeURIComponent(path).slice(1) + (path.endsWith("/") ? "index.html" : ""));
    if (!targets.has(path)) targets.set(path, targetExists(root, path));
    return targets.get(path);
  };
  const pageIds = new Map(); // other pages' ids, read when a link names a fragment on them
  const other = (file) => {
    if (!pageIds.has(file)) pageIds.set(file, idsOf(markup(readFileSync(file, "utf8"))));
    return pageIds.get(file);
  };
  function check(file, text) {
    const html = markup(text);
    const page = "/" + relative(root, file).replaceAll("\\", "/").replace(/index\.html$/, "");
    const ids = idsOf(html);
    // A later page may link here while the plain HTML is being replaced by gzip.
    if (compact) pageIds.set(file, ids);
    for (const match of html.matchAll(ATTR)) {
      const urls = match[1] !== undefined ? [match[1]] : match[2].split(",").map((s) => s.trim().split(/\s+/)[0]);
      for (const raw of urls) {
        const url = raw.replaceAll("&amp;", "&");
        if (!url || /^(?:mailto:|tel:|data:|javascript:)/i.test(url)) continue;
        if (!resolves(root, page, ids, url, other, retained, exists)) broken.push(`${page}: ${url}`);
      }
    }
  }
  return { check, broken };
}

export function findBrokenLinks(root, retained, scope = "") {
  const { check, broken } = linkChecker(root, retained);
  for (const file of htmlFiles(join(root, scope))) check(file, readFileSync(file, "utf8"));
  return broken;
}

/** Astro integration: fail the build when a link is broken. */
export function linkCheck() {
  return {
    name: "link-check",
    hooks: {
      "astro:build:done": ({ dir, logger }) => {
        const broken = findBrokenLinks(fileURLToPath(dir));
        if (broken.length) throw new Error(`Broken internal links:\n  ${broken.slice(0, 50).join("\n  ")}`);
        logger.info("All internal links resolve.");
      },
    },
  };
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const root = resolve(process.argv[2] ?? "dist");
  const broken = findBrokenLinks(root);
  if (broken.length) {
    console.error(`Broken internal links in ${root}:\n  ${broken.join("\n  ")}`);
    process.exit(1);
  }
  console.log(`All internal links in ${root} resolve.`);
}

// Lists the facts still to be supplied in a built site: every <mark data-tbd> (src/components/Tbd.astro). The build
// reports them (astro.config.mjs); `npm run check:tbd` fails while any remain, so a release cannot ship with one
// unnoticed. Run after `astro build`: node scripts/check-tbd.mjs [dist]
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const MARK = /<mark\b[^>]*\sdata-tbd\b[^>]*>([\s\S]*?)<\/mark>/g;

function htmlFiles(dir) {
  const out = [];
  for (const name of readdirSync(dir)) {
    const path = join(dir, name);
    if (statSync(path).isDirectory()) out.push(...htmlFiles(path));
    else if (name.endsWith(".html")) out.push(path);
  }
  return out;
}

/** [page, text] for every placeholder in the built site in ROOT, in page order. */
export function findPlaceholders(root) {
  const out = [];
  for (const file of htmlFiles(root).sort()) {
    const page = "/" + relative(root, file).replaceAll("\\", "/").replace(/index\.html$/, "");
    for (const m of readFileSync(file, "utf8").matchAll(MARK)) out.push([page, m[1].replace(/<[^>]+>/g, "").replace(/\s+/g, " ").trim()]);
  }
  return out;
}

function summary(found) {
  const pages = new Map();
  for (const [page] of found) pages.set(page, (pages.get(page) ?? 0) + 1);
  return [...pages].map(([page, n]) => `${page} ${n}`).join(", ");
}

/** Astro integration: report the placeholders at the end of the build. */
export function placeholderReport() {
  return {
    name: "placeholders",
    hooks: {
      "astro:build:done": ({ dir, logger }) => {
        const found = findPlaceholders(fileURLToPath(dir));
        if (found.length) logger.warn(`${found.length} TBD placeholders (npm run check:tbd lists them): ${summary(found)}`);
      },
    },
  };
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const found = findPlaceholders(resolve(process.argv[2] ?? "dist"));
  for (const [page, text] of found) console.log(`${page}: ${text}`);
  if (found.length) {
    console.error(`${found.length} TBD placeholders remain.`);
    process.exit(1);
  }
  console.log("No TBD placeholders.");
}

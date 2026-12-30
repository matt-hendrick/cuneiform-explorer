import { decodeHtml } from "./stage-html.mjs";
import { cp, mkdir, mkdtemp, readFile, readdir, rm, writeFile } from "node:fs/promises";
import { isAbsolute, join, resolve } from "node:path";

/** Keep the release metadata and links without loading the corpus.
 * @param {string} html
 * @param {string} origin
 */
export function researchFooter(html, origin) {
  const url = new URL("/research/", origin).href;
  if (!html.includes(`<link rel="canonical" href="${url}"`)) {
    throw new Error("The staged research page has a different origin");
  }
  const footers = html.match(/<footer\b[^>]*>[\s\S]*?<\/footer>/g);
  if (footers?.length !== 1 || !footers[0].includes('href="/release/"') || !footers[0].includes("<time ")) {
    throw new Error("Expected one staged release footer");
  }
  return footers[0];
}

async function prepare(root, previous, origin, guide, single) {
  // Vite resolves routes under pages/ only. For Guide keep all the class names visible to Tailwind.
  await cp("src", join(root, "src"), { recursive: true,
    filter: name => resolve(name) !== resolve("src/pages") });
  const routes = guide ? ["index.astro", "guide"] : ["research", "research.astro"];
  const source = single === "read" ? "read" : single + ".astro";
  for (const page of single ? [source] : routes) {
    await cp(join("src/pages", page), join(root, "src/pages", page), { recursive: true });
  }
  if (guide) {
    process.env.EXPLORER_RELEASE_DIR = resolve(guide.release);
    if (guide.reader) process.env.EXPLORER_READER_DIR = resolve(guide.reader);
    else delete process.env.EXPLORER_READER_DIR;
    if (guide.browser) process.env.EXPLORER_BROWSER_DIR = resolve(guide.browser);
    else delete process.env.EXPLORER_BROWSER_DIR;
    await cp("contracts", join(root, "contracts"), { recursive: true });
    await cp("src/pages", join(root, "src/classes"), { recursive: true });
  } else {
    await cp("../notebook/experiments", join(root, "../notebook/experiments"), { recursive: true });
    const html = decodeHtml(await readFile(join(previous, "site/research/index.html"))).toString("utf8");
    const footer = researchFooter(html, origin);
    await writeFile(join(root, "src/components/SiteFooter.astro"),
      `---\nconst footer = ${JSON.stringify(footer)};\n---\n<Fragment set:html={footer} />\n`);
  }
}

/** Run from website/. Research can reuse the existing footer without reading the corpus. */
export async function buildResearch({ outDir, previous, origin, assetPrefix, assets, downloads, guide = null, page = null }) {
  if (!isAbsolute(outDir) || !/^\/assets\/[a-z0-9][a-z0-9_-]{0,63}$/.test(assetPrefix)) {
    throw new Error("Expected an absolute output directory and staged asset prefix");
  }
  await mkdir(outDir, { recursive: true });
  if ((await readdir(outDir)).length) throw new Error("Scoped output must be empty");

  const cache = resolve(".astro");
  await mkdir(cache, { recursive: true });
  const work = await mkdtemp(join(cache, "scope-"));
  const root = join(work, "website");
  const keys = ["EXPLORER_R2_BUILD", "EXPLORER_DOWNLOAD_ID", "EXPLORER_ASSET_PREFIX", "EXPLORER_RELEASE_DIR", "EXPLORER_READER_DIR", "EXPLORER_BROWSER_DIR"];
  const saved = keys.map(key => [key, process.env[key]]);
  try {
    await prepare(root, previous, origin, guide, page);
    process.env.EXPLORER_R2_BUILD = assets;
    process.env.EXPLORER_DOWNLOAD_ID = downloads;
    const { build } = await import("astro");
    const { default: tailwind } = await import("@tailwindcss/vite");
    process.env.EXPLORER_ASSET_PREFIX = assetPrefix;
    await build({
      root, configFile: false, site: origin, trailingSlash: "always", output: "static",
      markdown: { syntaxHighlight: false }, build: { format: "directory" },
      vite: { plugins: [tailwind()], cacheDir: join(root, ".vite") },
    });
    const dist = join(root, "dist");
    const files = await readdir(dist);
    const routes = page ? [page === "index" ? "index.html" : page] : guide ? ["guide", "index.html"] : ["research"];
    if (routes.some(r => !files.includes(r)) || files.some(f => f !== "_astro" && !routes.includes(f))) {
      throw new Error("Unexpected scoped build output: " + files.join(", "));
    }
    await cp(dist, outDir, { recursive: true });
  } finally {
    for (const [key,value] of saved) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
    await rm(work, { recursive: true, force: true, maxRetries: 3 });
  }
}

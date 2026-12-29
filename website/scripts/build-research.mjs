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

/** Run from website/. Build just the research routes and their hashed CSS and JS. */
export async function buildResearch({ outDir, previous, origin, assetPrefix }) {
  if (!isAbsolute(outDir) || !/^\/assets\/[a-z0-9][a-z0-9_-]{0,63}$/.test(assetPrefix)) {
    throw new Error("Expected an absolute output directory and staged asset prefix");
  }
  const html = await readFile(join(previous, "site/research/index.html"), "utf8");
  const footer = researchFooter(html, origin);
  await mkdir(outDir, { recursive: true });
  if ((await readdir(outDir)).length) throw new Error("Research output must be empty");

  const cache = resolve(".astro");
  await mkdir(cache, { recursive: true });
  const work = await mkdtemp(join(cache, "research-"));
  const root = join(work, "website");
  const saved = process.env.EXPLORER_ASSET_PREFIX;
  try {
    // Mirror relative imports and Markdown globs. Other Astro pages must never run.
    await cp("src", join(root, "src"), { recursive: true,
      filter: name => resolve(name) !== resolve("src/pages") });
    for (const page of ["research", "research.astro"]) {
      await cp(join("src/pages", page), join(root, "src/pages", page), { recursive: true });
    }
    await cp("../notebook/experiments", join(work, "notebook/experiments"), { recursive: true });
    await writeFile(join(root, "src/components/SiteFooter.astro"),
      `---\nconst footer = ${JSON.stringify(footer)};\n---\n<Fragment set:html={footer} />\n`);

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
    if (!files.includes("research") || files.some(file => !["research", "_astro"].includes(file))) {
      throw new Error("Unexpected research build output: " + files.join(", "));
    }
    await cp(dist, outDir, { recursive: true });
  } finally {
    if (saved === undefined) delete process.env.EXPLORER_ASSET_PREFIX;
    else process.env.EXPLORER_ASSET_PREFIX = saved;
    await rm(work, { recursive: true, force: true, maxRetries: 3 });
  }
}

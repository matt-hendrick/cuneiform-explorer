// @ts-check
// The notices for the third-party code and fonts this site ships, written from the build itself (astro.config.mjs):
// a Vite plugin records, for every file each build emits, the packages its modules and assets come from (Vite's own
// preload helper, which it inlines without a banner, counts as Vite); at the end of the build the files that are in
// dist/ name the packages shipped, and THIRD-PARTY-NOTICES.txt gives each one's name, version (package-lock.json),
// licence text (the package's own licence file) and the shipped files. A shipped package without a version in the
// lockfile or a licence file stops the build.
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

/**
 * @typedef {{ type: "chunk", modules?: Record<string, unknown> }
 *   | { type: "asset", originalFileNames?: readonly string[], source?: string | Uint8Array }} Output
 * @typedef {{ packages?: Record<string, { version?: string }> }} Lock
 * @typedef {(name: string) => [string, string] | null} ReadLicence
 */

export const NOTICES_FILE = "THIRD-PARTY-NOTICES.txt";
const PRELOAD_HELPER = "vite/preload-helper";
/** @type {[RegExp, string][]} licence banners that name a package no module of the output names */
const BANNERS = [[/\/\*! tailwindcss v[^*]*\*\//, "tailwindcss"]];
// Vite's licence file also lists the licences of the dependencies bundled into Vite itself, which are build tools
// and never reach the site: its core licence is the part that applies to the helper it inlines.
/** @type {Record<string, string>} */
const CORE_ONLY = { vite: "# Licenses of bundled dependencies" };

/** The package an id or path under node_modules belongs to ("@scope/name" or "name"), or null. Asset paths are
 * relative to the project root ("node_modules/@fontsource/..." after a clean install inside the checkout).
 * @param {string} id @returns {string | null} */
export function packageOf(id) {
  if (id.includes(PRELOAD_HELPER)) return "vite";
  const parts = ("/" + id.replaceAll("\\", "/")).split("/node_modules/");
  if (parts.length < 2) return null;
  const [first = "", second = ""] = (parts.at(-1) ?? "").split("/");
  return first.startsWith("@") ? `${first}/${second}` : first || null;
}

/** The packages of one emitted file: its modules' ids (a chunk) or its original files (an asset), and the licence
 * banners in an asset's text (Tailwind's generated CSS names no module of the package).
 * @param {Output} output @returns {Set<string>} */
export function packagesOfOutput(output) {
  const ids = output.type === "chunk" ? Object.keys(output.modules ?? {}) : (output.originalFileNames ?? []);
  /** @type {Set<string>} */
  const out = new Set();
  for (const id of ids) {
    const p = packageOf(id);
    if (p !== null) out.add(p);
  }
  if (output.type === "asset" && typeof output.source === "string") {
    for (const [re, name] of BANNERS) if (re.test(output.source)) out.add(name);
  }
  return out;
}

/** The notices text for SHIPPED (package -> the shipped files from it): each package's name, version (LOCK, the
 * parsed package-lock.json), licence text (READ(package) gives [file name, text] or null) and files.
 * @param {Map<string, Set<string>>} shipped @param {Lock} lock @param {ReadLicence} read @returns {string} */
export function noticesText(shipped, lock, read) {
  const blocks = [...shipped.entries()].sort(([a], [b]) => a.localeCompare(b)).map(([name, files]) => {
    const version = lock.packages?.[`node_modules/${name}`]?.version;
    if (!version) throw new Error(`${name} ships in the site but package-lock.json gives no version for it`);
    const licence = read(name);
    if (!licence) throw new Error(`${name} ${version} ships in the site but has no licence file`);
    const [file, text] = licence;
    const cut = CORE_ONLY[name];
    const body = (cut && text.includes(cut) ? text.slice(0, text.indexOf(cut)) : text).trim();
    const list = [...files].sort().map((f) => `  ${f}`).join("\n");
    return `${name} ${version}\nShipped in:\n${list}\nLicence (${name}/${file}):\n\n${body}\n`;
  });
  return "Third-party code and fonts shipped in this site, with their licences.\n\n" + blocks.join("\n" + "=".repeat(78) + "\n\n");
}

/** A package's licence file under NODE_MODULES: [name, text], or null.
 * @param {string} nodeModules @param {string} name @returns {[string, string] | null} */
export function licenceFile(nodeModules, name) {
  for (const file of ["LICENSE", "LICENSE.md", "LICENSE.txt", "LICENCE", "license", "license.md"]) {
    const path = join(nodeModules, name, file);
    if (existsSync(path)) return [file, readFileSync(path, "utf8")];
  }
  return null;
}

/** @returns {import("astro").AstroIntegration} */
export function notices() {
  /** @type {Map<string, Set<string>>} emitted file -> its packages */
  const emitted = new Map();
  let root = "";
  return {
    name: "third-party-notices",
    hooks: {
      "astro:config:setup": ({ config, updateConfig }) => {
        root = fileURLToPath(config.root);
        updateConfig({
          vite: {
            plugins: [{
              name: "third-party-notices",
              apply: "build",
              generateBundle(_options, bundle) {
                for (const [file, output] of Object.entries(bundle)) {
                  const p = packagesOfOutput(/** @type {Output} */ (output));
                  if (p.size) emitted.set(file, new Set([...(emitted.get(file) ?? []), ...p]));
                }
              },
            }],
          },
        });
      },
      "astro:build:done": ({ dir, logger }) => {
        const dist = fileURLToPath(dir);
        /** @type {Map<string, Set<string>>} */
        const shipped = new Map();
        for (const [file, packages] of emitted) {
          if (!existsSync(join(dist, file))) continue; // a server-only module: not in the site
          for (const p of packages) shipped.set(p, new Set([...(shipped.get(p) ?? []), file]));
        }
        const lock = /** @type {Lock} */ (JSON.parse(readFileSync(join(root, "package-lock.json"), "utf8")));
        const read = /** @type {ReadLicence} */ ((name) => licenceFile(join(root, "node_modules"), name));
        writeFileSync(join(dist, NOTICES_FILE), noticesText(shipped, lock, read));
        logger.info(`${NOTICES_FILE}: ${[...shipped.keys()].sort().join(", ") || "no third-party code"}`);
      },
    },
  };
}

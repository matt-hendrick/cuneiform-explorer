import { mkdirSync, readdirSync, renameSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

export function assetPrefix(id) {
  if (id === undefined) return "";
  if (!/^[a-z0-9][a-z0-9_-]{0,63}$/.test(id)) throw new Error("Invalid R2 build ID");
  return "/assets/" + id;
}

// Keep the normal preview tree and move lazy reads before Astro verifies internal links.
export function pinFiles(prefix) {
  return {
    name: "pin-files",
    hooks: {
      "astro:build:done": ({ dir }) => {
        if (!prefix) return;
        const root = fileURLToPath(dir);
        const target = join(root, prefix);
        mkdirSync(join(target, "data"), { recursive: true });
        mkdirSync(join(target, "tablets"));
        for (const folder of ["search", "signgrams"]) {
          renameSync(join(root, "data", folder), join(target, "data", folder));
        }
        for (const file of readdirSync(join(root, "tablets"))) {
          if (file.endsWith(".atf")) renameSync(join(root, "tablets", file), join(target, "tablets", file));
        }
      },
    },
  };
}

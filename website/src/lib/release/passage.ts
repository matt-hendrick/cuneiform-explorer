import { createHash } from "node:crypto";
import type { ReleaseInfo } from "./types";
import type { PassageIdentity } from "../passage-link";

// Bind links to the released readings and attribution, independently of the
// site's current representation of a witness or the order of its JSON keys.
export function passageIdentity(info: Pick<ReleaseInfo, "release" | "files">): PassageIdentity {
  const hash = createHash("sha256");
  for (const table of ["tablets", "lines", "words"]) hash.update(info.files[`${table}.parquet`]!.sha256);
  return { release: info.release, source: hash.digest("hex") };
}

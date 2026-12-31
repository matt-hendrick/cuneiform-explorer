// sign-values.json: the written values an edited reading can use, for "Find similar texts" on the edit page.
import { parseEdition } from "../atf";
import { editionLines, signValues } from "../atf-signs";
import { getSite } from "../release/model";
import { signNames } from "./build";

let built: Promise<Record<string, string | null>> | undefined;

async function make() {
  const { release, tablets } = await getSite();
  const pairs: [string, string[]][] = [];
  for (const [id, tablet] of tablets) {
    if (!tablet.edition) continue;
    const { readings } = parseEdition(tablet.edition.atf, id, tablet.edition.lines);
    const lines = editionLines(readings, tablet.lines);
    if (!lines) throw new Error(`The edition of ${id} does not match its photo reading line by line.`);
    readings.forEach((r, i) => pairs.push([r.original, lines[i]!.signs]));
  }
  const values = signValues(release.tables["signkeys.parquet"], new Set(signNames(release)), pairs);
  return Object.fromEntries([...values].sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0)));
}

export function signValuesFile() {
  built ??= make();
  return built;
}

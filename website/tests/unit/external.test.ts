import { createHash } from "node:crypto";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test } from "vitest";
import { downloadsOf } from "../../src/lib/downloads";
import { EXTERNAL, externalEditions } from "../../src/lib/release/external";
import { readRelease } from "../../src/lib/release/read";
import { catalogRows } from "../../src/lib/search/build";
import { makeRelease } from "../fixture";

test("external editions identify sources without changing which records are searchable", async () => {
  const dir = () => mkdtempSync(join(tmpdir(), "source-links-"));
  const base = await readRelease(await makeRelease(dir()));
  const id = "P100001";
  const oracc = { id, source: "ORACC", url: "https://oracc.museum.upenn.edu/dcclt/nineveh/P100001/html" };
  const data = JSON.stringify([oracc,
    { id, source: "BDTNS", url: "https://bdtns.cesga.es/catalogo_directo_new.php?numBDTS=026768" },
    { id, source: "eBL", url: "https://www.ebl.lmu.de/fragmentarium/K.10724" },
  ]);
  const entry = { bytes: data.length, sha256: createHash("sha256").update(data).digest("hex"), rows: 3 };
  const release = await readRelease(await makeRelease(dir(), p => {
    p.extra = { [EXTERNAL]: data };
    p.info.files[EXTERNAL] = entry;
  }));
  expect(downloadsOf(release.info)).toContain(EXTERNAL);
  expect(release.external?.get(id)?.map(e => e.label)).toEqual(["ORACC · dcclt/nineveh", "BDTNS 026768", "eBL K.10724"]);
  expect(catalogRows(release)).toEqual(catalogRows(base));
  const parse = (s: string) => externalEditions(new TextEncoder().encode(s), entry, release.tables["tablets.parquet"]);
  for (const invalid of [data.replace("P100001/html", "P100002/html"), data.replace("www.ebl.lmu.de", "www.ebl.lmu.de.example"),
    data.replace("https:", "http:"), data.replace("P100001", "P999999"), data.replace("BDTNS", "eBL"),
    JSON.stringify([oracc, oracc, oracc]), "[]", "{"]) {
    expect(() => parse(invalid)).toThrow(/edition-links/);
  }
});

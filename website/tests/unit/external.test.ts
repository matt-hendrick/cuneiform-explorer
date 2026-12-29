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
import { buildSite } from "../../src/lib/release/model";
import { withheldIndex, withheldNotices } from "../../src/lib/search/withheld";
import { inspectable } from "../../src/lib/photo-coverage";

test("a misidentified photo leaves its catalogue editions available only through the withheld ID", async () => {
  const id = "P100003";
  const links = ["dccmt", "tcma/assur"].map(project => ({
    id, source: "ORACC", url: `https://oracc.museum.upenn.edu/${project}/${id}/html`,
  }));
  const data = JSON.stringify(links);
  const entry = { bytes: data.length, sha256: createHash("sha256").update(data).digest("hex"), rows: links.length };
  const reason = "The photograph shows a different tablet.";
  const release = await readRelease(await makeRelease(mkdtempSync(join(tmpdir(), "wrong-photo-")), p => {
    p.tables["tablets.parquet"][2]!.withheld = "wrong_object";
    p.info.periods.ur3!.coverage.withheld = { wrong_object: 1 };
    p.info.withheld_reasons = { wrong_object: reason };
    p.extra = { [EXTERNAL]: data };
    p.info.files[EXTERNAL] = entry;
  }));
  const site = buildSite(release);
  const tablet = site.withheld[0]!;
  expect(inspectable(tablet)).toBe(false);
  expect(site.tablets.has(id)).toBe(false);
  expect(catalogRows(release).some(row => row.id === id)).toBe(false);
  const notices = withheldNotices(withheldIndex(site), release.manifestSha256, id);
  expect(notices).toMatchObject([{ id, href: "/withheld/wrong-object/#P100003", reason }]);
  expect(notices[0]!.editions?.map(e => e.url)).toEqual(links.map(e => e.url));
  for (const other of [{ ...tablet, withheld: "no_lines" }, { ...tablet, edited: true }]) {
    expect(() => externalEditions(new TextEncoder().encode(data), entry, [other])).toThrow(/edition-links/);
  }
});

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

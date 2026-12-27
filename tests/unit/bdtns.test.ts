import { createHash } from "node:crypto";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test } from "vitest";
import { downloadsOf } from "../../src/lib/downloads";
import { BDTNS, BDTNS_EDITED, bdtnsLinks, editedBdtnsLinks } from "../../src/lib/release/bdtns";
import { buildNameChunks, catalogueHelp, catalogRows } from "../../src/lib/search/build";
import { bdtnsUrl } from "../../src/lib/search/catalogue-link";
import { readRelease } from "../../src/lib/release/read";
import { makeRelease } from "../fixture";

test("BDTNS catalogue links preserve leading zeroes and leave the edition index alone", async () => {
  const dir = () => mkdtempSync(join(tmpdir(), "bdtns-"));
  const base = await readRelease(await makeRelease(dir()));
  expect(base.bdtns.size).toBe(0);
  expect(base.editedBdtns.size).toBe(0);
  expect(catalogueHelp(base)).not.toContain("BDTNS");
  const data = '[{"id":"P100001","bdtns":"026768"}]';
  const entry = { bytes: data.length, sha256: createHash("sha256").update(data).digest("hex"), rows: 1 };
  const release = await readRelease(await makeRelease(dir(), p => {
    p.extra = { [BDTNS]: data };
    p.info.files[BDTNS] = entry;
  }));
  expect(downloadsOf(release.info)).toContain(BDTNS);
  expect([...release.bdtns]).toEqual([["P100001", "026768"]]);
  expect(bdtnsUrl(release.bdtns.get("P100001")!)).toBe("https://bdtns.cesga.es/catalogo_directo_new.php?numBDTS=026768");
  expect(release.info.edited).toEqual(base.info.edited);
  const tablets = release.tables["tablets.parquet"];
  const parse = (s: string, rows = 1) => bdtnsLinks(new TextEncoder().encode(s), { ...entry, rows }, tablets);
  for (const bad of ["26768", "000000", "01/234"]) expect(() => parse(data.replace("026768", bad))).toThrow(/bdtns/);
  expect(() => parse(data.replace("P100001", "P999999"))).toThrow(/bdtns/);
  expect(() => parse(data.slice(0, -1) + ',{"id":"P100002","bdtns":"026768"}]', 2)).toThrow(/bdtns/);
});

test("edited catalogue links require an exact edition group and preserve its indexed source", async () => {
  const data = '[{"id":"P200001","bdtns":"015742"}]';
  const entry = { bytes: data.length, sha256: createHash("sha256").update(data).digest("hex"), rows: 1 };
  const release = await readRelease(await makeRelease(mkdtempSync(join(tmpdir(), "bdtns-")), p => {
    p.tables["edited.parquet"].find(e => e.tid === 4)!.edition = "cdli:P200001";
    p.extra = { [BDTNS_EDITED]: data };
    p.info.files[BDTNS_EDITED] = entry;
  }));
  expect(downloadsOf(release.info)).toContain(BDTNS_EDITED);
  expect(catalogueHelp(release)).toContain("BDTNS 015742");
  const names = buildNameChunks(catalogRows(release)).get(0)!["4"]!;
  expect([names[0], names[4], names[8]]).toEqual(["BM.1", "https://ebl.invalid/BM.1", "015742"]);
  const edited = release.tables["edited.parquet"];
  const parse = (id: string, number: string) => editedBdtnsLinks(new TextEncoder().encode(data), entry, edited, new Map([[id, number]]));
  expect(parse("P200001", "015742").size).toBe(1);
  expect(() => parse("P200002", "015742")).toThrow(/conflicting BDTNS/);
  expect(() => parse("P200001", "015743")).toThrow(/conflicting CDLI/);
  edited.find(e => e.tid === 4)!.edition = "ebl:BM.1";
  expect(() => parse("P200001", "015742")).toThrow(/bdtns-edited/);
});

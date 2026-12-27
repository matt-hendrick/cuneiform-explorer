import { createHash } from "node:crypto";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test } from "vitest";
import { downloadsOf } from "../../src/lib/downloads";
import { BDTNS, bdtnsLinks } from "../../src/lib/release/bdtns";
import { readRelease } from "../../src/lib/release/read";
import { makeRelease } from "../fixture";

test("BDTNS catalogue links preserve leading zeroes and leave the edition index alone", async () => {
  const dir = () => mkdtempSync(join(tmpdir(), "bdtns-"));
  const base = await readRelease(await makeRelease(dir()));
  expect(base.bdtns.size).toBe(0);
  const data = '[{"id":"P100001","bdtns":"026768"}]';
  const entry = { bytes: data.length, sha256: createHash("sha256").update(data).digest("hex"), rows: 1 };
  const release = await readRelease(await makeRelease(dir(), p => {
    p.extra = { [BDTNS]: data };
    p.info.files[BDTNS] = entry;
  }));
  expect(downloadsOf(release.info)).toContain(BDTNS);
  expect([...release.bdtns]).toEqual([["P100001", "026768"]]);
  expect(release.info.edited).toEqual(base.info.edited);
  const tablets = release.tables["tablets.parquet"];
  const parse = (s: string, rows = 1) => bdtnsLinks(new TextEncoder().encode(s), { ...entry, rows }, tablets);
  for (const bad of ["26768", "000000", "01/234"]) expect(() => parse(data.replace("026768", bad))).toThrow(/bdtns/);
  expect(() => parse(data.replace("P100001", "P999999"))).toThrow(/bdtns/);
  expect(() => parse(data.slice(0, -1) + ',{"id":"P100002","bdtns":"026768"}]', 2)).toThrow(/bdtns/);
});

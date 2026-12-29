import { createHash } from "node:crypto";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test } from "vitest";
import { downloadsOf } from "../../src/lib/downloads";
import { CATALOGUE_VIEWS as file, catalogueViews } from "../../src/lib/release/catalogue-views";
import { readRelease } from "../../src/lib/release/read";
import { makeRelease } from "../fixture";

const fresh = () => mkdtempSync(join(tmpdir(), "views-"));
const data = '[["P100001",["RTI","drawing"]],["P100002",["model"]]]';
const entry = { bytes: data.length, sha256: createHash("sha256").update(data).digest("hex"), rows: 2 };

test("only listed catalogue views accompany the existing main and detail photo pages", async () => {
  const legacy = await makeRelease(fresh());
  writeFileSync(join(legacy, file), data);
  const old = await readRelease(legacy);
  expect(old.catalogueViews.size).toBe(0);
  expect(downloadsOf(old.info)).not.toContain(file);
  const dir = await makeRelease(fresh(), (p) => {
    for (const [i, tablet] of p.tables["tablets.parquet"].slice(0, 2).entries()) {
      tablet.photo_page_url = `https://cdli.earth/artifacts/${100001 + i}`;
      tablet.photo_url = `https://cdli.earth/dl/photo/P${100001 + i}${i ? "_d" : ""}.jpg`;
      tablet.photo_credit = "Test photographer";
    }
    p.extra = { [file]: data };
    p.info.files[file] = entry;
  });
  const release = await readRelease(dir);
  expect(downloadsOf(release.info)).toContain(file);
  expect([...release.catalogueViews]).toEqual([
    ["P100001", "a relightable view (RTI) and a drawing"],
    ["P100002", "a 3D model"],
  ]);
  writeFileSync(join(dir, file), data.replace("P100001", "P100009"));
  await expect(readRelease(dir)).rejects.toThrow(/catalogue-views.*SHA-256/);
});

test("a declared catalogue cue requires sorted unique IDs and roles, and the credited photo of that draft", async () => {
  const [first, second] = (await readRelease(await makeRelease(fresh()))).tables["tablets.parquet"];
  const one = { ...first!, photo_page_url: "https://cdli.earth/artifacts/100001", photo_url: "https://cdli.earth/dl/photo/P100001.jpg" };
  const two = { ...second!, photo_page_url: "https://cdli.earth/artifacts/100002", photo_url: "https://cdli.earth/dl/photo/P100002.jpg", photo_credit: "Test" };
  const check = (text: string, row = one, rows = 2) => catalogueViews(new TextEncoder().encode(text), { ...entry, rows }, [row, two]);
  expect(() => check("{")).toThrow(/JSON/);
  expect(() => check(data, one, 1)).toThrow(/count/);
  for (const [match, replacement] of [
    ["P100001", "P100002"], ["P100001", "P999999"], ["P100001", "p100001"],
    ['"RTI","drawing"', '"drawing","RTI"'], ['"RTI","drawing"', '"RTI","RTI"'], ['"model"', ""], ['"model"', '"seal"'],
  ] as const) expect(() => check(data.replace(match, replacement))).toThrow(/catalogue-views/);
  for (const edit of [
    { photo_url: one.photo_url.replace(".jpg", "_e.jpg") }, { photo_url: two.photo_url },
    { photo_page_url: two.photo_page_url }, { photo_source: "eBL" }, { photo_credit: "" },
    { photo_credit: "Photo via CDLI" }, { status: "withheld" },
  ] as const) expect(() => check(data, { ...one, ...edit })).toThrow(/credited CDLI/);
});

import { expect, test } from "vitest";
import { editionLines, lineSigns, onlyInRevision, searchLines, signValues } from "../../src/lib/atf-signs";

const names = new Set(["MU", "USZ", "SA", "AN", "DISZ", "MIN", "2(DISZ)", "HI", "DIN", "KI", "DU", "|ME.U.U.U|"]);
const readings = [
  { reading: "mu", sign: "MU" }, { reading: "usz", sign: "USZ" }, { reading: "sa", sign: "SA" }, { reading: "d", sign: "AN" },
  { reading: "ki", sign: "KI" }, { reading: "hi", sign: "DIN" }, { reading: "2(disz)", sign: "2(DISZ)" },
  { reading: "1(disz)", sign: "1(DISZ)" }, { reading: "mesz", sign: "|ME.U.U.U|" },
];

test("the sign list leaves open numerals and values that name another sign; photo readings settle their own", () => {
  const values = signValues(readings, names, [
    ["2(disz) mu", ["MIN", "MU"]],
    ["1(disz) ki", ["DISZ", "KI"]], ["1(disz) ki", ["AN", "KI"]],
    ["mu usz", ["MU"]], // graphemes and signs do not line up: ignored
  ]);
  expect(values.get("2(disz)")).toBe("MIN");
  expect(values.get("1(disz)")).toBeNull();
  expect(values.get("hi")).toBeNull();
  expect(values.get("mu")).toBe("MU");
  expect(values.get("usz")).toBe("USZ");
  expect(signValues([...readings, { reading: "mu", sign: "KA" }], names, []).get("mu")).toBeNull();
});

test("restorations and unread signs stay unmatched; marks, determinatives and qualifiers are read", () => {
  const list = { values: signValues(readings, names, []), names };
  expect(lineSigns("{d}mu-usz#? [sa] x", list)).toEqual({ ok: true, signs: ["AN", "MU", "USZ", "x", "x"] });
  expect(lineSigns("mu s[a] ku(DU) |ME.U.U.U| MIN", list)).toEqual({ ok: true, signs: ["MU", "x", "DU", "|ME.U.U.U|", "MIN"] });
  expect(lineSigns("[mu] x", list)).toEqual({ ok: true, signs: ["x", "x"] });
  expect(lineSigns("mu[-ki]", list)).toEqual({ ok: true, signs: ["MU", "x"] });
});

test("an ambiguous or unknown value makes the line unavailable instead of guessing", () => {
  const list = { values: signValues(readings, names, []), names };
  for (const text of ["mu hi", "2(disz) mu", "2(DISZ) mu", "mu lugal", "mu FOO", "HI mu"]) expect(lineSigns(text, list).ok).toBe(false);
  expect(lineSigns("2(disz) hi", list, new Map([["2(disz)", "MIN"], ["hi", "HI"]]))).toEqual({ ok: true, signs: ["MIN", "HI"] });
});

test("edition lines match photo lines by face, column and label, in the edition's order", () => {
  const photo = [
    { surface: "obverse", column: "0", label: "1", signs: ["A"] },
    { surface: "envelope obverse", column: "0", label: "1", signs: ["B"] },
    { surface: "reverse", column: "2", label: "1", signs: ["C"] },
  ];
  const edition = [{ section: "reverse, column 2", label: "1" }, { section: "obverse", label: "1" }, { section: "envelope, obverse", label: "1" }];
  expect(editionLines(edition, photo)?.map((l) => l.signs[0])).toEqual(["C", "A", "B"]);
  expect(editionLines(edition.slice(1), photo)).toBeNull();
  expect(editionLines([...edition.slice(1), { section: "obverse", label: "2" }], photo)).toBeNull();
});

test("only revised lines are parsed; the rest keep the photo reading's signs, and revision-only phrases are marked", () => {
  const list = { values: signValues(readings, names, []), names };
  const edition = [{ row: 3, original: "mu usz-sa" }, { row: 4, original: "2(disz) ki" }];
  const photo = [{ signs: ["MU", "USZ", "SA"] }, { signs: ["MIN", "KI"] }];
  expect(searchLines(edition, photo, new Map(), list)).toEqual({ ok: true, lines: [["MU", "USZ", "SA"], ["MIN", "KI"]], revised: [] });
  // 2(disz) is read as on this tablet; the scholar's own text never teaches a value.
  expect(searchLines(edition, photo, new Map([[4, "2(disz) mu usz sa"]]), list))
    .toEqual({ ok: true, lines: [["MU", "USZ", "SA"], ["MIN", "MU", "USZ", "SA"]], revised: [1] });
  expect(searchLines(edition, photo, new Map([[3, "mu hi"]]), list)).toMatchObject({ ok: false, line: 0 });
  expect(onlyInRevision("MU USZ SA", photo.map((l) => l.signs))).toBe(false);
  expect(onlyInRevision("MIN MU USZ", photo.map((l) => l.signs))).toBe(true);
});

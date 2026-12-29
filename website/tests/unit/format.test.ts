import { describe, expect, it } from "vitest";
import { counted, referencedDate, shown } from "../../src/lib/format";

describe("shown", () => {
  it("leaves out missing and placeholder catalogue values", () => {
    for (const v of [null, "", " ", "BM —", "-", "?", "BM -"]) expect(shown(v)).toBeNull();
  });
  it("keeps real values, dashes inside included", () => {
    expect(shown("BM 105360")).toBe("BM 105360");
    expect(shown("U.18857-a")).toBe("U.18857-a");
  });
});

describe("counted", () => {
  it("is singular for one only", () => {
    expect([0, 1, 2, 1200].map((n) => counted(n, "line"))).toEqual(["0 lines", "1 line", "2 lines", "1,200 lines"]);
    expect(counted(2, "entry", "entries")).toBe("2 entries");
  });
});

it("omits empty date fields while preserving uncertain and partial dates", () => {
  for (const v of [null, "", "needed", "00.00.--.--", "--.--.--.-- ?", "00.00.00.00"]) {
    expect(referencedDate(v)).toBeNull();
  }
  for (const v of ["Sargon2.00.00.00", "--.02.00.00 ?", "Nabonidus.07.05.15"]) {
    expect(referencedDate(v)).toBe(v);
  }
});

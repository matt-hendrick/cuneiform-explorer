import { describe, expect, it } from "vitest";
import { shown } from "../../src/lib/format";

describe("shown", () => {
  it("leaves out missing and placeholder catalogue values", () => {
    for (const v of [null, "", " ", "BM —", "-", "?", "BM -"]) expect(shown(v)).toBeNull();
  });
  it("keeps real values, dashes inside included", () => {
    expect(shown("BM 105360")).toBe("BM 105360");
    expect(shown("U.18857-a")).toBe("U.18857-a");
  });
});

import { expect, test } from "vitest";
import { linkedLine } from "../../src/lib/passages";

test("linked scrolling counts from the two chosen starts and reports unequal ends", () => {
  expect(linkedLine(4, 3, 1, 4)).toEqual({ index: 2, note: "" });
  expect(linkedLine(1, 3, 1, 4)).toEqual({ index: 0, note: "Before first line" });
  expect(linkedLine(7, 3, 1, 4)).toEqual({ index: 3, note: "Past last line" });
  expect(linkedLine(3, 3, 0, 1)).toEqual({ index: 0, note: "" });
});

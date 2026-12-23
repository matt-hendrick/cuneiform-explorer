import { expect, test } from "vitest";
import { previewPhoto, resultSurface } from "../../src/client/search-photo";
import type { Names } from "../../src/lib/search/data";

const names: Pick<Names, "photo" | "envelope"> = {
  photo: ["CDLI", "https://photos.invalid/tablet.jpg", "Photo credit"],
  envelope: ["Museum", "https://museum.invalid/envelope", null],
};

test("a shortcut requires a single known object across all hits", () => {
  expect(resultSurface(["obverse", "reverse"])).toBe("obverse");
  expect(resultSurface(["envelope obverse", "envelope reverse"])).toBe("envelope obverse");
  expect(resultSurface(["reverse", "envelope"])).toBeUndefined();
  expect(resultSurface(["obverse", undefined])).toBeUndefined();
  expect(resultSurface([])).toBeUndefined();
});

test("the source preserves the credit and distinguishes envelope photos", () => {
  expect(previewPhoto(names, "obverse")).toEqual({
    label: "CDLI photo", href: "https://photos.invalid/tablet.jpg", credit: "Photo credit",
  });
  expect(previewPhoto(names, "envelope reverse")).toEqual({
    label: "Museum envelope photo source", href: "https://museum.invalid/envelope", credit: null,
  });
});

test("a reference-only tablet cue leaves the envelope source independent", () => {
  const ref: typeof names = { ...names, photo: ["CDLI", "https://photos.invalid/p", "Credit", true] };
  expect(previewPhoto(ref, "reverse")).toEqual({
    label: "CDLI reference photo", href: "https://photos.invalid/p", credit: "Credit",
  });
  expect(previewPhoto(ref, "envelope")).toEqual(previewPhoto(names, "envelope"));
});

test("missing evidence cannot borrow the other object's photo", () => {
  expect(previewPhoto(names)).toBeUndefined();
  expect(previewPhoto({ photo: names.photo! }, "envelope")).toBeUndefined();
  expect(previewPhoto({ envelope: names.envelope! }, "reverse")).toBeUndefined();
  expect(previewPhoto({}, "obverse")).toBeUndefined();
});

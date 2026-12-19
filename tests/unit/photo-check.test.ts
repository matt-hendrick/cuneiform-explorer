import { describe, expect, test } from "vitest";
import { checkMessage, checksBytes, keptSize, photoCheck, photoDetail, photoLink, type PhotoRecord } from "../../src/lib/photo-check";

const rec = (over: Partial<PhotoRecord> = {}): PhotoRecord => ({ read: [2400, 1600], maxSide: null, sha256: null, cors: false, ...over });

test("CDLI detail locators distinguish a reference photo and omit URL parameters", () => {
  const url = "https://cdli.earth/dl/photo/P200751_d.jpg";
  expect(photoDetail(url, null)).toBe("Detail file P200751_d.jpg");
  expect(photoDetail(url + "?x=ignored", "Unverified")).toBe("Reference detail file P200751_d.jpg");
  expect(photoDetail(url.replace("_d", ""), null)).toBeNull();
  expect(photoDetail(url.replace("cdli.earth", "example.org"), null)).toBeNull();
});

describe("photoCheck", () => {
  test("the size read passes, and marks scale by received / read", () => {
    expect(photoCheck(rec(), [2400, 1600], null)).toMatchObject({ ok: true, how: "size", scale: [1, 1] });
    expect(photoCheck(rec(), [2401, 1599], null).ok).toBe(true);
  });

  test("a photo served larger than the pipeline keeps it is brought down to max_side first", () => {
    expect(keptSize([4800, 3200], 2400)).toEqual([2400, 1600]);
    expect(photoCheck(rec({ maxSide: 2400 }), [4800, 3200], null)).toMatchObject({ ok: true, scale: [2, 2] });
  });

  test("another size is a changed photo", () => {
    const c = photoCheck(rec(), [2000, 1600], null);
    expect(c).toMatchObject({ ok: false, why: "size" });
    expect(checkMessage(c, rec())).toMatch(/^Photo changed at the source: it is now 2000×1600 px/);
  });

  test("the SHA-256 decides where both sides have one", () => {
    const r = rec({ sha256: "AA", cors: true });
    expect(checksBytes(r)).toBe(true);
    expect(checkMessage(photoCheck(r, r.read, "aa"), r)).toBe("The photo the model read: SHA-256 checked.");
    expect(checkMessage(photoCheck(r, r.read, "bb"), r)).toContain("No positions are drawn.");
    expect(photoCheck(r, [2400, 1600], "aa")).toMatchObject({ ok: true, how: "sha256" });
    expect(photoCheck(r, [2400, 1600], "bb")).toMatchObject({ ok: false, why: "sha256" });
    expect(checksBytes(rec({ sha256: "AA" }))).toBe(false);
  });

  test("a checksum confirms a reference photo only against the release", () => {
    const r = rec({ sha256: "aa", cors: true, positionsWithheld: "Unknown photo." });
    expect(checkMessage(photoCheck(r, r.read, "aa"), r)).toBe("Photo matches the release checksum.");
    expect(checkMessage(photoCheck(r, r.read, "bb"), r)).toBe("The image does not match the release record.");
    expect(checkMessage(photoCheck(r, [0, 0], null), r)).toBe("The photo did not load.");
  });

  test("size alone leaves identity unconfirmed for both reference and reading photos", () => {
    const sized = rec({ maxSide: 2400, positionsWithheld: "Unknown photo." });
    expect(checkMessage(photoCheck(sized, [4800, 3200], null), sized)).toBe("Photo size matches the release record (2400×1600 px). A size check alone cannot confirm photo identity.");
    const opaque = rec({ sha256: "aa" });
    expect(checkMessage(photoCheck(opaque, opaque.read, null), opaque)).toBe("Photo size checked (2400×1600 px). A size check alone cannot confirm photo identity.");
  });

  test("a photo links to its page, else to the photo file", () => {
    expect(photoLink("https://p.invalid/1", "https://p.invalid/1.jpg")).toEqual({ href: "https://p.invalid/1", text: "Photo page" });
    expect(photoLink(null, "https://p.invalid/1.jpg")).toEqual({ href: "https://p.invalid/1.jpg", text: "Photo file" });
  });

  test("a photo that did not load is not checked", () => {
    expect(photoCheck(rec(), [0, 0], null)).toMatchObject({ ok: false, why: "not-loaded" });
  });
});

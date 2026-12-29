// @vitest-environment happy-dom
import { expect, test } from "vitest";
import { envelopeLink, photoControls } from "../../src/client/photo-controls";

test("a separate envelope keeps its own source and licence, independent of tablet display", () => {
  const photo = {
    url: "https://photos.invalid/e.jpg", page_url: "https://photos.invalid/object", source: "CDLI" as const,
    credit: "Envelope photographer", licence: "CC0", licence_url: "https://creativecommons.org/publicdomain/zero/1.0/",
    sha256: "b".repeat(64), bytes: 10, height: 10, width: 5,
  };
  for (const display of [undefined, "link", "inline"] as const) {
    const p = envelopeLink(display ? { ...photo, display } : photo);
    const links = Array.from(p.querySelectorAll("a"), (a) => a.href);
    expect(links).toEqual([photo.page_url, photo.licence_url, ...(display === "inline" ? [photo.url] : [])]);
    expect(p.textContent).toContain(photo.credit);
  }
});

test("a calibrated strip can only request a photo with an inline decision", () => {
  const photo = {
    source: "CDLI", credit: "Photographer", page: "https://photos.invalid/p", url: "https://photos.invalid/p.jpg",
    bytes: 1, read: [10, 10] as const, maxSide: null, cors: false, sha256: null,
  };
  for (const display of [undefined, "link", "inline"] as const) {
    const root = document.createElement("div");
    root.append(...photoControls(display ? { ...photo, display } : photo, [() => {}], ""));
    expect(root.querySelector("a")?.href).toBe(photo.page);
    expect(root.textContent?.includes("(source only)")).toBe(display !== "inline");
    expect(root.querySelector("button") !== null).toBe(display === "inline");
  }
});

test("a photo strip credits the source and links to the overlay explanation once", () => {
  const photo = {
    source: "CDLI", credit: "Museum", page: "https://photos.invalid/p", url: "https://photos.invalid/p.jpg",
    bytes: 1, read: [10, 10] as const, maxSide: null, cors: false, sha256: null, display: "inline" as const,
    licence: "CC BY", licence_url: "https://creativecommons.org/licenses/by/4.0/", overlayCredit: "Long overlay notice",
  };
  const credit = photoControls(photo, [() => {}], "")[0]!;
  expect(credit.textContent).toContain("Museum");
  expect(credit.textContent).not.toContain(photo.overlayCredit);
  expect(Array.from(credit.querySelectorAll("a"), (a) => [a.textContent, a.getAttribute("href")])).toEqual([
    ["Photo page", photo.page], [photo.licence, photo.licence_url], ["Explorer overlays", "/guide/citing/#photographs"],
  ]);
  expect(photoControls(photo, [], "")[0]!.textContent).not.toContain("Explorer overlays");
  expect(photoControls(photo, [() => {}], "", "compare")[0]!.textContent).not.toContain("Explorer overlays");
});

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

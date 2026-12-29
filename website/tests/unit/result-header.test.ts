// @vitest-environment happy-dom
import { expect, test } from "vitest";
import { resultHeader } from "../../src/client/result-header";
import { KIND, type Catalog, type Names } from "../../src/lib/search/data";

const cat = {
  kind: [KIND.cdli], edited: [1], period: [0], provenience: [0], genre: [0], collection: [-1],
  facets: { period: ["Ur III"], provenience: ["Nippur"], genre: ["Administrative"], collection: [] },
} as unknown as Catalog;

const names: Names = {
  id: "P100002", designation: "Receipt", museum: null, cdliId: null, url: "https://cdli.invalid/P100002",
  bdtns: "173447", photo: ["CDLI", "https://photos.invalid/p", null],
};

test("header items are separated in the text, not only by the layout", () => {
  const head = resultHeader({ row: 0, tid: 0, hits: [] }, names, cat, true, "obverse");
  expect(head.textContent).toBe(
    "P100002 Receipt Ur III · Nippur · Administrative · Automated reading BDTNS catalogue 173447 text record CDLI photo source ↗");
});

test("every header link has a 24px line box", () => {
  const head = resultHeader({ row: 0, tid: 0, hits: [] }, names, cat, true, "obverse");
  for (const link of Array.from(head.querySelectorAll("a")).slice(1)) {
    expect(link.classList).toContain("min-h-6");
    expect(link.classList).toContain("leading-6");
  }
});

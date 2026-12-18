import { expect, test } from "vitest";
import { objectOf } from "../../scripts/r2.mjs";

test("staged objects: notices get text types; the site's notices file is served from the build's pages like the favicon", () => {
  expect(objectOf("b1", "downloads/t0/NOTICE.md")).toEqual({
    key: "downloads/t0/NOTICE.md", contentType: "text/markdown; charset=utf-8", cacheControl: "public, max-age=31536000, immutable",
  });
  expect(objectOf("b1", "THIRD-PARTY-NOTICES.txt")).toEqual({
    key: "pages/b1/THIRD-PARTY-NOTICES.txt", contentType: "text/plain; charset=utf-8", cacheControl: "no-store",
  });
  expect(objectOf("b1", "favicon.svg").key).toBe("pages/b1/favicon.svg");
  expect(() => objectOf("b1", "notes.txt")).toThrow("Unversioned asset: notes.txt");
  expect(() => objectOf("b1", "downloads/t0/x.zip")).toThrow("Unknown MIME type");
});

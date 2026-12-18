import { expect, test } from "vitest";
import { objectOf, rewriteKey } from "../../scripts/r2.mjs";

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

test("the README's rewrite rules: pages and root files go to the live build's pages, everything else passes through", () => {
  expect(rewriteKey("b1", "/")).toBe("pages/b1/index.html");
  expect(rewriteKey("b1", "/tablets/P1/")).toBe("pages/b1/tablets/P1/index.html");
  for (const f of ["favicon.svg", "THIRD-PARTY-NOTICES.txt", "404.html", "sitemap-index.xml", "sitemap-0.xml"]) {
    expect(rewriteKey("b1", "/" + f)).toBe("pages/b1/" + f);
    expect(rewriteKey("b1", "/" + f)).toBe(objectOf("b1", f).key);
  }
  expect(rewriteKey("b1", "/assets/b0/data/search/catalog.json")).toBe("assets/b0/data/search/catalog.json");
  expect(rewriteKey("b1", "/downloads/t0/NOTICE.md")).toBe("downloads/t0/NOTICE.md");
  expect(rewriteKey("b1", "/data/sitemap-0.xml")).toBe("data/sitemap-0.xml");
});

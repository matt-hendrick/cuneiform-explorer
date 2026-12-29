import { existsSync } from "node:fs";
import { expect, test } from "@playwright/test";
import { noViolations } from "./accessibility";

// Representative routes from the CI release. Wait for real readings before scanning client-rendered views.
// The site currently has one palette. Exercise both OS preferences at different viewport sizes.
const routes: [string, string?][] = [
  ["/"], ["/reader/"], ["/release/"], ["/release/notes/"], ["/browse/"], ["/periods/ur3/"],
  ["/collections/penn-museum/"], ["/proveniences/nippur-mod-nuffar/"], ["/withheld/no-lines/"],
  ["/guide/"], ["/guide/limitations/"], ["/guide/citing/"], ["/guide/methods/"], ["/404.html"],
  ["/search/?mode=signs&q=MU+USZ+SA", "[data-results] > li"],
  ["/tablets/P100001/", "[data-tablet-text] .line"],
  ["/between/?first=MU&last=USZ", "[data-context] li"],
  ["/concordance/?sign=MU", "[data-witnesses] article"],
  ["/collection/", "[data-id]:enabled"],
  ["/compare/?a=P100001&b=P100002", "[data-side=b] [data-start]"],
  ["/edit/?tablet=P100001", "textarea"],
  ["/passage/", "[data-citation]"],
];
if (existsSync("dist/read/index.html")) routes.push(["/read/", "#period"]);

for (const colorScheme of ["light", "dark"] as const) {
  test.describe(colorScheme, () => {
    test.use({ colorScheme, viewport: colorScheme === "dark" ? { width: 390, height: 844 } : { width: 1280, height: 800 } });
    for (const [path, ready] of routes) {
      test(path, async ({ page }) => {
        await page.route("https://**", (route) => route.abort());
        if (path === "/passage/") {
          // The source digest in a valid citation changes with the release.
          await page.goto("/between/?first=MU&last=USZ");
          await page.getByRole("link", { name: "Cite", exact: true }).first().click();
          await page.getByText("Citation and model", { exact: true }).click();
        } else {
          const response = await page.goto(path);
          if (path === "/404.html") await expect(page.getByRole("heading", { name: "Not found" })).toBeVisible();
          else expect(response?.ok()).toBe(true);
        }
        if (ready) await expect(page.locator(ready).first()).toBeVisible();
        await noViolations(page);
      });
    }
  });
}

test("home and Reader pages offer the browser Reader only when it is built", async ({ page }) => {
  const built = (await page.request.get("/read/")).ok();
  for (const path of ["/", "/reader/"]) {
    await page.goto(path);
    await expect(page.locator('main a[href="/read/"]')).toHaveCount(built ? 1 : 0);
  }
});

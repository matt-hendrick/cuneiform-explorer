import { expect, test } from "@playwright/test";
import { passagePath } from "../src/lib/passage-link";
import { RECOVERY_KEY, recoveryText } from "../src/lib/recovery";

const references = (digest: string) => `/data/concordance/${digest}.json`;

test("a late tablet lookup cannot replace a newer line selection", async ({ page }) => {
  await page.goto("/collection/");
  const id = page.locator("[data-id]");
  await expect(id).toBeEnabled();
  await id.focus();
  await expect(page.locator("datalist option")).toHaveCount(0);
  const lookup = references((await page.locator("[data-collection]").getAttribute("data-lookup"))!);
  let release!: () => void;
  const gate = new Promise<void>(resolve => { release = resolve; });
  await page.route(lookup, async route => { await gate; await route.continue(); }, { times: 1 });
  const started = page.waitForRequest(lookup);
  await id.fill("P100002");
  await started;
  const add = page.getByRole("button", { name: "Add", exact: true });
  await expect(add).toBeDisabled();
  await id.fill("P100001");
  const from = page.locator("[data-from]");
  await from.selectOption("2");
  const late = page.waitForResponse(async res => res.url().includes("/data/concordance/") &&
    (await res.json() as { id?: string }).id === "P100002");
  release();
  await (await late).finished();
  await add.click();
  await expect(page.locator("[data-entries] a")).toHaveAttribute("href", /P100001.*from=2&to=2/);
  await expect(from).toHaveValue("2");
});

test("retrying a failed lookup restores line selection without adding the whole tablet", async ({ page }) => {
  await page.goto("/collection/");
  const id = page.locator("[data-id]");
  await expect(id).toBeEnabled();
  await page.route("**/data/concordance/*.json", route => route.abort(), { times: 1 });
  await id.fill("P100001");
  const retry = page.getByRole("button", { name: "Retry" });
  await expect(retry).toBeVisible();
  // Opening Import now caches all tablets. Retry still needs to populate the selector.
  await page.locator("[data-import]").click();
  await expect(page.locator("[data-file]")).toBeEnabled();
  await retry.click();
  await page.locator("[data-from]").selectOption("1");
  await expect(page.locator("[data-entries] li")).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Add", exact: true })).toBeEnabled();
});

for (const action of ["passage", "import", "restore"] as const) {
  test(`${action} requests only the common index and never a private tablet lookup`, async ({ page }) => {
    await page.goto("/collection/");
    const { source, release, index } = await page.locator("[data-collection]").evaluate(({ dataset: d }) =>
      ({ source: d.source!, release: d.release!, index: d.index! }));
    const identity = { source, release };
    if (action === "restore") {
      const copy = recoveryText([{ ...identity, tablet: "P100001", citation: "Citation", note: "Private",
        from: null, to: null, hit: null }], true);
      await page.evaluate(({ key, copy }) => { localStorage.setItem(key, copy); }, { key: RECOVERY_KEY, copy });
      await page.reload();
    }
    await expect(page.locator("[data-id]")).toBeEnabled();
    const requests: string[] = [];
    page.on("request", req => {
      if (req.resourceType() === "fetch") requests.push(req.url());
    });
    const common = references(index);
    if (action === "passage") {
      await page.goto("/collection/#" + passagePath(identity, "P100001", 0));
      await expect(page.locator("[data-pending] button")).toBeVisible();
    } else if (action === "restore") {
      await page.locator("[data-resume]").click();
      await expect(page.locator("textarea")).toHaveValue("Private");
    } else {
      await page.route(common, route => route.abort(), { times: 1 });
      await page.locator("[data-import]").click();
      await expect(page.locator("[data-import-status]")).toContainText("Try importing again");
      await expect(page.locator("[data-file]")).toBeDisabled();
      await page.locator("[data-import]").click();
      await expect(page.locator("[data-file]")).toBeEnabled();
    }
    expect(requests).toEqual(Array<string>(action === "import" ? 2 : 1).fill(new URL(common, page.url()).href));
  });
}

import { existsSync } from "node:fs";
import { expect, test } from "@playwright/test";

test("a period selected during image decoding cannot start an empty reading", async ({ page }) => {
  test.skip(!existsSync("dist/read/index.html"), "No browser Reader in this build");
  await page.goto("/read/");
  await page.locator("#photo").evaluate((node) => {
    const photo = node as HTMLImageElement;
    const decode = photo.decode.bind(photo);
    const ready = new Promise<void>((resolve) => {
      window.addEventListener("finish-decode", () => { resolve(); }, { once: true });
    });
    photo.decode = async () => {
      photo.dataset.decoding = "true";
      await ready;
      await decode();
    };
  });
  // Simulate loading and retry without fetching the models.
  await page.route("**/surfaces.js", (route) =>
    route.fulfill({ contentType: "text/javascript", body: "onmessage = () => postMessage({event:'done', result:[]});" }));
  let attempts = 0;
  await page.route("**/reader.js", route => route.fulfill({
    contentType: "text/javascript",
    body: ++attempts === 1
      ? "onmessage = () => postMessage({event:'bytes', loaded:12000000, total:300000000});"
      : "onmessage = () => postMessage({event:'running'});",
  }));
  const png = await page.evaluate(() => {
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 48;
    return canvas.toDataURL().slice("data:image/png;base64,".length);
  });
  const run = page.locator("#run");
  await page.locator("#pick").setInputFiles({
    name: "crop.png", mimeType: "image/png", buffer: Buffer.from(png, "base64"),
  });
  await expect(page.locator("#photo")).toHaveAttribute("data-decoding", "true");
  await page.locator("#period").selectOption("ur3");
  await expect(run).toBeDisabled({ timeout: 1000 });
  await page.evaluate(() => window.dispatchEvent(new Event("finish-decode")));
  await expect(run).toBeEnabled();
  await expect(page.locator('#photo')).toBeVisible();
  await run.click();
  await expect(run).toHaveText("Cancel");
  const activity = page.locator("#activity");
  await expect(activity).toBeVisible();
  await expect(activity).toContainText("12 of 300 MB");
  await run.click();
  await expect(run).toHaveText("Read photo");
  await expect(activity).toBeHidden();
  await run.click();
  await expect(activity).toContainText("Measuring signs");
  await expect(activity).toBeVisible();
  await expect(page.locator("#amount")).toBeEmpty();
  await page.locator("#clear").click();
  await expect(run).toBeDisabled();
});

test("a broken surface mistaken for two can still be read as one photograph", async ({ page }) => {
  test.skip(!existsSync("dist/read/index.html"), "No browser Reader in this build");
  await page.route("**/surfaces.js", route => route.fulfill({
    contentType: "text/javascript",
    body: "onmessage = ({data}) => postMessage({event:'done', result:[{photo:data.photo,crop:[0,0,48,24]},{photo:data.photo,crop:[0,24,48,24]}]});",
  }));
  let readerWorkers = 0;
  await page.route("**/reader.js", route => {
    readerWorkers++;
    return route.fulfill({
      contentType: "text/javascript",
      body: "onmessage = ({data}) => postMessage({event:'done', result:data.key==='det'?{n:4,pitch:15}:{lines:[[data.photo.name==='fragment.png'?'AN':'KA']]}});",
    });
  });
  await page.goto("/read/");
  const png = await page.evaluate(() => {
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 48;
    return canvas.toDataURL().split(",")[1]!;
  });
  await page.locator("#period").selectOption("na");
  await page.locator("#pick").setInputFiles({
    name: "fragment.png", mimeType: "image/png", buffer: Buffer.from(png, "base64"),
  });
  await page.route("**/words.js", route => route.fulfill({
    contentType: "text/javascript", body: "onmessage = () => {};",
  }));
  const run = page.getByRole("button", { name: "Read photo", exact: true });
  await run.click();
  const original = page.getByRole("button", { name: "Original", exact: true });
  await original.click();
  await page.setViewportSize({ width: 390, height: 750 });
  // Even with cached workers the sign controls must have a frame before words start.
  await page.evaluate(() => {
    const result = document.querySelector<HTMLElement>("#result")!;
    document.addEventListener("reader:lines", event => {
      if (event.target !== document.querySelector("#browser-reader")) return;
      const { detail } = event as CustomEvent<{ lines: string[][] }>;
      result.dataset.snapshot = JSON.stringify(detail);
      // An observer cannot alter the displayed signs or the reading retained for this surface.
      detail.lines[0]?.push("DU");
    });
    let signsVisible = false;
    function sample() {
      if (result.querySelector(".sign")?.getClientRects().length) signsVisible = true;
      else requestAnimationFrame(sample);
    }
    requestAnimationFrame(sample);
    window.Worker = new Proxy(window.Worker, {
      construct(target, args) {
        if (String(args[0]).endsWith("/words.js")) result.dataset.signFrame = String(signsVisible);
        return Reflect.construct(target, args) as Worker;
      },
    });
  });
  await run.click();
  await expect(page.locator("#result .sign")).toHaveText("AN");
  await expect(page.getByRole("button", { name: "Cancel words" })).toBeVisible();
  await expect(page.locator("#activity")).toContainText("Reading words");
  await expect(page.locator("#result .sign")).toBeInViewport();
  await expect(page.locator("#result")).toHaveAttribute("data-sign-frame", "true");
  const snapshot = (lines: string[][]) =>
    expect(page.locator("#result")).toHaveAttribute("data-snapshot", JSON.stringify({ lines }));
  await snapshot([["AN"]]);
  await page.getByRole("button", { name: "Surface 1" }).click();
  await snapshot([]);
  await expect(run).toBeVisible();
  await original.click();
  await expect(page.locator("#result .sign")).toHaveText("AN");
  await snapshot([["AN"]]);
  await page.locator("#period").selectOption("ur3");
  await snapshot([]);
  await run.click();
  await snapshot([["AN"]]);
  expect(readerWorkers).toBe(3); // One detector and two period-specific reads.
  await page.getByRole("button", { name: "Surface 1" }).click();
  await run.click();
  await snapshot([["AN"]]);
  expect(readerWorkers).toBe(5); // A different surface needs its own detector.
  await page.locator("#clear").click();
  await snapshot([]);
});

test("similar texts are opt-in and tied to the active reading", async ({ page }) => {
  test.skip(!existsSync("dist/read/index.html"), "No browser Reader in this build");
  const requests: string[] = [];
  page.on("request", r => { if (r.url().includes("/data/")) requests.push(r.url()); });
  await page.goto("/read/");
  const panel = page.locator("#parallels");
  await expect(page.locator("#browser-reader #parallels")).toHaveCount(1);
  const show = (lines: string[][]) => page.locator("#browser-reader").evaluate((node, lines) => {
    node.dispatchEvent(new CustomEvent("reader:lines", { detail: { lines } }));
  }, lines);
  await show([["MU", "USZ", "SA", "DU"]]);
  const toggle = panel.locator("button");
  await expect(toggle).toHaveText("Find similar texts");
  expect(requests).toEqual([]);
  await page.route("**/data/signgrams/**", route => route.abort(), { times: 1 });
  await toggle.click();
  await expect(toggle).toHaveText("Retry search for similar texts");
  await toggle.click();
  await expect(panel.locator(".phrase").first()).toContainText("MU USZ SA");
  expect(requests.every(url => !url.includes("USZ"))).toBe(true);
  await show([["MU", "USZ"]]);
  await expect(panel).toBeHidden();
  await expect(panel.locator("li")).toHaveCount(0);
  await show([]);
  await expect(panel).toBeHidden();
});

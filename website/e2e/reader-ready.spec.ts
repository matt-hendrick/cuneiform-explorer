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
  // The first click only has to start the layout worker. Avoid model and runtime downloads.
  await page.route("**/surfaces.js", (route) =>
    route.fulfill({ contentType: "text/javascript", body: "self.onmessage = () => {};" }));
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
  await run.click();
  await expect(run).toHaveText("Read signs");
  await page.locator("#clear").click();
  await expect(run).toBeDisabled();
});

test("a broken surface mistaken for two can still be read as one photograph", async ({ page }) => {
  test.skip(!existsSync("dist/read/index.html"), "No browser Reader in this build");
  await page.route("**/surfaces.js", route => route.fulfill({
    contentType: "text/javascript",
    body: "onmessage = ({data}) => postMessage({event:'done', result:[{photo:data.photo},{photo:data.photo}]});",
  }));
  await page.route("**/reader.js", route => route.fulfill({
    contentType: "text/javascript",
    body: "onmessage = ({data}) => postMessage({event:'done', result:data.key==='det'?{n:4,pitch:15}:{lines:[[data.photo.name==='fragment.png'?'AN':'KA']]}});",
  }));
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
  const run = page.getByRole("button", { name: "Read signs", exact: true });
  await run.click();
  const original = page.getByRole("button", { name: "Original", exact: true });
  await original.click();
  await run.click();
  await expect(page.locator("#result .sign")).toHaveText("AN");
  await page.getByRole("button", { name: "Surface 1" }).click();
  await expect(run).toBeVisible();
  await original.click();
  await expect(page.locator("#result .sign")).toHaveText("AN");
});

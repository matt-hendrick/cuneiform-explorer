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

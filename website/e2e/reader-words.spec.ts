import { existsSync } from "node:fs";
import { expect, test } from "@playwright/test";

test("word suggestions preserve gaps, sign links and separate copies after a retry", async ({ page }) => {
  test.skip(!existsSync("dist/read/index.html"), "No browser Reader in this build");
  const lines = [["N(DISZ)", "PA-DU", "AN"], ["LU"]];
  const words = [[
    { text: "1(disz)", indices: [0], withheld: false },
    { text: "ugula", indices: [1], withheld: false },
    { text: "du", indices: [1], withheld: false },
    { text: "AN", indices: [2], withheld: true },
  ], null];
  const worker = (body: string) => ({ contentType: "text/javascript", body });
  await page.route("**/surfaces.js", (route) =>
    route.fulfill(worker("onmessage = () => postMessage({event:'done', result:[]});")));
  await page.route("**/reader.js", (route) =>
    route.fulfill(worker(
      "onmessage = ({data}) => postMessage({event:'done', result:" +
      "data.key === 'det' ? {n:4, pitch:15} : " + JSON.stringify({ lines }) + "});")));
  let attempts = 0;
  await page.route("**/words.js", (route) => {
    attempts++;
    return route.fulfill(worker(attempts === 1
      ? "onmessage = () => postMessage({event:'error', message:'Offline'});"
      : "onmessage = ({data}) => postMessage(!('photo' in data) && data.period === 'ur3'" +
        " && JSON.stringify(data.lines) === '" + JSON.stringify(lines) + "'" +
        " ? {event:'done', result:" + JSON.stringify({ words }) + "} : {event:'error'});"));
  });

  await page.goto("/read/");
  const png = await page.evaluate(() => {
    Object.defineProperty(navigator, "clipboard", {
      value: { writeText: (value: string) => { document.body.dataset.copied = value; } },
    });
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 48;
    return canvas.toDataURL().slice("data:image/png;base64,".length);
  });
  const period = page.locator("#period");
  await period.selectOption("ur3");
  await page.locator("#pick").setInputFiles({
    name: "crop.png", mimeType: "image/png", buffer: Buffer.from(png, "base64"),
  });
  await page.locator("#run").click();
  const suggest = page.locator("#suggest");
  const split = page.locator("#result").getByText("PA-DU", { exact: true });
  await expect(page.locator("#word-status")).toContainText("Could not suggest words");
  await expect(suggest).toHaveText("Retry words");
  await expect(period).toBeEnabled();
  await expect(page.locator("#copy-words")).toBeHidden();
  await expect(split).toBeVisible();

  await suggest.click();
  await expect(page.locator("#result .words")).toHaveText(["… ugula du …", "…"]);
  await split.focus();
  await expect(page.locator("#result .words .lit")).toHaveText(["ugula", "du"]);
  await page.locator("#copy-words").click();
  await expect(page.locator("body")).toHaveAttribute("data-copied", "… ugula du …\n…");
  await page.locator("#copy").click();
  await expect(page.locator("body")).toHaveAttribute("data-copied", "N(DISZ) PA-DU AN\nLU");
  await suggest.click();
  await expect(page.locator("#copy-words")).toBeHidden();
  await expect(split).toBeVisible();
  await period.selectOption("ob");
  await expect(page.locator("#result .sign")).toHaveCount(0);
  await expect(page.locator("#result .words")).toHaveCount(0);
  await expect(page.locator("#run")).toBeEnabled();
  await expect(suggest).toBeHidden();
  expect(attempts).toBe(2);
});

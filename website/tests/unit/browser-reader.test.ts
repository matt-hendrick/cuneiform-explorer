import { createHash } from "node:crypto";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test } from "vitest";
import { browserReader } from "../../src/lib/browser-reader";
import { objectOf } from "../../scripts/r2.mjs";

test("browser assets are versioned by content and corrupt models cannot ship", () => {
  const dir = mkdtempSync(join(tmpdir(), "browser-reader-"));
  try {
    const names = ["page.js", "reader.js", "index.html", "reader.css", "det.onnx", "face.onnx", "NOTICE.md",
      "NOTICES.json", "decoder.js", "runtime.mjs", "runtime.wasm", "ur3.pkl"];
    function build(suffix: string) {
      const sums = names.map(name => {
        const data = name + suffix;
        writeFileSync(join(dir, name), data);
        return createHash("sha256").update(data).digest("hex") + "  " + name;
      });
      writeFileSync(join(dir, "SHA256SUMS"), sums.join("\n") + "\n");
      return browserReader(dir)!;
    }
    const app = build("a");
    expect(app.assets).not.toContain("index.html");
    for (const name of app.assets) {
      const path = "downloads/" + app.version + "/" + name;
      expect(objectOf("first", path).key).toBe(path);
      expect(app.read(name).toString()).toBe(name + "a");
    }
    expect(objectOf("first", "downloads/" + app.version + "/runtime.wasm").contentType).toBe("application/wasm");
    expect(() => app.read("../secret")).toThrow(/Unexpected/);
    expect(build("b").version).not.toBe(app.version);
    expect(() => app.read("face.onnx")).toThrow(/checksum/);
  } finally {
    rmSync(dir, { recursive: true });
  }
});

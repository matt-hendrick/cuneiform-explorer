import { createHash } from "node:crypto";
import { afterEach, expect, test, vi } from "vitest";
import { findEdition } from "../../src/client/atf-editor";

const digest = (text: string) => createHash("sha256").update(text).digest("hex");
afterEach(() => { vi.unstubAllGlobals(); });

test("missing and malformed tablet IDs make no requests", async () => {
  const request = vi.fn();
  vi.stubGlobal("fetch", request);
  for (const id of ["", "P123", "../P100001", "P100001/"]) {
    await expect(findEdition("unused", id)).rejects.toThrow("Choose a tablet");
  }
  expect(request).not.toHaveBeenCalled();
});

test("the editor requests only the pinned directory and one verified edition shard", async () => {
  const id = "1880,1112.2204";
  const row = [id, digest("ATF"), 12, "Photo credit"];
  const shard = JSON.stringify([["BM.37287", digest("other"), 1, "Another photo"], row]);
  const directory = JSON.stringify({ [digest(id).slice(0, 2)]: digest(shard), other: digest("unused") });
  const files = new Map([directory, shard].map(body => ["/data/concordance/" + digest(body) + ".json", body]));
  const request = vi.fn((url: string) => new Response(files.get(url)));
  vi.stubGlobal("fetch", request);
  await expect(findEdition(digest(directory), id)).resolves.toEqual(row);
  expect(request.mock.calls.flat()).toEqual([...files.keys()]);
  files.set("/data/concordance/" + digest(shard) + ".json", "[]");
  await expect(findEdition(digest(directory), id)).rejects.toThrow("digest mismatch");
});

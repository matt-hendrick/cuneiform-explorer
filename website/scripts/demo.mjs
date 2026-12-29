// Generate the same synthetic release used in CI, without touching an existing release or .env.
import { mkdtemp } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createServer } from "vite";

const server = await createServer({
  configFile: false,
  optimizeDeps: { noDiscovery: true },
  server: { middlewareMode: true, ws: false, watch: null },
});
try {
  const { altSpelling, makeRelease } = await server.ssrLoadModule("/tests/fixture.ts");
  const dir = await mkdtemp(join(tmpdir(), "explorer-demo-"));
  await makeRelease(dir, altSpelling);
  console.log(`CUNEIFORM_RELEASE="${dir.replaceAll("\\", "/")}"\nSITE_URL=http://localhost:4321`);
} finally {
  await server.close();
}

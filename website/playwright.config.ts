import { defineConfig, devices } from "@playwright/test";

/**
 * The end-to-end run (`npm run test:e2e`): the built site (`npm run build`, against the release in .env) served by
 * `astro preview` on its own port. One worker: the machine runs other jobs.
 */
const PORT = 4329;

export default defineConfig({
  testDir: "./e2e",
  workers: 1,
  reporter: [["list"]],
  use: { baseURL: `http://127.0.0.1:${PORT}` },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"] } }],
  webServer: {
    command: `npx astro preview --port ${PORT} --host 127.0.0.1`,
    url: `http://127.0.0.1:${PORT}/`,
    reuseExistingServer: false,
    timeout: 60_000,
  },
});

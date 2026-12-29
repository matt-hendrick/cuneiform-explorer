import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    include: ["tests/unit/**/*.test.ts"],
    // The owner's machine runs GPU jobs alongside: two workers at most.
    maxWorkers: 2,
  },
});

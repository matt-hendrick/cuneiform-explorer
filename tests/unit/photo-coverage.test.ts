import { expect, test } from "vitest";
import { coverageCue } from "../../src/lib/photo-coverage";

type State = "text" | "empty" | "skipped" | "unavailable" | "catalogue" | "partial";
const of = (...states: State[]) => ({ edges: "recorded" as const, surfaces: states.map((state, i) => ({ surface: `s${i}`, state, lines: 0 })) });

test("the Photo coverage cue shows only for a view recorded as not read or partly read", () => {
  expect(coverageCue(of("text", "skipped"))).toBe("Some views not read");
  expect(coverageCue(of("text", "partial"))).toBe("Some views partly read");
  expect(coverageCue(of("skipped", "partial"))).toBe("Some views not read or partly read");
  expect(coverageCue(of("text", "empty", "unavailable", "catalogue"))).toBeNull();
  expect(coverageCue(null)).toBeNull();
  expect(coverageCue(undefined)).toBeNull();
});

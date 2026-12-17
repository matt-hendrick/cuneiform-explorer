import { expect, test } from "vitest";
import { coverageCue, UNASSIGNED_REGION, zoomable } from "../../src/lib/photo-coverage";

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

test("an unassigned photo region counts as a view not read and has no Zoom", () => {
  const unassigned = { edges: "recorded" as const, surfaces: [
    { surface: "obverse", state: "text" as const, lines: 2 }, { surface: UNASSIGNED_REGION, state: "skipped" as const, lines: 0 },
  ] };
  expect(coverageCue(unassigned)).toBe("Some views not read");
  expect(zoomable(UNASSIGNED_REGION)).toBe(false);
  expect(zoomable("obverse")).toBe(true);
});

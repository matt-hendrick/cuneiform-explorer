import { expect, test } from "vitest";
import { coverageCue, coverageEntry, EDGE_CANDIDATE } from "../../src/lib/photo-coverage";

type State = "text" | "empty" | "skipped" | "unavailable" | "catalogue" | "partial";
const of = (...states: State[]) => ({ edges: "recorded" as const, surfaces: states.map((state, i) => ({ surface: `s${i}`, state, lines: 0 })) });

test("the coverage cue distinguishes missed main views from empty edges", () => {
  expect(coverageCue(of("text", "skipped"))).toBe("Some views not read");
  expect(coverageCue(of("text", "partial"))).toBe("Some views partly read");
  expect(coverageCue(of("skipped", "partial"))).toBe("Some views not read or partly read");
  expect(coverageCue(of("text", "empty", "unavailable", "catalogue"))).toBeNull();
  expect(coverageCue(null)).toBeNull();
  const main = of("empty", "unavailable", "partial");
  const surfaces = main.surfaces.map((s, i) => ({ ...s, surface: ["reverse", "obverse", "left"][i] ?? s.surface }));
  expect(coverageCue({ ...main, surfaces })).toBe("Reverse returned no lines \u00b7 No separate obverse view used \u00b7 Some views partly read");
  expect(coverageCue(undefined)).toBeNull();
});

test("a flagged area invites inspection without asserting a missed view or offering Zoom", () => {
  const edge = { surface: EDGE_CANDIDATE, state: "skipped" as const, lines: 0 };
  expect(coverageCue({ edges: "recorded", surfaces: [{ surface: "obverse", state: "text", lines: 2 }, edge] })).toBe("Additional area to inspect");
  expect(coverageEntry(edge)).toEqual({ heading: "Another area of the photo", detail: "Not read separately. It may overlap another view.", zoom: false });
  expect(coverageEntry({ surface: "obverse", state: "text", lines: 2 })).toEqual({ heading: "Obverse", detail: "Read \u00b7 2 lines", zoom: true });
  expect(coverageEntry({ surface: "left", state: "empty", lines: 0 })).toEqual({ heading: "Left", detail: "Checked, no lines returned", zoom: true });
});

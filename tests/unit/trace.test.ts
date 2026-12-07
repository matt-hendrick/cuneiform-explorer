import { describe, expect, it } from "vitest";
import { traceRuns, traceScale } from "../../src/lib/trace";

// P331101: signs about 92 px apart, rows about 83 px apart.
const scale = { signWidth: 92, lineHeight: 83 };

describe("line traces", () => {
  it("cuts a line carried over to the next row (back left and down)", () => {
    // P331101 obv. 1: x 744 -> 675 (less than a sign back), y 130 -> 208.
    expect(traceRuns([470, 560, 650, 744, 675, 770], [128, 130, 131, 130, 208, 209], scale)).toEqual([[0, 1, 2, 3], [4, 5]]);
  });
  it("keeps one run for a step back without a drop, or a drop without a step back", () => {
    expect(traceRuns([100, 190, 80], [100, 102, 130], scale)).toEqual([[0, 1, 2]]);
    expect(traceRuns([100, 190, 230], [100, 102, 190], scale)).toEqual([[0, 1, 2]]);
  });
  it("measures sign width and line height from the tablet", () => {
    const s = traceScale([{ xs: [0, 30, 60], ys: [10, 10, 10] }, { xs: [0, 40], ys: [90, 90] }, { xs: [5], ys: [170] }]);
    expect(s).toEqual({ signWidth: 30, lineHeight: 80 });
    expect(traceScale([{ xs: [0, 20], ys: [5, 5] }])).toEqual({ signWidth: 20, lineHeight: 20 });
    expect(traceScale([{ xs: [7], ys: [5] }])).toBeNull();
  });
});

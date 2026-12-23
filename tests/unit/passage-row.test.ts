// @vitest-environment happy-dom
import { expect, test } from "vitest";
import { rowFor } from "../../src/client/passage";
import type { Line } from "../../src/lib/release/model";

const line: Line = {
  line: 3, surface: "obverse", column: "0", label: "4", included: true, p: 0.95,
  signs: ["A", "4(ASZ)", "5(ASZ)"], signP: [0.95, 0.99, 0.91], signDoubt: [false, true, false],
  tokens: [{ reading: null, signs: [0] }, { reading: null, signs: [1] }, { reading: "5(asz)", signs: [2] }],
  frame: null, points: null,
};

test("word context preserves each uncovered sign's own mark even at high sign confidence", () => {
  const row = rowFor("P100001", line);
  const words = row.querySelector(".mono")!;
  const spoken = words.cloneNode(true) as HTMLElement;
  spoken.querySelectorAll('[aria-hidden="true"]').forEach((mark) => { mark.remove(); });
  expect(spoken.textContent).toBe("A, no word reading 4(AŠ), marked with a question mark, no word reading 5(aš)");
  row.querySelectorAll(".sr-only").forEach((label) => { label.remove(); });
  expect(words.textContent).toBe("A 4(AŠ)? 5(aš)");
  expect([...row.querySelectorAll(".sign")].map((s) => s.textContent)).toEqual(["A", "4(AŠ)?", "5(AŠ)"]);
});

test("a sign-only line has no duplicate word context", () => {
  const row = rowFor("P100001", { ...line, signP: null, signDoubt: null, p: null,
    tokens: line.signs.map((_, i) => ({ reading: null, signs: [i] })) });
  expect(row.querySelectorAll("p")).toHaveLength(1);
  expect(row.textContent).not.toContain("?");
});

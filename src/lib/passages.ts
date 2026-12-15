// Count rows in reading order, irrespective of surface, column or editorial label.
export function linkedLine(current: number, from: number, to: number, count: number) {
  const index = to + current - from;
  if (index < 0) return { index: 0, note: "Before first line" };
  if (index >= count) return { index: count - 1, note: "Past last line" };
  return { index, note: "" };
}

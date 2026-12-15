// Bounds in source pixels. Use the positions as supplied, including vertical
// traces. Padding on both axes keeps adjacent clay visible around the line.
export function lineBounds(positions: readonly (readonly [number, number])[], [w, h]: readonly [number, number]) {
  const points = positions
    .filter(([x, y]) => x >= 0 && x <= w && y >= 0 && y <= h);
  if (!points.length) return;
  const xs = points.map(([x]) => x), ys = points.map(([, y]) => y);
  const left = Math.min(...xs), top = Math.min(...ys);
  const width = Math.max(...xs) - left, height = Math.max(...ys) - top;
  const step = Math.hypot(width, height) / Math.max(points.length - 1, 1);
  const padding = Math.max(Math.min(w, h) / 20, Math.min(1.6 * step, Math.min(w, h) / 5));
  return { x: left + width / 2, y: top + height / 2, width: width + 2 * padding, height: height + 2 * padding };
}

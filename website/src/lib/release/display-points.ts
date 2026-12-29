import type { Line } from "./model";

// Only coordinates mapped to the displayed photograph can be used for navigation.
export function displayPoints(line: Line) {
  if (line.estimate) return line.estimate;
  if (line.frame !== "photo" || !line.points) return null;
  return { x: line.points[0], y: line.points[1], confidence: line.signP };
}

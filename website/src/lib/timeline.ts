import type { Finding } from "./notebook";

export const outcomes = {
  positive: "Improved", negative: "No improvement", mixed: "Tradeoff", inconclusive: "Inconclusive",
};
const sequence = ["Sources", "Images", "Layout", "Training", "Recognition", "Words", "Quantities", "Search", "Evaluation"];
const day = 86_400_000;
const dateFormat = new Intl.DateTimeFormat("en-GB", { month: "short", day: "numeric", timeZone: "UTC" });
export function timeline(findings: Finding[]) {
  const rows = [...findings].sort((a, b) => a.date.localeCompare(b.date) || a.id.localeCompare(b.id));
  const start = Date.parse(rows[0]!.date);
  const end = Date.parse(rows[rows.length - 1]!.date);
  const days = Math.round((end - start) / day) + 1;
  const topics = [...new Set(rows.map(f => f.topic))].sort((a, b) => sequence.indexOf(a) - sequence.indexOf(b));
  const lanes = topics.map(topic => {
    const cells = Array.from({length: days}, (): Finding[] => []);
    for (const f of rows) if (f.topic === topic) cells[(Date.parse(f.date) - start) / day]!.push(f);
    return { topic, cells };
  });
  // Extra space for days with several results on the same topic.
  const columns: number[] = [];
  let width = 0;
  for (let i = 0; i < days; i++) {
    columns.push(width);
    width += Math.max(1, ...lanes.map(l => Math.ceil(l.cells[i]!.length / 3)));
  }
  const pitch = 18;
  let height = 0;
  const points = lanes.flatMap(({ cells, topic }) => {
    const depth = Math.max(...cells.map(group => group.length));
    const laneHeight = Math.max(40, 8 + Math.min(depth, 3) * pitch);
    const y = height + laneHeight / 2;
    height += laneHeight;
    const marks = cells.flatMap((group, column) => group.map((f, j) => ({
      f, x: columns[column]! + Math.floor(j / 3) + 0.5,
      y: Math.round(y + (j % 3 - (Math.min(group.length - Math.floor(j / 3) * 3, 3) - 1) / 2) * pitch),
      when: dateFormat.format(Date.parse(f.date)), peers: new Set<string>(),
    })));
    return { topic, y, marks };
  });
  const byId = new Map(points.flatMap(lane => lane.marks.map(p => [p.f.id, p] as const)));
  const marks = rows.map(f => byId.get(f.id)!);
  const edges = marks.flatMap(a => a.f.related.flatMap(id => {
    const b = byId.get(id);
    if (!b || b === a || a.peers.has(id)) return [];
    a.peers.add(id);
    b.peers.add(a.f.id);
    const bend = a.x === b.x ? 1 : (b.x - a.x) * 0.43;
    const lift = a.y === b.y ? Math.min(32, Math.abs(b.x - a.x) * 4) : 0;
    const path = ["M", a.x, a.y, "C", a.x + bend, a.y - lift, a.x === b.x ? a.x + bend : b.x - bend, b.y - lift, b.x, b.y];
    return [{cross: a.f.topic !== b.f.topic, from: a.f.id, to: id, path: path.map(v => typeof v === "number" ? Number(v.toFixed(2)) : v).join(" ")}];
  }));
  const dates = Array.from({ length: days }, (_, index) => ({
    x: columns[index]! + 0.5, when: dateFormat.format(start + day * index),
  })).filter((_, index) => index % 7 === 0 && days - index > 3 || index === days - 1);
  const spotlight = marks.find(m => m.f.id === "L-0003") ?? marks[0]!;
  return { days: width, height, points, marks, dates, edges, spotlight };
}

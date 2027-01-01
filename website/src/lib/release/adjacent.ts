import { projectAt, type ProjectLink } from "./edition";
import type { Passage } from "./similar";

type Address = Pick<Passage["draft"], "line" | "surface" | "column" | "label">;

function consecutive(a: Address, b: Address) {
  const first = a.label.trim(), second = b.label.trim();
  return b.line === a.line + 1 && a.surface === b.surface && a.column === b.column
    && /^\d+$/.test(first) && /^\d+$/.test(second)
    && Number.isSafeInteger(Number(second)) && Number(second) === Number(first) + 1;
}

function repeats(rows: Passage[]) {
  let previous = new Set<string>();
  for (const { draft, start, length } of rows) {
    const current = new Set<string>();
    for (let i = start; i + 4 <= start + length; i++) {
      const signs = draft.signs.slice(i, i + 4).join(" ");
      if (previous.has(signs)) return true;
      current.add(signs);
    }
    previous = current;
  }
  return false;
}

interface Block { rows: Passage[]; extra: boolean; signs: number }

function preferred(next: Block, best: Block) {
  if (next.extra !== best.extra) return next.extra;
  if (next.rows.length !== best.rows.length) return next.rows.length > best.rows.length;
  return next.signs > best.signs;
}

// One edition, already sorted by longest match then rarity. Never change the ranked examples.
export function adjacentPassages(matches: Passage[], shown: Passage[], projects?: ProjectLink[]) {
  if (matches.length < 2 || matches[1]!.length < 4) return;
  const key = (p: Passage, offset = 0) => [p.draft.line + offset, p.indexed.line + offset].join("/");
  const pairs = new Map<string, Passage>();
  for (const p of matches) {
    if (p.length < 4) break;
    if (!pairs.has(key(p))) pairs.set(key(p), p);
  }

  function neighbor(p: Passage, offset: number) {
    const q = pairs.get(key(p, offset));
    if (q?.indexed.tid !== p.indexed.tid) return;
    const [a, b] = offset > 0 ? [p, q] : [q, p];
    if (consecutive(a.draft, b.draft) && consecutive(a.indexed, b.indexed)
      && projectAt(projects, p.indexed.line) === projectAt(projects, q.indexed.line)) return q;
    return;
  }

  // Prefer a block that adds evidence, then more lines, then more matched signs.
  let best: Block | undefined;
  for (const p of pairs.values()) {
    if (neighbor(p, -1)) continue;
    const rows: Passage[] = [];
    let signs = 0;
    for (let q: Passage | undefined = p; q; q = neighbor(q, 1)) {
      rows.push(q);
      signs += q.length;
    }
    if (rows.length < 2) continue;
    const block = { rows, signs, extra: rows.some(r => !shown.includes(r)) };
    if (!best || preferred(block, best)) best = block;
  }
  return best && preview(best, shown);
}

function preview(best: Block, shown: Passage[]) {
  const { rows } = best;
  if (!best.extra) {
    const order = rows.map(r => shown.indexOf(r) + 1);
    if (order.some((n, i) => i > 0 && n < order[i - 1]!)) return { order, repeated: repeats(rows) };
    return;
  }
  // Keep only the earliest window of up to three pairs with the most new matches.
  let first = 0, most = 0;
  const count = Math.min(3, rows.length);
  for (let i = 0; i + count <= rows.length; i++) {
    const fresh = rows.slice(i, i + count).filter(r => !shown.includes(r)).length;
    if (fresh > most) { first = i; most = fresh; }
    if (most === count) break;
  }
  return { first, total: rows.length, rows: rows.slice(first, first + count), repeated: repeats(rows) };
}

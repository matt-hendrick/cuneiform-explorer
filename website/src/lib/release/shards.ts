// The sign n-gram posting shards (signgrams/<n>/<hh>.bin). The release's schema.json states the layout: a
// little-endian uint32 head length L, L bytes of UTF-8 JSON (the head), then the postings, 8 bytes each: uint32 tid,
// uint16 line, uint16 position of the gram's first sign, sorted by (tid, line, position) within each gram. A gram's
// shard is the first byte of SHA-1 of its UTF-8, in lower-case hex. Used by the build and in the browser alike.
import { GRAMS_FORMAT, type ShardHead } from "./types";

export const POSTING_BYTES = 8;

export interface Posting {
  tid: number;
  line: number;
  pos: number;
}

export interface Shard {
  head: ShardHead;
  /** The postings of GRAM (none when the shard does not hold it). */
  postings(gram: string, tid?: number): Posting[];
}

export class ShardError extends Error {}

/** The shard name ("00" to "ff") of GRAM: the first byte of SHA-1 of its UTF-8. */
export async function shardOf(gram: string): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-1", new TextEncoder().encode(gram));
  return new Uint8Array(digest)[0]!.toString(16).padStart(2, "0");
}

function isHead(x: unknown): x is ShardHead {
  if (typeof x !== "object" || x === null) return false;
  const h = x as Record<string, unknown>;
  return (
    typeof h.format === "string" &&
    typeof h.n === "number" &&
    typeof h.shard === "string" &&
    typeof h.postings === "number" &&
    typeof h.grams === "object" &&
    h.grams !== null
  );
}

/** Reads a shard; WHERE names it in errors. Throws on any format or size mismatch. */
export function parseShard(bytes: Uint8Array, where: string): Shard {
  if (bytes.byteLength < 4) throw new ShardError(`${where}: ${bytes.byteLength} bytes, too short for a shard head`);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const headLength = view.getUint32(0, true);
  const base = 4 + headLength;
  if (base > bytes.byteLength) throw new ShardError(`${where}: head length ${headLength} runs past the file`);
  const head: unknown = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes.subarray(4, base)));
  if (!isHead(head)) throw new ShardError(`${where}: the head is not a shard head`);
  if (head.format !== GRAMS_FORMAT) throw new ShardError(`${where}: shard format ${head.format}, expected ${GRAMS_FORMAT}`);
  const postingBytes = bytes.byteLength - base;
  if (postingBytes !== head.postings * POSTING_BYTES) {
    throw new ShardError(`${where}: ${postingBytes} posting bytes for ${head.postings} postings`);
  }
  for (const [gram, span] of Object.entries(head.grams)) {
    const [off, count] = span;
    if (!(off >= 0 && count > 0 && off + count <= head.postings)) {
      throw new ShardError(`${where}: gram ${gram} spans [${off}, ${off + count}) of ${head.postings} postings`);
    }
  }
  return {
    head,
    postings(gram: string, tid?: number): Posting[] {
      const span = head.grams[gram];
      if (!span) return [];
      // A passage preview needs only one text, even for very frequent sequences.
      let first = span[0];
      const end = first + span[1];
      if (tid !== undefined) {
        let hi = end;
        while (first < hi) {
          const mid = Math.floor((first + hi) / 2);
          if (view.getUint32(base + mid * POSTING_BYTES, true) < tid) first = mid + 1;
          else hi = mid;
        }
      }
      const out: Posting[] = [];
      for (let i = first; i < end; i++) {
        const at = base + i * POSTING_BYTES;
        const id = view.getUint32(at, true);
        if (tid !== undefined && id !== tid) break;
        out.push({ tid: id, line: view.getUint16(at + 4, true), pos: view.getUint16(at + 6, true) });
      }
      return out;
    },
  };
}

/** Writes a shard in the release's layout (fixtures and tests). */
export function encodeShard(n: number, shard: string, grams: Record<string, Posting[]>): Uint8Array {
  const head: ShardHead = { format: GRAMS_FORMAT, n, shard, postings: 0, grams: {} };
  const all: Posting[] = [];
  for (const gram of Object.keys(grams).sort()) {
    const ps = [...grams[gram]!].sort((a, b) => a.tid - b.tid || a.line - b.line || a.pos - b.pos);
    head.grams[gram] = [all.length, ps.length];
    all.push(...ps);
  }
  head.postings = all.length;
  const headBytes = new TextEncoder().encode(JSON.stringify(head));
  const out = new Uint8Array(4 + headBytes.length + all.length * POSTING_BYTES);
  const view = new DataView(out.buffer);
  view.setUint32(0, headBytes.length, true);
  out.set(headBytes, 4);
  all.forEach((p, i) => {
    const at = 4 + headBytes.length + i * POSTING_BYTES;
    view.setUint32(at, p.tid, true);
    view.setUint16(at + 4, p.line, true);
    view.setUint16(at + 6, p.pos, true);
  });
  return out;
}

/** The runs of N consecutive signs of a line, as [position, gram]. */
export function gramsOf(signs: readonly string[], n: number): [number, string][] {
  const out: [number, string][] = [];
  for (let i = 0; i + n <= signs.length; i++) out.push([i, signs.slice(i, i + n).join(" ")]);
  return out;
}

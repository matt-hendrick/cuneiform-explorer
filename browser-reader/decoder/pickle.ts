// A reader for the plain-data pickles the reader ships its sign LMs in (cuneiform.plainstate: a pickle, protocol 2+,
// of builtin data only: dicts, lists, tuples, strings, numbers). Only data opcodes are understood; any opcode that
// names a class or calls one (GLOBAL, STACK_GLOBAL, REDUCE, BUILD, INST, OBJ, NEWOBJ, ...) stops the read, as
// plainstate's own unpickler refuses every class. So the shipped .pkl file is read as it is, with no converter.
//
// Values: str -> string, int -> number (exact up to 2^53, larger stops), float -> number, None -> null,
// bool -> boolean, list -> Array, tuple -> PyTuple (an Array subclass), dict -> PyDict (insertion-ordered pairs),
// set / frozenset -> PySet (an Array subclass).

export class PyTuple extends Array<unknown> {}
export class PySet extends Array<unknown> {}
export class PyDict {
  keys: unknown[] = [];
  values: unknown[] = [];
  /** the value of a string key (tables keyed by tuples are read through keys/values) */
  get(k: string): unknown {
    const i = this.keys.indexOf(k);
    return i < 0 ? undefined : this.values[i];
  }
}

const MARK = Symbol("mark");
const DEC = new TextDecoder("utf-8", { fatal: true });

export function readPickle(buf: Uint8Array): unknown {
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  let pos = 0;
  const stack: unknown[] = [];
  const memo: unknown[] = [];
  const u8 = (): number => buf[pos++];
  const u16 = (): number => { const v = dv.getUint16(pos, true); pos += 2; return v; };
  const u32 = (): number => { const v = dv.getUint32(pos, true); pos += 4; return v; };
  const i32 = (): number => { const v = dv.getInt32(pos, true); pos += 4; return v; };
  const str = (n: number): string => { const s = DEC.decode(buf.subarray(pos, pos + n)); pos += n; return s; };
  const popMark = (): unknown[] => {
    for (let i = stack.length - 1; i >= 0; i--) {
      if (stack[i] === MARK) { const items = stack.slice(i + 1); stack.length = i; return items; }
    }
    throw new Error("pickle: no MARK on the stack");
  };
  const top = (): unknown => stack[stack.length - 1];
  const tuple = (items: unknown[]): PyTuple => { const t = new PyTuple(); t.push(...items); return t; };
  for (;;) {
    if (pos >= buf.length) throw new Error("pickle: truncated (no STOP)");
    const op = u8();
    switch (op) {
      case 0x80: u8(); break;                                         // PROTO
      case 0x95: pos += 8; break;                                     // FRAME
      case 0x2e: return stack.pop();                                  // STOP '.'
      case 0x28: stack.push(MARK); break;                             // MARK '('
      case 0x7d: stack.push(new PyDict()); break;                     // EMPTY_DICT '}'
      case 0x5d: stack.push([]); break;                               // EMPTY_LIST ']'
      case 0x29: stack.push(new PyTuple()); break;                    // EMPTY_TUPLE ')'
      case 0x8f: stack.push(new PySet()); break;                      // EMPTY_SET
      case 0x4e: stack.push(null); break;                             // NONE 'N'
      case 0x88: stack.push(true); break;                             // NEWTRUE
      case 0x89: stack.push(false); break;                            // NEWFALSE
      case 0x4b: stack.push(u8()); break;                             // BININT1 'K'
      case 0x4d: stack.push(u16()); break;                            // BININT2 'M'
      case 0x4a: stack.push(i32()); break;                            // BININT 'J'
      case 0x8a: {                                                    // LONG1
        const n = u8();
        if (n > 7) throw new Error("pickle: an integer beyond 2^53");
        let v = 0;
        for (let i = n - 1; i >= 0; i--) v = v * 256 + buf[pos + i];
        if (n > 0 && buf[pos + n - 1] & 0x80) v -= 2 ** (8 * n);
        pos += n;
        if (!Number.isSafeInteger(v)) throw new Error("pickle: an integer beyond 2^53");
        stack.push(v); break;
      }
      case 0x47: stack.push(dv.getFloat64(pos, false)); pos += 8; break;   // BINFLOAT 'G' (big-endian)
      case 0x8c: stack.push(str(u8())); break;                        // SHORT_BINUNICODE
      case 0x58: stack.push(str(u32())); break;                       // BINUNICODE 'X'
      case 0x8d: {                                                    // BINUNICODE8
        const lo = u32(), hi = u32();
        stack.push(str(hi * 2 ** 32 + lo)); break;
      }
      case 0x85: stack.push(tuple([stack.pop()])); break;             // TUPLE1
      case 0x86: { const b = stack.pop(), a = stack.pop(); stack.push(tuple([a, b])); break; }   // TUPLE2
      case 0x87: { const c = stack.pop(), b = stack.pop(), a = stack.pop(); stack.push(tuple([a, b, c])); break; }
      case 0x74: stack.push(tuple(popMark())); break;                 // TUPLE 't'
      case 0x91: { const s = new PySet(); s.push(...popMark()); stack.push(s); break; }   // FROZENSET
      case 0x90: { const items = popMark(); (top() as PySet).push(...items); break; }    // ADDITEMS
      case 0x61: { const v = stack.pop(); (top() as unknown[]).push(v); break; }         // APPEND 'a'
      case 0x65: {                                                    // APPENDS 'e'
        const items = popMark(); const l = top() as unknown[];
        for (const v of items) l.push(v);
        break;
      }
      case 0x73: {                                                    // SETITEM 's'
        const v = stack.pop(), k = stack.pop(); const d = top() as PyDict;
        d.keys.push(k); d.values.push(v); break;
      }
      case 0x75: {                                                    // SETITEMS 'u'
        const items = popMark(); const d = top() as PyDict;
        for (let i = 0; i < items.length; i += 2) { d.keys.push(items[i]); d.values.push(items[i + 1]); }
        break;
      }
      case 0x94: memo.push(top()); break;                             // MEMOIZE
      case 0x71: memo[u8()] = top(); break;                           // BINPUT 'q'
      case 0x72: memo[u32()] = top(); break;                          // LONG_BINPUT 'r'
      case 0x68: stack.push(memo[u8()]); break;                       // BINGET 'h'
      case 0x6a: stack.push(memo[u32()]); break;                      // LONG_BINGET 'j'
      default:
        throw new Error(`pickle: opcode 0x${op.toString(16)} at byte ${pos - 1} is not plain data`);
    }
  }
}

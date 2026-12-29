// float32 arithmetic as the Python reader computes it (numpy 2.x on an x86-64 CPU with AVX2 + FMA3).
//
// face_arrays.log_softmax runs numpy's float32 exp and log, which on AVX2/FMA3 machines are numpy's own SIMD
// polynomial kernels (numpy/_core/src/umath/loops_exponent_log.dispatch.c.src: simd_exp_FLOAT, simd_log_FLOAT,
// constants in npy_simd_data.h), not correctly rounded: about a third of float32 exp results differ by 1-2 ulp from
// the correctly rounded value. Its row sum is numpy's float32 pairwise summation (loops_utils.h.src). This module
// reproduces those three bit for bit (checked against numpy on fixtures/mathf32.bin), using an exact float32 fused
// multiply-add emulation. Everything else is IEEE float32 add/sub/mul/div: Math.fround of the double result, which is
// the correctly rounded float32 result for these operations.

const fround = Math.fround;
const F32 = new Float32Array(1);
const I32 = new Int32Array(F32.buffer);

function bits(x: number): number { F32[0] = x; return I32[0]; }
function fromBits(b: number): number { I32[0] = b | 0; return F32[0]; }

function nextToward32(r: number, up: boolean): number {
  // the float32 neighbour of the float32 r (finite) above (up) or below it
  if (r === 0) return up ? fromBits(1) : -fromBits(1);
  const b = bits(r);
  return fromBits((r > 0) === up ? b + 1 : b - 1);
}

/** round_float32(a * b + c) computed exactly once (a, b, c float32 values): the FMA3 vfmadd instruction. */
export function fma32(a: number, b: number, c: number): number {
  const p = a * b;                       // exact: two 24-bit significands fit in 53 bits
  const s = p + c;
  if (!Number.isFinite(s)) return fround(s);
  const bb = s - p;
  const err = (p - (s - bb)) + (c - bb);   // TwoSum: p + c = s + err exactly
  const r = fround(s);
  if (err === 0 || r === s) return r;
  // s is the double nearest p + c; rounding it to float32 can only differ from rounding p + c when s sits exactly on
  // a float32 midpoint (midpoints are doubles): then the error's sign decides
  const other = nextToward32(r, r < s);
  if (Math.abs(r - s) !== Math.abs(other - s)) return r;
  return err > 0 ? Math.max(r, other) : Math.min(r, other);
}

const f = (x: number): number => fround(x);
// npy_simd_data.h / npy_math.h, as float32 (C float literals)
const XMAX = f(88.72283935546875);
const XMIN = f(-103.97208404541015625);
const MAGIC = f(12582912);                 // 0x1.8p+23
const LOG2E = f(1.442695040888963407359924681001892137);
const CW1 = f(-6.93145752e-1);
const CW2 = f(-1.42860677e-6);
const EP = [f(9.999999999980870924916e-01), f(7.257664613233124478488e-01), f(2.473615434895520810817e-01),
  f(5.114512081637298353406e-02), f(6.757896990527504603057e-03), f(5.082762527590693718096e-04)];
const EQ = [f(1.0), f(-2.742335390411667452936e-01), f(2.159509375685829852307e-02)];
const LP = [f(0.0), f(9.999999999999998702752e-01), f(2.112677543073053063722e+00), f(1.480000633576506585156e+00),
  f(3.808837741388407920751e-01), f(2.589979117907922693523e-02)];
const LQ = [f(1.0), f(2.612677543073109236779e+00), f(2.453006071784736363091e+00), f(9.864942958519418960339e-01),
  f(1.546476374983906719538e-01), f(5.875095403124574342950e-03)];
const LOGE2 = f(0.693147180559945309417232121458176568);
const SQRT1_2 = f(0.707106781186547524400844362104849039);
const FLT_MIN = fromBits(0x00800000);
const TWO_100 = fromBits(0x71800000);

/** numpy float32 exp (simd_exp_FLOAT, AVX2/FMA3 path) of a float32 value. */
export function npExpF32(xin: number): number {
  if (xin !== xin) return NaN;
  const hi = xin >= XMAX, lo = xin <= XMIN;
  let x = (hi || lo) ? 0 : xin;
  // the source multiplies then adds the magic constant; the shipped numpy binary fuses the two into one FMA (found on
  // fixtures/mathf32.bin: x = 76.592766, where x * log2e rounds to exactly 110.5 in float32 but not when fused)
  let q = fma32(x, LOG2E, MAGIC);
  q = fround(q - MAGIC);
  x = fma32(q, CW1, x);
  x = fma32(q, CW2, x);
  x = fma32(q, 0, x);
  let num = fma32(EP[5], x, EP[4]);
  num = fma32(num, x, EP[3]);
  num = fma32(num, x, EP[2]);
  num = fma32(num, x, EP[1]);
  num = fma32(num, x, EP[0]);
  let den = fma32(EQ[2], x, EQ[1]);
  den = fma32(den, x, EQ[0]);
  let poly = fround(num / den);
  // fma_scalef_ps: poly * 2^q by adding q to the exponent bits; q <= -125 through a division (denormal results)
  if (q <= -125) {
    const diff = -(q - -125);              // >= 0, an integer
    const twoPow = diff >= 32 ? 0 : (1 << diff) >>> 0;
    poly = fromBits(bits(poly) + ((-125) << 23));
    poly = fround(poly / fround(twoPow));
  } else {
    poly = fromBits(bits(poly) + ((q | 0) << 23));
  }
  if (hi) return Infinity;
  if (lo) return 0;
  return poly;
}

/** numpy float32 log (simd_log_FLOAT, AVX2/FMA3 path) of a float32 value. */
export function npLogF32(xin: number): number {
  if (xin !== xin) return NaN;
  if (xin < 0) return NaN;
  if (xin === 0) return -Infinity;
  if (xin === Infinity) return Infinity;
  let x = xin;
  const denormal = x < FLT_MIN;
  if (denormal) x = fround(x * TWO_100);
  const b = bits(x);
  let e = fround(((b >>> 23) - 126) | 0);
  if (denormal) e = fround(e - 100);
  let m = fromBits((b & 0x7fffff) | (126 << 23));
  if (m <= SQRT1_2) { m = fround(m + m); e = fround(e - 1); }
  m = fround(m - 1);
  let num = fma32(LP[5], m, LP[4]);
  num = fma32(num, m, LP[3]);
  num = fma32(num, m, LP[2]);
  num = fma32(num, m, LP[1]);
  num = fma32(num, m, LP[0]);
  let den = fma32(LQ[5], m, LQ[4]);
  den = fma32(den, m, LQ[3]);
  den = fma32(den, m, LQ[2]);
  den = fma32(den, m, LQ[1]);
  den = fma32(den, m, LQ[0]);
  const poly = fround(num / den);
  return fma32(e, LOGE2, poly);
}

/** numpy's float32 pairwise sum (FLOAT_pairwise_sum) of a[o .. o+n). */
export function pairwiseSumF32(a: Float32Array, o: number, n: number): number {
  if (n < 8) {
    let res = -0;
    for (let i = 0; i < n; i++) res = fround(res + a[o + i]);
    return res;
  }
  if (n <= 128) {
    let r0 = a[o], r1 = a[o + 1], r2 = a[o + 2], r3 = a[o + 3], r4 = a[o + 4], r5 = a[o + 5], r6 = a[o + 6],
      r7 = a[o + 7];
    let i = 8;
    const end = n - (n % 8);
    for (; i < end; i += 8) {
      r0 = fround(r0 + a[o + i]); r1 = fround(r1 + a[o + i + 1]);
      r2 = fround(r2 + a[o + i + 2]); r3 = fround(r3 + a[o + i + 3]);
      r4 = fround(r4 + a[o + i + 4]); r5 = fround(r5 + a[o + i + 5]);
      r6 = fround(r6 + a[o + i + 6]); r7 = fround(r7 + a[o + i + 7]);
    }
    let res = fround(fround(fround(r0 + r1) + fround(r2 + r3)) + fround(fround(r4 + r5) + fround(r6 + r7)));
    for (; i < n; i++) res = fround(res + a[o + i]);
    return res;
  }
  let n2 = Math.floor(n / 2);
  n2 -= n2 % 8;
  return fround(pairwiseSumF32(a, o, n2) + pairwiseSumF32(a, o + n2, n - n2));
}

/** face_arrays.log_softmax over the last axis of x [T, V] (float32, C order): x - max - log(sum(exp(x - max))). */
export function logSoftmaxF32(x: Float32Array, T: number, V: number): Float32Array {
  const out = new Float32Array(T * V);
  const e = new Float32Array(V);
  for (let t = 0; t < T; t++) {
    const o = t * V;
    let mx = -Infinity;
    for (let k = 0; k < V; k++) if (x[o + k] > mx) mx = x[o + k];
    for (let k = 0; k < V; k++) {
      const s = fround(x[o + k] - mx);
      out[o + k] = s;
      e[k] = npExpF32(s);
    }
    const l = npLogF32(pairwiseSumF32(e, 0, V));
    for (let k = 0; k < V; k++) out[o + k] = fround(out[o + k] - l);
  }
  return out;
}

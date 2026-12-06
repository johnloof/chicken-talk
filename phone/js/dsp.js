// DSP helpers that reproduce the NumPy / SciPy behaviour used by the Python reference.
// All maths in float64 (Float64Array); float32 emulation (Math.fround) only where the
// Python code itself computes in float32.

const fround = Math.fround;

// -- FFT ------------------------------------------------------------------------------

/** Iterative radix-2 complex FFT of size n (power of 2), in place on (re, im).
 *  Twiddles and the bit-reversal permutation are precomputed per instance. */
export class FFT {
  constructor(n) {
    if (n < 1 || (n & (n - 1)) !== 0) throw new Error(`FFT size must be a power of 2, got ${n}`);
    this.n = n;
    const rev = new Uint32Array(n);
    let bits = 0;
    while ((1 << bits) < n) bits++;
    for (let i = 0; i < n; i++) {
      let r = 0;
      for (let b = 0, v = i; b < bits; b++, v >>= 1) r = (r << 1) | (v & 1);
      rev[i] = r;
    }
    this.rev = rev;
    // Per-stage contiguous twiddles: stage with half-size h uses tw[h-1 .. 2h-2],
    // tw[h-1+j] = exp(-2*pi*i*j/(2h)), computed directly from cos/sin of the exact angle.
    this.twr = new Float64Array(Math.max(n - 1, 1));
    this.twi = new Float64Array(Math.max(n - 1, 1));
    for (let h = 1; h < n; h <<= 1) {
      for (let j = 0; j < h; j++) {
        // j/(2h) == (j*n/(2h))/n: same angle as the classic table index j*step.
        const a = (2 * Math.PI * (j * (n / (2 * h)))) / n;
        this.twr[h - 1 + j] = Math.cos(a);
        this.twi[h - 1 + j] = -Math.sin(a);
      }
    }
  }

  /** Forward transform in place (natural-order input and output). */
  transform(re, im) {
    const n = this.n, rev = this.rev;
    for (let i = 0; i < n; i++) {
      const j = rev[i];
      if (j > i) {
        let t = re[i]; re[i] = re[j]; re[j] = t;
        t = im[i]; im[i] = im[j]; im[j] = t;
      }
    }
    this.transformPermuted(re, im);
  }

  /** Forward transform of input already stored in bit-reversed order; natural-order output. */
  transformPermuted(re, im) {
    const n = this.n;
    if (n < 2) return;
    // Stage 1 (size 2): twiddle 1.
    for (let a = 0; a < n; a += 2) {
      const b = a + 1;
      const xr = re[b], xi = im[b];
      re[b] = re[a] - xr; im[b] = im[a] - xi;
      re[a] += xr; im[a] += xi;
    }
    if (n < 4) return;
    // Stage 2 (size 4): twiddles 1 and -i.
    for (let s0 = 0; s0 < n; s0 += 4) {
      const a0 = s0, b0 = s0 + 2, a1 = s0 + 1, b1 = s0 + 3;
      let xr = re[b0], xi = im[b0];
      re[b0] = re[a0] - xr; im[b0] = im[a0] - xi;
      re[a0] += xr; im[a0] += xi;
      // (re + i im) * (-i) = im - i re
      xr = im[b1]; xi = -re[b1];
      re[b1] = re[a1] - xr; im[b1] = im[a1] - xi;
      re[a1] += xr; im[a1] += xi;
    }
    const twr = this.twr, twi = this.twi;
    let h = 4;
    // Two radix-2 stages (half-sizes h and 2h) per pass: half the loads/stores.
    for (; 4 * h <= n; h <<= 2) {
      const size = h << 2, o1 = h - 1, o2 = 2 * h - 1;
      for (let s0 = 0; s0 < n; s0 += size) {
        for (let j = 0; j < h; j++) {
          const w1r = twr[o1 + j], w1i = twi[o1 + j];
          const w2r = twr[o2 + j], w2i = twi[o2 + j];
          const i0 = s0 + j, i1 = i0 + h, i2 = i1 + h, i3 = i2 + h;
          // stage h: (i0, i1), (i2, i3) with w1
          let br = re[i1], bi = im[i1];
          let tr = br * w1r - bi * w1i, ti = br * w1i + bi * w1r;
          const u0r = re[i0] + tr, u0i = im[i0] + ti, u1r = re[i0] - tr, u1i = im[i0] - ti;
          br = re[i3]; bi = im[i3];
          tr = br * w1r - bi * w1i; ti = br * w1i + bi * w1r;
          const u2r = re[i2] + tr, u2i = im[i2] + ti, u3r = re[i2] - tr, u3i = im[i2] - ti;
          // stage 2h: (i0, i2) with w2, (i1, i3) with w2 * (-i)
          tr = u2r * w2r - u2i * w2i; ti = u2r * w2i + u2i * w2r;
          re[i0] = u0r + tr; im[i0] = u0i + ti; re[i2] = u0r - tr; im[i2] = u0i - ti;
          const vr = u3r * w2i + u3i * w2r, vi = u3i * w2i - u3r * w2r; // (u3 * w2) * (-i)
          re[i1] = u1r + vr; im[i1] = u1i + vi; re[i3] = u1r - vr; im[i3] = u1i - vi;
        }
      }
    }
    for (; h < n; h <<= 1) {
      const size = h << 1, o = h - 1;
      for (let s0 = 0; s0 < n; s0 += size) {
        for (let j = 0; j < h; j++) {
          const wr = twr[o + j], wi = twi[o + j];
          const a = s0 + j, b = a + h;
          const br = re[b], bi = im[b];
          const xr = br * wr - bi * wi;
          const xi = br * wi + bi * wr;
          re[b] = re[a] - xr; im[b] = im[a] - xi;
          re[a] += xr; im[a] += xi;
        }
      }
    }
  }
}

/** Real-input FFT of size n via an n/2 complex FFT. Buffers are reused between calls. */
export class RealFFT {
  constructor(n) {
    if (n < 2 || (n & (n - 1)) !== 0) throw new Error(`RealFFT size must be a power of 2 >= 2, got ${n}`);
    this.n = n;
    const m = n >> 1;
    this.m = m;
    this.fft = new FFT(m);
    this.zr = new Float64Array(m);
    this.zi = new Float64Array(m);
    this.wr = new Float64Array(m);
    this.wi = new Float64Array(m);
    for (let k = 0; k < m; k++) {
      const a = (2 * Math.PI * k) / n;
      this.wr[k] = Math.cos(a);
      this.wi[k] = -Math.sin(a);
    }
    this.outRe = new Float64Array(m + 1);
    this.outIm = new Float64Array(m + 1);
  }

  /** Load input: x[off + i] * (window ? window[i] : 1) for i < len (len <= n), zero-padded to n.
   *  f32Mul: round each windowed sample to float32 (NumPy float32 * float32). */
  _load(x, off, len, window, f32Mul) {
    // Writes z[m] = x[2m] + i*x[2m+1] directly into bit-reversed order for transformPermuted.
    const zr = this.zr, zi = this.zi, m = this.m, n = this.n, rev = this.fft.rev;
    if (len > n) len = n;
    if (len === n && window) {
      if (f32Mul) {
        for (let i = 0, j = off; i < m; i++, j += 2) {
          const r = rev[i];
          zr[r] = fround(x[j] * window[2 * i]);
          zi[r] = fround(x[j + 1] * window[2 * i + 1]);
        }
      } else {
        for (let i = 0, j = off; i < m; i++, j += 2) {
          const r = rev[i];
          zr[r] = x[j] * window[2 * i];
          zi[r] = x[j + 1] * window[2 * i + 1];
        }
      }
      return;
    }
    if (len === n) {
      for (let i = 0, j = off; i < m; i++, j += 2) { const r = rev[i]; zr[r] = x[j]; zi[r] = x[j + 1]; }
      return;
    }
    zr.fill(0); zi.fill(0);
    for (let i = 0; i < len; i++) {
      let v = x[off + i];
      if (window) v = f32Mul ? fround(v * window[i]) : v * window[i];
      const r = rev[i >> 1];
      if (i & 1) zi[r] = v; else zr[r] = v;
    }
  }

  _post() {
    const m = this.m, zr = this.zr, zi = this.zi, Xr = this.outRe, Xi = this.outIm;
    if (m === 1) {
      Xr[0] = zr[0] + zi[0]; Xi[0] = 0;
      Xr[1] = zr[0] - zi[0]; Xi[1] = 0;
      return;
    }
    this.fft.transformPermuted(zr, zi);
    const wr = this.wr, wi = this.wi;
    Xr[0] = zr[0] + zi[0]; Xi[0] = 0;
    Xr[m] = zr[0] - zi[0]; Xi[m] = 0;
    for (let k = 1; k < m; k++) {
      const ar = zr[k], ai = zi[k], br = zr[m - k], bi = zi[m - k];
      const fer = 0.5 * (ar + br), fei = 0.5 * (ai - bi);
      const for_ = 0.5 * (ai + bi), foi = -0.5 * (ar - br);
      const c = wr[k], s = wi[k];
      Xr[k] = fer + c * for_ - s * foi;
      Xi[k] = fei + c * foi + s * for_;
    }
  }

  /** Spectrum of the (windowed, zero-padded) input; returns {re, im} views (length n/2+1, reused). */
  forward(x, off = 0, len = x.length - off, window = null, f32Mul = false) {
    this._load(x, off, len, window, f32Mul);
    this._post();
    return { re: this.outRe, im: this.outIm };
  }

  /** |X_k|^2 for k = 0..n/2 into out (Float64Array(n/2+1)). */
  power(x, off = 0, len = x.length - off, window = null, out = null, f32Mul = false) {
    this._load(x, off, len, window, f32Mul);
    this._post();
    const m = this.m, Xr = this.outRe, Xi = this.outIm;
    if (!out) out = new Float64Array(m + 1);
    for (let k = 0; k <= m; k++) out[k] = Xr[k] * Xr[k] + Xi[k] * Xi[k];
    return out;
  }
}

const _rfftCache = new Map();
/** Cached RealFFT instance per size (shares buffers: don't interleave calls of the same size). */
export function getRealFFT(n) {
  let f = _rfftCache.get(n);
  if (!f) { f = new RealFFT(n); _rfftCache.set(n, f); }
  return f;
}

/** Power spectrum |rfft(x, n)|^2 (zero-padded / truncated to n, like np.fft.rfft(x, n)). */
export function rfftPower(x, n) {
  return getRealFFT(n).power(x, 0, Math.min(x.length, n), null, new Float64Array((n >> 1) + 1));
}

export function nextPow2(len, min = 1) {
  let n = min;
  while (n < len) n *= 2;
  return n;
}

// -- windows ---------------------------------------------------------------------------

/** Periodic Hann: 0.5 - 0.5*cos(2*pi*k/N). */
export function hannPeriodic(n) {
  const w = new Float64Array(n);
  for (let k = 0; k < n; k++) w[k] = 0.5 - 0.5 * Math.cos((2 * Math.PI * k) / n);
  return w;
}

/** Symmetric Hann exactly as np.hanning: 0.5 + 0.5*cos(pi*m/(M-1)), m = 1-M, 3-M, ..., M-1. */
export function hannSymmetric(n) {
  const w = new Float64Array(n);
  if (n === 1) { w[0] = 1; return w; }
  for (let k = 0; k < n; k++) {
    const m = 1 - n + 2 * k;
    w[k] = 0.5 + 0.5 * Math.cos((Math.PI * m) / (n - 1));
  }
  return w;
}

// -- filters ---------------------------------------------------------------------------

/** scipy.signal.sosfilt (direct form II transposed) in place on x (Float64Array).
 *  zi: Float64Array(nSections*2) of initial states (modified in place to the final state). */
export function sosfilt(sos, x, zi) {
  const ns = sos.length, n = x.length;
  if (ns === 4) return sosfilt4(sos, x, zi);
  for (let s = 0; s < ns; s++) {
    const b0 = sos[s][0], b1 = sos[s][1], b2 = sos[s][2], a1 = sos[s][4], a2 = sos[s][5];
    let z0 = zi[2 * s], z1 = zi[2 * s + 1];
    // Section-by-section gives the same arithmetic as scipy's sample-by-sample loop.
    for (let i = 0; i < n; i++) {
      const xc = x[i];
      const y = b0 * xc + z0;
      z0 = b1 * xc - a1 * y + z1;
      z1 = b2 * xc - a2 * y;
      x[i] = y;
    }
    zi[2 * s] = z0; zi[2 * s + 1] = z1;
  }
  return x;
}

// Four sections (every 4th-order Butterworth band-pass here), all state in locals: one pass.
function sosfilt4(sos, x, zi) {
  const n = x.length;
  const [p0, p1, p2, p3] = sos;
  const b00 = p0[0], b01 = p0[1], b02 = p0[2], a01 = p0[4], a02 = p0[5];
  const b10 = p1[0], b11 = p1[1], b12 = p1[2], a11 = p1[4], a12 = p1[5];
  const b20 = p2[0], b21 = p2[1], b22 = p2[2], a21 = p2[4], a22 = p2[5];
  const b30 = p3[0], b31 = p3[1], b32 = p3[2], a31 = p3[4], a32 = p3[5];
  let z00 = zi[0], z01 = zi[1], z10 = zi[2], z11 = zi[3], z20 = zi[4], z21 = zi[5], z30 = zi[6], z31 = zi[7];
  for (let i = 0; i < n; i++) {
    const x0 = x[i];
    const y0 = b00 * x0 + z00;
    z00 = b01 * x0 - a01 * y0 + z01;
    z01 = b02 * x0 - a02 * y0;
    const y1 = b10 * y0 + z10;
    z10 = b11 * y0 - a11 * y1 + z11;
    z11 = b12 * y0 - a12 * y1;
    const y2 = b20 * y1 + z20;
    z20 = b21 * y1 - a21 * y2 + z21;
    z21 = b22 * y1 - a22 * y2;
    const y3 = b30 * y2 + z30;
    z30 = b31 * y2 - a31 * y3 + z31;
    z31 = b32 * y2 - a32 * y3;
    x[i] = y3;
  }
  zi[0] = z00; zi[1] = z01; zi[2] = z10; zi[3] = z11; zi[4] = z20; zi[5] = z21; zi[6] = z30; zi[7] = z31;
  return x;
}

/** scipy.signal.sosfiltfilt(sos, x) with padtype="odd".
 *  bp = {sos, zi, padlen} (params.rates[sr].bandpass).
 *  f32: the Python input array is float32, so the odd extension is computed in float32. */
export function sosfiltfilt(bp, x, f32 = false) {
  const { sos, zi, padlen } = bp;
  const n = x.length, edge = padlen;
  if (n <= edge) throw new Error(`sosfiltfilt: input length ${n} must exceed padlen ${edge}`);
  const N = n + 2 * edge;
  const ext = new Float64Array(N);
  const x0 = x[0], xl = x[n - 1];
  for (let i = 0; i < edge; i++) {
    const vl = 2 * x0 - x[edge - i];
    const vr = 2 * xl - x[n - 2 - i];
    ext[i] = f32 ? fround(vl) : vl;
    ext[edge + n + i] = f32 ? fround(vr) : vr;
  }
  for (let i = 0; i < n; i++) ext[edge + i] = x[i];
  const ns = sos.length;
  const state = new Float64Array(2 * ns);
  const e0 = ext[0];
  for (let s = 0; s < ns; s++) { state[2 * s] = zi[s][0] * e0; state[2 * s + 1] = zi[s][1] * e0; }
  sosfilt(sos, ext, state);
  ext.reverse();
  const y0 = ext[0];
  for (let s = 0; s < ns; s++) { state[2 * s] = zi[s][0] * y0; state[2 * s + 1] = zi[s][1] * y0; }
  sosfilt(sos, ext, state);
  ext.reverse();
  return ext.slice(edge, edge + n);
}

// -- reductions (NumPy summation order) -----------------------------------------------

/** np.add.reduce on a contiguous float64 run: NumPy's pairwise summation. */
export function pairwiseSum(a, off = 0, n = a.length - off) {
  if (n < 8) {
    let r = 0;
    for (let i = 0; i < n; i++) r += a[off + i];
    return r;
  }
  if (n <= 128) {
    let r0 = a[off], r1 = a[off + 1], r2 = a[off + 2], r3 = a[off + 3];
    let r4 = a[off + 4], r5 = a[off + 5], r6 = a[off + 6], r7 = a[off + 7];
    const end = n - (n % 8);
    let i = 8;
    for (; i < end; i += 8) {
      const p = off + i;
      r0 += a[p]; r1 += a[p + 1]; r2 += a[p + 2]; r3 += a[p + 3];
      r4 += a[p + 4]; r5 += a[p + 5]; r6 += a[p + 6]; r7 += a[p + 7];
    }
    let res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7));
    for (; i < n; i++) res += a[off + i];
    return res;
  }
  let n2 = n >> 1;
  n2 -= n2 % 8;
  return pairwiseSum(a, off, n2) + pairwiseSum(a, off + n2, n - n2);
}

/** Same as pairwiseSum but every operation rounded to float32 (NumPy float32 reduction). */
export function pairwiseSumF32(a, off = 0, n = a.length - off) {
  if (n < 8) {
    let r = 0;
    for (let i = 0; i < n; i++) r = fround(r + a[off + i]);
    return r;
  }
  if (n <= 128) {
    let r0 = a[off], r1 = a[off + 1], r2 = a[off + 2], r3 = a[off + 3];
    let r4 = a[off + 4], r5 = a[off + 5], r6 = a[off + 6], r7 = a[off + 7];
    const end = n - (n % 8);
    let i = 8;
    for (; i < end; i += 8) {
      const p = off + i;
      r0 = fround(r0 + a[p]); r1 = fround(r1 + a[p + 1]); r2 = fround(r2 + a[p + 2]); r3 = fround(r3 + a[p + 3]);
      r4 = fround(r4 + a[p + 4]); r5 = fround(r5 + a[p + 5]); r6 = fround(r6 + a[p + 6]); r7 = fround(r7 + a[p + 7]);
    }
    let res = fround(fround(fround(r0 + r1) + fround(r2 + r3)) + fround(fround(r4 + r5) + fround(r6 + r7)));
    for (; i < n; i++) res = fround(res + a[off + i]);
    return res;
  }
  let n2 = n >> 1;
  n2 -= n2 % 8;
  return fround(pairwiseSumF32(a, off, n2) + pairwiseSumF32(a, off + n2, n - n2));
}

/** np.mean of a contiguous float64 run. */
export function mean(a, off = 0, n = a.length - off) {
  return pairwiseSum(a, off, n) / n;
}

/** np.std (ddof=0) of a contiguous float64 array. */
export function std(a) {
  const n = a.length, m = pairwiseSum(a, 0, n) / n;
  const d = new Float64Array(n);
  for (let i = 0; i < n; i++) { const v = a[i] - m; d[i] = v * v; }
  return Math.sqrt(pairwiseSum(d, 0, n) / n);
}

// -- order statistics ------------------------------------------------------------------

/** np.percentile(sorted, q) with the default "linear" method, on an ascending-sorted array. */
export function percentileSorted(s, q, off = 0, n = s.length - off) {
  const vi = (n - 1) * (q / 100);
  if (vi >= n - 1) return s[off + n - 1];
  if (vi < 0) return s[off];
  const prev = Math.floor(vi);
  const g = vi - prev;
  const a = s[off + prev], b = s[off + prev + 1];
  const d = b - a;
  return g >= 0.5 ? b - d * (1 - g) : a + d * g;
}

/** np.percentile(values, q) (linear). Does not modify the input. */
export function percentileLinear(values, q) {
  const s = Float64Array.from(values).sort();
  return percentileSorted(s, q);
}

/** np.median on an ascending-sorted run. */
export function medianSorted(s, off = 0, n = s.length - off) {
  const h = n >> 1;
  return n % 2 ? s[off + h] : (s[off + h - 1] + s[off + h]) / 2;
}

/** np.median(values). Does not modify the input. */
export function median(values) {
  const s = Float64Array.from(values).sort();
  return medianSorted(s);
}

/** Partially reorders a[off:off+n] in place so that a[off+k] holds the k-th smallest value
 *  (0-based), smaller-or-equal values before it and larger-or-equal after (quickselect).
 *  Returns that value. O(n) on average; exact order statistic (same value as after a sort). */
export function selectK(a, k, off = 0, n = a.length - off) {
  let lo = off, hi = off + n - 1;
  const target = off + k;
  while (hi > lo) {
    // median-of-three pivot
    const mid = (lo + hi) >>> 1;
    let x = a[lo], y = a[mid], z = a[hi];
    if (x > y) { const t = x; x = y; y = t; }
    if (y > z) { y = z; if (x > y) y = x; }
    const pivot = y;
    let i = lo, j = hi;
    while (i <= j) {
      while (a[i] < pivot) i++;
      while (a[j] > pivot) j--;
      if (i <= j) { const t = a[i]; a[i] = a[j]; a[j] = t; i++; j--; }
    }
    if (target <= j) hi = j;
    else if (target >= i) lo = i;
    else break; // a[j+1..i-1] all equal the pivot
  }
  return a[target];
}

/** Smallest value in a[from:to]. */
function minRange(a, from, to) {
  let m = a[from];
  for (let i = from + 1; i < to; i++) if (a[i] < m) m = a[i];
  return m;
}

/** np.percentile (linear) via selection; reorders a[off:off+n] in place.
 *  fn: optional monotone non-decreasing map applied to the order statistics before
 *  interpolating (percentile of fn(a) without computing fn for every element). */
export function percentileSelect(a, q, off = 0, n = a.length - off, fn = null) {
  const vi = (n - 1) * (q / 100);
  if (vi >= n - 1) {
    let m = a[off];
    for (let i = 1; i < n; i++) if (a[off + i] > m) m = a[off + i];
    return fn ? fn(m) : m;
  }
  if (vi < 0) { const m = minRange(a, off, off + n); return fn ? fn(m) : m; }
  const prev = Math.floor(vi);
  const g = vi - prev;
  let lo = selectK(a, prev, off, n);
  let hi = minRange(a, off + prev + 1, off + n);
  if (fn) { lo = fn(lo); hi = fn(hi); }
  const d = hi - lo;
  return g >= 0.5 ? hi - d * (1 - g) : lo + d * g;
}

/** np.median via selection; reorders a[off:off+n] in place. fn: as in percentileSelect. */
export function medianSelect(a, off = 0, n = a.length - off, fn = null) {
  const h = n >> 1;
  if (n % 2) { const m = selectK(a, h, off, n); return fn ? fn(m) : m; }
  let lo = selectK(a, h - 1, off, n);
  let hi = minRange(a, off + h, off + n);
  if (fn) { lo = fn(lo); hi = fn(hi); }
  return (lo + hi) / 2;
}

// -- misc ------------------------------------------------------------------------------

/** np.convolve(x, ones(3)/3, mode="same") for len(x) >= 3 (zero-padded edges). */
export function convolveSame3(x) {
  const n = x.length, c = 1 / 3, out = new Float64Array(n);
  if (n === 0) return out;
  if (n < 3) throw new Error("convolveSame3 needs at least 3 samples");
  out[0] = x[0] * c + x[1] * c;
  for (let i = 1; i < n - 1; i++) out[i] = (x[i - 1] * c + x[i] * c) + x[i + 1] * c;
  out[n - 1] = x[n - 2] * c + x[n - 1] * c;
  return out;
}

/** General np.convolve(x, k, mode="same") for len(x) >= len(k) (zero-padded edges). */
export function convolveSame(x, k) {
  const n = x.length, m = k.length;
  if (m > n) throw new Error("convolveSame: kernel longer than signal");
  const out = new Float64Array(n), shift = (m - 1) >> 1;
  for (let i = 0; i < n; i++) {
    let s = 0;
    const c = i + shift; // full-mode index
    for (let j = 0; j < m; j++) {
      const xi = c - j;
      if (xi >= 0 && xi < n) s += x[xi] * k[j];
    }
    out[i] = s;
  }
  return out;
}

/** np.searchsorted(a, v, side="left") on a[lo:hi]: first index i with a[i] >= v. */
export function searchsortedLeft(a, v, lo = 0, hi = a.length) {
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (a[mid] < v) lo = mid + 1; else hi = mid;
  }
  return lo;
}

/** Python float floor division vx // wx (CPython's fmod-based algorithm). */
export function pyFloorDiv(vx, wx) {
  let mod = vx % wx;
  let div = (vx - mod) / wx;
  if (mod) {
    if ((wx < 0) !== (mod < 0)) { mod += wx; div -= 1.0; }
  }
  let floordiv;
  if (div) {
    floordiv = Math.floor(div);
    if (div - floordiv > 0.5) floordiv += 1.0;
  } else {
    floordiv = 0 * (vx / wx);
  }
  return floordiv;
}

/** np.interp(x, arange(n), fp) for a single x. */
export function interpUniform(x, fp, n = fp.length) {
  if (x > n - 1) return fp[n - 1];
  if (x < 0) return fp[0];
  if (x === n - 1) return fp[n - 1];
  const j = Math.floor(x);
  const slope = fp[j + 1] - fp[j];
  let r = slope * (x - j) + fp[j];
  if (Number.isNaN(r)) r = slope * (x - (j + 1)) + fp[j + 1];
  return r;
}

/** Concatenate Float32Arrays. */
export function concatF32(parts) {
  let n = 0;
  for (const p of parts) n += p.length;
  const out = new Float32Array(n);
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

export const F32_1E_20 = fround(1e-20);

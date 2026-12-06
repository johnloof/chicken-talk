// Phone feature vector, repetition rate and note features: port of chicken_talk/portable.py
// (phone_features) and chicken_talk/features.py (repetition_rate, note_features).

import { getRealFFT, hannPeriodic, sosfiltfilt, pairwiseSum, searchsortedLeft, nextPow2 } from "./dsp.js";

const _hannCache = new Map();
function hannP(n) {
  let w = _hannCache.get(n);
  if (!w) { w = hannPeriodic(n); _hannCache.set(n, w); }
  return w;
}

const _melCache = new WeakMap();
/** Mel matrix (bins x mels) as per-mel sparse rows: {lo, hi, w: Float64Array(hi-lo)}. */
function melRows(rp) {
  let rows = _melCache.get(rp);
  if (rows) return rows;
  const mel = rp.mel, nb = mel.length, nm = mel[0].length;
  rows = [];
  for (let m = 0; m < nm; m++) {
    let lo = -1, hi = -1;
    for (let k = 0; k < nb; k++) if (mel[k][m] !== 0) { if (lo < 0) lo = k; hi = k + 1; }
    if (lo < 0) { lo = 0; hi = 0; }
    const w = new Float64Array(hi - lo);
    for (let k = lo; k < hi; k++) w[k - lo] = mel[k][m];
    rows.push({ lo, hi, w });
  }
  _melCache.set(rp, rows);
  return rows;
}

function rateParams(params, sr) {
  const rp = params.rates[String(sr)];
  if (!rp) throw new Error(`no parameters for sample rate ${sr}`);
  return rp;
}

/** features.repetition_rate(audio, sr): syllable repetition rate (Hz), 0 if not periodic.
 *  audio is float32 (as in every Python caller). */
export function repetitionRate(audio, sr, params) {
  const rep = params.repetition, envHop = rep.env_hop;
  if (audio.length < 4 * envHop || audio.length <= 27) return 0.0;
  const band = sosfiltfilt(rateParams(params, sr).bandpass, audio, true);
  const n = Math.floor(band.length / envHop);
  const env = new Float64Array(n);
  const sq = new Float64Array(envHop);
  for (let i = 0; i < n; i++) {
    const o = i * envHop;
    for (let j = 0; j < envHop; j++) { const v = band[o + j]; sq[j] = v * v; }
    env[i] = Math.sqrt(pairwiseSum(sq, 0, envHop) / envHop);
  }
  const m = pairwiseSum(env, 0, n) / n;
  const dev = new Float64Array(n);
  for (let i = 0; i < n; i++) { const v = env[i] - m; dev[i] = v * v; }
  const sd = Math.sqrt(pairwiseSum(dev, 0, n) / n);
  if (!(m > 0) || sd / m < 0.1) return 0.0;
  for (let i = 0; i < n; i++) env[i] -= m;
  const frameRate = sr / envHop;
  const lo = Math.trunc(frameRate / rep.fmax);
  const hi = Math.min(Math.trunc(frameRate / rep.fmin), n - 2);
  const L = hi + 1; // ac[:hi+1]
  if (L < 3) return 0.0;
  const ac = new Float64Array(L + 1); // need ac[p+1] with p <= hi - 1 ... computed up to index hi+1
  const lags = Math.min(L + 1, n);
  for (let k = 0; k < lags; k++) {
    let s = 0;
    for (let i = 0; i + k < n; i++) s += env[i + k] * env[i];
    ac[k] = s;
  }
  const a0 = ac[0];
  for (let k = 0; k < lags; k++) ac[k] /= a0;
  // scipy.signal.find_peaks(ac[:hi+1]) with default arguments (plateaus -> midpoint).
  const peaks = [];
  let i = 1;
  const iMax = L - 1;
  while (i < iMax) {
    if (ac[i - 1] < ac[i]) {
      let ahead = i + 1;
      while (ahead < iMax && ac[ahead] === ac[i]) ahead++;
      if (ac[ahead] < ac[i]) {
        peaks.push((i + ahead - 1) >> 1);
        i = ahead;
      }
    }
    i++;
  }
  const kept = peaks.filter((p) => p >= lo);
  if (!kept.length) return 0.0;
  let best = -Infinity;
  for (const p of kept) if (ac[p] > best) best = ac[p];
  if (best < 0.2) return 0.0;
  let p = kept[0];
  for (const q of kept) if (ac[q] >= 0.8 * best) { p = q; break; }
  const a = ac[p - 1], b = ac[p], c = ac[p + 1];
  const denom = a - 2 * b + c;
  const offset = denom ? (0.5 * (a - c)) / denom : 0.0;
  return frameRate / (p + offset);
}

function medianOf(values) {
  const s = Float64Array.from(values).sort();
  const n = s.length, h = n >> 1;
  return n % 2 ? s[h] : (s[h - 1] + s[h]) / 2;
}

/**
 * features.note_features: notes above params.notes.low_hz ->
 * [notes/s, median note s, median pitch slope Hz/s, fraction rising, median peak Hz].
 * Recipe in the Python docstring: periodic Hann STFT (n_fft, hop, frames from 0, zero-padded
 * if short), bins low_hz <= f <= min(band_high_hz, sr/2), loud frames within drop_db of the
 * loudest, a note = run of >= min_frames loud frames.
 */
export function noteFeatures(audio, sr, params) {
  const np_ = params.notes, NFFT = np_.n_fft, HOP = np_.hop;
  const duration = Math.max(audio.length, 1) / sr;
  const xlen = Math.max(audio.length, NFFT);
  const nF = 1 + Math.floor((xlen - NFFT) / HOP);
  const nb = NFFT / 2 + 1;
  const fHigh = Math.min(params.features.band_high_hz, sr / 2);
  let kLo = -1, kHi = -1;
  for (let k = 0; k < nb; k++) {
    const f = (k * sr) / NFFT;
    if (f >= np_.low_hz && f <= fHigh) { if (kLo < 0) kLo = k; kHi = k + 1; }
  }
  const fft = getRealFFT(NFFT), win = hannP(NFFT), P = new Float64Array(nb);
  const level = new Float64Array(nF), peak = new Float64Array(nF);
  for (let fi = 0; fi < nF; fi++) {
    const off = fi * HOP;
    fft.power(audio, off, Math.min(NFFT, audio.length - off), win, P);
    level[fi] = 10 * Math.log10(pairwiseSum(P, kLo, kHi - kLo) + 1e-10);
    let best = kLo;
    for (let k = kLo + 1; k < kHi; k++) if (P[k] > P[best]) best = k;
    peak[fi] = (best * sr) / NFFT;
  }
  let mx = -Infinity;
  for (let i = 0; i < nF; i++) if (level[i] > mx) mx = level[i];
  const thr = mx - np_.drop_db;
  const loud = new Uint8Array(nF);
  for (let i = 0; i < nF; i++) loud[i] = level[i] >= thr ? 1 : 0;
  const slopes = [], durs = [];
  let i = 0;
  while (i < nF) {
    if (!loud[i]) { i++; continue; }
    let j = i;
    while (j < nF && loud[j]) j++;
    const run = j - i;
    if (run >= np_.min_frames) {
      const k = Math.max(1, Math.floor(run / 3));
      const dt = ((run - k) * HOP) / sr;
      slopes.push((medianOf(peak.subarray(j - k, j)) - medianOf(peak.subarray(i, i + k))) / dt);
      durs.push((run * HOP) / sr);
    }
    i = j;
  }
  if (!slopes.length) return [0.0, 0.0, 0.0, 0.5, 0.0];
  const lim = np_.slope_limit;
  const ms = Math.min(lim, Math.max(-lim, medianOf(slopes)));
  let rising = 0;
  for (const s of slopes) if (s > 0) rising++;
  const loudPeaks = [];
  for (let f = 0; f < nF; f++) if (loud[f]) loudPeaks.push(peak[f]);
  return [slopes.length / duration, medianOf(durs), ms, rising / slopes.length, medianOf(loudPeaks)];
}

/** portable.bandwidth_90: 90% energy span (Hz) of the whole event's chicken-band spectrum. */
export function bandwidth90(audio, sr, params) {
  const fp = params.features;
  const n = nextPow2(Math.max(audio.length, 2), 2);
  const spec = getRealFFT(n).power(audio, 0, audio.length, null, new Float64Array((n >> 1) + 1));
  const nbins = spec.length;
  let kLo = -1, kHi = -1;
  for (let k = 0; k < nbins; k++) {
    const f = (k * sr) / n;
    if (f >= fp.band_low_hz && f <= fp.band_high_hz) { if (kLo < 0) kLo = k; kHi = k + 1; }
  }
  if (kLo < 0) return 0.0;
  const len = kHi - kLo;
  const total = pairwiseSum(spec, kLo, len);
  if (!(total > 0)) return 0.0;
  const cdf = new Float64Array(len);
  let c = 0;
  for (let i = 0; i < len; i++) { c += spec[kLo + i]; cdf[i] = c / total; }
  const i95 = searchsortedLeft(cdf, 0.95), i05 = searchsortedLeft(cdf, 0.05);
  const freq = (i) => ((kLo + i) * sr) / n;
  return freq(i95) - freq(i05);
}

function nanToNum(v) {
  if (Number.isNaN(v)) return 0;
  if (v === Infinity) return Number.MAX_VALUE;
  if (v === -Infinity) return -Number.MAX_VALUE;
  return v;
}

/** portable.phone_features(audio, sr) -> Float64Array(79). */
export function phoneFeatures(audio, sr, params) {
  const fp = params.features, NFFT = fp.n_fft, HOP = fp.hop, NM = fp.n_mels, EPS = fp.eps;
  const rp = rateParams(params, sr);
  const rows = melRows(rp);
  const duration = Math.max(audio.length, 1) / sr;

  // power_frames: zero-pad to N_FFT, frames from sample 0, hop HOP, periodic Hann.
  const xlen = Math.max(audio.length, NFFT);
  const nF = 1 + Math.floor((xlen - NFFT) / HOP);
  const nb = NFFT / 2 + 1;
  const fft = getRealFFT(NFFT), win = hannP(NFFT);
  const melDb = new Float64Array(nF * NM);
  const centroid = new Float64Array(nF), bandwidth = new Float64Array(nF), flatness = new Float64Array(nF);
  const P = new Float64Array(nb), S = new Float64Array(nb), tmp = new Float64Array(nb);
  const freqs = new Float64Array(nb);
  for (let k = 0; k < nb; k++) freqs[k] = (k * sr) / NFFT;

  for (let fi = 0; fi < nF; fi++) {
    const off = fi * HOP;
    const avail = Math.min(NFFT, audio.length - off);
    fft.power(audio, off, avail, win, P);
    // mel
    for (let m = 0; m < NM; m++) {
      const { lo, hi, w } = rows[m];
      let s = 0;
      for (let k = lo; k < hi; k++) s += P[k] * w[k - lo];
      melDb[fi * NM + m] = 10 * Math.log10(s + EPS);
    }
    // spectral shape
    for (let k = 0; k < nb; k++) S[k] = Math.sqrt(P[k]);
    const sSum = pairwiseSum(S, 0, nb);
    let cen = 0, spread = 0;
    if (sSum > 0) {
      for (let k = 0; k < nb; k++) tmp[k] = S[k] * freqs[k];
      cen = pairwiseSum(tmp, 0, nb) / sSum;
      for (let k = 0; k < nb; k++) { const d = freqs[k] - cen; tmp[k] = S[k] * (d * d); }
      spread = pairwiseSum(tmp, 0, nb) / sSum;
    }
    centroid[fi] = cen;
    bandwidth[fi] = Math.sqrt(spread);
    for (let k = 0; k < nb; k++) tmp[k] = Math.log(P[k] > EPS ? P[k] : EPS);
    const logMean = pairwiseSum(tmp, 0, nb) / nb;
    for (let k = 0; k < nb; k++) tmp[k] = P[k] > EPS ? P[k] : EPS;
    flatness[fi] = Math.exp(logMean) / (pairwiseSum(tmp, 0, nb) / nb);
  }

  let gmax = -Infinity;
  for (let i = 0; i < melDb.length; i++) if (melDb[i] > gmax) gmax = melDb[i];
  const melRel = new Float64Array(nF * NM);
  for (let i = 0; i < melDb.length; i++) melRel[i] = melDb[i] - gmax;
  let lvMin = Infinity, lvMax = -Infinity;
  for (let fi = 0; fi < nF; fi++) {
    let mx = -Infinity;
    for (let m = 0; m < NM; m++) { const v = melDb[fi * NM + m]; if (v > mx) mx = v; }
    if (mx < lvMin) lvMin = mx;
    if (mx > lvMax) lvMax = mx;
  }
  let flux = 0.0;
  if (nF > 1) {
    const d = new Float64Array((nF - 1) * NM);
    for (let i = 0; i < d.length; i++) d[i] = Math.abs(melRel[i + NM] - melRel[i]);
    flux = pairwiseSum(d, 0, d.length) / d.length;
  }
  const melMean = new Float64Array(NM), melStd = new Float64Array(NM);
  for (let fi = 0; fi < nF; fi++) for (let m = 0; m < NM; m++) melMean[m] += melRel[fi * NM + m];
  for (let m = 0; m < NM; m++) melMean[m] /= nF;
  for (let fi = 0; fi < nF; fi++) for (let m = 0; m < NM; m++) {
    const v = melRel[fi * NM + m] - melMean[m];
    melStd[m] += v * v;
  }
  for (let m = 0; m < NM; m++) melStd[m] = Math.sqrt(melStd[m] / nF);

  const meanOf = (a) => pairwiseSum(a, 0, a.length) / a.length;
  const stdOf = (a) => {
    const mu = meanOf(a), d = new Float64Array(a.length);
    for (let i = 0; i < a.length; i++) { const v = a[i] - mu; d[i] = v * v; }
    return Math.sqrt(meanOf(d));
  };

  const out = new Float64Array(2 + 2 * NM + 8 + 5);
  out[0] = duration;
  out[1] = Math.log(duration);
  out.set(melMean, 2);
  out.set(melStd, 2 + NM);
  let o = 2 + 2 * NM;
  out[o++] = flux;
  out[o++] = lvMax - lvMin;
  out[o++] = meanOf(centroid);
  out[o++] = stdOf(centroid);
  out[o++] = meanOf(bandwidth);
  out[o++] = meanOf(flatness);
  out[o++] = bandwidth90(audio, sr, params);
  out[o++] = repetitionRate(audio, sr, params);
  out.set(noteFeatures(audio, sr, params), o);
  for (let i = 0; i < out.length; i++) out[i] = nanToNum(out[i]);
  return out;
}

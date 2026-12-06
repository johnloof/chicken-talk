// Finer call types inside "cluck" and "alarm" events, from their pulse structure.
// Port of chicken_talk/calltype.py (the reference; its docstring says which thresholds
// are published measurements and which are guesses). Constants: params.json "calltype".
//
//   cluck -> food_call (fast pulses, short bout), contentment_trill (very fast pulses),
//            gakel (long, slow, long notes) or plain cluck
//   alarm -> ground_alarm (series of pulses), aerial_alarm (one long note) or alarm

import { sosfiltfilt, pairwiseSum, convolveSame, hannSymmetric, getRealFFT, percentileLinear } from "./dsp.js";
import { repetitionRate } from "./features.js";

function rateParams(params, sr) {
  const rp = params.rates[String(sr)];
  if (!rp) throw new Error(`no parameters for sample rate ${sr}`);
  return rp;
}

function medianNum(a) {
  const s = Float64Array.from(a).sort(), h = s.length >> 1;
  return s.length % 2 ? s[h] : (s[h - 1] + s[h]) / 2;
}

/** calltype.note_spans: [start_ms, end_ms] of the notes in an event. */
export function noteSpans(audio, sr, params) {
  const cp = params.calltype;
  if (audio.length < 64) return [];
  // Python converts to float64 before filtering.
  const band = sosfiltfilt(rateParams(params, sr).bandpass, Float64Array.from(audio), false);
  const hop = Math.max(1, Math.trunc(0.001 * sr));
  const n = Math.floor(band.length / hop);
  if (n < cp.smooth_ms) return [];
  const power = new Float64Array(n), sq = new Float64Array(hop);
  for (let i = 0; i < n; i++) {
    const o = i * hop;
    for (let j = 0; j < hop; j++) { const v = band[o + j]; sq[j] = v * v; }
    power[i] = pairwiseSum(sq, 0, hop) / hop;
  }
  const kernel = new Float64Array(cp.smooth_ms).fill(1 / cp.smooth_ms);
  const sm = convolveSame(power, kernel);
  const env = new Float64Array(n);
  let mx = -Infinity;
  for (let i = 0; i < n; i++) { env[i] = 10 * Math.log10(sm[i] + 1e-20); if (env[i] > mx) mx = env[i]; }
  if (mx - percentileLinear(env, 10) < cp.min_contrast_db) return []; // nothing stands out
  const thr = mx - cp.drop_db;
  const spans = [];
  let i = 0;
  while (i < n) {
    if (env[i] > thr) {
      let j = i;
      while (j < n && env[j] > thr) j++;
      if (spans.length && i - spans[spans.length - 1][1] <= cp.bridge_ms) spans[spans.length - 1][1] = j;
      else spans.push([i, j]);
      i = j;
    } else {
      i++;
    }
  }
  return spans.filter(([s, e]) => e - s >= cp.min_note_ms);
}

/** calltype.noisiness: median spectral flatness (chicken band) of frames within 15 dB of the loudest. */
export function noisiness(audio, sr, params) {
  const cp = params.calltype, fp = params.features;
  const NFFT = cp.noisiness_n_fft, HOP = cp.noisiness_hop;
  const xlen = Math.max(audio.length, NFFT);
  const nF = 1 + Math.floor((xlen - NFFT) / HOP);
  const nb = NFFT / 2 + 1;
  let kLo = -1, kHi = -1;
  for (let k = 0; k < nb; k++) {
    const f = (k * sr) / NFFT;
    if (f >= fp.band_low_hz && f <= fp.band_high_hz) { if (kLo < 0) kLo = k; kHi = k + 1; }
  }
  const len = kHi - kLo;
  const fft = getRealFFT(NFFT), win = hannSymmetric(NFFT), P = new Float64Array(nb);
  const level = new Float64Array(nF), flat = new Float64Array(nF);
  const band = new Float64Array(len), logs = new Float64Array(len);
  for (let fi = 0; fi < nF; fi++) {
    const off = fi * HOP;
    fft.power(audio, off, Math.min(NFFT, audio.length - off), win, P);
    for (let k = 0; k < len; k++) { band[k] = P[kLo + k] + 1e-20; logs[k] = Math.log(band[k]); }
    const sum = pairwiseSum(band, 0, len);
    level[fi] = 10 * Math.log10(sum);
    flat[fi] = Math.exp(pairwiseSum(logs, 0, len) / len) / (sum / len);
  }
  let mx = -Infinity;
  for (let i = 0; i < nF; i++) if (level[i] > mx) mx = level[i];
  const loud = [];
  for (let i = 0; i < nF; i++) if (level[i] >= mx - cp.noisiness_loud_db) loud.push(flat[i]);
  return medianNum(loud);
}

/** calltype.measure -> {kind: 'unclear', notes, noteMs, longestNoteMs, gapMs, rate, pulseRate, durationS, noisiness} */
export function measure(audio, sr, params) {
  const spans = noteSpans(audio, sr, params);
  if (!spans.length) {
    return { kind: 'unclear', notes: 0, noteMs: 0, longestNoteMs: 0, gapMs: null, rate: 0, pulseRate: 0,
      durationS: 0, noisiness: 0 };
  }
  const durs = spans.map(([s, e]) => e - s);
  const gaps = [];
  for (let k = 0; k < spans.length - 1; k++) gaps.push(spans[k + 1][0] - spans[k][1]);
  const spanS = (spans[spans.length - 1][1] - spans[0][0]) / 1000;
  const onsetsS = (spans[spans.length - 1][0] - spans[0][0]) / 1000;
  const rate = spans.length > 1 && onsetsS > 0 ? (spans.length - 1) / onsetsS : 0;
  const f32 = audio instanceof Float32Array ? audio : Float32Array.from(audio);
  return {
    kind: 'unclear', notes: spans.length, noteMs: medianNum(durs), longestNoteMs: Math.max(...durs),
    gapMs: gaps.length ? medianNum(gaps) : null, rate, pulseRate: repetitionRate(f32, sr, params),
    durationS: spanS, noisiness: noisiness(audio, sr, params),
  };
}

export function cluckKind(s, cp) {
  if (s.durationS >= cp.gakel_min_s && s.rate <= cp.gakel_max_rate && s.longestNoteMs >= cp.gakel_min_note_ms) {
    return 'gakel';
  }
  const fastNotes = s.notes >= 4 && s.rate >= cp.trill_min_rate;
  const fusedPurr = s.notes <= 2 && cp.trill_envelope_rate[0] <= s.pulseRate
    && s.pulseRate <= cp.trill_envelope_rate[1];
  if ((fastNotes || fusedPurr) && s.durationS >= 0.3) return 'contentment_trill';
  if (s.notes >= cp.food_min_notes && cp.food_rate[0] <= s.rate && s.rate <= cp.food_rate[1]
      && s.durationS <= cp.food_max_s) return 'food_call';
  return 'cluck';
}

export function alarmKind(s, cp) {
  if (s.notes >= cp.ground_min_notes && cp.ground_rate[0] <= s.rate && s.rate <= cp.ground_rate[1]) {
    return 'ground_alarm';
  }
  if (s.notes <= 2 && cp.aerial_note_s[0] * 1000 <= s.longestNoteMs && s.longestNoteMs <= cp.aerial_note_s[1] * 1000) {
    return 'aerial_alarm';
  }
  return 'alarm';
}

/** calltype.call_shape(audio, sr, label): measure, then classify within "cluck" or "alarm". */
export function callShape(audio, sr, params, label = 'cluck') {
  const s = measure(audio, sr, params);
  if (s.notes) s.kind = label === 'alarm' ? alarmKind(s, params.calltype) : cluckKind(s, params.calltype);
  return s;
}

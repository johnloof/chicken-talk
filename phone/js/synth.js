// English phrase -> chicken audio, assembled from real recorded clips.
// Port of chicken_talk/synthesize.py. Every phrase names a clip category (its
// `vocalization`); a phrase is playable when clips.json has at least min_playable_clips
// clips of that category. How a category is rendered (clips.json "bouts"):
//   bout categories (chick peeps, clucks, cackles): clips strung together until the
//     target length, separated by gaps sampled from the real gaps in the recordings
//   single categories (crow, alarms, gakel): one whole clip
// Output: lead silence, faint pink room tone, 4th-order Butterworth high-pass at the
// category's highpass_hz applied forward and backward (zero phase), peak limited.

import { phraseMap } from './interpret.js';

const dbToAmp = (db) => 10 ** (db / 20);

export class UnsupportedPhrase extends Error {}

/** Look up a phrase by id or English text (case/punctuation-insensitive). */
export function findPhrase(query, phrases) {
  const map = phraseMap(phrases);
  if (map.has(query)) return map.get(query);
  const norm = (s) => String(s).toLowerCase().replace(/[^a-z0-9 ]/g, ' ').split(/\s+/).filter(Boolean).join(' ');
  const q = norm(query);
  for (const p of map.values()) if (norm(p.english) === q || norm(p.id) === q) return p;
  throw new Error(`Unknown phrase "${query}"`);
}

/** Butterworth high-pass as biquad sections (RBJ cookbook, bilinear transform). */
function butterHighpassSections(order, fc, sr) {
  const sections = [];
  const w0 = (2 * Math.PI * fc) / sr;
  const cosw = Math.cos(w0);
  const sinw = Math.sin(w0);
  for (let k = 0; k < order / 2; k++) {
    const q = 1 / (2 * Math.cos((Math.PI * (2 * k + 1)) / (2 * order)));
    const alpha = sinw / (2 * q);
    const a0 = 1 + alpha;
    sections.push({
      b0: (1 + cosw) / 2 / a0, b1: -(1 + cosw) / a0, b2: (1 + cosw) / 2 / a0,
      a1: (-2 * cosw) / a0, a2: (1 - alpha) / a0,
    });
  }
  return sections;
}

function biquadInPlace(x, s, reverse) {
  let z1 = 0;
  let z2 = 0;
  const n = x.length;
  for (let j = 0; j < n; j++) {
    const i = reverse ? n - 1 - j : j;
    const v = x[i];
    const y = s.b0 * v + z1; // transposed direct form II
    z1 = s.b1 * v - s.a1 * y + z2;
    z2 = s.b2 * v - s.a2 * y;
    x[i] = y;
  }
}

export class Synth {
  /**
   * clipsJson: assets/clips.json; phrases: phrases.json (or a Map/array of phrases);
   * decodedBuffers: Map<clip id, Float32Array> at clipsJson.sample_rate (missing clips are skipped);
   * rng: () => [0, 1)
   */
  constructor(clipsJson, phrases, decodedBuffers, rng = Math.random) {
    this.cfg = clipsJson;
    this.sr = clipsJson.sample_rate || 44100;
    this.phrases = phraseMap(phrases);
    this.rng = rng;
    this.buffers = decodedBuffers instanceof Map ? decodedBuffers : new Map(Object.entries(decodedBuffers || {}));
    const have = (c) => this.buffers.has(c.id) && this.buffers.get(c.id).length > 0;
    this.byCategory = new Map();
    for (const c of (clipsJson.clips || []).filter(have)) {
      if (!this.byCategory.has(c.category)) this.byCategory.set(c.category, []);
      this.byCategory.get(c.category).push(c);
    }
    this.minClips = clipsJson.min_playable_clips ?? 3;
    this._normCache = new Map();
  }

  bout(category) {
    return (this.cfg.bouts || {})[category] || this.cfg.default_bout
      || { single: false, default_s: 2.0, max_s: 5.0, default_gap_s: 0.4, highpass_hz: 200.0, gaps: [] };
  }

  clipsFor(category) { return this.byCategory.get(category) || []; }

  isSupported(phrase) {
    if (typeof phrase === 'string') phrase = this.phrases.get(phrase);
    if (!phrase) return false;
    return this.clipsFor(phrase.vocalization).length >= this.minClips;
  }

  // -- random helpers -------------------------------------------------------------
  _choice(arr) { return arr[Math.min(arr.length - 1, Math.floor(this.rng() * arr.length))]; }
  _uniform(lo, hi) { return lo + (hi - lo) * this.rng(); }

  // -- clips ----------------------------------------------------------------------
  /** Clip audio normalised to target_rms_dbfs (AAC decoding can shift the level slightly). */
  _clip(c) {
    let a = this._normCache.get(c.id);
    if (!a) {
      const raw = this.buffers.get(c.id);
      let ss = 0;
      for (let i = 0; i < raw.length; i++) ss += raw[i] * raw[i];
      const rms = Math.sqrt(ss / raw.length) || 1e-12;
      const k = dbToAmp(this.cfg.target_rms_dbfs ?? -24) / rms;
      a = new Float32Array(raw.length);
      for (let i = 0; i < raw.length; i++) a[i] = raw[i] * k;
      this._normCache.set(c.id, a);
    }
    return a;
  }

  _silence(seconds) { return new Float32Array(Math.max(0, Math.round(seconds * this.sr))); }

  _gap(spec) {
    if (spec.gaps && spec.gaps.length) return this._choice(spec.gaps);
    return spec.default_gap_s * this._uniform(0.7, 1.3);
  }

  /** synthesize.Synthesizer.plan: [[clip, gap_s], ...] for a category. */
  plan(category, seconds = null) {
    const spec = this.bout(category);
    const clips = this.clipsFor(category);
    if (!clips.length) return [];
    if (spec.single) return [[this._choice(clips), 0.0]];
    const target = Math.min(spec.max_s, seconds && seconds > 0 ? seconds : spec.default_s);
    const plan = [];
    let total = 0;
    while (total < target) {
      const c = this._choice(clips), gap = this._gap(spec);
      plan.push([c, gap]);
      total += c.duration + gap;
    }
    plan[plan.length - 1][1] = 0.0;
    return plan;
  }

  _pinkNoise(n) {
    // Paul Kellet's economy pink filter on white noise, scaled to unit RMS.
    const out = new Float32Array(n);
    let b0 = 0;
    let b1 = 0;
    let b2 = 0;
    let ss = 0;
    for (let i = 0; i < n; i++) {
      const w = this.rng() * 2 - 1;
      b0 = 0.99765 * b0 + w * 0.0990460;
      b1 = 0.96300 * b1 + w * 0.2965164;
      b2 = 0.57000 * b2 + w * 1.0526913;
      const v = b0 + b1 + b2 + w * 0.1848;
      out[i] = v;
      ss += v * v;
    }
    const k = 1 / (Math.sqrt(ss / Math.max(1, n)) + 1e-12);
    for (let i = 0; i < n; i++) out[i] *= k;
    return out;
  }

  /** Mono Float32Array at this.sr, peak-limited to output_peak_dbfs. Throws UnsupportedPhrase.
   *  seconds: target bout length (null: the category's natural length; single sounds ignore it). */
  render(phraseOrId, seconds = null) {
    const phrase = typeof phraseOrId === 'string' ? findPhrase(phraseOrId, this.phrases) : phraseOrId;
    if (!this.isSupported(phrase)) {
      throw new UnsupportedPhrase(`"${phrase.english}" is not available yet: the app has too few recordings of this sound.`);
    }
    const parts = [];
    for (const [c, gap] of this.plan(phrase.vocalization, seconds)) {
      parts.push(this._clip(c));
      if (gap > 0) parts.push(this._silence(gap));
    }
    const lead = this._silence(this.cfg.lead_silence_s ?? 0.2);
    const all = [lead, ...parts, lead];
    const n = all.reduce((s, p) => s + p.length, 0);
    const audio = new Float64Array(n);
    let pos = 0;
    for (const p of all) {
      audio.set(p, pos);
      pos += p.length;
    }
    // Faint room tone: no digital silence in the gaps (as in the Python version).
    const noise = this._pinkNoise(n);
    const tone = dbToAmp(this.cfg.room_tone_dbfs ?? -70);
    for (let i = 0; i < n; i++) audio[i] += noise[i] * tone;
    // Zero-phase high-pass below the category's sound: forward then backward through each section.
    const sections = butterHighpassSections(4, this.bout(phrase.vocalization).highpass_hz, this.sr);
    for (const s of sections) biquadInPlace(audio, s, false);
    for (const s of sections) biquadInPlace(audio, s, true);
    let peak = 0;
    for (let i = 0; i < n; i++) peak = Math.max(peak, Math.abs(audio[i]));
    const limit = dbToAmp(this.cfg.output_peak_dbfs ?? -3);
    const k = peak > limit ? limit / peak : 1;
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) out[i] = audio[i] * k;
    return out;
  }
}

// Streaming sound-event detector: port of chicken_talk/capture.py EventDetector.

import { getRealFFT, hannSymmetric, medianSorted, percentileSorted, concatF32 } from "./dsp.js";

export class EventDetector {
  constructor(params, sampleRate) {
    const rp = params.rates[String(sampleRate)];
    if (!rp) throw new Error(`no detector parameters for sample rate ${sampleRate}`);
    const d = params.detector;
    this.sr = sampleRate;
    this.frameS = d.frame_s;
    this.onMargin = d.on_margin_db;
    this.offMargin = d.off_margin_db;
    this.relearnPercentile = d.floor_relearn_percentile; // null disables re-learning
    this.nfft = d.n_fft;
    this.hop = rp.hop;
    const hop = this.hop, nfft = this.nfft;
    this.mergeFrames = Math.round(d.merge_gap_s / d.frame_s);
    this.smearFrames = Math.ceil((nfft - hop) / hop) + d.smooth_frames - 1;
    this.minFrames = Math.max(1, Math.round(d.min_event_s / d.frame_s)) + this.smearFrames;
    this.maxFrames = Math.round(d.max_event_s / d.frame_s);
    this.padFrames = Math.round(d.pad_s / d.frame_s);
    this.warmupFrames = Math.round(d.warmup_s / d.frame_s);
    this.floorAlpha = d.frame_s / d.floor_tau_s;
    this.smoothKeep = d.smooth_frames - 1;

    this.bands = rp.detector_bands.map(([lo, hi]) => [lo, hi]);
    this.nBands = this.bands.length;
    this.bandW = this.bands.map(([lo, hi]) => 1 / (hi - lo));
    // np.hanning(N_FFT).astype("float32")
    const w = hannSymmetric(nfft);
    this.window = new Float32Array(nfft);
    for (let i = 0; i < nfft; i++) this.window[i] = w[i];
    this.fft = getRealFFT(nfft);
    this.spec = new Float64Array(nfft / 2 + 1);
    this.buf = new Float32Array(nfft); // last N_FFT samples (initially zeros = history)
    this.frame = new Float32Array(hop); // samples of the frame being filled
    this.frameFill = 0;
    this.prevPower = []; // last SMOOTH_FRAMES - 1 band-power vectors

    this.frameIndex = 0;
    this.floorDb = null;
    this.warmupLevels = [];
    this.preroll = [];

    this._active = false;
    this.eventFrames = [];
    this.eventStartFrame = 0;
    this.lastLoudFrame = 0;
    this.loudCount = 0;
    this.peakDb = -Infinity;
    this.eventLevels = [];
  }

  get active() { return this._active; }

  /** Feed a block of mono audio; return any events that finished. */
  process(block) {
    const events = [];
    const hop = this.hop;
    let i = 0;
    const n = block.length;
    while (i < n) {
      const take = Math.min(hop - this.frameFill, n - i);
      this.frame.set(block.subarray(i, i + take), this.frameFill);
      this.frameFill += take;
      i += take;
      if (this.frameFill === hop) {
        this.frameFill = 0;
        const ev = this._frame(this.frame.slice());
        if (ev) events.push(ev);
      }
    }
    return events;
  }

  /** End of stream: return the event in progress, if any. */
  flush() {
    const ev = this._active ? this._finish() : null;
    return ev ? [ev] : [];
  }

  _frame(frame) {
    const hop = this.hop, nfft = this.nfft, buf = this.buf;
    buf.copyWithin(0, hop);
    buf.set(frame, nfft - hop);
    const spec = this.fft.power(buf, 0, nfft, this.window, this.spec, true);
    const nb = this.nBands;
    const power = new Float64Array(nb);
    for (let b = 0; b < nb; b++) {
      const [lo, hi] = this.bands[b];
      const w = this.bandW[b];
      let s = 0;
      for (let k = lo; k < hi; k++) s += spec[k] * w;
      power[b] = s;
    }
    const prev = this.prevPower;
    const levels = new Float64Array(nb);
    for (let b = 0; b < nb; b++) {
      let s = 0;
      for (const p of prev) s += p[b];
      const sm = (power[b] + s) / (1 + prev.length);
      levels[b] = 10.0 * Math.log10(sm + 1e-20);
    }
    if (this.smoothKeep > 0) {
      prev.push(power);
      if (prev.length > this.smoothKeep) prev.shift();
    }
    return this._step(frame, levels);
  }

  _prerollPush(frame) {
    if (this.padFrames <= 0) return;
    this.preroll.push(frame);
    if (this.preroll.length > this.padFrames) this.preroll.shift();
  }

  _step(frame, levels) {
    const idx = this.frameIndex++;
    const nb = this.nBands;

    if (idx < this.warmupFrames) {
      this.warmupLevels.push(levels);
      this._prerollPush(frame);
      if (idx === this.warmupFrames - 1) {
        const m = this.warmupLevels.length, col = new Float64Array(m);
        this.floorDb = new Float64Array(nb);
        for (let b = 0; b < nb; b++) {
          for (let j = 0; j < m; j++) col[j] = this.warmupLevels[j][b];
          col.sort();
          this.floorDb[b] = medianSorted(col);
        }
        this.warmupLevels = [];
      }
      return null;
    }

    const floor = this.floorDb;
    let above = -Infinity;
    for (let b = 0; b < nb; b++) {
      const v = levels[b] - floor[b];
      if (v > above || Number.isNaN(v)) above = v;
    }

    if (!this._active) {
      if (above >= this.onMargin) {
        this._active = true;
        this.eventFrames = this.preroll.concat([frame]);
        this.eventLevels = [levels];
        this.eventStartFrame = idx - this.preroll.length;
        this.lastLoudFrame = this.eventFrames.length - 1;
        this.loudCount = 1;
        this.peakDb = above;
        this.preroll = [];
      } else {
        const a = this.floorAlpha;
        const nf = new Float64Array(nb);
        for (let b = 0; b < nb; b++) nf[b] = floor[b] + a * (levels[b] - floor[b]);
        this.floorDb = nf;
        this._prerollPush(frame);
      }
      return null;
    }

    this.eventFrames.push(frame);
    this.eventLevels.push(levels);
    if (above >= this.offMargin) {
      this.lastLoudFrame = this.eventFrames.length - 1;
      this.loudCount += 1;
      this.peakDb = Math.max(this.peakDb, above);
    }

    const quietFor = this.eventFrames.length - 1 - this.lastLoudFrame;
    if (quietFor >= this.mergeFrames) return this._finish();
    if (this.eventFrames.length >= this.maxFrames) {
      if (this.relearnPercentile !== null && this.relearnPercentile !== undefined) {
        const m = this.eventLevels.length, col = new Float64Array(m);
        const nf = new Float64Array(nb);
        for (let b = 0; b < nb; b++) {
          for (let j = 0; j < m; j++) col[j] = this.eventLevels[j][b];
          col.sort();
          const q = percentileSorted(col, this.relearnPercentile);
          nf[b] = Math.max(floor[b], q);
        }
        this.floorDb = nf;
      }
      return this._finish();
    }
    return null;
  }

  _finish() {
    const keep = Math.min(this.eventFrames.length, this.lastLoudFrame + 1 + this.padFrames);
    const frames = this.eventFrames.slice(0, keep);
    const trailing = this.eventFrames.slice(keep);
    const loud = this.loudCount;
    const startFrame = this.eventStartFrame;
    const peak = this.peakDb;

    this._active = false;
    this.eventFrames = [];
    this.eventLevels = [];
    this.loudCount = 0;
    this.peakDb = -Infinity;
    this.preroll = this.padFrames ? trailing.slice(-this.padFrames) : [];

    if (loud < this.minFrames) return null;
    const audio = concatF32(frames);
    const start = startFrame * this.frameS;
    const end = start + frames.length * this.frameS;
    return { start, end, duration: end - start, audio, sampleRate: this.sr, peakDbAboveFloor: peak };
  }
}

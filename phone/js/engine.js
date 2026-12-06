// Live engine: listen, caption, speak and converse - all on the phone.
// Port of chicken_talk/live.py. Messages follow docs/web_api.md (`heard`, `said`,
// `notice`, `status`) and are passed to onEvent(msg).
//
// Audio in:  microphone -> AudioWorklet (capture-worklet.js) -> blocks on the main thread
//            (or, in demo mode, a WAV file paced in real time) -> EventDetector.
//            Finished events are queued and processed one per task (setTimeout), so the
//            heavier feature / call-type work never blocks the delivery of new audio.
// Audio out: rendered Float32Array -> AudioBufferSourceNode -> GainNode(volume) -> speaker,
//            through the same AudioContext (iOS only allows audio that a tap unlocked).
// Own-voice suppression: any sound overlapping one of our playback windows (plus
// echo_tail_s) is marked own_playback and never answered.

import { EventDetector } from './detector.js';
import { phoneFeatures } from './features.js';
import { Classifier } from './model.js';
import { callShape } from './calltype.js';
import { Context, interpret, phraseMap } from './interpret.js';
import {
  ConversationPolicy, configureConversation, defaultSettings, needsConfirmation, validateSettings,
} from './conversation.js';

const BLOCK = 2048;
const TURN_WAIT_S = 0.5; // if a bird is mid-sound when a reply is due, wait and re-check
const TURN_MAX_WAITS = 8;
const CONV_TICK_MS = 250;
const MIC_GAP_RESET_S = 2.5; // the mic stopped delivering for this long: restart the detector's clock
const PLAYS_KEY = 'chickenTalk.plays';
const PREFERRED_RATE = 44100;

export class EngineError extends Error {
  /** code: 'busy' | 'confirm' | 'rate' | 'unsupported' | 'invalid' | 'mic-denied' | 'no-mic' | 'audio' */
  constructor(message, code = 'invalid', extra = {}) {
    super(message);
    this.code = code;
    Object.assign(this, extra);
  }
}

const round = (x, n) => {
  const k = 10 ** n;
  return Math.round(x * k) / k;
};

// -- rate limit ---------------------------------------------------------------------------

/** At most `max` plays per minute, remembered in localStorage (in memory if unavailable). */
export class PlaybackLimiter {
  constructor(max = 4, clock = () => Date.now() / 1000) {
    this.max = max;
    this.clock = clock;
    this.memory = [];
  }

  _load() {
    let stamps = this.memory;
    try {
      const raw = localStorage.getItem(PLAYS_KEY);
      if (raw) stamps = JSON.parse(raw);
    } catch (_) { /* private mode etc.: memory only */ }
    const now = this.clock();
    return (Array.isArray(stamps) ? stamps : []).filter((t) => typeof t === 'number' && now - t < 60 && t <= now + 5);
  }

  _save(stamps) {
    this.memory = stamps;
    try { localStorage.setItem(PLAYS_KEY, JSON.stringify(stamps)); } catch (_) { /* ignore */ }
  }

  remaining() { return Math.max(0, this.max - this._load().length); }

  retryAfter() {
    const recent = this._load();
    return recent.length < this.max ? 0 : Math.max(0, 60 - (this.clock() - Math.min(...recent)));
  }

  checkAndRecord() {
    const recent = this._load();
    if (recent.length >= this.max) {
      const wait = 60 - (this.clock() - Math.min(...recent));
      throw new EngineError(`Played ${recent.length} times in the last minute; wait ${Math.round(wait)}s.`, 'rate',
        { retryAfter: Math.max(0, wait) });
    }
    this._save([...recent, this.clock()]);
  }
}

// -- audio input helpers --------------------------------------------------------------------

/** Streaming linear resampler (only used if the phone gives a rate we have no tables for). */
class LinearResampler {
  constructor(from, to) {
    this.step = from / to;
    this.pos = 0; // position of the next output sample, relative to `prev` (index -1)
    this.prev = 0;
  }

  process(x) {
    const out = [];
    let pos = this.pos;
    while (pos < x.length - 1 + 1e-9) {
      const i = Math.floor(pos);
      const f = pos - i;
      const a = i < 0 ? this.prev : x[i];
      const b = i + 1 < 0 ? this.prev : x[Math.min(i + 1, x.length - 1)];
      out.push(a + (b - a) * f);
      pos += this.step;
    }
    this.pos = pos - x.length;
    this.prev = x.length ? x[x.length - 1] : this.prev;
    return Float32Array.from(out);
  }
}

/** Parse a PCM / float WAV file to mono Float32Array, or null if it isn't one we can read. */
export function parseWav(arrayBuffer) {
  const v = new DataView(arrayBuffer);
  const tag = (o) => String.fromCharCode(v.getUint8(o), v.getUint8(o + 1), v.getUint8(o + 2), v.getUint8(o + 3));
  if (v.byteLength < 12 || tag(0) !== 'RIFF' || tag(8) !== 'WAVE') return null;
  let fmt = null;
  let pos = 12;
  while (pos + 8 <= v.byteLength) {
    const id = tag(pos);
    const size = v.getUint32(pos + 4, true);
    const body = pos + 8;
    if (id === 'fmt ') {
      let format = v.getUint16(body, true);
      if (format === 0xfffe && size >= 26) format = v.getUint16(body + 24, true); // WAVE_FORMAT_EXTENSIBLE
      fmt = { format, channels: v.getUint16(body + 2, true), rate: v.getUint32(body + 4, true), bits: v.getUint16(body + 14, true) };
    } else if (id === 'data' && fmt) {
      const { format, channels, bits } = fmt;
      const bytes = bits / 8;
      const n = Math.floor(Math.min(size, v.byteLength - body) / (bytes * channels));
      const out = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        let s = 0;
        for (let c = 0; c < channels; c++) {
          const o = body + (i * channels + c) * bytes;
          if (format === 3 && bits === 32) s += v.getFloat32(o, true);
          else if (format === 1 && bits === 16) s += v.getInt16(o, true) / 32768;
          else if (format === 1 && bits === 24) s += ((v.getUint8(o) | (v.getUint8(o + 1) << 8) | (v.getInt8(o + 2) << 16)) / 8388608);
          else if (format === 1 && bits === 32) s += v.getInt32(o, true) / 2147483648;
          else if (format === 1 && bits === 8) s += (v.getUint8(o) - 128) / 128;
          else return null;
        }
        out[i] = s / channels;
      }
      return { audio: out, rate: fmt.rate };
    }
    pos = body + size + (size % 2);
  }
  return null;
}

async function decodeAt(arrayBuffer, rate) {
  const OAC = window.OfflineAudioContext || window.webkitOfflineAudioContext;
  const off = new OAC(1, 1, rate);
  const buf = await new Promise((resolve, reject) => {
    const p = off.decodeAudioData(arrayBuffer, resolve, reject);
    if (p && p.then) p.then(resolve, reject);
  });
  const n = buf.length;
  const mono = new Float32Array(n);
  for (let c = 0; c < buf.numberOfChannels; c++) {
    const ch = buf.getChannelData(c);
    for (let i = 0; i < n; i++) mono[i] += ch[i] / buf.numberOfChannels;
  }
  return mono;
}

// -- engine ---------------------------------------------------------------------------------

export class LiveEngine {
  /**
   * params/model/phrases: the JSON assets; synth: Synth; onEvent(msg).
   * demoUrl: feed this audio file instead of the microphone (testing); mute: no sound out.
   */
  constructor({ params, model, phrases, synth, onEvent = () => {}, demoUrl = null, mute = false,
    clock = () => Date.now() / 1000, rng = Math.random } = {}) {
    this.params = params;
    this.classifier = model && typeof model.predict === 'function' ? model : new Classifier(model);
    this.phrases = phraseMap(phrases);
    this.synth = synth;
    this.onEvent = onEvent;
    this.demoUrl = demoUrl;
    this.mute = !!mute;
    this.clock = clock;
    this.rng = rng;

    const pb = params.playback || {};
    this.maxVolume = pb.max_volume ?? 0.8;
    this.defaultVolume = pb.default_volume ?? 0.5;
    this.playsPerMinute = pb.max_plays_per_minute ?? 4;
    this.echoTailS = pb.echo_tail_s ?? 0.7;
    const conv = params.conversation || {};
    configureConversation(conv);
    this.minGapS = conv.min_gap_s ?? 60 / this.playsPerMinute;
    this.limiter = new PlaybackLimiter(this.playsPerMinute, clock);

    this.ctx = null; // AudioContext (created on the first tap)
    this.sr = PREFERRED_RATE; // pipeline sample rate
    this.source = null; // {kind, name, stop()}
    this.sourceName = demoUrl ? `demo: ${String(demoUrl).split('/').pop()}` : 'microphone';
    this.listening = false;
    this._starting = false;
    this.paused = false;
    this.detector = null;
    this.detectorBase = 0; // clock time of the detector's sample 0
    this.samples = 0;
    this._gen = 0; // listening session counter
    this.queue = [];
    this._qTimer = null;
    this._stopWhenDrained = null;

    this.playing = false;
    this._player = null;
    this.playWindows = [];

    this.context = new Context(params.interpret);
    this.policy = null;
    this._replyTimer = null;
    this._convTimer = null;
    this._ids = 0;

    if (typeof document !== 'undefined') {
      document.addEventListener('visibilitychange', () => this._onVisibility());
    }
  }

  // -- messages ------------------------------------------------------------------------
  _emit(msg) {
    try { this.onEvent(msg); } catch (e) { console.error(e); } // a broken UI must not stop the engine
  }

  notice(message, level = 'info') { this._emit({ type: 'notice', level, message }); }

  _emitStatus() { this._emit({ type: 'status', ...this.status() }); }

  _id(prefix, t) { this._ids += 1; return `${prefix}${Math.round(t * 1000)}${this._ids}`; }

  status() {
    return {
      mode: this.policy ? 'conversation' : (this.listening ? 'listening' : 'idle'),
      listening: this.listening,
      starting: this._starting,
      recording: false,
      session: null,
      source: this.sourceName,
      audio_out: !this.mute,
      playing: this.playing,
      plays_left: this.limiter.remaining(),
      plays_per_minute: this.playsPerMinute,
      retry_after: this.limiter.retryAfter(),
      max_volume: this.maxVolume,
      default_volume: this.defaultVolume,
      input_device: null,
      output_device: null,
      conversation: this.policy ? this.policy.status() : null,
      host_warning: null,
      paused: this.paused,
      audio_state: this.ctx ? this.ctx.state : 'none',
      sample_rate: this.sr,
    };
  }

  defaultConversationSettings() { return defaultSettings(this.params.conversation); }

  // -- audio context -------------------------------------------------------------------
  /** Create/resume the AudioContext. Call synchronously inside a tap handler (iOS rule). */
  ensureAudio() {
    if (!this.ctx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) throw new EngineError('This browser has no Web Audio support.', 'audio');
      try {
        this.ctx = new AC({ sampleRate: PREFERRED_RATE, latencyHint: 'interactive' });
      } catch (_) {
        this.ctx = new AC();
      }
      this.ctx.onstatechange = () => this._emitStatus();
    }
    if (this.ctx.state !== 'running') {
      const p = this.ctx.resume();
      if (p && p.catch) p.catch(() => {});
    }
    return this.ctx;
  }

  /** Call from a tap if audio_state isn't "running" (e.g. after a phone call). */
  resumeAudio() {
    if (this.ctx) this.ensureAudio();
    if (this.listening && this.source && this.source.kind === 'mic' && this.source.ended()) {
      this._reopenMic();
    }
    this._emitStatus();
  }

  // -- speaking --------------------------------------------------------------------------
  /**
   * Play a phrase to the flock. Synchronous (so it can run inside a tap handler); throws
   * EngineError on any safety check. Returns the `said` message.
   */
  speak(phraseId, { volume = this.defaultVolume, seconds = null, confirmed = false, reason = 'manual',
    inReplyTo = null } = {}) {
    if (!(typeof volume === 'number' && volume > 0 && volume <= this.maxVolume)) {
      throw new EngineError(`volume must be in (0, ${this.maxVolume}]`);
    }
    const phrase = this.phrases.get(phraseId);
    if (!phrase) throw new EngineError(`Unknown phrase "${phraseId}"`);
    if (phrase.playback_caution && !confirmed) {
      throw new EngineError(phrase.warning || `'${phrase.id}' needs confirmation.`, 'confirm');
    }
    if (this.playing) throw new EngineError('Already playing; wait for it to finish.', 'busy');
    if (seconds !== null && seconds !== undefined && !(seconds >= 1 && seconds <= 20)) {
      throw new EngineError('seconds must be 1-20');
    }
    if (!this.synth || !this.synth.isSupported(phrase)) {
      throw new EngineError(`"${phrase.english}" is not available yet.`, 'unsupported');
    }
    if (!this.mute) this.ensureAudio();
    const audio = this.synth.render(phrase, seconds || null);
    this.limiter.checkAndRecord(); // throws EngineError('rate')
    const start = this.clock();
    const duration = audio.length / this.synth.sr;
    this.context.said(phrase.vocalization, start, duration);
    this.playWindows.push([start, start + duration + this.echoTailS]);
    this.playWindows = this.playWindows.filter((w) => w[1] > start - 60);
    const said = {
      type: 'said', id: this._id('s', start), time: start, phrase_id: phrase.id, english: phrase.english,
      duration: round(duration, 2), reason, in_reply_to: inReplyTo, audio_url: null,
    };
    this._play(audio, volume, duration);
    this._emit(said);
    this._emitStatus();
    return said;
  }

  _play(audio, volume, duration) {
    this.playing = true;
    let done = false;
    const finish = () => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      this.playing = false;
      this._player = null;
      this._emitStatus();
    };
    // Safety net: never stay "playing" if onended doesn't fire (suspended context etc.).
    const timer = setTimeout(finish, (duration + (this.mute ? 0 : 1.5)) * 1000);
    if (this.mute || !this.ctx) {
      this._player = { stop: finish };
      return;
    }
    try {
      const ctx = this.ctx;
      const buf = ctx.createBuffer(1, audio.length, this.synth.sr); // WebAudio resamples if needed
      if (buf.copyToChannel) buf.copyToChannel(audio, 0);
      else buf.getChannelData(0).set(audio);
      const src = ctx.createBufferSource();
      src.buffer = buf;
      const gain = ctx.createGain();
      gain.gain.value = volume;
      src.connect(gain);
      gain.connect(ctx.destination);
      src.onended = () => {
        try { gain.disconnect(); } catch (_) { /* ignore */ }
        finish();
      };
      src.start();
      this._player = {
        stop: () => {
          try { src.stop(); } catch (_) { /* ignore */ }
          finish();
        },
      };
    } catch (e) {
      this.notice(`Playback failed: ${e.message}`, 'error');
      finish();
    }
  }

  _isOwnPlayback(start, end) {
    return this.playWindows.some(([ws, we]) => start < we && end > ws);
  }

  // -- listening -------------------------------------------------------------------------
  /** Start the microphone (or demo file). Call from a tap: the first lines unlock audio. */
  async startListening() {
    if (this.listening || this._starting) throw new EngineError('Already listening.', 'busy');
    this._starting = true;
    if (!this.demoUrl) this.ensureAudio(); // synchronous part of the tap
    else if (!this.mute) {
      try { this.ensureAudio(); } catch (_) { /* demo can run without output */ }
    }
    this._emitStatus();
    const gen = ++this._gen;
    try {
      const source = this.demoUrl ? await this._openDemo(gen) : await this._openMic(gen);
      if (gen !== this._gen) { // stopped while starting
        source.stop();
        return;
      }
      this.source = source;
      this.sourceName = source.name;
      this.context = new Context(this.params.interpret);
      this._newDetector(null);
      this.listening = true;
      this.paused = typeof document !== 'undefined' && document.hidden;
    } finally {
      this._starting = false;
    }
    this.notice(`Listening (${this.sourceName})`);
    this._emitStatus();
  }

  _newDetector(base) {
    this.detector = new EventDetector(this.params, this.sr);
    this.detectorBase = base; // set from the first block if null
    this.samples = 0;
  }

  async _openMic(gen) {
    const md = typeof navigator !== 'undefined' && navigator.mediaDevices;
    if (!md || !md.getUserMedia) {
      throw new EngineError('This browser can’t use the microphone here. Open the app from its https:// address in Safari.', 'no-mic');
    }
    const ctx = this.ensureAudio();
    let stream;
    try {
      stream = await md.getUserMedia({
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 },
      });
    } catch (e) {
      const name = e && e.name;
      if (name === 'NotAllowedError' || name === 'SecurityError') {
        throw new EngineError('The microphone is blocked. To let Chicken Talk listen: open the Settings app → Safari → Microphone → Allow (or tap “aA” in the address bar → Website Settings → Microphone), then try again.', 'mic-denied');
      }
      if (name === 'NotFoundError' || name === 'OverconstrainedError') {
        throw new EngineError('No microphone was found.', 'no-mic');
      }
      throw new EngineError(`Could not start the microphone: ${(e && e.message) || e}`, 'no-mic');
    }
    const rate = ctx.sampleRate;
    const supported = this.params.rates && this.params.rates[String(rate)];
    this.sr = supported ? rate : PREFERRED_RATE;
    const resampler = supported ? null : new LinearResampler(rate, PREFERRED_RATE);
    const onBlock = (block) => {
      if (gen !== this._gen) return;
      this._onBlock(resampler ? resampler.process(block) : block, true);
    };
    const input = ctx.createMediaStreamSource(stream);
    const sink = ctx.createGain();
    sink.gain.value = 0;
    sink.connect(ctx.destination);
    let node;
    if (ctx.audioWorklet && typeof AudioWorkletNode !== 'undefined') {
      if (!this._workletLoaded) {
        await ctx.audioWorklet.addModule(new URL('./capture-worklet.js', import.meta.url).href);
        this._workletLoaded = true;
      }
      node = new AudioWorkletNode(ctx, 'chicken-capture', {
        numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1], processorOptions: { blockSize: BLOCK },
      });
      node.port.onmessage = (e) => onBlock(e.data);
    } else { // older Safari: ScriptProcessorNode
      node = ctx.createScriptProcessor(BLOCK, 1, 1);
      node.onaudioprocess = (e) => onBlock(new Float32Array(e.inputBuffer.getChannelData(0)));
    }
    input.connect(node);
    node.connect(sink);
    const track = stream.getAudioTracks()[0];
    if (track) {
      track.onended = () => { if (gen === this._gen) this._onMicInterrupted(); };
      track.onmute = () => { if (gen === this._gen) { this.paused = true; this._emitStatus(); } };
      track.onunmute = () => {
        if (gen === this._gen) { this.paused = typeof document !== 'undefined' && document.hidden; this._emitStatus(); }
      };
    }
    if (rate !== PREFERRED_RATE && !supported) {
      this.notice(`The microphone runs at ${rate} Hz; converting to ${PREFERRED_RATE} Hz.`, 'info');
    }
    return {
      kind: 'mic',
      name: 'microphone',
      ended: () => !track || track.readyState === 'ended',
      stop: () => {
        try { if (node.port) node.port.postMessage('stop'); } catch (_) { /* ignore */ }
        try { input.disconnect(); node.disconnect(); sink.disconnect(); } catch (_) { /* ignore */ }
        stream.getTracks().forEach((t) => t.stop());
      },
    };
  }

  _onMicInterrupted() {
    this.paused = true;
    this._emitStatus();
    if (typeof document !== 'undefined' && !document.hidden) this._reopenMic();
  }

  async _reopenMic() {
    if (!this.listening || this._reopening || this.demoUrl) return;
    this._reopening = true;
    try {
      if (this.source) this.source.stop();
      const gen = ++this._gen;
      this.source = await this._openMic(gen);
      this._flushDetector();
      this._newDetector(null);
      this.paused = false;
      this.notice('Listening again.');
    } catch (e) {
      this.notice(`${e.message} Tap “Start listening” to try again.`, 'warning');
      this.stopListening();
    } finally {
      this._reopening = false;
      this._emitStatus();
    }
  }

  async _openDemo(gen) {
    const res = await fetch(this.demoUrl);
    if (!res.ok) throw new EngineError(`Could not load the demo recording (${res.status}).`, 'no-mic');
    this.sr = PREFERRED_RATE;
    const data = await res.arrayBuffer();
    const wav = parseWav(data); // synchronous and exact for WAV; the browser decodes anything else
    let audio;
    if (wav && wav.rate === this.sr) audio = wav.audio;
    else if (wav) audio = new LinearResampler(wav.rate, this.sr).process(wav.audio);
    else audio = await decodeAt(data, this.sr);
    const t0 = this.clock();
    let pos = 0;
    const tick = () => {
      if (gen !== this._gen) return;
      const due = Math.min(audio.length, Math.floor((this.clock() - t0) * this.sr));
      while (pos + BLOCK <= due || (due >= audio.length && pos < audio.length)) {
        const block = audio.subarray(pos, Math.min(pos + BLOCK, audio.length));
        pos += block.length;
        this._onBlock(block, false);
      }
      if (pos >= audio.length) {
        clearInterval(timer);
        this._flushDetector();
        this.notice('Demo recording finished.');
        this._stopWhenDrained = gen;
        this._kickQueue();
      }
    };
    const timer = setInterval(tick, 40);
    return { kind: 'demo', name: `demo: ${String(this.demoUrl).split('/').pop()}`, ended: () => pos >= audio.length, stop: () => clearInterval(timer) };
  }

  _onBlock(block, isMic) {
    if (!this.listening || !this.detector) return;
    const now = this.clock();
    if (this.detectorBase === null) this.detectorBase = now - block.length / this.sr;
    if (isMic) {
      // iOS stops the mic while the page is hidden; afterwards the sample count lags
      // the wall clock. Start a fresh detector so event times stay correct.
      const expectedEnd = this.detectorBase + (this.samples + block.length) / this.sr;
      if (now - expectedEnd > MIC_GAP_RESET_S) {
        this._flushDetector();
        this._newDetector(now - block.length / this.sr);
      }
    }
    this.samples += block.length;
    let events;
    try {
      events = this.detector.process(block);
    } catch (e) {
      this.notice(`Listening problem: ${e.message}`, 'error');
      return;
    }
    for (const ev of events) this._enqueue(ev);
  }

  _flushDetector() {
    if (!this.detector) return;
    try {
      for (const ev of this.detector.flush()) this._enqueue(ev);
    } catch (e) {
      console.error(e);
    }
  }

  _enqueue(ev) {
    this.queue.push({ ev, base: this.detectorBase, sr: this.sr });
    this._kickQueue();
  }

  _kickQueue() {
    if (!this._qTimer) this._qTimer = setTimeout(() => this._drain(), 0);
  }

  _drain() {
    this._qTimer = null;
    const item = this.queue.shift();
    if (item) {
      try {
        this._handleEvent(item.ev, item.base, item.sr);
      } catch (e) {
        console.error(e);
        this.notice(`Could not analyse a sound: ${e.message}`, 'error');
      }
    }
    if (this.queue.length) {
      this._kickQueue();
    } else if (this._stopWhenDrained !== null) {
      const gen = this._stopWhenDrained;
      this._stopWhenDrained = null;
      if (gen === this._gen && this.listening) this.stopListening(); // demo finished
    }
  }

  _handleEvent(ev, base, sr) {
    const p = this.params;
    const pred = this.classifier.predict(phoneFeatures(ev.audio, sr, p));
    const shaped = (p.calltype.shaped_labels || ['cluck', 'alarm']).includes(pred.label);
    const shape = shaped ? callShape(ev.audio, sr, p, pred.label) : null;
    const start = base + ev.start;
    const own = this._isOwnPlayback(start, start + ev.duration);
    const result = interpret(pred, this.phrases, shape, own ? null : this.context, start, p.interpret);
    this.context.heard(pred.label, start, ev.duration, own);
    const heard = {
      type: 'heard',
      id: this._id('h', start),
      time: round(start, 3),
      duration: round(ev.duration, 2),
      label: pred.label,
      confidence: round(pred.confidence, 3),
      text: result.text,
      phrase_id: result.phrase ? result.phrase.id : null,
      english: result.phrase ? result.phrase.english : null,
      tentative: result.tentative,
      unsure: result.phrase === null && pred.label !== 'other',
      welfare: own ? null : (result.welfare || null),
      clip_url: null,
      own_playback: own,
      call_type: shape === null ? null : {
        kind: shape.kind, notes: shape.notes, note_ms: Math.round(shape.noteMs),
        gap_ms: shape.gapMs === null ? null : Math.round(shape.gapMs),
        rate: round(shape.rate, 1), pulse_rate: round(shape.pulseRate, 1),
        duration_s: round(shape.durationS, 2), noisiness: round(shape.noisiness, 2),
      },
    };
    this._emit(heard);
    if (heard.welfare) this.notice(heard.welfare, 'welfare');
    this._maybeReply(heard);
  }

  stopListening() {
    this.stopConversation(null);
    this._gen += 1;
    const wasListening = this.listening || this._starting;
    if (this.source) {
      try { this.source.stop(); } catch (_) { /* ignore */ }
    }
    this._flushDetector();
    this.source = null;
    this.listening = false;
    this._starting = false;
    this.paused = false;
    this.detector = null;
    if (wasListening) this.notice('Stopped listening.');
    this._emitStatus();
  }

  _onVisibility() {
    if (!this.listening) return;
    if (document.hidden) {
      this.paused = true;
    } else {
      this.paused = false;
      if (this.ctx && this.ctx.state !== 'running') {
        const p = this.ctx.resume();
        if (p && p.catch) p.catch(() => {});
      }
      if (this.source && this.source.kind === 'mic' && this.source.ended()) this._reopenMic();
    }
    this._emitStatus();
  }

  // -- conversation ----------------------------------------------------------------------
  /** Start a conversation (starts listening if needed). Call from a tap. */
  async startConversation(settings, confirmed = false) {
    try {
      validateSettings(settings, this.maxVolume);
    } catch (e) {
      throw new EngineError(e.message, 'invalid');
    }
    if (needsConfirmation(settings) && !confirmed) {
      const crow = this.phrases.get('crow');
      throw new EngineError((crow && crow.warning)
        || 'Crowing back can make a rooster crow over and over or turn aggressive; confirm to continue.', 'confirm');
    }
    if (this.policy) throw new EngineError('A conversation is already running.', 'busy');
    if (!this.mute) this.ensureAudio(); // inside the tap, before any await
    if (!this.listening) await this.startListening();
    if (this.policy) throw new EngineError('A conversation is already running.', 'busy');
    const playable = (id) => !!(this.synth && this.phrases.has(id) && this.synth.isSupported(this.phrases.get(id)));
    this.policy = new ConversationPolicy(settings, this.clock(), this.minGapS, this.rng, playable);
    this._convTimer = setInterval(() => this._checkConversationEnd(), CONV_TICK_MS);
    const canOpen = settings.open_with !== 'none' && playable(settings.open_with);
    const opener = canOpen ? 'with a cluck' : 'when your chickens make a sound';
    const again = canOpen && settings.prompt_after_s > 0
      ? ` If the flock is quiet for ${settings.prompt_after_s} s, the app clucks again.` : '';
    this.notice(`Conversation started: the app begins ${opener}, then answers after your birds finish `
      + `(up to ${settings.max_replies} sounds or ${settings.max_minutes} minutes).${again}`);
    this._emitStatus();
  }

  stopConversation(reason = 'stopped') {
    const had = this.policy !== null;
    clearTimeout(this._replyTimer);
    this._replyTimer = null;
    clearInterval(this._convTimer);
    this._convTimer = null;
    const replies = this.policy ? this.policy.replies : 0;
    this.policy = null;
    if (had && reason) this.notice(`Conversation ${reason} after ${replies} replies.`);
    if (had) this._emitStatus();
  }

  _checkConversationEnd() {
    const p = this.policy;
    if (!p || p.pending) return;
    const why = p.finished(this.clock());
    if (why) {
      this.stopConversation(`ended (${why})`);
      return;
    }
    if (this.paused) return; // don't start talking while the app can't listen
    const reply = p.initiative(this.clock()); // opening call, or calling again after a silence
    if (reply) this._schedule(reply, 0, 0);
  }

  _maybeReply(heard) {
    if (!this.policy) return;
    this.policy.heard(heard);
    const reply = this.policy.decide(heard, this.clock());
    if (reply) this._schedule(reply, reply.delayS, 0);
  }

  _schedule(reply, delayS, waits) {
    clearTimeout(this._replyTimer);
    this._replyTimer = setTimeout(() => this._sendReply(reply, waits), delayS * 1000);
  }

  _sendReply(reply, waits) {
    const policy = this.policy;
    if (!policy || policy.pending !== reply) return;
    // Turn-taking: never talk over the birds. If they keep going, drop this reply;
    // the end of its current sound triggers a new one.
    if (this.detector && this.detector.active) {
      if (waits < TURN_MAX_WAITS) {
        this._schedule(reply, TURN_WAIT_S, waits + 1);
      } else {
        policy.dropped();
        this.notice("Didn't reply: the birds kept going. Their next pause will get an answer.");
      }
      return;
    }
    if (this.paused) {
      policy.dropped();
      return;
    }
    try {
      this.speak(reply.phraseId, {
        volume: policy.settings.volume, seconds: reply.seconds,
        confirmed: reply.phraseId === 'crow' ? policy.settings.crow_reply === 'crow' : false,
        reason: 'conversation', inReplyTo: reply.inReplyTo,
      });
      policy.replied(this.clock());
      this._emitStatus(); // reply count changed
    } catch (e) {
      policy.dropped();
      this.notice(`Skipped a reply: ${e.message}`, 'warning');
    }
    this._checkConversationEnd();
  }

  // -- everything --------------------------------------------------------------------------
  stopAll() {
    this.stopConversation();
    if (this._player) this._player.stop();
    if (this.listening || this._starting) this.stopListening();
    this._emitStatus();
  }
}

// Runs the Python reference vectors through the JavaScript DSP modules.
import { sosfiltfilt, FFT } from "../phone/js/dsp.js";
import { EventDetector } from "../phone/js/detector.js";
import { phoneFeatures, repetitionRate, noteFeatures } from "../phone/js/features.js";
import { Classifier } from "../phone/js/model.js";
import { callShape, noteSpans, noisiness } from "../phone/js/calltype.js";
import { Context, interpret } from "../phone/js/interpret.js";
import { Synth } from "../phone/js/synth.js";
import { ConversationPolicy, configureConversation, defaultSettings, needsConfirmation } from "../phone/js/conversation.js";

const tbody = document.querySelector("#table tbody");
let passed = 0, failed = 0;

function report(name, ok, detail = "") {
  if (ok) passed++; else failed++;
  const tr = document.createElement("tr");
  const cls = ok ? "pass" : "fail";
  tr.innerHTML = `<td>${name}</td><td class="${cls}">${ok ? "PASS" : "FAIL"}</td><td></td>`;
  tr.lastChild.textContent = detail;
  tbody.appendChild(tr);
}

function timing(text) {
  const li = document.createElement("li");
  li.textContent = text;
  document.getElementById("timings").appendChild(li);
}

function decodeF32(b64) {
  const bin = atob(b64);
  const u8 = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  return new Float32Array(u8.buffer); // little-endian on all supported platforms
}

/** Max error summary; ok when every |a-b| <= max(rel*|b|, abs). */
function compareArrays(a, b, rel, abs) {
  if (a.length !== b.length) return { ok: false, detail: `length ${a.length} vs ${b.length}` };
  let ok = true, worst = 0, worstI = -1, maxRel = 0;
  for (let i = 0; i < b.length; i++) {
    const d = Math.abs(a[i] - b[i]);
    const tol = Math.max(rel * Math.abs(b[i]), abs);
    if (!(d <= tol)) ok = false;
    const r = d / Math.max(tol, 1e-300);
    if (r > worst || Number.isNaN(r)) { worst = r; worstI = i; }
    if (Math.abs(b[i]) > abs) maxRel = Math.max(maxRel, d / Math.abs(b[i]));
  }
  const detail = worstI >= 0
    ? `max rel err ${maxRel.toExponential(2)}; worst [${worstI}] js=${a[worstI]} py=${b[worstI]} (err/tol ${worst.toExponential(2)})`
    : "empty";
  return { ok, detail };
}

function close(a, b, rel, abs) {
  return Math.abs(a - b) <= Math.max(rel * Math.abs(b), abs);
}

// Synchronous XHR on purpose: the whole test then runs before the load event, so
// `chrome --headless --dump-dom` captures the result without virtual time (which
// would freeze performance.now() and make the timings meaningless).
function loadJson(url) {
  const xhr = new XMLHttpRequest();
  xhr.open("GET", url, false);
  xhr.send();
  if (xhr.status !== 200) throw new Error(`${url}: ${xhr.status}`);
  return JSON.parse(xhr.responseText);
}

function runDetector(params, sr, audio, block) {
  const det = new EventDetector(params, sr);
  const evs = [];
  for (let i = 0; i < audio.length; i += block) evs.push(...det.process(audio.subarray(i, i + block)));
  evs.push(...det.flush());
  return evs;
}

function checkEvents(name, evs, ref, checkPeak) {
  let ok = evs.length === ref.length;
  const notes = [`${evs.length} events (py ${ref.length})`];
  for (let i = 0; i < Math.min(evs.length, ref.length); i++) {
    const e = evs[i], r = ref[i];
    const good = Math.abs(e.start - r.start) <= 1e-9 && Math.abs(e.end - r.end) <= 1e-9 && e.audio.length === r.n_samples;
    let peakOk = true;
    if (checkPeak && r.peak_db_above_floor !== undefined) peakOk = close(e.peakDbAboveFloor, r.peak_db_above_floor, 1e-6, 1e-9);
    if (!good || !peakOk) {
      ok = false;
      notes.push(`#${i}: js ${e.start}-${e.end} n=${e.audio.length} peak=${e.peakDbAboveFloor} vs py ${r.start}-${r.end} n=${r.n_samples} peak=${r.peak_db_above_floor}`);
    }
  }
  if (checkPeak && ok) {
    let mx = 0;
    for (let i = 0; i < evs.length; i++) mx = Math.max(mx, Math.abs(evs[i].peakDbAboveFloor - ref[i].peak_db_above_floor));
    notes.push(`max |peak err| ${mx.toExponential(2)} dB`);
  }
  report(name, ok, notes.join("; "));
}

function main() {
  const params = loadJson("../phone/assets/params.json");
  const modelJson = loadJson("../phone/assets/model.json");
  const phrases = loadJson("../phone/assets/phrases.json");
  const vectors = loadJson("./vectors.json");
  const sr = vectors.sample_rate;
  const clf = new Classifier(modelJson);
  const bp = params.rates[String(sr)].bandpass;

  // FFT sanity check against a direct DFT.
  {
    const n = 64, re = new Float64Array(n), im = new Float64Array(n);
    for (let i = 0; i < n; i++) { re[i] = Math.sin(i * 0.37) + 0.1 * i; im[i] = Math.cos(i * 1.3); }
    const r0 = re.slice(), i0 = im.slice();
    new FFT(n).transform(re, im);
    let err = 0;
    for (let k = 0; k < n; k++) {
      let sr_ = 0, si = 0;
      for (let t = 0; t < n; t++) {
        const a = (-2 * Math.PI * k * t) / n;
        sr_ += r0[t] * Math.cos(a) - i0[t] * Math.sin(a);
        si += r0[t] * Math.sin(a) + i0[t] * Math.cos(a);
      }
      err = Math.max(err, Math.abs(sr_ - re[k]), Math.abs(si - im[k]));
    }
    report("fft vs direct DFT (n=64)", err < 1e-10, `max abs err ${err.toExponential(2)}`);
  }

  for (const it of vectors.items) {
    const x = decodeF32(it.audio);
    const nm = it.name;
    if (x.length !== it.n) report(`${nm}: audio decode`, false, `${x.length} vs ${it.n}`);

    const f = phoneFeatures(x, sr, params);
    const cf = compareArrays(f, it.features, 1e-6, 1e-9);
    report(`${nm}: features (${it.features.length})`, cf.ok, cf.detail);

    const nf = compareArrays(noteFeatures(x, sr, params), it.note_features, 1e-6, 1e-9);
    report(`${nm}: note_features`, nf.ok, nf.detail);

    const rr = repetitionRate(x, sr, params);
    report(`${nm}: repetition_rate`, Math.abs(rr - it.repetition_rate) <= 1e-6, `js ${rr} py ${it.repetition_rate}`);

    const pred = clf.predict(f);
    const cp = compareArrays(pred.proba, it.proba_sklearn, 0, 1e-6);
    report(`${nm}: probabilities (JS features) vs sklearn`, cp.ok, `${pred.label} ${pred.confidence.toFixed(4)}; ${cp.detail}`);
    const cp2 = compareArrays(clf.predict(Float64Array.from(it.features)).proba, it.proba_sklearn, 0, 1e-9);
    report(`${nm}: probabilities (Python features) vs sklearn`, cp2.ok, cp2.detail);

    if (it.filtfilt_head) {
      const y = sosfiltfilt(bp, Float64Array.from(x), false);
      const h = compareArrays(y.subarray(0, 50), it.filtfilt_head, 1e-9, 1e-12);
      const t = compareArrays(y.subarray(y.length - 50), it.filtfilt_tail, 1e-9, 1e-12);
      let ma = 0;
      for (let i = 0; i < y.length; i++) ma += Math.abs(y[i]);
      ma /= y.length;
      const mok = close(ma, it.filtfilt_mean_abs, 1e-9, 1e-12);
      report(`${nm}: sosfiltfilt`, h.ok && t.ok && mok,
        `head: ${h.detail} | tail: ${t.detail} | mean_abs js ${ma} py ${it.filtfilt_mean_abs}`);
    }

    const spans = noteSpans(x, sr, params);
    report(`${nm}: note_spans`, JSON.stringify(spans) === JSON.stringify(it.note_spans),
      `js ${spans.length} notes ${JSON.stringify(spans.slice(0, 6))} py ${it.note_spans.length} notes ${JSON.stringify(it.note_spans.slice(0, 6))}`);
    const nz = noisiness(x, sr, params);
    report(`${nm}: noisiness`, close(nz, it.noisiness, 1e-6, 1e-9), `js ${nz} py ${it.noisiness}`);

    for (const label of ["cluck", "alarm"]) {
      const cs = callShape(x, sr, params, label), rc = it[`call_shape_${label}`];
      const pairs = [["notes", "notes"], ["noteMs", "note_ms"], ["longestNoteMs", "longest_note_ms"], ["rate", "rate"],
        ["pulseRate", "pulse_rate"], ["durationS", "duration_s"], ["noisiness", "noisiness"]];
      let ok = cs.kind === rc.kind && ((cs.gapMs === null) === (rc.gap_ms === null))
        && (cs.gapMs === null || close(cs.gapMs, rc.gap_ms, 1e-9, 1e-9));
      for (const [a, b] of pairs) ok = ok && close(cs[a], rc[b], 1e-6, 1e-9);
      report(`${nm}: call_shape (${label})`, ok, `js ${JSON.stringify(cs)} py ${JSON.stringify(rc)}`);
    }
  }

  // Interpretation: the same sequence of predictions through one Context.
  {
    const iv = vectors.interpret;
    const ctx = new Context(params.interpret);
    ctx.said(...iv.said);
    let bad = [];
    for (const c of iv.cases) {
      const shape = c.kind ? { kind: c.kind } : null;
      const r = interpret(c.pred, phrases, shape, ctx, c.start, params.interpret);
      const got = { text: r.text, phrase_id: r.phrase ? r.phrase.id : null, tentative: r.tentative, note: r.note, welfare: r.welfare };
      const want = { text: c.text, phrase_id: c.phrase_id, tentative: c.tentative, note: c.note, welfare: c.welfare };
      if (JSON.stringify(got) !== JSON.stringify(want)) bad.push(`@${c.start} js ${JSON.stringify(got)} py ${JSON.stringify(want)}`);
    }
    report(`interpret: ${iv.cases.length} cases`, !bad.length, bad.join(" | "));
  }

  // Synth: playable phrases follow clips.json; bouts have the category's length.
  {
    const clipsJson = loadJson("../phone/assets/clips.json");
    const buffers = new Map(clipsJson.clips.map((c) => {
      const n = Math.round(c.duration * clipsJson.sample_rate), a = new Float32Array(n);
      for (let i = 0; i < n; i++) a[i] = 0.05 * Math.sin(i * 0.3);
      return [c.id, a];
    }));
    let seed = 1;
    const rng = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
    const synth = new Synth(clipsJson, phrases, buffers, rng);
    const counts = {};
    for (const c of clipsJson.clips) counts[c.category] = (counts[c.category] || 0) + 1;
    const playable = phrases.phrases.filter((p) => synth.isSupported(p)).map((p) => p.id);
    const expected = phrases.phrases.filter((p) => (counts[p.vocalization] || 0) >= clipsJson.min_playable_clips).map((p) => p.id);
    report("synth: playable phrases", JSON.stringify(playable) === JSON.stringify(expected), playable.join(", "));
    const a = synth.render("chick_distress");
    const secs = a.length / clipsJson.sample_rate, spec = clipsJson.bouts.chick_distress;
    let peak = 0;
    for (const v of a) peak = Math.max(peak, Math.abs(v));
    report("synth: chick_distress bout", secs >= spec.default_s && secs <= spec.default_s + 1.5 && peak <= 10 ** (-3 / 20) + 1e-6,
      `${secs.toFixed(2)} s, peak ${peak.toFixed(3)}`);
    let threw = false;
    try { synth.render("aerial_alarm"); } catch (e) { threw = true; }
    report("synth: unavailable phrase throws", threw);

    // Conversation policy (mirrors chicken_talk/conversation.py)
    configureConversation(params.conversation);
    const st = defaultSettings(params.conversation);
    const can = (id) => synth.isSupported(id);
    const pol = new ConversationPolicy(st, 0, 15, () => 0.5, can);
    const h = (phrase_id, label, extra = {}) => ({ id: "x", phrase_id, label, time: 0, duration: 1, ...extra });
    const cases = [
      [h("cluck", "cluck"), can("cluck") ? "cluck" : null],
      [h("chick_distress", "chick_distress"), can("brooding_cluck") ? "brooding_cluck" : can("cluck") ? "cluck" : null],
      [h("ground_alarm", "alarm"), null], [h("gakel", "cluck"), null], [h("food_call", "cluck"), null],
      [h("crow", "crow"), null], [h("egg_song", "cackle"), null], [h("chick_pleasure", "chick_pleasure"), null],
      [h("cluck", "cluck", { own_playback: true }), null], [h(null, "crow", { unsure: true }), null],
    ];
    const bad = cases.filter(([ev, want]) => pol.choosePhrase(ev) !== want)
      .map(([ev, want]) => `${ev.phrase_id}: js ${pol.choosePhrase(ev)} want ${want}`);
    const crowPol = new ConversationPolicy({ ...st, crow_reply: "crow", cackle_reply: "egg_song" }, 0, 15, () => 0.5, can);
    if (crowPol.choosePhrase(h("crow", "crow")) !== (can("crow") ? "crow" : null)) bad.push("crow_reply=crow");
    if (crowPol.choosePhrase(h("egg_song", "cackle")) !== (can("egg_song") ? "egg_song" : null)) bad.push("cackle_reply");
    if (!needsConfirmation({ ...st, crow_reply: "crow" }) || needsConfirmation(st)) bad.push("needsConfirmation");
    report("conversation: reply choices", !bad.length, bad.join(" | "));
  }

  // Detector vectors, at the reference block size and others (results must not depend on it).
  for (const key of ["detector", "detector_louder_room"]) {
    const d = vectors[key];
    const audio = decodeF32(d.audio);
    for (const block of [d.block, 128, 1000, 441, audio.length]) {
      checkEvents(`${key}: events (block ${block})`, runDetector(params, sr, audio, block), d.events, true);
    }
  }

  // 48 kHz parameters: just check the detector runs and finds the events of a resampled-ish signal.
  {
    const p48 = params.rates["48000"];
    const det = new EventDetector(params, 48000);
    report("detector 48 kHz params", det.hop === p48.hop && det.hop === 480, `hop ${det.hop}`);
  }

  // -- timings -------------------------------------------------------------------------
  const det = vectors.detector;
  const audio = decodeF32(det.audio);
  const t0 = performance.now();
  const evs = runDetector(params, sr, audio, 4096);
  const t1 = performance.now();
  timing(`detector: ${(audio.length / sr).toFixed(1)} s of audio (${Math.floor(audio.length / 441)} frames) in ${(t1 - t0).toFixed(1)} ms`);
  const long = evs.find((e) => e.audio.length === 220500) || evs[0];
  const reps = 5;
  // warm-up
  phoneFeatures(long.audio, sr, params); callShape(long.audio, sr, params);
  let ta = performance.now();
  for (let i = 0; i < reps; i++) phoneFeatures(long.audio, sr, params);
  let tb = performance.now();
  timing(`phoneFeatures on ${(long.audio.length / sr).toFixed(2)} s event: ${((tb - ta) / reps).toFixed(1)} ms`);
  ta = performance.now();
  for (let i = 0; i < reps; i++) callShape(long.audio, sr, params);
  tb = performance.now();
  timing(`callShape on ${(long.audio.length / sr).toFixed(2)} s event: ${((tb - ta) / reps).toFixed(1)} ms`);
  const feats = phoneFeatures(long.audio, sr, params);
  ta = performance.now();
  for (let i = 0; i < 100; i++) clf.predict(feats);
  tb = performance.now();
  timing(`Classifier.predict: ${((tb - ta) / 100).toFixed(3)} ms`);
}

try {
  main();
} catch (e) {
  report("exception", false, String((e && e.stack) || e));
} finally {
  document.getElementById("status").textContent = "done";
  document.getElementById("result").textContent = `RESULT: ${passed} passed, ${failed} failed`;
}

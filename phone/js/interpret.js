// Map a classifier prediction (plus call shape and situation) to an English phrase.
// Port of chicken_talk/interpret.py (the reference). Constants come from params.json
// "interpret" when given, else the Python defaults below.
//
// Labels map to phrases directly (chick_distress, chick_pleasure, crow, cackle -> egg_song).
// cluck and alarm are refined by their pulse structure (calltype.js); those captions are
// tentative guesses:
//   cluck -> food_call, contentment_trill, gakel, or plain cluck
//   alarm -> aerial_alarm or ground_alarm (unclear alarms show as ground_alarm with a note)
// Situation (Context): a cluck or crow soon after the app's own is noted as an answer;
// welfare notices flag alarms, the frustration call (gakel) and long chick distress.

export const DEFAULTS = Object.freeze({
  min_confidence: 0.6,
  label_to_phrase: {
    chick_distress: 'chick_distress', chick_pleasure: 'chick_pleasure', crow: 'crow',
    cackle: 'egg_song', cluck: 'cluck', alarm: 'ground_alarm',
  },
  kind_to_phrase: {
    food_call: 'food_call', contentment_trill: 'contentment_trill', gakel: 'gakel', cluck: 'cluck',
    aerial_alarm: 'aerial_alarm', ground_alarm: 'ground_alarm', alarm: 'ground_alarm',
  },
  tentative_phrases: ['aerial_alarm', 'contentment_trill', 'food_call', 'gakel', 'ground_alarm'],
  kind_notes: {
    food_call: 'fast clucking: a guess from its rhythm',
    contentment_trill: 'a fast soft purr: a guess from its rhythm',
    gakel: 'long, slow, harsh calling: a guess from its rhythm',
    aerial_alarm: 'one long scream: a guess from its shape',
    ground_alarm: 'a series of loud pulses: a guess from its shape',
    alarm: 'an alarm, but its type (hawk or ground predator) is unclear',
  },
  answer_window_s: 5.0,
  distress_window_s: 60.0,
  distress_min_events: 8,
  distress_notice_every_s: 120.0,
  welfare: {
    gakel: 'Frustration call: check feed, water and access to the nest boxes.',
    aerial_alarm: 'Alarm call: look for a hawk or other bird of prey overhead.',
    ground_alarm: 'Alarm call: look for a fox, dog, cat or other predator nearby.',
    alarm: 'Alarm call: check on the flock for predators.',
    chick_distress: 'A chick has been calling in distress for a while: check it is warm, has food '
      + "and water, and isn't separated from the others or its hen.",
  },
});

const DISTRESS_MAX = 200; // deque(maxlen=200)

function config(cfg) {
  return { ...DEFAULTS, ...(cfg || {}) };
}

/** phrases: Map(id -> phrase), plain object keyed by id, or phrases.json ({phrases: [...]}) / array. */
export function phraseMap(phrases) {
  if (phrases instanceof Map) return phrases;
  if (Array.isArray(phrases)) return new Map(phrases.map((p) => [p.id, p]));
  if (phrases && Array.isArray(phrases.phrases)) return new Map(phrases.phrases.map((p) => [p.id, p]));
  return new Map(Object.entries(phrases || {}));
}

/** Recent sounds (the flock's and the app's), for situation-dependent captions. */
export class Context {
  constructor(cfg) {
    this.cfg = config(cfg);
    this.appSaid = new Map(); // vocalization -> end time of the app's last one
    this.appSaidAt = null;
    this.distress = [];
    this.lastDistressNotice = null;
  }

  said(vocalization, start, duration) {
    this.appSaidAt = start;
    this.appSaid.set(vocalization, start + duration);
  }

  /** Kept for API compatibility with the Python Context. */
  heard(_label, _start, _duration, _ownPlayback = false) {}

  answered(vocalizations, start) {
    return vocalizations.some((v) => this.appSaid.has(v)
      && start - this.appSaid.get(v) >= 0 && start - this.appSaid.get(v) <= this.cfg.answer_window_s);
  }

  /** Record a distress bout; true when it's time for a welfare notice. */
  distressNotice(start) {
    const c = this.cfg;
    this.distress.push(start);
    if (this.distress.length > DISTRESS_MAX) this.distress.shift();
    const recent = this.distress.filter((t) => start - t <= c.distress_window_s);
    const due = this.lastDistressNotice === null || start - this.lastDistressNotice >= c.distress_notice_every_s;
    if (recent.length >= c.distress_min_events && due) {
      this.lastDistressNotice = start;
      return true;
    }
    return false;
  }
}

const pct = (v) => `${Math.round(v * 100)}%`;

/** Caption text, as Interpretation.text in Python. */
function captionText(pred, phrase, note, cfg) {
  if (pred.confidence < cfg.min_confidence) {
    const top = Object.entries(pred.probabilities || {})
      .sort((a, b) => b[1] - a[1]) // stable: ties keep class order, like Python's sorted
      .slice(0, 2);
    return '(unsure: ' + top.map(([k, v]) => `${k} ${pct(v)}`).join(', ') + ')';
  }
  if (!phrase) return '(no recognised chicken call)';
  return `"${phrase.english}"${note ? ` (${note})` : ''}`;
}

function result(pred, phrase, { tentative = false, callShape = null, note = '', welfare = '' } = {}, cfg) {
  return { phrase: phrase || null, text: captionText(pred, phrase, note, cfg), tentative, note, welfare, callShape };
}

/**
 * pred: {label, confidence, probabilities}; callShape: callShape(audio, sr, params, label) for
 * cluck / alarm events (optional); ctx/start: situation tracking (optional).
 * Returns {phrase|null, text, tentative, note, welfare, callShape}.
 */
export function interpret(pred, phrases, callShape = null, ctx = null, start = 0.0, cfgIn = null) {
  const cfg = config(cfgIn || (ctx && ctx.cfg));
  const map = phraseMap(phrases);
  if (pred.confidence < cfg.min_confidence) return result(pred, null, {}, cfg);
  const label = pred.label;
  let phraseId = cfg.label_to_phrase[label];
  if (phraseId === undefined) return result(pred, null, {}, cfg);

  let kind = callShape && (label === 'cluck' || label === 'alarm') ? callShape.kind : null;
  let note = '';
  let welfare = '';
  if (kind !== null && kind in cfg.kind_to_phrase) {
    phraseId = cfg.kind_to_phrase[kind];
    note = cfg.kind_notes[kind] || '';
  } else if (label === 'alarm') {
    kind = 'alarm';
    note = cfg.kind_notes.alarm;
  }
  const tentative = cfg.tentative_phrases.includes(phraseId);

  if (label === 'alarm') welfare = cfg.welfare[kind || 'alarm'] || cfg.welfare.alarm;
  else if (phraseId === 'gakel') welfare = cfg.welfare.gakel;

  if (ctx) {
    if (label === 'chick_distress' && ctx.distressNotice(start)) welfare = cfg.welfare.chick_distress;
    else if (phraseId === 'cluck' && ctx.answered(['cluck', 'brooding_cluck', 'food_call'], start)) {
      note = "answering the app's cluck";
    } else if (label === 'crow' && ctx.answered(['crow'], start)) note = "answering the app's crow";
  }
  return result(pred, map.get(phraseId), { tentative, callShape, note, welfare }, cfg);
}

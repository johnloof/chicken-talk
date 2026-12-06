// Conversation policy: decide whether and how to answer what the flock just said.
// Port of chicken_talk/conversation.py (the reference). Pure logic, no audio.
//
// - cluck, contentment trill -> a cluck back
// - chick distress           -> a brooding cluck, or a plain cluck when there are no
//                               brooding-cluck clips (a hen answers a calling chick)
// - chick pleasure           -> nothing by default; option: brooding cluck
// - egg song (cackle)        -> nothing by default; option: cackle back
// - crow                     -> nothing by default; crowing back only if chosen and confirmed
// - alarms, distress squawk, gakel, food call -> never answered (welfare notice instead)
// - never answer own playback, non-chicken sounds, or unsure sounds
// - only playable phrases are used; the app opens with a cluck (or waits) and clucks
//   again after `prompt_after_s` seconds of quiet (0 = never)
// - one reply at a time; at least minGapS between replies; stops after
//   max_replies or max_minutes.

export let CROW_REPLIES = ['none', 'crow'];
export let CACKLE_REPLIES = ['none', 'egg_song'];
export let CHICK_PLEASURE_REPLIES = ['none', 'brooding_cluck'];
export let OPENERS = ['cluck', 'none'];
export let OPEN_AFTER_S = 1.0; // let the detector learn the room before the first call
let ANSWERS = {
  cluck: ['cluck'],
  contentment_trill: ['cluck'],
  chick_distress: ['brooding_cluck', 'cluck'],
};
let NEVER_ANSWER = ['aerial_alarm', 'ground_alarm', 'distress_squawk', 'gakel', 'food_call', 'whine'];
let CHICKEN_LABELS = ['chick_distress', 'chick_pleasure', 'cluck', 'crow', 'cackle', 'alarm'];

const PY_DEFAULTS = Object.freeze({
  reply_to_clucks: true,
  reply_to_chicks: true,
  chick_pleasure_reply: 'none',
  cackle_reply: 'none',
  crow_reply: 'none',
  volume: 0.4,
  min_delay_s: 0.8,
  max_delay_s: 2.0,
  max_replies: 20,
  max_minutes: 10.0,
  record: true,
  open_with: 'cluck',
  prompt_after_s: 60.0,
});

/** Apply params.json "conversation" (tables and open_after_s; defaults come via defaultSettings). */
export function configureConversation(conv) {
  if (!conv) return;
  if (typeof conv.open_after_s === 'number') OPEN_AFTER_S = conv.open_after_s;
  if (conv.answers) ANSWERS = conv.answers;
  if (conv.never_answer) NEVER_ANSWER = conv.never_answer;
  if (conv.chicken_labels) CHICKEN_LABELS = conv.chicken_labels;
  if (conv.crow_replies) CROW_REPLIES = conv.crow_replies;
  if (conv.cackle_replies) CACKLE_REPLIES = conv.cackle_replies;
  if (conv.chick_pleasure_replies) CHICK_PLEASURE_REPLIES = conv.chick_pleasure_replies;
  if (conv.openers) OPENERS = conv.openers;
}

/** Default settings (params.conversation.defaults if given). */
export function defaultSettings(conv) {
  return { ...PY_DEFAULTS, ...((conv && conv.defaults) || {}) };
}

/** Throws Error with a readable message if the settings are invalid. */
export function validateSettings(s, maxVolume = 0.8) {
  const num = (v) => typeof v === 'number' && Number.isFinite(v);
  for (const k of ['volume', 'min_delay_s', 'max_delay_s', 'max_replies', 'max_minutes', 'prompt_after_s']) {
    if (!num(s[k])) throw new Error(`${k} must be a number`);
  }
  if (!CROW_REPLIES.includes(s.crow_reply)) throw new Error(`crow_reply must be one of ${CROW_REPLIES.join(', ')}`);
  if (!CACKLE_REPLIES.includes(s.cackle_reply)) {
    throw new Error(`cackle_reply must be one of ${CACKLE_REPLIES.join(', ')}`);
  }
  if (!CHICK_PLEASURE_REPLIES.includes(s.chick_pleasure_reply)) {
    throw new Error(`chick_pleasure_reply must be one of ${CHICK_PLEASURE_REPLIES.join(', ')}`);
  }
  if (!(s.volume > 0 && s.volume <= maxVolume)) throw new Error(`volume must be in (0, ${maxVolume}]`);
  if (!(s.min_delay_s >= 0 && s.min_delay_s <= s.max_delay_s && s.max_delay_s <= 10)) {
    throw new Error('need 0 <= min_delay_s <= max_delay_s <= 10');
  }
  if (!(Number.isInteger(s.max_replies) && s.max_replies >= 1 && s.max_replies <= 200)) {
    throw new Error('max_replies must be 1-200');
  }
  if (!(s.max_minutes >= 0.5 && s.max_minutes <= 120)) throw new Error('max_minutes must be 0.5-120');
  if (!OPENERS.includes(s.open_with)) throw new Error(`open_with must be one of ${OPENERS.join(', ')}`);
  if (!(s.prompt_after_s === 0 || (s.prompt_after_s >= 20 && s.prompt_after_s <= 600))) {
    throw new Error('prompt_after_s must be 0 (never) or 20-600');
  }
}

/** Crowing back can provoke a rooster: the user must confirm it. */
export const needsConfirmation = (s) => s.crow_reply === 'crow';

/** Python's f"{x:g}" for the numbers we show (integers without ".0"). */
const g = (x) => String(Number(x.toPrecision(6)));

export class ConversationPolicy {
  /**
   * Reply = {phraseId, delayS, inReplyTo: string|null, seconds: null}
   * playable: phraseId -> bool (has enough clips to play)
   */
  constructor(settings, startedAt, minGapS = 15.0, rng = Math.random, playable = () => true) {
    this.settings = { ...settings };
    this.startedAt = startedAt;
    this.minGapS = minGapS;
    this.rng = rng;
    this.playable = playable;
    this.replies = 0;
    this.lastReplyAt = null;
    this.pending = null;
    this.opened = false;
    this.lastBirdAt = null; // last chicken sound heard (not our own playback)
  }

  get endsAt() {
    return this.startedAt + this.settings.max_minutes * 60.0;
  }

  /** Why the conversation is over, or null if it should continue. */
  finished(now) {
    if (this.replies >= this.settings.max_replies) return `reached the limit of ${this.settings.max_replies} replies`;
    if (now >= this.endsAt) return `reached the ${g(this.settings.max_minutes)}-minute limit`;
    return null;
  }

  _firstPlayable(options) {
    for (const p of options) if (this.playable(p)) return p;
    return null;
  }

  choosePhrase(heard) {
    if (heard.own_playback || heard.unsure) return null;
    const p = heard.phrase_id, label = heard.label, s = this.settings;
    if (p === null || p === undefined || NEVER_ANSWER.includes(p) || label === 'alarm' || label === 'other') {
      return null;
    }
    if (p === 'cluck' || p === 'contentment_trill') return s.reply_to_clucks ? this._firstPlayable(ANSWERS[p]) : null;
    if (p === 'chick_distress') return s.reply_to_chicks ? this._firstPlayable(ANSWERS.chick_distress) : null;
    if (p === 'chick_pleasure' && s.chick_pleasure_reply !== 'none') return this._firstPlayable([s.chick_pleasure_reply]);
    if (p === 'egg_song' && s.cackle_reply !== 'none') return this._firstPlayable([s.cackle_reply]);
    if (p === 'crow' && s.crow_reply === 'crow') return this._firstPlayable(['crow']);
    return null;
  }

  /** A reply to schedule for this heard event, or null. */
  decide(heard, now) {
    if (this.pending !== null || this.finished(now)) return null;
    const phrase = this.choosePhrase(heard);
    if (phrase === null) return null;
    if (this.lastReplyAt !== null && now - this.lastReplyAt < this.minGapS) return null;
    const s = this.settings;
    const delay = s.min_delay_s + (s.max_delay_s - s.min_delay_s) * this.rng();
    const reply = { phraseId: phrase, delayS: delay, inReplyTo: heard.id, seconds: null };
    this.pending = reply;
    return reply;
  }

  /** Track when the flock last made a (chicken) sound. */
  heard(heard) {
    if (!heard.own_playback && !heard.unsure && CHICKEN_LABELS.includes(heard.label)) {
      this.lastBirdAt = Number(heard.time || 0) + Number(heard.duration || 0);
    }
  }

  /** The app's own turn: open the conversation, or cluck again after a silence. */
  initiative(now) {
    const s = this.settings;
    if (this.pending !== null || this.finished(now) || s.open_with === 'none') return null;
    if (!this.playable(s.open_with)) return null;
    if (this.lastReplyAt !== null && now - this.lastReplyAt < this.minGapS) return null;
    if (!this.opened) {
      if (now - this.startedAt < OPEN_AFTER_S) return null;
      this.opened = true;
    } else {
      if (s.prompt_after_s <= 0) return null;
      const last = Math.max(...[this.startedAt, this.lastReplyAt, this.lastBirdAt].filter((t) => t !== null));
      if (now - last < s.prompt_after_s) return null;
    }
    const reply = { phraseId: s.open_with, delayS: 0.0, inReplyTo: null, seconds: null };
    this.pending = reply;
    return reply;
  }

  /** The pending reply was played. */
  replied(now) {
    this.replies += 1;
    this.lastReplyAt = now;
    this.pending = null;
  }

  /** The pending reply was not played (busy, rate-limited, stopped...). */
  dropped() {
    this.pending = null;
  }

  status() {
    return {
      replies: this.replies,
      max_replies: this.settings.max_replies,
      started_at: this.startedAt,
      ends_at: this.endsAt,
      settings: { ...this.settings },
    };
  }
}

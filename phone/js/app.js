// Chicken Talk for iPhone: UI. Everything runs on the phone; the only network
// requests are for the app's own files (cached by sw.js for offline use).
// All text is inserted with textContent (never innerHTML).

import { LiveEngine, EngineError } from './engine.js';
import { Synth } from './synth.js';
import { configureConversation } from './conversation.js';

const $ = (id) => document.getElementById(id);

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === 'class') node.className = v;
    else if (k === 'text') node.textContent = v;
    else if (k === 'dataset') Object.assign(node.dataset, v);
    else if (k.startsWith('on') && typeof v === 'function') node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? '' : String(v));
  }
  for (const c of children) {
    if (c === null || c === undefined || c === false) continue;
    node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return node;
}

function showMsg(node, text) {
  node.textContent = text || '';
  node.hidden = !text;
}

const fmtTime = (t) => new Date(t * 1000).toLocaleTimeString([], { hour: 'numeric', minute: '2-digit', second: '2-digit' });
function fmtDuration(s) {
  s = Math.max(0, Math.round(s));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
}
const pct = (v) => `${Math.round(v * 100)}%`;
const EVIDENCE = {
  strong: 'Well studied by scientists',
  moderate: 'Some scientific evidence',
  anecdotal: 'From chicken keepers (not well studied)',
};
const MAX_FEED = 300;
const LABEL_NAMES = {
  chick_distress: 'chick distress', chick_pleasure: 'happy chick', cluck: 'cluck', crow: 'crow',
  cackle: 'egg song', alarm: 'alarm', other: 'not a chicken',
};
const SETTINGS_KEY = 'chickenTalk.conversation';

// -- test / demo parameters ---------------------------------------------------------------
const query = new URLSearchParams(location.search);
let demoUrl = null;
if (query.get('demo')) {
  try {
    const u = new URL(query.get('demo'), location.href);
    if (u.origin === location.origin) demoUrl = u.href; // never fetch from other sites
  } catch (_) { /* ignore */ }
}
const mute = query.get('mute') === '1';
const autostart = demoUrl ? query.get('autostart') : null; // honoured only together with demo=

const state = {
  engine: null,
  status: null,
  phrases: [],
  phraseById: new Map(),
  synthReady: false,
  wakeLock: null,
  wakeSupported: 'wakeLock' in navigator,
  events: new Set(),
  speakVolumeTouched: false,
};

// -- toasts & alerts -------------------------------------------------------------------------
function toast(message, level = 'info') {
  const box = $('toasts');
  const item = el('div', { class: `toast toast-${level}`, role: level === 'error' ? 'alert' : 'status' },
    el('span', { class: 'toast-msg', text: message }),
    el('button', { type: 'button', class: 'toast-close', 'aria-label': 'Dismiss', text: '×', onclick: () => item.remove() }));
  box.append(item);
  while (box.children.length > 3) box.firstElementChild.remove();
  setTimeout(() => item.remove(), level === 'error' ? 15000 : level === 'warning' ? 9000 : 5000);
}

/** Persistent alert (keyed so it isn't duplicated). action: {label, onClick}. */
function setAlert(key, text, level = 'warning', action = null) {
  let node = document.querySelector(`[data-alert="${key}"]`);
  if (!text) {
    if (node) node.remove();
    return;
  }
  if (!node) {
    node = el('div', { class: `alert alert-${level}`, dataset: { alert: key }, role: level === 'error' ? 'alert' : 'status' });
    $('alerts').append(node);
  }
  node.className = `alert alert-${level}`;
  node.replaceChildren(el('p', { text }));
  if (action) node.append(el('button', { type: 'button', class: 'btn btn-primary btn-small', text: action.label, onclick: action.onClick }));
}

// -- engine messages ---------------------------------------------------------------------
// Demo/test mode only: every engine message (except status) as a JSON line in a hidden
// element, so headless test runs can inspect what happened after toasts expired.
const testLog = demoUrl ? document.createElement('pre') : null;
if (testLog) {
  testLog.id = 'test-log';
  testLog.hidden = true;
  document.body.append(testLog);
}
function logTest(obj) {
  if (testLog) testLog.append(document.createTextNode(`${JSON.stringify(obj)}\n`));
}
window.addEventListener('error', (e) => logTest({ type: 'js-error', message: String(e.message) }));
window.addEventListener('unhandledrejection', (e) => logTest({ type: 'js-error', message: String(e.reason && (e.reason.stack || e.reason)) }));

function onEngineEvent(msg) {
  if (msg && msg.type !== 'status') logTest(msg);
  switch (msg && msg.type) {
    case 'status': applyStatus(msg); break;
    case 'heard':
    case 'said': addFeed(msg); break;
    case 'notice': {
      const level = msg.level === 'welfare' ? 'warning' : msg.level;
      toast(String(msg.message || ''), ['info', 'warning', 'error'].includes(level) ? level : 'info');
      break;
    }
    default: break;
  }
}

function applyStatus(st) {
  state.status = st;
  renderStatus();
}

function renderStatus() {
  const st = state.status || (state.engine ? state.engine.status() : null);
  if (!st) return;
  const line = $('status-line');
  let cls = 'status-idle';
  let text = 'Not listening';
  if (st.starting) text = 'Starting the microphone…';
  if (st.listening) {
    cls = 'status-listening';
    text = st.source && st.source.startsWith('demo') ? `Listening to a demo recording${mute ? ' (sound off)' : ''}` : 'Listening to your chickens';
  }
  if (st.conversation) {
    cls = 'status-conversation';
    const left = st.conversation.ends_at - Date.now() / 1000;
    text = `Conversation: ${st.conversation.replies} of ${st.conversation.max_replies} answers, ${fmtDuration(left)} left`;
  }
  if (st.listening && st.paused) {
    cls = 'status-paused';
    text = 'Paused – keep this screen open';
  }
  if (st.playing) text += ' · playing a sound';
  line.className = `status-line ${cls}`;
  $('status-text').textContent = text;
  document.body.dataset.mode = st.mode;

  const listenBtn = $('btn-listen');
  listenBtn.disabled = !state.engine || !!st.starting;
  listenBtn.classList.toggle('on', !!st.listening);
  listenBtn.setAttribute('aria-pressed', st.listening ? 'true' : 'false');
  $('btn-listen-label').textContent = st.starting ? 'Starting…' : st.listening ? 'Listening… tap to stop' : 'Tap to start listening';
  $('stop-all').hidden = !(st.listening || st.playing || st.conversation);

  // Audio suspended by iOS (phone call, Siri, another app) while we need it.
  const needAudio = !mute && (st.listening || st.conversation) && st.audio_state !== 'none';
  if (needAudio && st.audio_state !== 'running') {
    setAlert('audio', 'The iPhone paused the sound (maybe a call or another app). Tap to carry on.', 'warning',
      { label: 'Resume', onClick: () => { state.engine.resumeAudio(); } });
  } else setAlert('audio', null);

  // Plays left / volume limits
  $('plays-left').textContent = String(st.plays_left);
  $('plays-max').textContent = String(st.plays_per_minute);
  for (const id of ['speak-volume', 'cv-volume']) {
    const slider = $(id);
    slider.max = String(st.max_volume);
    if (Number(slider.value) > st.max_volume) slider.value = String(st.max_volume);
  }
  if (!state.speakVolumeTouched) $('speak-volume').value = String(st.default_volume);

  // Conversation
  const conv = st.conversation;
  $('conv-running').hidden = !conv;
  $('conv-fieldset').disabled = !!conv;
  if (conv) {
    $('conv-replies').textContent = `${conv.replies} / ${conv.max_replies}`;
    $('conv-remaining').textContent = fmtDuration(conv.ends_at - Date.now() / 1000);
  }
  const convBtn = $('btn-conv');
  convBtn.textContent = conv ? 'Stop conversation' : 'Start conversation';
  convBtn.classList.toggle('btn-stop', !!conv);
  convBtn.classList.toggle('btn-primary', !conv);

  updateWakeLock(st.listening);
  updateOutputs();
  refreshControls();
}

// -- wake lock -------------------------------------------------------------------------------
async function updateWakeLock(want) {
  if (!want) {
    if (state.wakeLock) {
      const wl = state.wakeLock;
      state.wakeLock = null;
      try { await wl.release(); } catch (_) { /* ignore */ }
    }
    $('wake-hint').hidden = true;
    return;
  }
  if (!state.wakeSupported) {
    $('wake-hint').textContent = 'Keep this screen on while listening: the iPhone stops the microphone when the screen locks. (Settings → Display & Brightness → Auto-Lock.)';
    $('wake-hint').hidden = false;
    return;
  }
  if (state.wakeLock || document.hidden || state.wakeRequesting) return;
  state.wakeRequesting = true;
  try {
    state.wakeLock = await navigator.wakeLock.request('screen');
    state.wakeLock.addEventListener('release', () => { state.wakeLock = null; });
    $('wake-hint').hidden = true;
  } catch (_) {
    $('wake-hint').textContent = 'Couldn’t keep the screen awake automatically. Please keep this screen on while listening.';
    $('wake-hint').hidden = false;
  } finally {
    state.wakeRequesting = false;
  }
}

document.addEventListener('visibilitychange', () => {
  if (!document.hidden && state.status && state.status.listening) updateWakeLock(true);
});

// -- controls ----------------------------------------------------------------------------------
function selectedPhrase() {
  return state.phraseById.get($('phrase-select').value) || null;
}

function refreshControls() {
  const st = state.status;
  const p = selectedPhrase();
  const playable = !!p && p.playable;
  const caution = playable && p.caution;
  $('caution-box').hidden = !caution;
  if (caution) $('caution-text').textContent = p.warning || 'This sound may upset or frighten your chickens.';
  $('speak-length-field').hidden = !(playable && p.bout);
  const limited = st && st.plays_left <= 0;
  $('btn-play').disabled = !state.engine || !playable || (st && st.playing) || limited
    || (caution && !$('caution-confirm').checked);
  $('btn-play').textContent = st && st.playing ? 'Playing…' : 'Play to chickens';
  if (limited) {
    showMsg($('speak-error'), `That’s ${st.plays_per_minute} sounds this minute – let your flock have a rest. You can play again in ${Math.ceil(st.retry_after)} s.`);
  } else if ($('speak-error').dataset.kind === 'rate') {
    showMsg($('speak-error'), '');
  }
  $('speak-error').dataset.kind = limited ? 'rate' : '';

  const crow = $('cv-crow').value === 'crow';
  $('cv-crow-warning').hidden = !crow;
  const inConv = !!(st && st.conversation);
  $('btn-conv').disabled = !state.engine || (st && st.starting)
    || (!inConv && (!state.synthReady || (crow && !$('cv-crow-confirm').checked)));
  $('cv-prompt-after').disabled = $('cv-open-with').value === 'none' || inConv;
}

function updateOutputs() {
  $('speak-volume-out').textContent = pct(Number($('speak-volume').value));
  $('cv-volume-out').textContent = pct(Number($('cv-volume').value));
  $('speak-seconds-out').textContent = `${$('speak-seconds').value} s`;
}

// -- phrases / speak -------------------------------------------------------------------------
function buildPhraseList(phrasesJson, synth) {
  state.phrases = phrasesJson.phrases.map((p) => ({
    ...p,
    caution: !!p.playback_caution,
    playable: !!synth && synth.isSupported(p),
    bout: !!synth && !synth.bout(p.vocalization).single, // a bout of sounds: the length can be chosen
  }));
  state.phraseById = new Map(state.phrases.map((p) => [p.id, p]));
  const avail = el('optgroup', { label: 'Available' });
  const unavail = el('optgroup', { label: 'Not available yet' });
  for (const p of state.phrases) {
    if (p.playable) avail.append(el('option', { value: p.id, text: p.caution ? `${p.english} (careful)` : p.english }));
    else unavail.append(el('option', { value: p.id, text: `${p.english} – not available yet` }));
  }
  const sel = $('phrase-select');
  sel.replaceChildren(...[avail, unavail].filter((g) => g.children.length));
  sel.disabled = false;
  onPhraseChange();
}

function onPhraseChange() {
  const p = selectedPhrase();
  $('caution-confirm').checked = false;
  showMsg($('speak-error'), '');
  $('phrase-info').hidden = !p;
  if (!p) return refreshControls();
  $('phrase-evidence').textContent = EVIDENCE[p.evidence] || p.evidence || 'Unknown';
  $('phrase-evidence').className = `evidence evidence-${p.evidence}`;
  showMsg($('phrase-unavailable'), p.playable ? ''
    : `Not available yet: the app has too few freely licensed recordings of this sound.${p.recognition ? ` Listening for it: ${p.recognition}` : ''}`);
  $('phrase-notes').textContent = p.notes || '';
  $('phrase-notes').hidden = !p.notes;
  $('phrase-recognition').textContent = p.recognition ? `Listening for it: ${p.recognition}` : '';
  $('phrase-recognition').hidden = !p.recognition || !p.playable;
  const list = $('phrase-sources');
  list.replaceChildren();
  for (const src of p.sources || []) {
    const item = el('li', {}, src);
    const m = /https:\/\/[^\s)]+/.exec(src); // link https URLs; everything else stays text
    if (m) {
      item.replaceChildren(src.slice(0, m.index),
        el('a', { href: m[0], target: '_blank', rel: 'noopener noreferrer', text: m[0] }), src.slice(m.index + m[0].length));
    }
    list.append(item);
  }
  $('phrase-sources-wrap').hidden = !(p.sources && p.sources.length);
  $('phrase-more').hidden = !(p.notes || p.recognition || (p.sources && p.sources.length));
  refreshControls();
}

function playToBird() {
  const p = selectedPhrase();
  if (!p || !state.engine) return;
  showMsg($('speak-error'), '');
  try {
    // Synchronous: the AudioContext is unlocked inside this tap (iOS rule).
    state.engine.speak(p.id, {
      volume: Number($('speak-volume').value),
      seconds: p.bout ? Number($('speak-seconds').value) : null,
      confirmed: $('caution-confirm').checked,
    });
  } catch (e) {
    if (e instanceof EngineError && e.code === 'confirm') {
      showMsg($('speak-error'), 'Please read the warning and tick “I understand” first.');
    } else if (e instanceof EngineError && e.code === 'rate') {
      renderStatus();
    } else {
      showMsg($('speak-error'), e.message || String(e));
    }
  }
}

// -- listening / conversation ------------------------------------------------------------------
async function toggleListen() {
  const eng = state.engine;
  if (!eng) return;
  const st = eng.status();
  if (st.listening) {
    eng.stopListening();
    return;
  }
  setAlert('mic', null);
  try {
    await eng.startListening(); // its first (synchronous) lines unlock audio in this tap
  } catch (e) {
    handleStartError(e);
  }
}

function handleStartError(e) {
  if (e instanceof EngineError && (e.code === 'mic-denied' || e.code === 'no-mic')) {
    setAlert('mic', e.message, 'error');
  } else {
    toast(`Couldn’t start: ${e.message || e}`, 'error');
  }
  renderStatus();
}

function readConvSettings() {
  const base = state.engine.defaultConversationSettings();
  return {
    ...base,
    open_with: $('cv-open-with').value,
    prompt_after_s: Number($('cv-prompt-after').value),
    reply_to_clucks: $('cv-reply-clucks').checked,
    reply_to_chicks: $('cv-reply-chicks').checked,
    chick_pleasure_reply: $('cv-chick-pleasure').value,
    cackle_reply: $('cv-cackle').value,
    crow_reply: $('cv-crow').value,
    volume: Number($('cv-volume').value),
    max_replies: Math.round(Number($('cv-max-replies').value)),
    max_minutes: Number($('cv-max-minutes').value),
    record: false, // the phone never stores the flock's sounds
  };
}

function fillConvForm(s) {
  $('cv-open-with').value = ['cluck', 'none'].includes(s.open_with) ? s.open_with : 'cluck';
  const prompt = String(s.prompt_after_s);
  if (![...$('cv-prompt-after').options].some((o) => o.value === prompt)) {
    $('cv-prompt-after').append(el('option', { value: prompt, text: `After ${prompt} seconds` }));
  }
  $('cv-prompt-after').value = prompt;
  $('cv-reply-clucks').checked = s.reply_to_clucks !== false;
  $('cv-reply-chicks').checked = s.reply_to_chicks !== false;
  $('cv-chick-pleasure').value = s.chick_pleasure_reply === 'brooding_cluck' ? 'brooding_cluck' : 'none';
  $('cv-cackle').value = s.cackle_reply === 'egg_song' ? 'egg_song' : 'none';
  // Crowing back always needs a fresh confirmation; don't restore it.
  $('cv-crow').value = 'none';
  $('cv-volume').value = String(s.volume);
  $('cv-max-replies').value = String(s.max_replies);
  $('cv-max-minutes').value = String(s.max_minutes);
  updateOutputs();
}

async function toggleConversation() {
  const eng = state.engine;
  if (!eng) return;
  if (eng.status().conversation) {
    eng.stopConversation();
    return;
  }
  showMsg($('conv-error'), '');
  const s = readConvSettings();
  setAlert('mic', null);
  try {
    await eng.startConversation(s, $('cv-crow-confirm').checked);
    try { localStorage.setItem(SETTINGS_KEY, JSON.stringify(s)); } catch (_) { /* ignore */ }
  } catch (e) {
    if (e instanceof EngineError && (e.code === 'invalid' || e.code === 'confirm')) {
      showMsg($('conv-error'), e.code === 'confirm' ? `${e.message} Tick “I understand” to continue.` : `Please check the settings: ${e.message}`);
    } else {
      handleStartError(e);
    }
  }
}

// -- feed ------------------------------------------------------------------------------------
function addFeed(ev) {
  if (!ev || !ev.id || state.events.has(ev.id)) return;
  state.events.add(ev.id);
  const feed = $('feed');
  const stick = feed.scrollHeight - feed.scrollTop - feed.clientHeight < 80;
  feed.append(ev.type === 'heard' ? renderHeard(ev) : renderSaid(ev));
  while (feed.children.length > MAX_FEED) {
    state.events.delete(feed.firstElementChild.dataset.id);
    feed.firstElementChild.remove();
  }
  updateEmpty();
  if (stick) feed.scrollTop = feed.scrollHeight;
}

function updateEmpty() {
  const feed = $('feed');
  const showOther = $('show-other').checked;
  $('feed-empty').hidden = [...feed.children].some((n) => showOther || !n.classList.contains('label-other'));
}

function renderHeard(ev) {
  const label = LABEL_NAMES[ev.label] ? ev.label : 'other';
  const cls = ['feed-item', 'heard', `label-${label}`];
  if (ev.own_playback) cls.push('own-playback');
  if (ev.unsure) cls.push('unsure');
  if (ev.welfare) cls.push('welfare-flag');
  const chick = label === 'chick_distress' || label === 'chick_pleasure';
  const meta = el('div', { class: 'meta' },
    el('span', { class: 'who', text: label === 'other' ? 'Heard' : chick ? 'A chick' : 'Your flock' }),
    el('time', { datetime: new Date(ev.time * 1000).toISOString(), text: fmtTime(ev.time) }),
    el('span', { class: `badge badge-${label}`, text: LABEL_NAMES[label] }),
    typeof ev.confidence === 'number' ? el('span', { text: `${pct(ev.confidence)} sure` }) : null,
    ev.tentative ? el('span', { class: 'tag', text: 'best guess' }) : null);
  const extra = [];
  if (ev.own_playback) extra.push(el('p', { class: 'extra', text: 'That was the app’s own sound, so it was ignored.' }));
  if (ev.welfare) extra.push(el('p', { class: 'welfare-note', text: `⚠️ ${ev.welfare}` }));
  return el('li', { class: cls.join(' '), dataset: { id: ev.id, time: String(ev.time) } },
    el('div', { class: 'bubble' }, meta, el('p', { class: 'caption', text: ev.text || ev.english || '(no caption)' }), ...extra));
}

function renderSaid(ev) {
  let why;
  if (ev.reason !== 'conversation') why = 'You played this';
  else if (ev.in_reply_to) why = 'Answering your chickens';
  else why = 'The app’s turn to start';
  const meta = el('div', { class: 'meta' },
    el('span', { class: 'who', text: 'Chicken Talk' }),
    el('time', { datetime: new Date(ev.time * 1000).toISOString(), text: fmtTime(ev.time) }),
    el('span', { class: 'badge', text: `${ev.duration} s` }));
  return el('li', { class: 'feed-item said', dataset: { id: ev.id, time: String(ev.time) } },
    el('div', { class: 'bubble' }, meta,
      el('p', { class: 'caption', text: `“${ev.english || ev.phrase_id || '?'}”` }),
      el('p', { class: 'extra', text: why })));
}

function toggleOther() {
  const show = $('show-other').checked;
  $('feed').classList.toggle('hide-other', !show);
  try { localStorage.setItem('chickenTalk.showOther', show ? '1' : '0'); } catch (_) { /* ignore */ }
  updateEmpty();
}

// -- loading ---------------------------------------------------------------------------------
async function getJSON(path) {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`${path}: ${res.status}`);
  return res.json();
}

async function decodeClips(clipsJson, onProgress) {
  const OAC = window.OfflineAudioContext || window.webkitOfflineAudioContext;
  const rate = clipsJson.sample_rate || 44100;
  const out = new Map();
  const list = clipsJson.clips || [];
  let next = 0;
  let done = 0;
  async function worker() {
    while (next < list.length) {
      const c = list[next++];
      try {
        const res = await fetch(`assets/${c.file}`);
        if (!res.ok) throw new Error(String(res.status));
        const data = await res.arrayBuffer();
        const off = new OAC(1, 1, rate); // decode at the clips' rate, whatever the phone's rate is
        const buf = await new Promise((resolve, reject) => {
          const p = off.decodeAudioData(data, resolve, reject);
          if (p && p.then) p.then(resolve, reject);
        });
        out.set(c.id, new Float32Array(buf.getChannelData(0)));
      } catch (e) {
        console.warn('clip failed', c.id, e);
      }
      done += 1;
      onProgress(done, list.length);
    }
  }
  await Promise.all(Array.from({ length: 6 }, worker));
  return out;
}

async function init() {
  $('btn-listen').addEventListener('click', toggleListen);
  $('btn-conv').addEventListener('click', toggleConversation);
  $('btn-play').addEventListener('click', playToBird);
  $('stop-all').addEventListener('click', () => state.engine && state.engine.stopAll());
  $('phrase-select').addEventListener('change', onPhraseChange);
  $('caution-confirm').addEventListener('change', refreshControls);
  $('speak-volume').addEventListener('input', () => { state.speakVolumeTouched = true; updateOutputs(); });
  for (const id of ['speak-seconds', 'cv-volume']) $(id).addEventListener('input', updateOutputs);
  $('cv-crow').addEventListener('change', () => { $('cv-crow-confirm').checked = false; refreshControls(); });
  $('cv-crow-confirm').addEventListener('change', refreshControls);
  $('cv-open-with').addEventListener('change', refreshControls);
  $('show-other').addEventListener('change', toggleOther);
  try { $('show-other').checked = localStorage.getItem('chickenTalk.showOther') === '1'; } catch (_) { /* ignore */ }
  toggleOther();
  updateOutputs();

  if (!window.isSecureContext) {
    setAlert('https', 'Open Chicken Talk from its https:// address: the iPhone only lets secure pages use the microphone.', 'error');
  }

  let params; let model; let phrasesJson; let clipsJson;
  try {
    [params, model, phrasesJson, clipsJson] = await Promise.all(
      ['assets/params.json', 'assets/model.json', 'assets/phrases.json', 'assets/clips.json'].map(getJSON));
  } catch (e) {
    $('status-text').textContent = 'Could not load the app';
    setAlert('load', `Couldn’t load the app’s files (${e.message}). Check the connection and reload.`, 'error');
    return;
  }
  configureConversation(params.conversation);
  state.engine = new LiveEngine({ params, model, phrases: phrasesJson, synth: null, onEvent: onEngineEvent, demoUrl, mute });
  let saved = null;
  try { saved = JSON.parse(localStorage.getItem(SETTINGS_KEY) || 'null'); } catch (_) { /* ignore */ }
  fillConvForm({ ...state.engine.defaultConversationSettings(), ...(saved || {}) });
  applyStatus(state.engine.status());
  buildPhraseList(phrasesJson, null);
  $('phrase-select').disabled = true;
  setInterval(() => { if (state.engine) applyStatus(state.engine.status()); }, 1000);

  const sel = $('phrase-select');
  const loading = el('option', { value: '', text: 'Loading chicken sounds…' });
  sel.prepend(loading);
  sel.value = '';
  onPhraseChange(); // nothing selected while loading: hide the phrase details
  const buffers = await decodeClips(clipsJson, (n, total) => { loading.textContent = `Loading chicken sounds… ${n}/${total}`; });
  const synth = new Synth(clipsJson, phrasesJson, buffers);
  state.engine.synth = synth;
  state.synthReady = true;
  buildPhraseList(phrasesJson, synth);
  if (!buffers.size) toast('Couldn’t load the chicken sounds, so the app can listen but not speak.', 'warning');
  renderStatus();

  if (autostart) {
    try {
      if (autostart === 'listen') await state.engine.startListening();
      else await state.engine.startConversation(readConvSettings(), false);
    } catch (e) {
      handleStartError(e);
    }
  }
}

// -- offline (service worker) --------------------------------------------------------------------
if ('serviceWorker' in navigator && window.isSecureContext) {
  navigator.serviceWorker.register('sw.js').then(() => navigator.serviceWorker.ready).then(() => {
    $('offline-state').textContent = 'Saved on this phone: works without internet.';
  }).catch(() => {
    $('offline-state').textContent = '';
  });
}

init();

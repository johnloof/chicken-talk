// Chicken Talk browser control panel. Plain ES2020, no dependencies.
// All server-provided text is inserted with textContent (never innerHTML).
'use strict';

(() => {
  // ---------------------------------------------------------------- helpers
  const $ = (id) => document.getElementById(id);

  /** Create an element. attrs: {class, text, dataset, on*: fn, other attrs}. */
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

  class ApiError extends Error {
    constructor(status, data) {
      super(detailText(data) || `Request failed (${status})`);
      this.status = status;
      this.data = data || {};
    }
  }

  /** FastAPI detail may be a string or a list of validation errors. */
  function detailText(data) {
    if (!data) return '';
    const d = data.detail;
    if (typeof d === 'string') return d;
    if (Array.isArray(d)) return d.map((e) => (e && e.msg) || String(e)).join('; ');
    if (d && typeof d === 'object') return d.message || JSON.stringify(d);
    return '';
  }

  async function api(method, path, body) {
    const opts = { method, headers: {} };
    if (body !== undefined) {
      opts.headers['Content-Type'] = 'application/json';
      opts.body = JSON.stringify(body);
    }
    let res;
    try {
      res = await fetch(path, opts);
    } catch (e) {
      throw new ApiError(0, { detail: 'Cannot reach the Chicken Talk server. Is it still running?' });
    }
    let data = null;
    try { data = await res.json(); } catch (_) { /* non-JSON body */ }
    if (!res.ok) throw new ApiError(res.status, data);
    return data;
  }

  const fmtTime = (t) => new Date(t * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
  const fmtNum = (n, d = 1) => (typeof n === 'number' && isFinite(n) ? n.toFixed(d) : '?');
  function fmtDuration(s) {
    s = Math.max(0, Math.round(s));
    return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
  }
  const EVIDENCE = { strong: 'well studied', moderate: 'some evidence', anecdotal: 'keeper lore' };

  function showMsg(node, text) {
    node.textContent = text || '';
    node.hidden = !text;
  }

  /** Run an async action with a button disabled meanwhile (prevents double clicks). */
  async function withBusy(btn, fn) {
    if (btn) btn.dataset.busy = '1';
    refreshControls();
    try { return await fn(); } finally {
      if (btn) delete btn.dataset.busy;
      refreshControls();
    }
  }

  // ---------------------------------------------------------------- state
  const state = {
    status: null,
    phrases: [],
    phraseById: new Map(),
    events: new Map(), // id -> event (heard/said)
    volumeTouched: false,
    convVolumeTouched: false,
    retryUntil: 0, // epoch ms until which bird playback is rate limited
    forceConfirm: null, // phrase id for which server demanded confirmation
    wsConnected: false,
    convFilledFromRunning: false,
    forceConfirmText: null,
  };
  const MAX_FEED = 500;

  // ---------------------------------------------------------------- toasts
  function toast(message, level = 'info') {
    const box = $('toasts');
    const item = el('div', { class: `toast toast-${level}`, role: level === 'error' ? 'alert' : 'status' },
      el('span', { class: 'toast-msg', text: message }),
      el('button', { type: 'button', class: 'toast-close', 'aria-label': 'Dismiss', text: '×', onclick: () => item.remove() }));
    box.append(item);
    while (box.children.length > 5) box.firstElementChild.remove();
    if (level !== 'error') setTimeout(() => item.remove(), level === 'warning' ? 15000 : 7000);
  }

  // ---------------------------------------------------------------- status
  function applyStatus(st) {
    if (!st || typeof st !== 'object') return;
    const { type, ...rest } = st;
    state.status = rest;
    renderStatus();
  }

  async function fetchStatus() {
    try { applyStatus(await api('GET', '/api/status')); } catch (e) { /* connection indicator covers this */ }
  }

  function renderStatus() {
    const st = state.status;
    if (!st) return;
    const modeNames = { idle: 'Idle', listening: 'Listening', conversation: 'Conversation' };
    const mode = $('st-mode');
    mode.textContent = modeNames[st.mode] || String(st.mode || '—');
    mode.className = `mode-pill mode-${st.mode}`;
    $('st-source').textContent = st.source || '—';
    $('st-recording').textContent = st.recording ? `On${st.session ? ` (${st.session})` : ''}` : 'Off';
    $('st-plays').textContent = `${st.plays_left ?? '?'}/${st.plays_per_minute ?? '?'}`;
    $('st-audio-out-wrap').hidden = st.audio_out !== false;
    $('st-audio-out').textContent = st.audio_out === false ? 'Unavailable' : 'OK';
    const hw = $('host-warning');
    showMsg(hw, st.host_warning || '');

    // Volume sliders: max from server, default once.
    for (const [id, touchedKey, def] of [['speak-volume', 'volumeTouched', st.default_volume], ['cv-volume', 'convVolumeTouched', null]]) {
      const slider = $(id);
      if (typeof st.max_volume === 'number') slider.max = String(st.max_volume);
      if (!state[touchedKey] && typeof def === 'number') slider.value = String(def);
      if (Number(slider.value) > Number(slider.max)) slider.value = slider.max;
      updateOutputs();
    }

    // Devices: reflect server selection unless the user is mid-change.
    for (const [id, key] of [['dev-input', 'input_device'], ['dev-output', 'output_device']]) {
      const sel = $(id);
      if (document.activeElement !== sel && !sel.dataset.busy) {
        const v = st[key] === null || st[key] === undefined ? '' : String(st[key]);
        if ([...sel.options].some((o) => o.value === v)) sel.value = v;
      }
    }

    // Conversation progress
    const conv = st.conversation;
    $('conv-running').hidden = !conv;
    if (conv) {
      $('conv-replies').textContent = `${conv.replies} / ${conv.max_replies}`;
      if (conv.settings && !state.convFilledFromRunning) {
        fillConvForm(conv.settings);
        state.convFilledFromRunning = true;
      }
    } else {
      state.convFilledFromRunning = false;
    }
    tickConversation();
    refreshControls();
  }

  function tickConversation() {
    const conv = state.status && state.status.conversation;
    if (!conv) return;
    const left = conv.ends_at ? conv.ends_at - Date.now() / 1000 : NaN;
    $('conv-remaining').textContent = isFinite(left) ? fmtDuration(left) : '—';
  }

  /** Enable/disable every control based on current status + local state. */
  function refreshControls() {
    const st = state.status;
    const known = !!st;
    const mode = st ? st.mode : null;
    const busy = (id) => !!$(id).dataset.busy;

    // Devices
    const idle = mode === 'idle';
    for (const id of ['dev-input', 'dev-output']) {
      $(id).disabled = !idle || busy(id) || $(id).options.length <= 1 && $(id).dataset.empty === '1';
    }
    $('dev-hint').textContent = idle ? 'Changing a device takes effect immediately.' : 'Devices can only be changed while idle.';

    // Listen
    $('btn-listen-start').disabled = !known || !!st.listening || busy('btn-listen-start');
    $('btn-listen-stop').disabled = !known || !st.listening || busy('btn-listen-stop');
    $('listen-record').disabled = !known || !!st.listening;

    // Conversation
    const inConv = mode === 'conversation';
    $('conv-fieldset').disabled = inConv;
    const crowBack = $('cv-crow').value === 'crow';
    $('cv-crow-warning').hidden = !crowBack;
    $('btn-conv-start').disabled = !known || inConv || busy('btn-conv-start') ||
      (crowBack && !$('cv-crow-confirm').checked);
    $('btn-conv-stop').disabled = !known || !inConv || busy('btn-conv-stop');

    // Speak
    const p = selectedPhrase();
    const caution = !!p && (p.caution || state.forceConfirm === p.id);
    $('caution-box').hidden = !caution;
    if (caution) $('caution-text').textContent = (p && p.warning) || state.forceConfirmText || 'This sound may upset or frighten your flock.';
    const limited = Date.now() < state.retryUntil;
    $('btn-preview').disabled = !p || !p.playable || busy('btn-preview');
    $('btn-play').disabled = !p || !p.playable || busy('btn-play') || limited ||
      (caution && !$('caution-confirm').checked);
  }

  function updateOutputs() {
    $('speak-volume-out').textContent = `${Math.round(Number($('speak-volume').value) * 100)}%`;
    $('cv-volume-out').textContent = `${Math.round(Number($('cv-volume').value) * 100)}%`;
  }

  // ---------------------------------------------------------------- phrases / speak
  function selectedPhrase() {
    return state.phraseById.get($('phrase-select').value) || null;
  }

  async function loadPhrases() {
    const sel = $('phrase-select');
    try {
      const list = await api('GET', '/api/phrases');
      state.phrases = Array.isArray(list) ? list : [];
    } catch (e) {
      sel.replaceChildren(el('option', { text: 'Could not load phrases' }));
      showMsg($('speak-error'), `Could not load the phrase list: ${e.message}`);
      return;
    }
    state.phraseById = new Map(state.phrases.map((p) => [p.id, p]));
    const avail = el('optgroup', { label: 'Available' });
    const unavail = el('optgroup', { label: 'Not available yet' });
    for (const p of state.phrases) {
      if (p.playable) {
        avail.append(el('option', { value: p.id, text: p.caution ? `${p.english} ⚠` : p.english }));
      } else {
        const why = p.unavailable_reason ? ` — ${p.unavailable_reason}` : ' — not available';
        unavail.append(el('option', { value: p.id, disabled: true, text: `${p.english}${why}` }));
      }
    }
    sel.replaceChildren(...[avail, unavail].filter((g) => g.children.length));
    if (!avail.children.length) {
      sel.prepend(el('option', { value: '', text: 'No phrases can be played yet', selected: true }));
    }
    sel.disabled = false;
    onPhraseChange();
  }

  function onPhraseChange() {
    const p = selectedPhrase();
    $('caution-confirm').checked = false;
    state.forceConfirm = null;
    state.forceConfirmText = null;
    showMsg($('speak-error'), '');
    $('phrase-evidence').textContent = p ? (EVIDENCE[p.evidence] || p.evidence || 'unknown') : '';
    $('phrase-evidence').className = `evidence evidence-${p ? p.evidence : 'none'}`;
    $('phrase-notes').textContent = p && p.notes ? p.notes : '';
    $('phrase-recognition').textContent = p && p.recognition ? `Recognising it: ${p.recognition}` : '';
    const list = $('phrase-sources-list');
    list.replaceChildren();
    for (const src of (p && p.sources) || []) {
      const m = /https?:\/\/[^\s)]+/.exec(src);  // link the URL if there is one; text stays text
      const item = el('li', {}, src);
      if (m) {
        item.replaceChildren(src.slice(0, m.index),
          el('a', { href: m[0], target: '_blank', rel: 'noopener noreferrer', text: m[0] }), src.slice(m.index + m[0].length));
      }
      list.append(item);
    }
    $('phrase-sources').hidden = !(p && p.sources && p.sources.length);
    $('phrase-info').hidden = !p;
    refreshControls();
  }

  let retryTimer = null;
  function startRetryCountdown(seconds, message) {
    state.retryUntil = Date.now() + seconds * 1000;
    clearInterval(retryTimer);
    const tick = () => {
      const left = Math.ceil((state.retryUntil - Date.now()) / 1000);
      if (left <= 0) {
        clearInterval(retryTimer);
        showMsg($('speak-error'), '');
        refreshControls();
        return;
      }
      showMsg($('speak-error'), `${message || 'Too many sounds this minute.'} You can play again in ${left} s.`);
    };
    tick();
    retryTimer = setInterval(tick, 500);
    refreshControls();
  }

  async function speak(target) {
    const p = selectedPhrase();
    if (!p) return;
    showMsg($('speak-error'), '');
    const body = {
      phrase_id: p.id,
      volume: Number($('speak-volume').value),
      confirmed: $('caution-confirm').checked,
      target,
    };
    const btn = target === 'preview' ? $('btn-preview') : $('btn-play');
    await withBusy(btn, async () => {
      try {
        const res = await api('POST', '/api/speak', body);
        if (target === 'preview' && res && res.audio_url) {
          const audio = $('preview-audio');
          audio.hidden = false;
          audio.src = res.audio_url;
          audio.play().catch(() => toast('Press play on the preview player to listen.', 'info'));
        } else if (res && res.said) {
          addEvent({ type: 'said', ...res.said });
        }
      } catch (e) {
        if (e.status === 429) {
          startRetryCountdown(Number(e.data.retry_after) || 10, e.message);
        } else if (e.status === 409 && e.data.needs_confirmation) {
          state.forceConfirm = p.id;
          state.forceConfirmText = e.message;
          $('caution-confirm').checked = false;
          refreshControls();
          showMsg($('speak-error'), 'Please read the warning and tick “I understand” before playing this sound.');
          $('caution-confirm').focus();
        } else {
          showMsg($('speak-error'), e.message);
        }
      }
    });
    if (target === 'bird') fetchStatus();
  }

  // ---------------------------------------------------------------- devices
  async function loadDevices() {
    showMsg($('dev-error'), '');
    let data;
    try {
      data = await api('GET', '/api/devices');
    } catch (e) {
      data = { inputs: [], outputs: [], error: e.message };
    }
    for (const [id, list] of [['dev-input', data.inputs], ['dev-output', data.outputs]]) {
      const sel = $(id);
      const items = Array.isArray(list) ? list : [];
      sel.replaceChildren(el('option', { value: '', text: 'System default' }),
        ...items.map((d) => el('option', { value: String(d.index), text: d.default ? `${d.name} (default)` : d.name })));
      sel.dataset.empty = items.length ? '0' : '1';
    }
    if (data.error) showMsg($('dev-error'), `Could not list audio devices: ${data.error}`);
    else if (!(data.inputs || []).length && !(data.outputs || []).length) showMsg($('dev-error'), 'No audio devices found.');
    renderStatus();
    refreshControls();
  }

  async function onDeviceChange() {
    const toVal = (v) => (v === '' ? null : Number(v));
    const sel = this;
    await withBusy(sel, async () => {
      try {
        applyStatus(await api('POST', '/api/devices', {
          input_device: toVal($('dev-input').value),
          output_device: toVal($('dev-output').value),
        }));
        toast('Audio device updated.', 'info');
      } catch (e) {
        toast(`Could not change device: ${e.message}`, 'error');
        await fetchStatus();
      }
    });
    renderStatus(); // revert/confirm the selection to what the server reports
  }

  // ---------------------------------------------------------------- listen
  async function listenStart() {
    await withBusy($('btn-listen-start'), async () => {
      try { applyStatus(await api('POST', '/api/listen/start', { record: $('listen-record').checked })); } catch (e) {
        toast(`Could not start listening: ${e.message}`, 'error');
        fetchStatus();
      }
    });
  }

  async function listenStop() {
    await withBusy($('btn-listen-stop'), async () => {
      try { applyStatus(await api('POST', '/api/listen/stop')); } catch (e) { toast(`Could not stop listening: ${e.message}`, 'error'); }
    });
  }

  async function stopEverything() {
    stopFeedAudio();
    $('preview-audio').pause();
    try {
      applyStatus(await api('POST', '/api/stop'));
      toast('Stopped everything.', 'info');
    } catch (e) {
      toast(`Stop failed: ${e.message}`, 'error');
    }
  }

  // ---------------------------------------------------------------- conversation
  const CONV_FALLBACK = {
    reply_to_clucks: true, reply_to_chicks: true, chick_pleasure_reply: 'none', cackle_reply: 'none',
    crow_reply: 'none', volume: 0.4, min_delay_s: 0.8, max_delay_s: 2.0, max_replies: 20, max_minutes: 10,
    record: true, open_with: 'cluck', prompt_after_s: 60,
  };

  function fillConvForm(s) {
    $('cv-reply-clucks').checked = !!s.reply_to_clucks;
    $('cv-reply-chicks').checked = !!s.reply_to_chicks;
    if (['none', 'brooding_cluck'].includes(s.chick_pleasure_reply)) $('cv-chick-pleasure').value = s.chick_pleasure_reply;
    if (['none', 'egg_song'].includes(s.cackle_reply)) $('cv-cackle').value = s.cackle_reply;
    if (['none', 'crow'].includes(s.crow_reply)) $('cv-crow').value = s.crow_reply;
    if (typeof s.volume === 'number') $('cv-volume').value = String(s.volume);
    $('cv-min-delay').value = s.min_delay_s ?? '';
    $('cv-max-delay').value = s.max_delay_s ?? '';
    $('cv-max-replies').value = s.max_replies ?? '';
    $('cv-max-minutes').value = s.max_minutes ?? '';
    $('cv-record').checked = !!s.record;
    if (['cluck', 'none'].includes(s.open_with)) $('cv-open-with').value = s.open_with;
    $('cv-prompt-after').value = s.prompt_after_s ?? '';
    $('cv-prompt-after').disabled = $('cv-open-with').value === 'none';
    updateOutputs();
    refreshControls();
  }

  async function loadConvDefaults() {
    try {
      fillConvForm({ ...CONV_FALLBACK, ...(await api('GET', '/api/conversation/defaults')) });
    } catch (e) {
      fillConvForm(CONV_FALLBACK);
      toast(`Using built-in conversation settings (${e.message}).`, 'warning');
    }
  }

  function readConvForm() {
    const num = (id) => Number($(id).value);
    const s = {
      reply_to_clucks: $('cv-reply-clucks').checked,
      reply_to_chicks: $('cv-reply-chicks').checked,
      chick_pleasure_reply: $('cv-chick-pleasure').value,
      cackle_reply: $('cv-cackle').value,
      crow_reply: $('cv-crow').value,
      volume: num('cv-volume'),
      min_delay_s: num('cv-min-delay'),
      max_delay_s: num('cv-max-delay'),
      max_replies: Math.round(num('cv-max-replies')),
      max_minutes: num('cv-max-minutes'),
      record: $('cv-record').checked,
      open_with: $('cv-open-with').value,
      prompt_after_s: num('cv-prompt-after'),
    };
    const errs = [];
    if (s.prompt_after_s !== 0 && !(s.prompt_after_s >= 20 && s.prompt_after_s <= 600)) {
      errs.push('“Cluck again after” must be 0 (never) or between 20 and 600 seconds.');
    }
    for (const id of ['cv-min-delay', 'cv-max-delay', 'cv-max-replies', 'cv-max-minutes', 'cv-prompt-after']) {
      const input = $(id);
      if (input.value === '' || !isFinite(Number(input.value))) errs.push(`${input.labels[0].textContent} needs a number.`);
    }
    if (s.min_delay_s > s.max_delay_s) errs.push('“Wait at least” must not be more than “Wait at most”.');
    if (s.max_replies < 1) errs.push('Max replies must be at least 1.');
    if (s.max_minutes <= 0) errs.push('Max minutes must be more than 0.');
    return { s, errs };
  }

  async function convStart(ev) {
    ev.preventDefault();
    const { s, errs } = readConvForm();
    showMsg($('conv-error'), errs.join(' '));
    if (errs.length) return;
    await withBusy($('btn-conv-start'), async () => {
      try {
        applyStatus(await api('POST', '/api/conversation/start', { ...s, confirmed: $('cv-crow-confirm').checked }));
      } catch (e) {
        if (e.status === 409 && e.data.needs_confirmation) {
          $('cv-crow-confirm').checked = false;
          showMsg($('conv-error'), `${e.message} Tick “I understand” to continue.`);
        } else {
          showMsg($('conv-error'), e.message);
        }
        fetchStatus();
      }
    });
  }

  async function convStop() {
    await withBusy($('btn-conv-stop'), async () => {
      try { applyStatus(await api('POST', '/api/conversation/stop')); } catch (e) { toast(`Could not stop conversation: ${e.message}`, 'error'); }
    });
  }

  // ---------------------------------------------------------------- feed audio
  const feedAudio = new Audio();
  let feedAudioBtn = null;
  function stopFeedAudio() {
    feedAudio.pause();
    if (feedAudioBtn) setPlayBtn(feedAudioBtn, false);
    feedAudioBtn = null;
  }
  function setPlayBtn(btn, playing) {
    btn.textContent = playing ? '■' : '▶';
    btn.setAttribute('aria-label', playing ? 'Stop' : btn.dataset.label);
    btn.setAttribute('aria-pressed', playing ? 'true' : 'false');
  }
  function playButton(url, label) {
    const btn = el('button', { type: 'button', class: 'play-btn', dataset: { label }, title: label });
    setPlayBtn(btn, false);
    btn.addEventListener('click', () => {
      if (feedAudioBtn === btn) { stopFeedAudio(); return; }
      stopFeedAudio();
      feedAudio.src = url;
      feedAudioBtn = btn;
      setPlayBtn(btn, true);
      feedAudio.play().catch(() => { toast('Could not play that sound in the browser.', 'warning'); stopFeedAudio(); });
    });
    return btn;
  }
  feedAudio.addEventListener('ended', stopFeedAudio);
  feedAudio.addEventListener('error', () => { if (feedAudioBtn) { toast('That sound file is no longer available.', 'warning'); stopFeedAudio(); } });

  // ---------------------------------------------------------------- feed
  function isNearBottom(node) {
    return node.scrollHeight - node.scrollTop - node.clientHeight < 80;
  }

  function addEvent(ev) {
    if (!ev || !ev.id || state.events.has(ev.id)) return;
    state.events.set(ev.id, ev);
    const feed = $('feed');
    const stick = isNearBottom(feed);
    const node = ev.type === 'heard' ? renderHeard(ev) : renderSaid(ev);
    // Insert in time order (events normally arrive in order, so scan from the end).
    let after = feed.lastElementChild;
    while (after && Number(after.dataset.time) > Number(ev.time)) after = after.previousElementSibling;
    if (after) after.after(node); else feed.prepend(node);

    if (ev.type === 'said' && ev.in_reply_to) {
      const target = document.getElementById(`ev-${ev.in_reply_to}`);
      if (target) target.classList.add('was-answered');
    }
    while (feed.children.length > MAX_FEED) {
      state.events.delete(feed.firstElementChild.dataset.id);
      feed.firstElementChild.remove();
    }
    updateEmpty();
    if (stick) scrollToLatest();
    else if (getComputedStyle(node).display !== 'none') $('btn-jump-latest').hidden = false;
  }

  function updateEmpty() {
    const feed = $('feed');
    const visible = [...feed.children].some((n) => getComputedStyle(n).display !== 'none');
    $('feed-empty').hidden = visible;
  }

  function scrollToLatest() {
    const feed = $('feed');
    feed.scrollTop = feed.scrollHeight;
    $('btn-jump-latest').hidden = true;
  }

  function badge(text, cls) {
    return el('span', { class: `badge ${cls}`, text });
  }

  // Classifier label -> colour group and badge text.
  const LABEL_GROUP = {
    chick_distress: 'chick', chick_pleasure: 'chick', cluck: 'adult', crow: 'adult', cackle: 'adult', alarm: 'alarm',
  };
  const LABEL_TEXT = {
    chick_distress: 'chick distress', chick_pleasure: 'chick pleasure', cluck: 'cluck', crow: 'crow',
    cackle: 'egg cackle', alarm: 'alarm', other: 'not a chicken',
  };

  function renderHeard(ev) {
    const group = LABEL_GROUP[ev.label] || 'other';
    const classes = ['feed-item', 'heard', `label-${group}`];
    if (ev.own_playback) classes.push('own-playback');
    if (ev.unsure) classes.push('unsure');
    if (ev.welfare) classes.push('has-welfare');
    const badgeNode = badge(LABEL_TEXT[ev.label] || 'not a chicken', `badge-${group}`);
    const meta = el('div', { class: 'meta' },
      el('time', { datetime: new Date(ev.time * 1000).toISOString(), text: fmtTime(ev.time) }),
      badgeNode,
      typeof ev.confidence === 'number' ? el('span', { class: 'conf', title: 'How confident the classifier is', text: `${Math.round(ev.confidence * 100)}% sure` }) : null,
      ev.tentative ? el('span', { class: 'tag', title: 'Meaning is a best guess', text: 'guess' }) : null);
    const body = el('p', { class: 'caption', text: ev.text || ev.english || '(no caption)' });
    const extra = [];
    if (ev.own_playback) extra.push(el('p', { class: 'note', text: '(our own playback, ignored)' }));
    if (ev.welfare) {
      extra.push(el('p', { class: 'welfare-note', role: 'note' }, el('strong', { text: 'Check on the flock: ' }), ev.welfare));
    }
    if (ev.call_type && ev.call_type.notes) {
      const c = ev.call_type;
      extra.push(el('p', { class: 'shape-meas', text:
        `${c.notes} note${c.notes === 1 ? '' : 's'} over ${fmtNum(c.duration_s, 1)} s` +
        (c.rate ? `, ${fmtNum(c.rate, 1)} notes/s` : '') + (c.pulse_rate ? `, pulsing ${fmtNum(c.pulse_rate, 0)}/s` : '') }));
    }
    const actions = ev.clip_url ? el('div', { class: 'actions' }, playButton(ev.clip_url, 'Play the recorded clip')) : null;
    return el('li', { class: classes.join(' '), id: `ev-${ev.id}`, tabindex: '-1', dataset: { id: ev.id, time: String(ev.time) } },
      el('div', { class: 'bubble' }, el('span', { class: 'who visually-hidden', text: 'Flock: ' }), meta, body, ...extra, actions));
  }

  function renderSaid(ev) {
    const meta = el('div', { class: 'meta' },
      el('time', { datetime: new Date(ev.time * 1000).toISOString(), text: fmtTime(ev.time) }),
      badge(ev.reason !== 'conversation' ? 'you chose' : (ev.in_reply_to ? 'auto reply' : 'app\u2019s turn'),
        ev.reason === 'conversation' ? 'badge-auto' : 'badge-manual'));
    let reason;
    if (ev.reason === 'conversation' && !ev.in_reply_to) {
      reason = el('p', { class: 'reason', text: 'The app started (or restarted) the conversation' });
    } else if (ev.reason === 'conversation') {
      reason = el('p', { class: 'reason' }, 'Conversation reply');
      if (ev.in_reply_to) {
        reason.append(' to ', el('button', {
          type: 'button', class: 'link-btn', text: 'this sound',
          onclick: () => highlight(ev.in_reply_to),
        }));
      }
    } else {
      reason = el('p', { class: 'reason', text: 'Played by you' });
    }
    const actions = ev.audio_url ? el('div', { class: 'actions' }, playButton(ev.audio_url, 'Play what we said')) : null;
    return el('li', { class: 'feed-item said', id: `ev-${ev.id}`, dataset: { id: ev.id, time: String(ev.time) } },
      el('div', { class: 'bubble' }, el('span', { class: 'who visually-hidden', text: 'Chicken Talk said: ' }), meta,
        el('p', { class: 'caption', text: `“${ev.english || ev.phrase_id || '?'}”` }), reason, actions));
  }

  function highlight(id) {
    const target = document.getElementById(`ev-${id}`);
    if (!target) { toast('That sound is no longer in the feed.', 'info'); return; }
    if (target.classList.contains('label-other') && !$('show-other').checked) {
      $('show-other').checked = true;
      toggleOther();
    }
    target.scrollIntoView({ behavior: 'smooth', block: 'center' });
    target.classList.remove('flash');
    void target.offsetWidth; // restart animation
    target.classList.add('flash');
    target.focus({ preventScroll: true });
  }

  function toggleOther() {
    const show = $('show-other').checked;
    $('feed').classList.toggle('hide-other', !show);
    try { localStorage.setItem('chickenTalk.showOther', show ? '1' : '0'); } catch (_) { /* ignore */ }
    updateEmpty();
  }

  // ---------------------------------------------------------------- websocket
  let ws = null;
  let wsDelay = 1000;
  let wsTimer = null;
  let pollTimer = null;

  function setConn(stateName, text) {
    const c = $('conn');
    c.className = `conn conn-${stateName}`;
    $('conn-text').textContent = text;
  }

  function connect() {
    clearTimeout(wsTimer);
    setConn('connecting', 'Connecting…');
    const url = `${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws`;
    try { ws = new WebSocket(url); } catch (e) { scheduleReconnect(); return; }
    ws.addEventListener('open', () => {
      state.wsConnected = true;
      wsDelay = 1000;
      setConn('ok', 'Connected');
      clearInterval(pollTimer);
      pollTimer = setInterval(fetchStatus, 15000); // refresh "plays left" as the minute rolls over
    });
    ws.addEventListener('message', (m) => {
      let msg;
      try { msg = JSON.parse(m.data); } catch (_) { return; }
      handleMessage(msg);
    });
    ws.addEventListener('close', () => {
      const was = state.wsConnected;
      state.wsConnected = false;
      ws = null;
      if (was) toast('Lost connection to the server. Reconnecting…', 'warning');
      scheduleReconnect();
    });
    ws.addEventListener('error', () => { /* close follows */ });
  }

  function scheduleReconnect() {
    const secs = Math.round(wsDelay / 1000);
    setConn('down', `Disconnected — retrying in ${secs} s`);
    clearInterval(pollTimer);
    pollTimer = setInterval(fetchStatus, 5000); // keep status roughly fresh meanwhile
    wsTimer = setTimeout(connect, wsDelay);
    wsDelay = Math.min(wsDelay * 2, 30000);
  }

  function handleMessage(msg) {
    switch (msg && msg.type) {
      case 'status': applyStatus(msg); break;
      case 'heard':
      case 'said': addEvent(msg); break;
      case 'notice': {
        // Welfare notices also appear in the feed item that caused them; the toast makes sure they're seen.
        const level = msg.level === 'welfare' ? 'warning' : msg.level;
        toast(String(msg.message || ''), ['info', 'warning', 'error'].includes(level) ? level : 'info');
        break;
      }
      default: break;
    }
  }

  // ---------------------------------------------------------------- wiring
  function init() {
    $('stop-all').addEventListener('click', stopEverything);
    $('phrase-select').addEventListener('change', onPhraseChange);
    $('caution-confirm').addEventListener('change', refreshControls);
    $('speak-volume').addEventListener('input', () => { state.volumeTouched = true; updateOutputs(); });
    $('cv-volume').addEventListener('input', () => { state.convVolumeTouched = true; updateOutputs(); });
    $('btn-preview').addEventListener('click', () => speak('preview'));
    $('btn-play').addEventListener('click', () => speak('bird'));
    $('btn-listen-start').addEventListener('click', listenStart);
    $('btn-listen-stop').addEventListener('click', listenStop);
    $('conv-form').addEventListener('submit', convStart);
    $('btn-conv-stop').addEventListener('click', convStop);
    $('cv-crow').addEventListener('change', () => { $('cv-crow-confirm').checked = false; refreshControls(); });
    $('cv-open-with').addEventListener('change', () => {
      $('cv-prompt-after').disabled = $('cv-open-with').value === 'none';
    });
    $('cv-crow-confirm').addEventListener('change', refreshControls);
    $('dev-input').addEventListener('change', onDeviceChange);
    $('dev-output').addEventListener('change', onDeviceChange);
    $('btn-dev-refresh').addEventListener('click', loadDevices);
    $('show-other').addEventListener('change', toggleOther);
    $('btn-jump-latest').addEventListener('click', scrollToLatest);
    $('feed').addEventListener('scroll', () => { if (isNearBottom($('feed'))) $('btn-jump-latest').hidden = true; });
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') stopFeedAudio();
    });

    try { $('show-other').checked = localStorage.getItem('chickenTalk.showOther') === '1'; } catch (_) { /* ignore */ }
    toggleOther();
    updateOutputs();
    refreshControls();
    setInterval(tickConversation, 1000);

    fetchStatus().then(() => {
      // Conversation volume default comes from defaults, so mark it as set once loaded.
      loadConvDefaults().then(() => { state.convVolumeTouched = true; });
    });
    loadPhrases();
    loadDevices();
    connect();
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();

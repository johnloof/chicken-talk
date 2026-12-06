# Chicken Talk web app: API contract

`chicken-talk web` starts a local server (default http://127.0.0.1:8765). All audio
input and output happens on the machine running the server (its microphone and
speakers); the browser is a control panel. Static files are served from
`chicken_talk/web/static/` (`index.html`, `app.js`, `style.css`), with no build step.

All JSON. Times are Unix epoch seconds (float). Errors use FastAPI's shape:
`{"detail": "message"}` (plus extra keys where noted).

## REST

### `GET /api/phrases`
```json
[{"id": "cluck", "english": "I'm here. All's well.", "vocalization": "cluck",
  "evidence": "moderate", "notes": "...", "playable": true, "unavailable_reason": null,
  "caution": false, "warning": null, "has_length": false,
  "recognition": "By sound: the classifier recognises clucking.",
  "sources": ["Collias 1987, Condor 89:510"]}]
```
- `playable=false` → `unavailable_reason` explains (e.g. "No recordings of this sound yet").
- `caution=true` → `warning` is a sentence to show prominently; playing needs `confirmed=true`.
- `has_length` is always false for chickens: every call type has its natural length
  (`seconds`, if given, must be 1-20 and only stretches or shortens bouts).
- Order: as in phrases.json.

### `GET /api/status` → Status object
```json
{"mode": "idle" | "listening" | "conversation",
 "listening": false, "recording": false, "session": null,
 "source": "microphone" | "demo: <file name>", "audio_out": true, "playing": false,
 "plays_left": 4, "plays_per_minute": 4, "max_volume": 0.8, "default_volume": 0.5,
 "input_device": null, "output_device": null,
 "conversation": null | {"replies": 0, "max_replies": 20, "started_at": 0.0, "ends_at": 0.0,
                         "settings": {...ConversationSettings}},
 "host_warning": null | "string"}
```

### `GET /api/devices`
```json
{"inputs":  [{"index": 0, "name": "MacBook Pro Microphone", "default": true}],
 "outputs": [{"index": 1, "name": "MacBook Pro Speakers", "default": true}]}
```
Empty lists (plus `"error": "..."`) if audio devices can't be queried.

### `POST /api/devices` `{"input_device": int|null, "output_device": int|null}` → Status
Only allowed while idle (409 otherwise).

### `POST /api/speak`
Request:
```json
{"phrase_id": "cluck", "volume": 0.5, "seconds": null, "confirmed": false,
 "target": "bird" | "preview"}
```
- `target="preview"`: renders audio only for the browser (nothing plays on the
  speakers, no rate limit, no confirmation needed). Response
  `{"ok": true, "audio_url": "/audio/preview/<token>.wav", "duration": 3.3}`.
- `target="bird"`: plays to the flock on the server's speakers. Response
  `{"ok": true, "said": <Said event>}`.
- Errors: 400 unknown/unplayable phrase or bad volume/seconds;
  409 `{"detail": "...", "needs_confirmation": true}` if caution and not confirmed;
  429 `{"detail": "...", "retry_after": 12.3}` rate-limited;
  409 `{"detail": "..."}` if something is already playing.

### `POST /api/listen/start` `{"record": true}` → Status
Starts the microphone (or demo file), captions every sound. `record=true` saves
the flock's sounds as Teach-mode clips (non-chicken sounds are not saved).
409 if already listening.

### `POST /api/listen/stop` → Status (also ends a conversation)

### `GET /api/conversation/defaults` → ConversationSettings
```json
{"reply_to_clucks": true, "reply_to_chicks": true,
 "chick_pleasure_reply": "none" | "brooding_cluck",
 "cackle_reply": "none" | "egg_song",
 "crow_reply": "none" | "crow",
 "volume": 0.4, "min_delay_s": 0.8, "max_delay_s": 2.0,
 "max_replies": 20, "max_minutes": 10, "record": true,
 "open_with": "cluck" | "none", "prompt_after_s": 60}
```

### `POST /api/conversation/start` `{...ConversationSettings, "confirmed": bool}` → Status
Starts listening if needed. Unless `open_with="none"` (or there are no cluck clips),
the app clucks first (about 1 s after start) and clucks again after `prompt_after_s`
seconds of silence from the flock (0 = never; otherwise 20-600). Then it replies
automatically (see chicken_talk/conversation.py):

| Heard | Reply |
|---|---|
| cluck, contentment trill | cluck (if `reply_to_clucks`) |
| chick distress | brooding cluck, or cluck if there are no brooding-cluck clips (if `reply_to_chicks`) |
| chick pleasure | `chick_pleasure_reply` |
| egg song | `cackle_reply` |
| crow | `crow_reply` |
| alarms, distress squawk, gakel, food call, whine | never answered |

Replies only use phrases with clips; if none is playable, there is no reply.
App-initiated plays are `said` events with `reason="conversation"` and `in_reply_to=null`.
`crow_reply="crow"` requires `confirmed=true` (409 with `needs_confirmation: true`
otherwise). 400 on invalid settings.

### `POST /api/conversation/stop` → Status (keeps listening)
### `POST /api/stop` → Status (stops playback, conversation and listening)

### Audio files (`audio/wav`)
- `/audio/preview/<token>.wav`, `/audio/said/<file>.wav`, `/audio/clips/<session>/clips/<file>.wav`
  (always use the URLs given in responses/events rather than building them)

## WebSocket `/ws`
Server → client JSON messages. On connect the server sends a `status` message
and the last 50 `heard`/`said` events (oldest first) so a reload restores the feed.

```json
{"type": "status", ...Status}

{"type": "heard", "id": "h17", "time": 1764100000.1, "duration": 0.92,
 "label": "chick_distress" | "chick_pleasure" | "cluck" | "crow" | "cackle" | "alarm" | "other",
 "confidence": 0.97,
 "text": "\"Food here, come eat!\" (fast clucking: a guess from its rhythm)",
 "phrase_id": "food_call" | null, "english": "Food here, come eat!" | null,
 "tentative": true, "unsure": false,
 "welfare": null | "Alarm call: look for a fox, dog, cat or other predator nearby.",
 "clip_url": "/audio/clips/<session>/clips/00012.wav" | null,
 "own_playback": false,
 "call_type": null | {"kind": "food_call", "notes": 7, "note_ms": 60, "gap_ms": 70, "rate": 8.1,
                      "pulse_rate": 8.3, "duration_s": 0.86, "noisiness": 0.21}}

{"type": "said", "id": "s4", "time": 1764100002.0, "phrase_id": "cluck",
 "english": "I'm here. All's well.", "duration": 2.5,
 "reason": "manual" | "conversation", "in_reply_to": "h17" | null,
 "audio_url": "/audio/said/s4.wav"}

{"type": "notice", "level": "info" | "warning" | "error" | "welfare", "message": "..."}
```
- `own_playback=true`: the microphone picked up the app's own playback; shown
  dimmed, never answered.
- `unsure=true`: confidence below the caption threshold; `text` starts with "(unsure".
- `call_type` is only set for `cluck` and `alarm` events (the labels refined by
  calltype.py); the classifier's own labels are mapped directly.
- `welfare`: set for alarm calls, the frustration call (gakel) and a chick calling in
  distress for a long time (8+ distress bouts within a minute, at most every 2
  minutes). The same text is also sent as a `notice` with `level="welfare"`.
  Never set for the app's own playback.
- Events with `label="other"` are sent too (UI may hide them by default).

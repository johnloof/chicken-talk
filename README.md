# Chicken Talk

Listens to chickens and shows a plain-English interpretation of each sound, and
plays real chicken sounds chosen from a list of English phrases. A port of
Canary Talk to chickens.

Chickens don't have words. Their calls signal a situation or state (food found,
hawk overhead, frustrated, lost chick, egg laid). The app maps sounds to a
small set of meanings, each with its evidence and sources; see
`chicken_talk/phrases.json` and `docs/design.md`.

## Setup

```bash
source .venv/bin/activate
pip install -e ".[dev]"
python scripts/fetch_zenodo.py        # chick calls, 288 MB (no account needed)
python scripts/fetch_wikimedia.py     # ~18 adult recordings, mostly crows (~25 min: Commons throttles)
python scripts/fetch_freesound.py     # adult hen and rooster calls: needs a free API key, see below
chicken-talk build-bank               # cut labelled clips from all of the above
python scripts/make_negatives.py      # macOS: speech and household / yard sounds for "not a chicken"
chicken-talk train                    # call classifier, a few minutes
pytest
chicken-talk phrases                  # lists phrases and which are playable
```

### Freesound key (for adult hen and rooster sounds)

There is no free, labelled set of adult chicken calls, so adult sounds come from
Freesound recordings (CC0 and CC-BY only), sorted into call types by their title
and tags. Only real chickens are kept: recordings whose title, tags or
description mention toys, imitations, sound effects, cooking, or other animals,
traffic or people in the recording are skipped (`NOT_CHICKEN_KEYS` in
`chicken_talk/dataset.py`). The search needs a free API key:

1. Make an account at https://freesound.org and request a key at
   https://freesound.org/apiv2/apply (any name and description will do).
2. Save the "Client secret/Api key" value without pasting it anywhere else:
   ```bash
   read -s "k?Freesound key: " && echo "$k" > .freesound_key
   ```
   `.freesound_key` is git-ignored.
3. `python scripts/fetch_freesound.py`, then `chicken-talk build-bank --force` and
   `chicken-talk train --rebuild`.

Without the key everything still works, with only the chick sounds and the few
Wikimedia recordings.

## Phrases

| Phrase | English | Can play now | Asks first | Recognised by sound |
|---|---|---|---|---|
| cluck | I'm here. All's well. | yes (383 clips, often noisy) | | yes (fair) |
| food_call | Food here, come eat! | needs clips | | guess from rhythm (clucks) |
| contentment_trill | All's well, I'm comfy. | needs clips | | guess from rhythm (clucks) |
| egg_song | I laid an egg! | yes (40 clips) | | not yet (Teach mode) |
| crow | This is my territory! | yes (211 clips) | **yes** | yes (often taken for a cluck) |
| aerial_alarm | Hawk! Take cover! | needs clips | **yes** | rarely (alarms seldom detected) |
| ground_alarm | Predator on the ground! Watch out! | needs clips | **yes** | rarely (alarms seldom detected) |
| distress_squawk | Help! I've been caught! | yes (28 clips) | **yes** | rarely (heard as an alarm) |
| gakel | I'm frustrated. I can't get what I want. | needs clips | | guess from rhythm (clucks) |
| whine | I'm uneasy. | needs clips | | not yet (Teach mode) |
| fast_cluck | Something good is coming! | needs clips | | not yet (Teach mode) |
| brooding_cluck | Stay close, chicks. | yes (7 clips, one recording) | | not yet (Teach mode) |
| chick_distress | I'm lost or cold. Help! | yes (1,944 clips) | **yes** | yes |
| chick_pleasure | I'm warm and happy. | yes (819 clips) | | yes (often taken for distress) |

"Asks first" phrases need confirmation before they play (`--yes` on the command
line, an "I understand" tick box in the apps), because of what they do to a flock
with hens, a rooster and chicks:

- **Alarm calls and the distress squawk** tell the flock a predator is near: birds
  freeze, crouch or bolt for cover.
- **A crow** can make your rooster crow back over and over or turn aggressive, and
  is loud for neighbours.
- **Chick distress peeps** send a broody hen searching for a "lost" chick and can
  upset other chicks.

"Recognised by sound" is what the app can caption today. With the Freesound
recordings, the classifier has learned chick distress and pleasure peeps, clucks
and crows (see below). It also has cackle and alarm classes, but Freesound has
too few of those calls, so it almost never picks them; they need your own birds
in Teach mode. When it hears clucks and alarms, it refines them by rhythm and
shape into food call, contentment trill, frustration call (gakel), aerial alarm
or ground alarm. Those captions are marked as guesses.

## Speak

```bash
chicken-talk speak cluck                       # by id ...
chicken-talk speak "I'm warm and happy."       # ... or by English text
chicken-talk speak crow --yes                  # caution phrases ask first unless --yes
chicken-talk speak chick_pleasure --seconds 5 --seed 3 --out peeps.wav   # write a file instead
```

Sounds are real recordings only, assembled the way the birds make them: peeps,
clucks and cackles are strung into bouts with gaps taken from real recordings;
a crow or an alarm is played as one whole call. Each call type has its natural
length; `--seconds` stretches or shortens bouts. Only clean clips are used (no
distortion, good signal-to-noise). Playback is limited to 4 per minute, and
digital volume is capped at 0.8 (default 0.5).

## Listen

```bash
chicken-talk listen --list-devices
chicken-talk listen                    # live microphone; Ctrl-C to stop
chicken-talk listen --file recording.wav --show-other --log heard.csv
```

Each detected sound (a bout of peeps or clucks, or one crow) is labelled and
printed with its English meaning. Notices flag sounds worth checking on:

- **alarm calls:** look for a hawk overhead or a predator on the ground;
- **the frustration call (gakel):** check feed, water and the nest boxes;
- **a chick calling in distress for a long time** (8+ distress bouts in a minute):
  check it is warm, fed and not separated.

### How accurate is it?

Measured by cross-validation that holds out whole recordings (each of the four
chicks in turn, and each adult recording; the model never heard that recording).
Precision: how often a caption is right. Recall: how many of those calls get
caught.

| Sound | Precision | Recall |
|---|---|---|
| chick distress | 0.74 | 0.87 |
| chick pleasure | 0.57 | 0.38 |
| cluck (adult) | 0.70 | 0.71 |
| crow (adult) | 0.67 | 0.59 |
| alarm (adult) | 0.00 | 0.00 |
| cackle (adult) | 0.00 | 0.00 |
| not a chicken (other) | 0.92 | 0.99 |

Adult calls come from 251 Freesound and Wikimedia recordings of real chickens
only, labelled from their titles and tags, so some labels are wrong.

- Distress peeps are recognised well. Most pleasure peeps get called distress.
- Crows and clucks get mixed up: about 3 in 10 crows are called clucks.
- Alarms and cackles are almost always called clucks. Teach mode is the fix.
- Noise makes pleasure peeps much harder: with strong pink or white noise or
  echo, recall often falls below a third, and sometimes to zero.
- Unseen non-chicken sounds are mostly ignored (speech 91-96%, synthetic
  household sounds 93-100%), but about 1 in 3 macOS alert sounds get called a
  cluck or a crow. Since adding adult calls, short tonal sounds can pass for
  adult calls.
- These are chicks under 12 hours old in a recording box. Older chicks, adult
  birds, your microphone and your coop will differ. Teach mode is how the app
  learns them.

`python scripts/evaluate_ood.py` reruns the held-out and heavy-noise tests.

`python scripts/evaluate_teach.py` measures how much Teach-mode labels help on a
chick the model hasn't heard. It uses the first half of that chick's recording
as Teach clips and tests on the second half, averaged over the four chicks:

| Teach labels | Pleasure recall | Distress recall | Not a chicken | Macro F1 |
|---|---|---|---|---|
| none | 0.52 | 0.92 | 0.97 | 0.79 |
| 10 | 0.67 | 0.93 | 0.97 | 0.83 |
| 50 | 0.68 | 0.95 | 0.96 | 0.84 |
| all available (22-128) | 0.68 | 0.95 | 0.96 | 0.84 |

Labelling the first 10 clips of a new bird helps most. After that the gains are
small: each recording had only 22-128 clips that Teach mode would have kept.

## Teach mode: your own flock

```bash
chicken-talk teach record                   # Ctrl-C to stop; saves each detected sound as a clip
chicken-talk teach note "hawk overhead"     # from another terminal: timestamp what's happening
chicken-talk teach label                    # least-confident clips first; plays each one
chicken-talk teach stats
chicken-talk train                          # includes your labels, weighted 5x the public recordings
```

While labelling, each clip gets a key: chick **d**istress, chick **p**leasure,
**c**luck, cro**w**, **e**gg cackle, **a**larm or **o**ther. Clucks and alarms
also get an optional finer call type: food call, fast cluck, contentment trill,
brooding cluck, gakel or whine for clucks, and aerial, ground or distress squawk
for alarms. You can add context too ("feeder empty"), and notes made within
2 minutes of a clip are shown.

A label with about 20 clips from two or more sessions becomes something the
classifier recognises. That is how crow, cluck, cackle and alarm get learned from
your own birds. Use headphones while labelling, so the flock doesn't hear its
own alarm calls replayed.

**Privacy:** sounds the model is confident aren't chickens (usually people talking)
are not saved unless you pass `--keep-other`, and `x` deletes a clip while
labelling. Everything stays in `data/teach/` on this machine (git-ignored).

## Browser app

```bash
chicken-talk web --open        # http://127.0.0.1:8765/
```

Everything is on one page:

- **Speak:** pick a phrase from a drop-down (ones without recordings are greyed out).
  If it has a warning, read it and tick "I understand". Set the volume, then
  choose *Preview here* (only you hear it, in the browser) or *Play to flock*.
- **Listen:** live captions of every sound, with a ▶ button to replay what was
  heard. Welfare notices appear in the feed. The flock's sounds are saved as
  Teach-mode clips; non-chicken sounds aren't.
- **Conversation:** the app answers the flock by itself:
  - a cluck gets a cluck back;
  - a chick in distress gets a hen's cluck;
  - happy chick peeps and the egg song get no reply unless you choose one;
  - a crow gets a crow back only if you choose that and confirm it;
  - alarm calls, squawks, food calls and frustration calls are never answered.

  It waits until the bird has finished, never answers its own playback, keeps to
  4 plays a minute, and stops after a set number of replies or minutes.
- A **Stop everything** button, device pickers, and a feed of everything heard and said.

All audio uses the microphone and speakers of the computer running the app; the
browser is a remote control. To use it from a phone on your Wi-Fi, run
`chicken-talk web --host 0.0.0.0` and open `http://<computer's IP>:8765/`. There's
no login, so only do this on a network you trust. To try it without birds:
`chicken-talk web --demo-file data/raw/zenodo_chickcall/chickcall_dataset/87SM_2020-01-27_15-43-59.wav --no-audio-out`.
The API is described in `docs/web_api.md`.

## iPhone app

See `docs/phone_app.md`.

## Sources and credits

| Source | Contents | Licence |
|---|---|---|
| [Chick Call Dataset, Zenodo 6655837](https://zenodo.org/records/6655837) | 4 recordings (~45 min) of chicks under 12 h old; 3,013 calls labelled pleasure / distress / uncertain | CC-BY-4.0 |
| [Wikimedia Commons](https://commons.wikimedia.org/wiki/Category:Audio_files_of_chickens) | 18 recordings (13 crows, 3 clucks, 1 cackle, 1 chick); per-file author and licence in `data/raw/wikimedia/metadata.csv` | 13 CC BY-SA, 3 public domain (as used in the clip bank) |
| [Freesound](https://freesound.org) | adult calls, after you add a key; per-clip author and licence in `data/raw/freesound/metadata.csv` | CC0 and CC-BY only |

`chicken-talk build-bank` prints a licence summary. `soundbank.attribution()`
lists the author, licence and URL of every recording used, for crediting
CC-BY and CC BY-SA sounds. Raw data lives in `data/raw/` and is git-ignored.

Meanings come from published chicken behaviour research: Collias 1987 (the 24
graded vocal signals), Evans, Evans & Marler 1993 and Wilson & Evans 2012
(aerial and ground alarms), Marler et al. 1986 and Evans & Evans 1999 (food
calls), Zimmerman et al. 2000 (the gakel), McGrath et al. 2024 (call durations
and valence), and Manteuffel et al. 2004 (vocalisations as welfare signs). Each
phrase lists its sources in `phrases.json` and in the app.

## Limitations

- **Adult calls:** with Freesound, the classifier knows clucks and crows, but it
  has too few alarms and cackles to recognise them. Freesound labels come from
  titles and tags, so some training examples are mislabelled. Teach mode, with
  your own birds, fixes both.
- **Call-type rules:** food call, contentment trill, gakel, and aerial vs ground
  alarm are rules based on rhythm and shape. Their thresholds come from the
  literature where it gives them, otherwise they are guesses (marked in
  `calltype.py`). They haven't been checked against labelled adult recordings,
  because none are public.
- **Few clips to play:** many cluck clips are noisy, the brooding cluck comes
  from a single recording, and there are no clips yet for food call,
  contentment trill, gakel, whine, fast cluck or the alarms.
- **Shared phone app:** the phone app is published, so it should bundle only
  CC0 and CC-BY clips. Most Wikimedia clips are CC BY-SA.

## Layout

```
chicken_talk/
  config.py        paths, audio constants
  dataset.py       chick annotations, adult recording metadata, tag -> call type
  vocabulary.py    English phrase list (phrases.json)
  capture.py       mic input + event detection
  features.py      spectrogram and note features
  classify.py      call classifier (chick distress / pleasure, cluck, crow, cackle, alarm, other)
  calltype.py      rhythm and shape rules: food call, trill, gakel, aerial / ground alarm
  interpret.py     sound -> English phrase, welfare notices
  soundbank.py     cut clips from the recordings
  synthesize.py    English phrase -> audio playback
  teach.py         Teach mode: record + label your own flock
  app.py           CLI: phrases | build-bank | train | listen | speak | teach | web
  live.py          live engine for the web app (listen, record, speak, converse)
  conversation.py  when and how to answer the flock
  portable.py      NumPy-only features the phone app reproduces
  web/             FastAPI server + static browser front end
scripts/fetch_zenodo.py  fetch_wikimedia.py  fetch_freesound.py  make_negatives.py
scripts/evaluate_ood.py  evaluate_teach.py  build_phone.py
```

## Bird welfare

Playback is capped in volume (0.8 of full scale, 0.5 by default) and rate (4 plays
a minute). Alarms, squawks, crows and chick distress peeps need confirmation.
In conversation mode the app never answers alarm, distress or frustration calls,
and crowing back is off unless you choose it and confirm. Keep the volume near a
real hen's level, keep exchanges short, and stop if the flock seems stressed.

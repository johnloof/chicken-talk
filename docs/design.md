# Chicken Talk design

Chicken Talk is a port of canary_talk (`~/PycharmProjects/canary_talk`) to chickens.
Same architecture, same safety rules; the chicken-specific parts are below.
The user's flock has **hens, a rooster and chicks / a broody hen**.

## Sound sources (see chicken_talk/dataset.py)

| Source | Licence | Labels | Fetch |
|---|---|---|---|
| Chick Call Dataset, Zenodo 6655837 | CC-BY-4.0 | every call: pleasure / distress / uncertain | `scripts/fetch_zenodo.py` (no key) |
| Freesound (query "chicken", "hen", "rooster", ...) | CC0 + CC-BY **only** (the phone app is published) | weak, per recording, from title/tags via `dataset.categorize` | `scripts/fetch_freesound.py`, needs `.freesound_key` |
| Wikimedia Commons, "Audio files of chickens" | CC / PD | weak, per recording | `scripts/fetch_wikimedia.py` (no key) |

Each adult source folder has `metadata.csv` (`dataset.METADATA_COLUMNS`) with author
and licence, so `phone/assets/ATTRIBUTION.txt` and the README can credit CC-BY clips.
Audio is stored as 44.1 kHz mono WAV after download (Freesound: the original if the
API allows it with a token, otherwise the HQ MP3 preview, decoded).

Everything must work when the adult sources are absent (no key yet): the app then
offers only the chick phrases plus whatever Wikimedia gives.

## Categories and labels

* **Clip categories** = the `vocalization` field in phrases.json: cluck, food_call,
  contentment_trill, cackle, crow, aerial_alarm, ground_alarm, distress_squawk, gakel,
  whine, fast_cluck, brooding_cluck, chick_distress, chick_pleasure. A phrase is
  playable when its category has enough clean clips (synthesize.py).
* **Classifier labels** (`dataset.CLASSIFIER_LABEL`): chick_distress, chick_pleasure,
  crow, cackle, alarm, cluck, plus `other` (non-chicken: speech, household sounds from
  scripts/make_negatives.py, and unannotated stretches of the chick recordings). A
  label with too few training events is dropped from the model, not faked.
* **Interpretation** (interpret.py) maps label → phrase, refined by acoustic rules in
  calltype.py (the chicken replacement for canary's single/repeated call shape):
  * cluck → food_call (pulses ~5-12/s, bout < ~2 s), contentment_trill (soft, > ~15
    pulses/s), gakel (> ~2.5 s, slow harsh syllables), otherwise cluck.
    Rule-derived meanings are tentative and say so in the caption.
  * alarm → aerial_alarm (one long noisy note) or ground_alarm (series of pulses).
  * chick_distress / chick_pleasure / crow / cackle → their phrase directly.
  * Welfare flags: gakel, alarms and repeated chick distress get a notice in the feed
    (e.g. "Frustration call: check feed, water and nest boxes").
* canary's courtship (A-phrase) detector has no chicken equivalent and is removed,
  in Python, the web app and the phone app.

## Event detection

Same streaming detector as canary_talk, band 250 Hz - 8 kHz (config.py). Events are
bouts: chick peeps are ~0.13 s (pleasure) / ~0.3 s (distress) with 0.05-0.25 s gaps,
so a bout of peeps merges into one event, labelled by majority of annotated call time.
Tune MERGE_GAP_S / MAX_EVENT_S on the data and document the numbers.

## Speaking (synthesize.py)

Real clips only, no synthesis of new sounds. Per category, a bout is assembled
from clips with natural spacing (chick peeps: real inter-call gaps from the
annotations; adult categories: whole detected events, since weak-labelled clips
are bouts). Same safety rules as canary: loudness normalisation, peak limit,
max 4 plays a minute, volume capped at 0.8 (default 0.5), `playback_caution`
phrases require confirmation (`--yes` on the CLI, a tick box in the web/phone app).

## Conversation policy (conversation.py)

| Heard | Reply |
|---|---|
| cluck / contentment trill | a cluck |
| chick_distress | brooding cluck if playable, else cluck ("Stay close, chicks.") |
| chick_pleasure | nothing by default (option: brooding cluck) |
| food call | nothing |
| cackle (egg song) | nothing by default (option: cackle back) |
| crow | nothing by default; crowing back only if the user chose it and confirmed (like canary's courtship option) |
| alarms, distress squawk, gakel | never answered (a welfare notice instead) |
| own playback, other, unsure | never answered |

Opening: cluck (default), or wait for the birds. Same min gap, max replies, max minutes,
4-plays-a-minute limit as canary.

## Teach mode

Labels: the classifier labels above + `other`; "call type" choices are the clip
categories, so labelled examples can later become recognised phrases (whine,
fast_cluck, brooding_cluck, which start as "not yet").

"""Command-line entry point."""

from __future__ import annotations

import argparse
from pathlib import Path

from .vocabulary import load_phrases


def _cmd_phrases() -> None:
    phrases = load_phrases()
    try:
        from .synthesize import Synthesizer

        synth = Synthesizer(phrases=phrases)
    except FileNotFoundError:
        synth = None  # no clip bank yet

    for p in phrases.values():
        flags = []
        if synth is not None:
            flags.append("playable" if synth.is_supported(p) else "no clips")
        if p.playback_caution:
            flags.append("caution")
        print(f"{p.id:20} {p.english:45} evidence={p.evidence:9} {', '.join(flags)}")
    if synth is None:
        print("\n(No clip bank yet: run `chicken-talk build-bank` to enable playback.)")


def _cmd_speak(args: argparse.Namespace) -> None:
    from .synthesize import (
        MAX_VOLUME,
        ConfirmationRequired,
        RateLimited,
        Synthesizer,
        UnsupportedPhrase,
        find_phrase,
        play,
        save,
    )

    synth = Synthesizer(seed=args.seed)
    try:
        phrase = find_phrase(args.phrase, synth.phrases)
        audio = synth.render(phrase, seconds=args.seconds)
    except (KeyError, UnsupportedPhrase) as e:
        raise SystemExit(str(e).strip("\"'"))

    print(f'{phrase.id}: "{phrase.english}" ({len(audio) / 44_100:.1f}s)')
    if args.out:
        save(audio, args.out)
        print(f"Saved to {args.out}")
        return

    confirmed = args.yes
    if phrase.playback_caution and not confirmed:
        print(f"Warning: {phrase.warning}" if phrase.warning else f"'{phrase.id}' needs confirmation.")
        answer = input("Play anyway? [y/N] ")
        confirmed = answer.strip().lower() in {"y", "yes"}
        if not confirmed:
            raise SystemExit("Not played.")
    try:
        play(audio, phrase, confirmed=confirmed, volume=min(args.volume, MAX_VOLUME))
    except (ConfirmationRequired, RateLimited) as e:
        raise SystemExit(str(e))


def _cmd_train(args: argparse.Namespace) -> None:
    from .classify import MODEL_PATH, USER_WEIGHT, train

    result = train(rebuild_data=args.rebuild)
    print(f"\n{result['n_events']} events: {result['meta']['class_counts']}")
    print("Cross-validated on held-out recordings:\n")
    print(result["cv"]["report_text"])
    if result["meta"].get("user_clips"):
        print(f"Included {result['meta']['user_clips']} of your labelled clips (weight {USER_WEIGHT:g}x).")
    print(f"Saved {MODEL_PATH}")


def _cmd_listen(args: argparse.Namespace) -> None:
    import csv
    import time
    from datetime import datetime

    from .capture import detect_events, file_blocks, list_input_devices, mic_blocks
    from .classify import Classifier
    from .config import SAMPLE_RATE
    from .calltype import SHAPED_LABELS, call_shape
    from .interpret import Context, interpret

    context = Context()

    if args.list_devices:
        print("\n".join(list_input_devices()))
        return

    classifier = Classifier()
    phrases = load_phrases()
    if args.file:
        blocks, sr = file_blocks(args.file)
        print(f"Listening to {args.file} ...")
    else:
        sr = SAMPLE_RATE
        blocks = mic_blocks(args.device, sr)
        print("Listening on the microphone (learning background noise for 0.5 s). Ctrl-C to stop.")

    log = None
    if args.log:
        new = not args.log.exists()
        log = args.log.open("a", newline="")
        writer = csv.writer(log)
        if new:
            writer.writerow(["time", "start_s", "duration_s", "label", "confidence", "phrase_id", "text", "welfare"])

    started = time.time()
    counts: dict[str, int] = {}
    try:
        for ev in detect_events(blocks, sr):
            pred = classifier.predict(ev.audio, sr)
            shape = call_shape(ev.audio, sr, pred.label) if pred.label in SHAPED_LABELS else None
            result = interpret(pred, phrases, shape, context=context, start=ev.start)
            context.heard(pred.label, ev.start, ev.duration)
            key = result.phrase.id if result.phrase else pred.label
            counts[key] = counts.get(key, 0) + 1
            if pred.label == "other" and not args.show_other:
                continue
            stamp = (f"{int(ev.start // 60):02d}:{ev.start % 60:04.1f}" if args.file
                     else datetime.fromtimestamp(started + ev.start).strftime("%H:%M:%S"))
            print(f"[{stamp}] {pred.label:14} {pred.confidence:4.0%}  {ev.duration:4.1f}s  {result.text}", flush=True)
            if result.welfare:
                print(f"           ! {result.welfare}", flush=True)
            if log:
                writer.writerow([datetime.now().isoformat(timespec="seconds"), round(ev.start, 2),
                                 round(ev.duration, 2), pred.label, round(pred.confidence, 3),
                                 result.phrase.id if result.phrase else "", result.text, result.welfare])
                log.flush()
    except KeyboardInterrupt:
        pass
    finally:
        if log:
            log.close()
    print("\nHeard: " + (", ".join(f"{k} x{v}" for k, v in sorted(counts.items())) or "nothing"))


def _cmd_teach(args: argparse.Namespace) -> None:
    from . import teach

    if args.teach_cmd == "note":
        row = teach.add_note(" ".join(args.text))
        print(f"Noted at {row['wall_time']:.0f}: {row['note']}")
    elif args.teach_cmd == "record":
        from .capture import file_blocks, mic_blocks
        from .config import SAMPLE_RATE

        if args.file:
            blocks, sr = file_blocks(args.file)
            print(f"Collecting sounds from {args.file} ...")
        else:
            sr = SAMPLE_RATE
            blocks = mic_blocks(args.device, sr)
            print("Recording from the microphone. Ctrl-C to stop.\n"
                  "Add context from another terminal: chicken-talk teach note \"hawk overhead\"")

        def show(row):
            print(f"  saved {row['clip']}  {row['duration_s']:.1f}s  model: {row['pred_label']} "
                  f"{row['confidence']:.0%}", flush=True)

        summary = teach.record(blocks, sr, keep_other=args.keep_other, on_event=show)
        print(f"\nSession {summary.session.name}: {summary.detected} sounds detected, "
              f"{summary.saved} saved, {summary.discarded_other} non-chicken sounds discarded.")
        print("Next: chicken-talk teach label")
    elif args.teach_cmd == "label":
        queue = teach.review_queue(args.order)
        if queue.empty:
            print("Nothing to label. Record some sounds first: chicken-talk teach record")
            return
        print(f"{len(queue)} clips to label ({args.order} first). Clips play through your speakers:\n"
              "headphones are better, so your flock doesn't hear its own calls (especially alarms).")
        done = teach.label_loop(queue, play=None if args.no_play else teach.play_clip, limit=args.limit)
        print(f"\nLabelled {done['labelled']}, skipped {done['skipped']}, deleted {done['deleted']}.")
        print("When you have a few dozen labels: chicken-talk train")
    elif args.teach_cmd == "stats":
        st = teach.stats()
        print(f"Sessions: {st['sessions']}   clips: {st['clips']}   labelled: {st['labelled']}")
        if st["labels"]:
            print("Labels: " + ", ".join(f"{k} {v}" for k, v in st["labels"].items()))
        if st["call_types"]:
            print("Call types: " + ", ".join(f"{k} {v}" for k, v in st["call_types"].items()))
        if st.get("model_agreement") is not None:
            print(f"The model's guess matched your label {st['model_agreement']:.0%} of the time.")


def main() -> None:
    parser = argparse.ArgumentParser(prog="chicken-talk")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("phrases", help="list the English phrases and whether they can be played")
    bank = sub.add_parser("build-bank", help="cut labelled clips from the recordings into data/clips/")
    bank.add_argument("--force", action="store_true", help="rebuild even if a clip bank exists")
    tr = sub.add_parser("train", help="train the chicken call classifier on the recordings")
    tr.add_argument("--rebuild", action="store_true", help="re-detect events instead of using the cache")

    listen = sub.add_parser("listen", help="translate chicken sounds from the microphone or a file")
    listen.add_argument("--file", type=Path, help="analyze an audio file instead of the microphone")
    listen.add_argument("--device", help="input device index or name (see --list-devices)")
    listen.add_argument("--list-devices", action="store_true", help="list microphones and exit")
    listen.add_argument("--show-other", action="store_true", help="also print non-chicken sounds")
    listen.add_argument("--log", type=Path, help="append results to this CSV file")

    speak = sub.add_parser("speak", help="play chicken sounds for an English phrase")
    speak.add_argument("phrase", help="phrase id (e.g. cluck) or its English text")
    speak.add_argument("--out", type=Path, help="write a WAV file instead of playing")
    speak.add_argument("--seconds", type=float, default=None,
                       help="approximate length in seconds (default: natural length for the call type)")
    speak.add_argument("--volume", type=float, default=0.5, help="digital gain, max 0.8 (default 0.5)")
    speak.add_argument("--seed", type=int, help="random seed for reproducible output")
    speak.add_argument("--yes", action="store_true", help="skip the confirmation for caution phrases")

    teach_p = sub.add_parser("teach", help="record and label your own flock (Teach mode)")
    tsub = teach_p.add_subparsers(dest="teach_cmd", required=True)
    rec = tsub.add_parser("record", help="save detected sounds from the mic or a file for labelling")
    rec.add_argument("--file", type=Path, help="collect from an audio file instead of the microphone")
    rec.add_argument("--device", help="input device index or name")
    rec.add_argument("--keep-other", action="store_true",
                     help="also keep sounds the model thinks aren't chickens (may include people talking)")
    note = tsub.add_parser("note", help="timestamp what's happening, e.g. 'hawk overhead'")
    note.add_argument("text", nargs="+")
    lab = tsub.add_parser("label", help="listen to saved clips and label them")
    lab.add_argument("--order", choices=["uncertain", "time"], default="uncertain",
                     help="least-confident model guesses first (default) or chronological")
    lab.add_argument("--limit", type=int, help="stop after this many clips")
    lab.add_argument("--no-play", action="store_true", help="don't play audio (label from the info shown)")
    tsub.add_parser("stats", help="how much you've recorded and labelled")

    web = sub.add_parser("web", help="start the browser app (listen, speak, converse)")
    web.add_argument("--host", default="127.0.0.1",
                     help="address to serve on (default: this computer only; 0.0.0.0 = your network, no login!)")
    web.add_argument("--port", type=int, default=8765)
    web.add_argument("--demo-file", type=Path, help="feed a recording instead of the microphone (for testing)")
    web.add_argument("--no-audio-out", action="store_true", help="don't play sounds (for testing)")
    web.add_argument("--open", action="store_true", help="open the app in your browser")

    args = parser.parse_args()
    if args.cmd == "phrases":
        _cmd_phrases()
    elif args.cmd == "build-bank":
        from .soundbank import attribution, build_clip_bank, summarize

        index = build_clip_bank(force=args.force)
        print(summarize(index).to_string())
        print(f"\n{len(index)} clips, {index['duration'].sum() / 60:.1f} min total")
        credits = attribution(index)
        print("\nLicences of the source recordings:")
        print(credits.groupby("license").size().to_string())
    elif args.cmd == "speak":
        _cmd_speak(args)
    elif args.cmd == "train":
        _cmd_train(args)
    elif args.cmd == "listen":
        _cmd_listen(args)
    elif args.cmd == "teach":
        _cmd_teach(args)
    elif args.cmd == "web":
        from .web.server import run

        run(args.host, args.port, demo_file=args.demo_file, audio_out=not args.no_audio_out,
            open_browser=args.open)
    else:
        raise SystemExit(f"'{args.cmd}' is not implemented yet.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Convert an audio file to clean ABC notation using Basic Pitch (Apache-2.0)
and music21 (BSD-3-Clause) + converter21 (MIT).

Features:
- Estimates real BPM with librosa.
- Filters ghost notes and optionally simplifies polyphonic MIDI to a clean
  non-overlapping, grid-snapped monophonic melody (prevents messy 8-voice ABC
  and broken tuplets like (24:17:1...)).
- Detects musical key with music21 and writes explicit Q:, M:4/4, and K: headers.
"""

from __future__ import annotations

import argparse
import pathlib
import sys


def estimate_bpm(audio_path: pathlib.Path, default: int = 120) -> int:
    """Estimate song BPM from audio using librosa."""
    try:
        import librosa
        import numpy as np

        y, sr = librosa.load(str(audio_path), sr=22050, mono=True, duration=180.0)
        tempo_arr, _ = librosa.beat.beat_track(y=y, sr=sr)
        val = float(np.atleast_1d(tempo_arr)[0])
        if val > 0 and np.isfinite(val):
            return max(50, min(int(round(val)), 220))
    except Exception as exc:
        print(f"      Warning: BPM detection failed ({exc}); using {default}", flush=True)
    return default


def simplify_midi_to_melody(
    midi_data,
    bpm: int,
    min_duration: float = 0.08,
    min_velocity: int = 35,
    subdivision: int = 4,
    prefer_vocal_range: bool = True,
):
    """Build a clean single-track, non-overlapping, grid-snapped MIDI melody."""
    import pretty_midi

    grid = 60.0 / float(bpm) / float(subdivision)  # 1/16 note when subdivision=4

    notes = []
    for inst in midi_data.instruments:
        if inst.is_drum:
            continue
        for n in inst.notes:
            if (n.end - n.start) < min_duration or n.velocity < min_velocity:
                continue
            notes.append(n)

    if not notes:
        return midi_data

    # Quantize to grid and pick the dominant note per time step
    # Score favors vocal/lead range (MIDI 48-84), then higher pitch, then velocity.
    slots: dict[int, object] = {}

    def note_priority(n):
        in_vocal = 1 if (48 <= n.pitch <= 84) else 0
        key_vocal = in_vocal if prefer_vocal_range else 1
        return (key_vocal, n.pitch, n.velocity, n.end - n.start)

    for n in notes:
        s_idx = int(round(n.start / grid))
        e_idx = max(s_idx + 1, int(round(n.end / grid)))
        for idx in range(s_idx, e_idx):
            prev = slots.get(idx)
            if prev is None or note_priority(n) > note_priority(prev):
                slots[idx] = n

    # Reconstruct contiguous non-overlapping notes
    clean_pm = pretty_midi.PrettyMIDI(initial_tempo=float(bpm))
    melody_inst = pretty_midi.Instrument(program=0, name="Melody")

    sorted_indices = sorted(slots.keys())
    if sorted_indices:
        cur_start = sorted_indices[0]
        cur_end = cur_start + 1
        cur_note = slots[cur_start]

        for idx in sorted_indices[1:]:
            n = slots[idx]
            # Merge consecutive steps of the same note object (same pitch & original span)
            if idx == cur_end and n.pitch == cur_note.pitch and abs(n.start - cur_note.start) < 1e-4:
                cur_end = idx + 1
            else:
                melody_inst.notes.append(
                    pretty_midi.Note(
                        velocity=int(min(127, max(40, cur_note.velocity))),
                        pitch=int(cur_note.pitch),
                        start=cur_start * grid,
                        end=cur_end * grid,
                    )
                )
                cur_start = idx
                cur_end = idx + 1
                cur_note = n

        melody_inst.notes.append(
            pretty_midi.Note(
                velocity=int(min(127, max(40, cur_note.velocity))),
                pitch=int(cur_note.pitch),
                start=cur_start * grid,
                end=cur_end * grid,
            )
        )

    clean_pm.instruments.append(melody_inst)
    return clean_pm


def audio_to_midi(
    audio_path: pathlib.Path,
    midi_path: pathlib.Path,
    bpm: int | None = None,
    simplify: bool = True,
    min_duration: float = 0.08,
    min_velocity: int = 35,
) -> tuple[float, int]:
    """Transcribe audio to MIDI with Basic Pitch (ONNX). Returns (duration_sec, bpm)."""
    import basic_pitch
    from basic_pitch.inference import predict

    detected_bpm = bpm if (bpm and bpm > 0) else estimate_bpm(audio_path)

    onnx_model_path = (
        pathlib.Path(basic_pitch.__file__).parent / "saved_models" / "icassp_2022" / "nmp.onnx"
    )
    _, midi_data, _ = predict(str(audio_path), model_or_model_path=onnx_model_path)
    duration = float(midi_data.get_end_time())

    if simplify:
        midi_data = simplify_midi_to_melody(
            midi_data,
            bpm=detected_bpm,
            min_duration=min_duration,
            min_velocity=min_velocity,
        )

    midi_path.parent.mkdir(parents=True, exist_ok=True)
    midi_data.write(str(midi_path))
    return duration, detected_bpm


def midi_to_abc(
    midi_path: pathlib.Path,
    abc_path: pathlib.Path,
    bpm: int | None = None,
    quantize: bool = True,
    time_signature: str = "4/4",
) -> tuple[pathlib.Path, str]:
    """Parse MIDI with music21, detect key, quantize strictly, and export ABC via converter21."""
    import converter21
    from music21 import converter, key, meter, tempo

    converter21.register()
    score = converter.parse(str(midi_path))

    detected_key = score.analyze("key")
    key_name = f"{detected_key.tonic.name} {detected_key.mode}"

    if quantize:
        # Strict power-of-two grid avoids weird tuplets like (24:17:1...)
        score.quantize((4,), inPlace=True)

    target = score.parts[0] if score.parts else score
    for el_cls in (key.KeySignature, key.Key, meter.TimeSignature, tempo.MetronomeMark):
        for existing in list(target.recurse().getElementsByClass(el_cls)):
            if existing.activeSite is not None:
                existing.activeSite.remove(existing)

    target.insert(0, meter.TimeSignature(time_signature))
    if bpm and bpm > 0:
        target.insert(0, tempo.MetronomeMark(number=bpm))
    target.insert(0, detected_key)

    abc_path.parent.mkdir(parents=True, exist_ok=True)
    score.write("abc", fp=str(abc_path))
    return abc_path, key_name


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert audio to clean ABC notation (Basic Pitch ONNX -> MIDI -> music21/converter21 -> ABC)."
    )
    parser.add_argument("audio", type=pathlib.Path, help="Input audio file (.mp3, .wav, .flac, .m4a, ...)")
    parser.add_argument("-o", "--output", type=pathlib.Path, default=None, help="Output .abc file path")
    parser.add_argument("--midi-out", type=pathlib.Path, default=None, help="Optional output .mid file path")
    parser.add_argument("--bpm", type=int, default=0, help="Override BPM (0 = auto-detect)")
    parser.add_argument("--keep-polyphony", action="store_true", help="Do not simplify MIDI to a single melody line")
    parser.add_argument("--min-duration", type=float, default=0.08, help="Minimum note duration in seconds")
    parser.add_argument("--min-velocity", type=int, default=35, help="Minimum MIDI note velocity (0-127)")
    parser.add_argument("--no-quantize", action="store_true", help="Skip music21 rhythmic quantization")
    args = parser.parse_args()

    if not args.audio.exists():
        print(f"Error: file not found: {args.audio}", file=sys.stderr)
        return 1

    abc_path = args.output or args.audio.with_suffix(".abc")
    midi_path = args.midi_out or abc_path.with_suffix(".mid")

    print(f"[1/2] Audio -> MIDI (Basic Pitch ONNX): {args.audio} -> {midi_path}", flush=True)
    duration, bpm = audio_to_midi(
        args.audio,
        midi_path,
        bpm=args.bpm or None,
        simplify=not args.keep_polyphony,
        min_duration=args.min_duration,
        min_velocity=args.min_velocity,
    )
    print(f"      Duration: {duration:.1f}s | BPM: {bpm} | Simplify melody: {not args.keep_polyphony}", flush=True)

    print(f"[2/2] MIDI -> ABC (music21 + converter21): {midi_path} -> {abc_path}", flush=True)
    _, key_name = midi_to_abc(midi_path, abc_path, bpm=bpm, quantize=not args.no_quantize)
    print(f"      Key: {key_name} | Done: {abc_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

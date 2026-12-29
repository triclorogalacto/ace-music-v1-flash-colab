#!/usr/bin/env python3
"""Convert an audio file to clean ABC notation with permissive licenses:
1. Demucs (MIT): separate audio into vocals.wav and no_vocals.wav.
2. librosa (ISC): estimate real BPM and infer bar-level chords from no_vocals.wav.
3. Basic Pitch ONNX (Apache-2.0): transcribe vocals.wav into clean melody MIDI.
4. music21 (BSD-3-Clause) + converter21 (MIT): detect key, quantize strictly,
   export ABC, and inject chord symbols aligned per bar.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys

PITCH_CLASSES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def separate_vocals_demucs(
    audio_path: pathlib.Path,
    out_dir: pathlib.Path,
    model_name: str = "htdemucs",
) -> tuple[pathlib.Path, pathlib.Path]:
    """Run Demucs two-stem vocal separation. Returns (vocals_wav, no_vocals_wav)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "demucs.separate",
        "-n",
        model_name,
        "--two-stems=vocals",
        "-o",
        str(out_dir),
        str(audio_path),
    ]
    subprocess.run(cmd, check=True)
    stem_dir = out_dir / model_name / audio_path.stem
    vocals = stem_dir / "vocals.wav"
    no_vocals = stem_dir / "no_vocals.wav"
    if not vocals.exists() or not no_vocals.exists():
        # Fallback search in case Demucs sanitized folder name
        candidates = list((out_dir / model_name).rglob("vocals.wav"))
        if not candidates:
            raise FileNotFoundError(f"Demucs did not produce vocals.wav in {out_dir}")
        vocals = candidates[0]
        no_vocals = vocals.with_name("no_vocals.wav")
    return vocals, no_vocals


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


def estimate_bar_chords(audio_path: pathlib.Path, bpm: int, beats_per_bar: int = 4) -> list[str]:
    """Estimate one major/minor chord label per bar using chroma_cqt templates."""
    import librosa
    import numpy as np

    y, sr = librosa.load(str(audio_path), sr=22050, mono=True)
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    bar_sec = (60.0 / float(bpm)) * float(beats_per_bar)
    hop_sec = 512.0 / float(sr)
    frames_per_bar = max(1, int(round(bar_sec / hop_sec)))

    templates = []
    labels = []
    for root in range(12):
        maj = np.zeros(12)
        maj[[root, (root + 4) % 12, (root + 7) % 12]] = [1.0, 0.85, 0.9]
        templates.append(maj / np.linalg.norm(maj))
        labels.append(PITCH_CLASSES[root])

        minor = np.zeros(12)
        minor[[root, (root + 3) % 12, (root + 7) % 12]] = [1.0, 0.85, 0.9]
        templates.append(minor / np.linalg.norm(minor))
        labels.append(f"{PITCH_CLASSES[root]}m")

    template_mat = np.stack(templates, axis=0)  # (24, 12)
    chords: list[str] = []
    for start in range(0, chroma.shape[1], frames_per_bar):
        seg = chroma[:, start : start + frames_per_bar]
        vec = seg.mean(axis=1)
        norm = float(np.linalg.norm(vec))
        if norm < 1e-6:
            chords.append("")
            continue
        scores = template_mat @ (vec / norm)
        chords.append(labels[int(np.argmax(scores))])
    return chords


def inject_chords_into_abc(abc_text: str, chords: list[str]) -> str:
    """Insert estimated chord symbols at the start of each bar in ABC body."""
    if not chords:
        return abc_text

    lines = abc_text.splitlines()
    out_lines: list[str] = []
    in_body = False
    bar_idx = 0

    for line in lines:
        if not in_body:
            out_lines.append(line)
            if line.startswith("K:"):
                in_body = True
            continue
        if line.startswith(("V:", "%%", "I:", "L:", "Q:", "M:", "K:", "%")) or not line.strip():
            out_lines.append(line)
            continue

        parts = line.split("|")
        new_parts: list[str] = []
        for i, part in enumerate(parts):
            # Skip empty trailing segments after a closing barline or comment
            stripped = part.strip()
            if not stripped or stripped.startswith("%"):
                new_parts.append(part)
                continue
            if bar_idx < len(chords) and chords[bar_idx]:
                # Avoid doubling if a quoted chord is already present
                if not re.match(r'^\s*"[A-G][b#]?m?"', part):
                    leading_ws = part[: len(part) - len(part.lstrip())]
                    rest = part.lstrip()
                    part = f'{leading_ws}"{chords[bar_idx]}"{rest}'
            bar_idx += 1
            new_parts.append(part)
        out_lines.append("|".join(new_parts))

    return "\n".join(out_lines) + "\n"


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

    grid = 60.0 / float(bpm) / float(subdivision)
    notes = [
        n
        for inst in midi_data.instruments
        if not inst.is_drum
        for n in inst.notes
        if (n.end - n.start) >= min_duration and n.velocity >= min_velocity
    ]
    if not notes:
        return midi_data

    def note_priority(n):
        in_vocal = 1 if (48 <= n.pitch <= 84) else 0
        return (in_vocal if prefer_vocal_range else 1, n.pitch, n.velocity, n.end - n.start)

    slots: dict[int, object] = {}
    for n in notes:
        s_idx = int(round(n.start / grid))
        e_idx = max(s_idx + 1, int(round(n.end / grid)))
        for idx in range(s_idx, e_idx):
            prev = slots.get(idx)
            if prev is None or note_priority(n) > note_priority(prev):
                slots[idx] = n

    clean_pm = pretty_midi.PrettyMIDI(initial_tempo=float(bpm))
    melody_inst = pretty_midi.Instrument(program=0, name="Vocal")

    sorted_indices = sorted(slots.keys())
    if sorted_indices:
        cur_start = sorted_indices[0]
        cur_end = cur_start + 1
        cur_note = slots[cur_start]
        for idx in sorted_indices[1:]:
            n = slots[idx]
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
    chords: list[str] | None = None,
    quantize: bool = True,
    time_signature: str = "4/4",
) -> tuple[pathlib.Path, str]:
    """Parse MIDI with music21, detect key, quantize strictly, export ABC, and inject chords."""
    import converter21
    from music21 import converter, key, meter, tempo

    converter21.register()
    score = converter.parse(str(midi_path))
    detected_key = score.analyze("key")
    key_name = f"{detected_key.tonic.name} {detected_key.mode}"

    if quantize:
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

    if chords:
        abc_text = abc_path.read_text(encoding="utf-8")
        abc_path.write_text(inject_chords_into_abc(abc_text, chords), encoding="utf-8")

    return abc_path, key_name


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert audio to clean ABC (Demucs -> Basic Pitch ONNX -> music21/converter21 + Chords)."
    )
    parser.add_argument("audio", type=pathlib.Path, help="Input audio file")
    parser.add_argument("-o", "--output", type=pathlib.Path, default=None, help="Output .abc path")
    parser.add_argument("--midi-out", type=pathlib.Path, default=None, help="Output .mid path")
    parser.add_argument("--no-demucs", action="store_true", help="Skip Demucs vocal separation")
    parser.add_argument("--no-chords", action="store_true", help="Skip bar-level chord inference")
    parser.add_argument("--bpm", type=int, default=0, help="Override BPM (0 = auto-detect)")
    parser.add_argument("--keep-polyphony", action="store_true", help="Do not simplify MIDI to melody")
    parser.add_argument("--min-duration", type=float, default=0.08, help="Minimum note duration (s)")
    parser.add_argument("--min-velocity", type=int, default=35, help="Minimum MIDI velocity (0-127)")
    args = parser.parse_args()

    if not args.audio.exists():
        print(f"Error: file not found: {args.audio}", file=sys.stderr)
        return 1

    abc_path = args.output or args.audio.with_suffix(".abc")
    midi_path = args.midi_out or abc_path.with_suffix(".mid")
    vocal_source = args.audio
    backing_source = args.audio

    if not args.no_demucs:
        print(f"[1/3] Separating vocals with Demucs: {args.audio}", flush=True)
        vocal_source, backing_source = separate_vocals_demucs(args.audio, abc_path.parent / "demucs_out")
        print(f"      Vocals: {vocal_source}\n      Backing: {backing_source}", flush=True)

    bpm = args.bpm if args.bpm > 0 else estimate_bpm(backing_source)
    print(f"[2/3] Audio -> MIDI (Basic Pitch ONNX) | BPM = {bpm}", flush=True)
    duration, bpm = audio_to_midi(
        vocal_source,
        midi_path,
        bpm=bpm,
        simplify=not args.keep_polyphony,
        min_duration=args.min_duration,
        min_velocity=args.min_velocity,
    )

    chords = None if args.no_chords else estimate_bar_chords(backing_source, bpm=bpm)
    print(f"[3/3] MIDI -> ABC (music21 + converter21) | bars/chords = {len(chords) if chords else 0}", flush=True)
    _, key_name = midi_to_abc(midi_path, abc_path, bpm=bpm, chords=chords)
    print(f"      Duration: {duration:.1f}s | BPM: {bpm} | Key: {key_name} | Done: {abc_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

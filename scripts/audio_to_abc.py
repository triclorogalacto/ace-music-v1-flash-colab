#!/usr/bin/env python3
"""Convert an audio file to ABC notation using Basic Pitch (Apache-2.0)
and music21 (BSD-3-Clause) + converter21 (MIT).

Note: music21 supports importing ABC natively but does not natively export ABC.
Registering `converter21` extends music21 with `.write("abc", fp=...)`.
"""

from __future__ import annotations

import argparse
import pathlib
import sys


def audio_to_midi(audio_path: pathlib.Path, midi_path: pathlib.Path) -> float:
    """Transcribe audio to MIDI with Spotify's Basic Pitch (ONNX). Returns duration in seconds."""
    import basic_pitch
    from basic_pitch.inference import predict

    onnx_model_path = (
        pathlib.Path(basic_pitch.__file__).parent / "saved_models" / "icassp_2022" / "nmp.onnx"
    )
    _, midi_data, _ = predict(str(audio_path), model_or_model_path=onnx_model_path)
    midi_path.parent.mkdir(parents=True, exist_ok=True)
    midi_data.write(str(midi_path))
    return float(midi_data.get_end_time())


def midi_to_abc(
    midi_path: pathlib.Path,
    abc_path: pathlib.Path,
    quantize: bool = True,
) -> pathlib.Path:
    """Parse MIDI with music21 and export ABC notation via converter21."""
    import converter21
    from music21 import converter

    converter21.register()
    score = converter.parse(str(midi_path))
    if quantize:
        score.quantize((4, 3), inPlace=True)
    abc_path.parent.mkdir(parents=True, exist_ok=True)
    score.write("abc", fp=str(abc_path))
    return abc_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert audio to ABC notation (Basic Pitch -> MIDI -> music21/converter21 -> ABC)."
    )
    parser.add_argument("audio", type=pathlib.Path, help="Input audio file (.mp3, .wav, .flac, .m4a, ...)")
    parser.add_argument(
        "-o",
        "--output",
        type=pathlib.Path,
        default=None,
        help="Output .abc file path (default: <audio_stem>.abc)",
    )
    parser.add_argument(
        "--midi-out",
        type=pathlib.Path,
        default=None,
        help="Optional path to save intermediate .mid file",
    )
    parser.add_argument(
        "--no-quantize",
        action="store_true",
        help="Skip music21 rhythmic quantization before ABC export",
    )
    args = parser.parse_args()

    if not args.audio.exists():
        print(f"Error: file not found: {args.audio}", file=sys.stderr)
        return 1

    abc_path = args.output or args.audio.with_suffix(".abc")
    midi_path = args.midi_out or abc_path.with_suffix(".mid")

    print(f"[1/2] Audio -> MIDI (Basic Pitch): {args.audio} -> {midi_path}", flush=True)
    duration = audio_to_midi(args.audio, midi_path)
    print(f"      Estimated MIDI duration: {duration:.1f}s", flush=True)

    print(f"[2/2] MIDI -> ABC (music21 + converter21): {midi_path} -> {abc_path}", flush=True)
    midi_to_abc(midi_path, abc_path, quantize=not args.no_quantize)
    print(f"Done: {abc_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

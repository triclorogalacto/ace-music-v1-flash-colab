#!/usr/bin/env python3
"""Lightweight, iPhone-friendly FastAPI Mobile Web UI backed by headless ComfyUI
for HeartMuLa (T2M) + MuLaCover (Cover).

Uses:
- T2M:   BobRandomNumber/ComfyUI-HeartMuLa (HeartMuLa-oss-3B, Apache-2.0)
- Cover: T8mars/Comfyui-Mulacover-T8 (HeartMuLa/MuLaCover, non-commercial MODEL_LICENSE)
"""

from __future__ import annotations

import os
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.parse
import uuid
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field

UPLOAD_JOBS: dict[str, dict[str, Any]] = {}

COMFY_URL = os.environ.get("COMFYUI_URL", "http://127.0.0.1:8188").rstrip("/")
DEFAULT_HEARTMULA_BASE = os.environ.get("HEARTMULA_BASE_PATH", "HeartMuLa")
DEFAULT_HEARTMULA_VERSION = os.environ.get("HEARTMULA_VERSION", "HeartMuLa-oss-3B")
DEFAULT_CODEC_VERSION = os.environ.get("HEARTCODEC_VERSION", "HeartCodec-oss-20260123")
DEFAULT_MULACOVER_ROOT = os.environ.get("MULACOVER_MODEL_ROOT", "/tmp/ComfyUI/models/MuLaCover-T8")
DEFAULT_MULACOVER_NODE_DIR = os.environ.get(
    "MULACOVER_NODE_DIR",
    "/tmp/ComfyUI/custom_nodes/Comfyui-Mulacover-T8",
)
DEFAULT_MULACOVER_DTYPE = os.environ.get("MULACOVER_DTYPE", "float16")
MIDI_STORE_DIR = Path(os.environ.get("MULACOVER_MIDI_DIR", "/tmp/mulacover_midi"))

app = FastAPI(title="HeartMuLa + MuLaCover ComfyUI Mobile Studio")


class GenerateRequest(BaseModel):
    task: str = Field(default="t2m")  # "t2m" or "cover"
    lyrics: str = Field(default="", max_length=12000)
    # T2M fields
    tags: str = Field(default="pop, piano, warm male vocal, acoustic", max_length=4000)
    model_version: str = Field(default=DEFAULT_HEARTMULA_VERSION)
    codec_version: str = Field(default=DEFAULT_CODEC_VERSION)
    # Cover fields
    cover_audio: str | None = Field(default=None)
    melody_midi: str | None = Field(default=None)
    chord_midi: str | None = Field(default=None)
    drum_midi: str | None = Field(default=None)
    topic: str = Field(default="", max_length=500)
    genre: str = Field(default="Vietnamese ballad", max_length=500)
    instrument: str = Field(default="piano, acoustic guitar, soft strings", max_length=1000)
    mood: str = Field(default="warm, emotional", max_length=500)
    bpm: float = Field(default=0.0, ge=0.0, le=300.0)
    semitone_shift: int = Field(default=0, ge=-12, le=12)
    octave_shift: int = Field(default=0, ge=-2, le=2)
    # Shared generation fields
    duration_seconds: int = Field(default=60, ge=5, le=300)
    seed: int = Field(default=-1)
    decode_seed: int = Field(default=-1)
    cfg_scale: float = Field(default=1.5, ge=0.1, le=5.0)
    temperature: float = Field(default=1.0, ge=0.1, le=2.0)
    top_k: int = Field(default=50, ge=1, le=8191)
    audio_format: str = Field(default="mp3")  # "mp3" | "flac" | "opus"
    mulacover_root: str = Field(default=DEFAULT_MULACOVER_ROOT)
    mulacover_dtype: str = Field(default=DEFAULT_MULACOVER_DTYPE)


def detect_duration_seconds(file_bytes: bytes, suffix: str) -> int | None:
    """Best-effort audio duration detection using librosa (if installed)."""
    tmp_path: Path | None = None
    try:
        import librosa
        import numpy as np

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
            tf.write(file_bytes)
            tmp_path = Path(tf.name)
        dur = float(librosa.get_duration(path=str(tmp_path)))
        if dur > 0 and np.isfinite(dur):
            return min(300, max(5, int(round(dur))))
    except Exception:
        return None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return None


def build_heartmula_workflow(req: GenerateRequest, seed: int, decode_seed: int) -> dict[str, Any]:
    """Build a ComfyUI API prompt graph for HeartMuLa T2M or MuLaCover Cover."""
    task = (req.task or "t2m").strip().lower()
    if task not in ("t2m", "cover"):
        raise ValueError(f"Unsupported task: {req.task}")

    workflow: dict[str, Any] = {}
    audio_ref: list[Any]

    if task == "t2m":
        workflow["1"] = {
            "class_type": "HeartMuLaLoader",
            "inputs": {
                "base_path": DEFAULT_HEARTMULA_BASE,
                "model_version": req.model_version,
                "torch_compile": False,
                "compile_backend": "inductor",
                "compile_mode": "default",
            },
        }
        workflow["2"] = {
            "class_type": "HeartMuLaCodecLoader",
            "inputs": {
                "base_path": DEFAULT_HEARTMULA_BASE,
                "codec_version": req.codec_version,
            },
        }
        workflow["3"] = {
            "class_type": "HeartMuLaMusicGenerator",
            "inputs": {
                "model": ["1", 0],
                "lyrics": req.lyrics,
                "tags": (req.tags or "").strip(),
                "duration_seconds": float(req.duration_seconds),
                "seed": int(seed),
                "temperature": float(req.temperature),
                "top_k": int(min(1000, max(1, req.top_k))),
                "cfg_scale": float(req.cfg_scale),
            },
        }
        workflow["4"] = {
            "class_type": "HeartMuLaAudioDecoder",
            "inputs": {
                "tokens": ["3", 0],
                "codec": ["2", 0],
            },
        }
        audio_ref = ["4", 0]
    else:
        use_midi = bool(req.melody_midi and req.chord_midi)
        if not use_midi and not req.cover_audio:
            raise ValueError("Cần upload file âm thanh gốc hoặc trích xuất MIDI trước khi Cover.")
        dtype = (req.mulacover_dtype or DEFAULT_MULACOVER_DTYPE).strip().lower()
        if dtype not in ("bfloat16", "float16", "float32"):
            dtype = "float16"
        workflow["11"] = {
            "class_type": "T8MuLaCoverModelLoader",
            "inputs": {
                "model_root": req.mulacover_root,
                "device": "auto",
                "dtype": dtype,
                "lazy_load": True,
            },
        }
        if use_midi:
            midi_inputs: dict[str, Any] = {
                "melody_midi": req.melody_midi,
                "chord_midi": req.chord_midi,
                "semitone_shift": int(req.semitone_shift),
                "octave_shift": int(req.octave_shift),
            }
            if req.drum_midi:
                midi_inputs["drum_midi"] = req.drum_midi
            workflow["12"] = {
                "class_type": "T8MuLaCoverMIDICondition",
                "inputs": midi_inputs,
            }
        else:
            workflow["10"] = {
                "class_type": "LoadAudio",
                "inputs": {
                    "audio": req.cover_audio,
                },
            }
            workflow["12"] = {
                "class_type": "T8MuLaCoverAudioCondition",
                "inputs": {
                    "model": ["11", 0],
                    "audio": ["10", 0],
                    "bpm": float(req.bpm),
                    "semitone_shift": int(req.semitone_shift),
                    "octave_shift": int(req.octave_shift),
                },
            }
        workflow["13"] = {
            "class_type": "T8MuLaCoverStyle",
            "inputs": {
                "topic": (req.topic or "").strip(),
                "genre": (req.genre or "").strip(),
                "instrument": (req.instrument or "").strip(),
                "mood": (req.mood or "").strip(),
            },
        }
        workflow["14"] = {
            "class_type": "T8MuLaCoverGenerate",
            "inputs": {
                "model": ["11", 0],
                "condition": ["12", 0],
                "lyrics": req.lyrics,
                "style_tags": ["13", 0],
                "duration_seconds": int(req.duration_seconds),
                "cfg_scale": float(req.cfg_scale),
                "temperature": float(req.temperature),
                "topk": int(min(8191, max(1, req.top_k))),
                "seed": int(seed),
                "decode_seed": int(decode_seed),
            },
        }
        audio_ref = ["14", 0]

    fmt = (req.audio_format or "mp3").strip().lower()
    prefix = f"audio/heartmula_{task}"
    if fmt == "flac":
        workflow["40"] = {
            "class_type": "SaveAudio",
            "inputs": {
                "audio": audio_ref,
                "filename_prefix": prefix,
            },
        }
    elif fmt == "opus":
        workflow["40"] = {
            "class_type": "SaveAudioOpus",
            "inputs": {
                "audio": audio_ref,
                "filename_prefix": prefix,
                "quality": "128k",
            },
        }
    else:
        workflow["40"] = {
            "class_type": "SaveAudioMP3",
            "inputs": {
                "audio": audio_ref,
                "filename_prefix": prefix,
                "quality": "V0",
            },
        }

    return workflow


def _extract_audio_items(outputs: dict[str, Any]) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    for node_out in (outputs or {}).values():
        if not isinstance(node_out, dict):
            continue
        for audio_entry in node_out.get("audio", []) or []:
            filename = audio_entry.get("filename")
            if not filename:
                continue
            subfolder = audio_entry.get("subfolder", "")
            ftype = audio_entry.get("type", "output")
            q = urllib.parse.urlencode({"filename": filename, "subfolder": subfolder, "type": ftype})
            items.append({
                "filename": filename,
                "subfolder": subfolder,
                "type": ftype,
                "url": f"/api/audio?{q}",
            })
    return items


@app.get("/api/health")
async def health() -> dict[str, Any]:
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get(f"{COMFY_URL}/system_stats")
            r.raise_for_status()
            stats = r.json()
        return {
            "ok": True,
            "comfyui": COMFY_URL,
            "devices": stats.get("devices", []),
            "default_dtype": DEFAULT_MULACOVER_DTYPE,
        }
    except Exception as exc:
        return {"ok": False, "comfyui": COMFY_URL, "error": str(exc)}


def _free_comfy_vram() -> None:
    """Ask ComfyUI to release GPU memory before running Demucs on CUDA."""
    try:
        with httpx.Client(timeout=10.0) as client:
            client.post(f"{COMFY_URL}/free", json={"unload_models": True, "free_memory": True})
    except Exception:
        pass


def _upload_bytes_to_comfy(filename: str, data: bytes, content_type: str = "audio/wav") -> str:
    with httpx.Client(timeout=120.0) as client:
        resp = client.post(
            f"{COMFY_URL}/upload/image",
            files={"image": (filename, data, content_type)},
            data={"overwrite": "true", "type": "input"},
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"ComfyUI upload lỗi ({resp.status_code}): {resp.text[:300]}")
        info = resp.json()
    comfy_name = info.get("name", filename)
    subfolder = info.get("subfolder", "")
    return f"{subfolder}/{comfy_name}" if subfolder else comfy_name


def _separate_stems_demucs(input_path: Path, work_dir: Path, job: dict[str, Any]) -> tuple[Path, Path]:
    """Separate vocals and accompaniment using Demucs (htdemucs), trying CUDA first then CPU."""
    out_dir = work_dir / "demucs_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    last_err = ""
    for device in ("cuda", "cpu"):
        if device == "cuda":
            _free_comfy_vram()
        job["step"] = f"Đang tách vocal & nhạc nền bằng Demucs ({device.upper()})…"
        cmd = [
            sys.executable, "-m", "demucs.separate",
            "--two-stems=vocals",
            "-n", "htdemucs",
            "-d", device,
            "-o", str(out_dir),
            str(input_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0:
            vocals_files = list(out_dir.rglob("vocals.wav"))
            no_vocals_files = list(out_dir.rglob("no_vocals.wav"))
            if vocals_files:
                return vocals_files[0], (no_vocals_files[0] if no_vocals_files else input_path)
            last_err = "Demucs chạy xong nhưng không tìm thấy vocals.wav."
        else:
            last_err = (res.stderr or res.stdout or "").strip()[-400:]
    raise RuntimeError(f"Demucs lỗi: {last_err}")


def _extract_melody_pyin(audio_path: Path, bpm: float) -> Any:
    """Extract clean monophonic vocal melody as (N, 3) 16th-note triplets using librosa.pyin."""
    import librosa
    import numpy as np
    import torch

    sr = 16000
    hop_length = 256
    y, _ = librosa.load(str(audio_path), sr=sr, mono=True)
    if y.size == 0:
        return torch.zeros((0, 3), dtype=torch.long)

    f0, voiced_flag, voiced_probs = librosa.pyin(
        y,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C6"),
        sr=sr,
        frame_length=2048,
        hop_length=hop_length,
    )
    frame_sec = hop_length / float(sr)
    probs = np.nan_to_num(voiced_probs, nan=0.0)
    voiced = (~np.isnan(f0)) & (voiced_flag | (probs >= 0.4))

    pitches = np.full(len(f0), -1, dtype=int)
    pitches[voiced] = np.clip(np.rint(librosa.hz_to_midi(f0[voiced])).astype(int), 36, 96)

    # Group contiguous same-pitch segments
    raw_notes: list[list[float]] = []
    i = 0
    n = len(pitches)
    while i < n:
        p = int(pitches[i])
        if p < 0:
            i += 1
            continue
        j = i + 1
        while j < n and int(pitches[j]) == p:
            j += 1
        onset_s = i * frame_sec
        offset_s = j * frame_sec
        if offset_s - onset_s >= 0.08:
            if raw_notes and raw_notes[-1][1] == p and (onset_s - raw_notes[-1][2]) <= 0.05:
                raw_notes[-1][2] = offset_s
            else:
                raw_notes.append([onset_s, p, offset_s])
        i = j

    # Quantize onto SymbolicCondition's 16th-note grid (bpm / 15 ticks per second)
    triplets: list[tuple[int, int, int]] = []
    for onset_s, p, offset_s in raw_notes:
        start = int(np.floor(onset_s * bpm / 15.0 + 0.5))
        end = int(np.floor(offset_s * bpm / 15.0 + 0.5))
        dur = max(1, end - start)
        if triplets:
            prev_s, prev_p, prev_d = triplets[-1]
            if start < prev_s + prev_d:
                if start <= prev_s:
                    if dur > prev_d:
                        triplets[-1] = (prev_s, int(p), dur)
                    continue
                triplets[-1] = (prev_s, prev_p, max(1, start - prev_s))
        triplets.append((start, int(p), dur))

    if not triplets:
        return torch.zeros((0, 3), dtype=torch.long)
    return torch.tensor(triplets, dtype=torch.long)


def _extract_symbolic_midis(
    melody_audio: Path,
    accomp_audio: Path,
    midi_dir: Path,
    bpm: float,
    job: dict[str, Any],
    melody_extractor: str = "pyin",
) -> dict[str, Any]:
    """Extract melody (pyin or YourMT3) and chords/drums (ChordNet/YourMT3), saving 3 MIDI files."""
    import gc

    node_dir = Path(DEFAULT_MULACOVER_NODE_DIR)
    vendor = node_dir / "vendor" / "mulacover"
    for directory in (vendor / "compat", vendor / "src"):
        val = str(directory)
        if directory.is_dir() and val not in sys.path:
            sys.path.insert(0, val)

    _free_comfy_vram()
    import torch
    from mulacover import MuLaCoverGenPipeline
    from mulacover.symbolic import SymbolicCondition

    extractor = (melody_extractor or "pyin").strip().lower()
    if extractor not in ("pyin", "yourmt3"):
        extractor = "pyin"

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    main_dtype = torch.float32 if device.type == "cpu" else torch.float16
    pipe = None
    try:
        job["step"] = "Đang nạp YourMT3 + ChordNet…"
        pipe = MuLaCoverGenPipeline.from_pretrained(
            DEFAULT_MULACOVER_ROOT,
            device=device,
            dtype={
                "mulacover": main_dtype,
                "codec": torch.float32,
                "qwen": torch.float32,
                "transcriptor": torch.float32,
            },
            lazy_load=True,
        )

        # 1) Trích chords + drums + BPM từ nhạc nền (hoặc file gốc nếu không tách Demucs)
        job["step"] = "Đang đo BPM & trích hợp âm / drums…"
        acc_inputs: dict[str, Any] = {"ref_audio": str(accomp_audio)}
        if bpm > 0:
            acc_inputs["bpm"] = float(bpm)
        cond_acc = pipe._symbolic_condition(acc_inputs)
        final_bpm = float(bpm) if bpm > 0 else float(cond_acc.bpm or 120.0)

        # 2) Trích melody từ vocals.wav (hoặc file gốc)
        if extractor == "pyin":
            job["step"] = f"Đang trích melody giọng hát (pyin @ {final_bpm:.1f} BPM)…"
            melody_tensor = _extract_melody_pyin(melody_audio, final_bpm)
            combined = SymbolicCondition(
                melody=melody_tensor,
                chords=cond_acc.chords,
                drums=cond_acc.drums,
                bpm=final_bpm,
            )
        elif accomp_audio.resolve() != melody_audio.resolve():
            job["step"] = f"Đang trích melody (YourMT3 @ {final_bpm:.1f} BPM)…"
            mel_inputs: dict[str, Any] = {"ref_audio": str(melody_audio), "bpm": final_bpm}
            cond_mel = pipe._symbolic_condition(mel_inputs)
            combined = SymbolicCondition(
                melody=cond_mel.melody,
                chords=cond_acc.chords,
                drums=cond_acc.drums,
                bpm=final_bpm,
            )
        else:
            combined = cond_acc

        midi_dir.mkdir(parents=True, exist_ok=True)
        paths = combined.save_midi(midi_dir)
        return {
            "melody_midi": str(paths["melody"]),
            "chord_midi": str(paths["chord"]),
            "drum_midi": str(paths["drums"]),
            "bpm_detected": round(float(combined.bpm), 1) if getattr(combined, "bpm", None) else None,
            "melody_notes": int(len(combined.melody)),
            "chord_events": int(len(combined.chords)),
            "drum_events": int(len(combined.drums)),
            "melody_extractor": extractor,
        }
    finally:
        pipe = None
        gc.collect()
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def _process_upload_job(
    job_id: str,
    raw: bytes,
    filename: str,
    content_type: str,
    separate_vocals: bool,
    bpm: float,
    melody_extractor: str = "pyin",
) -> None:
    job = UPLOAD_JOBS[job_id]
    suffix = Path(filename).suffix or ".mp3"
    work_dir = Path(tempfile.mkdtemp(prefix="hm_upload_"))
    try:
        src_path = work_dir / f"source{suffix}"
        src_path.write_bytes(raw)
        job["step"] = "Đang đo thời lượng file gốc…"
        duration_sec = detect_duration_seconds(raw, suffix)

        melody_src = src_path
        accomp_src = src_path
        upload_name = filename
        upload_bytes = raw
        upload_ctype = content_type or "application/octet-stream"
        separated = False
        warnings: list[str] = []

        if separate_vocals:
            try:
                vocals_path, no_vocals_path = _separate_stems_demucs(src_path, work_dir, job)
                melody_src = vocals_path
                accomp_src = no_vocals_path
                upload_name = f"{Path(filename).stem}_vocals.wav"
                upload_bytes = vocals_path.read_bytes()
                upload_ctype = "audio/wav"
                separated = True
            except Exception as exc:
                warnings.append(f"Không tách được Demucs ({exc}). Đã dùng file gốc.")

        # Trích MIDI 2 đường (vocal->melody, nhạc nền->chords/drums) để tải về kiểm tra & tái sử dụng
        midi_info: dict[str, Any] = {}
        try:
            midi_dir = MIDI_STORE_DIR / job_id
            midi_info = _extract_symbolic_midis(
                melody_src, accomp_src, midi_dir, bpm, job, melody_extractor=melody_extractor
            )
        except Exception as exc:
            warnings.append(f"Không trích trước được MIDI ({exc}). Sẽ chạy qua node ComfyUI.")

        # Vẫn upload audio lên ComfyUI để fallback nếu cần
        job["step"] = "Đang tải audio lên ComfyUI…"
        comfy_name = _upload_bytes_to_comfy(upload_name, upload_bytes, upload_ctype)

        midi_urls: dict[str, str] = {}
        if midi_info.get("melody_midi"):
            midi_urls = {
                "melody": f"/api/midi/{job_id}/melody",
                "chord": f"/api/midi/{job_id}/chord",
                "drums": f"/api/midi/{job_id}/drums",
            }

        job.update({
            "status": "done",
            "step": "Hoàn tất",
            "job_id": job_id,
            "comfy_name": comfy_name,
            "filename": upload_name,
            "duration": duration_sec,
            "size_bytes": len(upload_bytes),
            "separated": separated,
            "midi_urls": midi_urls,
            "warning": " | ".join(warnings),
            **midi_info,
        })
    except Exception as exc:
        job.update({"status": "error", "error": str(exc)})
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


@app.post("/api/upload")
async def upload_audio(
    file: UploadFile = File(...),
    separate_vocals: bool = Form(default=True),
    bpm: float = Form(default=0.0),
    melody_extractor: str = Form(default="pyin"),
) -> dict[str, Any]:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="File rỗng.")
    filename = Path(file.filename or "reference.mp3").name
    job_id = uuid.uuid4().hex[:12]
    UPLOAD_JOBS[job_id] = {"status": "running", "step": "Đang nhận file…", "filename": filename}
    t = threading.Thread(
        target=_process_upload_job,
        args=(
            job_id,
            raw,
            filename,
            file.content_type or "application/octet-stream",
            bool(separate_vocals),
            float(bpm or 0.0),
            (melody_extractor or "pyin").strip().lower(),
        ),
        daemon=True,
    )
    t.start()
    return {
        "ok": True,
        "job_id": job_id,
        "separate_vocals": bool(separate_vocals),
        "melody_extractor": (melody_extractor or "pyin").strip().lower(),
    }


@app.get("/api/upload/{job_id}")
async def upload_status(job_id: str) -> dict[str, Any]:
    job = UPLOAD_JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ upload.")
    return job


@app.get("/api/midi/{job_id}/{kind}")
async def download_midi(job_id: str, kind: str) -> Response:
    if kind not in ("melody", "chord", "drums"):
        raise HTTPException(status_code=400, detail="Loại MIDI không hợp lệ.")
    safe_id = Path(job_id).name
    path = MIDI_STORE_DIR / safe_id / f"{kind}.mid"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Không tìm thấy file MIDI.")
    return Response(
        content=path.read_bytes(),
        media_type="audio/midi",
        headers={"Content-Disposition": f'attachment; filename="{safe_id}_{kind}.mid"'},
    )


@app.post("/api/generate")
async def generate(req: GenerateRequest) -> dict[str, Any]:
    seed = req.seed if req.seed >= 0 else random.randint(1, 2**31 - 1)
    decode_seed = req.decode_seed if req.decode_seed >= 0 else random.randint(1, 2**31 - 1)
    try:
        prompt_graph = build_heartmula_workflow(req, seed, decode_seed)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(f"{COMFY_URL}/prompt", json={"prompt": prompt_graph})
            if resp.status_code >= 400:
                raise HTTPException(
                    status_code=502,
                    detail=f"ComfyUI từ chối prompt ({resp.status_code}): {resp.text[:600]}",
                )
            data = resp.json()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Lỗi gọi ComfyUI /prompt: {exc}")

    prompt_id = data.get("prompt_id")
    if not prompt_id:
        raise HTTPException(status_code=502, detail=f"Không nhận được prompt_id: {data}")

    return {
        "ok": True,
        "prompt_id": prompt_id,
        "seed": seed,
        "decode_seed": decode_seed,
        "task": req.task,
    }


@app.get("/api/job/{prompt_id}")
async def job_status(prompt_id: str) -> dict[str, Any]:
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            hist_resp = await client.get(f"{COMFY_URL}/history/{urllib.parse.quote(prompt_id)}")
            hist_resp.raise_for_status()
            hist = hist_resp.json()

            if prompt_id in hist:
                entry = hist[prompt_id]
                status = entry.get("status", {})
                if status.get("status_str") == "error":
                    msgs = status.get("messages", [])
                    err_text = "Lỗi thực thi trong ComfyUI."
                    for m in msgs:
                        if isinstance(m, list) and len(m) >= 2 and m[0] == "execution_error":
                            d = m[1] if isinstance(m[1], dict) else {}
                            err_text = f"{d.get('node_type', '')}: {d.get('exception_message', err_text)}"
                            break
                    return {"status": "error", "error": err_text}
                audio_files = _extract_audio_items(entry.get("outputs", {}))
                if audio_files or status.get("completed"):
                    return {"status": "done", "audio_files": audio_files}

            q_resp = await client.get(f"{COMFY_URL}/queue")
            q_resp.raise_for_status()
            q = q_resp.json()
            running = [item[1] for item in q.get("queue_running", []) if len(item) > 1]
            pending = [item[1] for item in q.get("queue_pending", []) if len(item) > 1]
            if prompt_id in running:
                return {"status": "running", "queue_position": 0}
            if prompt_id in pending:
                return {"status": "queued", "queue_position": pending.index(prompt_id) + 1}
            return {"status": "pending", "queue_position": 0}
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


@app.post("/api/interrupt")
async def interrupt() -> dict[str, Any]:
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.post(f"{COMFY_URL}/interrupt")
            r.raise_for_status()
        return {"ok": True}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc))


@app.get("/api/audio")
async def proxy_audio(
    filename: str = Query(...),
    subfolder: str = Query(""),
    type: str = Query("output"),
) -> Response:
    params = {"filename": filename, "subfolder": subfolder, "type": type}
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            r = await client.get(f"{COMFY_URL}/view", params=params)
            if r.status_code != 200:
                raise HTTPException(status_code=r.status_code, detail="Không tìm thấy file audio.")
            content_type = r.headers.get("content-type", "audio/mpeg")
            return Response(
                content=r.content,
                media_type=content_type,
                headers={"Content-Disposition": f'inline; filename="{Path(filename).name}"'},
            )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc))


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover" />
<title>HeartMuLa + MuLaCover Studio (ComfyUI)</title>
<style>
  :root {
    --bg: #0f1117;
    --card: #181b25;
    --card2: #202534;
    --border: #2c3347;
    --text: #f3f5f9;
    --muted: #9aa4bf;
    --accent: #a78bfa;
    --accent2: #7c3aed;
    --ok: #34d399;
    --err: #fb7185;
    --warn: #fbbf24;
  }
  * { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
  body {
    margin: 0; padding: 14px 12px 48px;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", Roboto, sans-serif;
    font-size: 15px; line-height: 1.45;
  }
  .wrap { max-width: 680px; margin: 0 auto; }
  header { display: flex; align-items: center; justify-content: space-between; margin-bottom: 12px; gap: 8px; }
  h1 { font-size: 18px; margin: 0; }
  .badge {
    font-size: 12px; padding: 4px 10px; border-radius: 999px;
    background: var(--card2); border: 1px solid var(--border); color: var(--muted); white-space: nowrap;
  }
  .badge.ok { color: var(--ok); border-color: rgba(52,211,153,.4); }
  .badge.err { color: var(--err); border-color: rgba(251,113,133,.4); }
  .tabs {
    display: grid; grid-template-columns: 1fr 1fr; gap: 8px;
    background: var(--card); padding: 6px; border-radius: 14px;
    border: 1px solid var(--border); margin-bottom: 14px;
  }
  .tab {
    border: none; background: transparent; color: var(--muted);
    padding: 11px 8px; border-radius: 10px; font-weight: 600; font-size: 14px; cursor: pointer;
  }
  .tab.active { background: var(--accent2); color: #fff; }
  .card {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 14px; padding: 14px; margin-bottom: 12px;
  }
  label { display: block; font-size: 13px; font-weight: 600; color: var(--muted); margin-bottom: 6px; }
  textarea, input[type="text"], input[type="number"], select {
    width: 100%; background: var(--card2); color: var(--text);
    border: 1px solid var(--border); border-radius: 10px;
    padding: 10px 12px; font-size: 16px; outline: none; font-family: inherit;
  }
  textarea:focus, input:focus, select:focus { border-color: var(--accent); }
  textarea.lyrics { min-height: 150px; resize: vertical; }
  .row { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 10px; }
  .row3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 8px; margin-top: 10px; }
  .field { margin-top: 10px; }
  .hint { font-size: 12px; color: var(--muted); margin-top: 5px; }
  .info-box {
    font-size: 12px; color: var(--ok);
    background: rgba(52,211,153,.08); border: 1px solid rgba(52,211,153,.25);
    border-radius: 10px; padding: 8px 10px; margin-bottom: 10px;
  }
  .warn-box {
    font-size: 12px; color: var(--warn);
    background: rgba(251,191,36,.08); border: 1px solid rgba(251,191,36,.25);
    border-radius: 10px; padding: 8px 10px; margin-bottom: 10px;
  }
  .btn {
    width: 100%; padding: 14px; border: none; border-radius: 12px;
    background: linear-gradient(135deg, var(--accent), var(--accent2));
    color: #fff; font-size: 16px; font-weight: 700; cursor: pointer; margin-top: 10px;
  }
  .btn:disabled { opacity: 0.55; cursor: not-allowed; }
  .btn-sec {
    background: var(--card2); color: var(--text); border: 1px solid var(--border);
    padding: 10px 12px; font-size: 14px; font-weight: 600; border-radius: 10px;
    width: 100%; cursor: pointer; margin-top: 8px;
  }
  .btn-danger {
    background: rgba(251,113,133,.15); color: var(--err);
    border: 1px solid rgba(251,113,133,.35);
    padding: 10px; border-radius: 10px; width: 100%; font-weight: 600;
    margin-top: 8px; cursor: pointer;
  }
  .status {
    margin-top: 10px; padding: 10px 12px; border-radius: 10px;
    background: var(--card2); border: 1px solid var(--border); font-size: 14px;
    display: none; word-break: break-word;
  }
  .status.show { display: block; }
  .status.err { border-color: rgba(251,113,133,.5); color: var(--err); }
  .status.ok { border-color: rgba(52,211,153,.4); color: var(--ok); }
  audio { width: 100%; margin-top: 8px; }
  .dl-link {
    display: inline-block; margin-top: 8px; padding: 8px 14px;
    border-radius: 8px; background: var(--card2); border: 1px solid var(--border);
    color: var(--accent); text-decoration: none; font-size: 14px; font-weight: 600;
  }
  .hidden { display: none !important; }
  .upload-box {
    border: 1.5px dashed var(--border); border-radius: 12px; padding: 12px;
    background: rgba(255,255,255,.02);
  }
  input[type="file"] { width: 100%; color: var(--text); font-size: 14px; }
  .hist-item { border-top: 1px solid var(--border); padding-top: 10px; margin-top: 10px; }
  .hist-meta { font-size: 12px; color: var(--muted); margin-bottom: 4px; }
  details summary { cursor: pointer; font-size: 14px; font-weight: 600; color: var(--muted); padding: 4px 0; list-style: none; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>💜 HeartMuLa ComfyUI Studio</h1>
    <div id="healthBadge" class="badge">Đang kiểm tra…</div>
  </header>

  <div class="tabs">
    <button id="tabT2m" class="tab active" onclick="switchTab('t2m')">✨ Tạo nhạc (T2M)</button>
    <button id="tabCover" class="tab" onclick="switchTab('cover')">🎙️ Cover (MuLaCover)</button>
  </div>

  <!-- T2M PANEL -->
  <div id="t2mPanel" class="card">
    <div class="info-box">
      <strong>HeartMuLa-oss-3B</strong> — giấy phép <strong>Apache-2.0</strong> (dùng thương mại thoải mái).
    </div>
    <div>
      <label for="tagsInput">Tags / Phong cách (ngăn cách bằng dấu phẩy)</label>
      <textarea id="tagsInput" rows="2" placeholder="ballad, vietnamese, piano, soft male vocal, acoustic guitar, warm"></textarea>
    </div>
    <div class="field">
      <label for="modelVersion">Phiên bản model</label>
      <select id="modelVersion">
        <option value="HeartMuLa-oss-3B" selected>HeartMuLa-oss-3B (chuẩn)</option>
        <option value="HeartMuLa-RL-oss-3B-20260123">HeartMuLa-RL-oss-3B-20260123</option>
        <option value="HeartMuLa-oss-3B-happy-new-year">HeartMuLa-oss-3B-happy-new-year</option>
      </select>
    </div>
  </div>

  <!-- COVER PANEL -->
  <div id="coverPanel" class="card hidden">
    <div class="warn-box">
      <strong>MuLaCover</strong> tách giai điệu & hợp âm (YourMT3 + ChordNet) rồi phối lại theo style & lời mới. <em>(Weights & outputs theo <code>MODEL_LICENSE</code> phi thương mại.)</em>
    </div>
    <div class="upload-box">
      <label for="audioFile">Chọn file âm thanh gốc (.mp3, .wav, .flac, .m4a)</label>
      <input id="audioFile" type="file" />
      <label style="display:flex;align-items:center;gap:8px;margin-top:8px;font-weight:500;color:var(--text);">
        <input id="separateVocals" type="checkbox" checked style="width:18px;height:18px;" />
        Tách 2 đường (Demucs: vocal → melody, nhạc nền → chord/drums)
      </label>
      <div class="field">
        <label for="melodyExtractor">Bộ trích Melody từ vocal</label>
        <select id="melodyExtractor">
          <option value="pyin" selected>librosa pYIN — Bắt sát giọng hát (khuyên dùng khi YourMT3 mất nốt)</option>
          <option value="yourmt3">YourMT3 — Mặc định MuLaCover (lọc program==100)</option>
        </select>
      </div>
      <button id="uploadBtn" class="btn-sec" type="button" onclick="uploadRefAudio()">⬆️ Tải lên, tách & xuất MIDI</button>
      <div id="uploadStatus" class="hint">Chưa chọn file gốc.</div>
      <div id="midiLinks" class="hidden" style="margin-top:8px;display:flex;gap:6px;flex-wrap:wrap;"></div>
    </div>
    <div class="row">
      <div>
        <label for="genreInput">Genre (Thể loại)</label>
        <input id="genreInput" type="text" value="Vietnamese ballad" />
      </div>
      <div>
        <label for="moodInput">Mood (Cảm xúc)</label>
        <input id="moodInput" type="text" value="warm, emotional" />
      </div>
    </div>
    <div class="field">
      <label for="instrumentInput">Instrument (Nhạc cụ)</label>
      <input id="instrumentInput" type="text" value="piano, acoustic guitar, soft strings" />
    </div>
    <div class="row3">
      <div>
        <label for="bpmInput">BPM (0=tự đo)</label>
        <input id="bpmInput" type="number" step="1" min="0" max="300" value="0" />
      </div>
      <div>
        <label for="semiInput">Dịch cung</label>
        <input id="semiInput" type="number" min="-12" max="12" value="0" />
      </div>
      <div>
        <label for="octInput">Quãng tám</label>
        <input id="octInput" type="number" min="-2" max="2" value="0" />
      </div>
    </div>
    <div class="field">
      <label for="mulacoverDtype">Độ chính xác (dtype — MuLaCover)</label>
      <select id="mulacoverDtype">
        <option value="bfloat16">bfloat16 — Khớp bản gốc/cloud (chậm hơn trên T4)</option>
        <option value="float16" selected>float16 — Nhanh trên T4/P100 (dễ trôi nhịp bài dài)</option>
        <option value="float32">float32 — Chính xác nhất (tốn VRAM, dễ OOM trên T4)</option>
      </select>
    </div>
    <div class="hint">Mẹo: giọng nam hát quá cao → thử <code>Dịch cung = -12</code>; giọng nữ thấp → <code>+12</code>.</div>
  </div>

  <!-- SHARED INPUTS -->
  <div class="card">
    <div>
      <label for="lyricsInput">Lời bài hát (dùng thẻ [Verse], [Chorus], [Bridge], [Outro])</label>
      <textarea id="lyricsInput" class="lyrics" placeholder="[Verse]&#10;...&#10;&#10;[Chorus]&#10;..."></textarea>
    </div>

    <div class="row">
      <div>
        <label for="durationInput">Thời lượng (giây, 5–300)</label>
        <input id="durationInput" type="number" min="5" max="300" value="60" />
      </div>
      <div>
        <label for="audioFormat">Định dạng xuất</label>
        <select id="audioFormat">
          <option value="mp3" selected>MP3 (V0 - nhẹ cho iPhone)</option>
          <option value="flac">FLAC (Lossless)</option>
          <option value="opus">Opus (128k)</option>
        </select>
      </div>
    </div>

    <div class="row">
      <div>
        <label for="seedInput">Seed (-1 = ngẫu nhiên)</label>
        <input id="seedInput" type="number" value="-1" />
      </div>
      <div>
        <label for="cfgInput">CFG Scale</label>
        <input id="cfgInput" type="number" step="0.1" min="0.1" max="5.0" value="1.5" />
      </div>
    </div>
  </div>

  <div class="card">
    <details>
      <summary>⚙️ Cài đặt nâng cao</summary>
      <div class="row">
        <div>
          <label for="tempInput">Temperature</label>
          <input id="tempInput" type="number" step="0.05" min="0.1" max="2.0" value="1.0" />
        </div>
        <div>
          <label for="topkInput">Top-K (T2M: 50, Cover: 250)</label>
          <input id="topkInput" type="number" min="1" max="8191" value="50" />
        </div>
      </div>
      <div class="field">
        <label for="topicInput">Topic (dành riêng cho Cover, tùy chọn)</label>
        <input id="topicInput" type="text" placeholder="Để trống nếu không cần" />
      </div>
    </details>
  </div>

  <button id="genBtn" class="btn" type="button" onclick="startGenerate()">🚀 Tạo nhạc (T2M)</button>
  <button id="stopBtn" class="btn-danger hidden" type="button" onclick="interruptJob()">⏹ Dừng tác vụ</button>

  <div id="statusBox" class="status"></div>

  <div id="resultCard" class="card hidden">
    <label>Kết quả mới nhất</label>
    <div id="resultContent"></div>
  </div>

  <div id="historyCard" class="card hidden">
    <label>Lịch sử trong phiên</label>
    <div id="historyList"></div>
  </div>
</div>

<script>
let currentTask = 't2m';
let uploadedComfyName = null;
let extractedMidis = { melody: null, chord: null, drums: null };
let pollTimer = null;
let historyItems = [];

async function safeJson(resp) {
  const txt = await resp.text();
  try { return JSON.parse(txt); }
  catch (e) { throw new Error(`Phản hồi không phải JSON (${resp.status}): ${txt.slice(0, 180)}`); }
}

function showStatus(msg, kind = '') {
  const box = document.getElementById('statusBox');
  box.textContent = msg;
  box.className = 'status show' + (kind ? ' ' + kind : '');
}

function switchTab(tab) {
  currentTask = tab;
  document.getElementById('tabT2m').classList.toggle('active', tab === 't2m');
  document.getElementById('tabCover').classList.toggle('active', tab === 'cover');
  document.getElementById('t2mPanel').classList.toggle('hidden', tab !== 't2m');
  document.getElementById('coverPanel').classList.toggle('hidden', tab !== 'cover');
  document.getElementById('genBtn').textContent = tab === 'cover' ? '🎙️ Tạo bản Cover (MuLaCover)' : '🚀 Tạo nhạc (T2M)';
  document.getElementById('topkInput').value = tab === 'cover' ? '250' : '50';
}

let dtypeInitialized = false;
async function checkHealth() {
  const badge = document.getElementById('healthBadge');
  try {
    const r = await fetch('/api/health');
    const d = await safeJson(r);
    if (d.ok) {
      badge.textContent = 'ComfyUI sẵn sàng';
      badge.className = 'badge ok';
      if (!dtypeInitialized && d.default_dtype) {
        document.getElementById('mulacoverDtype').value = d.default_dtype;
        dtypeInitialized = true;
      }
    } else {
      badge.textContent = 'ComfyUI chưa sẵn sàng';
      badge.className = 'badge err';
    }
  } catch (e) {
    badge.textContent = 'Mất kết nối'; badge.className = 'badge err';
  }
}

async function uploadRefAudio() {
  const inp = document.getElementById('audioFile');
  const st = document.getElementById('uploadStatus');
  const btn = document.getElementById('uploadBtn');
  const midiBox = document.getElementById('midiLinks');
  const sep = document.getElementById('separateVocals').checked;
  const bpm = parseFloat(document.getElementById('bpmInput').value || '0');
  const melExt = document.getElementById('melodyExtractor').value;
  if (!inp.files || !inp.files.length) { st.textContent = 'Hãy chọn một file âm thanh trước.'; return; }
  const f = inp.files[0];
  const fd = new FormData();
  fd.append('file', f);
  fd.append('separate_vocals', sep ? 'true' : 'false');
  fd.append('bpm', String(bpm));
  fd.append('melody_extractor', melExt);
  btn.disabled = true;
  midiBox.classList.add('hidden');
  midiBox.innerHTML = '';
  extractedMidis = { melody: null, chord: null, drums: null };
  st.textContent = sep
    ? `Đang gửi "${f.name}" để tách 2 đường (Demucs) & trích MIDI (${melExt})…`
    : `Đang tải "${f.name}" & trích MIDI (${melExt})…`;
  try {
    const r = await fetch('/api/upload', { method: 'POST', body: fd });
    const d = await safeJson(r);
    if (!r.ok || !d.ok) throw new Error(d.detail || d.error || 'Upload thất bại');

    const jobId = d.job_id;
    const started = Date.now();
    const timer = setInterval(async () => {
      const elapsed = Math.floor((Date.now() - started) / 1000);
      try {
        const pr = await fetch(`/api/upload/${encodeURIComponent(jobId)}`);
        const pd = await safeJson(pr);
        if (pd.status === 'done') {
          clearInterval(timer);
          btn.disabled = false;
          uploadedComfyName = pd.comfy_name;
          extractedMidis = {
            melody: pd.melody_midi || null,
            chord: pd.chord_midi || null,
            drums: pd.drum_midi || null,
          };
          const tag = pd.separated ? '🎤 Đã tách 2 đường' : '🎵 File gốc';
          let info = `✅ ${tag} (${pd.melody_extractor || melExt}, ${elapsed}s)`;
          if (pd.duration) {
            info += ` • ~${pd.duration}s`;
            document.getElementById('durationInput').value = Math.min(300, pd.duration);
          }
          if (pd.bpm_detected) {
            info += ` • BPM=${pd.bpm_detected}`;
            if (!bpm) document.getElementById('bpmInput').value = pd.bpm_detected;
          }
          if (pd.melody_notes !== undefined) {
            info += ` • ${pd.melody_notes} nốt melody / ${pd.chord_events} hợp âm / ${pd.drum_events} drums`;
          }
          if (pd.warning) info += ` • ⚠️ ${pd.warning}`;
          st.textContent = info;

          if (pd.midi_urls && pd.midi_urls.melody) {
            midiBox.innerHTML = `
              <a class="dl-link" href="${pd.midi_urls.melody}" download>🎹 Tải melody.mid</a>
              <a class="dl-link" href="${pd.midi_urls.chord}" download>🎼 Tải chord.mid</a>
              <a class="dl-link" href="${pd.midi_urls.drums}" download>🥁 Tải drums.mid</a>
            `;
            midiBox.classList.remove('hidden');
          }
        } else if (pd.status === 'error') {
          clearInterval(timer);
          btn.disabled = false;
          st.textContent = '❌ ' + (pd.error || 'Lỗi xử lý audio');
        } else {
          st.textContent = `⏳ ${pd.step || 'Đang xử lý…'} (${elapsed}s)`;
        }
      } catch (err) {
        st.textContent = `⏳ Đang kiểm tra tiến độ… (${elapsed}s)`;
      }
    }, 2000);
  } catch (e) {
    st.textContent = '❌ ' + e.message;
    btn.disabled = false;
  }
}

async function startGenerate() {
  if (currentTask === 'cover' && !extractedMidis.melody && !uploadedComfyName) {
    showStatus('Hãy tải lên file âm thanh gốc trước khi Cover.', 'err');
    return;
  }
  const payload = {
    task: currentTask,
    lyrics: document.getElementById('lyricsInput').value,
    tags: document.getElementById('tagsInput').value.trim() || 'pop, piano, vocal',
    model_version: document.getElementById('modelVersion').value,
    cover_audio: currentTask === 'cover' ? uploadedComfyName : null,
    melody_midi: currentTask === 'cover' ? extractedMidis.melody : null,
    chord_midi: currentTask === 'cover' ? extractedMidis.chord : null,
    drum_midi: currentTask === 'cover' ? extractedMidis.drums : null,
    topic: document.getElementById('topicInput').value.trim(),
    genre: document.getElementById('genreInput').value.trim(),
    instrument: document.getElementById('instrumentInput').value.trim(),
    mood: document.getElementById('moodInput').value.trim(),
    bpm: parseFloat(document.getElementById('bpmInput').value || '0'),
    semitone_shift: parseInt(document.getElementById('semiInput').value || '0', 10),
    octave_shift: parseInt(document.getElementById('octInput').value || '0', 10),
    mulacover_dtype: document.getElementById('mulacoverDtype').value,
    duration_seconds: parseInt(document.getElementById('durationInput').value || '60', 10),
    audio_format: document.getElementById('audioFormat').value,
    seed: parseInt(document.getElementById('seedInput').value || '-1', 10),
    cfg_scale: parseFloat(document.getElementById('cfgInput').value || '1.5'),
    temperature: parseFloat(document.getElementById('tempInput').value || '1.0'),
    top_k: parseInt(document.getElementById('topkInput').value || (currentTask === 'cover' ? '250' : '50'), 10),
  };

  document.getElementById('genBtn').disabled = true;
  document.getElementById('stopBtn').classList.remove('hidden');
  showStatus('Đang gửi yêu cầu tới ComfyUI…');

  try {
    const r = await fetch('/api/generate', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const d = await safeJson(r);
    if (!r.ok || !d.ok) throw new Error(d.detail || d.error || 'Không gửi được prompt');
    showStatus(`Đã xếp hàng (seed ${d.seed}). Đang xử lý…`);
    pollJob(d.prompt_id, d.seed, payload.task);
  } catch (e) {
    showStatus('❌ ' + e.message, 'err');
    document.getElementById('genBtn').disabled = false;
    document.getElementById('stopBtn').classList.add('hidden');
  }
}

function pollJob(promptId, seed, task) {
  if (pollTimer) clearInterval(pollTimer);
  const started = Date.now();
  pollTimer = setInterval(async () => {
    const elapsed = Math.floor((Date.now() - started) / 1000);
    try {
      const r = await fetch(`/api/job/${encodeURIComponent(promptId)}`);
      const d = await safeJson(r);
      if (d.status === 'done') {
        clearInterval(pollTimer); pollTimer = null;
        document.getElementById('genBtn').disabled = false;
        document.getElementById('stopBtn').classList.add('hidden');
        showStatus(`✅ Hoàn tất sau ${elapsed}s! (seed ${seed})`, 'ok');
        renderResult(d.audio_files || [], seed, task);
      } else if (d.status === 'error') {
        clearInterval(pollTimer); pollTimer = null;
        document.getElementById('genBtn').disabled = false;
        document.getElementById('stopBtn').classList.add('hidden');
        showStatus('❌ Lỗi: ' + (d.error || 'Không rõ'), 'err');
      } else if (d.status === 'queued') {
        showStatus(`⏳ Đang chờ hàng đợi (#${d.queue_position})… ${elapsed}s`);
      } else {
        showStatus(`⏳ Đang tạo nhạc (${task.toUpperCase()})… ${elapsed}s`);
      }
    } catch (e) {
      showStatus(`⏳ Đang kiểm tra lại… (${elapsed}s)`);
    }
  }, 2000);
}

function renderResult(files, seed, task) {
  const card = document.getElementById('resultCard');
  const box = document.getElementById('resultContent');
  box.innerHTML = '';
  if (!files.length) { box.textContent = 'Hoàn tất nhưng không tìm thấy file audio đầu ra.'; card.classList.remove('hidden'); return; }
  for (const f of files) {
    const div = document.createElement('div');
    div.innerHTML = `
      <div class="hist-meta">${task.toUpperCase()} • seed ${seed} • ${f.filename}</div>
      <audio controls playsinline src="${f.url}"></audio>
      <a class="dl-link" href="${f.url}" download="${f.filename}">⬇️ Tải về</a>
    `;
    box.appendChild(div);
    historyItems.unshift({ url: f.url, filename: f.filename, seed, task });
  }
  card.classList.remove('hidden');
  renderHistory();
}

function renderHistory() {
  const card = document.getElementById('historyCard');
  const list = document.getElementById('historyList');
  if (historyItems.length <= 1) { card.classList.add('hidden'); return; }
  card.classList.remove('hidden');
  list.innerHTML = historyItems.slice(1, 10).map(item => `
    <div class="hist-item">
      <div class="hist-meta">${item.task.toUpperCase()} • seed ${item.seed} • ${item.filename}</div>
      <audio controls playsinline src="${item.url}"></audio>
      <a class="dl-link" href="${item.url}" download="${item.filename}">⬇️ Tải ${item.filename}</a>
    </div>
  `).join('');
}

async function interruptJob() {
  try { await fetch('/api/interrupt', { method: 'POST' }); showStatus('Đã gửi lệnh dừng tới ComfyUI.'); }
  catch (e) { showStatus('Không dừng được: ' + e.message, 'err'); }
}

checkHealth();
setInterval(checkHealth, 15000);
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    return HTML_PAGE


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("WEBUI_HOST", "127.0.0.1")
    port = int(os.environ.get("WEBUI_PORT", "8000"))
    uvicorn.run(app, host=host, port=port, log_level="info")

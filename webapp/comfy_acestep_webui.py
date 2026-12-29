#!/usr/bin/env python3
"""Lightweight, iPhone-friendly FastAPI Web UI backed by a local ComfyUI server.

Supports both:
- Text-to-Music (EmptyAceStep1.5LatentAudio)
- Audio-to-Audio Cover (LoadAudio -> VAEEncodeAudio -> KSampler denoise)
with optional auto BPM / Keyscale / Duration detection via librosa.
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
DEFAULT_DIT = os.environ.get("ACESTEP_DIT", "acestep_v1.5_xl_turbo_bf16.safetensors")
DEFAULT_CLIP1 = os.environ.get("ACESTEP_CLIP1", "qwen_0.6b_ace15.safetensors")
DEFAULT_CLIP2 = os.environ.get("ACESTEP_CLIP2", "qwen_0.6b_ace15.safetensors")
DEFAULT_VAE = os.environ.get("ACESTEP_VAE", "ace_1.5_vae.safetensors")

KEYSCALE_OPTIONS = [
    f"{root} {quality}"
    for quality in ("major", "minor")
    for root in (
        "C", "C#", "Db", "D", "D#", "Eb", "E", "F", "F#", "Gb",
        "G", "G#", "Ab", "A", "A#", "Bb", "B",
    )
]
LANG_OPTIONS = ["vi", "en", "zh", "yue", "ja", "ko", "es", "fr", "de", "pt", "ru", "th", "id", "unknown"]

app = FastAPI(title="ACE-Step 1.5 Mobile Web UI")


class GenerateRequest(BaseModel):
    mode: str = Field(default="generate")  # "generate" or "cover"
    cover_audio: str | None = Field(default=None)
    tags: str = Field(..., min_length=1, max_length=4000)
    lyrics: str = Field(default="", max_length=8000)
    duration: float = Field(default=60.0, ge=5.0, le=600.0)
    bpm: int = Field(default=120, ge=10, le=300)
    keyscale: str = Field(default="C major")
    timesignature: str = Field(default="4")
    language: str = Field(default="vi")
    seed: int = Field(default=-1)
    steps: int = Field(default=8, ge=1, le=100)
    cfg: float = Field(default=1.0, ge=0.0, le=20.0)
    shift: float = Field(default=3.0, ge=0.0, le=20.0)
    denoise: float = Field(default=1.0, ge=0.05, le=1.0)
    generate_audio_codes: bool = Field(default=True)
    audio_format: str = Field(default="mp3")
    dit_model: str = Field(default=DEFAULT_DIT)
    clip_name1: str = Field(default=DEFAULT_CLIP1)
    clip_name2: str = Field(default=DEFAULT_CLIP2)
    vae_name: str = Field(default=DEFAULT_VAE)


def detect_audio_metadata(file_bytes: bytes, suffix: str) -> dict[str, Any]:
    """Best-effort detection of duration, BPM, and keyscale using librosa."""
    meta: dict[str, Any] = {}
    tmp_path: Path | None = None
    try:
        import librosa
        import numpy as np

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
            tf.write(file_bytes)
            tmp_path = Path(tf.name)

        dur = float(librosa.get_duration(path=str(tmp_path)))
        if dur > 0 and np.isfinite(dur):
            meta["duration"] = min(600, max(5, int(round(dur))))

        y, sr = librosa.load(str(tmp_path), sr=22050, mono=True, duration=180.0)
        tempo_arr, _ = librosa.beat.beat_track(y=y, sr=sr)
        bpm = int(round(float(np.atleast_1d(tempo_arr)[0])))
        if bpm > 0:
            meta["bpm"] = max(50, min(bpm, 220))

        chroma = librosa.feature.chroma_cqt(y=y, sr=sr).mean(axis=1)
        maj_p = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
        min_p = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
        names = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
        best_score, best_key = -1.0, ""
        for i in range(12):
            sm = float(np.corrcoef(chroma, np.roll(maj_p, i))[0, 1])
            if sm > best_score:
                best_score, best_key = sm, f"{names[i]} major"
            sn = float(np.corrcoef(chroma, np.roll(min_p, i))[0, 1])
            if sn > best_score:
                best_score, best_key = sn, f"{names[i]} minor"
        if best_key:
            meta["keyscale"] = best_key
    except Exception as exc:
        meta["detect_error"] = str(exc)
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return meta


def _free_comfy_vram() -> None:
    """Ask ComfyUI to release GPU memory before running Demucs on CUDA."""
    try:
        with httpx.Client(timeout=10.0) as client:
            client.post(f"{COMFY_URL}/free", json={"unload_models": True, "free_memory": True})
    except Exception:
        pass


def separate_no_vocals(file_bytes: bytes, safe_name: str, status_cb=None) -> tuple[bytes, str]:
    """Separate audio with Demucs (two-stems=vocals).

    Unloads ComfyUI models first via /free and runs on CUDA for fast separation
    (~10-20s on T4 vs 5-15 min on Colab CPU). Falls back to CPU if CUDA fails.
    """
    tmp_root = Path(tempfile.mkdtemp(prefix="demucs_webui_"))
    try:
        src_path = tmp_root / safe_name
        src_path.write_bytes(file_bytes)
        out_dir = tmp_root / "out"

        _free_comfy_vram()

        last_err: Exception | None = None
        for device in ("cuda", "cpu"):
            if status_cb is not None:
                label = "GPU (CUDA)" if device == "cuda" else "CPU (dự phòng)"
                status_cb(f"Đang tách bỏ giọng gốc bằng Demucs ({label})…")
            shutil.rmtree(out_dir, ignore_errors=True)
            cmd = [
                sys.executable,
                "-m",
                "demucs.separate",
                "-n",
                "htdemucs",
                "--two-stems=vocals",
                "--device",
                device,
                "-o",
                str(out_dir),
                str(src_path),
            ]
            try:
                subprocess.run(cmd, check=True)
                candidates = list((out_dir / "htdemucs").rglob("no_vocals.wav"))
                if not candidates:
                    raise RuntimeError("Demucs không tạo được file no_vocals.wav.")
                stem_safe = Path(safe_name).stem.replace(" ", "_")[:60]
                return candidates[0].read_bytes(), f"novocals_{stem_safe}.wav"
            except Exception as exc:
                last_err = exc
                continue
        raise RuntimeError(f"Demucs thất bại: {last_err}")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def build_acestep_workflow(req: GenerateRequest, seed: int) -> dict[str, Any]:
    """Build ComfyUI API prompt graph for Text-to-Music or Audio Cover."""
    is_cover = req.mode == "cover" and bool(req.cover_audio)
    gen_codes = False if is_cover else req.generate_audio_codes
    denoise = req.denoise if is_cover else 1.0
    prefix = "audio/ACE_Step1.5_cover" if is_cover else "audio/ACE_Step1.5_webui"
    if req.audio_format == "flac":
        save_node: dict[str, Any] = {
            "class_type": "SaveAudio",
            "inputs": {
                "audio": ["18", 0],
                "filename_prefix": prefix,
            },
        }
    elif req.audio_format == "opus":
        save_node = {
            "class_type": "SaveAudioOpus",
            "inputs": {
                "audio": ["18", 0],
                "filename_prefix": prefix,
                "quality": "128k",
            },
        }
    else:
        save_node = {
            "class_type": "SaveAudioMP3",
            "inputs": {
                "audio": ["18", 0],
                "filename_prefix": prefix,
                "quality": "V0",
            },
        }

    workflow: dict[str, Any] = {
        "104": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": req.dit_model,
                "weight_dtype": "default",
            },
        },
        "78": {
            "class_type": "ModelSamplingAuraFlow",
            "inputs": {
                "model": ["104", 0],
                "shift": req.shift,
            },
        },
        "105": {
            "class_type": "DualCLIPLoader",
            "inputs": {
                "clip_name1": req.clip_name1,
                "clip_name2": req.clip_name2,
                "type": "ace",
                "device": "default",
            },
        },
        "106": {
            "class_type": "VAELoader",
            "inputs": {
                "vae_name": req.vae_name,
            },
        },
        "94": {
            "class_type": "TextEncodeAceStepAudio1.5",
            "inputs": {
                "clip": ["105", 0],
                "tags": req.tags.strip(),
                "lyrics": req.lyrics.strip(),
                "seed": seed,
                "bpm": req.bpm,
                "duration": float(req.duration),
                "timesignature": req.timesignature,
                "language": req.language,
                "keyscale": req.keyscale,
                "generate_audio_codes": gen_codes,
                "cfg_scale": 2.0,
                "temperature": 0.85,
                "top_p": 0.9,
                "top_k": 0,
                "min_p": 0.0,
            },
        },
        "47": {
            "class_type": "ConditioningZeroOut",
            "inputs": {
                "conditioning": ["94", 0],
            },
        },
        "3": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["78", 0],
                "seed": seed,
                "steps": req.steps,
                "cfg": req.cfg,
                "sampler_name": "euler",
                "scheduler": "simple",
                "positive": ["94", 0],
                "negative": ["47", 0],
                "latent_image": ["201", 0] if is_cover else ["98", 0],
                "denoise": denoise,
            },
        },
        "18": {
            "class_type": "VAEDecodeAudio",
            "inputs": {
                "samples": ["3", 0],
                "vae": ["106", 0],
            },
        },
        "111": save_node,
    }

    if is_cover:
        workflow["200"] = {
            "class_type": "LoadAudio",
            "inputs": {"audio": req.cover_audio},
        }
        workflow["201"] = {
            "class_type": "VAEEncodeAudio",
            "inputs": {"audio": ["200", 0], "vae": ["106", 0]},
        }
    else:
        workflow["98"] = {
            "class_type": "EmptyAceStep1.5LatentAudio",
            "inputs": {
                "seconds": float(req.duration),
                "batch_size": 1,
            },
        }

    return workflow


@app.get("/api/health")
async def health() -> dict[str, Any]:
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            stats = await client.get(f"{COMFY_URL}/system_stats")
            stats.raise_for_status()
            q = await client.get(f"{COMFY_URL}/queue")
            qdata = q.json() if q.status_code == 200 else {}
        return {
            "comfyui": "online",
            "running": len(qdata.get("queue_running", [])),
            "pending": len(qdata.get("queue_pending", [])),
        }
    except Exception as exc:
        return {"comfyui": "offline", "error": str(exc)}


def _process_upload_job(
    upload_id: str,
    content: bytes,
    safe_name: str,
    suffix: str,
    content_type: str,
    separate_vocals: bool,
) -> None:
    separated = False
    try:
        if separate_vocals:
            def _update_status(msg: str) -> None:
                UPLOAD_JOBS[upload_id] = {"status": "processing", "message": msg}

            _update_status("Đang giải phóng VRAM & tách giọng gốc bằng Demucs (GPU)…")
            content, safe_name = separate_no_vocals(content, safe_name, status_cb=_update_status)
            suffix = ".wav"
            content_type = "audio/wav"
            separated = True

        UPLOAD_JOBS[upload_id] = {
            "status": "processing",
            "message": "Đang gửi file lên ComfyUI & phân tích BPM/Key…",
        }
        with httpx.Client(timeout=120.0) as client:
            resp = client.post(
                f"{COMFY_URL}/upload/image",
                files={"image": (safe_name, content, content_type)},
                data={"overwrite": "true", "type": "input"},
            )
            if resp.status_code >= 400:
                raise RuntimeError(f"ComfyUI trả lỗi {resp.status_code}: {resp.text[:200]}")
            data = resp.json()

        meta = detect_audio_metadata(content, suffix)
        UPLOAD_JOBS[upload_id] = {
            "status": "done",
            "name": data.get("name", safe_name),
            "subfolder": data.get("subfolder", ""),
            "separated": separated,
            **meta,
        }
    except Exception as exc:
        UPLOAD_JOBS[upload_id] = {
            "status": "error",
            "detail": str(exc),
        }


@app.post("/api/upload")
async def upload_audio(
    file: UploadFile = File(...),
    separate_vocals: bool = Form(default=False),
) -> dict[str, Any]:
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="File rỗng.")
    safe_name = Path(file.filename or "audio.mp3").name
    suffix = Path(safe_name).suffix or ".mp3"
    content_type = file.content_type or "audio/mpeg"

    upload_id = uuid.uuid4().hex
    UPLOAD_JOBS[upload_id] = {
        "status": "processing",
        "message": "Đã nhận file, đang khởi chạy xử lý…",
    }
    thread = threading.Thread(
        target=_process_upload_job,
        args=(upload_id, content, safe_name, suffix, content_type, separate_vocals),
        daemon=True,
    )
    thread.start()
    return {"upload_id": upload_id, "status": "processing"}


@app.get("/api/upload_status/{upload_id}")
async def upload_status(upload_id: str) -> dict[str, Any]:
    job = UPLOAD_JOBS.get(upload_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy tiến trình upload.")
    return job


@app.post("/api/generate")
async def generate(req: GenerateRequest) -> dict[str, Any]:
    if req.mode == "cover" and not req.cover_audio:
        raise HTTPException(status_code=400, detail="Hãy tải lên file âm thanh gốc để cover.")
    seed = req.seed if req.seed >= 0 else random.randint(0, 2**32 - 1)
    workflow = build_acestep_workflow(req, seed)
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(f"{COMFY_URL}/prompt", json={"prompt": workflow})
            if resp.status_code >= 400:
                raise HTTPException(status_code=resp.status_code, detail=resp.text)
            data = resp.json()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Không kết nối được ComfyUI: {exc}") from exc

    return {
        "prompt_id": data.get("prompt_id"),
        "seed": seed,
        "number": data.get("number"),
        "mode": req.mode,
    }


@app.get("/api/job/{prompt_id}")
async def job_status(prompt_id: str) -> dict[str, Any]:
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            hist_resp = await client.get(f"{COMFY_URL}/history/{prompt_id}")
            if hist_resp.status_code == 200:
                hist = hist_resp.json()
                if prompt_id in hist:
                    entry = hist[prompt_id]
                    status_info = entry.get("status", {})
                    if status_info.get("status_str") == "error":
                        return {
                            "status": "error",
                            "detail": str(status_info.get("messages", "ComfyUI reported an error")),
                        }
                    audios: list[dict[str, str]] = []
                    for node_out in entry.get("outputs", {}).values():
                        for item in node_out.get("audio", []):
                            params = urllib.parse.urlencode(
                                {
                                    "filename": item.get("filename", ""),
                                    "subfolder": item.get("subfolder", ""),
                                    "type": item.get("type", "output"),
                                }
                            )
                            audios.append(
                                {
                                    "filename": item.get("filename", "audio"),
                                    "url": f"/api/audio?{params}",
                                }
                            )
                    if audios:
                        return {"status": "done", "audios": audios}

            q_resp = await client.get(f"{COMFY_URL}/queue")
            qdata = q_resp.json() if q_resp.status_code == 200 else {}
            running_ids = [item[1] for item in qdata.get("queue_running", []) if len(item) > 1]
            pending_ids = [item[1] for item in qdata.get("queue_pending", []) if len(item) > 1]
            if prompt_id in running_ids:
                return {"status": "running"}
            if prompt_id in pending_ids:
                return {"status": "queued", "position": pending_ids.index(prompt_id) + 1}
    except Exception as exc:
        return {"status": "error", "detail": str(exc)}

    return {"status": "running"}


@app.get("/api/audio")
async def proxy_audio(
    filename: str = Query(...),
    subfolder: str = Query(default=""),
    type: str = Query(default="output"),
) -> Response:
    params = {"filename": filename, "subfolder": subfolder, "type": type}
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.get(f"{COMFY_URL}/view", params=params)
            resp.raise_for_status()
            content_type = resp.headers.get("content-type", "audio/mpeg")
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Không tải được file audio: {exc}") from exc

    safe_name = Path(filename).name
    return Response(
        content=resp.content,
        media_type=content_type,
        headers={"Content-Disposition": f'inline; filename="{safe_name}"'},
    )


def _render_options(values: list[str], selected: str) -> str:
    return "\n".join(
        f'<option value="{v}"{" selected" if v == selected else ""}>{v}</option>'
        for v in values
    )


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    key_opts = _render_options(KEYSCALE_OPTIONS, "C major")
    lang_opts = _render_options(LANG_OPTIONS, "vi")
    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover" />
<meta name="apple-mobile-web-app-capable" content="yes" />
<title>ACE-Step 1.5 Mobile UI</title>
<style>
  :root {{
    color-scheme: dark;
    --bg: #0d1117;
    --card: #161b22;
    --border: #30363d;
    --text: #e6edf3;
    --muted: #8b949e;
    --accent: #3b82f6;
    --accent-hover: #2563eb;
    --ok: #22c55e;
    --err: #ef4444;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 16px 14px 48px;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 16px;
    line-height: 1.45;
  }}
  .wrap {{ max-width: 640px; margin: 0 auto; }}
  header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    margin-bottom: 14px;
  }}
  h1 {{ font-size: 19px; margin: 0; }}
  .badge {{
    font-size: 12px;
    padding: 4px 10px;
    border-radius: 999px;
    background: var(--card);
    border: 1px solid var(--border);
    color: var(--muted);
    white-space: nowrap;
  }}
  .badge.ok {{ color: var(--ok); border-color: rgba(34,197,94,.4); }}
  .badge.err {{ color: var(--err); border-color: rgba(239,68,68,.4); }}
  .tabs {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 6px;
    padding: 5px;
    background: #0b0f14;
    border: 1px solid var(--border);
    border-radius: 12px;
    margin-bottom: 14px;
  }}
  .tab {{
    padding: 10px;
    border: 0;
    border-radius: 9px;
    background: transparent;
    color: var(--muted);
    font-size: 15px;
    font-weight: 700;
    cursor: pointer;
    -webkit-tap-highlight-color: transparent;
  }}
  .tab.active {{
    background: var(--accent);
    color: #fff;
  }}
  .card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 14px;
    margin-bottom: 14px;
  }}
  .cover-box {{
    display: none;
    background: #0b0f14;
    border: 1px dashed var(--border);
    border-radius: 12px;
    padding: 12px;
    margin-bottom: 12px;
  }}
  .cover-box.show {{ display: block; }}
  label {{
    display: block;
    font-size: 13px;
    font-weight: 600;
    color: var(--muted);
    margin-bottom: 6px;
  }}
  textarea, input, select {{
    width: 100%;
    padding: 10px 12px;
    border-radius: 10px;
    border: 1px solid var(--border);
    background: #0b0f14;
    color: var(--text);
    font-size: 16px;
    font-family: inherit;
    margin-bottom: 12px;
  }}
  input[type="file"] {{
    padding: 8px;
    font-size: 14px;
    margin-bottom: 8px;
  }}
  input[type="range"] {{
    padding: 0;
    margin-bottom: 6px;
  }}
  textarea {{ min-height: 82px; resize: vertical; }}
  textarea.lyrics {{ min-height: 130px; }}
  .grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
  }}
  .hint {{ font-size: 12px; color: var(--muted); margin-bottom: 8px; }}
  .hint.ok {{ color: var(--ok); }}
  .btn {{
    width: 100%;
    padding: 14px;
    border: 0;
    border-radius: 12px;
    background: var(--accent);
    color: #fff;
    font-size: 16px;
    font-weight: 700;
    cursor: pointer;
    -webkit-tap-highlight-color: transparent;
  }}
  .btn:disabled {{ opacity: 0.55; cursor: not-allowed; }}
  .btn:active {{ background: var(--accent-hover); }}
  details {{ margin-top: 4px; margin-bottom: 12px; }}
  summary {{
    font-size: 13px;
    color: var(--muted);
    cursor: pointer;
    padding: 6px 0;
  }}
  .status {{
    font-size: 14px;
    margin-top: 10px;
    color: var(--muted);
    word-break: break-word;
  }}
  .status.err {{ color: var(--err); }}
  .status.ok {{ color: var(--ok); }}
  audio {{ width: 100%; margin-top: 8px; }}
  .dl {{
    display: inline-block;
    margin-top: 8px;
    color: #60a5fa;
    text-decoration: none;
    font-size: 14px;
    font-weight: 600;
  }}
  .hist-item {{
    padding: 10px 0;
    border-top: 1px solid var(--border);
  }}
  .hist-item:first-child {{ border-top: 0; padding-top: 0; }}
  .hist-title {{ font-size: 13px; color: var(--muted); margin-bottom: 4px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>ACE-Step 1.5 Mobile</h1>
    <div id="health" class="badge">Đang kiểm tra…</div>
  </header>

  <div class="card">
    <div class="tabs">
      <button id="tab-gen" class="tab active" type="button">Tạo nhạc</button>
      <button id="tab-cover" class="tab" type="button">Cover từ Audio</button>
    </div>

    <div id="cover-box" class="cover-box">
      <label style="display:flex;align-items:center;gap:8px;font-weight:600;color:var(--text);margin-bottom:4px;">
        <input id="sep-vocals" type="checkbox" checked style="width:auto;margin:0;" />
        Tự tách bỏ giọng gốc (Demucs) trước khi Cover
      </label>
      <div class="hint">Hết hẳn lỗi lúc lời gốc lúc lời mới · Tự giải phóng VRAM & chạy trên GPU (~10–30s trên T4)</div>

      <label for="audio-file">Chọn bài hát gốc (.mp3, .wav, .flac, .m4a)</label>
      <input id="audio-file" type="file" />
      <div id="upload-status" class="hint">Chưa tải file nào lên.</div>

      <label for="denoise">Mức độ biến đổi (Denoise): <span id="denoise-val">0.60</span></label>
      <input id="denoise" type="range" min="0.10" max="1.00" step="0.05" value="0.60" />
      <div class="hint" style="margin-bottom:0;">Khuyến nghị 0.55–0.68 khi đã tách nhạc nền</div>
    </div>

    <label for="tags">Mô tả bài hát (Tags / Style)</label>
    <textarea id="tags" placeholder="warm indie pop, acoustic guitar, soft male vocal, 95 BPM">warm acoustic ballad, soft guitar, gentle piano, emotional vocal</textarea>

    <label for="lyrics">Lời bài hát (để trống = không lời)</label>
    <textarea id="lyrics" class="lyrics" placeholder="[Verse]&#10;...&#10;[Chorus]&#10;..."></textarea>

    <div class="grid">
      <div>
        <label for="duration">Thời lượng (giây)</label>
        <input id="duration" type="number" min="5" max="600" value="60" />
      </div>
      <div>
        <label for="bpm">BPM</label>
        <input id="bpm" type="number" min="10" max="300" value="95" />
      </div>
      <div>
        <label for="keyscale">Keyscale</label>
        <select id="keyscale">{key_opts}</select>
      </div>
      <div>
        <label for="timesignature">Nhịp</label>
        <select id="timesignature">
          <option value="4" selected>4/4</option>
          <option value="3">3/4</option>
          <option value="6">6/8</option>
          <option value="2">2/4</option>
        </select>
      </div>
      <div>
        <label for="language">Ngôn ngữ</label>
        <select id="language">{lang_opts}</select>
      </div>
      <div>
        <label for="audio_format">Định dạng</label>
        <select id="audio_format">
          <option value="mp3" selected>MP3</option>
          <option value="flac">FLAC</option>
          <option value="opus">OPUS</option>
        </select>
      </div>
      <div>
        <label for="steps">Steps (Turbo: 8)</label>
        <input id="steps" type="number" min="1" max="100" value="8" />
      </div>
      <div>
        <label for="seed">Seed (-1 = ngẫu nhiên)</label>
        <input id="seed" type="number" value="-1" />
      </div>
    </div>

    <details>
      <summary>Cài đặt nâng cao (Models / CFG / LM)</summary>
      <div class="grid" style="margin-top:8px;">
        <div>
          <label for="cfg">CFG (Turbo: 1.0)</label>
          <input id="cfg" type="number" step="0.1" value="1.0" />
        </div>
        <div>
          <label for="shift">Shift</label>
          <input id="shift" type="number" step="0.1" value="3.0" />
        </div>
      </div>
      <label for="dit_model">Diffusion Model</label>
      <input id="dit_model" value="{DEFAULT_DIT}" />
      <div class="grid">
        <div>
          <label for="clip_name1">CLIP / Text Enc 1</label>
          <input id="clip_name1" value="{DEFAULT_CLIP1}" />
        </div>
        <div>
          <label for="clip_name2">CLIP / Text Enc 2</label>
          <input id="clip_name2" value="{DEFAULT_CLIP2}" />
        </div>
      </div>
      <label for="vae_name">VAE</label>
      <input id="vae_name" value="{DEFAULT_VAE}" />
      <label style="display:flex;align-items:center;gap:8px;font-weight:500;">
        <input id="gen_codes" type="checkbox" checked style="width:auto;margin:0;" />
        Bật generate_audio_codes (tự tắt khi Cover)
      </label>
    </details>

    <button id="go" class="btn">Tạo nhạc</button>
    <div id="status" class="status">Sẵn sàng.</div>
  </div>

  <div id="results" class="card" style="display:none;">
    <label>Kết quả đã tạo</label>
    <div id="history"></div>
  </div>
</div>

<script>
const $ = (id) => document.getElementById(id);
let mode = 'generate';
let uploadedAudioName = null;
let polling = null;

function setMode(next) {{
  mode = next;
  $('tab-gen').classList.toggle('active', mode === 'generate');
  $('tab-cover').classList.toggle('active', mode === 'cover');
  $('cover-box').classList.toggle('show', mode === 'cover');
  $('go').textContent = mode === 'cover' ? 'Tạo bản Cover' : 'Tạo nhạc';
  $('gen_codes').checked = mode === 'generate';
  $('gen_codes').disabled = mode === 'cover';
}}

$('tab-gen').addEventListener('click', () => setMode('generate'));
$('tab-cover').addEventListener('click', () => setMode('cover'));
$('denoise').addEventListener('input', () => {{
  $('denoise-val').textContent = Number($('denoise').value).toFixed(2);
}});

let uploadPolling = null;

async function safeJson(resp) {{
  const text = await resp.text();
  try {{
    return JSON.parse(text);
  }} catch {{
    throw new Error(`HTTP ${{resp.status}}: ${{text.slice(0, 120).replace(/<[^>]+>/g, ' ').trim()}}`);
  }}
}}

$('audio-file').addEventListener('change', async (e) => {{
  const file = e.target.files && e.target.files[0];
  if (!file) return;
  if (uploadPolling) {{
    clearInterval(uploadPolling);
    uploadPolling = null;
  }}
  const doSep = $('sep-vocals').checked;
  const st = $('upload-status');
  st.style.color = '';
  st.textContent = `Đang tải "${{file.name}}" lên server…`;
  st.className = 'hint';
  uploadedAudioName = null;
  const fd = new FormData();
  fd.append('file', file);
  fd.append('separate_vocals', doSep ? 'true' : 'false');
  try {{
    const r = await fetch('/api/upload', {{ method: 'POST', body: fd }});
    const d = await safeJson(r);
    if (!r.ok) throw new Error(d.detail || 'Upload thất bại');

    const startedAt = Date.now();
    const checkUpload = async () => {{
      try {{
        const sr = await fetch(`/api/upload_status/${{encodeURIComponent(d.upload_id)}}`);
        const sd = await safeJson(sr);
        const secs = Math.round((Date.now() - startedAt) / 1000);
        if (sd.status === 'done') {{
          clearInterval(uploadPolling);
          uploadPolling = null;
          uploadedAudioName = sd.name;
          let info = sd.separated ? `Đã tách nhạc nền: ${{sd.name}}` : `Đã tải: ${{sd.name}}`;
          if (sd.duration) {{
            $('duration').value = sd.duration;
            info += ` · ${{sd.duration}}s`;
          }}
          if (sd.bpm) {{
            $('bpm').value = sd.bpm;
            info += ` · ${{sd.bpm}} BPM`;
          }}
          if (sd.keyscale) {{
            $('keyscale').value = sd.keyscale;
            info += ` · ${{sd.keyscale}}`;
          }}
          st.textContent = `${{info}} (${{secs}}s)`;
          st.className = 'hint ok';
        }} else if (sd.status === 'error') {{
          clearInterval(uploadPolling);
          uploadPolling = null;
          st.textContent = `Lỗi: ${{sd.detail || 'Không rõ'}}`;
          st.className = 'hint';
          st.style.color = 'var(--err)';
        }} else {{
          st.textContent = `${{sd.message || 'Đang xử lý…'}} (${{secs}}s)`;
          st.className = 'hint';
        }}
      }} catch (pollErr) {{
        const secs = Math.round((Date.now() - startedAt) / 1000);
        st.textContent = `Đang chờ kết nối lại… (${{secs}}s)`;
      }}
    }};
    uploadPolling = setInterval(checkUpload, 2000);
    checkUpload();
  }} catch (err) {{
    st.textContent = `Lỗi upload: ${{err.message}}`;
    st.className = 'hint';
    st.style.color = 'var(--err)';
  }}
}});

async function checkHealth() {{
  try {{
    const r = await fetch('/api/health');
    const d = await r.json();
    const el = $('health');
    if (d.comfyui === 'online') {{
      el.textContent = `ComfyUI Online · Q:${{d.running + d.pending}}`;
      el.className = 'badge ok';
    }} else {{
      el.textContent = 'ComfyUI Offline';
      el.className = 'badge err';
    }}
  }} catch {{
    $('health').textContent = 'Mất kết nối';
    $('health').className = 'badge err';
  }}
}}

function addResult(title, audios) {{
  $('results').style.display = 'block';
  const box = $('history');
  for (const a of audios) {{
    const div = document.createElement('div');
    div.className = 'hist-item';
    div.innerHTML = `<div class="hist-title"></div><audio controls preload="metadata" src="${{a.url}}"></audio><a class="dl" download="${{a.filename}}" href="${{a.url}}">Tải ${{a.filename}}</a>`;
    div.querySelector('.hist-title').textContent = title;
    box.prepend(div);
  }}
}}

async function pollJob(promptId, title, startedAt) {{
  try {{
    const r = await fetch(`/api/job/${{encodeURIComponent(promptId)}}`);
    const d = await r.json();
    const secs = Math.round((Date.now() - startedAt) / 1000);
    if (d.status === 'done') {{
      clearInterval(polling);
      polling = null;
      $('go').disabled = false;
      $('status').textContent = `Hoàn tất sau ${{secs}}s!`;
      $('status').className = 'status ok';
      addResult(`${{title}} (${{secs}}s)`, d.audios || []);
    }} else if (d.status === 'error') {{
      clearInterval(polling);
      polling = null;
      $('go').disabled = false;
      $('status').textContent = `Lỗi: ${{d.detail || 'Không rõ'}}`;
      $('status').className = 'status err';
    }} else if (d.status === 'queued') {{
      $('status').textContent = `Đang xếp hàng (#${{d.position || 1}})… ${{secs}}s`;
      $('status').className = 'status';
    }} else {{
      $('status').textContent = `Đang xử lý trên GPU… ${{secs}}s`;
      $('status').className = 'status';
    }}
  }} catch (e) {{
    $('status').textContent = 'Đang thử kết nối lại…';
  }}
}}

$('go').addEventListener('click', async () => {{
  if (mode === 'cover' && !uploadedAudioName) {{
    $('status').textContent = 'Hãy chọn file âm thanh gốc ở mục Cover trước.';
    $('status').className = 'status err';
    return;
  }}
  const payload = {{
    mode,
    cover_audio: mode === 'cover' ? uploadedAudioName : null,
    denoise: mode === 'cover' ? Number($('denoise').value) : 1.0,
    tags: $('tags').value.trim(),
    lyrics: $('lyrics').value,
    duration: Number($('duration').value) || 60,
    bpm: Number($('bpm').value) || 120,
    keyscale: $('keyscale').value,
    timesignature: $('timesignature').value,
    language: $('language').value,
    audio_format: $('audio_format').value,
    steps: Number($('steps').value) || 8,
    seed: Number($('seed').value),
    cfg: Number($('cfg').value),
    shift: Number($('shift').value) || 3.0,
    generate_audio_codes: mode === 'cover' ? false : $('gen_codes').checked,
    dit_model: $('dit_model').value.trim(),
    clip_name1: $('clip_name1').value.trim(),
    clip_name2: $('clip_name2').value.trim(),
    vae_name: $('vae_name').value.trim(),
  }};
  if (!payload.tags) {{
    $('status').textContent = 'Hãy nhập mô tả bài hát.';
    $('status').className = 'status err';
    return;
  }}
  $('go').disabled = true;
  $('status').textContent = 'Đang gửi yêu cầu tới ComfyUI…';
  $('status').className = 'status';
  try {{
    const r = await fetch('/api/generate', {{
      method: 'POST',
      headers: {{'Content-Type': 'application/json'}},
      body: JSON.stringify(payload),
    }});
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || 'Gửi yêu cầu thất bại');
    const startedAt = Date.now();
    const tag = mode === 'cover' ? `Cover (denoise ${{payload.denoise.toFixed(2)}})` : 'Tạo mới';
    const label = `${{tag}} · ${{payload.bpm}} BPM · ${{payload.keyscale}} · seed ${{d.seed}}`;
    if (polling) clearInterval(polling);
    polling = setInterval(() => pollJob(d.prompt_id, label, startedAt), 2000);
    pollJob(d.prompt_id, label, startedAt);
  }} catch (err) {{
    $('go').disabled = false;
    $('status').textContent = `Lỗi: ${{err.message}}`;
    $('status').className = 'status err';
  }}
}});

checkHealth();
setInterval(checkHealth, 8000);
</script>
</body>
</html>"""


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("WEBUI_HOST", "127.0.0.1")
    port = int(os.environ.get("WEBUI_PORT", "8000"))
    uvicorn.run(app, host=host, port=port)

#!/usr/bin/env python3
"""Lightweight, iPhone-friendly FastAPI Mobile Web UI backed by headless ComfyUI for YuE2.

Supports:
- Text-to-Music (YuE2GenerateABC -> YuE2GenerateMusic -> KSampler -> VAEDecodeAudio)
  with mode: full | melody | off (or custom pasted ABC score)
- Cover from Reference Audio (LoadAudio -> SheetSage2AudioToABC -> YuE2GenerateMusic)
  or Cover directly from an edited ABC score (skipping SheetSage2)
"""

from __future__ import annotations

import os
import random
import tempfile
import urllib.parse
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field

COMFY_URL = os.environ.get("COMFYUI_URL", "http://127.0.0.1:8188").rstrip("/")
DEFAULT_CHECKPOINT = os.environ.get("YUE2_CHECKPOINT", "yue2_3b_int8_convrot.safetensors")
DEFAULT_AUDIO_ENCODER = os.environ.get("YUE2_AUDIO_ENCODER", "sheetsage2_bf16.safetensors")

app = FastAPI(title="YuE2 ComfyUI Mobile Web UI")


class GenerateRequest(BaseModel):
    task: str = Field(default="t2m")  # "t2m" or "cover"
    style: str = Field(..., min_length=1, max_length=4000)
    lyrics: str = Field(default="", max_length=12000)
    mode: str = Field(default="full")  # t2m: "full" | "melody" | "off"; cover: "melody" | "full"
    cover_audio: str | None = Field(default=None)
    abc_override: str = Field(default="", max_length=60000)
    max_duration: float = Field(default=120.0, ge=10.0, le=900.0)
    seed: int = Field(default=-1)
    steps: int = Field(default=32, ge=1, le=100)
    cfg: float = Field(default=1.0, ge=0.0, le=20.0)
    sampler_name: str = Field(default="dpm_2")
    scheduler: str = Field(default="sgm_uniform")
    temperature: float = Field(default=1.0, ge=0.0, le=2.5)
    top_p: float = Field(default=0.95, ge=0.05, le=1.0)
    top_k: int = Field(default=100, ge=1, le=500)
    repetition_penalty: float = Field(default=1.2, ge=1.0, le=2.5)
    abc_max_tokens: int = Field(default=8192, ge=256, le=16384)
    abc_temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    abc_top_p: float = Field(default=0.9, ge=0.05, le=1.0)
    abc_top_k: int = Field(default=30, ge=1, le=500)
    abc_repetition_penalty: float = Field(default=1.005, ge=1.0, le=2.0)
    audio_format: str = Field(default="mp3")  # "mp3" | "flac" | "opus"
    checkpoint_name: str = Field(default=DEFAULT_CHECKPOINT)
    audio_encoder_name: str = Field(default=DEFAULT_AUDIO_ENCODER)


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
            return min(900, max(10, int(round(dur))))
    except Exception:
        return None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return None


def build_yue2_workflow(req: GenerateRequest, seed: int) -> dict[str, Any]:
    """Build a ComfyUI API prompt graph matching official YuE2 templates."""
    task = (req.task or "t2m").strip().lower()
    if task not in ("t2m", "cover"):
        raise ValueError(f"Unsupported task: {req.task}")

    abc_text = (req.abc_override or "").strip()
    raw_mode = (req.mode or ("melody" if task == "cover" else "full")).strip().lower()
    if raw_mode not in ("full", "melody", "off"):
        raw_mode = "melody" if task == "cover" else "full"

    # YuE2GenerateMusic only accepts "full" or "melody".
    # When abc is empty (""), ComfyUI automatically runs in "off" mode.
    node_mode = "melody" if raw_mode == "melody" else "full"

    workflow: dict[str, Any] = {
        "1": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {
                "ckpt_name": req.checkpoint_name,
            },
        },
    }

    abc_input: Any = ""
    if task == "cover":
        if abc_text:
            abc_input = abc_text
        else:
            if not req.cover_audio:
                raise ValueError("Cần upload file âm thanh gốc hoặc dán mã ABC để Cover.")
            workflow["20"] = {
                "class_type": "LoadAudio",
                "inputs": {
                    "audio": req.cover_audio,
                },
            }
            workflow["21"] = {
                "class_type": "AudioEncoderLoader",
                "inputs": {
                    "audio_encoder_name": req.audio_encoder_name,
                },
            }
            workflow["22"] = {
                "class_type": "SheetSage2AudioToABC",
                "inputs": {
                    "audio_encoder": ["21", 0],
                    "audio": ["20", 0],
                    "mode": node_mode,
                },
            }
            abc_input = ["22", 0]
    else:
        if abc_text:
            abc_input = abc_text
        elif raw_mode == "off":
            abc_input = ""
        else:
            workflow["10"] = {
                "class_type": "YuE2GenerateABC",
                "inputs": {
                    "clip": ["1", 1],
                    "style": req.style.strip(),
                    "lyrics": req.lyrics,
                    "seed": seed,
                    "mode": node_mode,
                    "max_abc_tokens": int(req.abc_max_tokens),
                    "temperature": float(req.abc_temperature),
                    "top_p": float(req.abc_top_p),
                    "top_k": int(req.abc_top_k),
                    "repetition_penalty": float(req.abc_repetition_penalty),
                    "penalty_window": 100,
                },
            }
            abc_input = ["10", 0]

    workflow["30"] = {
        "class_type": "YuE2GenerateMusic",
        "inputs": {
            "clip": ["1", 1],
            "style": req.style.strip(),
            "lyrics": req.lyrics,
            "abc": abc_input,
            "seed": seed,
            "mode": node_mode,
            "max_duration": float(req.max_duration),
            "temperature": float(req.temperature),
            "top_p": float(req.top_p),
            "top_k": int(req.top_k),
            "repetition_penalty": float(req.repetition_penalty),
        },
    }

    workflow["31"] = {
        "class_type": "ConditioningZeroOut",
        "inputs": {
            "conditioning": ["30", 0],
        },
    }

    workflow["32"] = {
        "class_type": "EmptyYuE2LatentAudio",
        "inputs": {
            "seconds": ["30", 1],
            "batch_size": 1,
        },
    }

    workflow["33"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": ["1", 0],
            "positive": ["30", 0],
            "negative": ["31", 0],
            "latent_image": ["32", 0],
            "seed": seed,
            "steps": int(req.steps),
            "cfg": float(req.cfg),
            "sampler_name": req.sampler_name,
            "scheduler": req.scheduler,
            "denoise": 1.0,
        },
    }

    workflow["34"] = {
        "class_type": "VAEDecodeAudio",
        "inputs": {
            "samples": ["33", 0],
            "vae": ["1", 2],
        },
    }

    fmt = (req.audio_format or "mp3").strip().lower()
    prefix = f"audio/yue2_{task}"
    if fmt == "flac":
        workflow["40"] = {
            "class_type": "SaveAudio",
            "inputs": {
                "audio": ["34", 0],
                "filename_prefix": prefix,
            },
        }
    elif fmt == "opus":
        workflow["40"] = {
            "class_type": "SaveAudioOpus",
            "inputs": {
                "audio": ["34", 0],
                "filename_prefix": prefix,
                "quality": "128k",
            },
        }
    else:
        workflow["40"] = {
            "class_type": "SaveAudioMP3",
            "inputs": {
                "audio": ["34", 0],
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
        return {"ok": True, "comfyui": COMFY_URL, "devices": stats.get("devices", [])}
    except Exception as exc:
        return {"ok": False, "comfyui": COMFY_URL, "error": str(exc)}


@app.post("/api/upload")
async def upload_audio(file: UploadFile = File(...)) -> dict[str, Any]:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="File rỗng.")
    filename = Path(file.filename or "reference.mp3").name
    suffix = Path(filename).suffix or ".mp3"
    duration_sec = detect_duration_seconds(raw, suffix)

    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(
                f"{COMFY_URL}/upload/image",
                files={"image": (filename, raw, file.content_type or "application/octet-stream")},
                data={"overwrite": "true", "type": "input"},
            )
            if resp.status_code >= 400:
                raise HTTPException(status_code=502, detail=f"ComfyUI upload lỗi ({resp.status_code}): {resp.text[:300]}")
            data = resp.json()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Không kết nối được ComfyUI: {exc}")

    comfy_name = data.get("name", filename)
    subfolder = data.get("subfolder", "")
    if subfolder:
        comfy_name = f"{subfolder}/{comfy_name}"

    return {
        "ok": True,
        "comfy_name": comfy_name,
        "filename": filename,
        "duration": duration_sec,
        "size_bytes": len(raw),
    }


@app.post("/api/generate")
async def generate(req: GenerateRequest) -> dict[str, Any]:
    seed = req.seed if req.seed >= 0 else random.randint(1, 2**50)
    try:
        prompt_graph = build_yue2_workflow(req, seed)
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
        "task": req.task,
        "mode": req.mode,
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
                status_str = status.get("status_str", "")
                if status_str == "error":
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
<title>YuE2 Mobile Studio (ComfyUI)</title>
<style>
  :root {
    --bg: #0f1117;
    --card: #181b25;
    --card2: #202534;
    --border: #2c3347;
    --text: #f3f5f9;
    --muted: #9aa4bf;
    --accent: #6c8cff;
    --accent2: #4f6ef7;
    --ok: #34d399;
    --err: #fb7185;
    --warn: #fbbf24;
  }
  * { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
  body {
    margin: 0;
    padding: 14px 12px 48px;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", Roboto, sans-serif;
    font-size: 15px;
    line-height: 1.45;
  }
  .wrap { max-width: 680px; margin: 0 auto; }
  header {
    display: flex; align-items: center; justify-content: space-between;
    margin-bottom: 12px; gap: 8px;
  }
  h1 { font-size: 19px; margin: 0; letter-spacing: -0.2px; }
  .badge {
    font-size: 12px; padding: 4px 10px; border-radius: 999px;
    background: var(--card2); border: 1px solid var(--border); color: var(--muted);
    white-space: nowrap;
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
    padding: 11px 8px; border-radius: 10px; font-weight: 600; font-size: 14px;
    cursor: pointer;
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
    padding: 10px 12px; font-size: 16px; outline: none;
    font-family: inherit;
  }
  textarea:focus, input:focus, select:focus { border-color: var(--accent); }
  textarea.lyrics { min-height: 150px; resize: vertical; }
  textarea.abc { min-height: 100px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 13px; }
  .row { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 10px; }
  .row3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 8px; margin-top: 10px; }
  .field { margin-top: 10px; }
  .hint { font-size: 12px; color: var(--muted); margin-top: 5px; }
  .warn-box {
    font-size: 12px; color: var(--warn);
    background: rgba(251,191,36,.08); border: 1px solid rgba(251,191,36,.25);
    border-radius: 10px; padding: 8px 10px; margin-bottom: 10px;
  }
  .btn {
    width: 100%; padding: 14px; border: none; border-radius: 12px;
    background: linear-gradient(135deg, var(--accent), var(--accent2));
    color: #fff; font-size: 16px; font-weight: 700; cursor: pointer;
    margin-top: 10px;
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
  details summary {
    cursor: pointer; font-size: 14px; font-weight: 600; color: var(--muted);
    padding: 4px 0; list-style: none;
  }
  .hidden { display: none !important; }
  .hist-item {
    border-top: 1px solid var(--border); padding-top: 10px; margin-top: 10px;
  }
  .hist-meta { font-size: 12px; color: var(--muted); margin-bottom: 4px; }
  .upload-box {
    border: 1.5px dashed var(--border); border-radius: 12px; padding: 12px;
    background: rgba(255,255,255,.02);
  }
  input[type="file"] { width: 100%; color: var(--text); font-size: 14px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>🎵 YuE2 Mobile Studio</h1>
    <div id="healthBadge" class="badge">Đang kiểm tra…</div>
  </header>

  <div class="tabs">
    <button id="tabT2m" class="tab active" onclick="switchTab('t2m')">✨ Tạo nhạc (T2M)</button>
    <button id="tabCover" class="tab" onclick="switchTab('cover')">🎙️ Cover (Audio / ABC)</button>
  </div>

  <!-- COVER PANEL -->
  <div id="coverPanel" class="card hidden">
    <div class="warn-box">
      SheetSage2 trích xuất giai điệu từ file gốc sang ABC (<strong>CC BY-NC 4.0</strong>). Nếu bạn đã có sẵn ABC, dán vào ô bên dưới để bỏ qua SheetSage2.
    </div>
    <div class="upload-box">
      <label for="audioFile">Chọn file âm thanh gốc (.mp3, .wav, .flac, .m4a)</label>
      <input id="audioFile" type="file" />
      <button id="uploadBtn" class="btn-sec" type="button" onclick="uploadRefAudio()">⬆️ Tải file lên ComfyUI</button>
      <div id="uploadStatus" class="hint">Chưa chọn file gốc.</div>
    </div>
    <div class="field">
      <label for="coverMode">Chế độ Cover</label>
      <select id="coverMode">
        <option value="melody" selected>melody — Chỉ lấy giai điệu gốc (khuyên dùng cho Cover)</option>
        <option value="full">full — Lấy cả giai điệu + hợp âm gốc</option>
      </select>
    </div>
    <div class="field">
      <label for="coverAbc">ABC tùy chỉnh (tùy chọn — nếu điền sẽ bỏ qua SheetSage2)</label>
      <textarea id="coverAbc" class="abc" placeholder="X:1&#10;M:4/4&#10;K:C&#10;..."></textarea>
    </div>
  </div>

  <!-- SHARED INPUTS -->
  <div class="card">
    <div id="t2mModeWrap">
      <label for="t2mMode">Chế độ tạo nhạc</label>
      <select id="t2mMode">
        <option value="full" selected>full — Tự sinh ABC (giai điệu + hợp âm) rồi tạo nhạc</option>
        <option value="melody">melody — Tự sinh ABC chỉ giai điệu rồi phối mới</option>
        <option value="off">off — Bỏ qua ABC (tạo nhạc trực tiếp)</option>
      </select>
    </div>

    <div class="field">
      <label for="styleInput">Style (thể loại, giọng hát, ngôn ngữ, tempo, nhạc cụ)</label>
      <textarea id="styleInput" rows="3" placeholder="Vietnamese ballad, emotional male vocal, slow 76 BPM, warm grand piano, acoustic guitar, soft strings, intimate mix"></textarea>
    </div>

    <div class="field">
      <label for="lyricsInput">Lời bài hát (dùng thẻ [Verse], [Chorus], [Bridge], [Outro])</label>
      <textarea id="lyricsInput" class="lyrics" placeholder="[Verse]&#10;...&#10;&#10;[Chorus]&#10;..."></textarea>
    </div>

    <div class="row">
      <div>
        <label for="maxDuration">Thời lượng tối đa (giây)</label>
        <input id="maxDuration" type="number" min="10" max="900" value="120" />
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
        <label for="stepsInput">Steps (mặc định 32)</label>
        <input id="stepsInput" type="number" min="1" max="100" value="32" />
      </div>
    </div>
  </div>

  <div class="card">
    <details>
      <summary>⚙️ Cài đặt nâng cao (Sampling & ABC)</summary>
      <div class="row3">
        <div>
          <label for="cfgInput">CFG</label>
          <input id="cfgInput" type="number" step="0.1" value="1.0" />
        </div>
        <div>
          <label for="tempInput">Temp</label>
          <input id="tempInput" type="number" step="0.05" value="1.0" />
        </div>
        <div>
          <label for="repInput">Rep Pen</label>
          <input id="repInput" type="number" step="0.05" value="1.2" />
        </div>
      </div>
      <div class="row">
        <div>
          <label for="topPInput">Top-P</label>
          <input id="topPInput" type="number" step="0.05" value="0.95" />
        </div>
        <div>
          <label for="topKInput">Top-K</label>
          <input id="topKInput" type="number" value="100" />
        </div>
      </div>
      <div class="row">
        <div>
          <label for="samplerInput">Sampler</label>
          <input id="samplerInput" type="text" value="dpm_2" />
        </div>
        <div>
          <label for="schedulerInput">Scheduler</label>
          <input id="schedulerInput" type="text" value="sgm_uniform" />
        </div>
      </div>
      <div id="t2mAbcWrap" class="field">
        <label for="t2mAbc">ABC tùy chỉnh cho T2M (tùy chọn)</label>
        <textarea id="t2mAbc" class="abc" placeholder="Để trống để YuE2 tự viết ABC"></textarea>
      </div>
    </details>
  </div>

  <button id="genBtn" class="btn" type="button" onclick="startGenerate()">🚀 Tạo nhạc</button>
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
let pollTimer = null;
let historyItems = [];

async function safeJson(resp) {
  const txt = await resp.text();
  try {
    return JSON.parse(txt);
  } catch (e) {
    throw new Error(`Phản hồi không phải JSON (${resp.status}): ${txt.slice(0, 180)}`);
  }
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
  document.getElementById('coverPanel').classList.toggle('hidden', tab !== 'cover');
  document.getElementById('t2mModeWrap').classList.toggle('hidden', tab !== 't2m');
  document.getElementById('t2mAbcWrap').classList.toggle('hidden', tab !== 't2m');
  document.getElementById('genBtn').textContent = tab === 'cover' ? '🎙️ Tạo bản Cover' : '🚀 Tạo nhạc';
}

async function checkHealth() {
  const badge = document.getElementById('healthBadge');
  try {
    const r = await fetch('/api/health');
    const d = await safeJson(r);
    if (d.ok) {
      badge.textContent = 'ComfyUI sẵn sàng';
      badge.className = 'badge ok';
    } else {
      badge.textContent = 'ComfyUI chưa sẵn sàng';
      badge.className = 'badge err';
    }
  } catch (e) {
    badge.textContent = 'Mất kết nối';
    badge.className = 'badge err';
  }
}

async function uploadRefAudio() {
  const inp = document.getElementById('audioFile');
  const st = document.getElementById('uploadStatus');
  const btn = document.getElementById('uploadBtn');
  if (!inp.files || !inp.files.length) {
    st.textContent = 'Hãy chọn một file âm thanh trước.';
    return;
  }
  const f = inp.files[0];
  const fd = new FormData();
  fd.append('file', f);
  btn.disabled = true;
  st.textContent = `Đang tải "${f.name}" lên ComfyUI…`;
  try {
    const r = await fetch('/api/upload', { method: 'POST', body: fd });
    const d = await safeJson(r);
    if (!r.ok || !d.ok) throw new Error(d.detail || d.error || 'Upload thất bại');
    uploadedComfyName = d.comfy_name;
    let info = `✅ Đã tải: ${d.comfy_name} (${(d.size_bytes / 1048576).toFixed(1)} MB)`;
    if (d.duration) {
      info += ` • ~${d.duration}s`;
      document.getElementById('maxDuration').value = d.duration;
    }
    st.textContent = info;
  } catch (e) {
    st.textContent = '❌ ' + e.message;
  } finally {
    btn.disabled = false;
  }
}

async function startGenerate() {
  const style = document.getElementById('styleInput').value.trim();
  if (!style) {
    showStatus('Vui lòng nhập mô tả Style.', 'err');
    return;
  }
  const lyrics = document.getElementById('lyricsInput').value;
  const abcOverride = currentTask === 'cover'
    ? document.getElementById('coverAbc').value.trim()
    : document.getElementById('t2mAbc').value.trim();

  if (currentTask === 'cover' && !abcOverride && !uploadedComfyName) {
    showStatus('Hãy tải lên file âm thanh gốc hoặc dán mã ABC để Cover.', 'err');
    return;
  }

  const payload = {
    task: currentTask,
    style,
    lyrics,
    mode: currentTask === 'cover'
      ? document.getElementById('coverMode').value
      : document.getElementById('t2mMode').value,
    cover_audio: currentTask === 'cover' ? uploadedComfyName : null,
    abc_override: abcOverride,
    max_duration: parseFloat(document.getElementById('maxDuration').value || '120'),
    audio_format: document.getElementById('audioFormat').value,
    seed: parseInt(document.getElementById('seedInput').value || '-1', 10),
    steps: parseInt(document.getElementById('stepsInput').value || '32', 10),
    cfg: parseFloat(document.getElementById('cfgInput').value || '1.0'),
    temperature: parseFloat(document.getElementById('tempInput').value || '1.0'),
    top_p: parseFloat(document.getElementById('topPInput').value || '0.95'),
    top_k: parseInt(document.getElementById('topKInput').value || '100', 10),
    repetition_penalty: parseFloat(document.getElementById('repInput').value || '1.2'),
    sampler_name: document.getElementById('samplerInput').value.trim() || 'dpm_2',
    scheduler: document.getElementById('schedulerInput').value.trim() || 'sgm_uniform',
  };

  document.getElementById('genBtn').disabled = true;
  document.getElementById('stopBtn').classList.remove('hidden');
  showStatus('Đang gửi yêu cầu tới ComfyUI…');

  try {
    const r = await fetch('/api/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const d = await safeJson(r);
    if (!r.ok || !d.ok) throw new Error(d.detail || d.error || 'Không gửi được prompt');
    showStatus(`Đã xếp hàng (seed ${d.seed}). Đang xử lý…`);
    pollJob(d.prompt_id, d.seed, payload.task, payload.mode, payload.style);
  } catch (e) {
    showStatus('❌ ' + e.message, 'err');
    document.getElementById('genBtn').disabled = false;
    document.getElementById('stopBtn').classList.add('hidden');
  }
}

function pollJob(promptId, seed, task, mode, style) {
  if (pollTimer) clearInterval(pollTimer);
  const started = Date.now();
  pollTimer = setInterval(async () => {
    const elapsed = Math.floor((Date.now() - started) / 1000);
    try {
      const r = await fetch(`/api/job/${encodeURIComponent(promptId)}`);
      const d = await safeJson(r);
      if (d.status === 'done') {
        clearInterval(pollTimer);
        pollTimer = null;
        document.getElementById('genBtn').disabled = false;
        document.getElementById('stopBtn').classList.add('hidden');
        showStatus(`✅ Hoàn tất sau ${elapsed}s! (seed ${seed})`, 'ok');
        renderResult(d.audio_files || [], seed, task, mode, style);
      } else if (d.status === 'error') {
        clearInterval(pollTimer);
        pollTimer = null;
        document.getElementById('genBtn').disabled = false;
        document.getElementById('stopBtn').classList.add('hidden');
        showStatus('❌ Lỗi: ' + (d.error || 'Không rõ'), 'err');
      } else if (d.status === 'queued') {
        showStatus(`⏳ Đang chờ hàng đợi (#${d.queue_position})… ${elapsed}s`);
      } else {
        showStatus(`⏳ Đang sinh nhạc YuE2… ${elapsed}s (lần đầu tải model sẽ lâu hơn)`);
      }
    } catch (e) {
      showStatus(`⏳ Đang kiểm tra lại… (${elapsed}s)`);
    }
  }, 2000);
}

function renderResult(files, seed, task, mode, style) {
  const card = document.getElementById('resultCard');
  const box = document.getElementById('resultContent');
  box.innerHTML = '';
  if (!files.length) {
    box.textContent = 'Hoàn tất nhưng không tìm thấy file audio đầu ra.';
    card.classList.remove('hidden');
    return;
  }
  for (const f of files) {
    const div = document.createElement('div');
    div.innerHTML = `
      <div class="hist-meta">${task.toUpperCase()} (${mode}) • seed ${seed} • ${f.filename}</div>
      <audio controls playsinline src="${f.url}"></audio>
      <a class="dl-link" href="${f.url}" download="${f.filename}">⬇️ Tải về</a>
    `;
    box.appendChild(div);
    historyItems.unshift({ url: f.url, filename: f.filename, seed, task, mode, style: style.slice(0, 80) });
  }
  card.classList.remove('hidden');
  renderHistory();
}

function renderHistory() {
  const card = document.getElementById('historyCard');
  const list = document.getElementById('historyList');
  if (historyItems.length <= 1) {
    card.classList.add('hidden');
    return;
  }
  card.classList.remove('hidden');
  list.innerHTML = historyItems.slice(1, 10).map(item => `
    <div class="hist-item">
      <div class="hist-meta">${item.task.toUpperCase()} (${item.mode}) • seed ${item.seed} • ${item.style}</div>
      <audio controls playsinline src="${item.url}"></audio>
      <a class="dl-link" href="${item.url}" download="${item.filename}">⬇️ Tải ${item.filename}</a>
    </div>
  `).join('');
}

async function interruptJob() {
  try {
    await fetch('/api/interrupt', { method: 'POST' });
    showStatus('Đã gửi lệnh dừng tới ComfyUI.');
  } catch (e) {
    showStatus('Không dừng được: ' + e.message, 'err');
  }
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

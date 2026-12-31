#!/usr/bin/env python3
"""Lightweight mobile-friendly FastAPI Web UI connected directly to ComfyUI server.

Supports official ComfyUI ACE Music V1 Flash workflows:
  - Text-to-Music (ACE Music V1 Flash, optional ABC score generation)
  - Music Cover (SheetSage2 -> ACE Music V1 Flash, no YuE2)

Env vars:
  COMFY_URL       (default: http://127.0.0.1:8188)
  WEBUI_HOST      (default: 127.0.0.1)
  WEBUI_PORT      (default: 8000)
  COMFY_AMP_MODE  (display badge only, e.g. amp_fp16 / bf16 / fp16_unet)
"""

from __future__ import annotations

import os
import random
import re
import subprocess
import tempfile
import time
import urllib.parse
import uuid
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response

COMFY_URL = os.environ.get("COMFY_URL", "http://127.0.0.1:8188").rstrip("/")
WEBUI_HOST = os.environ.get("WEBUI_HOST", "127.0.0.1")
WEBUI_PORT = int(os.environ.get("WEBUI_PORT", "8000"))
COMFY_AMP_MODE = os.environ.get("COMFY_AMP_MODE", "auto")

app = FastAPI(title="ACE-Music V1 Flash — ComfyUI Mobile UI")

# In-memory job tracker for the current session
JOBS: dict[str, dict[str, Any]] = {}


def _sanitize_title(raw: str) -> str:
    cleaned = re.sub(r"[^\w\-\s\u00C0-\u024F\u1E00-\u1EFF]", "", (raw or "").strip())
    cleaned = re.sub(r"\s+", "_", cleaned).strip("_")
    return cleaned[:64] or "ace_music_flash"


async def _comfy_get(path: str, timeout: float = 15.0) -> Any:
    async with httpx.AsyncClient(timeout=timeout) as client:
        r = await client.get(f"{COMFY_URL}{path}")
        r.raise_for_status()
        return r.json()


async def _detect_models() -> dict[str, str | list[str]]:
    ckpts: list[str] = []
    encs: list[str] = []
    try:
        info = await _comfy_get("/object_info/CheckpointLoaderSimple", timeout=10.0)
        ckpts = info["CheckpointLoaderSimple"]["input"]["required"]["ckpt_name"][0]
    except Exception:
        pass
    try:
        info = await _comfy_get("/object_info/AudioEncoderLoader", timeout=10.0)
        encs = info["AudioEncoderLoader"]["input"]["required"]["audio_encoder_name"][0]
    except Exception:
        pass

    ace_ckpt = next((c for c in ckpts if "ace_music" in c.lower()), "ace_music_v1_flash_int8_convrot.safetensors")
    ss2 = next((e for e in encs if "sheetsage" in e.lower()), "sheetsage2_bf16.safetensors")
    return {
        "ace_ckpt": ace_ckpt,
        "sheetsage2": ss2,
        "all_ckpts": ckpts,
        "all_encoders": encs,
    }


def _build_t2m_prompt(
    *,
    ace_ckpt: str,
    title: str,
    caption: str,
    lyrics: str,
    duration: float,
    seed: int,
    steps: int,
    sampler: str,
    use_abc: bool,
    out_format: str,
) -> dict[str, Any]:
    prefix = f"audio/{_sanitize_title(title)}"
    graph: dict[str, Any] = {
        "1": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": ace_ckpt},
        },
        "7": {
            "class_type": "TextEncodeAceMusicFlash",
            "inputs": {
                "clip": ["1", 1],
                "caption": caption,
                "lyrics": lyrics,
                "duration": float(duration),
                "seed": int(seed),
                "use_abc": False,
                "plan_mode": "use supplied plan" if use_abc else "generate",
            },
        },
        "8": {
            "class_type": "EmptyAceMusicFlashLatentAudio",
            "inputs": {"seconds": ["7", 1], "batch_size": 1},
        },
        "9": {
            "class_type": "ConditioningZeroOut",
            "inputs": {"conditioning": ["7", 0]},
        },
        "10": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["1", 0],
                "seed": int(seed),
                "steps": int(steps),
                "cfg": 1.0,
                "sampler_name": sampler,
                "scheduler": "simple",
                "positive": ["7", 0],
                "negative": ["9", 0],
                "latent_image": ["8", 0],
                "denoise": 1.0,
            },
        },
        "11": {
            "class_type": "VAEDecodeAudio",
            "inputs": {"samples": ["10", 0], "vae": ["1", 2]},
        },
        "13": {
            "class_type": "SaveAudioAdvanced",
            "inputs": {
                "audio": ["11", 0],
                "filename_prefix": prefix,
                "format": out_format,
                **(
                    {"format.quality": "V0"}
                    if out_format == "mp3"
                    else ({"format.quality": "128k"} if out_format == "opus" else {})
                ),
            },
        },
    }
    if use_abc:
        graph["6"] = {
            "class_type": "AceMusicFlashGenerateABC",
            "inputs": {
                "clip": ["1", 1],
                "caption": caption,
                "lyrics": lyrics,
                "duration": float(duration),
                "seed": int(seed),
                "plan_mode": "generate",
                "max_abc_tokens": 8192,
            },
        }
        graph["7"]["inputs"]["abc"] = ["6", 0]
        graph["7"]["inputs"]["plan_mode.plan"] = ["6", 1]
    return graph


def _build_cover_prompt(
    *,
    ace_ckpt: str,
    sheetsage2: str,
    audio_filename: str,
    sheetsage_mode: str,
    title: str,
    caption: str,
    lyrics: str,
    duration: float,
    seed: int,
    steps: int,
    sampler: str,
    out_format: str,
) -> dict[str, Any]:
    prefix = f"audio/{_sanitize_title(title)}"
    return {
        "1": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": ace_ckpt},
        },
        "43": {
            "class_type": "AudioEncoderLoader",
            "inputs": {"audio_encoder_name": sheetsage2},
        },
        "45": {
            "class_type": "LoadAudio",
            "inputs": {"audio": audio_filename},
        },
        "41": {
            "class_type": "SheetSage2AudioToABC",
            "inputs": {
                "audio_encoder": ["43", 0],
                "audio": ["45", 0],
                "mode": sheetsage_mode,
            },
        },
        "7": {
            "class_type": "TextEncodeAceMusicFlash",
            "inputs": {
                "clip": ["1", 1],
                "caption": caption,
                "lyrics": lyrics,
                "duration": float(duration),
                "seed": int(seed),
                "use_abc": False,
                "plan_mode": "generate",
                "abc": ["41", 0],
            },
        },
        "8": {
            "class_type": "EmptyAceMusicFlashLatentAudio",
            "inputs": {"seconds": ["7", 1], "batch_size": 1},
        },
        "9": {
            "class_type": "ConditioningZeroOut",
            "inputs": {"conditioning": ["7", 0]},
        },
        "10": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["1", 0],
                "seed": int(seed),
                "steps": int(steps),
                "cfg": 1.0,
                "sampler_name": sampler,
                "scheduler": "simple",
                "positive": ["7", 0],
                "negative": ["9", 0],
                "latent_image": ["8", 0],
                "denoise": 1.0,
            },
        },
        "11": {
            "class_type": "VAEDecodeAudio",
            "inputs": {"samples": ["10", 0], "vae": ["1", 2]},
        },
        "13": {
            "class_type": "SaveAudioAdvanced",
            "inputs": {
                "audio": ["11", 0],
                "filename_prefix": prefix,
                "format": out_format,
                **(
                    {"format.quality": "V0"}
                    if out_format == "mp3"
                    else ({"format.quality": "128k"} if out_format == "opus" else {})
                ),
            },
        },
    }


def _extract_audio_outputs(history_item: dict[str, Any]) -> list[dict[str, str]]:
    found: list[dict[str, str]] = []
    for node_out in (history_item.get("outputs") or {}).values():
        for key in ("audio", "audios"):
            for item in node_out.get(key) or []:
                if isinstance(item, dict) and item.get("filename"):
                    found.append(
                        {
                            "filename": item["filename"],
                            "subfolder": item.get("subfolder", ""),
                            "type": item.get("type", "output"),
                        }
                    )
    return found


@app.get("/api/health")
async def health():
    try:
        stats = await _comfy_get("/system_stats", timeout=5.0)
        models = await _detect_models()
        return {
            "ok": True,
            "amp_mode": COMFY_AMP_MODE,
            "comfy_url": COMFY_URL,
            "models": models,
            "device": (stats.get("devices") or [{}])[0].get("name", "unknown"),
        }
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=503)


def _resolve_duration(raw: str | float | None) -> tuple[float, bool]:
    """Return (max_duration_seconds, is_auto). 0 or empty lets the model stop naturally (ceiling 600s)."""
    text = str(raw if raw is not None else "").strip()
    if not text:
        return 600.0, True
    try:
        val = float(text)
    except ValueError:
        return 600.0, True
    if val <= 0:
        return 600.0, True
    return max(5.0, min(600.0, val)), False


@app.post("/api/generate/t2m")
async def generate_t2m(
    title: str = Form(""),
    caption: str = Form(...),
    lyrics: str = Form(""),
    duration: str = Form(""),
    seed: int = Form(-1),
    steps: int = Form(15),
    sampler: str = Form("ab3"),
    use_abc: bool = Form(True),
    out_format: str = Form("mp3"),
):
    if seed < 0:
        seed = random.randint(1, 2**31 - 1)
    max_dur, is_auto = _resolve_duration(duration)
    models = await _detect_models()
    display_title = (title or "").strip() or f"T2M {time.strftime('%H:%M:%S')}"
    graph = _build_t2m_prompt(
        ace_ckpt=str(models["ace_ckpt"]),
        title=display_title,
        caption=caption,
        lyrics=lyrics,
        duration=max_dur,
        seed=seed,
        steps=max(1, min(100, int(steps))),
        sampler=sampler,
        use_abc=bool(use_abc),
        out_format=out_format if out_format in ("mp3", "flac", "opus") else "mp3",
    )
    res = await _submit_prompt(graph, mode="t2m", title=display_title, seed=seed)
    res["duration"] = "auto" if is_auto else max_dur
    return res


def _probe_audio_seconds(raw: bytes, ext: str) -> float | None:
    """Measure exact audio duration in seconds via ffprobe / PyAV / torchaudio (matches official acemusic --cover)."""
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=ext or ".mp3", delete=False) as fp:
            fp.write(raw)
            tmp_path = fp.name
        try:
            res = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=nw=1:nk=1",
                    tmp_path,
                ],
                capture_output=True,
                text=True,
                timeout=15,
            )
            if res.returncode == 0 and res.stdout.strip():
                sec = float(res.stdout.strip())
                if sec > 0:
                    return round(sec, 2)
        except Exception:
            pass
        try:
            import av  # ComfyUI bundles PyAV for LoadAudio

            with av.open(tmp_path) as container:
                if container.duration:
                    return round(float(container.duration) / 1_000_000.0, 2)
        except Exception:
            pass
        try:
            import torchaudio

            info = torchaudio.info(tmp_path)
            if info.sample_rate > 0 and info.num_frames > 0:
                return round(info.num_frames / info.sample_rate, 2)
        except Exception:
            pass
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    return None


@app.post("/api/generate/cover")
async def generate_cover(
    audio_file: UploadFile = File(...),
    title: str = Form(""),
    caption: str = Form(...),
    lyrics: str = Form(""),
    duration: str = Form(""),
    seed: int = Form(-1),
    steps: int = Form(15),
    sampler: str = Form("ab3"),
    sheetsage_mode: str = Form("full"),
    out_format: str = Form("flac"),
):
    if seed < 0:
        seed = random.randint(1, 2**31 - 1)
    max_dur, is_auto = _resolve_duration(duration)
    raw = await audio_file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="File âm thanh trống.")

    ext = os.path.splitext(audio_file.filename or "ref.mp3")[1] or ".mp3"
    # Official ACE-Music Cover behavior (songs.rs:153-162 / docs/COVER.md):
    # When duration is not specified, a cover uses the exact length of the original recording.
    probed_dur = _probe_audio_seconds(raw, ext) if is_auto else None
    if is_auto and probed_dur is not None:
        max_dur = max(5.0, min(599.96, probed_dur))

    upload_name = f"ref_{int(time.time())}_{uuid.uuid4().hex[:6]}{ext}"

    async with httpx.AsyncClient(timeout=120.0) as client:
        up = await client.post(
            f"{COMFY_URL}/upload/image",
            files={"image": (upload_name, raw, audio_file.content_type or "audio/mpeg")},
            data={"overwrite": "true"},
        )
        if up.status_code >= 400:
            raise HTTPException(status_code=502, detail=f"Lỗi upload lên ComfyUI: {up.text[:400]}")
        up_json = up.json()
        comfy_name = up_json.get("name", upload_name)
        if up_json.get("subfolder"):
            comfy_name = f"{up_json['subfolder']}/{comfy_name}"

    models = await _detect_models()
    display_title = (title or "").strip() or os.path.splitext(audio_file.filename or "Cover")[0]
    graph = _build_cover_prompt(
        ace_ckpt=str(models["ace_ckpt"]),
        sheetsage2=str(models["sheetsage2"]),
        audio_filename=comfy_name,
        sheetsage_mode="full" if sheetsage_mode == "full" else "melody",
        title=display_title,
        caption=caption,
        lyrics=lyrics,
        duration=max_dur,
        seed=seed,
        steps=max(4, min(100, int(steps))),
        sampler="euler" if sampler == "euler" else "ab3",
        out_format=out_format if out_format in ("flac", "mp3", "opus") else "flac",
    )
    res = await _submit_prompt(graph, mode="cover", title=display_title, seed=seed)
    res["duration"] = max_dur if (not is_auto or probed_dur is not None) else "auto"
    return res


async def _submit_prompt(graph: dict[str, Any], *, mode: str, title: str, seed: int) -> dict[str, Any]:
    client_id = uuid.uuid4().hex
    async with httpx.AsyncClient(timeout=30.0) as client:
        r = await client.post(f"{COMFY_URL}/prompt", json={"prompt": graph, "client_id": client_id})
        if r.status_code >= 400:
            raise HTTPException(status_code=502, detail=f"ComfyUI từ chối prompt: {r.text[:1000]}")
        data = r.json()
    prompt_id = data.get("prompt_id")
    if not prompt_id:
        raise HTTPException(status_code=502, detail=f"Không nhận được prompt_id: {data}")
    JOBS[prompt_id] = {
        "id": prompt_id,
        "mode": mode,
        "title": title,
        "seed": seed,
        "status": "queued",
        "created_at": time.time(),
        "finished_at": None,
        "outputs": [],
        "error": None,
    }
    return {"ok": True, "prompt_id": prompt_id, "title": title, "seed": seed}


@app.get("/api/jobs")
async def list_jobs():
    queue_running: set[str] = set()
    queue_pending: set[str] = set()
    try:
        q = await _comfy_get("/queue", timeout=5.0)
        for item in q.get("queue_running") or []:
            if len(item) > 1:
                queue_running.add(item[1])
        for item in q.get("queue_pending") or []:
            if len(item) > 1:
                queue_pending.add(item[1])
    except Exception:
        pass

    for pid, job in list(JOBS.items()):
        if job["status"] in ("done", "error"):
            continue
        if pid in queue_running:
            job["status"] = "running"
        elif pid in queue_pending:
            job["status"] = "queued"
        try:
            hist = await _comfy_get(f"/history/{pid}", timeout=5.0)
            if pid in hist:
                item = hist[pid]
                status = item.get("status") or {}
                if status.get("status_str") == "error":
                    job["status"] = "error"
                    job["finished_at"] = time.time()
                    msgs = status.get("messages") or []
                    err_text = "Lỗi thực thi ComfyUI."
                    for m in msgs:
                        if isinstance(m, list) and len(m) >= 2 and m[0] == "execution_error":
                            d = m[1] if isinstance(m[1], dict) else {}
                            err_text = f"{d.get('node_type', '')}: {d.get('exception_message', err_text)}"
                    job["error"] = err_text
                else:
                    outs = _extract_audio_outputs(item)
                    if outs or status.get("completed"):
                        job["status"] = "done"
                        job["finished_at"] = time.time()
                        job["outputs"] = outs
        except Exception:
            pass

    items = sorted(JOBS.values(), key=lambda x: x["created_at"], reverse=True)
    return {"jobs": items}


@app.post("/api/interrupt")
async def interrupt():
    async with httpx.AsyncClient(timeout=10.0) as client:
        r = await client.post(f"{COMFY_URL}/interrupt")
        return {"ok": r.status_code < 400}


@app.get("/api/audio")
async def get_audio(filename: str, subfolder: str = "", type: str = "output"):
    params = urllib.parse.urlencode({"filename": filename, "subfolder": subfolder, "type": type})
    async with httpx.AsyncClient(timeout=60.0) as client:
        r = await client.get(f"{COMFY_URL}/view?{params}")
        if r.status_code >= 400:
            raise HTTPException(status_code=r.status_code, detail="Không tải được file âm thanh.")
        media = r.headers.get("content-type", "audio/mpeg")
        return Response(content=r.content, media_type=media)


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>ACE-Music V1 Flash · ComfyUI</title>
<style>
  :root {
    --bg: #0c0d10;
    --card: #16181f;
    --border: #272b36;
    --text: #f3f4f6;
    --muted: #9ca3af;
    --accent: #3b82f6;
    --accent2: #10b981;
    --danger: #ef4444;
    --radius: 14px;
  }
  * { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
  body {
    margin: 0; padding: 14px 14px 48px;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 16px; line-height: 1.45;
  }
  .wrap { max-width: 680px; margin: 0 auto; }
  header {
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    margin-bottom: 14px;
  }
  .brand { font-size: 18px; font-weight: 700; letter-spacing: -0.02em; }
  .badge {
    font-size: 12px; font-weight: 600; padding: 4px 10px; border-radius: 999px;
    background: #1e293b; color: #93c5fd; border: 1px solid #334155;
    white-space: nowrap;
  }
  .badge.ok { color: #6ee7b7; border-color: #065f46; background: #052e22; }
  .badge.err { color: #fca5a5; border-color: #7f1d1d; background: #2b0f0f; }
  .tabs {
    display: grid; grid-template-columns: 1fr 1fr; gap: 8px;
    background: var(--card); padding: 5px; border-radius: var(--radius);
    border: 1px solid var(--border); margin-bottom: 14px;
  }
  .tab {
    border: 0; border-radius: 10px; padding: 11px 8px; font-size: 15px; font-weight: 600;
    background: transparent; color: var(--muted); cursor: pointer;
  }
  .tab.active { background: var(--accent); color: #fff; }
  .card {
    background: var(--card); border: 1px solid var(--border);
    border-radius: var(--radius); padding: 14px; margin-bottom: 14px;
  }
  label { display: block; font-size: 13px; color: var(--muted); margin: 10px 0 5px; font-weight: 600; }
  label:first-child { margin-top: 0; }
  input[type=text], input[type=number], textarea, select, input[type=file] {
    width: 100%; padding: 11px 12px; border-radius: 10px;
    border: 1px solid var(--border); background: #0f1116; color: var(--text);
    font-size: 16px; outline: none;
  }
  textarea { min-height: 92px; resize: vertical; font-family: inherit; }
  textarea.lyrics { min-height: 140px; }
  .row { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  .check {
    display: flex; align-items: center; gap: 8px; margin-top: 10px;
    font-size: 14px; color: var(--text);
  }
  .check input { width: 18px; height: 18px; accent-color: var(--accent); }
  .btn {
    width: 100%; margin-top: 14px; padding: 13px; border: 0; border-radius: 12px;
    background: var(--accent); color: #fff; font-size: 16px; font-weight: 700; cursor: pointer;
  }
  .btn:disabled { opacity: 0.55; }
  .btn-stop {
    margin-top: 0; width: auto; padding: 6px 12px; font-size: 13px;
    background: #2b0f0f; color: #fca5a5; border: 1px solid #7f1d1d; border-radius: 8px;
  }
  .msg {
    margin-top: 10px; padding: 10px 12px; border-radius: 10px; font-size: 14px;
    background: #111827; border: 1px solid var(--border); display: none;
  }
  .msg.show { display: block; }
  .msg.err { border-color: #7f1d1d; color: #fca5a5; background: #2b0f0f; }
  .msg.ok { border-color: #065f46; color: #6ee7b7; background: #052e22; }
  .job {
    border-top: 1px solid var(--border); padding-top: 12px; margin-top: 12px;
  }
  .job:first-child { border-top: 0; padding-top: 0; margin-top: 0; }
  .job-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
  .job-title { font-weight: 700; font-size: 15px; word-break: break-word; }
  .job-meta { font-size: 12px; color: var(--muted); margin-top: 3px; }
  audio { width: 100%; margin-top: 8px; }
  .dl {
    display: inline-block; margin-top: 6px; font-size: 13px; color: #93c5fd; text-decoration: none;
  }
  .hidden { display: none; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <div class="brand">ACE-Music V1 Flash</div>
      <div style="font-size:12px;color:var(--muted)" id="sub">ComfyUI Mobile UI · đang kiểm tra…</div>
    </div>
    <span class="badge" id="statusBadge">Đang kết nối</span>
  </header>

  <div class="tabs">
    <button class="tab active" data-tab="t2m">Tạo nhạc (T2M)</button>
    <button class="tab" data-tab="cover">Cover (ACE Flash)</button>
  </div>

  <div class="card" id="panel-t2m">
    <form id="form-t2m">
      <label>Tên bài hát</label>
      <input type="text" name="title" placeholder="VD: Mua thu Ha Noi">
      <label>Mô tả phong cách (Caption)</label>
      <textarea name="caption" required placeholder="Vietnamese acoustic ballad, warm male vocal, fingerpicked guitar, 80 BPM, intimate mix"></textarea>
      <label>Lời bài hát (Lyrics — để trống nếu làm nhạc không lời)</label>
      <textarea name="lyrics" class="lyrics" placeholder="[Verse 1]&#10;...&#10;&#10;[Chorus]&#10;..."></textarea>
      <div class="row">
        <div>
          <label>Thời lượng (giây, trống = tự động)</label>
          <input type="number" name="duration" value="" min="0" max="600" placeholder="Tự động">
        </div>
        <div>
          <label>Seed (-1 = ngẫu nhiên)</label>
          <input type="number" name="seed" value="-1">
        </div>
      </div>
      <div class="row">
        <div>
          <label>Steps (15 mặc định)</label>
          <input type="number" name="steps" value="15" min="1" max="100">
        </div>
        <div>
          <label>Định dạng xuất</label>
          <select name="out_format">
            <option value="mp3" selected>MP3 (V0)</option>
            <option value="flac">FLAC</option>
          </select>
        </div>
      </div>
      <label class="check">
        <input type="checkbox" name="use_abc" checked>
        Tạo bản nhạc ABC & Plan trước (ổn định cấu trúc hơn)
      </label>
      <button type="submit" class="btn">Tạo nhạc</button>
      <div class="msg" id="msg-t2m"></div>
    </form>
  </div>

  <div class="card hidden" id="panel-cover">
    <form id="form-cover">
      <label>File âm thanh gốc (.mp3, .wav, .flac, .m4a)</label>
      <input type="file" name="audio_file" accept="audio/*" required>
      <label>Tên bài hát</label>
      <input type="text" name="title" placeholder="VD: Cover_KhachMoi">
      <label>Mô tả bản Cover (Caption)</label>
      <textarea name="caption" required placeholder="Warm acoustic folk cover, soft male vocal, fingerpicked guitar, 76 BPM, clean mix"></textarea>
      <label>Lời bài hát mới (Lyrics)</label>
      <textarea name="lyrics" class="lyrics" placeholder="[Verse 1]&#10;...&#10;&#10;[Chorus]&#10;..."></textarea>
      <div class="row">
        <div>
          <label>Thời lượng (giây, trống = theo bài gốc)</label>
          <input type="number" name="duration" value="" min="0" max="600" step="0.01" placeholder="Theo bài gốc">
        </div>
        <div>
          <label>SheetSage2 mode</label>
          <select name="sheetsage_mode">
            <option value="full" selected>full (giai điệu + hợp âm — chuẩn ACE Flash)</option>
            <option value="melody">melody (chỉ giai điệu)</option>
          </select>
        </div>
      </div>
      <div class="row">
        <div>
          <label>Steps ACE Flash (15 mặc định)</label>
          <input type="number" name="steps" value="15" min="4" max="100">
        </div>
        <div>
          <label>Sampler</label>
          <select name="sampler">
            <option value="ab3" selected>ab3 (mặc định)</option>
            <option value="euler">euler</option>
          </select>
        </div>
      </div>
      <div class="row">
        <div>
          <label>Seed (-1 = ngẫu nhiên)</label>
          <input type="number" name="seed" value="-1">
        </div>
        <div>
          <label>Định dạng xuất</label>
          <select name="out_format">
            <option value="flac" selected>FLAC</option>
            <option value="mp3">MP3 (V0)</option>
          </select>
        </div>
      </div>
      <button type="submit" class="btn">Tạo bản Cover</button>
      <div class="msg" id="msg-cover"></div>
    </form>
  </div>

  <div class="card">
    <div class="job-head" style="margin-bottom:10px">
      <div style="font-weight:700;font-size:15px">Hàng đợi &amp; Bài đã tạo</div>
      <button class="btn btn-stop" id="btnStop" type="button">Dừng tác vụ</button>
    </div>
    <div id="jobs" style="color:var(--muted);font-size:14px">Chưa có bài hát nào.</div>
  </div>
</div>

<script>
const tabs = document.querySelectorAll('.tab');
tabs.forEach(t => t.addEventListener('click', () => {
  tabs.forEach(x => x.classList.remove('active'));
  t.classList.add('active');
  document.getElementById('panel-t2m').classList.toggle('hidden', t.dataset.tab !== 't2m');
  document.getElementById('panel-cover').classList.toggle('hidden', t.dataset.tab !== 'cover');
}));

function showMsg(id, text, kind) {
  const el = document.getElementById(id);
  el.textContent = text;
  el.className = 'msg show ' + (kind || '');
}

async function checkHealth() {
  try {
    const r = await fetch('/api/health');
    const d = await r.json();
    const b = document.getElementById('statusBadge');
    const sub = document.getElementById('sub');
    if (d.ok) {
      b.textContent = 'AMP: ' + d.amp_mode;
      b.className = 'badge ok';
      sub.textContent = 'Đã nối ComfyUI · ' + (d.device || 'GPU');
    } else {
      b.textContent = 'Lỗi ComfyUI';
      b.className = 'badge err';
      sub.textContent = d.error || 'Chưa kết nối được server';
    }
  } catch (e) {
    document.getElementById('statusBadge').textContent = 'Mất kết nối';
    document.getElementById('statusBadge').className = 'badge err';
  }
}

document.getElementById('form-t2m').addEventListener('submit', async (e) => {
  e.preventDefault();
  const btn = e.target.querySelector('button[type=submit]');
  btn.disabled = true;
  showMsg('msg-t2m', 'Đang gửi yêu cầu lên ComfyUI…');
  try {
    const fd = new FormData(e.target);
    fd.set('use_abc', e.target.querySelector('[name=use_abc]').checked ? 'true' : 'false');
    const r = await fetch('/api/generate/t2m', { method: 'POST', body: fd });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || 'Lỗi gửi tác vụ');
    showMsg('msg-t2m', `Đã xếp hàng: ${d.title} (seed ${d.seed})`, 'ok');
    pollJobs();
  } catch (err) {
    showMsg('msg-t2m', err.message, 'err');
  } finally {
    btn.disabled = false;
  }
});

document.getElementById('form-cover').addEventListener('submit', async (e) => {
  e.preventDefault();
  const btn = e.target.querySelector('button[type=submit]');
  btn.disabled = true;
  showMsg('msg-cover', 'Đang tải file gốc & gửi lên ComfyUI…');
  try {
    const fd = new FormData(e.target);
    const r = await fetch('/api/generate/cover', { method: 'POST', body: fd });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || 'Lỗi gửi tác vụ');
    const durText = (d.duration && d.duration !== 'auto') ? `${d.duration}s · ` : '';
    showMsg('msg-cover', `Đã xếp hàng Cover: ${d.title} (${durText}seed ${d.seed})`, 'ok');
    pollJobs();
  } catch (err) {
    showMsg('msg-cover', err.message, 'err');
  } finally {
    btn.disabled = false;
  }
});

document.getElementById('btnStop').addEventListener('click', async () => {
  await fetch('/api/interrupt', { method: 'POST' });
  pollJobs();
});

const statusLabel = { queued: 'Đang chờ', running: 'Đang tạo…', done: 'Hoàn tất', error: 'Lỗi' };
async function pollJobs() {
  try {
    const r = await fetch('/api/jobs');
    const d = await r.json();
    const box = document.getElementById('jobs');
    if (!d.jobs || !d.jobs.length) {
      box.textContent = 'Chưa có bài hát nào.';
      return;
    }
    box.innerHTML = d.jobs.map(j => {
      const end = j.finished_at || (Date.now() / 1000);
      const sec = Math.max(0, Math.round(end - j.created_at));
      const badgeCls = j.status === 'done' ? 'ok' : (j.status === 'error' ? 'err' : '');
      const audios = (j.outputs || []).map(o => {
        const q = new URLSearchParams(o).toString();
        const url = `/api/audio?${q}`;
        return `<audio controls preload="metadata" src="${url}"></audio><a class="dl" href="${url}" download="${o.filename}">⬇ Tải ${o.filename}</a>`;
      }).join('');
      const errHtml = j.error ? `<div class="msg show err" style="margin-top:8px">${j.error}</div>` : '';
      return `<div class="job">
        <div class="job-head">
          <div class="job-title">${j.title}</div>
          <span class="badge ${badgeCls}">${statusLabel[j.status] || j.status}</span>
        </div>
        <div class="job-meta">${j.mode.toUpperCase()} · seed ${j.seed} · ${sec}s</div>
        ${audios}${errHtml}
      </div>`;
    }).join('');
  } catch (e) {}
}

checkHealth();
pollJobs();
setInterval(checkHealth, 15000);
setInterval(pollJobs, 3000);
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTML_PAGE


if __name__ == "__main__":
    uvicorn.run(app, host=WEBUI_HOST, port=WEBUI_PORT, log_level="info")

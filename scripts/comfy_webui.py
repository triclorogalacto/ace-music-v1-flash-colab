#!/usr/bin/env python3
"""ACE Studio Web UI (Official ACE-Music V1 Flash workflow on ComfyUI GPU backend).

Features matching the official ACE-Music V1 Flash app, powered by ComfyUI:
  - Persistent Library (uploads + generated songs survive page reloads)
  - Transcribe once with SheetSage2 -> inspect/edit/transpose/retime ABC Score -> reuse forever
  - Inspect & edit Plan YAML + ABC Score before rendering
  - Whole-song generation & batch (1-4 songs) with custom song naming
  - Prefix Retake from timestamp X (keeps 0..Xs audio_codes, regenerates only X..end)
  - Fast Rerender (reuses 100% of audio_codes, skips LM, runs DiT+Decoder only)

Env vars:
  COMFY_URL       (default: http://127.0.0.1:8188)
  WEBUI_HOST      (default: 127.0.0.1)
  WEBUI_PORT      (default: 8000)
  STUDIO_DIR      (default: /content/ace_studio)
  COMFY_AMP_MODE  (display badge, e.g. amp_fp16 / bf16 / fp16_unet)
"""

from __future__ import annotations

import json
import os
import pathlib
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.parse
import uuid
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response

# Import official Apache-2.0 ABC transform tools (sibling file scripts/ace_transpose.py)
_SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
try:
    import ace_transpose  # type: ignore
except Exception:
    ace_transpose = None

COMFY_URL = os.environ.get("COMFY_URL", "http://127.0.0.1:8188").rstrip("/")
WEBUI_HOST = os.environ.get("WEBUI_HOST", "127.0.0.1")
WEBUI_PORT = int(os.environ.get("WEBUI_PORT", "8000"))
COMFY_AMP_MODE = os.environ.get("COMFY_AMP_MODE", "amp_fp16")
STUDIO_DIR = pathlib.Path(os.environ.get("STUDIO_DIR", "/content/ace_studio"))
STATES_DIR = STUDIO_DIR / "states"
TRANS_DIR = STUDIO_DIR / "transcriptions"
PLANS_DIR = STUDIO_DIR / "plans"
LIBRARY_FILE = STUDIO_DIR / "library.json"

for _d in (STUDIO_DIR, STATES_DIR, TRANS_DIR, PLANS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="ACE Studio · ComfyUI Backend")


# ---------------------------------------------------------------------------
# Persistent Library Storage
# ---------------------------------------------------------------------------
def _load_library() -> dict[str, Any]:
    if LIBRARY_FILE.is_file():
        try:
            data = json.loads(LIBRARY_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("uploads", {})
                data.setdefault("songs", {})
                data.setdefault("plan_jobs", {})
                return data
        except Exception:
            pass
    return {"uploads": {}, "songs": {}, "plan_jobs": {}}


def _save_library(data: dict[str, Any]) -> None:
    tmp = LIBRARY_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(LIBRARY_FILE)


LIB = _load_library()


def _sanitize_title(raw: str) -> str:
    cleaned = re.sub(r"[^\w\-\s\u00C0-\u024F\u1E00-\u1EFF]", "", (raw or "").strip())
    cleaned = re.sub(r"\s+", "_", cleaned).strip("_")
    return cleaned[:64] or "ace_music_flash"


def _abc_summary(abc: str) -> dict[str, Any]:
    text = (abc or "").strip()
    if not text:
        return {"bars": 0, "sections": [], "bpm": None, "key": None, "meter": None}
    sections = [ln.strip().lstrip("%").strip() for ln in text.splitlines() if ln.strip().startswith("%")]
    mq = re.search(r"^Q:\s*(?:(\d+)/(\d+)\s*=\s*)?(\d+(?:\.\d+)?)\s*$", text, re.M)
    bpm = None
    if mq:
        val = float(mq[3]) * (4 * int(mq[1]) / int(mq[2]) if mq[1] else 1)
        bpm = int(val) if val.is_integer() else round(val, 1)
    mk = re.search(r"^K:\s*([^\n]+)$", text, re.M)
    mm_ = re.search(r"^M:\s*([^\n]+)$", text, re.M)
    return {
        "bars": text.count("|"),
        "sections": sections[:24],
        "bpm": bpm,
        "key": mk.group(1).strip() if mk else None,
        "meter": mm_.group(1).strip() if mm_ else None,
    }


def _probe_audio_seconds(raw: bytes, ext: str) -> float | None:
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
            import av  # type: ignore

            with av.open(tmp_path) as container:
                if container.duration:
                    return round(float(container.duration) / 1_000_000.0, 2)
        except Exception:
            pass
        try:
            import torchaudio  # type: ignore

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


def _resolve_duration(raw: str | float | None) -> tuple[float, bool]:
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


# ---------------------------------------------------------------------------
# ComfyUI HTTP helpers
# ---------------------------------------------------------------------------
async def _comfy_get(path: str, timeout: float = 15.0) -> Any:
    async with httpx.AsyncClient(timeout=timeout) as client:
        r = await client.get(f"{COMFY_URL}{path}")
        r.raise_for_status()
        return r.json()


async def _comfy_post(path: str, payload: dict[str, Any], timeout: float = 30.0) -> Any:
    async with httpx.AsyncClient(timeout=timeout) as client:
        r = await client.post(f"{COMFY_URL}{path}", json=payload)
        if r.status_code >= 400:
            raise HTTPException(status_code=502, detail=f"ComfyUI từ chối yêu cầu: {r.text[:1000]}")
        return r.json()


async def _detect_models() -> dict[str, Any]:
    ckpts: list[str] = []
    encs: list[str] = []
    bridge_ready = False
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
    try:
        info = await _comfy_get("/object_info/AceStudioStreamingDiT", timeout=10.0)
        bridge_ready = "AceStudioStreamingDiT" in info
    except Exception:
        pass

    ace_ckpt = next((c for c in ckpts if "ace_music" in c.lower()), "ace_music_v1_flash_int8_convrot.safetensors")
    ss2 = next((e for e in encs if "sheetsage" in e.lower()), "sheetsage2_bf16.safetensors")
    return {
        "ace_ckpt": ace_ckpt,
        "sheetsage2": ss2,
        "bridge_ready": bridge_ready,
        "all_ckpts": ckpts,
        "all_encoders": encs,
    }


def _save_audio_inputs(prefix: str, out_format: str) -> dict[str, Any]:
    fmt = out_format if out_format in ("mp3", "flac", "opus") else "mp3"
    extra = {"format.quality": "V0"} if fmt == "mp3" else ({"format.quality": "128k"} if fmt == "opus" else {})
    return {"audio": ["11", 0], "filename_prefix": prefix, "format": fmt, **extra}


def _build_transcribe_graph(sheetsage2: str, audio_filename: str, mode: str, output_path: str) -> dict[str, Any]:
    return {
        "43": {"class_type": "AudioEncoderLoader", "inputs": {"audio_encoder_name": sheetsage2}},
        "45": {"class_type": "LoadAudio", "inputs": {"audio": audio_filename}},
        "41": {
            "class_type": "SheetSage2AudioToABC",
            "inputs": {
                "audio_encoder": ["43", 0],
                "audio": ["45", 0],
                "mode": "melody" if mode == "melody" else "full",
            },
        },
        "42": {
            "class_type": "AceStudioSaveText",
            "inputs": {"text": ["41", 0], "output_path": output_path},
        },
    }


def _build_plan_graph(
    *,
    ace_ckpt: str,
    caption: str,
    lyrics: str,
    abc: str,
    plan: str,
    duration: float,
    auto_duration: bool,
    seed: int,
    generate_abc: bool,
    save_path: str,
) -> dict[str, Any]:
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ace_ckpt}},
        "6": {
            "class_type": "AceStudioPlanOnly",
            "inputs": {
                "clip": ["1", 1],
                "caption": caption,
                "lyrics": lyrics,
                "duration": float(duration),
                "auto_duration": bool(auto_duration),
                "seed": int(seed),
                "generate_abc": bool(generate_abc),
                "save_path": save_path,
                "abc": abc or "",
                "plan": plan or "",
            },
        },
    }


def _build_song_graph(
    *,
    ace_ckpt: str,
    title: str,
    caption: str,
    lyrics: str,
    plan: str,
    abc: str,
    duration: float,
    auto_duration: bool,
    seed: int,
    steps: int,
    sampler: str,
    streaming: bool,
    use_abc: bool,
    out_format: str,
    mode: str,
    retake_at: float,
    source_codes_path: str,
    save_state_path: str,
) -> dict[str, Any]:
    prefix = f"audio/{_sanitize_title(title)}"
    eff_sampler = sampler if sampler in ("midpoint", "ab3", "euler") else "midpoint"
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ace_ckpt}},
        "7": {
            "class_type": "AceStudioGenerateMusic",
            "inputs": {
                "clip": ["1", 1],
                "caption": caption,
                "lyrics": lyrics,
                "duration": float(duration),
                "auto_duration": bool(auto_duration),
                "seed": int(seed),
                "use_abc": bool(use_abc or bool((abc or "").strip())),
                "mode": mode,
                "retake_at": float(retake_at),
                "source_codes_path": source_codes_path or "",
                "save_state_path": save_state_path,
                "plan": plan or "",
                "abc": abc or "",
            },
        },
        "10": {
            "class_type": "AceStudioStreamingDiT",
            "inputs": {
                "model": ["1", 0],
                "conditioning": ["7", 0],
                "seed": int(seed),
                "steps": max(1, min(100, int(steps))),
                "sampler": eff_sampler,
                "streaming": bool(streaming),
                "redo": 16,
            },
        },
        "11": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["10", 0], "vae": ["1", 2]}},
        "13": {"class_type": "SaveAudioAdvanced", "inputs": _save_audio_inputs(prefix, out_format)},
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


def _extract_error(status: dict[str, Any]) -> str:
    err_text = "Lỗi thực thi ComfyUI."
    for m in status.get("messages") or []:
        if isinstance(m, list) and len(m) >= 2 and m[0] == "execution_error":
            d = m[1] if isinstance(m[1], dict) else {}
            err_text = f"{d.get('node_type', '')}: {d.get('exception_message', err_text)}"
    return err_text


async def _sync_library_status() -> None:
    running: set[str] = set()
    pending: set[str] = set()
    try:
        q = await _comfy_get("/queue", timeout=5.0)
        for item in q.get("queue_running") or []:
            if len(item) > 1:
                running.add(item[1])
        for item in q.get("queue_pending") or []:
            if len(item) > 1:
                pending.add(item[1])
    except Exception:
        pass

    dirty = False

    # Sync uploads (SheetSage2 transcription jobs)
    for up in LIB["uploads"].values():
        if up.get("transcribe_status") not in ("queued", "running"):
            continue
        pid = up.get("transcribe_prompt_id")
        if not pid:
            continue
        if pid in running and up["transcribe_status"] != "running":
            up["transcribe_status"] = "running"
            dirty = True
        elif pid in pending and up["transcribe_status"] != "queued":
            up["transcribe_status"] = "queued"
            dirty = True
        try:
            hist = await _comfy_get(f"/history/{pid}", timeout=5.0)
            if pid in hist:
                item = hist[pid]
                st = item.get("status") or {}
                if st.get("status_str") == "error":
                    up["transcribe_status"] = "error"
                    up["transcribe_error"] = _extract_error(st)
                    dirty = True
                elif st.get("completed") or item.get("outputs"):
                    abc_text = ""
                    out_p = up.get("transcribe_path")
                    if out_p and pathlib.Path(out_p).is_file():
                        saved = json.loads(pathlib.Path(out_p).read_text(encoding="utf-8"))
                        abc_text = saved.get("text") or ""
                    if not abc_text:
                        for node_out in (item.get("outputs") or {}).values():
                            if node_out.get("text"):
                                abc_text = str(node_out["text"][0])
                                break
                    up["abc"] = abc_text
                    up["abc_summary"] = _abc_summary(abc_text)
                    up["transcribe_status"] = "done"
                    up["transcribe_error"] = None
                    dirty = True
        except Exception:
            pass

    # Sync plan-only jobs
    for pj in LIB["plan_jobs"].values():
        if pj.get("status") not in ("queued", "running"):
            continue
        pid = pj.get("prompt_id")
        if not pid:
            continue
        if pid in running:
            pj["status"] = "running"
            dirty = True
        try:
            hist = await _comfy_get(f"/history/{pid}", timeout=5.0)
            if pid in hist:
                item = hist[pid]
                st = item.get("status") or {}
                if st.get("status_str") == "error":
                    pj["status"] = "error"
                    pj["error"] = _extract_error(st)
                    dirty = True
                elif st.get("completed") or item.get("outputs"):
                    sp = pj.get("save_path")
                    if sp and pathlib.Path(sp).is_file():
                        saved = json.loads(pathlib.Path(sp).read_text(encoding="utf-8"))
                        pj["plan"] = saved.get("plan") or ""
                        pj["abc"] = saved.get("abc") or ""
                        pj["meta"] = saved.get("meta") or {}
                    pj["status"] = "done"
                    dirty = True
        except Exception:
            pass

    # Sync generated songs
    for song in LIB["songs"].values():
        if song.get("status") in ("done", "error"):
            continue
        pid = song.get("prompt_id")
        if not pid:
            continue
        if pid in running and song["status"] != "running":
            song["status"] = "running"
            dirty = True
        elif pid in pending and song["status"] != "queued":
            song["status"] = "queued"
            dirty = True
        try:
            hist = await _comfy_get(f"/history/{pid}", timeout=5.0)
            if pid in hist:
                item = hist[pid]
                st = item.get("status") or {}
                if st.get("status_str") == "error":
                    song["status"] = "error"
                    song["finished_at"] = time.time()
                    song["error"] = _extract_error(st)
                    dirty = True
                else:
                    outs = _extract_audio_outputs(item)
                    if outs or st.get("completed"):
                        song["status"] = "done"
                        song["finished_at"] = time.time()
                        song["outputs"] = outs
                        sp = song.get("state_path")
                        if sp and pathlib.Path(sp).is_file():
                            saved = json.loads(pathlib.Path(sp).read_text(encoding="utf-8"))
                            song["plan"] = saved.get("plan") or song.get("plan") or ""
                            song["abc"] = saved.get("abc") or song.get("abc") or ""
                            song["abc_summary"] = _abc_summary(song["abc"])
                            song["meta"] = saved.get("meta") or {}
                            song["duration_seconds"] = saved.get("duration_seconds")
                            song["has_codes"] = bool(saved.get("audio_codes"))
                        dirty = True
        except Exception:
            pass

    if dirty:
        _save_library(LIB)


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------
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
            "bridge_ready": models["bridge_ready"],
            "device": (stats.get("devices") or [{}])[0].get("name", "unknown"),
        }
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=503)


@app.get("/api/library")
async def get_library():
    await _sync_library_status()
    uploads = sorted(LIB["uploads"].values(), key=lambda x: x.get("created_at", 0), reverse=True)
    songs = sorted(LIB["songs"].values(), key=lambda x: x.get("created_at", 0), reverse=True)
    return {"uploads": uploads, "songs": songs}


@app.post("/api/uploads")
async def create_upload(
    audio_file: UploadFile = File(...),
    auto_transcribe: bool = Form(True),
    sheetsage_mode: str = Form("full"),
):
    raw = await audio_file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="File âm thanh trống.")
    orig_name = audio_file.filename or "reference.mp3"
    ext = os.path.splitext(orig_name)[1] or ".mp3"
    seconds = _probe_audio_seconds(raw, ext)
    upload_id = uuid.uuid4().hex[:12]
    comfy_upload_name = f"ref_{upload_id}{ext}"

    async with httpx.AsyncClient(timeout=120.0) as client:
        up = await client.post(
            f"{COMFY_URL}/upload/image",
            files={"image": (comfy_upload_name, raw, audio_file.content_type or "audio/mpeg")},
            data={"overwrite": "true"},
        )
        if up.status_code >= 400:
            raise HTTPException(status_code=502, detail=f"Lỗi upload lên ComfyUI: {up.text[:400]}")
        up_json = up.json()
        comfy_name = up_json.get("name", comfy_upload_name)
        if up_json.get("subfolder"):
            comfy_name = f"{up_json['subfolder']}/{comfy_name}"

    record: dict[str, Any] = {
        "id": upload_id,
        "title": os.path.splitext(orig_name)[0],
        "filename": orig_name,
        "comfy_name": comfy_name,
        "seconds": seconds,
        "sheetsage_mode": "melody" if sheetsage_mode == "melody" else "full",
        "abc": "",
        "abc_summary": _abc_summary(""),
        "transcribe_status": "idle",
        "transcribe_prompt_id": None,
        "transcribe_path": str(TRANS_DIR / f"{upload_id}.json"),
        "transcribe_error": None,
        "created_at": time.time(),
    }
    LIB["uploads"][upload_id] = record
    _save_library(LIB)

    if auto_transcribe:
        await _queue_transcribe(record, record["sheetsage_mode"])
    return {"ok": True, "upload": record}


async def _queue_transcribe(record: dict[str, Any], mode: str) -> None:
    models = await _detect_models()
    if not models["bridge_ready"]:
        raise HTTPException(status_code=503, detail="Thiếu ace_studio_bridge trong ComfyUI. Hãy chạy lại Bước 4.")
    out_path = str(TRANS_DIR / f"{record['id']}.json")
    graph = _build_transcribe_graph(str(models["sheetsage2"]), record["comfy_name"], mode, out_path)
    data = await _comfy_post("/prompt", {"prompt": graph, "client_id": uuid.uuid4().hex})
    record["sheetsage_mode"] = "melody" if mode == "melody" else "full"
    record["transcribe_status"] = "queued"
    record["transcribe_prompt_id"] = data.get("prompt_id")
    record["transcribe_path"] = out_path
    record["transcribe_error"] = None
    _save_library(LIB)


@app.post("/api/uploads/{upload_id}/transcribe")
async def transcribe_upload(upload_id: str, sheetsage_mode: str = Form("full")):
    record = LIB["uploads"].get(upload_id)
    if not record:
        raise HTTPException(status_code=404, detail="Không tìm thấy file nhạc gốc.")
    await _queue_transcribe(record, sheetsage_mode)
    return {"ok": True, "upload": record}


@app.delete("/api/uploads/{upload_id}")
async def delete_upload(upload_id: str):
    LIB["uploads"].pop(upload_id, None)
    _save_library(LIB)
    return {"ok": True}


@app.post("/api/abc/transform")
async def transform_abc(
    abc: str = Form(...),
    semitones: int = Form(0),
    octaves: int = Form(0),
    target_bpm: str = Form(""),
    remove_chords: bool = Form(False),
    make_instrumental: bool = Form(False),
):
    if ace_transpose is None:
        raise HTTPException(status_code=500, detail="Thiếu module ace_transpose.py.")
    score = (abc or "").strip()
    if not score:
        raise HTTPException(status_code=400, detail="Bản nhạc ABC đang trống.")
    if semitones:
        score = ace_transpose.transpose(score, max(-12, min(12, int(semitones))))
    if octaves:
        score = ace_transpose.shift_vocal(score, max(-2, min(2, int(octaves))))
    faster = 1.0
    if (target_bpm or "").strip():
        bpm_val = float(target_bpm.strip())
        if not 30 <= bpm_val <= 300:
            raise HTTPException(status_code=400, detail="BPM phải nằm trong khoảng 30–300.")
        score, faster = ace_transpose.retime(score, bpm_val)
    if remove_chords:
        score = ace_transpose.melody_only(score)
    if make_instrumental:
        score = ace_transpose.instrumental(score)
    return {"ok": True, "abc": score, "faster": faster, "summary": _abc_summary(score)}


def _resolve_cover_duration(
    source_upload: dict[str, Any] | None,
    eff_abc: str,
    max_dur: float,
    is_auto: bool,
) -> tuple[float, bool]:
    """Use exact source audio duration for Cover when user left duration blank, scaling if ABC BPM was retimed."""
    if not (is_auto and source_upload and source_upload.get("seconds")):
        return max_dur, is_auto
    sec = float(source_upload["seconds"])
    orig_bpm = _abc_summary(source_upload.get("abc") or "").get("bpm")
    cur_bpm = _abc_summary(eff_abc).get("bpm")
    if orig_bpm and cur_bpm and orig_bpm > 0 and cur_bpm > 0 and abs(cur_bpm - orig_bpm) >= 0.5:
        sec = round(sec * (orig_bpm / cur_bpm), 2)
    return max(5.0, min(599.96, sec)), False


@app.post("/api/plan")
async def generate_plan_only(
    caption: str = Form(...),
    lyrics: str = Form(""),
    abc: str = Form(""),
    plan: str = Form(""),
    upload_id: str = Form(""),
    duration: str = Form(""),
    seed: int = Form(-1),
    generate_abc: bool = Form(True),
):
    if seed < 0:
        seed = random.randint(1, 2**31 - 1)
    max_dur, is_auto = _resolve_duration(duration)
    eff_abc = (abc or "").strip()
    source_upload = LIB["uploads"].get(upload_id) if upload_id else None
    if source_upload and not eff_abc:
        eff_abc = (source_upload.get("abc") or "").strip()
    max_dur, is_auto = _resolve_cover_duration(source_upload, eff_abc, max_dur, is_auto)
    models = await _detect_models()
    if not models["bridge_ready"]:
        raise HTTPException(status_code=503, detail="Thiếu ace_studio_bridge trong ComfyUI.")
    jid = uuid.uuid4().hex[:12]
    save_path = str(PLANS_DIR / f"{jid}.json")
    graph = _build_plan_graph(
        ace_ckpt=str(models["ace_ckpt"]),
        caption=caption,
        lyrics=lyrics,
        abc=eff_abc,
        plan=plan,
        duration=max_dur,
        auto_duration=is_auto,
        seed=seed,
        generate_abc=bool(generate_abc),
        save_path=save_path,
    )
    data = await _comfy_post("/prompt", {"prompt": graph, "client_id": uuid.uuid4().hex})
    pj = {
        "id": jid,
        "prompt_id": data.get("prompt_id"),
        "save_path": save_path,
        "status": "queued",
        "plan": "",
        "abc": "",
        "meta": {},
        "error": None,
        "seed": seed,
        "created_at": time.time(),
    }
    LIB["plan_jobs"][jid] = pj
    _save_library(LIB)
    return {"ok": True, "plan_job": pj}


@app.get("/api/plan/{job_id}")
async def get_plan_job(job_id: str):
    await _sync_library_status()
    pj = LIB["plan_jobs"].get(job_id)
    if not pj:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ Plan.")
    return {"ok": True, "plan_job": pj, "abc_summary": _abc_summary(pj.get("abc") or "")}


@app.post("/api/songs")
async def create_songs(
    title: str = Form(""),
    caption: str = Form(...),
    lyrics: str = Form(""),
    plan: str = Form(""),
    abc: str = Form(""),
    upload_id: str = Form(""),
    duration: str = Form(""),
    seed: int = Form(-1),
    steps: int = Form(16),
    sampler: str = Form("midpoint"),
    streaming: bool = Form(True),
    use_abc: bool = Form(True),
    out_format: str = Form("mp3"),
    batch: int = Form(1),
):
    models = await _detect_models()
    if not models["bridge_ready"]:
        raise HTTPException(status_code=503, detail="Thiếu ace_studio_bridge trong ComfyUI. Hãy chạy lại Bước 4.")

    max_dur, is_auto = _resolve_duration(duration)
    eff_abc = (abc or "").strip()
    source_upload = LIB["uploads"].get(upload_id) if upload_id else None
    if source_upload:
        if not eff_abc:
            eff_abc = (source_upload.get("abc") or "").strip()
            if not eff_abc:
                raise HTTPException(
                    status_code=400,
                    detail="Bài gốc chưa được chép nhạc ABC. Hãy bấm 'Chép nhạc (SheetSage2)' ở Thư viện gốc trước.",
                )
        max_dur, is_auto = _resolve_cover_duration(source_upload, eff_abc, max_dur, is_auto)

    n_batch = max(1, min(4, int(batch)))
    base_seed = random.randint(1, 2**31 - 1) if seed < 0 else int(seed)
    base_title = (title or "").strip() or (
        f"Cover {source_upload['title']}" if source_upload else f"Bài hát {time.strftime('%H:%M:%S')}"
    )
    is_cover = bool(eff_abc)
    created: list[dict[str, Any]] = []

    for idx in range(n_batch):
        song_id = uuid.uuid4().hex[:12]
        song_seed = base_seed + idx
        song_title = f"{base_title} ({idx + 1})" if n_batch > 1 else base_title
        state_path = str(STATES_DIR / f"{song_id}.json")
        graph = _build_song_graph(
            ace_ckpt=str(models["ace_ckpt"]),
            title=song_title,
            caption=caption,
            lyrics=lyrics,
            plan=plan,
            abc=eff_abc,
            duration=max_dur,
            auto_duration=is_auto,
            seed=song_seed,
            steps=max(1, min(100, int(steps))),
            sampler=sampler,
            streaming=bool(streaming),
            use_abc=bool(use_abc or is_cover),
            out_format=out_format,
            mode="generate",
            retake_at=0.0,
            source_codes_path="",
            save_state_path=state_path,
        )
        data = await _comfy_post("/prompt", {"prompt": graph, "client_id": uuid.uuid4().hex})
        rec = {
            "id": song_id,
            "prompt_id": data.get("prompt_id"),
            "mode": "cover" if is_cover else "t2m",
            "title": song_title,
            "caption": caption,
            "lyrics": lyrics,
            "plan": plan,
            "abc": eff_abc,
            "abc_summary": _abc_summary(eff_abc),
            "duration_requested": None if is_auto else max_dur,
            "duration_seconds": None,
            "seed": song_seed,
            "steps": int(steps),
            "sampler": sampler,
            "streaming": bool(streaming),
            "out_format": out_format,
            "state_path": state_path,
            "has_codes": False,
            "parent_id": None,
            "retake_at": None,
            "status": "queued",
            "outputs": [],
            "error": None,
            "meta": {},
            "created_at": time.time(),
            "finished_at": None,
        }
        LIB["songs"][song_id] = rec
        created.append(rec)

    _save_library(LIB)
    return {"ok": True, "songs": created}


@app.post("/api/songs/{song_id}/retake")
async def retake_song(
    song_id: str,
    retake_at: float = Form(...),
    title: str = Form(""),
    caption: str = Form(""),
    lyrics: str = Form(""),
    plan: str = Form(""),
    abc: str = Form(""),
    duration: str = Form(""),
    seed: int = Form(-1),
    steps: int = Form(16),
    sampler: str = Form("midpoint"),
    streaming: bool = Form(True),
    out_format: str = Form("mp3"),
):
    parent = LIB["songs"].get(song_id)
    if not parent:
        raise HTTPException(status_code=404, detail="Không tìm thấy bài hát gốc.")
    src_state = parent.get("state_path") or ""
    if not src_state or not pathlib.Path(src_state).is_file():
        raise HTTPException(status_code=400, detail="Bài này chưa có audio_codes để Retake.")

    models = await _detect_models()
    new_id = uuid.uuid4().hex[:12]
    new_seed = random.randint(1, 2**31 - 1) if seed < 0 else int(seed)
    new_title = (title or "").strip() or f"{parent['title']} (Retake @{int(retake_at)}s)"
    eff_caption = (caption or "").strip() or parent.get("caption") or ""
    eff_lyrics = lyrics if lyrics.strip() else (parent.get("lyrics") or "")
    eff_plan = (plan or "").strip() or (parent.get("plan") or "")
    eff_abc = (abc or "").strip() or (parent.get("abc") or "")
    max_dur, is_auto = _resolve_duration(duration)
    if is_auto and parent.get("duration_requested"):
        max_dur = float(parent["duration_requested"])
        is_auto = False

    state_path = str(STATES_DIR / f"{new_id}.json")
    graph = _build_song_graph(
        ace_ckpt=str(models["ace_ckpt"]),
        title=new_title,
        caption=eff_caption,
        lyrics=eff_lyrics,
        plan=eff_plan,
        abc=eff_abc,
        duration=max_dur,
        auto_duration=is_auto,
        seed=new_seed,
        steps=max(1, min(100, int(steps))),
        sampler=sampler,
        streaming=bool(streaming),
        use_abc=bool(eff_abc),
        out_format=out_format,
        mode="retake",
        retake_at=max(0.0, float(retake_at)),
        source_codes_path=src_state,
        save_state_path=state_path,
    )
    data = await _comfy_post("/prompt", {"prompt": graph, "client_id": uuid.uuid4().hex})
    rec = {
        "id": new_id,
        "prompt_id": data.get("prompt_id"),
        "mode": "retake",
        "title": new_title,
        "caption": eff_caption,
        "lyrics": eff_lyrics,
        "plan": eff_plan,
        "abc": eff_abc,
        "abc_summary": _abc_summary(eff_abc),
        "duration_requested": None if is_auto else max_dur,
        "duration_seconds": None,
        "seed": new_seed,
        "steps": int(steps),
        "sampler": sampler,
        "streaming": bool(streaming),
        "out_format": out_format,
        "state_path": state_path,
        "has_codes": False,
        "parent_id": song_id,
        "retake_at": float(retake_at),
        "status": "queued",
        "outputs": [],
        "error": None,
        "meta": {},
        "created_at": time.time(),
        "finished_at": None,
    }
    LIB["songs"][new_id] = rec
    _save_library(LIB)
    return {"ok": True, "song": rec}


@app.post("/api/songs/{song_id}/rerender")
async def rerender_song(
    song_id: str,
    title: str = Form(""),
    caption: str = Form(""),
    lyrics: str = Form(""),
    seed: int = Form(-1),
    steps: int = Form(16),
    sampler: str = Form("midpoint"),
    streaming: bool = Form(True),
    out_format: str = Form("mp3"),
):
    parent = LIB["songs"].get(song_id)
    if not parent:
        raise HTTPException(status_code=404, detail="Không tìm thấy bài hát gốc.")
    src_state = parent.get("state_path") or ""
    if not src_state or not pathlib.Path(src_state).is_file():
        raise HTTPException(status_code=400, detail="Bài này chưa có audio_codes để Rerender.")

    models = await _detect_models()
    new_id = uuid.uuid4().hex[:12]
    new_seed = random.randint(1, 2**31 - 1) if seed < 0 else int(seed)
    new_title = (title or "").strip() or f"{parent['title']} (Rerender)"
    eff_caption = (caption or "").strip() or parent.get("caption") or ""
    eff_lyrics = lyrics if lyrics.strip() else (parent.get("lyrics") or "")
    eff_plan = parent.get("plan") or ""
    eff_abc = parent.get("abc") or ""
    state_path = str(STATES_DIR / f"{new_id}.json")

    graph = _build_song_graph(
        ace_ckpt=str(models["ace_ckpt"]),
        title=new_title,
        caption=eff_caption,
        lyrics=eff_lyrics,
        plan=eff_plan,
        abc=eff_abc,
        duration=float(parent.get("duration_seconds") or 600.0),
        auto_duration=True,
        seed=new_seed,
        steps=max(1, min(100, int(steps))),
        sampler=sampler,
        streaming=bool(streaming),
        use_abc=bool(eff_abc),
        out_format=out_format,
        mode="rerender",
        retake_at=0.0,
        source_codes_path=src_state,
        save_state_path=state_path,
    )
    data = await _comfy_post("/prompt", {"prompt": graph, "client_id": uuid.uuid4().hex})
    rec = {
        "id": new_id,
        "prompt_id": data.get("prompt_id"),
        "mode": "rerender",
        "title": new_title,
        "caption": eff_caption,
        "lyrics": eff_lyrics,
        "plan": eff_plan,
        "abc": eff_abc,
        "abc_summary": _abc_summary(eff_abc),
        "duration_requested": parent.get("duration_seconds"),
        "duration_seconds": parent.get("duration_seconds"),
        "seed": new_seed,
        "steps": int(steps),
        "sampler": sampler,
        "streaming": bool(streaming),
        "out_format": out_format,
        "state_path": state_path,
        "has_codes": False,
        "parent_id": song_id,
        "retake_at": None,
        "status": "queued",
        "outputs": [],
        "error": None,
        "meta": {},
        "created_at": time.time(),
        "finished_at": None,
    }
    LIB["songs"][new_id] = rec
    _save_library(LIB)
    return {"ok": True, "song": rec}


@app.delete("/api/songs/{song_id}")
async def delete_song(song_id: str):
    song = LIB["songs"].pop(song_id, None)
    if song and song.get("state_path"):
        try:
            os.unlink(song["state_path"])
        except OSError:
            pass
    _save_library(LIB)
    return {"ok": True}


@app.post("/api/interrupt")
async def interrupt():
    async with httpx.AsyncClient(timeout=10.0) as client:
        r = await client.post(f"{COMFY_URL}/interrupt")
        return {"ok": r.status_code < 400}


@app.get("/api/audio")
async def get_audio(filename: str, subfolder: str = "", type: str = "output"):
    params = urllib.parse.urlencode({"filename": filename, "subfolder": subfolder, "type": type})
    async with httpx.AsyncClient(timeout=60.0) as client:
        r = await client.get(f"{COMFY_URL}/api/view?{params}")
        if r.status_code == 404:
            r = await client.get(f"{COMFY_URL}/view?{params}")
        if r.status_code >= 400:
            raise HTTPException(status_code=r.status_code, detail="Không tải được file âm thanh.")
        media = r.headers.get("content-type", "audio/mpeg")
        return Response(content=r.content, media_type=media)


# ---------------------------------------------------------------------------
# Mobile-first Official-style ACE Studio Frontend (iPhone Safari friendly)
# ---------------------------------------------------------------------------
HTML_PAGE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>ACE Studio · ComfyUI Backend</title>
<style>
  :root {
    --bg: #0b0c10;
    --card: #151821;
    --card2: #1c202c;
    --border: #282d3b;
    --text: #f3f4f6;
    --muted: #9ca3af;
    --accent: #3b82f6;
    --ok: #10b981;
    --warn: #f59e0b;
    --danger: #ef4444;
    --radius: 14px;
  }
  * { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
  body {
    margin: 0; padding: 12px 12px 56px;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 15px; line-height: 1.45;
  }
  .wrap { max-width: 720px; margin: 0 auto; }
  header { display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 12px; }
  .brand { font-size: 18px; font-weight: 800; letter-spacing: -0.02em; }
  .sub { font-size: 12px; color: var(--muted); }
  .badge {
    font-size: 11px; font-weight: 700; padding: 4px 9px; border-radius: 999px;
    background: #1e293b; color: #93c5fd; border: 1px solid #334155; white-space: nowrap;
  }
  .badge.ok { color: #6ee7b7; border-color: #065f46; background: #052e22; }
  .badge.err { color: #fca5a5; border-color: #7f1d1d; background: #2b0f0f; }
  .badge.warn { color: #fcd34d; border-color: #78350f; background: #2b1d07; }
  .tabs {
    display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 6px;
    background: var(--card); padding: 5px; border-radius: var(--radius);
    border: 1px solid var(--border); margin-bottom: 12px;
  }
  .tab {
    border: 0; border-radius: 10px; padding: 10px 6px; font-size: 14px; font-weight: 700;
    background: transparent; color: var(--muted); cursor: pointer;
  }
  .tab.active { background: var(--accent); color: #fff; }
  .card {
    background: var(--card); border: 1px solid var(--border);
    border-radius: var(--radius); padding: 14px; margin-bottom: 12px;
  }
  label { display: block; font-size: 12px; color: var(--muted); margin: 10px 0 4px; font-weight: 700; }
  label:first-child { margin-top: 0; }
  input[type=text], input[type=number], textarea, select, input[type=file] {
    width: 100%; padding: 10px 11px; border-radius: 10px;
    border: 1px solid var(--border); background: #0e1017; color: var(--text);
    font-size: 15px; outline: none;
  }
  textarea { min-height: 82px; resize: vertical; font-family: inherit; }
  textarea.lyrics { min-height: 132px; }
  textarea.mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12.5px; min-height: 120px; }
  .row { display: grid; grid-template-columns: 1fr 1fr; gap: 9px; }
  .row3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 8px; }
  .btn {
    width: 100%; margin-top: 12px; padding: 12px; border: 0; border-radius: 11px;
    background: var(--accent); color: #fff; font-size: 15px; font-weight: 700; cursor: pointer;
  }
  .btn.sec { background: var(--card2); border: 1px solid var(--border); color: var(--text); }
  .btn.ok { background: #059669; }
  .btn.sm { width: auto; margin-top: 0; padding: 7px 11px; font-size: 13px; border-radius: 9px; }
  .btn.danger { background: #2b0f0f; color: #fca5a5; border: 1px solid #7f1d1d; }
  .btn:disabled { opacity: 0.5; }
  .actions { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
  .check { display: flex; align-items: center; gap: 8px; margin-top: 8px; font-size: 13.5px; }
  .check input { width: 17px; height: 17px; accent-color: var(--accent); }
  details {
    margin-top: 12px; background: #10131b; border: 1px solid var(--border);
    border-radius: 11px; padding: 10px 12px;
  }
  summary { font-weight: 700; font-size: 14px; cursor: pointer; color: #cbd5e1; }
  .msg {
    margin-top: 10px; padding: 9px 11px; border-radius: 10px; font-size: 13.5px;
    background: #111827; border: 1px solid var(--border); display: none; word-break: break-word;
  }
  .msg.show { display: block; }
  .msg.err { border-color: #7f1d1d; color: #fca5a5; background: #2b0f0f; }
  .msg.ok { border-color: #065f46; color: #6ee7b7; background: #052e22; }
  .item { border-top: 1px solid var(--border); padding-top: 12px; margin-top: 12px; }
  .item:first-child { border-top: 0; padding-top: 0; margin-top: 0; }
  .head { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
  .title { font-weight: 700; font-size: 15px; word-break: break-word; }
  .meta { font-size: 12px; color: var(--muted); margin-top: 3px; }
  .pills { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 6px; }
  .pill { font-size: 11px; padding: 2px 7px; border-radius: 6px; background: #1e2433; color: #cbd5e1; }
  audio { width: 100%; margin-top: 8px; }
  .dl { display: inline-block; font-size: 13px; color: #93c5fd; text-decoration: none; font-weight: 600; }
  .hidden { display: none; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <div class="brand">ACE Studio</div>
      <div class="sub" id="sub">ComfyUI Backend · đang kết nối…</div>
    </div>
    <span class="badge" id="statusBadge">Đang kiểm tra</span>
  </header>

  <div class="tabs">
    <button class="tab active" data-tab="create">Tạo / Cover</button>
    <button class="tab" data-tab="refs">Nhạc gốc (<span id="refCount">0</span>)</button>
    <button class="tab" data-tab="songs">Thư viện (<span id="songCount">0</span>)</button>
  </div>

  <!-- TAB 1: CREATE / COVER -->
  <div id="tab-create">
    <div class="card">
      <form id="form-create">
        <label>Tên bài hát (tự đánh số khi tạo Batch)</label>
        <input type="text" name="title" id="c-title" placeholder="VD: Khach Moi (Acoustic)">

        <label>Nhạc gốc Cover (chọn từ Thư viện Nhạc gốc — để trống nếu tạo T2M)</label>
        <select name="upload_id" id="c-upload">
          <option value="">— Không dùng nhạc gốc (Tạo nhạc T2M) —</option>
        </select>

        <label>Mô tả phong cách (Caption)</label>
        <textarea name="caption" id="c-caption" required placeholder="Vietnamese acoustic ballad, warm clear male vocal, fingerpicked guitar, soft piano, intimate clean mix"></textarea>

        <label>Lời bài hát (Lyrics — để trống nếu làm nhạc không lời)</label>
        <textarea name="lyrics" id="c-lyrics" class="lyrics" placeholder="[Verse 1]&#10;...&#10;&#10;[Chorus]&#10;..."></textarea>

        <details id="sec-plan-abc">
          <summary>🎼 Plan (YAML) &amp; Bản nhạc ABC (Xem / Sửa / Chuyển tông)</summary>
          <div class="actions">
            <button type="button" class="btn sec sm" id="btnGenPlan">✨ Tạo Plan &amp; ABC trước (~20s)</button>
            <button type="button" class="btn sec sm" id="btnClearPlanAbc">🧹 Xoá Plan &amp; ABC</button>
          </div>
          <div class="msg" id="msg-plan"></div>

          <label>Plan (YAML — để trống để model tự lập theo chuẩn)</label>
          <textarea name="plan" id="c-plan" class="mono" placeholder="bpm: 74&#10;duration: 332&#10;keyscale: A major&#10;language: vi&#10;timesignature: 4"></textarea>

          <label>Bản nhạc ABC Score (dán sẵn hoặc tự nạp từ bài gốc)</label>
          <div class="pills" id="abc-pills"></div>
          <textarea name="abc" id="c-abc" class="mono" placeholder="X:1&#10;M:4/4&#10;Q:1/4=74&#10;K:A&#10;..."></textarea>

          <details style="margin-top:8px">
            <summary>🎚️ Chỉnh sửa ABC nhanh (Đổi tông / Quãng tám / BPM)</summary>
            <div class="row3" style="margin-top:8px">
              <div>
                <label>Tông (semitones)</label>
                <input type="number" id="tr-semi" value="0" min="-12" max="12">
              </div>
              <div>
                <label>Quãng tám giọng</label>
                <input type="number" id="tr-oct" value="0" min="-2" max="2">
              </div>
              <div>
                <label>BPM mới</label>
                <input type="number" id="tr-bpm" value="" min="30" max="300" placeholder="Giữ nguyên">
              </div>
            </div>
            <label class="check"><input type="checkbox" id="tr-nochords"> Bỏ hợp âm (chỉ giữ giai điệu để phối lại tự do)</label>
            <label class="check"><input type="checkbox" id="tr-inst"> Chuyển thành nhạc không lời (Instrumental)</label>
            <button type="button" class="btn sec sm" id="btnApplyTransform" style="margin-top:8px">Áp dụng lên ABC</button>
          </details>
        </details>

        <div class="row">
          <div>
            <label>Thời lượng (giây, trống = Tự động / Bài gốc)</label>
            <input type="number" name="duration" id="c-dur" value="" min="0" max="600" step="0.01" placeholder="Tự động">
          </div>
          <div>
            <label>Số bản tạo cùng lúc (Batch)</label>
            <select name="batch" id="c-batch">
              <option value="1" selected>1 bài</option>
              <option value="2">2 bài</option>
              <option value="3">3 bài</option>
              <option value="4">4 bài</option>
            </select>
          </div>
        </div>
        <div class="row3">
          <div>
            <label>Steps (16)</label>
            <input type="number" name="steps" value="16" min="1" max="100">
          </div>
          <div>
            <label>Sampler</label>
            <select name="sampler">
              <option value="midpoint" selected>midpoint (chính thức)</option>
              <option value="ab3">ab3 (nhanh hơn)</option>
              <option value="euler">euler</option>
            </select>
          </div>
          <div>
            <label>Xuất file</label>
            <select name="out_format">
              <option value="mp3" selected>MP3</option>
              <option value="flac">FLAC</option>
            </select>
          </div>
        </div>
        <div class="row">
          <div>
            <label>Chế độ DiT</label>
            <select name="streaming" id="c-streaming">
              <option value="true" selected>Streaming 768f (chính thức)</option>
              <option value="false">Whole-song (toàn bài 1 lượt)</option>
            </select>
          </div>
          <div>
            <label>Seed (-1 = ngẫu nhiên)</label>
            <input type="number" name="seed" value="-1">
          </div>
        </div>
        <label class="check"><input type="checkbox" name="use_abc" id="c-use-abc" checked> Dùng ABC Score</label>

        <button type="submit" class="btn">🚀 Tạo bài hát</button>
        <div class="msg" id="msg-create"></div>
      </form>
    </div>
  </div>

  <!-- TAB 2: REFERENCE UPLOADS (TRANSCRIBE ONCE) -->
  <div id="tab-refs" class="hidden">
    <div class="card">
      <form id="form-upload">
        <label>Tải file nhạc gốc (.mp3, .wav, .flac, .m4a) — chép SheetSage2 1 lần dùng mãi</label>
        <input type="file" name="audio_file" accept="audio/*" required>
        <div class="row">
          <div>
            <label>Chế độ SheetSage2</label>
            <select name="sheetsage_mode">
              <option value="full" selected>full (giai điệu + hợp âm)</option>
              <option value="melody">melody (chỉ giai điệu)</option>
            </select>
          </div>
          <div style="display:flex;align-items:flex-end;padding-bottom:6px">
            <label class="check" style="margin:0"><input type="checkbox" name="auto_transcribe" checked> Tự chép ABC ngay</label>
          </div>
        </div>
        <button type="submit" class="btn">⬆️ Tải lên &amp; Chép nhạc ABC</button>
        <div class="msg" id="msg-upload"></div>
      </form>
    </div>
    <div class="card">
      <div class="head" style="margin-bottom:8px">
        <div style="font-weight:700">Danh sách nhạc gốc đã lưu</div>
      </div>
      <div id="uploads-list" style="color:var(--muted);font-size:14px">Chưa có bài gốc nào.</div>
    </div>
  </div>

  <!-- TAB 3: SONGS LIBRARY (RETAKE & RERENDER) -->
  <div id="tab-songs" class="hidden">
    <div class="card">
      <div class="head" style="margin-bottom:10px">
        <div style="font-weight:700">Thư viện bài hát &amp; Hàng đợi</div>
        <button class="btn danger sm" id="btnStop" type="button">⏹ Dừng tác vụ</button>
      </div>
      <div id="songs-list" style="color:var(--muted);font-size:14px">Chưa có bài hát nào.</div>
    </div>
  </div>
</div>

<script>
let STATE = { uploads: [], songs: [] };
let ACTIVE_PLAN_JOB = null;

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
}

function showMsg(id, text, kind) {
  const el = document.getElementById(id);
  if (!el) return;
  el.textContent = text;
  el.className = 'msg show ' + (kind || '');
}

function switchTab(name) {
  document.querySelectorAll('.tab').forEach(x => x.classList.toggle('active', x.dataset.tab === name));
  ['create', 'refs', 'songs'].forEach(t => document.getElementById('tab-' + t).classList.toggle('hidden', t !== name));
}
document.querySelectorAll('.tab').forEach(t => t.addEventListener('click', () => switchTab(t.dataset.tab)));

function renderAbcPills(summary) {
  const box = document.getElementById('abc-pills');
  if (!summary || !summary.bars) { box.innerHTML = ''; return; }
  const parts = [];
  if (summary.bpm) parts.push(`BPM ${summary.bpm}`);
  if (summary.key) parts.push(`Key ${summary.key}`);
  if (summary.meter) parts.push(`Nhịp ${summary.meter}`);
  parts.push(`${summary.bars} ô nhịp`);
  if (summary.sections && summary.sections.length) parts.push(summary.sections.join(' → '));
  box.innerHTML = parts.map(p => `<span class="pill">${esc(p)}</span>`).join('');
}

async function checkHealth() {
  try {
    const r = await fetch('/api/health');
    const d = await r.json();
    const b = document.getElementById('statusBadge');
    const sub = document.getElementById('sub');
    if (d.ok) {
      b.textContent = 'AMP: ' + d.amp_mode;
      b.className = d.bridge_ready ? 'badge ok' : 'badge warn';
      sub.textContent = (d.bridge_ready ? 'ACE Studio ↔ ComfyUI · ' : '⚠️ Thiếu bridge · ') + (d.device || 'GPU');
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

async function refreshLibrary() {
  try {
    const r = await fetch('/api/library');
    const d = await r.json();
    STATE = d;
    document.getElementById('refCount').textContent = d.uploads.length;
    document.getElementById('songCount').textContent = d.songs.length;
    renderUploadSelector();
    renderUploadsList();
    renderSongsList();
  } catch (e) {}
}

function renderUploadSelector() {
  const sel = document.getElementById('c-upload');
  const cur = sel.value;
  sel.innerHTML = '<option value="">— Không dùng nhạc gốc (Tạo nhạc T2M) —</option>' +
    STATE.uploads.map(u => {
      const tag = u.transcribe_status === 'done' ? `✓ ABC ${u.abc_summary?.bars || 0} bar` :
                  (u.transcribe_status === 'running' || u.transcribe_status === 'queued' ? '⏳ đang chép' : 'chưa chép');
      const sec = u.seconds ? ` · ${u.seconds}s` : '';
      return `<option value="${esc(u.id)}">${esc(u.title)}${sec} (${tag})</option>`;
    }).join('');
  if ([...sel.options].some(o => o.value === cur)) sel.value = cur;
}

document.getElementById('c-upload').addEventListener('change', (e) => {
  const u = STATE.uploads.find(x => x.id === e.target.value);
  document.getElementById('c-plan').value = '';
  if (!u) {
    document.getElementById('c-dur').placeholder = 'Tự động / theo bài gốc';
    return;
  }
  if (u.abc) {
    document.getElementById('c-abc').value = u.abc;
    renderAbcPills(u.abc_summary);
    document.getElementById('sec-plan-abc').open = true;
  }
  if (u.seconds && !document.getElementById('c-dur').value) {
    document.getElementById('c-dur').placeholder = `Theo bài gốc (${u.seconds}s)`;
  }
  if (!document.getElementById('c-title').value) {
    document.getElementById('c-title').value = `Cover ${u.title}`;
  }
});

function useUploadForCover(id) {
  switchTab('create');
  const sel = document.getElementById('c-upload');
  sel.value = id;
  sel.dispatchEvent(new Event('change'));
}

async function retranscribe(id, mode) {
  const fd = new FormData();
  fd.set('sheetsage_mode', mode);
  await fetch(`/api/uploads/${id}/transcribe`, { method: 'POST', body: fd });
  refreshLibrary();
}

async function deleteUpload(id) {
  await fetch(`/api/uploads/${id}`, { method: 'DELETE' });
  refreshLibrary();
}

function renderUploadsList() {
  const box = document.getElementById('uploads-list');
  if (!STATE.uploads.length) { box.textContent = 'Chưa có bài gốc nào.'; return; }
  const stMap = { idle: 'Chưa chép', queued: 'Đang chờ', running: 'Đang chép ABC…', done: 'Đã có ABC', error: 'Lỗi' };
  box.innerHTML = STATE.uploads.map(u => {
    const cls = u.transcribe_status === 'done' ? 'ok' : (u.transcribe_status === 'error' ? 'err' : '');
    const s = u.abc_summary || {};
    const pills = s.bars ? `<div class="pills">
      ${s.bpm ? `<span class="pill">BPM ${s.bpm}</span>` : ''}
      ${s.key ? `<span class="pill">Key ${esc(s.key)}</span>` : ''}
      ${s.meter ? `<span class="pill">${esc(s.meter)}</span>` : ''}
      <span class="pill">${s.bars} ô nhịp</span>
      ${(s.sections || []).length ? `<span class="pill">${esc(s.sections.join(' → '))}</span>` : ''}
    </div>` : '';
    const err = u.transcribe_error ? `<div class="msg show err">${esc(u.transcribe_error)}</div>` : '';
    return `<div class="item">
      <div class="head">
        <div class="title">${esc(u.title)}</div>
        <span class="badge ${cls}">${stMap[u.transcribe_status] || u.transcribe_status}</span>
      </div>
      <div class="meta">${u.seconds ? u.seconds + 's · ' : ''}SheetSage2: ${esc(u.sheetsage_mode)}</div>
      ${pills}${err}
      <div class="actions">
        ${u.abc ? `<button class="btn ok sm" onclick="useUploadForCover('${esc(u.id)}')">🎵 Dùng để Cover</button>` : ''}
        <button class="btn sec sm" onclick="retranscribe('${esc(u.id)}','full')">Chép full</button>
        <button class="btn sec sm" onclick="retranscribe('${esc(u.id)}','melody')">Chép melody</button>
        <button class="btn danger sm" onclick="deleteUpload('${esc(u.id)}')">Xoá</button>
      </div>
    </div>`;
  }).join('');
}

// Keep open song <details> states across polling refreshes
const OPEN_DETAILS = new Set();
function toggleSongDetail(id, isOpen) {
  if (isOpen) OPEN_DETAILS.add(id); else OPEN_DETAILS.delete(id);
}

async function submitRetake(e, id) {
  e.preventDefault();
  const btn = e.target.querySelector('button[type=submit]');
  btn.disabled = true;
  try {
    const fd = new FormData(e.target);
    const r = await fetch(`/api/songs/${id}/retake`, { method: 'POST', body: fd });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || 'Lỗi Retake');
    refreshLibrary();
  } catch (err) {
    alert(err.message);
  } finally {
    btn.disabled = false;
  }
}

async function submitRerender(e, id) {
  e.preventDefault();
  const btn = e.target.querySelector('button[type=submit]');
  btn.disabled = true;
  try {
    const fd = new FormData(e.target);
    const r = await fetch(`/api/songs/${id}/rerender`, { method: 'POST', body: fd });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || 'Lỗi Rerender');
    refreshLibrary();
  } catch (err) {
    alert(err.message);
  } finally {
    btn.disabled = false;
  }
}

async function deleteSong(id) {
  await fetch(`/api/songs/${id}`, { method: 'DELETE' });
  refreshLibrary();
}

function renderSongsList() {
  const box = document.getElementById('songs-list');
  if (!STATE.songs.length) { box.textContent = 'Chưa có bài hát nào.'; return; }
  const stMap = { queued: 'Đang chờ', running: 'Đang tạo…', done: 'Hoàn tất', error: 'Lỗi' };
  const modeMap = { t2m: 'T2M', cover: 'COVER', retake: 'RETAKE', rerender: 'RERENDER' };
  box.innerHTML = STATE.songs.map(s => {
    const end = s.finished_at || (Date.now() / 1000);
    const elapsed = Math.max(0, Math.round(end - s.created_at));
    const cls = s.status === 'done' ? 'ok' : (s.status === 'error' ? 'err' : '');
    const audios = (s.outputs || []).map(o => {
      const url = '/api/audio?' + new URLSearchParams(o).toString();
      return `<audio controls preload="metadata" src="${url}"></audio>
        <div class="actions" style="margin-top:4px"><a class="dl" href="${url}" download="${esc(o.filename)}">⬇ Tải ${esc(o.filename)}</a></div>`;
    }).join('');
    const err = s.error ? `<div class="msg show err">${esc(s.error)}</div>` : '';
    const planDur = s.meta && s.meta.duration ? `Plan ${s.meta.duration}s → ` : '';
    const durInfo = s.duration_seconds ? ` · ${planDur}thực tế ${s.duration_seconds}s` : '';
    const retakeTag = s.retake_at != null ? ` @${s.retake_at}s` : '';
    const defCut = s.duration_seconds ? Math.max(10, Math.round(s.duration_seconds * 0.65)) : 180;
    const isOpen = OPEN_DETAILS.has(s.id) ? 'open' : '';

    const tools = (s.status === 'done' && s.has_codes) ? `
      <details ${isOpen} ontoggle="toggleSongDetail('${esc(s.id)}', this.open)">
        <summary>🛠️ Retake khúc sau / Rerender / Xem Plan &amp; ABC</summary>
        <form onsubmit="submitRetake(event, '${esc(s.id)}')" style="margin-top:8px">
          <div style="font-weight:700;font-size:13px;color:#93c5fd">🔁 Retake (giữ phần đầu 0s → X, sinh lại từ X trở đi)</div>
          <div class="row3">
            <div><label>Giữ tới giây (X)</label><input type="number" name="retake_at" value="${defCut}" min="0" max="595" step="1" required></div>
            <div><label>Steps</label><input type="number" name="steps" value="16" min="1" max="100"></div>
            <div><label>Seed (-1)</label><input type="number" name="seed" value="-1"></div>
          </div>
          <div class="row">
            <div><label>Chế độ DiT</label><select name="streaming"><option value="true" selected>Streaming 768f</option><option value="false">Whole-song</option></select></div>
            <div><label>Sampler</label><select name="sampler"><option value="midpoint" selected>midpoint</option><option value="ab3">ab3</option><option value="euler">euler</option></select></div>
          </div>
          <label>Lời bài hát (có thể sửa lại câu ở đoạn cuối)</label>
          <textarea name="lyrics" class="lyrics" style="min-height:80px">${esc(s.lyrics)}</textarea>
          <label>Caption (tuỳ chọn sửa)</label>
          <input type="text" name="caption" value="${esc(s.caption)}">
          <input type="hidden" name="out_format" value="${esc(s.out_format || 'mp3')}">
          <button type="submit" class="btn ok sm" style="margin-top:8px">🔁 Chạy Retake từ giây X</button>
        </form>

        <form onsubmit="submitRerender(event, '${esc(s.id)}')" style="margin-top:12px;border-top:1px solid var(--border);padding-top:10px">
          <div style="font-weight:700;font-size:13px;color:#fcd34d">🎨 Rerender (giữ nguyên giai điệu/nhịp, render lại DiT — test nhanh Streaming 768f)</div>
          <label>Caption mới</label>
          <input type="text" name="caption" value="${esc(s.caption)}">
          <div class="row3">
            <div><label>Steps</label><input type="number" name="steps" value="16" min="1" max="100"></div>
            <div><label>Sampler</label><select name="sampler"><option value="midpoint" selected>midpoint</option><option value="ab3">ab3</option><option value="euler">euler</option></select></div>
            <div><label>Xuất file</label><select name="out_format"><option value="mp3" selected>MP3</option><option value="flac">FLAC</option></select></div>
          </div>
          <div class="row">
            <div><label>Chế độ DiT</label><select name="streaming"><option value="true" selected>Streaming 768f</option><option value="false">Whole-song</option></select></div>
            <div><label>Seed (-1)</label><input type="number" name="seed" value="-1"></div>
          </div>
          <button type="submit" class="btn sec sm" style="margin-top:8px">🎨 Chạy Rerender</button>
        </form>

        <div style="margin-top:10px;border-top:1px solid var(--border);padding-top:8px">
          <label>Plan đã dùng</label>
          <textarea class="mono" style="min-height:70px" readonly>${esc(s.plan || '')}</textarea>
          <label>ABC Score đã dùng</label>
          <textarea class="mono" style="min-height:70px" readonly>${esc(s.abc || '')}</textarea>
        </div>
      </details>` : '';

    const ditTag = s.streaming === false ? 'whole' : '768f';
    return `<div class="item">
      <div class="head">
        <div class="title">${esc(s.title)}</div>
        <span class="badge ${cls}">${stMap[s.status] || s.status}</span>
      </div>
      <div class="meta">${modeMap[s.mode] || s.mode}${retakeTag} · ${ditTag} ${esc(s.sampler || 'midpoint')} ${s.steps || 16}st · seed ${s.seed}${durInfo} · ${elapsed}s</div>
      ${audios}${err}${tools}
      <div class="actions">
        <button class="btn danger sm" onclick="deleteSong('${esc(s.id)}')">Xoá</button>
      </div>
    </div>`;
  }).join('');
}

// Form handlers
document.getElementById('form-upload').addEventListener('submit', async (e) => {
  e.preventDefault();
  const btn = e.target.querySelector('button[type=submit]');
  btn.disabled = true;
  showMsg('msg-upload', 'Đang tải file lên ComfyUI & xếp hàng SheetSage2…');
  try {
    const fd = new FormData(e.target);
    fd.set('auto_transcribe', e.target.querySelector('[name=auto_transcribe]').checked ? 'true' : 'false');
    const r = await fetch('/api/uploads', { method: 'POST', body: fd });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || 'Lỗi upload');
    showMsg('msg-upload', `Đã lưu "${d.upload.title}" (${d.upload.seconds || '?'}s). Đang chép ABC…`, 'ok');
    e.target.reset();
    refreshLibrary();
  } catch (err) {
    showMsg('msg-upload', err.message, 'err');
  } finally {
    btn.disabled = false;
  }
});

document.getElementById('btnGenPlan').addEventListener('click', async () => {
  const caption = document.getElementById('c-caption').value.trim();
  if (!caption) { showMsg('msg-plan', 'Hãy nhập Mô tả (Caption) trước.', 'err'); return; }
  showMsg('msg-plan', 'Đang tạo Plan & ABC qua ComfyUI (~20s)…');
  try {
    const fd = new FormData();
    fd.set('caption', caption);
    fd.set('lyrics', document.getElementById('c-lyrics').value);
    fd.set('abc', document.getElementById('c-abc').value);
    fd.set('plan', '');
    fd.set('upload_id', document.getElementById('c-upload').value);
    fd.set('duration', document.getElementById('c-dur').value);
    fd.set('generate_abc', document.getElementById('c-use-abc').checked ? 'true' : 'false');
    const r = await fetch('/api/plan', { method: 'POST', body: fd });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || 'Lỗi tạo Plan');
    ACTIVE_PLAN_JOB = d.plan_job.id;
  } catch (err) {
    showMsg('msg-plan', err.message, 'err');
  }
});

document.getElementById('btnClearPlanAbc').addEventListener('click', () => {
  document.getElementById('c-plan').value = '';
  document.getElementById('c-abc').value = '';
  renderAbcPills(null);
});

document.getElementById('btnApplyTransform').addEventListener('click', async () => {
  const abc = document.getElementById('c-abc').value.trim();
  if (!abc) { showMsg('msg-plan', 'Chưa có ABC Score để chỉnh.', 'err'); return; }
  try {
    const fd = new FormData();
    fd.set('abc', abc);
    fd.set('semitones', document.getElementById('tr-semi').value || '0');
    fd.set('octaves', document.getElementById('tr-oct').value || '0');
    fd.set('target_bpm', document.getElementById('tr-bpm').value || '');
    fd.set('remove_chords', document.getElementById('tr-nochords').checked ? 'true' : 'false');
    fd.set('make_instrumental', document.getElementById('tr-inst').checked ? 'true' : 'false');
    const r = await fetch('/api/abc/transform', { method: 'POST', body: fd });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || 'Lỗi chuyển đổi ABC');
    document.getElementById('c-abc').value = d.abc;
    document.getElementById('c-plan').value = '';
    const durEl = document.getElementById('c-dur');
    if (d.faster && Math.abs(d.faster - 1.0) > 1e-3 && durEl.value) {
      const cur = parseFloat(durEl.value);
      if (cur > 0) durEl.value = (cur / d.faster).toFixed(2);
    }
    renderAbcPills(d.summary);
    showMsg('msg-plan', 'Đã cập nhật ABC Score (Plan cũ đã xoá để tự đồng bộ key/BPM mới)!', 'ok');
  } catch (err) {
    showMsg('msg-plan', err.message, 'err');
  }
});

document.getElementById('form-create').addEventListener('submit', async (e) => {
  e.preventDefault();
  const btn = e.target.querySelector('button[type=submit]');
  btn.disabled = true;
  showMsg('msg-create', 'Đang gửi yêu cầu lên ComfyUI…');
  try {
    const fd = new FormData(e.target);
    fd.set('use_abc', document.getElementById('c-use-abc').checked ? 'true' : 'false');
    const r = await fetch('/api/songs', { method: 'POST', body: fd });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || 'Lỗi tạo bài hát');
    showMsg('msg-create', `Đã xếp hàng ${d.songs.length} bài! Chuyển sang tab Thư viện để theo dõi.`, 'ok');
    refreshLibrary();
    setTimeout(() => switchTab('songs'), 700);
  } catch (err) {
    showMsg('msg-create', err.message, 'err');
  } finally {
    btn.disabled = false;
  }
});

document.getElementById('btnStop').addEventListener('click', async () => {
  await fetch('/api/interrupt', { method: 'POST' });
  refreshLibrary();
});

async function pollPlanJob() {
  if (!ACTIVE_PLAN_JOB) return;
  try {
    const r = await fetch(`/api/plan/${ACTIVE_PLAN_JOB}`);
    const d = await r.json();
    const pj = d.plan_job;
    if (pj.status === 'done') {
      ACTIVE_PLAN_JOB = null;
      document.getElementById('c-plan').value = pj.plan || '';
      if (pj.abc) {
        document.getElementById('c-abc').value = pj.abc;
        renderAbcPills(d.abc_summary);
      }
      showMsg('msg-plan', 'Đã tạo xong Plan & ABC! Bạn có thể sửa trực tiếp trước khi bấm Tạo bài hát.', 'ok');
    } else if (pj.status === 'error') {
      ACTIVE_PLAN_JOB = null;
      showMsg('msg-plan', pj.error || 'Lỗi tạo Plan', 'err');
    }
  } catch (e) {}
}

checkHealth();
refreshLibrary();
setInterval(checkHealth, 15000);
setInterval(() => { refreshLibrary(); pollPlanJob(); }, 3500);
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTML_PAGE


if __name__ == "__main__":
    uvicorn.run(app, host=WEBUI_HOST, port=WEBUI_PORT, log_level="info")

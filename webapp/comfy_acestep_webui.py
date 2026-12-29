#!/usr/bin/env python3
"""Lightweight, iPhone-friendly FastAPI Web UI backed by a local ComfyUI server.

Connects to ComfyUI HTTP API (default http://127.0.0.1:8188) and submits the
official ACE-Step 1.5 XL-Turbo workflow (UNETLoader -> ModelSamplingAuraFlow,
DualCLIPLoader -> TextEncodeAceStepAudio1.5, EmptyAceStep1.5LatentAudio,
KSampler, VAEDecodeAudio, SaveAudioAdvanced).
"""

from __future__ import annotations

import os
import random
import urllib.parse
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field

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
    denoise: float = Field(default=1.0, ge=0.0, le=1.0)
    generate_audio_codes: bool = Field(default=True)
    audio_format: str = Field(default="mp3")
    dit_model: str = Field(default=DEFAULT_DIT)
    clip_name1: str = Field(default=DEFAULT_CLIP1)
    clip_name2: str = Field(default=DEFAULT_CLIP2)
    vae_name: str = Field(default=DEFAULT_VAE)


def build_acestep_workflow(req: GenerateRequest, seed: int) -> dict[str, Any]:
    """Build ComfyUI API prompt graph matching official audio_ace_step1_5_xl_turbo.json."""
    quality = "V0" if req.audio_format == "mp3" else "default"
    return {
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
                "generate_audio_codes": req.generate_audio_codes,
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
        "98": {
            "class_type": "EmptyAceStep1.5LatentAudio",
            "inputs": {
                "seconds": float(req.duration),
                "batch_size": 1,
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
                "latent_image": ["98", 0],
                "denoise": req.denoise,
            },
        },
        "18": {
            "class_type": "VAEDecodeAudio",
            "inputs": {
                "samples": ["3", 0],
                "vae": ["106", 0],
            },
        },
        "111": {
            "class_type": "SaveAudioAdvanced",
            "inputs": {
                "audio": ["18", 0],
                "filename_prefix": "audio/ACE_Step1.5_webui",
                "format": req.audio_format,
                "quality": quality,
            },
        },
    }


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
            "defaults": {
                "dit_model": DEFAULT_DIT,
                "clip_name1": DEFAULT_CLIP1,
                "clip_name2": DEFAULT_CLIP2,
                "vae_name": DEFAULT_VAE,
            },
        }
    except Exception as exc:
        return {"comfyui": "offline", "error": str(exc)}


@app.post("/api/generate")
async def generate(req: GenerateRequest) -> dict[str, Any]:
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
  .card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 14px;
    margin-bottom: 14px;
  }}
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
  textarea {{ min-height: 82px; resize: vertical; }}
  textarea.lyrics {{ min-height: 130px; }}
  .grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
  }}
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
          <option value="wav">WAV</option>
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
        Bật generate_audio_codes (LM)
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
let polling = null;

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
      $('status').textContent = `Đang tạo nhạc trên GPU… ${{secs}}s`;
      $('status').className = 'status';
    }}
  }} catch (e) {{
    $('status').textContent = 'Đang thử kết nối lại…';
  }}
}}

$('go').addEventListener('click', async () => {{
  const payload = {{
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
    generate_audio_codes: $('gen_codes').checked,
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
    const label = `${{payload.bpm}} BPM · ${{payload.keyscale}} · seed ${{d.seed}}`;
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

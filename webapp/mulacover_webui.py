#!/usr/bin/env python3
"""Lightweight, iPhone-friendly FastAPI Web UI for HeartMuLa/MuLaCover.

Uses background threading + polling (avoids Cloudflare Tunnel timeouts and
iOS Safari WebSocket disconnects). Enables lazy_load=True to reduce GPU VRAM.
"""

from __future__ import annotations

import os
import random
import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

MODEL_PATH = Path(os.environ.get("MULACOVER_MODEL_PATH", "/content/MuLaCover/ckpt"))
OUTPUT_DIR = Path(os.environ.get("MULACOVER_OUT_DIR", "/content/mulacover_outputs"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="MuLaCover Mobile Web UI")

_PIPE = None
_PIPE_LOCK = threading.Lock()
JOBS: dict[str, dict[str, Any]] = {}


def _get_pipeline():
    global _PIPE
    if _PIPE is not None:
        return _PIPE
    with _PIPE_LOCK:
        if _PIPE is not None:
            return _PIPE
        import torch
        from mulacover import MuLaCoverGenPipeline

        # T4 (SM 7.5) prefers float16; Ampere/Ada/Hopper prefer bfloat16
        use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        mula_dtype = torch.bfloat16 if use_bf16 else torch.float16
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        _PIPE = MuLaCoverGenPipeline.from_pretrained(
            str(MODEL_PATH),
            device=device,
            dtype={
                "mulacover": mula_dtype,
                "codec": torch.float32,
                "qwen": torch.float32,
                "transcriptor": torch.float32,
            },
            lazy_load=True,
        )
        return _PIPE


def _run_cover_job(
    job_id: str,
    ref_audio_bytes: bytes,
    safe_name: str,
    lyrics: str,
    tags: str,
    bpm: int,
    seed: int,
    cfg_scale: float,
    temperature: float,
    topk: int,
) -> None:
    tmp_dir = Path(tempfile.mkdtemp(prefix="mulacover_job_"))
    try:
        JOBS[job_id] = {"status": "running", "message": "Đang chuẩn bị file & nạp model (lazy_load)…"}
        ref_path = tmp_dir / safe_name
        ref_path.write_bytes(ref_audio_bytes)
        lyrics_path = tmp_dir / "lyrics.txt"
        lyrics_path.write_text(lyrics.strip() + "\n", encoding="utf-8")
        tags_path = tmp_dir / "tags.txt"
        tags_path.write_text(tags.strip() + "\n", encoding="utf-8")

        out_wav = OUTPUT_DIR / f"cover_{job_id[:8]}.wav"

        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        pipe = _get_pipeline()
        JOBS[job_id] = {"status": "running", "message": "Đang tách giai điệu/hợp âm & tạo bản cover…"}

        inputs: dict[str, Any] = {
            "ref_audio": str(ref_path),
            "lyrics": str(lyrics_path),
            "tags": str(tags_path),
        }
        if bpm > 0:
            inputs["bpm"] = bpm

        pipe(
            inputs,
            save_path=str(out_wav),
            temperature=temperature,
            topk=topk,
            cfg_scale=cfg_scale,
        )

        if not out_wav.exists() or out_wav.stat().st_size == 0:
            raise RuntimeError("MuLaCover không xuất được file WAV.")

        JOBS[job_id] = {
            "status": "done",
            "filename": out_wav.name,
            "url": f"/api/audio/{out_wav.name}",
            "seed": seed,
        }
    except Exception as exc:
        JOBS[job_id] = {"status": "error", "detail": str(exc)}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_path_exists": MODEL_PATH.exists(),
        "pipeline_loaded": _PIPE is not None,
    }


@app.post("/api/cover")
async def start_cover(
    file: UploadFile = File(...),
    lyrics: str = Form(default=""),
    tags: str = Form(default="topic:[Love]; genre:[acoustic ballad]; instrument:[acoustic guitar, piano]; mood:[emotional]"),
    bpm: int = Form(default=0),
    seed: int = Form(default=-1),
    cfg_scale: float = Form(default=1.5),
    temperature: float = Form(default=1.0),
    topk: int = Form(default=250),
) -> dict[str, Any]:
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="File rỗng.")
    safe_name = Path(file.filename or "reference.mp3").name
    chosen_seed = seed if seed >= 0 else random.randint(0, 2**31 - 1)
    job_id = uuid.uuid4().hex
    JOBS[job_id] = {"status": "queued", "message": "Đã nhận yêu cầu…", "created_at": time.time()}

    t = threading.Thread(
        target=_run_cover_job,
        args=(job_id, content, safe_name, lyrics, tags, bpm, chosen_seed, cfg_scale, temperature, topk),
        daemon=True,
    )
    t.start()
    return {"job_id": job_id, "seed": chosen_seed}


@app.get("/api/job/{job_id}")
async def job_status(job_id: str) -> dict[str, Any]:
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy job.")
    return job


@app.get("/api/audio/{filename}")
async def get_audio(filename: str) -> FileResponse:
    safe_name = Path(filename).name
    path = OUTPUT_DIR / safe_name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Không tìm thấy file audio.")
    return FileResponse(path, media_type="audio/wav", filename=safe_name)


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    return """<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover" />
<meta name="apple-mobile-web-app-capable" content="yes" />
<title>MuLaCover Mobile UI</title>
<style>
  :root {
    color-scheme: dark;
    --bg: #0d1117;
    --card: #161b22;
    --border: #30363d;
    --text: #e6edf3;
    --muted: #8b949e;
    --accent: #ec4899;
    --accent-hover: #db2777;
    --ok: #22c55e;
    --err: #ef4444;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 16px 14px 48px;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 16px;
    line-height: 1.45;
  }
  .wrap { max-width: 640px; margin: 0 auto; }
  header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    margin-bottom: 14px;
  }
  h1 { font-size: 19px; margin: 0; }
  .badge {
    font-size: 12px;
    padding: 4px 10px;
    border-radius: 999px;
    background: var(--card);
    border: 1px solid var(--border);
    color: var(--muted);
    white-space: nowrap;
  }
  .badge.ok { color: var(--ok); border-color: rgba(34,197,94,.4); }
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 14px;
    margin-bottom: 14px;
  }
  label {
    display: block;
    font-size: 13px;
    font-weight: 600;
    color: var(--muted);
    margin-bottom: 6px;
  }
  textarea, input {
    width: 100%;
    padding: 10px 12px;
    border-radius: 10px;
    border: 1px solid var(--border);
    background: #0b0f14;
    color: var(--text);
    font-size: 16px;
    font-family: inherit;
    margin-bottom: 12px;
  }
  input[type="file"] { padding: 8px; font-size: 14px; }
  textarea { min-height: 76px; resize: vertical; }
  textarea.lyrics { min-height: 150px; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  .hint { font-size: 12px; color: var(--muted); margin: -6px 0 12px; }
  .btn {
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
  }
  .btn:disabled { opacity: 0.55; cursor: not-allowed; }
  .btn:active { background: var(--accent-hover); }
  details { margin-bottom: 12px; }
  summary { font-size: 13px; color: var(--muted); cursor: pointer; padding: 6px 0; }
  .status { font-size: 14px; margin-top: 10px; color: var(--muted); word-break: break-word; }
  .status.ok { color: var(--ok); }
  .status.err { color: var(--err); }
  audio { width: 100%; margin-top: 8px; }
  .dl { display: inline-block; margin-top: 8px; color: #f472b6; text-decoration: none; font-size: 14px; font-weight: 600; }
  .hist-item { padding: 10px 0; border-top: 1px solid var(--border); }
  .hist-item:first-child { border-top: 0; padding-top: 0; }
  .hist-title { font-size: 13px; color: var(--muted); margin-bottom: 4px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>MuLaCover Mobile</h1>
    <div id="health" class="badge">Đang kiểm tra…</div>
  </header>

  <div class="card">
    <label for="audio-file">Chọn bài hát gốc (.mp3, .wav, .flac, .m4a)</label>
    <input id="audio-file" type="file" />
    <div class="hint">Không dùng <code>accept</code> để iPhone Safari chọn được file bình thường.</div>

    <label for="tags">Style Tags (giữ đúng định dạng khóa của MuLaCover)</label>
    <textarea id="tags">topic:[Love]; genre:[acoustic ballad]; instrument:[acoustic guitar, piano, strings]; mood:[emotional, nostalgic]</textarea>

    <label for="lyrics">Lời bài hát (mỗi tag 1 dòng riêng, cách đoạn bằng 1 dòng trống)</label>
    <textarea id="lyrics" class="lyrics" placeholder="[Verse]&#10;Dòng 1&#10;Dòng 2&#10;&#10;[Chorus]&#10;Dòng 1&#10;Dòng 2"></textarea>

    <div class="grid">
      <div>
        <label for="bpm">BPM (0 = tự động)</label>
        <input id="bpm" type="number" min="0" max="300" value="0" />
      </div>
      <div>
        <label for="seed">Seed (-1 = ngẫu nhiên)</label>
        <input id="seed" type="number" value="-1" />
      </div>
    </div>

    <details>
      <summary>Cài đặt nâng cao (CFG / Temperature / Top-K)</summary>
      <div class="grid" style="margin-top:8px;">
        <div>
          <label for="cfg">CFG Scale</label>
          <input id="cfg" type="number" step="0.1" value="1.5" />
        </div>
        <div>
          <label for="temp">Temperature</label>
          <input id="temp" type="number" step="0.05" value="1.0" />
        </div>
      </div>
      <label for="topk">Top-K</label>
      <input id="topk" type="number" value="250" />
    </details>

    <button id="go" class="btn">Tạo bản Cover</button>
    <div id="status" class="status">Sẵn sàng. (Weights MuLaCover chỉ dùng phi thương mại theo MODEL_LICENSE.)</div>
  </div>

  <div id="results" class="card" style="display:none;">
    <label>Kết quả đã tạo</label>
    <div id="history"></div>
  </div>
</div>

<script>
const $ = (id) => document.getElementById(id);
let polling = null;

async function safeJson(resp) {
  const text = await resp.text();
  try { return JSON.parse(text); }
  catch { throw new Error(`HTTP ${resp.status}: ${text.slice(0, 120).replace(/<[^>]+>/g, ' ').trim()}`); }
}

async function checkHealth() {
  try {
    const r = await fetch('/api/health');
    const d = await safeJson(r);
    const el = $('health');
    if (d.status === 'ok' && d.model_path_exists) {
      el.textContent = d.pipeline_loaded ? 'Online · Model Ready' : 'Online · Lazy Load';
      el.className = 'badge ok';
    } else {
      el.textContent = 'Thiếu checkpoint';
      el.className = 'badge';
    }
  } catch {
    $('health').textContent = 'Mất kết nối';
    $('health').className = 'badge';
  }
}

function addResult(title, url, filename) {
  $('results').style.display = 'block';
  const div = document.createElement('div');
  div.className = 'hist-item';
  div.innerHTML = `<div class="hist-title"></div><audio controls preload="metadata" src="${url}"></audio><a class="dl" download="${filename}" href="${url}">Tải ${filename}</a>`;
  div.querySelector('.hist-title').textContent = title;
  $('history').prepend(div);
}

$('go').addEventListener('click', async () => {
  const file = $('audio-file').files && $('audio-file').files[0];
  if (!file) {
    $('status').textContent = 'Hãy chọn file bài hát gốc trước.';
    $('status').className = 'status err';
    return;
  }
  const fd = new FormData();
  fd.append('file', file);
  fd.append('tags', $('tags').value.trim());
  fd.append('lyrics', $('lyrics').value);
  fd.append('bpm', $('bpm').value || '0');
  fd.append('seed', $('seed').value || '-1');
  fd.append('cfg_scale', $('cfg').value || '1.5');
  fd.append('temperature', $('temp').value || '1.0');
  fd.append('topk', $('topk').value || '250');

  $('go').disabled = true;
  $('status').textContent = 'Đang tải file lên & khởi tạo job…';
  $('status').className = 'status';
  try {
    const r = await fetch('/api/cover', { method: 'POST', body: fd });
    const d = await safeJson(r);
    if (!r.ok) throw new Error(d.detail || 'Gửi yêu cầu thất bại');
    const startedAt = Date.now();
    if (polling) clearInterval(polling);
    const tick = async () => {
      try {
        const jr = await fetch(`/api/job/${encodeURIComponent(d.job_id)}`);
        const jd = await safeJson(jr);
        const secs = Math.round((Date.now() - startedAt) / 1000);
        if (jd.status === 'done') {
          clearInterval(polling);
          polling = null;
          $('go').disabled = false;
          $('status').textContent = `Hoàn tất sau ${secs}s! (seed ${jd.seed})`;
          $('status').className = 'status ok';
          addResult(`${file.name} · seed ${jd.seed} (${secs}s)`, jd.url, jd.filename);
        } else if (jd.status === 'error') {
          clearInterval(polling);
          polling = null;
          $('go').disabled = false;
          $('status').textContent = `Lỗi: ${jd.detail || 'Không rõ'}`;
          $('status').className = 'status err';
        } else {
          $('status').textContent = `${jd.message || 'Đang xử lý…'} (${secs}s)`;
          $('status').className = 'status';
        }
      } catch {
        const secs = Math.round((Date.now() - startedAt) / 1000);
        $('status').textContent = `Đang chờ kết nối lại… (${secs}s)`;
      }
    };
    polling = setInterval(tick, 2500);
    tick();
  } catch (err) {
    $('go').disabled = false;
    $('status').textContent = `Lỗi: ${err.message}`;
    $('status').className = 'status err';
  }
});

checkHealth();
setInterval(checkHealth, 10000);
</script>
</body>
</html>"""


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("WEBUI_HOST", "127.0.0.1")
    port = int(os.environ.get("WEBUI_PORT", "8000"))
    uvicorn.run(app, host=host, port=port)

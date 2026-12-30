#!/usr/bin/env python3
"""Lightweight streaming reverse proxy for official ACE-Music V1 Flash Web UI.

Adds:
1. Song Title input bar injected into `/` (works for single, batch, and concurrent generations!).
   Calls POST /api/sessions/{id}/song with {"title": "..."} (numbered "Title (1)", "Title (2)"... for multi-song).
2. Rewrites Host header to 127.0.0.1:23765 so acemusic daemon/guard.rs never rejects tunnel hostnames.
3. Full streaming proxy for audio playback, SSE events, and large cover audio uploads.
"""

from __future__ import annotations

import asyncio
import json
import os
import urllib.parse
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, Response, StreamingResponse

UPSTREAM = os.environ.get("ACEMUSIC_UPSTREAM", "http://127.0.0.1:23765").rstrip("/")
UPSTREAM_HOST = urllib.parse.urlparse(UPSTREAM).netloc or "127.0.0.1:23765"

app = FastAPI(title="ACE-Music V1 Flash Proxy")

# Shared counter state for concurrent/batch naming
_title_lock = asyncio.Lock()
_batch_counters: dict[str, int] = {}

HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "content-length",
    "content-encoding",
}

INJECTED_HTML = r"""
<!-- ACE-Music Song Title Field (native inline placement, single/batch/concurrent) -->
<style>
  #am-title-field {
    margin: 0 0 12px 0;
  }
  #am-title-field .field-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 6px;
  }
  #am-title-field label {
    font-size: 13px;
    font-weight: 500;
    color: rgba(255, 255, 255, 0.72);
  }
  #am-title-input {
    width: 100%;
    box-sizing: border-box;
    border-radius: 10px;
    border: 1px solid rgba(255, 255, 255, 0.14);
    background: rgba(0, 0, 0, 0.55);
    color: #f5f7ff;
    padding: 9px 12px;
    font-size: 14px;
    line-height: 1.4;
    outline: none;
    transition: border-color 0.15s ease;
    font-family: inherit;
  }
  #am-title-input::placeholder { color: rgba(255, 255, 255, 0.38); }
  #am-title-input:focus { border-color: rgba(255, 255, 255, 0.35); }
  #am-title-clear {
    border: none;
    background: transparent;
    color: rgba(255, 255, 255, 0.55);
    font-size: 12px;
    padding: 2px 6px;
    border-radius: 6px;
    cursor: pointer;
  }
  #am-title-clear:hover { color: #fff; background: rgba(255, 255, 255, 0.08); }
</style>
<script>
(() => {
  const KEY = 'am_custom_song_title';
  let input = null;

  function mountTitleField() {
    if (document.getElementById('am-title-field')) return true;
    const form = document.getElementById('form');
    const anchor =
      document.querySelector('#form [data-field="caption"]') ||
      document.getElementById('simple') ||
      (form && form.firstElementChild);
    if (!form || !anchor) return false;

    const wrap = document.createElement('div');
    wrap.id = 'am-title-field';
    wrap.className = 'field';
    wrap.innerHTML =
      '<div class="field-head">' +
        '<label for="am-title-input">Tên bài hát</label>' +
        '<button id="am-title-clear" type="button" title="Xóa tên & reset số thứ tự">↺ Đặt lại</button>' +
      '</div>' +
      '<input id="am-title-input" type="text" dir="auto" maxlength="120" ' +
        'placeholder="Tùy chọn (tự đánh số nếu tạo nhiều bài đồng thời)..." />';

    anchor.parentNode.insertBefore(wrap, anchor);
    input = document.getElementById('am-title-input');
    const clearBtn = document.getElementById('am-title-clear');

    try {
      const saved = localStorage.getItem(KEY);
      if (saved) input.value = saved;
    } catch (_) {}

    input.addEventListener('input', () => {
      try { localStorage.setItem(KEY, input.value); } catch (_) {}
    });
    clearBtn.addEventListener('click', () => {
      input.value = '';
      try { localStorage.removeItem(KEY); } catch (_) {}
      fetch('/__proxy/reset_counter', { method: 'POST' }).catch(() => {});
    });
    return true;
  }

  if (!mountTitleField()) {
    document.addEventListener('DOMContentLoaded', mountTitleField);
    const mo = new MutationObserver(() => {
      if (mountTitleField()) mo.disconnect();
    });
    mo.observe(document.documentElement, { childList: true, subtree: true });
  }

  const origFetch = window.fetch.bind(window);
  window.fetch = async (resource, init = {}) => {
    try {
      const url = typeof resource === 'string' ? resource : (resource && resource.url) || '';
      const method = (init && init.method) || (resource && resource.method) || 'GET';
      const el = input || document.getElementById('am-title-input');
      const title = (el && el.value || '').trim();
      if (title && method.toUpperCase() === 'POST' && /\/api\/sessions(?:\?|$)/.test(url)) {
        const headers = new Headers((init && init.headers) || (resource && resource.headers) || undefined);
        headers.set('X-AceMusic-Title', encodeURIComponent(title));
        return origFetch(resource, Object.assign({}, init, { headers }));
      }
    } catch (_) {}
    return origFetch(resource, init);
  };
})();
</script>
"""


def _filter_headers(headers: Any, drop_extra: set[str] | None = None) -> dict[str, str]:
    drop = HOP_BY_HOP | (drop_extra or set())
    out: dict[str, str] = {}
    for k, v in headers.items():
        if k.lower() not in drop:
            out[k] = v
    return out


async def _next_title(base_title: str, batch_size: int = 1) -> str:
    base = base_title.strip()
    if not base:
        return ""
    async with _title_lock:
        n = _batch_counters.get(base, 0) + 1
        _batch_counters[base] = n
    if batch_size > 1 or n > 1:
        return f"{base} ({n})"
    return base


async def _rename_session(client: httpx.AsyncClient, session_id: str, title: str) -> None:
    try:
        await client.post(
            f"{UPSTREAM}/api/sessions/{urllib.parse.quote(session_id)}/song",
            json={"title": title},
            headers={"Host": UPSTREAM_HOST, "Content-Type": "application/json"},
            timeout=15.0,
        )
    except Exception:
        pass


async def _rename_batch_later(base_title: str, known_ids: list[str], expected_total: int, batch_tag: Any) -> None:
    """Poll briefly to catch sibling sessions spawned by batch > 1 and number them consistently."""
    if expected_total <= len(known_ids):
        return
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            seen = set(known_ids)
            for _ in range(25):
                await asyncio.sleep(0.6)
                r = await client.get(f"{UPSTREAM}/api/sessions", headers={"Host": UPSTREAM_HOST})
                if r.status_code != 200:
                    continue
                payload = r.json()
                sessions = payload if isinstance(payload, list) else payload.get("sessions", [])
                for s in sessions:
                    sid = s.get("id")
                    if not sid or sid in seen:
                        continue
                    s_batch = s.get("batch")
                    if batch_tag is not None and s_batch == batch_tag:
                        seen.add(sid)
                        new_name = await _next_title(base_title, batch_size=expected_total)
                        await _rename_session(client, sid, new_name)
                if len(seen) >= expected_total:
                    break
    except Exception:
        pass


@app.post("/__proxy/reset_counter")
async def reset_counter() -> dict[str, Any]:
    async with _title_lock:
        _batch_counters.clear()
    return {"ok": True}


@app.api_route("/{full_path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"])
async def proxy_all(request: Request, full_path: str) -> Response:
    path = f"/{full_path}"
    query = request.url.query
    target_url = f"{UPSTREAM}{path}" + (f"?{query}" if query else "")

    fwd_headers = _filter_headers(request.headers, {"host", "origin", "referer", "x-acemusic-title"})
    fwd_headers["Host"] = UPSTREAM_HOST

    # 1) Inject song title bar into official index.html
    if request.method == "GET" and path in ("/", "/index.html"):
        async with httpx.AsyncClient(timeout=30.0) as client:
            upstream_resp = await client.get(target_url, headers=fwd_headers)
        ctype = upstream_resp.headers.get("content-type", "text/html; charset=utf-8")
        if "text/html" in ctype.lower():
            html = upstream_resp.text
            if "am-title-field" not in html:
                if "</body>" in html:
                    html = html.replace("</body>", INJECTED_HTML + "\n</body>", 1)
                else:
                    html = html + INJECTED_HTML
            return HTMLResponse(content=html, status_code=upstream_resp.status_code)
        return Response(
            content=upstream_resp.content,
            status_code=upstream_resp.status_code,
            headers=_filter_headers(upstream_resp.headers),
            media_type=ctype,
        )

    # 2) Intercept POST /api/sessions to support song title (single, batch & concurrent)
    if request.method == "POST" and path == "/api/sessions":
        raw_body = await request.body()
        req_title = ""
        hdr_title = request.headers.get("x-acemusic-title", "")
        if hdr_title:
            req_title = urllib.parse.unquote(hdr_title).strip()
        batch_size = 1
        try:
            body_obj = json.loads(raw_body.decode("utf-8") or "{}")
            if isinstance(body_obj, dict):
                if not req_title and body_obj.get("title"):
                    req_title = str(body_obj.get("title")).strip()
                body_obj.pop("title", None)
                try:
                    batch_size = max(1, int(body_obj.get("batch") or 1))
                except (TypeError, ValueError):
                    batch_size = 1
                raw_body = json.dumps(body_obj).encode("utf-8")
        except Exception:
            pass

        async with httpx.AsyncClient(timeout=60.0) as client:
            upstream_resp = await client.post(target_url, content=raw_body, headers=fwd_headers)
            if req_title and upstream_resp.status_code < 400:
                try:
                    data = upstream_resp.json()
                    ids: list[str] = []
                    if isinstance(data, dict):
                        if data.get("id"):
                            ids.append(str(data["id"]))
                        for item in data.get("batch") or [] if isinstance(data.get("batch"), list) else []:
                            sid = str(item["id"]) if isinstance(item, dict) and item.get("id") else str(item)
                            if sid and sid not in ids:
                                ids.append(sid)
                        for item in data.get("ids") or []:
                            sid = str(item)
                            if sid not in ids:
                                ids.append(sid)
                        for item in data.get("sessions") or []:
                            if isinstance(item, dict) and item.get("id"):
                                sid = str(item["id"])
                                if sid not in ids:
                                    ids.append(sid)
                        batch_tag = data.get("batch") if not isinstance(data.get("batch"), list) else None
                    else:
                        batch_tag = None

                    for sid in ids:
                        title_to_use = await _next_title(req_title, batch_size=max(batch_size, len(ids)))
                        await _rename_session(client, sid, title_to_use)

                    if batch_tag is not None and batch_size > len(ids):
                        asyncio.create_task(_rename_batch_later(req_title, ids, batch_size, batch_tag))
                except Exception:
                    pass

        return Response(
            content=upstream_resp.content,
            status_code=upstream_resp.status_code,
            headers=_filter_headers(upstream_resp.headers),
            media_type=upstream_resp.headers.get("content-type"),
        )

    # 3) Streaming transparent reverse proxy for everything else (audio, SSE, uploads)
    body_stream = request.stream()
    client = httpx.AsyncClient(timeout=httpx.Timeout(connect=15.0, read=None, write=300.0, pool=30.0))
    try:
        upstream_req = client.build_request(
            request.method,
            target_url,
            headers=fwd_headers,
            content=body_stream if request.method not in ("GET", "HEAD") else None,
        )
        upstream_resp = await client.send(upstream_req, stream=True)
    except Exception as exc:
        await client.aclose()
        return Response(content=f"Proxy error: {exc}", status_code=502)

    async def iter_bytes():
        try:
            async for chunk in upstream_resp.aiter_raw():
                yield chunk
        finally:
            await upstream_resp.aclose()
            await client.aclose()

    return StreamingResponse(
        iter_bytes(),
        status_code=upstream_resp.status_code,
        headers=_filter_headers(upstream_resp.headers),
        media_type=upstream_resp.headers.get("content-type"),
    )


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("PROXY_HOST", "127.0.0.1")
    port = int(os.environ.get("PROXY_PORT", "23766"))
    uvicorn.run(app, host=host, port=port, log_level="warning")

"""ComfyUI custom node bridge for ACE Studio (official workflow on ComfyUI backend).

Install path inside ComfyUI:
    ComfyUI/custom_nodes/ace_studio_bridge/__init__.py

Provides:
  1. Automatic Mixed-Precision AMP FP16 hook on CFGGuider.sample when COMFY_AMP_MODE=amp_fp16
     (registered safely AFTER ComfyUI initializes comfy_aimdo).
  2. AceStudioSaveText      — saves SheetSage2 ABC or Plan/ABC output cleanly to disk.
  3. AceStudioPlanOnly      — generates Official-format YAML Plan (+ optional ABC) without DiT.
  4. AceStudioGenerateMusic — Official score_metas() + given_plan_prefix() + completed_abc_prefix()
                              + audio_codes persistence + Prefix Retake + Rerender.
  5. AceStudioStreamingDiT  — Official 768-frame sliding-window DiT sampling (256-frame context,
                              512-frame hop, 16-frame overlap blend, midpoint/ab3/euler) + whole-song option.
"""

from __future__ import annotations

import json
import math
import os
import pathlib
import re
import time
from typing import Any

import torch
import yaml

import comfy.model_management as mm
import comfy.sample as comfy_sample
import comfy.samplers as comfy_samplers
import comfy.utils as comfy_utils
from comfy.text_encoders import ace_music_flash as amf

# ---------------------------------------------------------------------------
# 1) Safe Mixed-Precision AMP FP16 hook (runs after comfy_aimdo is ready)
# ---------------------------------------------------------------------------
if os.environ.get("COMFY_AMP_MODE") == "amp_fp16" and torch.cuda.is_available():
    if not getattr(comfy_samplers.CFGGuider.sample, "_ace_studio_amp", False):
        _orig_cfg_sample = comfy_samplers.CFGGuider.sample

        def _amp_cfg_sample(self, *args, **kwargs):
            with torch.amp.autocast("cuda", dtype=torch.float16):
                return _orig_cfg_sample(self, *args, **kwargs)

        _amp_cfg_sample._ace_studio_amp = True  # type: ignore[attr-defined]
        comfy_samplers.CFGGuider.sample = _amp_cfg_sample
        print("[ACE-Studio] Enabled Mixed-Precision AMP FP16 on CFGGuider.sample", flush=True)


# ---------------------------------------------------------------------------
# 2) Official ACE-Music-V1-Flash helpers (score_metas, given_plan_prefix, completed_abc_prefix)
# ---------------------------------------------------------------------------
PLAN_FIELDS = ("bpm", "caption", "duration", "keyscale", "language", "timesignature")
VI_CHARS_RE = re.compile(
    r"[ăâđêôơưĂÂĐÊÔƠƯàảãáạằẳẵắặầẩẫấậèẻẽéẹềểễếệìỉĩíịòỏõóọồổỗốộờởỡớợùủũúụừửữứựỳỷỹýỵ]"
)


def score_metas(abc: str) -> dict[str, str]:
    """Extract keyscale, timesignature, bpm from ABC in official ACE Flash YAML spelling."""
    metas: dict[str, str] = {}
    key = re.search(r"^K:\s*([A-G])([#b]?)\s*(m|min|minor|maj|major)?\s*$", abc, re.M)
    if key:
        mode = "minor" if key[3] in ("m", "min", "minor") else "major"
        metas["keyscale"] = f"{key[1]}{key[2].replace('b', '♭')} {mode}"
    metre = re.search(r"^M:\s*(\d+)/(\d+)\s*$", abc, re.M)
    if metre:
        metas["timesignature"] = metre[1]
    tempo = re.search(r"^Q:\s*(?:(\d+)/(\d+)\s*=\s*)?(\d+(?:\.\d+)?)\s*$", abc, re.M)
    if tempo:
        bpm = float(tempo[3]) * (4 * int(tempo[1]) / int(tempo[2]) if tempo[1] else 1)
        metas["bpm"] = str(int(bpm) if bpm.is_integer() else round(bpm, 1))
    return metas


def completed_abc_prefix(text: str) -> str:
    """Trim trailing incomplete bar/comments after the last barline (official stages.py:228)."""
    src = text.rstrip("\n") + "\n"
    header = re.search(r"^K:[^\n]*\n", src, re.M)
    if header is None:
        return text.strip()
    body = src[header.end() :]
    excluded = re.compile(r'^\s*(?:%|[A-Za-z]:).*?$|"[^"\n]*"|%[^\n]*', re.M)
    notation = excluded.sub(lambda m: " " * len(m[0]), body)
    boundary = None
    for match in re.finditer(r"\|(?:\||\]|:)?|:\|", notation):
        boundary = match.end()
    if boundary is None or not re.search(r"[A-Ga-gzZ]", notation[:boundary]):
        return text.strip()
    return src[: header.end() + boundary]


def given_plan_prefix(text: str, given: dict[str, str]) -> str | None:
    """Return cut prefix enforcing given fields in official PLAN_FIELDS order, or None if all match."""
    fields = [(m.start(), m.group(1), m.group(2).strip()) for m in re.finditer(r"(?m)^([a-z_]+):(.*)$", text)]
    for key in PLAN_FIELDS:
        if key not in given:
            continue
        written = next((f for f in fields if f[1] == key), None)
        if written is not None and written[2] == given[key]:
            continue
        if written is not None:
            cut = written[0]
        else:
            later = [f[0] for f in fields if f[1] in PLAN_FIELDS and PLAN_FIELDS.index(f[1]) > PLAN_FIELDS.index(key)]
            cut = min(later) if later else text.index("</think>")
        return text[:cut] + f"{key}: {given[key]}\n"
    return None


def _parse_plan_yaml(text: str) -> dict[str, Any]:
    meta = yaml.safe_load(text.removeprefix("<think>").removesuffix("</think>").strip())
    if not isinstance(meta, dict):
        raise ValueError("Expected a YAML mapping in ACE Music Flash plan")
    return meta


def _format_plan_duration(duration: float) -> str:
    """Format duration for <think> YAML matching training distribution (integer seconds for >=10s)."""
    if duration >= 10.0:
        return str(int(round(duration)))
    return f"{duration:.15g}"


def _replace_plan_field(plan: str, key: str, value: str) -> str:
    """Replace or insert one YAML field in <think>...</think> preserving official PLAN_FIELDS order."""
    body = plan.removeprefix("<think>").removesuffix("</think>").strip()
    pattern = re.compile(rf"(?m)^{re.escape(key)}:.*$")
    if pattern.search(body):
        body = pattern.sub(f"{key}: {value}", body, count=1)
    else:
        lines = body.splitlines() if body else []
        target_idx = PLAN_FIELDS.index(key) if key in PLAN_FIELDS else len(PLAN_FIELDS)
        insert_at = len(lines)
        for i, ln in enumerate(lines):
            m = re.match(r"^([a-z_]+):", ln)
            if m and m.group(1) in PLAN_FIELDS and PLAN_FIELDS.index(m.group(1)) > target_idx:
                insert_at = i
                break
        lines.insert(insert_at, f"{key}: {value}")
        body = "\n".join(lines)
    return f"<think>\n{body}\n</think>"


def _studio_plan(encoder: amf.AceMusicFlashTextEncoder, tokens: dict[str, Any]) -> tuple[str, dict[str, Any], str]:
    plan = (tokens.get("plan") or "").strip()
    chat = tokens["chat"]
    duration = float(tokens["duration"])
    auto_duration = bool(tokens.get("studio_auto_duration", duration >= 600))
    tok = tokens["tokenizer"]

    given: dict[str, str] = {}
    abc_src = (tokens.get("abc") or "").strip()
    if abc_src:
        given.update(score_metas(abc_src))
    if not auto_duration and duration > 0:
        given["duration"] = _format_plan_duration(duration)

    if plan:
        plan_text = f"<think>\n{plan.removeprefix('<think>').removesuffix('</think>').strip()}\n</think>"
        # Always enforce explicit duration and current ABC score_metas in official PLAN_FIELDS order
        # so a pre-generated or edited Plan never contradicts the reference song length or transposed ABC.
        for key in ("bpm", "duration", "keyscale", "timesignature"):
            if key in given:
                plan_text = _replace_plan_field(plan_text, key, given[key])
        meta = _parse_plan_yaml(plan_text)
        return plan_text, meta, "supplied"

    meta: dict[str, Any] = {}
    for attempt in range(5):
        seed = int(tokens["seed"]) + attempt * 1_000_003
        partial = f"<think>\nbpm: {given['bpm']}\n" if "bpm" in given else ""
        plan = partial + tok.lm.decode(
            encoder._run_stage(tokens, chat + partial, "plan", 1024, seed),
            skip_special_tokens=False,
        )
        local_given = dict(given)
        for _ in range(len(local_given) + 2):
            if not plan.endswith("</think>"):
                break
            forced = given_plan_prefix(plan, local_given)
            if forced is None:
                break
            plan = forced + tok.lm.decode(
                encoder._run_stage(tokens, chat + forced, "plan", 1024, seed),
                skip_special_tokens=False,
            )
        try:
            if not plan.endswith("</think>"):
                raise ValueError("ACE Music Flash did not finish the plan")
            meta = _parse_plan_yaml(plan)
            break
        except (ValueError, yaml.YAMLError):
            if attempt == 4:
                raise
    return plan, meta, "generated"


def _write_json(path_str: str, payload: dict[str, Any]) -> None:
    if not path_str:
        return
    p = pathlib.Path(path_str)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)


# ---------------------------------------------------------------------------
# 3) Hook AceMusicFlashTextEncoder.encode_token_weights cleanly for Studio tokens
# ---------------------------------------------------------------------------
_orig_encode_token_weights = amf.AceMusicFlashTextEncoder.encode_token_weights


def _studio_encode_token_weights(self: amf.AceMusicFlashTextEncoder, tokens: dict[str, Any]):
    if not tokens.get("studio_bridge"):
        return _orig_encode_token_weights(self, tokens)

    mode = str(tokens.get("studio_mode", "generate")).strip().lower()
    retake_at = float(tokens.get("studio_retake_at", 0.0) or 0.0)
    source_path = str(tokens.get("studio_source_codes_path", "") or "").strip()
    save_path = str(tokens.get("studio_save_state_path", "") or "").strip()
    plan_only = bool(tokens.get("studio_plan_only", False))

    source_data: dict[str, Any] = {}
    if source_path and pathlib.Path(source_path).is_file():
        source_data = json.loads(pathlib.Path(source_path).read_text(encoding="utf-8"))

    # Use saved plan/abc as fallback when retaking/rerendering if user left them empty
    if mode in ("retake", "rerender"):
        if not (tokens.get("plan") or "").strip() and source_data.get("plan"):
            tokens = dict(tokens, plan=source_data["plan"])
        if not (tokens.get("abc") or "").strip() and source_data.get("abc"):
            tokens = dict(tokens, abc=source_data["abc"], use_abc=True)

    plan, meta, plan_src = _studio_plan(self, tokens)
    prefix = tokens["chat"] + plan
    final_abc = ""
    if tokens.get("use_abc") or (tokens.get("abc") or "").strip():
        score = (tokens.get("abc") or "").strip()
        if not score and mode != "rerender":
            score = self._abc(tokens, plan, 8192)
        if score:
            score = completed_abc_prefix(score)
            final_abc = score
            prefix += "\n<abc>\n" + score.rstrip("\n") + "\n</abc>"
        else:
            prefix = prefix.replace("use_abc: true<|im_end|>", "use_abc: false<|im_end|>")

    if plan_only:
        print(
            f"[ACE-Studio] PlanOnly ({plan_src}) | plan_dur={meta.get('duration')}s | "
            f"bpm={meta.get('bpm')} key={meta.get('keyscale')} ts={meta.get('timesignature')} | "
            f"abc_bars={final_abc.count('|')}",
            flush=True,
        )
        _write_json(
            save_path,
            {
                "plan": plan,
                "abc": final_abc,
                "meta": meta,
            },
        )
        dummy = torch.zeros((1, 1, 1024), dtype=torch.float32)
        return dummy, None, {"lyrics": dummy, "audio_codes": torch.zeros((1, 1), dtype=torch.long), "plan": plan, "abc": final_abc}

    duration = float(tokens["duration"])
    auto_duration = bool(tokens.get("studio_auto_duration", duration >= 600))
    plan_dur_val = 0.0
    try:
        plan_dur_val = float(meta.get("duration") or 0.0)
    except (TypeError, ValueError):
        plan_dur_val = 0.0
    if auto_duration:
        budget_seconds = 600.0
    else:
        budget_seconds = max(5.0, min(600.0, max(duration, plan_dur_val)))
    max_codes = max(2, math.floor(budget_seconds * amf.FRAMES_PER_SECOND))

    if mode == "rerender":
        codes = [int(c) for c in (source_data.get("audio_codes") or [])]
        if not codes:
            raise ValueError("Rerender yêu cầu bài gốc đã có audio_codes.")
        print(f"[ACE-Studio] Rerender: reusing {len(codes)} audio_codes ({len(codes)/25:.2f}s)", flush=True)
    elif mode == "retake":
        saved_codes = [int(c) for c in (source_data.get("audio_codes") or [])]
        if not saved_codes:
            raise ValueError("Retake yêu cầu bài gốc đã có audio_codes.")
        keep_n = max(0, min(len(saved_codes), int(round(retake_at * amf.FRAMES_PER_SECOND))))
        kept = saved_codes[:keep_n]
        remaining = max(25, max_codes - len(kept))
        device = torch.device(self.execution_device)
        dtype = torch.bfloat16 if mm.should_use_bf16(device) else torch.float32
        tok = tokens["tokenizer"].lm
        base_ids = tok.encode(prefix + "\n\n", add_special_tokens=False).ids
        prefix_ids = base_ids + [amf.MUSIC_START + c for c in kept]
        sampling = tokens.get("sampling", {}).get("music")
        loop_depth = tokens.get("loop_depth", 2)
        new_codes: list[int] = []
        for retry in range(4):
            seed = (int(tokens["seed"]) + 1 + retry * 997) % (2**64)
            new_codes = self.lm.generate_stage(
                prefix_ids, remaining, "music", seed, device, dtype, tok, sampling, loop_depth
            )
            if new_codes:
                break
        codes = kept + [int(c) for c in new_codes]
        if not codes:
            raise ValueError("Retake không sinh được audio_codes mới.")
        print(
            f"[ACE-Studio] Retake @{retake_at:.1f}s: kept={len(kept)} + new={len(new_codes)} -> total={len(codes)} ({len(codes)/25:.2f}s)",
            flush=True,
        )
    else:
        codes = self._run_stage(tokens, prefix + "\n\n", "music", max_codes, int(tokens["seed"]) + 1)
        if not codes:
            raise ValueError("ACE Music Flash ended the music sequence before producing audio codes")
        codes = [int(c) for c in codes]

    actual_seconds = len(codes) / amf.FRAMES_PER_SECOND
    lyrics = tokens["lyrics"]
    words = re.sub(r"\[[^\]]*\]", " ", lyrics).strip()
    language = str(meta.get("language") or "").split(",")[0].strip() if words else "zxx"
    if words and language.lower() in ("", "unknown", "und", "zxx", "none", "null", "n/a"):
        language = "vi" if VI_CHARS_RE.search(lyrics) else "en"
    caption = meta.get("caption")
    if not isinstance(caption, str) or caption.strip().lower() in ("", "n/a", "none", "null"):
        caption = tokens["caption"]
    meter = str(meta.get("timesignature") or "N/A").replace("time signature", "").strip()
    prompt = (
        f"# Instruction\n{amf.INSTRUCTION}\n\n# Caption\n{caption}\n\n# Metas\n"
        f"- bpm: {meta.get('bpm') or 'N/A'}\n- timesignature: {meter}\n- keyscale: {meta.get('keyscale') or 'N/A'}\n"
        f"- duration: {math.ceil(actual_seconds)} seconds\n<|endoftext|>\n"
    )
    lyric = f"# Languages\n{language}\n\n# Lyric\n{lyrics}<|endoftext|>\n"

    print(
        f"[ACE-Studio] mode={mode} ({plan_src}) | plan_dur={meta.get('duration')}s target={'auto' if auto_duration else f'{duration:.1f}s'} "
        f"| bpm={meta.get('bpm')} key={meta.get('keyscale')} ts={meter} | lang={language} "
        f"| actual={actual_seconds:.2f}s ({len(codes)} codes) | abc_bars={final_abc.count('|')}",
        flush=True,
    )

    _write_json(
        save_path,
        {
            "mode": mode,
            "plan": plan,
            "abc": final_abc,
            "meta": meta,
            "language": language,
            "duration_seconds": round(actual_seconds, 2),
            "audio_codes": codes,
        },
    )

    device = torch.device(self.execution_device)
    dtype = torch.bfloat16 if mm.should_use_bf16(device) else torch.float32

    def encode(tower, text, limit):
        ids = tokens["tokenizer"].dit.encode(text, add_special_tokens=False).ids[:limit]
        return tower(torch.tensor([ids], device=device), dtype=dtype)[0]

    return (
        encode(self.prompt_encoder, prompt, 512),
        None,
        {
            "lyrics": encode(self.lyrics_encoder, lyric, 2048),
            "audio_codes": torch.tensor([codes], dtype=torch.long),
            "plan": plan,
            "abc": final_abc,
        },
    )


if not getattr(amf.AceMusicFlashTextEncoder.encode_token_weights, "_ace_studio_wrapped", False):
    _studio_encode_token_weights._ace_studio_wrapped = True  # type: ignore[attr-defined]
    amf.AceMusicFlashTextEncoder.encode_token_weights = _studio_encode_token_weights


# ---------------------------------------------------------------------------
# 4) ComfyUI Nodes
# ---------------------------------------------------------------------------
class AceStudioSaveText:
    """Save SheetSage2 ABC (or any string list/scalar) cleanly to a JSON file."""

    INPUT_IS_LIST = True
    OUTPUT_NODE = True
    CATEGORY = "ACE Studio"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
    FUNCTION = "save"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"forceInput": True}),
                "output_path": ("STRING", {"default": ""}),
            },
            "optional": {
                "extra_text": ("STRING", {"default": ""}),
            },
        }

    def save(self, text, output_path, extra_text=None):
        val = text[0] if isinstance(text, list) and text else (text or "")
        out_p = output_path[0] if isinstance(output_path, list) and output_path else (output_path or "")
        extra = ""
        if extra_text is not None:
            extra = extra_text[0] if isinstance(extra_text, list) and extra_text else str(extra_text)
        _write_json(str(out_p), {"text": str(val), "extra": str(extra)})
        return {"ui": {"text": [str(val)]}, "result": (str(val),)}


class AceStudioPlanOnly:
    """Generate editable Plan YAML (+ optional ABC score) via ComfyUI without DiT rendering."""

    OUTPUT_NODE = True
    CATEGORY = "ACE Studio"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("plan", "abc")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "caption": ("STRING", {"multiline": True, "default": ""}),
                "lyrics": ("STRING", {"multiline": True, "default": ""}),
                "duration": ("FLOAT", {"default": 600.0, "min": 0.0, "max": 600.0, "step": 0.04}),
                "auto_duration": ("BOOLEAN", {"default": True}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "generate_abc": ("BOOLEAN", {"default": True}),
                "save_path": ("STRING", {"default": ""}),
            },
            "optional": {
                "abc": ("STRING", {"multiline": True, "default": ""}),
                "plan": ("STRING", {"multiline": True, "default": ""}),
            },
        }

    def run(self, clip, caption, lyrics, duration, auto_duration, seed, generate_abc, save_path, abc="", plan=""):
        eff_dur = 600.0 if (auto_duration or duration <= 0) else max(5.0, min(600.0, float(duration)))
        tokens = clip.tokenize(
            caption,
            lyrics=lyrics,
            duration=eff_dur,
            seed=int(seed),
            plan=plan or "",
            use_abc=bool(generate_abc or (abc or "").strip()),
            abc=abc or "",
        )
        tokens["studio_bridge"] = True
        tokens["studio_plan_only"] = True
        tokens["studio_auto_duration"] = bool(auto_duration or duration <= 0)
        tokens["studio_save_state_path"] = save_path or ""
        cond = clip.encode_from_tokens_scheduled(tokens)
        meta = cond[0][1] if cond else {}
        out_plan = str(meta.get("plan") or "")
        out_abc = str(meta.get("abc") or "")
        return {"ui": {"plan": [out_plan], "abc": [out_abc]}, "result": (out_plan, out_abc)}


class AceStudioGenerateMusic:
    """Official-style ACE Flash music generation supporting Generate, Retake@t, and Rerender."""

    CATEGORY = "ACE Studio"
    RETURN_TYPES = ("CONDITIONING", "FLOAT")
    RETURN_NAMES = ("conditioning", "seconds")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "caption": ("STRING", {"multiline": True, "default": ""}),
                "lyrics": ("STRING", {"multiline": True, "default": ""}),
                "duration": ("FLOAT", {"default": 600.0, "min": 0.0, "max": 600.0, "step": 0.04}),
                "auto_duration": ("BOOLEAN", {"default": True}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "use_abc": ("BOOLEAN", {"default": True}),
                "mode": (["generate", "retake", "rerender"], {"default": "generate"}),
                "retake_at": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 600.0, "step": 0.5}),
                "source_codes_path": ("STRING", {"default": ""}),
                "save_state_path": ("STRING", {"default": ""}),
            },
            "optional": {
                "plan": ("STRING", {"multiline": True, "default": ""}),
                "abc": ("STRING", {"multiline": True, "default": ""}),
            },
        }

    def run(
        self,
        clip,
        caption,
        lyrics,
        duration,
        auto_duration,
        seed,
        use_abc,
        mode,
        retake_at,
        source_codes_path,
        save_state_path,
        plan="",
        abc="",
    ):
        eff_dur = 600.0 if (auto_duration or duration <= 0) else max(5.0, min(600.0, float(duration)))
        tokens = clip.tokenize(
            caption,
            lyrics=lyrics,
            duration=eff_dur,
            seed=int(seed),
            plan=plan or "",
            use_abc=bool(use_abc or (abc or "").strip()),
            abc=abc or "",
        )
        tokens["studio_bridge"] = True
        tokens["studio_mode"] = mode
        tokens["studio_retake_at"] = float(retake_at)
        tokens["studio_source_codes_path"] = source_codes_path or ""
        tokens["studio_save_state_path"] = save_state_path or ""
        tokens["studio_auto_duration"] = bool(auto_duration or duration <= 0)
        conditioning = clip.encode_from_tokens_scheduled(tokens)
        seconds = conditioning[0][1]["audio_codes"].shape[-1] / amf.FRAMES_PER_SECOND
        return (conditioning, float(seconds))


# ---------------------------------------------------------------------------
# 5) Official Streaming (768-frame Sliding-Window) & Whole-Song DiT Sampler
# ---------------------------------------------------------------------------
STREAM_CONTEXT = 256
STREAM_HOP = 512
STREAM_WINDOW = STREAM_CONTEXT + STREAM_HOP  # 768 frames = 30.72s


def _build_stream_windows(total_frames: int, streaming: bool, redo: int = 16) -> list[tuple[int, int, int, int]]:
    """Return list of (start, end, overlap, win_redo) matching official acemusic/timeline.py (fixed 768-frame windows)."""
    if total_frames <= 0:
        raise ValueError("audio_codes is empty")
    if not streaming or total_frames <= STREAM_WINDOW:
        return [(0, total_frames, 0, 0)]
    windows: list[tuple[int, int, int, int]] = []
    previous = 0
    while previous < total_frames:
        overlap = min(previous, STREAM_CONTEXT)
        start = previous - overlap
        end = min(total_frames, start + STREAM_WINDOW)
        win_redo = min(overlap, max(0, int(redo))) if overlap > 0 else 0
        windows.append((start, end, overlap, win_redo))
        previous = end
    return windows


def _flow_sigmas(steps: int, shift: float = 1.0) -> torch.Tensor:
    """Exact mirror of official acemusic/backend/pytorch/dit_sampling.py:euler_times."""
    steps = max(1, int(steps))
    u = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32)
    return (shift * u / (1.0 + (shift - 1.0) * u)).to(torch.float32)


def _adams_bashforth_weights(nodes: list[float], start: float, end: float) -> list[float]:
    """Two-point Gauss-Legendre quadrature weights matching official dit_sampling.py."""
    middle, half = (start + end) / 2.0, (start - end) / 2.0
    points = (middle - half / math.sqrt(3.0), middle + half / math.sqrt(3.0))

    def basis(index: int, x: float) -> float:
        value = 1.0
        for other, node in enumerate(nodes):
            if other != index:
                value *= (x - node) / (nodes[index] - node)
        return value

    return [sum(basis(index, x) for x in points) / 2.0 for index in range(len(nodes))]


@torch.no_grad()
def _windowed_flow_sampler(
    model_k,
    noise_x: torch.Tensor,
    sigmas: torch.Tensor,
    extra_args: dict[str, Any] | None = None,
    callback=None,
    disable=None,
    *,
    solver_name: str = "midpoint",
    ref_locked: torch.Tensor | None = None,
) -> torch.Tensor:
    """Official ACE-Music Flow ODE solver (midpoint / ab3 / euler) with locked-prefix continuation."""
    extra_args = {} if extra_args is None else extra_args
    device = noise_x.device
    times = sigmas.tolist()
    batch = noise_x.new_ones(noise_x.shape[0])
    locked = 0 if ref_locked is None else int(ref_locked.shape[-1])
    ref_dev = ref_locked.to(device=device, dtype=torch.float32) if locked > 0 else None
    noise_locked = noise_x[:, :, :locked].float() if locked > 0 else None

    eps = noise_x.float()
    x0 = torch.zeros_like(eps)

    def predict_velocity(cur_x0: torch.Tensor, cur_eps: torch.Tensor, t_val: float) -> torch.Tensor:
        state = (1.0 - t_val) * cur_x0 + t_val * cur_eps
        if locked > 0:
            state = state.clone()
            state[:, :, :locked] = (1.0 - t_val) * ref_dev + t_val * noise_locked
        denoised = model_k(state, batch * float(t_val), **extra_args).float()
        return (state - denoised) / float(t_val)

    if solver_name == "midpoint":
        for i in range(len(times) - 1):
            t, end = times[i], times[i + 1]
            if t == end:
                continue
            state = (1.0 - t) * x0 + t * eps
            first = predict_velocity(x0, eps, t)
            if callback is not None:
                callback(dict(x=state, i=i, sigma=sigmas[i], sigma_hat=sigmas[i], denoised=state - t * first))
            mid = (t + end) / 2.0
            middle = predict_velocity(state - t * first, state + (1.0 - t) * first, mid)
            x0 = state - t * middle
            eps = state + (1.0 - t) * middle
        return x0

    if solver_name == "euler":
        for i in range(len(times) - 1):
            t, end = times[i], times[i + 1]
            if t == end:
                continue
            state = (1.0 - t) * x0 + t * eps
            vel = predict_velocity(x0, eps, t)
            if callback is not None:
                callback(dict(x=state, i=i, sigma=sigmas[i], sigma_hat=sigmas[i], denoised=state - t * vel))
            x0 = state - t * vel
            eps = state + (1.0 - t) * vel
        return x0

    # ab3 (exact mirror of official dit_sampling.py:ab3_sample)
    history: list[tuple[float, torch.Tensor]] = []
    for i in range(len(times) - 1):
        t, end = times[i], times[i + 1]
        if t == end:
            continue
        step = t - end
        state = (1.0 - t) * x0 + t * eps
        vel = predict_velocity(x0, eps, t)
        if callback is not None:
            callback(dict(x=state, i=i, sigma=sigmas[i], sigma_hat=sigmas[i], denoised=state - t * vel))
        history = [(t, vel), *history[:2]]
        if i == 0:
            half = (state - t * vel, state + (1.0 - t) * vel)
            inc = predict_velocity(half[0], half[1], t - step / 2.0)
        else:
            weights = _adams_bashforth_weights([node for node, _ in history], t, end)
            inc = sum(w * v for w, (_, v) in zip(weights, history))
        x0 = state - t * inc
        eps = state + (1.0 - t) * inc
    return x0


class AceStudioStreamingDiT:
    """Official 768-frame sliding-window (or whole-song) DiT sampler running natively on ComfyUI."""

    CATEGORY = "ACE Studio"
    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("samples",)
    FUNCTION = "sample"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "conditioning": ("CONDITIONING",),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "steps": ("INT", {"default": 16, "min": 1, "max": 100}),
                "sampler": (["midpoint", "ab3", "euler"], {"default": "midpoint"}),
                "streaming": ("BOOLEAN", {"default": True}),
                "redo": ("INT", {"default": 16, "min": 0, "max": 64}),
            }
        }

    def sample(self, model, conditioning, seed, steps, sampler, streaming, redo):
        full_codes = conditioning[0][1]["audio_codes"]
        batch_size, total_frames = int(full_codes.shape[0]), int(full_codes.shape[-1])
        windows = _build_stream_windows(total_frames, bool(streaming), int(redo))
        shift = float(getattr(model.get_model_object("model_sampling"), "shift", 1.0))
        sigmas = _flow_sigmas(int(steps), shift=shift)
        pbar = comfy_utils.ProgressBar(len(windows))

        mode_label = f"streaming 768f ({len(windows)} windows, redo={redo})" if (streaming and len(windows) > 1) else "whole-song"
        print(
            f"[ACE-Studio] DiT {mode_label} | {sampler.upper()} {steps} steps | total_frames={total_frames}",
            flush=True,
        )

        acc: torch.Tensor | None = None
        t_all = time.perf_counter()
        for idx, (start, end, overlap, win_redo) in enumerate(windows):
            mm.throw_exception_if_processing_interrupted()
            t0 = time.perf_counter()
            win_len = end - start
            win_cond = []
            for emb, meta_dict in conditioning:
                d = dict(meta_dict)
                d["audio_codes"] = meta_dict["audio_codes"][:, start:end].contiguous()
                win_cond.append((emb, d))

            ref_locked = None
            if overlap > 0 and acc is not None:
                locked = overlap - win_redo
                if locked > 0:
                    ref_locked = acc[:, :, start : start + locked].contiguous()

            zero_latent = torch.zeros((batch_size, 128, win_len), dtype=torch.float32)
            win_seed = (int(seed) + idx * 1009) & 0xFFFFFFFFFFFFFFFF
            noise = comfy_sample.prepare_noise(zero_latent, win_seed)
            sampler_obj = comfy_samplers.KSAMPLER(
                _windowed_flow_sampler,
                extra_options={"solver_name": sampler, "ref_locked": ref_locked},
            )
            result = comfy_sample.sample_custom(
                model,
                noise,
                1.0,
                sampler_obj,
                sigmas,
                win_cond,
                [],
                zero_latent,
                disable_pbar=True,
                seed=win_seed,
            ).to(device="cpu", dtype=torch.float32)

            if overlap > 0 and acc is not None:
                ref = acc[:, :, start : start + overlap]
                locked = overlap - win_redo
                if locked > 0:
                    result[:, :, :locked] = ref[:, :, :locked]
                if win_redo > 0:
                    blend = torch.linspace(0.0, 1.0, win_redo, dtype=torch.float32)[None, None, :]
                    result[:, :, locked:overlap] = torch.lerp(
                        ref[:, :, locked:overlap], result[:, :, locked:overlap], blend
                    )
                acc = torch.cat([acc[:, :, :start], result], dim=-1)
            else:
                acc = result

            pbar.update(1)
            print(
                f"[ACE-Studio] DiT window {idx + 1}/{len(windows)} frames {start}–{end} ({win_len}f, "
                f"{sampler.upper()} {steps} steps): {time.perf_counter() - t0:.2f}s",
                flush=True,
            )

        print(
            f"[ACE-Studio] DiT done ({mode_label}) in {time.perf_counter() - t_all:.2f}s",
            flush=True,
        )
        return ({"samples": acc, "type": "audio", "downscale_ratio_temporal": 1920},)


NODE_CLASS_MAPPINGS = {
    "AceStudioSaveText": AceStudioSaveText,
    "AceStudioPlanOnly": AceStudioPlanOnly,
    "AceStudioGenerateMusic": AceStudioGenerateMusic,
    "AceStudioStreamingDiT": AceStudioStreamingDiT,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AceStudioSaveText": "ACE Studio: Save Text",
    "AceStudioPlanOnly": "ACE Studio: Plan & ABC Only",
    "AceStudioGenerateMusic": "ACE Studio: Generate / Retake / Rerender",
    "AceStudioStreamingDiT": "ACE Studio: Streaming / Whole-Song DiT",
}

#!/usr/bin/env python3
"""Model-agnostic multimodal evaluation flywheel CLI.

Composes local deterministic audio/video physics (`bench/preflight_audio.py`,
single-pass video stability + `bench/measure_audio_video_coupling.py` helpers,
stereo `S/M` width + mono-collapse detection, comparative DSP) with opt-in
remote evaluation via:
  - **Gemini Decisions API (`--backend decisions`, default):** `gemini-decision-1`
    at `POST https://generativelanguage.googleapis.com/v1beta/decisions` —
    evaluates all active factors + overall tier in ONE isolated prefill pass
    returning calibrated continuous scores, probabilities, and confidence with
    0 output tokens (~$0.10 / 1M input tokens).
  - **Gemini Interactions API (`--backend neon`):** `gemini-4-neon` via the
    compiled `gemini-api` CLI (`store: false`, `--auto-continue=false`, compact
    schema, configurable `--thinking-level`) for on-demand timestamped `moments`
    and prose diagnostics.

Owner ground-truth ratings and clip evaluations live strictly in an untracked
append-only JSONL ledger (`data/results/eval_flywheel.jsonl`).

Security & privacy boundaries:
  - Contains zero hardcoded songs, artists, clip paths, API keys, or machine paths.
  - Offline ($0, zero network) by default; remote evaluation runs only when
    `--with-gemini` is explicitly supplied, skips locally DSP-broken clips by
    default (`--skip-remote-if-dsp-broken`), deduplicates identical cached runs
    unless `--force-remote` is passed, and prints the exact scrubbed files and
    byte sizes leaving the machine.
  - Never prints, logs, or stores API keys; `--dry-run` never reads credentials
    and redacts auth headers and base64 payloads.
  - Refuses writing a ledger inside tracked repo paths (only untracked `data/`,
    `$H3_OUTPUT_DIR`, or system temp directories are accepted; `data/AGENTS.md`
    is explicitly refused).

Usage:
  "$PY" bench/eval_flywheel.py ingest <target...> [--task auto|music_cover|music_video|song_audio|av_scene] [--with-gemini] [--backend decisions|neon] [--audio-only]
  "$PY" bench/eval_flywheel.py rate <clip_id> --tier good|promising|bad|broken [--tags a,b] [--note "..."]
  "$PY" bench/eval_flywheel.py import-ratings <untracked_ratings.json_or_jsonl>
  "$PY" bench/eval_flywheel.py compare <clip_a> <clip_b> [--with-gemini] [--backend decisions|neon] [--audio-only]
  "$PY" bench/eval_flywheel.py report [--task ...] [--json]
"""

from __future__ import annotations

import argparse
import base64
from collections import defaultdict
from datetime import datetime
import hashlib
import json
import http.client
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any
import urllib.error
import urllib.request

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
REPO = BENCH_DIR.parent
for _p in (str(REPO), str(BENCH_DIR), str(REPO / "workflows")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import eval_rubrics as rubrics  # noqa: E402
import h3_audio_rules as ar  # noqa: E402
import h3_env  # noqa: E402
from lineage.probe import scrub_path  # noqa: E402
import preflight_audio as pa  # noqa: E402

h3_env.load()

DEFAULT_LEDGER = REPO / "data" / "results" / "eval_flywheel.jsonl"
DECISIONS_API_URL = "https://generativelanguage.googleapis.com/v1beta/decisions"
DEFAULT_BACKEND = "decisions"
DEFAULT_DECISIONS_MODEL = "gemini-decision-1"
DEFAULT_NEON_MODEL = "gemini-4-neon"
DEFAULT_GEMINI_MODEL = DEFAULT_DECISIONS_MODEL  # backward-compatible alias
DEFAULT_MEDIA_RESOLUTION = "low"
DEFAULT_THINKING_LEVEL = "low"
DEFAULT_HTTP_TIMEOUT_S = 120
MAX_DECISIONS_INLINE_BYTES = 32 * 1024 * 1024  # Safe cap well under Decisions 100 MB inline limit
MAX_NEON_INLINE_BYTES = 14 * 1024 * 1024       # Safe cap under CLI 20 MB base64 limit
MAX_INLINE_BYTES = MAX_NEON_INLINE_BYTES       # backward-compatible alias

VIDEO_EXTS: frozenset[str] = frozenset({".mp4", ".mov", ".mkv", ".webm", ".avi"})
AUDIO_EXTS: frozenset[str] = frozenset({".flac", ".wav", ".mp3", ".m4a", ".aac", ".ogg", ".opus"})
IMAGE_EXTS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp"})

_MIME_MAP: dict[str, tuple[str, str]] = {
    ".png": ("image", "image/png"),
    ".jpg": ("image", "image/jpeg"),
    ".jpeg": ("image", "image/jpeg"),
    ".webp": ("image", "image/webp"),
    ".flac": ("audio", "audio/flac"),
    ".wav": ("audio", "audio/wav"),
    ".mp3": ("audio", "audio/mp3"),
    ".m4a": ("audio", "audio/m4a"),
    ".aac": ("audio", "audio/aac"),
    ".ogg": ("audio", "audio/ogg"),
    ".opus": ("audio", "audio/opus"),
    ".mp4": ("video", "video/mp4"),
    ".mov": ("video", "video/mov"),
    ".avi": ("video", "video/avi"),
    ".webm": ("video", "video/webm"),
}

_DIALOGUE_TAG_RE = re.compile(r"<d>\s*(?:\[[^\]]+\]\s*)?(.*?)</d>", re.DOTALL)
_TRIM_START_RE = re.compile(r"(?:start|start_seconds)\s*=\s*(\d+(?:\.\d+)?)")
_TRIM_DUR_RE = re.compile(r"dur\s*=\s*(\d+(?:\.\d+)?)")
_ENCODE_DUR_RE = re.compile(r"\(\s*\d+f\s*=\s*(\d+(?:\.\d+)?)s\s*\)")


_SECRET_PAT_RE = re.compile(r"\b(?:AIza[0-9A-Za-z_-]{20,}|AQ\.[0-9A-Za-z._-]{16,})\b")


def _expand_path(raw: str) -> Path:
    return Path(os.path.expandvars(str(raw))).expanduser()


# ---------------------------------------------------------------------------
# Path & Ledger Safety Guards
# ---------------------------------------------------------------------------

def validate_ledger_path(ledger: Path) -> Path:
    """Refuse writing private evaluation ledgers inside git-tracked repo folders."""
    resolved = _expand_path(str(ledger)).resolve()
    repo_root = REPO.resolve()
    if resolved == (repo_root / "data" / "AGENTS.md").resolve():
        raise ValueError(f"Refusing to overwrite tracked repo file: {resolved}")

    allowed_roots: list[Path] = [
        (repo_root / "data").resolve(),
        Path(tempfile.gettempdir()).resolve(),
    ]
    for env_key in ("H3_OUTPUT_DIR", "H3_COMFY_OUTPUT"):
        val = os.environ.get(env_key)
        if val:
            cand_root = _expand_path(val).resolve()
            # Never allow a misconfigured env var pointing at repo_root or an ancestor (e.g. `/`)
            # to whitelist tracked repo files.
            if not repo_root.is_relative_to(cand_root):
                allowed_roots.append(cand_root)

    # Allow inside allowed roots, or completely outside the git repo tree.
    for root in allowed_roots:
        try:
            resolved.relative_to(root)
            return resolved
        except ValueError:
            continue
    try:
        resolved.relative_to(repo_root)
    except ValueError:
        return resolved
    raise ValueError(
        f"Refusing to write ledger inside tracked repo directory: {resolved}. "
        "Store ledgers under untracked `data/results/`, `$H3_OUTPUT_DIR`, or a temp dir."
    )


def load_ledger(ledger: Path) -> list[dict[str, Any]]:
    path = _expand_path(str(ledger))
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        rows.append(json.loads(s))
    return rows


def latest_by_clip_id(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Merge append-only rows by `clip_id` without letting stale subkeys or stale evals leak."""
    merged: dict[str, dict[str, Any]] = {}
    replace_blocks = frozenset({"dsp_cv", "perceptual", "rollup", "owner", "media"})
    for row in rows:
        if row.get("record_type") == "pairwise":
            continue
        cid = str(row.get("clip_id") or "").strip()
        if not cid:
            continue
        if cid not in merged:
            merged[cid] = dict(row)
            continue

        cur = merged[cid]
        rtype = row.get("record_type")

        # If a newer clip_eval has a changed media_fingerprint (or re-evaluates to DSP-broken with perceptual=None),
        # invalidate any stale perceptual/rollup from an older version of the clip.
        if rtype == "clip_eval":
            old_fp = cur.get("media_fingerprint")
            new_fp = row.get("media_fingerprint")
            fp_changed = bool(old_fp and new_fp and old_fp != new_fp)
            if fp_changed and row.get("perceptual") is None:
                cur["perceptual"] = None
                if row.get("rollup") is None:
                    cur["rollup"] = None
            elif row.get("perceptual") is None and isinstance(row.get("rollup"), dict):
                # Local DSP-broken re-ingest supersedes stale remote perceptual from an earlier run
                cur["perceptual"] = None

        for k, v in row.items():
            if v is None:
                continue
            if k == "recipe":
                if rtype == "clip_eval":
                    cur["recipe"] = {rk: rv for rk, rv in v.items() if rv is not None} if isinstance(v, dict) else v
                elif isinstance(v, dict):
                    nxt = dict(cur.get("recipe") or {})
                    for rk, rv in v.items():
                        if rv is not None and rk not in nxt:
                            nxt[rk] = rv
                    cur["recipe"] = nxt
            elif k in replace_blocks:
                # Never let partial owner_rating_import clobber an existing clip_eval dsp_cv
                if k == "dsp_cv" and rtype == "owner_rating_import" and isinstance(cur.get("dsp_cv"), dict) and cur["dsp_cv"]:
                    continue
                cur[k] = dict(v) if isinstance(v, dict) else v
            elif isinstance(v, dict) and isinstance(cur.get(k), dict):
                nxt = dict(cur[k])
                nxt.update(v)
                cur[k] = nxt
            else:
                cur[k] = v
    return merged


def append_ledger_row(ledger: Path, row: dict[str, Any]) -> None:
    safe = validate_ledger_path(ledger)
    safe.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(row, ensure_ascii=False) + "\n"
    with safe.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()


def _media_fingerprint(
    *,
    mp4: Path | None,
    audio: Path | None,
    ref_audio: Path | None,
    source_audio: Path | None,
    ref_images: list[Path],
    ref_audio_window: tuple[float, float | None] | None = None,
    source_audio_window: tuple[float, float | None] | None = None,
    ref3_audio: Path | None = None,
    ref3_audio_window: tuple[float, float | None] | None = None,
) -> str:
    """Fast deterministic fingerprint over media sizes, ns mtimes, and active slice windows."""
    h = hashlib.sha256()
    items: list[tuple[str, Path | None, tuple[float, float | None] | None]] = [
        ("mp4", mp4, None),
        ("audio", audio, None),
        ("ref_audio", ref_audio, ref_audio_window),
        ("source_audio", source_audio, source_audio_window),
        ("ref3_audio", ref3_audio, ref3_audio_window),
    ]
    for idx, img in enumerate(ref_images[:1]):
        items.append((f"ref_img_{idx}", img, None))
    for tag, path, win in items:
        if path is not None and path.is_file():
            st = path.stat()
            h.update(f"{tag}:{path.name}:{st.st_size}:{st.st_mtime_ns}:{win}|".encode("utf-8"))
        else:
            h.update(f"{tag}:none:{win}|".encode("utf-8"))
    return h.hexdigest()[:16]


def _eval_cache_key(
    *,
    backend: str,
    model: str,
    task: str,
    audio_only: bool,
    resolution_or_thinking: str,
    pass_dsp_context: bool,
    expected_lyrics: str | None,
    fingerprint: str,
) -> str:
    payload = json.dumps(
        [backend, model, task, audio_only, resolution_or_thinking, pass_dsp_context, expected_lyrics or "", fingerprint],
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def _find_cached_perceptual(
    ledger: Path,
    *,
    clip_id: str,
    cache_key: str,
) -> dict[str, Any] | None:
    """Return full cached `clip_eval` row if an identical remote eval already exists in the ledger."""
    path = _expand_path(str(ledger))
    if not path.is_file():
        return None
    for row in reversed(load_ledger(path)):
        if row.get("record_type") != "clip_eval" or row.get("clip_id") != clip_id:
            continue
        perc = row.get("perceptual")
        if isinstance(perc, dict) and perc.get("cache_key") == cache_key:
            return row
    return None


# ---------------------------------------------------------------------------
# Generic Job / Media Discovery (Zero Hardcoded Songs or Artists)
# ---------------------------------------------------------------------------

def _infer_stem_kind(spec: str | None) -> str:
    if not spec:
        return "unknown"
    name = Path(spec).name.lower()
    if "_voc_" in name or "_vocals_" in name or "vocal" in name:
        return "vocals_only"
    if "_inst_" in name or "instrumental" in name:
        return "instrumental"
    if "_mix_" in name or name.endswith((".mp4", ".webm", ".mp3")):
        return "full_mix"
    return "unknown"


def _extract_dialogue_lyrics(prompt_text: str) -> str | None:
    hits = [re.sub(r"\s+", " ", m.group(1)).strip() for m in _DIALOGUE_TAG_RE.finditer(prompt_text)]
    hits = [h for h in hits if h]
    return " / ".join(hits) if hits else None


def _pick_primary_video(job_dir: Path) -> Path | None:
    mp4s = sorted(p for p in job_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
    if not mp4s:
        return None
    muxed = [p for p in mp4s if p.name == "cover_muxed.mp4" or p.stem.endswith("_muxed")]
    if muxed:
        return sorted(muxed, key=lambda p: p.stat().st_size, reverse=True)[0]
    with_audio = [p for p in mp4s if "-audio" in p.stem or "_stereo" in p.stem]
    if with_audio:
        return sorted(with_audio, key=lambda p: p.stat().st_size, reverse=True)[0]
    non_pass1 = [p for p in mp4s if not p.name.startswith("pass1_")]
    if non_pass1:
        return sorted(non_pass1, key=lambda p: p.stat().st_size, reverse=True)[0]
    return sorted(mp4s, key=lambda p: p.stat().st_size, reverse=True)[0]


def _pick_primary_audio(job_dir: Path) -> Path | None:
    auds = sorted(p for p in job_dir.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS)
    if not auds:
        return None
    for prefix in ("pass2_cover_audio", "pass2_audio", "cover_audio"):
        matches = [p for p in auds if p.name.startswith(prefix)]
        if matches:
            return matches[-1]
    flacs = [p for p in auds if p.suffix.lower() == ".flac"]
    if flacs:
        return flacs[-1]
    return auds[-1]


def _probe_has_video_stream(path: Path) -> bool:
    """Return True if container file actually holds a readable video stream (distinguishes audio-only .webm)."""
    try:
        import cv2

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            return False
        ok, frame = cap.read()
        cap.release()
        return bool(ok and frame is not None and frame.size > 0)
    except Exception:
        return path.suffix.lower() != ".webm"


def discover_target(target: Path) -> dict[str, Any]:
    """Discover media files, optional refs, expected lyrics, and generic recipe metadata."""
    p = _expand_path(str(target))
    if not p.exists():
        raise FileNotFoundError(f"Target not found: {target}")

    info: dict[str, Any] = {
        "clip_id": p.stem if p.is_file() else p.name,
        "model_family": "unknown",
        "mp4": None,
        "audio": None,
        "ref_images": [],
        "ref_audio": None,
        "ref_audio_window": None,
        "source_audio": None,
        "source_audio_window": None,
        "ref3_audio": None,
        "ref3_audio_window": None,
        "expected_lyrics": None,
        "recipe": {},
    }

    if p.is_file():
        ext = p.suffix.lower()
        if ext in VIDEO_EXTS:
            if ext == ".webm" and not _probe_has_video_stream(p):
                info["audio"] = p
            else:
                info["mp4"] = p
                info["audio"] = p
        elif ext in AUDIO_EXTS:
            info["audio"] = p
        else:
            raise ValueError(f"Unsupported media file extension: {p.suffix}")
        return info

    # Directory target (e.g. ComfyUI job folder)
    info["mp4"] = _pick_primary_video(p)
    info["audio"] = _pick_primary_audio(p) or info["mp4"]
    recipe: dict[str, Any] = {}
    manifest_had_ref1 = False

    manifest_path = p / "audio_chain_manifest.json"
    if manifest_path.is_file():
        info["model_family"] = "minimax_h3"
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        recipe["pipeline"] = m.get("mode")
        recipe["use_sol"] = bool(m.get("sol_attention"))
        dc = m.get("dual_channel_unfreeze")
        if isinstance(dc, dict):
            if dc.get("steps") is not None:
                recipe["steps"] = dc.get("steps")
            recipe["unfreeze_step"] = dc.get("unfreeze_step")
            recipe["unfreeze_mode"] = dc.get("unfreeze_mode") or "fresh_noise"
            recipe["frozen_channel"] = dc.get("frozen_channel")
            recipe["source_gain_db"] = dc.get("gain_db")
        router = m.get("audio_ref_router")
        if isinstance(router, dict) and router.get("wired"):
            recipe["router_wired"] = True
            recipe["melody_end_percent"] = router.get("melody_end_percent")
            recipe["split_block"] = router.get("split_block")
            recipe["timbre_gain_late"] = router.get("timbre_gain_late")
            recipe["any_logit_bias_active"] = router.get("any_logit_bias_active")
        else:
            recipe["router_wired"] = False

        native_inputs = m.get("native_audio_inputs") or []
        for item in native_inputs:
            role = str(item.get("role") or "")
            fspec = item.get("file")
            trim_s = str(item.get("trim") or "")
            enc_s = str(item.get("encode") or "")
            m_start = _TRIM_START_RE.search(trim_s)
            m_dur = _TRIM_DUR_RE.search(trim_s) or _ENCODE_DUR_RE.search(enc_s)
            win = (
                float(m_start.group(1)) if m_start else 0.0,
                float(m_dur.group(1)) if m_dur else None,
            )
            resolved = pa.resolve_media_path(str(fspec)) if fspec else None
            if "<Audio 1>" in role:
                manifest_had_ref1 = True
                recipe["ref1_kind"] = _infer_stem_kind(fspec)
                if resolved is not None:
                    info["ref_audio"] = resolved
                    info["ref_audio_window"] = win
            elif "frozen" in role.lower() or "<Audio 2>" in role:
                recipe["source_guide_kind"] = _infer_stem_kind(fspec)
                if resolved is not None:
                    info["source_audio"] = resolved
                    info["source_audio_window"] = win
            elif "<Audio 3>" in role:
                recipe["ref3_kind"] = _infer_stem_kind(fspec)
                if resolved is not None:
                    info["ref3_audio"] = resolved
                    info["ref3_audio_window"] = win
        if isinstance(m.get("sol_attention"), dict) and recipe.get("steps") is None:
            if m["sol_attention"].get("steps") is not None:
                recipe["steps"] = m["sol_attention"].get("steps")

    # Scan candidate API graph JSONs in priority order (pass2 / dual_channel before pass1).
    graph_candidates = (
        sorted(p.glob("pass2*graph*.json"))
        + sorted(p.glob("dual_channel*graph*.json"))
        + sorted(p.glob("*graph*.json"))
        + sorted(p.glob("*_api.json"))
    )
    seen_graphs: set[Path] = set()
    seen_primary_graph = False
    for gp in graph_candidates:
        if gp in seen_graphs:
            continue
        seen_graphs.add(gp)
        is_pass1 = gp.name.lower().startswith("pass1")
        try:
            g = json.loads(gp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(g, dict):
            continue
        if info["model_family"] == "unknown":
            if any(isinstance(n, dict) and "MiniMaxH3" in str(n.get("class_type", "")) for n in g.values()):
                info["model_family"] = "minimax_h3"

        load_audios: list[tuple[str, Path]] = []
        load_audio_map: dict[str, Path] = {}
        audio_windows: dict[str, tuple[float, float | None]] = {}
        target_dur_s: float | None = None
        frozen_src_nid: str | None = None
        ref_chain_nids: list[str] = []

        def _walk_audio_chain(link: Any) -> tuple[str | None, tuple[float, float | None] | None]:
            cur = link
            trim_win: tuple[float, float | None] | None = None
            for _ in range(12):
                if not (isinstance(cur, list) and cur and isinstance(cur[0], (str, int))):
                    return None, trim_win
                cnid = str(cur[0])
                cnode = g.get(cnid)
                if not isinstance(cnode, dict):
                    return None, trim_win
                cct = str(cnode.get("class_type") or "")
                cins = cnode.get("inputs") or {}
                if cct == "LoadAudio":
                    return cnid, trim_win
                if cct == "TrimAudioDuration" and trim_win is None:
                    try:
                        st = float(cins.get("start_index") or 0.0)
                    except (TypeError, ValueError):
                        st = 0.0
                    raw_d = cins.get("duration")
                    try:
                        dur = float(raw_d) if raw_d is not None and float(raw_d) > 0 else None
                    except (TypeError, ValueError):
                        dur = None
                    trim_win = (st, dur)
                cur = cins.get("audio")
            return None, trim_win

        def _trace_ref_audio_order(encode_refs_link: Any) -> list[str]:
            chain: list[str] = []
            cur = encode_refs_link
            for _ in range(24):
                if not (isinstance(cur, list) and cur and isinstance(cur[0], (str, int))):
                    break
                cnid = str(cur[0])
                cnode = g.get(cnid)
                if not isinstance(cnode, dict):
                    break
                cct = str(cnode.get("class_type") or "")
                cins = cnode.get("inputs") or {}
                if cct == "MiniMaxH3AppendRefAudio":
                    lnid, trim_win = _walk_audio_chain(cins.get("audio"))
                    if lnid is not None:
                        chain.append(lnid)
                        if trim_win is not None and lnid not in audio_windows:
                            audio_windows[lnid] = trim_win
                cur = cins.get("references")
            chain.reverse()
            return chain

        for nid, node in g.items():
            if not isinstance(node, dict):
                continue
            ct = str(node.get("class_type") or "")
            ins = node.get("inputs") or {}
            if ct == "LoadImage" and isinstance(ins.get("image"), str):
                resolved = pa.resolve_media_path(ins["image"])
                if resolved is not None and resolved not in info["ref_images"]:
                    info["ref_images"].append(resolved)
            elif ct == "LoadAudio" and isinstance(ins.get("audio"), str):
                resolved = pa.resolve_media_path(ins["audio"])
                if resolved is not None:
                    snid = str(nid)
                    load_audios.append((snid, resolved))
                    load_audio_map[snid] = resolved
            elif ct == "MiniMaxH3EncodeReferences":
                if isinstance(ins.get("length"), int) and ins["length"] > 0:
                    target_dur_s = round(ins["length"] / 24.0, 4)
                if not ref_chain_nids:
                    ref_chain_nids = _trace_ref_audio_order(ins.get("references"))
            elif ct == "MiniMaxH3ReferenceToVideo" and not ref_chain_nids:
                for ak in ("audio_1", "audio_2", "audio_3"):
                    lnid, trim_win = _walk_audio_chain(ins.get(ak))
                    if lnid is not None:
                        ref_chain_nids.append(lnid)
                        if trim_win is not None and lnid not in audio_windows:
                            audio_windows[lnid] = trim_win
            elif not (is_pass1 and seen_primary_graph):
                if ct == "BasicScheduler" and recipe.get("steps") is None and isinstance(ins.get("steps"), int):
                    recipe["steps"] = ins["steps"]
                elif ct == "MiniMaxH3UnfreezeAudioChannel" and "unfreeze_mode" not in recipe:
                    recipe["unfreeze_mode"] = ins.get("unfreeze_mode") or "fresh_noise"
                elif ct == "MiniMaxH3AudioRefRouter" and "router_wired" not in recipe:
                    recipe["router_wired"] = True
                    for rk in ("melody_end_percent", "split_block", "timbre_gain_late"):
                        if ins.get(rk) is not None:
                            recipe[rk] = ins[rk]
                elif ct == "MiniMaxH3PromptOnReferences" and isinstance(ins.get("prompt"), str) and not info["expected_lyrics"]:
                    ptxt = ins["prompt"]
                    recipe.setdefault("prompt_words", len(ptxt.split()))
                    lyr = _extract_dialogue_lyrics(ptxt)
                    if lyr:
                        info["expected_lyrics"] = lyr

        # Resolve per-LoadAudio trim/freeze windows across TrimAudioDuration & FreezeAudio nodes
        for node in g.values():
            if not isinstance(node, dict):
                continue
            ct = str(node.get("class_type") or "")
            ins = node.get("inputs") or {}
            if ct == "TrimAudioDuration":
                lnid, _ = _walk_audio_chain(ins.get("audio"))
                if lnid is not None and lnid not in audio_windows:
                    try:
                        st = float(ins.get("start_index") or 0.0)
                    except (TypeError, ValueError):
                        st = 0.0
                    raw_d = ins.get("duration")
                    try:
                        dur = float(raw_d) if raw_d is not None and float(raw_d) > 0 else None
                    except (TypeError, ValueError):
                        dur = None
                    audio_windows[lnid] = (st, dur)
            elif ct in ("MiniMaxH3FreezeAudioChannel", "MiniMaxH3FreezeAudio"):
                lnid, trim_win = _walk_audio_chain(ins.get("audio"))
                if lnid is not None:
                    frozen_src_nid = lnid
                    if trim_win is not None:
                        audio_windows[lnid] = trim_win
                    elif lnid not in audio_windows:
                        try:
                            st = float(ins.get("start_seconds") or 0.0)
                        except (TypeError, ValueError):
                            st = 0.0
                        audio_windows[lnid] = (st, target_dur_s)

        # Ordered candidate list: explicit reference chain order first, then remaining non-frozen LoadAudios
        ordered_ref_nids: list[str] = [n for n in ref_chain_nids if n in load_audio_map]
        for n, _path in load_audios:
            if n not in ordered_ref_nids and n != frozen_src_nid:
                ordered_ref_nids.append(n)

        ref_nid: str | None = None
        if not info["ref_audio"] and not manifest_had_ref1 and ordered_ref_nids:
            for cand_nid in ordered_ref_nids:
                cand_path = load_audio_map[cand_nid]
                if info["source_audio"] is not None and cand_path == info["source_audio"]:
                    continue
                ref_nid = cand_nid
                info["ref_audio"] = cand_path
                info["ref_audio_window"] = audio_windows.get(cand_nid)
                recipe.setdefault("ref1_kind", _infer_stem_kind(str(cand_path)))
                break

        if not info["source_audio"] and load_audios:
            src_nid: str | None = None
            if frozen_src_nid and frozen_src_nid in load_audio_map and frozen_src_nid != ref_nid:
                src_nid = frozen_src_nid
            else:
                rem = [n for n in ordered_ref_nids if n != ref_nid]
                if rem:
                    src_nid = rem[0]
            if src_nid is not None:
                info["source_audio"] = load_audio_map[src_nid]
                info["source_audio_window"] = audio_windows.get(src_nid)
                recipe.setdefault("source_guide_kind", _infer_stem_kind(str(load_audio_map[src_nid])))

        if not info["ref3_audio"] and len(ref_chain_nids) >= 3 and ref_chain_nids[2] in load_audio_map:
            r3_nid = ref_chain_nids[2]
            info["ref3_audio"] = load_audio_map[r3_nid]
            info["ref3_audio_window"] = audio_windows.get(r3_nid)
            recipe.setdefault("ref3_kind", _infer_stem_kind(str(load_audio_map[r3_nid])))

        if not is_pass1:
            seen_primary_graph = True

    prompts_path = p / "prompts.json"
    if prompts_path.is_file():
        try:
            pr = json.loads(prompts_path.read_text(encoding="utf-8"))
            if isinstance(pr, dict):
                prompt_text = (
                    pr.get("dual_channel")
                    or pr.get("pass2")
                    or next((v for v in pr.values() if isinstance(v, str) and v.strip()), None)
                )
                if isinstance(prompt_text, str):
                    recipe["prompt_words"] = len(prompt_text.split())
                    if "detailed_description:" in prompt_text:
                        dd = prompt_text.split("detailed_description:", 1)[1].split("overall_soundscape:", 1)[0]
                        recipe["detailed_desc_words"] = len(dd.split())
                    lyr = _extract_dialogue_lyrics(prompt_text)
                    if lyr:
                        info["expected_lyrics"] = lyr
        except Exception as exc:
            print(f"[eval_flywheel] warn: failed parsing {prompts_path.name}: {exc}", file=sys.stderr)

    recipe["n_ref_images"] = len(info["ref_images"])
    info["recipe"] = {k: v for k, v in recipe.items() if v is not None}
    return info


# ---------------------------------------------------------------------------
# Local $0 Deterministic Audio + Single-Pass Video & A/V Physics
# ---------------------------------------------------------------------------

def _decode_mono_32k(
    path: Path,
    *,
    start_s: float = 0.0,
    duration_s: float | None = 30.0,
) -> np.ndarray:
    arr = pa._decode_f32(path, start_s=start_s, duration_s=duration_s, sample_rate=32000, channels=1)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2:
        # preflight_audio._decode_f32 returns (channels, n_samples)
        arr = arr.mean(axis=0) if arr.shape[0] <= 8 else arr.mean(axis=1)
    return arr.reshape(-1)


def _sub_bass_envelope(x: np.ndarray, sr: int = 32000, hop: int = 800, cutoff_hz: float = 180.0) -> np.ndarray:
    n_fft = 2048
    if len(x) < n_fft:
        return np.zeros(1, dtype=np.float64)
    win = np.hanning(n_fft)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    mask = (freqs >= 25.0) & (freqs <= cutoff_hz)
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop]
    spec = np.abs(np.fft.rfft(frames * win, axis=-1))[:, mask]
    return np.sqrt(np.mean(spec * spec, axis=-1)).astype(np.float64)


def _pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    n = min(len(a), len(b))
    if n < 4:
        return None
    aa = a[:n] - a[:n].mean()
    bb = b[:n] - b[:n].mean()
    den = float(np.sqrt(np.dot(aa, aa) * np.dot(bb, bb)))
    if den <= 1e-12:
        return 0.0
    return round(float(np.dot(aa, bb) / den), 4)


def _best_lag_corr(a: np.ndarray, b: np.ndarray, max_lag: int = 6) -> float | None:
    n = min(len(a), len(b))
    if n < max_lag * 2 + 4:
        return _pearson(a, b)
    best: float | None = None
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            c = _pearson(a[lag:n], b[: n - lag])
        else:
            c = _pearson(a[: n + lag], b[-lag:n])
        if c is not None and (best is None or c > best):
            best = c
    return best


def _chroma_110_1200(x: np.ndarray, sr: int = 32000) -> np.ndarray:
    n_fft = 8192
    hop = 2048
    pc = np.zeros(12, dtype=np.float64)
    if len(x) < n_fft:
        return pc
    win = np.hanning(n_fft)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    mask = (freqs >= 110.0) & (freqs <= 1200.0)
    midi = 69.0 + 12.0 * np.log2(freqs[mask] / 440.0)
    bins = np.round(midi).astype(int) % 12
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop]
    mag2 = np.abs(np.fft.rfft(frames * win, axis=-1))[:, mask] ** 2
    total_mag2 = mag2.sum(axis=0)
    pc = np.bincount(bins, weights=total_mag2, minlength=12).astype(np.float64)
    norm = float(np.linalg.norm(pc))
    return pc / norm if norm > 1e-12 else pc


def _midclip_rms_jump_db(x: np.ndarray, sr: int = 32000) -> float | None:
    """Max consecutive 0.5 s RMS step across the interior (1.0 s .. dur-1.0 s)."""
    win = int(0.5 * sr)
    if len(x) < win * 6:
        return None
    db_vals = []
    for i in range(win * 2, len(x) - win * 2, win):
        rms = float(np.sqrt(np.mean(x[i : i + win] ** 2)))
        db_vals.append(20.0 * math.log10(max(rms, 1e-7)))
    if len(db_vals) < 2:
        return None
    jumps = [abs(db_vals[i] - db_vals[i - 1]) for i in range(1, len(db_vals))]
    return round(max(jumps), 2)


def _video_and_av_metrics(
    mp4: Path,
    cand_mono: np.ndarray | None,
    *,
    audio_sr: int = 32000,
    width: int = 160,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Decode video ONCE to compute both temporal stability and beat/mouth A/V coupling."""
    import cv2
    import measure_audio_video_coupling as mavc

    cap = cv2.VideoCapture(str(mp4))
    if not cap.isOpened():
        return {}, {}

    raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    fps = raw_fps if (math.isfinite(raw_fps) and raw_fps > 0.0) else 24.0
    full_w = 0.0
    cascade = None
    if hasattr(cv2, "CascadeClassifier"):
        try:
            xml = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            if Path(xml).is_file():
                c = cv2.CascadeClassifier(xml)
                if not c.empty():
                    cascade = c
        except Exception:
            cascade = None

    frames_list: list[np.ndarray] = []
    face_boxes: list[tuple[int, int, int, int]] = []
    idx = 0
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            h, w = bgr.shape[:2]
            if full_w <= 0:
                full_w = float(w)
            gray_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            if cascade is not None and idx % 6 == 0:
                found = cascade.detectMultiScale(gray_full, 1.1, 5, minSize=(40, 40))
                if len(found):
                    fx, fy, fw, fh = max(found, key=lambda b: b[2] * b[3])
                    face_boxes.append((int(fx), int(fy), int(fw), int(fh)))
            h_small = max(1, int(h * width / w))
            small = cv2.resize(gray_full, (width, h_small), interpolation=cv2.INTER_AREA).astype(np.float32)
            frames_list.append(small)
            idx += 1
    finally:
        cap.release()

    if not frames_list:
        return {}, {}

    frames = np.stack(frames_list)  # (N, H_s, W_s), float32 in 0..255
    n_frames = len(frames)
    if n_frames < 2:
        return {"video_frames": n_frames}, {}

    # 1. Video temporal stability (normalized to 0..1 to preserve exact thresholds)
    norm_frames = frames / 255.0
    lumas = norm_frames.mean(axis=(1, 2)).astype(np.float64)
    deltas = np.abs(np.diff(norm_frames, axis=0)).mean(axis=(1, 2)).astype(np.float64)
    luma_diffs = np.abs(np.diff(lumas))
    seam_idx = [i - 1 for i in range(17, n_frames, 17) if i - 1 < len(luma_diffs)]
    max_seam_luma = float(np.max(luma_diffs[seam_idx])) * 255.0 if seam_idx else 0.0
    med_luma = float(np.median(luma_diffs)) * 255.0 if len(luma_diffs) else 0.0
    video_stability = {
        "video_frames": n_frames,
        "mean_frame_delta": round(float(deltas.mean()), 5),
        "max_frame_delta": round(float(deltas.max()), 5),
        "frozen_frame_frac": round(float(np.mean(deltas < 0.001)), 4),
        "unintended_cut_count": int(np.sum(deltas > 0.12)),
        "max_17k_seam_luma_jump": round(max_seam_luma, 3),
        "median_luma_step": round(med_luma, 3),
    }

    # 2. Beat & mouth A/V coupling isolated so coupling errors never discard video_stability
    av_coupling: dict[str, Any] = {}
    try:
        wav = cand_mono
        sr = audio_sr
        if wav is None or len(wav) == 0:
            try:
                wav, sr = mavc.load_audio(str(mp4))
            except Exception:
                wav = None

        max_lag = 4
        min_coupling_frames = 2 * (max_lag + 12) + 1  # rng.integers(max_lag+12, n-max_lag-12) requires low < high
        if wav is not None and len(wav) > 0 and sr > 0:
            # Align video frame span to decoded audio span so >30 s clips never pad trailing silence
            max_aud_frames = int(math.floor((len(wav) / float(sr)) * fps))
            use_n = min(n_frames, max_aud_frames)
            if use_n >= min_coupling_frames:
                use_frames = frames[:use_n]
                beat_motion = mavc.motion_energy(use_frames)
                onset_env = mavc.onset_envelope(wav, sr, use_n, fps)
                beat_res = mavc.coupling(beat_motion, onset_env, max_lag)

                H, W = use_frames.shape[1], use_frames.shape[2]
                if face_boxes and full_w > 0:
                    bx, by, bw, bh = np.median(np.array(face_boxes), axis=0).astype(int)
                    scale = W / full_w
                    y0 = max(0, min(H - 1, int((by + 0.62 * bh) * scale)))
                    y1 = max(y0 + 1, min(H, int((by + bh) * scale)))
                    x0 = max(0, min(W - 1, int(bx * scale)))
                    x1 = max(x0 + 1, min(W, int((bx + bw) * scale)))
                    region = (y0, y1, x0, x1)
                else:
                    region = (int(0.50 * H), int(0.78 * H), int(0.35 * W), int(0.65 * W))

                mouth_motion = mavc.motion_energy(use_frames, region)
                rms_env = mavc.rms_envelope(wav, sr, use_n, fps)
                mouth_res = mavc.coupling(mouth_motion, rms_env, max_lag)
                loud = rms_env > 0.2 * float(rms_env.max())
                quiet = ~loud
                loud_over_quiet = (
                    round(float(mouth_motion[loud].mean() / (mouth_motion[quiet].mean() + 1e-9)), 3)
                    if loud.any() and quiet.any()
                    else None
                )
                av_coupling = {
                    "beat_corr_lag0": beat_res.get("corr_lag0"),
                    "beat_z_lag0": beat_res.get("z_lag0"),
                    "mouth_corr_lag0": mouth_res.get("corr_lag0"),
                    "mouth_z_lag0": mouth_res.get("z_lag0"),
                    "mouth_loud_quiet_ratio": loud_over_quiet,
                }
    except Exception as exc:
        print(f"[eval_flywheel] warn: av_coupling: {type(exc).__name__}: {exc}", file=sys.stderr)

    return video_stability, av_coupling


def collect_local_dsp_cv(
    *,
    mp4: Path | None,
    audio: Path | None,
    ref_audio: Path | None,
    source_audio: Path | None,
    ref_audio_window: tuple[float, float | None] | None = None,
    source_audio_window: tuple[float, float | None] | None = None,
) -> dict[str, Any]:
    """Run all local $0 deterministic audio, comparative DSP, video, and A/V checks."""
    out: dict[str, Any] = {}
    warnings: list[str] = []
    cand_mono: np.ndarray | None = None
    cand_dur: float | None = None
    cand_sub180: np.ndarray | None = None
    cand_chroma: np.ndarray | None = None

    def _warn(stage: str, exc: Exception) -> None:
        msg = f"{stage}: {type(exc).__name__}: {exc}"
        warnings.append(msg)
        print(f"[eval_flywheel] warn: {msg}", file=sys.stderr)

    if audio is not None and audio.is_file():
        try:
            _probe, metrics = pa.inspect_slice(audio, role="output")
            cand_dur = float(metrics.duration_s)
            bands = metrics.psd_bands_db if isinstance(metrics.psd_bands_db, dict) else {}
            air_db = bands.get("3k_8khz")
            if air_db is None:
                for bk, bv in bands.items():
                    if "3" in bk and "8" in bk:
                        air_db = bv
                        break
            b_1_3k = bands.get("1k_3khz")
            honk_db = round(float(b_1_3k - air_db), 2) if (b_1_3k is not None and air_db is not None) else None

            findings = ar.evaluate_health(metrics)
            verdict = "PASS"
            for lvl in ("FAIL", "WARN"):
                if any(f.level == lvl for f in findings):
                    verdict = lvl
                    break

            sm_full = float(metrics.side_mid_full_db)
            sm_mid = float(metrics.side_mid_mid_db)
            sm_high = float(metrics.side_mid_high_db)
            mono_collapse = bool(
                int(metrics.source_channels) >= 2
                and (
                    sm_full < rubrics.MONO_COLLAPSE_SIDE_MID_DB
                    or (float(metrics.lr_mid) > 0.995 and float(metrics.lr_high) > 0.95)
                )
            )
            out["audio_health"] = {
                "duration_s": round(float(metrics.duration_s), 3),
                "sample_rate": int(metrics.source_sample_rate),
                "channels": int(metrics.source_channels),
                "rms_dbfs": round(float(metrics.rms_dbfs), 2),
                "peak_dbfs": round(float(metrics.peak_dbfs), 2),
                "crest_db": round(float(metrics.crest_db), 2),
                "flatness_1k_4k": round(float(metrics.flatness_1k_4k), 4),
                "air_3k_8k_db": round(float(air_db), 2) if air_db is not None else None,
                "honk_1k3_minus_3k8_db": honk_db,
                "lr_mid": round(float(metrics.lr_mid), 4),
                "lr_high": round(float(metrics.lr_high), 4),
                "side_mid_full_db": round(sm_full, 2),
                "side_mid_mid_db": round(sm_mid, 2),
                "side_mid_high_db": round(sm_high, 2),
                "mono_collapse": mono_collapse,
                "clipped": int(metrics.clipped_samples),
                "preflight_verdict": verdict,
            }
            try:
                cand_mono = _decode_mono_32k(audio, start_s=0.0, duration_s=min(120.0, cand_dur + 0.5))
                jump_db = _midclip_rms_jump_db(cand_mono)
                if jump_db is not None:
                    out["midclip_rms_jump_db"] = jump_db
            except Exception as exc:
                _warn("cand_audio_decode", exc)
                cand_mono = None
        except Exception as exc:
            _warn("audio_health", exc)

    if cand_mono is not None and ref_audio is not None and ref_audio.is_file():
        try:
            r_start, r_dur = ref_audio_window or (0.0, 15.0)
            ref_mono = _decode_mono_32k(ref_audio, start_s=r_start, duration_s=r_dur or 15.0)
            cand_sub180 = _sub_bass_envelope(cand_mono)
            cand_chroma = _chroma_110_1200(cand_mono)
            out["sub180_corr_vs_ref"] = _best_lag_corr(cand_sub180, _sub_bass_envelope(ref_mono))
            out["chroma_sim_vs_ref"] = round(float(np.dot(cand_chroma, _chroma_110_1200(ref_mono))), 4)
        except Exception as exc:
            _warn("ref_audio_compare", exc)

    if cand_mono is not None and source_audio is not None and source_audio.is_file():
        try:
            s_start, s_dur = source_audio_window or (0.0, cand_dur or 15.0)
            src_mono = _decode_mono_32k(source_audio, start_s=s_start, duration_s=s_dur or cand_dur or 15.0)
            if cand_sub180 is None:
                cand_sub180 = _sub_bass_envelope(cand_mono)
            if cand_chroma is None:
                cand_chroma = _chroma_110_1200(cand_mono)
            out["sub180_corr_vs_source"] = _best_lag_corr(cand_sub180, _sub_bass_envelope(src_mono))
            out["chroma_sim_vs_source"] = round(float(np.dot(cand_chroma, _chroma_110_1200(src_mono))), 4)
        except Exception as exc:
            _warn("source_audio_compare", exc)

    if mp4 is not None and mp4.is_file():
        try:
            v_stab, av_coup = _video_and_av_metrics(mp4, cand_mono, audio_sr=32000)
            if v_stab:
                out["video_stability"] = v_stab
            if av_coup:
                out["av_coupling"] = av_coup
        except Exception as exc:
            _warn("video_av_metrics", exc)

    if warnings:
        out["dsp_warnings"] = warnings
    return out


# ---------------------------------------------------------------------------
# Inline Media Preparation (Lossless Audio Packing + Ref Image Downscaling)
# ---------------------------------------------------------------------------

def _mime_for_path(path: Path) -> tuple[str, str]:
    ext = path.suffix.lower()
    if ext not in _MIME_MAP:
        raise ValueError(f"Unsupported inline attachment format: {path.suffix}")
    return _MIME_MAP[ext]


def _prepare_inline_audio_attachment(
    path: Path,
    *,
    window: tuple[float, float | None] | None,
    tmp_dir: Path,
    tag: str,
    max_untrimmed_s: float | None = 15.0,
) -> Path:
    """Slice to the active window and lossless-FLAC pack non-FLAC/video/oversized audio."""
    start_s, dur_s = window or (0.0, None)
    ext = path.suffix.lower()
    size = path.stat().st_size
    is_video_container = ext in VIDEO_EXTS
    needs_slice = start_s > 1e-6 or dur_s is not None
    needs_pack = is_video_container or (ext != ".flac" and size > 1500 * 1024) or size > 4 * 1024 * 1024
    if not (needs_slice or needs_pack):
        return path
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        if is_video_container:
            raise RuntimeError(f"ffmpeg is required to extract audio from video container {path.name}")
        return path
    eff_dur_s = dur_s
    if eff_dur_s is None and max_untrimmed_s is not None and (is_video_container or size > 2 * 1024 * 1024):
        eff_dur_s = max_untrimmed_s
    out_flac = tmp_dir / f"{tag}.flac"
    cmd = [ffmpeg, "-y", "-v", "error"]
    if start_s > 1e-6:
        cmd.extend(["-ss", f"{start_s:.4f}"])
    cmd.extend(["-i", str(path)])
    if eff_dur_s is not None:
        cmd.extend(["-t", f"{eff_dur_s:.4f}"])
    cmd.extend(["-vn", "-ar", "32000", "-c:a", "flac", str(out_flac)])
    proc = subprocess.run(cmd, capture_output=True, text=True, shell=False, check=False, timeout=60)
    if proc.returncode == 0 and out_flac.is_file() and out_flac.stat().st_size > 0:
        return out_flac
    if is_video_container:
        raise RuntimeError(
            f"Failed extracting audio track from video container {path.name}: {proc.stderr.strip()[:200]}"
        )
    return path


def _prepare_inline_video_attachment(
    path: Path,
    *,
    tmp_dir: Path,
    tag: str,
) -> Path:
    """Remux unsupported video containers (e.g. `.mkv`) to `.mp4` for inline API upload."""
    ext = path.suffix.lower()
    if ext in _MIME_MAP:
        return path
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise ValueError(f"Unsupported inline video format {ext!r} and ffmpeg is not available to remux")
    out_mp4 = tmp_dir / f"{tag}.mp4"
    proc = subprocess.run(
        [ffmpeg, "-y", "-v", "error", "-i", str(path), "-c", "copy", "-movflags", "+faststart", str(out_mp4)],
        capture_output=True, text=True, shell=False, check=False, timeout=60,
    )
    if proc.returncode == 0 and out_mp4.is_file() and out_mp4.stat().st_size > 0:
        return out_mp4
    proc2 = subprocess.run(
        [
            ffmpeg, "-y", "-v", "error", "-i", str(path),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart",
            str(out_mp4),
        ],
        capture_output=True, text=True, shell=False, check=False, timeout=120,
    )
    if proc2.returncode == 0 and out_mp4.is_file() and out_mp4.stat().st_size > 0:
        return out_mp4
    raise RuntimeError(f"Failed converting {path.name} to MP4: {proc2.stderr.strip()[:200]}")


def _prepare_inline_image_attachment(
    path: Path,
    *,
    tmp_dir: Path,
    tag: str,
    max_dim: int = 512,
) -> Path:
    """Downscale large reference stills to compact RGB JPEG (~30-60 KB) for fast inline upload."""
    if not path.is_file() or path.stat().st_size <= 120 * 1024:
        return path
    try:
        from PIL import Image

        with Image.open(path) as im:
            im = im.convert("RGB")
            w, h = im.size
            if max(w, h) > max_dim:
                scale = max_dim / float(max(w, h))
                im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
            out_jpg = tmp_dir / f"{tag}.jpg"
            im.save(out_jpg, format="JPEG", quality=85, optimize=True)
            if out_jpg.is_file() and out_jpg.stat().st_size < path.stat().st_size:
                return out_jpg
    except Exception:
        pass
    return path


# ---------------------------------------------------------------------------
# Primary Backend: Gemini Decisions API (`gemini-decision-1`, 0 Output Tokens)
# ---------------------------------------------------------------------------

def _sanitize_error_text(text: str, secret: str | None = None) -> str:
    cleaned = text
    if secret and len(secret) >= 6:
        cleaned = cleaned.replace(secret, "[REDACTED]")
    cleaned = _SECRET_PAT_RE.sub("[REDACTED]", cleaned)
    return cleaned[:600]


def _parse_yaml_api_key(cfg_text: str) -> str | None:
    """Parse `security.api_key` or top-level `api_key` cleanly, respecting quotes and inline comments."""
    try:
        import yaml  # type: ignore

        loaded = yaml.safe_load(cfg_text)
        if isinstance(loaded, dict):
            sec = loaded.get("security")
            if isinstance(sec, dict) and isinstance(sec.get("api_key"), str) and sec["api_key"].strip():
                return sec["api_key"].strip()
            if isinstance(loaded.get("api_key"), str) and loaded["api_key"].strip():
                return loaded["api_key"].strip()
    except Exception:
        pass
    for raw_line in cfg_text.splitlines():
        line = raw_line.strip()
        if line.startswith("#") or ":" not in line:
            continue
        k, v = line.split(":", 1)
        if k.strip() != "api_key":
            continue
        v = v.strip()
        if v and v[0] in ('"', "'"):
            q = v[0]
            end = v.find(q, 1)
            val = v[1:end] if end != -1 else v.strip(q)
        else:
            val = v.split("#", 1)[0].strip()
        if val:
            return val
    return None


def _resolve_decisions_api_key() -> str:
    """Resolve Gemini API key strictly at live-request time (never called in --dry-run).

    Resolution order matches official `gemini-api` tooling:
      1. `GEMINI_API_KEY` environment variable
      2. Standard user config file (`$GEMINI_CONFIG_FILE` or `${XDG_CONFIG_HOME:-~/.config}/gemini-api/config.yaml`)
    """
    env_key = (os.environ.get("GEMINI_API_KEY") or "").strip()
    if env_key:
        return env_key

    cfg_override = os.environ.get("GEMINI_CONFIG_FILE")
    if cfg_override:
        cfg_path = _expand_path(cfg_override)
    else:
        xdg = os.environ.get("XDG_CONFIG_HOME")
        cfg_base = _expand_path(xdg) if xdg else (Path.home() / ".config")
        cfg_path = cfg_base / "gemini-api" / "config.yaml"

    if cfg_path.is_file():
        key = _parse_yaml_api_key(cfg_path.read_text(encoding="utf-8"))
        if key:
            return key

    raise RuntimeError(
        "No Gemini API key found for Decisions API. Export GEMINI_API_KEY or run `gemini-api configure --no-keyring`."
    )


def build_decisions_payload(
    *,
    attachments: list[tuple[str, Path]],
    questions: dict[str, dict[str, Any]],
    model: str = DEFAULT_DECISIONS_MODEL,
    media_resolution: str = DEFAULT_MEDIA_RESOLUTION,
    expected_lyrics: str | None = None,
    dsp_context: dict[str, Any] | None = None,
    redact_media: bool = False,
) -> tuple[dict[str, Any], int]:
    """Assemble a Decisions API JSON payload with interleaved labeled media blocks."""
    if not attachments:
        raise ValueError("Decisions API requires at least one input attachment")
    if not questions:
        raise ValueError("Decisions API requires at least one question")

    total_bytes = 0
    for _role, path in attachments:
        if not path.is_file():
            raise FileNotFoundError(f"Attachment not found: {path}")
        total_bytes += path.stat().st_size
    if total_bytes > MAX_DECISIONS_INLINE_BYTES:
        raise ValueError(
            f"Combined inline attachments ({total_bytes / (1024 * 1024):.2f} MB) exceed "
            f"safe inline cap ({MAX_DECISIONS_INLINE_BYTES / (1024 * 1024):.0f} MB). "
            "Use --audio-only or trim/compress attachments."
        )

    header_lines = [
        "Multimodal media evaluation package (no filenames are supplied).",
        "Evaluate strictly by commercial mastering and visual QA standards.",
    ]
    roles_lower = [r.lower() for r, _ in attachments]
    if any("video" in r for r in roles_lower) and any("lossless audio" in r for r in roles_lower):
        header_lines.append(
            "When both a Candidate video and a Candidate lossless audio track are attached, "
            "judge all audio quality factors from the lossless audio track."
        )
    if expected_lyrics:
        header_lines.append(f"Expected sung/spoken text: {expected_lyrics}")
    if dsp_context:
        compact = ", ".join(f"{k}={v}" for k, v in dsp_context.items() if v is not None)
        if compact:
            header_lines.append(f"Secondary local signal telemetry: {compact}")

    input_blocks: list[dict[str, Any]] = [
        {"type": "text", "text": "\n".join(header_lines) + "\n"}
    ]
    for idx, (role, path) in enumerate(attachments, 1):
        kind, mime = _mime_for_path(path)
        size = path.stat().st_size
        if kind == "video" and media_resolution == "ultra_high":
            raise ValueError("Decisions API does not support `ultra_high` resolution on video blocks; use low|medium|high.")
        # Decisions API concatenates adjacent text blocks with no separator; keep explicit newlines.
        input_blocks.append({"type": "text", "text": f"\n[Attachment {idx}: {role}]\n"})
        data_val = (
            f"<base64:{size}_bytes>"
            if redact_media
            else base64.b64encode(path.read_bytes()).decode("ascii")
        )
        block: dict[str, Any] = {
            "type": kind,
            "data": data_val,
            "mime_type": mime,
        }
        if kind in ("image", "video") and media_resolution:
            block["resolution"] = media_resolution
        input_blocks.append(block)

    payload = {
        "model": model,
        "input": input_blocks,
        "questions": questions,
    }
    return payload, total_bytes


def run_decisions_eval(
    *,
    attachments: list[tuple[str, Path]],
    questions: dict[str, dict[str, Any]],
    model: str = DEFAULT_DECISIONS_MODEL,
    media_resolution: str = DEFAULT_MEDIA_RESOLUTION,
    expected_lyrics: str | None = None,
    dsp_context: dict[str, Any] | None = None,
    dry_run: bool = False,
    timeout_s: int = DEFAULT_HTTP_TIMEOUT_S,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Call `POST /v1beta/decisions` (or preview redacted payload offline in `--dry-run`)."""
    if not DECISIONS_API_URL.startswith("https://"):
        raise ValueError("Decisions API endpoint must use HTTPS")

    payload, total_bytes = build_decisions_payload(
        attachments=attachments,
        questions=questions,
        model=model,
        media_resolution=media_resolution,
        expected_lyrics=expected_lyrics,
        dsp_context=dsp_context,
        redact_media=dry_run,
    )
    print(
        f"[eval_flywheel] {'DRY-RUN' if dry_run else 'SENDING'} "
        f"{len(attachments)} inline attachment(s) ({total_bytes / (1024 * 1024):.2f} MB total) "
        f"to Decisions API ({model}, {len(questions)} parallel questions, 0 output tokens, res={media_resolution}):",
        file=sys.stderr,
    )
    for idx, (role, path) in enumerate(attachments, 1):
        print(
            f"  {idx}. [{role}] {scrub_path(path)} ({path.stat().st_size / 1024:.0f} KB)",
            file=sys.stderr,
        )

    if dry_run:
        preview = {
            "dry_run": True,
            "request": {
                "method": "POST",
                "url": DECISIONS_API_URL,
                "headers": {
                    "Content-Type": "application/json",
                    "x-goog-api-key": "[REDACTED]",
                },
                "body": payload,
            },
        }
        print(json.dumps(preview, indent=2), file=sys.stderr)
        return None, {}

    api_key = _resolve_decisions_api_key()
    raw_body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        DECISIONS_API_URL,
        data=raw_body,
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            resp_text = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        raise RuntimeError(
            f"Decisions API HTTP {exc.code}: {_sanitize_error_text(err_body or str(exc), api_key)}"
        ) from None
    except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError) as exc:
        raise RuntimeError(
            f"Decisions API transport error: {_sanitize_error_text(str(exc), api_key)}"
        ) from None

    try:
        parsed = json.loads(resp_text)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Decisions API returned invalid JSON: {_sanitize_error_text(str(exc), api_key)}"
        ) from None

    if not isinstance(parsed, dict):
        raise RuntimeError(
            f"Decisions API returned unexpected payload: {_sanitize_error_text(resp_text, api_key)}"
        )
    pf = parsed.get("prompt_feedback")
    if isinstance(pf, dict) and pf.get("block_reason"):
        raise RuntimeError(
            f"Decisions API blocked input ({pf.get('block_reason')}): "
            f"{_sanitize_error_text(str(pf.get('block_reason_message') or ''), api_key)}"
        )
    answers = parsed.get("answers")
    if not isinstance(answers, dict) or not answers:
        raise RuntimeError(
            f"Decisions API returned empty answers: {_sanitize_error_text(resp_text, api_key)}"
        )
    usage = parsed.get("usage") if isinstance(parsed.get("usage"), dict) else {}
    return answers, usage


# ---------------------------------------------------------------------------
# Optional Secondary Backend: `gemini-4-neon` via `gemini-api generate`
# ---------------------------------------------------------------------------

def _extract_gemini_json(raw_stdout: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Extract schema-constrained JSON output and usage metadata from `gemini-api` JSON output."""
    env = json.loads(raw_stdout)
    usage = env.get("usage") if isinstance(env, dict) else {}
    text_parts: list[str] = []
    for step in env.get("steps") or []:
        if step.get("type") != "model_output":
            continue
        for block in step.get("content") or []:
            if block.get("type") == "text" and isinstance(block.get("text"), str):
                text_parts.append(block["text"])
    joined = "".join(text_parts).strip()
    if not joined:
        raise RuntimeError(f"gemini-api returned no text model_output (status={env.get('status')!r})")
    # Strip accidental markdown json fences if a model ignores strict mode
    if joined.startswith("```"):
        joined = re.sub(r"^```(?:json)?\s*|\s*```$", "", joined, flags=re.DOTALL).strip()
    parsed = json.loads(joined)
    if not isinstance(parsed, dict):
        raise RuntimeError("gemini-api structured response was not a JSON object")
    return parsed, usage if isinstance(usage, dict) else {}


def build_gemini_command(
    *,
    attachments: list[tuple[str, Path]],
    response_format: dict[str, Any],
    prompt: str,
    model: str = DEFAULT_NEON_MODEL,
    thinking_level: str = DEFAULT_THINKING_LEVEL,
    dry_run: bool = False,
) -> tuple[list[str], int]:
    """Assemble safe `shell=False` argv for `gemini-api generate` with strict cost guards."""
    total_bytes = 0
    for _role, path in attachments:
        if not path.is_file():
            raise FileNotFoundError(f"Attachment not found: {path}")
        total_bytes += path.stat().st_size
    if total_bytes > MAX_NEON_INLINE_BYTES:
        raise ValueError(
            f"Combined inline attachments ({total_bytes / (1024 * 1024):.2f} MB) exceed "
            f"safe inline cap ({MAX_NEON_INLINE_BYTES / (1024 * 1024):.0f} MB). "
            "Use --backend decisions (32 MB cap), --audio-only, or trim/compress attachments."
        )
    gen_cfg: dict[str, Any] = {"max_output_tokens": 16384}
    if thinking_level:
        gen_cfg["thinking_level"] = thinking_level
    body = {
        "store": False,
        "generation_config": gen_cfg,
        "response_format": response_format,
    }
    cmd = [
        "gemini-api", "generate",
        "-m", model,
        "--no-interactive",
        "--stream=false",
        "--auto-continue=false",
        "--output-format", "json",
    ]
    for _role, path in attachments:
        cmd.extend(["-i", str(path)])
    if dry_run:
        cmd.append("--dry-run")
    cmd.extend(["--body", json.dumps(body), prompt])
    return cmd, total_bytes


def run_gemini_eval(
    *,
    attachments: list[tuple[str, Path]],
    response_format: dict[str, Any],
    prompt: str,
    model: str = DEFAULT_NEON_MODEL,
    thinking_level: str = DEFAULT_THINKING_LEVEL,
    dry_run: bool = False,
    timeout_s: int = DEFAULT_HTTP_TIMEOUT_S,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Invoke `gemini-api generate` without touching credentials in Python."""
    if not shutil.which("gemini-api"):
        raise RuntimeError("`gemini-api` CLI not found on PATH.")
    cmd, total_bytes = build_gemini_command(
        attachments=attachments,
        response_format=response_format,
        prompt=prompt,
        model=model,
        thinking_level=thinking_level,
        dry_run=dry_run,
    )
    print(
        f"[eval_flywheel] {'DRY-RUN' if dry_run else 'SENDING'} "
        f"{len(attachments)} inline attachment(s) ({total_bytes / (1024 * 1024):.2f} MB total) "
        f"to gemini-api generate -m {model} (store=false, thinking={thinking_level}):",
        file=sys.stderr,
    )
    for idx, (role, path) in enumerate(attachments, 1):
        print(
            f"  {idx}. [{role}] {scrub_path(path)} ({path.stat().st_size / 1024:.0f} KB)",
            file=sys.stderr,
        )

    proc = subprocess.run(
        cmd, capture_output=True, text=True, shell=False, check=False, timeout=timeout_s
    )
    if proc.returncode != 0:
        err_snip = _sanitize_error_text((proc.stderr or proc.stdout).strip())
        raise RuntimeError(f"gemini-api generate exited {proc.returncode}: {err_snip}")
    if dry_run:
        print(proc.stderr or proc.stdout, file=sys.stderr)
        return None, {}
    return _extract_gemini_json(proc.stdout)


# ---------------------------------------------------------------------------
# Flywheel Analytics: Feature Correlation, Roll-Up Calibration, Attribution
# ---------------------------------------------------------------------------

def _rank_values(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def spearman_r(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3 or len(xs) != len(ys):
        return None
    if len(set(xs)) < 2 or len(set(ys)) < 2:
        return None
    rx = np.asarray(_rank_values(xs), dtype=np.float64)
    ry = np.asarray(_rank_values(ys), dtype=np.float64)
    return _pearson(rx, ry)


def _flatten_numeric_features(row: dict[str, Any]) -> dict[str, float]:
    feats: dict[str, float] = {}

    def _walk(prefix: str, obj: Any) -> None:
        if isinstance(obj, bool):
            feats[prefix] = 1.0 if obj else 0.0
        elif isinstance(obj, (int, float)) and math.isfinite(obj):
            feats[prefix] = float(obj)
        elif isinstance(obj, dict):
            for k, v in obj.items():
                _walk(f"{prefix}.{k}" if prefix else k, v)

    _walk("dsp", row.get("dsp_cv") or {})
    perceptual = row.get("perceptual") or {}
    if isinstance(perceptual, dict):
        # Keep continuous Decisions API scores (`decision_factor.*`) separate from cross-backend
        # discrete levels (`factor.*`) so mixed-backend ledgers avoid tie-rank distortion.
        factors = perceptual.get("factors")
        if isinstance(factors, dict):
            for k, v in factors.items():
                if v in rubrics.SEVERITY_RANK:
                    feats[f"factor.{k}"] = float(rubrics.SEVERITY_RANK[v])
        f_scores = perceptual.get("factor_scores")
        if isinstance(f_scores, dict):
            for k, v in f_scores.items():
                if isinstance(v, (int, float)) and math.isfinite(v):
                    feats[f"decision_factor.{k}"] = float(v)
        ov = perceptual.get("overall_quality")
        if isinstance(ov, dict) and isinstance(ov.get("score"), (int, float)) and math.isfinite(ov["score"]):
            feats["decision.overall_quality"] = float(ov["score"])
    return feats


def _estimate_usage_summary(
    rows: list[dict[str, Any]],
    *,
    allowed_clip_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Summarize total logged remote API tokens and approximate USD cost across ledger rows."""
    by_model: dict[str, dict[str, int]] = defaultdict(lambda: {"calls": 0, "input": 0, "output": 0, "thought": 0})
    for r in rows:
        if allowed_clip_ids is not None:
            if r.get("record_type") == "pairwise":
                if r.get("clip_a") not in allowed_clip_ids and r.get("clip_b") not in allowed_clip_ids:
                    continue
            elif r.get("clip_id") not in allowed_clip_ids:
                continue
        for block_key in ("perceptual", "pairwise"):
            blk = r.get(block_key)
            if not isinstance(blk, dict):
                continue
            usage = blk.get("usage")
            if not isinstance(usage, dict) or not usage:
                continue
            model = str(blk.get("model") or "unknown")
            st = by_model[model]
            st["calls"] += 1
            st["input"] += int(usage.get("total_input_tokens") or 0)
            st["output"] += int(usage.get("total_output_tokens") or 0)
            st["thought"] += int(usage.get("total_thought_tokens") or 0)

    # Published standard paid-tier rates ($ per 1M tokens)
    rates = {
        "gemini-decision-1": (0.10, 0.0),
        "gemini-4-neon": (3.00, 15.00),
        "gemini-4-hydrogen": (1.50, 7.50),
    }
    summary: dict[str, Any] = {}
    total_usd = 0.0
    for model, st in sorted(by_model.items()):
        in_rate, out_rate = rates.get(model, (0.0, 0.0))
        usd = (st["input"] * in_rate + (st["output"] + st["thought"]) * out_rate) / 1_000_000.0
        total_usd += usd
        summary[model] = {**st, "est_usd": round(usd, 5)}
    return {"by_model": summary, "total_est_usd": round(total_usd, 5)}


def build_report(rows: list[dict[str, Any]], *, task_filter: str | None = None) -> dict[str, Any]:
    merged = latest_by_clip_id(rows)
    records = [
        r for r in merged.values()
        if not task_filter or r.get("task") == task_filter
    ]

    rated = [
        r for r in records
        if isinstance(r.get("owner"), dict) and r["owner"].get("tier") in rubrics.TIER_RANK
    ]
    unrated = [r for r in records if r not in rated]

    # 1. Feature <-> owner.tier Spearman correlation
    feat_pairs: dict[str, tuple[list[float], list[float]]] = defaultdict(lambda: ([], []))
    for r in rated:
        y = float(rubrics.TIER_RANK[r["owner"]["tier"]])
        for fk, fv in _flatten_numeric_features(r).items():
            feat_pairs[fk][0].append(fv)
            feat_pairs[fk][1].append(y)

    correlations = []
    for fk, (xs, ys) in feat_pairs.items():
        r_val = spearman_r(xs, ys)
        if r_val is not None:
            correlations.append({"feature": fk, "spearman_r": r_val, "n": len(xs)})
    correlations.sort(key=lambda item: abs(item["spearman_r"]), reverse=True)

    # 2. Per-tag precision / recall for mapped perceptual factors
    # Skip non-good clips with zero mapped tags so untagged bad/broken clips never falsely inflate FP.
    tag_metrics: dict[str, dict[str, Any]] = {}
    for r in rated:
        owner_tags = {rubrics.normalize_tag(t) for t in (r["owner"].get("tags") or []) if str(t).strip()}
        mapped_tags = {t for t in owner_tags if t in rubrics.TAG_TO_FACTOR}
        if not mapped_tags and r["owner"].get("tier") != "good":
            continue
        factors = (r.get("perceptual") or {}).get("factors") or {}
        if not factors:
            continue
        seen_factors: set[str] = set()
        for _tag_key, factor_key in rubrics.TAG_TO_FACTOR.items():
            if factor_key not in factors or factor_key in seen_factors:
                continue
            seen_factors.add(factor_key)
            bucket = tag_metrics.setdefault(
                factor_key, {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
            )
            pred_pos = rubrics.SEVERITY_RANK.get(str(factors[factor_key]), 0) >= 2
            true_pos = any(
                rubrics.TAG_TO_FACTOR.get(t) == factor_key for t in mapped_tags
            )
            if pred_pos and true_pos:
                bucket["tp"] += 1
            elif pred_pos and not true_pos:
                bucket["fp"] += 1
            elif not pred_pos and true_pos:
                bucket["fn"] += 1
            else:
                bucket["tn"] += 1

    for _fk, b in tag_metrics.items():
        tp, fp, fn = b["tp"], b["fp"], b["fn"]
        b["precision"] = round(tp / (tp + fp), 3) if (tp + fp) else None
        b["recall"] = round(tp / (tp + fn), 3) if (tp + fn) else None

    # 3. Roll-up confusion matrix (predicted tier vs owner tier)
    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    agree = 0
    compared = 0
    false_kills = 0
    for r in rated:
        pred = (r.get("rollup") or {}).get("tier")
        actual = r["owner"]["tier"]
        if pred in rubrics.TIER_RANK:
            confusion[actual][pred] += 1
            compared += 1
            if pred == actual:
                agree += 1
            if actual in ("good", "promising") and pred in ("bad", "broken"):
                false_kills += 1

    # 4. Generic recipe knob attribution (auto-discovered from ledger)
    knob_stats: dict[str, dict[str, dict[str, int]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(int))
    )
    for r in rated:
        tier = r["owner"]["tier"]
        recipe = r.get("recipe") or {}
        for k, v in recipe.items():
            if isinstance(v, (str, int, float, bool)) and k not in ("prompt_words", "detailed_desc_words"):
                knob_stats[k][str(v)][tier] += 1

    recipe_attribution = {
        k: {val: dict(counts) for val, counts in sorted(vals.items())}
        for k, vals in sorted(knob_stats.items())
        if len(vals) >= 1
    }

    # 5. Unrated triage queue (promising/good first, then unrolled, then bad/broken)
    def _triage_sort_key(rec: dict[str, Any]) -> tuple[int, str]:
        pred = (rec.get("rollup") or {}).get("tier")
        rank_map = {"good": 0, "promising": 1, None: 2, "bad": 3, "broken": 4}
        return (rank_map.get(pred, 2), str(rec.get("clip_id")))

    triage_queue = [
        {
            "clip_id": r["clip_id"],
            "task": r.get("task"),
            "predicted_tier": (r.get("rollup") or {}).get("tier"),
            "broken_triggers": (r.get("rollup") or {}).get("broken_triggers") or [],
            "bad_triggers": (r.get("rollup") or {}).get("bad_triggers") or [],
            "bottlenecks": (r.get("rollup") or {}).get("bottlenecks_blocking_good") or [],
            "moments": (r.get("perceptual") or {}).get("moments") or [],
            "media": r.get("media") or {},
        }
        for r in sorted(unrated, key=_triage_sort_key)
    ]

    per_clip_calibration = []
    for r in sorted(rated, key=lambda x: str(x.get("clip_id"))):
        if not r.get("perceptual") and not r.get("rollup"):
            continue
        ah = (r.get("dsp_cv") or {}).get("audio_health") or {}
        perc = r.get("perceptual") or {}
        fac = perc.get("factors") or {}
        fscores = perc.get("factor_scores") or {}
        ov = perc.get("overall_quality") or {}
        fails = sorted(k for k, v in fac.items() if rubrics.SEVERITY_RANK.get(str(v), 0) >= 3)
        majors = sorted(k for k, v in fac.items() if rubrics.SEVERITY_RANK.get(str(v), 0) == 2)
        minors = sorted(k for k, v in fac.items() if rubrics.SEVERITY_RANK.get(str(v), 0) == 1)
        passes = sum(1 for v in fac.values() if rubrics.SEVERITY_RANK.get(str(v), 0) == 0)
        numeric_scores = [
            (k, float(s)) for k, s in fscores.items()
            if isinstance(s, (int, float)) and math.isfinite(s)
        ]
        top_scores = [
            f"{k}={s:.2f}"
            for k, s in sorted(numeric_scores, key=lambda kv: kv[1], reverse=True)[:3]
            if s >= 0.8
        ]
        per_clip_calibration.append({
            "clip_id": r["clip_id"],
            "backend": perc.get("backend") or ("local_dsp" if not perc else "neon"),
            "owner_tier": r["owner"]["tier"],
            "owner_tags": r["owner"].get("tags") or [],
            "pred_tier": (r.get("rollup") or {}).get("tier"),
            "decision_overall_score": ov.get("score"),
            "decision_overall_tier": ov.get("tier"),
            "top_scores": top_scores,
            "passes": passes,
            "fails": fails,
            "majors": majors,
            "minor_count": len(minors),
            "side_mid_full_db": ah.get("side_mid_full_db"),
            "crest_db": ah.get("crest_db"),
            "flatness_1k_4k": ah.get("flatness_1k_4k"),
        })

    allowed_ids = {str(r.get("clip_id")) for r in records} if task_filter else None
    return {
        "total_clips": len(records),
        "rated_clips": len(rated),
        "unrated_clips": len(unrated),
        "token_usage": _estimate_usage_summary(rows, allowed_clip_ids=allowed_ids),
        "rollup_calibration": {
            "compared": compared,
            "exact_agreement": round(agree / compared, 3) if compared else None,
            "false_kills": false_kills,
            "confusion_actual_to_pred": {k: dict(v) for k, v in confusion.items()},
        },
        "per_clip_calibration": per_clip_calibration,
        "feature_correlations": correlations[:20],
        "factor_tag_calibration": tag_metrics,
        "recipe_attribution": recipe_attribution,
        "triage_queue": triage_queue,
    }


def format_report_text(rep: dict[str, Any]) -> str:
    lines = [
        f"=== Eval Flywheel Report ({rep['total_clips']} clips: "
        f"{rep['rated_clips']} rated, {rep['unrated_clips']} unrated) ==="
    ]
    tu = rep.get("token_usage") or {}
    if tu.get("by_model"):
        parts = [
            f"{m}: {st['calls']} calls ({st['input']:,} in / {st['output'] + st['thought']:,} out+thk, ~${st['est_usd']:.4f})"
            for m, st in tu["by_model"].items()
        ]
        lines.append(f"API spend logged: ~${tu['total_est_usd']:.4f} total — " + " | ".join(parts))

    cal = rep["rollup_calibration"]
    if cal["compared"]:
        lines.append(
            f"Roll-up calibration: {cal['compared']} clips, "
            f"exact={cal['exact_agreement']}, false_kills={cal['false_kills']}"
        )
        for actual, preds in sorted(cal["confusion_actual_to_pred"].items()):
            lines.append(f"  actual={actual:9s} -> {preds}")

    if rep["feature_correlations"]:
        lines.append("\nTop Feature <-> Owner Tier Correlations (Spearman r):")
        for item in rep["feature_correlations"][:12]:
            lines.append(f"  {item['feature']:38s} r={item['spearman_r']:+.3f} (n={item['n']})")

    if rep["factor_tag_calibration"]:
        lines.append("\nFactor <-> Owner Tag Calibration:")
        for fk, b in sorted(rep["factor_tag_calibration"].items()):
            lines.append(
                f"  {fk:28s} tp={b['tp']} fp={b['fp']} fn={b['fn']} tn={b['tn']} "
                f"prec={b['precision']} rec={b['recall']}"
            )

    if rep["recipe_attribution"]:
        lines.append("\nRecipe Knob Attribution (owner tier counts):")
        for knob, vals in rep["recipe_attribution"].items():
            summary = " | ".join(f"{val}: {counts}" for val, counts in vals.items())
            lines.append(f"  {knob:22s} -> {summary}")

    if rep.get("per_clip_calibration"):
        lines.append("\nPer-Clip Calibration (owner vs predicted roll-up):")
        for row in rep["per_clip_calibration"]:
            extra = (
                f" ov={row['decision_overall_score']:.2f}({row['decision_overall_tier']}) top={row['top_scores']}"
                if row.get("decision_overall_score") is not None
                else f" pass={row['passes']:2d} min={row['minor_count']:2d} maj={row['majors']} fail={row['fails']}"
            )
            lines.append(
                f"  {row['clip_id']:44s} [{row['backend']:9s}] owner={row['owner_tier']:9s} "
                f"pred={str(row['pred_tier']):9s}{extra} S/M={row['side_mid_full_db']} CR={row['crest_db']}"
            )

    if rep["triage_queue"]:
        lines.append("\nUnrated Triage Queue:")
        for item in rep["triage_queue"]:
            tier = item["predicted_tier"] or "local_only"
            notes = item["broken_triggers"] or item["bad_triggers"] or item["bottlenecks"]
            lines.append(f"  [{tier:10s}] {item['clip_id']}  triggers/bottlenecks={notes}")
            for m in item["moments"][:3]:
                lines.append(
                    f"      @{m.get('t_start_s', 0):.1f}-{m.get('t_end_s', 0):.1f}s "
                    f"[{m.get('severity')}] {m.get('factor')}: {m.get('detail')}"
                )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Subcommand Handlers
# ---------------------------------------------------------------------------

def _resolve_model(backend: str, explicit_model: str | None) -> str:
    if explicit_model:
        return explicit_model
    return DEFAULT_DECISIONS_MODEL if backend == "decisions" else DEFAULT_NEON_MODEL


def _build_dsp_summary(dsp_cv: dict[str, Any]) -> dict[str, Any]:
    ah = dsp_cv.get("audio_health") or {}
    return {
        "rms_dbfs": ah.get("rms_dbfs"),
        "crest_db": ah.get("crest_db"),
        "flatness_1k_4k": ah.get("flatness_1k_4k"),
        "air_3k_8k_db": ah.get("air_3k_8k_db"),
        "lr_high": ah.get("lr_high"),
        "side_mid_full_db": ah.get("side_mid_full_db"),
        "sub180_corr_vs_ref": dsp_cv.get("sub180_corr_vs_ref"),
        "sub180_corr_vs_source": dsp_cv.get("sub180_corr_vs_source"),
        "chroma_sim_vs_source": dsp_cv.get("chroma_sim_vs_source"),
    }


def _ingest_one(target_str: str, args: argparse.Namespace) -> int:
    info = discover_target(Path(target_str))
    clip_id = args.clip_id or info["clip_id"]
    mp4 = _expand_path(args.video) if args.video else info["mp4"]
    audio = _expand_path(args.audio) if args.audio else info["audio"]
    ref_images = [_expand_path(p) for p in (args.ref_image or [])] or info["ref_images"]
    ref_audio = _expand_path(args.ref_audio) if args.ref_audio else info["ref_audio"]
    source_audio = _expand_path(args.source_audio) if args.source_audio else info["source_audio"]
    ref3_audio = info.get("ref3_audio")
    ref_audio_window = None if args.ref_audio else info.get("ref_audio_window")
    source_audio_window = None if args.source_audio else info.get("source_audio_window")
    ref3_audio_window = info.get("ref3_audio_window")
    expected_lyrics = args.lyrics or info["expected_lyrics"]
    model_family = args.model_family or info["model_family"]

    has_video = mp4 is not None and mp4.is_file()
    has_audio = audio is not None and audio.is_file()
    audio_only = bool(getattr(args, "audio_only", False))
    remote_has_video = has_video and not audio_only
    remote_has_ref_image = bool(ref_images) and not audio_only

    dsp_cv = collect_local_dsp_cv(
        mp4=mp4 if (has_video and not audio_only) else None,
        audio=audio if has_audio else None,
        ref_audio=ref_audio if (ref_audio and ref_audio.is_file()) else None,
        source_audio=source_audio if (source_audio and source_audio.is_file()) else None,
        ref_audio_window=ref_audio_window,
        source_audio_window=source_audio_window,
    )

    # If candidate was a silent MP4 (audio == mp4 and audio_health failed), degrade cleanly to video-only.
    effective_has_audio = bool(has_audio and (dsp_cv.get("audio_health") is not None or audio != mp4))

    eff_task = rubrics.resolve_task(
        args.task,
        has_video=remote_has_video,
        has_audio=effective_has_audio,
        has_ref_audio=ref_audio is not None and ref_audio.is_file(),
        has_source_audio=source_audio is not None and source_audio.is_file(),
    )

    fingerprint = _media_fingerprint(
        mp4=mp4 if remote_has_video else None,
        audio=audio if effective_has_audio else None,
        ref_audio=ref_audio if (ref_audio and ref_audio.is_file()) else None,
        source_audio=source_audio if (source_audio and source_audio.is_file()) else None,
        ref_images=ref_images if remote_has_ref_image else [],
        ref_audio_window=ref_audio_window,
        source_audio_window=source_audio_window,
        ref3_audio=ref3_audio if (ref3_audio and ref3_audio.is_file()) else None,
        ref3_audio_window=ref3_audio_window,
    )

    backend = getattr(args, "backend", DEFAULT_BACKEND)
    model = _resolve_model(backend, getattr(args, "gemini_model", None))
    media_resolution = getattr(args, "media_resolution", DEFAULT_MEDIA_RESOLUTION)
    thinking_level = getattr(args, "thinking_level", DEFAULT_THINKING_LEVEL)
    pass_dsp = bool(getattr(args, "pass_dsp_context", False))
    skip_if_broken = bool(getattr(args, "skip_remote_if_dsp_broken", True))
    force_remote = bool(getattr(args, "force_remote", False))
    ledger_path = _expand_path(str(args.ledger))

    cache_key = _eval_cache_key(
        backend=backend,
        model=model,
        task=eff_task,
        audio_only=audio_only,
        resolution_or_thinking=media_resolution if backend == "decisions" else thinking_level,
        pass_dsp_context=pass_dsp,
        expected_lyrics=expected_lyrics,
        fingerprint=fingerprint,
    )

    perceptual: dict[str, Any] | None = None
    rollup: dict[str, Any] | None = None
    local_broken = rubrics.dsp_broken_triggers(dsp_cv)

    if local_broken:
        rollup = rubrics.rollup_tier({}, dsp_cv)

    want_remote = bool(args.with_gemini or args.dry_run)
    if want_remote and not args.dry_run and local_broken and skip_if_broken:
        print(
            f"[eval_flywheel] SKIP remote for {clip_id} ($0 local DSP already broken: {local_broken}). "
            "Pass --no-skip-remote-if-dsp-broken to override.",
            file=sys.stderr,
        )
        want_remote = False

    if want_remote and not args.dry_run and not force_remote:
        cached_row = _find_cached_perceptual(ledger_path, clip_id=clip_id, cache_key=cache_key)
        if cached_row is not None:
            print(
                f"CACHED {clip_id} (backend={backend}, model={model}, tier={(cached_row.get('rollup') or {}).get('tier')}) "
                "— pass --force-remote to re-evaluate.",
                file=sys.stderr,
            )
            if args.json:
                print(json.dumps(cached_row, indent=2))
            return 0

    if want_remote:
        active_factors = rubrics.select_active_factors(
            eff_task,
            has_video=remote_has_video,
            has_audio=effective_has_audio,
            has_ref_image=remote_has_ref_image,
            has_ref_audio=ref_audio is not None and ref_audio.is_file(),
            has_source_audio=source_audio is not None and source_audio.is_file(),
        )
        with tempfile.TemporaryDirectory(prefix="eval_flywheel_inline_") as td:
            tmp_dir = Path(td)
            attachments: list[tuple[str, Path]] = []
            if remote_has_ref_image:
                img_att = _prepare_inline_image_attachment(
                    ref_images[0], tmp_dir=tmp_dir, tag="ref_image"
                )
                attachments.append(("Visual reference still for target subject and setting", img_att))
            if ref_audio and ref_audio.is_file():
                ref_att = _prepare_inline_audio_attachment(
                    ref_audio, window=ref_audio_window, tmp_dir=tmp_dir, tag="ref_audio"
                )
                attachments.append(("Timbre / vocalist reference audio", ref_att))
            if source_audio and source_audio.is_file():
                src_att = _prepare_inline_audio_attachment(
                    source_audio, window=source_audio_window, tmp_dir=tmp_dir, tag="source_audio"
                )
                attachments.append(("Source melody and timing guide audio", src_att))
            if ref3_audio and ref3_audio.is_file():
                ref3_att = _prepare_inline_audio_attachment(
                    ref3_audio, window=ref3_audio_window, tmp_dir=tmp_dir, tag="ref3_audio"
                )
                attachments.append(("Instrumental / backing bed reference audio", ref3_att))
            if remote_has_video and mp4 is not None:
                vid_att = _prepare_inline_video_attachment(mp4, tmp_dir=tmp_dir, tag="cand_video")
                attachments.append(("Candidate generated video with audio", vid_att))
            if effective_has_audio and audio is not None and (audio != mp4 or audio_only):
                cand_att = _prepare_inline_audio_attachment(
                    audio, window=None, tmp_dir=tmp_dir, tag="cand_audio", max_untrimmed_s=None
                )
                attachments.append(("Candidate generated lossless audio track", cand_att))

            dsp_summary = _build_dsp_summary(dsp_cv) if pass_dsp else None

            if backend == "decisions":
                questions = rubrics.build_decision_questions(
                    active_factors, expected_lyrics=expected_lyrics, include_overall=True
                )
                raw_answers, usage = run_decisions_eval(
                    attachments=attachments,
                    questions=questions,
                    model=model,
                    media_resolution=media_resolution,
                    expected_lyrics=expected_lyrics,
                    dsp_context=dsp_summary,
                    dry_run=args.dry_run,
                )
                if args.dry_run:
                    return 0
                assert raw_answers is not None
                parsed_dec = rubrics.parse_decision_answers(raw_answers, active_factors)
                perceptual = {
                    "backend": "decisions",
                    "model": model,
                    "audio_only": audio_only,
                    "media_resolution": media_resolution,
                    "cache_key": cache_key,
                    **parsed_dec,
                    "usage": usage,
                }
                rollup = rubrics.rollup_tier(
                    perceptual["factors"], dsp_cv, factor_scores=perceptual["factor_scores"]
                )
            else:
                prompt = rubrics.build_eval_prompt(
                    [role for role, _ in attachments],
                    active_factors,
                    expected_lyrics=expected_lyrics,
                    dsp_context=dsp_summary,
                )
                schema = rubrics.build_response_schema(active_factors)
                parsed_neon, usage = run_gemini_eval(
                    attachments=attachments,
                    response_format=schema,
                    prompt=prompt,
                    model=model,
                    thinking_level=thinking_level,
                    dry_run=args.dry_run,
                )
                if args.dry_run:
                    return 0
                assert parsed_neon is not None
                neon_factors = parsed_neon.get("factors")
                if not isinstance(neon_factors, dict) or not neon_factors:
                    raise RuntimeError("Neon backend returned empty `factors` dict.")
                perceptual = {
                    "backend": "neon",
                    "model": model,
                    "audio_only": audio_only,
                    "thinking_level": thinking_level,
                    "cache_key": cache_key,
                    "factors": neon_factors,
                    "primary_defects": parsed_neon.get("primary_defects") or [],
                    "moments": parsed_neon.get("moments") or [],
                    "summary": parsed_neon.get("summary") or "",
                    "usage": usage,
                }
                rollup = rubrics.rollup_tier(perceptual["factors"], dsp_cv)

    row: dict[str, Any] = {
        "record_type": "clip_eval",
        "clip_id": clip_id,
        "ingested_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "task": eff_task,
        "model_family": model_family,
        "media_fingerprint": fingerprint,
        "media": {
            "mp4": scrub_path(mp4) if has_video else None,
            "audio": scrub_path(audio) if has_audio else None,
            "ref_images": [scrub_path(p) for p in ref_images],
            "ref_audio": scrub_path(ref_audio) if ref_audio else None,
            "source_audio": scrub_path(source_audio) if source_audio else None,
        },
        "recipe": info["recipe"],
        "dsp_cv": dsp_cv,
        "perceptual": perceptual,
        "rollup": rollup,
    }
    append_ledger_row(ledger_path, row)
    if args.json:
        print(json.dumps(row, indent=2))
    else:
        tier_str = rollup["tier"] if rollup else "local_only"
        print(f"INGESTED {clip_id} (task={eff_task}, tier={tier_str}) -> {scrub_path(ledger_path)}")
        if rollup:
            print(
                f"  broken={rollup['broken_triggers']} bad={rollup['bad_triggers']} "
                f"bottlenecks={rollup['bottlenecks_blocking_good']}"
            )
        if perceptual and perceptual.get("overall_quality"):
            ov = perceptual["overall_quality"]
            print(
                f"  decisions overall_quality={ov['score']:.2f}/3.00 ({ov['tier']}, conf={ov['confidence']})"
            )
            fscores = perceptual.get("factor_scores") or {}
            top = sorted(fscores.items(), key=lambda kv: kv[1], reverse=True)[:5]
            print("  top factor scores: " + ", ".join(f"{k}={s:.2f}" for k, s in top))
        if perceptual and perceptual.get("summary"):
            print(f"  summary: {perceptual['summary']}")
        if perceptual and perceptual.get("moments"):
            for m in perceptual["moments"]:
                print(
                    f"  moment @{m.get('t_start_s', 0):.1f}-{m.get('t_end_s', 0):.1f}s "
                    f"[{m.get('severity')}] {m.get('factor')}: {m.get('detail')}"
                )
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    targets = list(args.targets)
    if len(targets) > 1 and args.clip_id:
        raise ValueError("--clip-id cannot be used when ingesting multiple targets at once.")
    for target_str in targets:
        rc = _ingest_one(target_str, args)
        if rc != 0:
            return rc
    return 0


def cmd_rate(args: argparse.Namespace) -> int:
    tier = rubrics.normalize_owner_tier(args.tier)
    if tier is None:
        raise ValueError(f"Invalid tier {args.tier!r}; expected one of {rubrics.TIERS}")
    tags = [
        rubrics.normalize_tag(t)
        for t in (args.tags.split(",") if args.tags else [])
        if t.strip()
    ]
    row = {
        "record_type": "owner_rating",
        "clip_id": args.clip_id,
        "rated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "owner": {
            "tier": tier,
            "tags": tags,
            "note": args.note or "",
        },
    }
    append_ledger_row(Path(args.ledger), row)
    print(f"RATED {args.clip_id}: tier={tier} tags={tags} -> {scrub_path(args.ledger)}")
    return 0


def cmd_import_ratings(args: argparse.Namespace) -> int:
    src = Path(os.path.expandvars(str(args.source))).expanduser()
    if not src.is_file():
        raise FileNotFoundError(f"Ratings file not found: {src}")
    ledger = Path(args.ledger)
    imported = 0

    def _emit_owner(cid: str, verdict: str | None, tags: list[str] | None, note: str | None, extra: dict[str, Any] | None = None) -> None:
        nonlocal imported
        tier = rubrics.normalize_owner_tier(verdict)
        if not cid or tier is None:
            return
        row: dict[str, Any] = {
            "record_type": "owner_rating_import",
            "clip_id": cid,
            "rated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "owner": {
                "tier": tier,
                "tags": [rubrics.normalize_tag(t) for t in (tags or []) if str(t).strip()],
                "note": str(note or ""),
                "raw_verdict": verdict,
            },
        }
        if extra:
            row.update(extra)
        append_ledger_row(ledger, row)
        imported += 1

    if src.suffix.lower() == ".jsonl":
        for line in src.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            _emit_owner(
                str(item.get("clip_id") or item.get("job_subdir") or ""),
                item.get("tier") or item.get("owner_verdict"),
                item.get("tags") or item.get("owner_tags"),
                item.get("note") or item.get("owner_note"),
            )
    else:
        data = json.loads(src.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for k, v in data.items():
                if k.startswith("baseline") and isinstance(v, dict) and v.get("job_subdir"):
                    _emit_owner(
                        v["job_subdir"],
                        v.get("owner_verdict"),
                        v.get("owner_tags"),
                        v.get("owner_note"),
                    )
            runs = data.get("runs")
            items = list(runs.values()) if isinstance(runs, dict) else (runs if isinstance(runs, list) else [])
            for item in items:
                if not isinstance(item, dict):
                    continue
                cid = str(item.get("job_subdir") or item.get("clip_id") or "")
                extra: dict[str, Any] = {}
                if isinstance(item.get("metrics_32k_flac"), dict):
                    extra["dsp_cv"] = {"audio_health": item["metrics_32k_flac"]}
                if isinstance(item.get("router"), dict):
                    rec_clean = {
                        k: v for k, v in {
                            "steps": data.get("steps"),
                            "router_wired": item["router"].get("wired"),
                            "melody_end_percent": item["router"].get("melody_end_percent"),
                            "timbre_gain_late": item["router"].get("timbre_gain_late"),
                        }.items() if v is not None
                    }
                    if rec_clean:
                        extra["recipe"] = rec_clean
                _emit_owner(
                    cid,
                    item.get("owner_verdict") or item.get("tier"),
                    item.get("owner_tags") or item.get("tags"),
                    item.get("owner_note") or item.get("note"),
                    extra=extra or None,
                )
        elif isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    _emit_owner(
                        str(item.get("clip_id") or item.get("job_subdir") or ""),
                        item.get("owner_verdict") or item.get("tier"),
                        item.get("owner_tags") or item.get("tags"),
                        item.get("owner_note") or item.get("note"),
                    )
    print(f"IMPORTED {imported} owner rating(s) from {scrub_path(src)} -> {scrub_path(ledger)}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    a_info = discover_target(Path(args.clip_a))
    b_info = discover_target(Path(args.clip_b))
    ref_images = [_expand_path(p) for p in (args.ref_image or [])] or a_info["ref_images"] or b_info["ref_images"]

    if args.ref_audio:
        ref_audio = _expand_path(args.ref_audio)
        ref_audio_window = None
    elif a_info["ref_audio"] is not None:
        ref_audio = a_info["ref_audio"]
        ref_audio_window = a_info.get("ref_audio_window")
    else:
        ref_audio = b_info["ref_audio"]
        ref_audio_window = b_info.get("ref_audio_window")

    if args.source_audio:
        source_audio = _expand_path(args.source_audio)
        source_audio_window = None
    elif a_info["source_audio"] is not None:
        source_audio = a_info["source_audio"]
        source_audio_window = a_info.get("source_audio_window")
    else:
        source_audio = b_info["source_audio"]
        source_audio_window = b_info.get("source_audio_window")

    lyrics = args.lyrics or a_info["expected_lyrics"] or b_info["expected_lyrics"]
    audio_only = bool(getattr(args, "audio_only", False))
    dsp_a = collect_local_dsp_cv(
        mp4=None if audio_only else a_info["mp4"],
        audio=a_info["audio"],
        ref_audio=ref_audio,
        source_audio=source_audio,
        ref_audio_window=ref_audio_window,
        source_audio_window=source_audio_window,
    )
    dsp_b = collect_local_dsp_cv(
        mp4=None if audio_only else b_info["mp4"],
        audio=b_info["audio"],
        ref_audio=ref_audio,
        source_audio=source_audio,
        ref_audio_window=ref_audio_window,
        source_audio_window=source_audio_window,
    )

    result: dict[str, Any] = {
        "record_type": "pairwise",
        "compared_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "clip_a": a_info["clip_id"],
        "clip_b": b_info["clip_id"],
        "dsp_a": dsp_a,
        "dsp_b": dsp_b,
        "pairwise": None,
    }

    if args.with_gemini or args.dry_run:
        backend = getattr(args, "backend", DEFAULT_BACKEND)
        model = _resolve_model(backend, getattr(args, "gemini_model", None))
        media_resolution = getattr(args, "media_resolution", DEFAULT_MEDIA_RESOLUTION)
        thinking_level = getattr(args, "thinking_level", DEFAULT_THINKING_LEVEL)

        has_video = bool(a_info["mp4"] and b_info["mp4"]) and not audio_only
        a_has_aud = bool(a_info["audio"] and (dsp_a.get("audio_health") is not None or a_info["audio"] != a_info["mp4"]))
        b_has_aud = bool(b_info["audio"] and (dsp_b.get("audio_health") is not None or b_info["audio"] != b_info["mp4"]))
        has_audio = a_has_aud and b_has_aud
        active = rubrics.select_active_factors(
            args.task,
            has_video=has_video,
            has_audio=has_audio,
            has_ref_image=bool(ref_images) and not audio_only,
            has_ref_audio=bool(ref_audio and ref_audio.is_file()),
            has_source_audio=bool(source_audio and source_audio.is_file()),
        )
        with tempfile.TemporaryDirectory(prefix="eval_flywheel_cmp_") as td:
            tmp_dir = Path(td)
            attachments: list[tuple[str, Path]] = []
            if ref_images and not audio_only:
                attachments.append((
                    "Visual reference still",
                    _prepare_inline_image_attachment(ref_images[0], tmp_dir=tmp_dir, tag="ref_image"),
                ))
            if ref_audio and ref_audio.is_file():
                attachments.append((
                    "Timbre / vocalist reference audio",
                    _prepare_inline_audio_attachment(ref_audio, window=ref_audio_window, tmp_dir=tmp_dir, tag="ref_audio"),
                ))
            if source_audio and source_audio.is_file():
                attachments.append((
                    "Source melody and timing guide audio",
                    _prepare_inline_audio_attachment(source_audio, window=source_audio_window, tmp_dir=tmp_dir, tag="source_audio"),
                ))
            if has_video:
                attachments.append((
                    "Candidate A video",
                    _prepare_inline_video_attachment(a_info["mp4"], tmp_dir=tmp_dir, tag="cand_a_video"),
                ))
                attachments.append((
                    "Candidate B video",
                    _prepare_inline_video_attachment(b_info["mp4"], tmp_dir=tmp_dir, tag="cand_b_video"),
                ))
            # Always attach symmetric audio for both A and B when audio-only/no-video,
            # or on Decisions API whenever either side has a separate lossless audio track.
            want_audio_pair = has_audio and (
                not has_video
                or (
                    backend == "decisions"
                    and (a_info["audio"] != a_info["mp4"] or b_info["audio"] != b_info["mp4"])
                )
            )
            if want_audio_pair:
                attachments.append((
                    "Candidate A lossless audio",
                    _prepare_inline_audio_attachment(
                        a_info["audio"], window=None, tmp_dir=tmp_dir, tag="cand_a_audio", max_untrimmed_s=None
                    ),
                ))
                attachments.append((
                    "Candidate B lossless audio",
                    _prepare_inline_audio_attachment(
                        b_info["audio"], window=None, tmp_dir=tmp_dir, tag="cand_b_audio", max_untrimmed_s=None
                    ),
                ))

            roles = [r for r, _ in attachments]
            if not (any("Candidate A" in r for r in roles) and any("Candidate B" in r for r in roles)):
                raise RuntimeError(
                    f"Pairwise comparison requires attachments for both Candidate A and Candidate B; got {roles}"
                )

            if backend == "decisions":
                questions = rubrics.build_decision_pairwise_questions(active, expected_lyrics=lyrics)
                raw_ans, usage = run_decisions_eval(
                    attachments=attachments,
                    questions=questions,
                    model=model,
                    media_resolution=media_resolution,
                    expected_lyrics=lyrics,
                    dry_run=args.dry_run,
                )
                if args.dry_run:
                    return 0
                assert raw_ans is not None
                result["pairwise"] = {
                    "backend": "decisions",
                    "model": model,
                    "audio_only": audio_only,
                    "result": rubrics.parse_decision_pairwise_answers(raw_ans, active),
                    "usage": usage,
                }
            else:
                prompt = rubrics.build_pairwise_prompt([r for r, _ in attachments], active, expected_lyrics=lyrics)
                schema = rubrics.build_pairwise_schema(active)
                parsed, usage = run_gemini_eval(
                    attachments=attachments,
                    response_format=schema,
                    prompt=prompt,
                    model=model,
                    thinking_level=thinking_level,
                    dry_run=args.dry_run,
                )
                if args.dry_run:
                    return 0
                result["pairwise"] = {
                    "backend": "neon",
                    "model": model,
                    "audio_only": audio_only,
                    "result": parsed,
                    "usage": usage,
                }

    append_ledger_row(Path(args.ledger), result)
    print(json.dumps(result, indent=2))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    ledger = Path(os.path.expandvars(str(args.ledger))).expanduser()
    rows = load_ledger(ledger)
    rep = build_report(rows, task_filter=args.task)
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(format_report_text(rep))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Model-agnostic multimodal evaluation flywheel CLI.")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_ing = sub.add_parser(
        "ingest",
        help="Extract local DSP/CV physics and opt-in Decisions API / Neon perceptual rubric for one or more clips.",
    )
    p_ing.add_argument("targets", nargs="+", help="One or more media files (.mp4/.flac/.wav) or ComfyUI job directories.")
    p_ing.add_argument("--clip-id", default=None, help="Stable identifier (single target only; defaults to dir/file stem).")
    p_ing.add_argument("--task", choices=rubrics.TASKS, default="auto", help="Evaluation rubric task profile.")
    p_ing.add_argument("--model-family", default=None, help="Optional generator family label (e.g. minimax_h3, gemini_omni, ltx).")
    p_ing.add_argument("--video", default=None, help="Explicit video override.")
    p_ing.add_argument("--audio", default=None, help="Explicit lossless audio override.")
    p_ing.add_argument("--ref-image", action="append", default=None, help="Optional visual reference still (repeatable).")
    p_ing.add_argument("--ref-audio", default=None, help="Optional timbre/vocalist reference audio.")
    p_ing.add_argument("--source-audio", default=None, help="Optional source melody/timing guide audio.")
    p_ing.add_argument("--lyrics", default=None, help="Optional expected sung/spoken text.")
    p_ing.add_argument("--with-gemini", action="store_true", help="Opt-in: score via Decisions API (default) or Neon backend.")
    p_ing.add_argument(
        "--backend",
        choices=("decisions", "neon"),
        default=DEFAULT_BACKEND,
        help="Remote evaluation backend: `decisions` (gemini-decision-1, 0 output tokens, default) or `neon` (gemini-4-neon with moments).",
    )
    p_ing.add_argument("--gemini-model", default=None, help="Model ID override (defaults to gemini-decision-1 or gemini-4-neon).")
    p_ing.add_argument("--audio-only", action="store_true", help="Skip video & ref image attachments for ultra-fast/cheap audio evaluation.")
    p_ing.add_argument(
        "--media-resolution",
        choices=("low", "medium", "high"),
        default=DEFAULT_MEDIA_RESOLUTION,
        help="Image/video token resolution for Decisions API (default: low).",
    )
    p_ing.add_argument(
        "--thinking-level",
        choices=("low", "medium", "high"),
        default=DEFAULT_THINKING_LEVEL,
        help="Thinking budget for `--backend neon` (default: low; Gemini 4 supports low|medium|high).",
    )
    p_ing.add_argument(
        "--skip-remote-if-dsp-broken",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip remote API spend when local $0 DSP already detects broken audio (default: True).",
    )
    p_ing.add_argument("--force-remote", action="store_true", help="Bypass ledger cache deduplication and force a fresh remote call.")
    p_ing.add_argument("--pass-dsp-context", action="store_true", help="Optional: include numeric local DSP metrics in remote prompt (off by default).")
    p_ing.add_argument("--dry-run", action="store_true", help="Preview redacted remote request offline without reading keys, sending, or writing ledger.")
    p_ing.add_argument("--ledger", default=str(DEFAULT_LEDGER), help="Untracked JSONL ledger path.")
    p_ing.add_argument("--json", action="store_true", help="Print full JSON record to stdout.")
    p_ing.set_defaults(func=cmd_ingest)

    p_rate = sub.add_parser("rate", help="Record an owner ground-truth verdict and tags for a clip.")
    p_rate.add_argument("clip_id", help="Clip identifier in the ledger.")
    p_rate.add_argument("--tier", required=True, help="Owner verdict tier: good | promising | bad | broken.")
    p_rate.add_argument("--tags", default="", help="Comma-separated defect/win tags (e.g. off_key,tin_can_boxy).")
    p_rate.add_argument("--note", default="", help="Optional free-form ear/eye note.")
    p_rate.add_argument("--ledger", default=str(DEFAULT_LEDGER), help="Untracked JSONL ledger path.")
    p_rate.set_defaults(func=cmd_rate)

    p_imp = sub.add_parser("import-ratings", help="Import owner ratings from an existing untracked suite JSON or JSONL file.")
    p_imp.add_argument("source", help="Path to untracked JSON or JSONL ratings file.")
    p_imp.add_argument("--ledger", default=str(DEFAULT_LEDGER), help="Untracked JSONL ledger path.")
    p_imp.set_defaults(func=cmd_import_ratings)

    p_cmp = sub.add_parser("compare", help="Run pairwise A/B local DSP delta and optional Decisions API / Neon comparison.")
    p_cmp.add_argument("clip_a", help="Candidate A media file or job directory.")
    p_cmp.add_argument("clip_b", help="Candidate B media file or job directory.")
    p_cmp.add_argument("--task", choices=rubrics.TASKS, default="auto")
    p_cmp.add_argument("--ref-image", action="append", default=None)
    p_cmp.add_argument("--ref-audio", default=None)
    p_cmp.add_argument("--source-audio", default=None)
    p_cmp.add_argument("--lyrics", default=None)
    p_cmp.add_argument("--with-gemini", action="store_true")
    p_cmp.add_argument("--backend", choices=("decisions", "neon"), default=DEFAULT_BACKEND)
    p_cmp.add_argument("--gemini-model", default=None)
    p_cmp.add_argument("--audio-only", action="store_true")
    p_cmp.add_argument("--media-resolution", choices=("low", "medium", "high"), default=DEFAULT_MEDIA_RESOLUTION)
    p_cmp.add_argument("--thinking-level", choices=("low", "medium", "high"), default=DEFAULT_THINKING_LEVEL)
    p_cmp.add_argument("--dry-run", action="store_true")
    p_cmp.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    p_cmp.set_defaults(func=cmd_compare)

    p_rep = sub.add_parser("report", help="Compute feature correlations, roll-up calibration, recipe attribution, and triage queue ($0 local).")
    p_rep.add_argument("--ledger", default=str(DEFAULT_LEDGER), help="Untracked JSONL ledger path.")
    p_rep.add_argument("--task", default=None, help="Optional task filter.")
    p_rep.add_argument("--json", action="store_true", help="Emit JSON report.")
    p_rep.set_defaults(func=cmd_report)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

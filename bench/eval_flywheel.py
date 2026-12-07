#!/usr/bin/env python3
"""Model-agnostic multimodal evaluation flywheel CLI.

Composes local deterministic audio/video physics (`bench/preflight_audio.py`,
`bench/measure_audio_video_coupling.py`, comparative DSP, frame-seam checks)
with opt-in structured perceptual rubrics via the compiled `gemini-api` CLI
(`gemini-api generate`, `"store": false`, inline `<14 MB`) and owner ground-truth
ratings stored in an untracked append-only JSONL ledger (`data/results/eval_flywheel.jsonl`).

Security & privacy boundaries:
  - Contains zero hardcoded songs, artists, clip paths, or machine paths.
  - Never reads API keys, env secrets, or credential config files; all API
    authentication stays strictly inside the external `gemini-api` binary.
  - Offline ($0, zero network) by default; remote evaluation runs only when
    `--with-gemini` is explicitly supplied, prints the exact files and byte
    sizes leaving the machine, and refuses inline payloads over 14 MB.
  - Refuses writing a ledger inside tracked repo paths (only `data/`,
    `$H3_OUTPUT_DIR`, or system temp directories are accepted).

Usage:
  "$PY" bench/eval_flywheel.py ingest <media_or_job_dir> [--task auto|music_cover|music_video|song_audio|av_scene] [--with-gemini]
  "$PY" bench/eval_flywheel.py rate <clip_id> --tier good|promising|bad|broken [--tags a,b] [--note "..."]
  "$PY" bench/eval_flywheel.py import-ratings <untracked_ratings.json_or_jsonl>
  "$PY" bench/eval_flywheel.py compare <clip_a> <clip_b> [--with-gemini]
  "$PY" bench/eval_flywheel.py report [--task ...] [--json]
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
REPO = BENCH_DIR.parent
for _p in (str(REPO), str(BENCH_DIR), str(REPO / "workflows")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import eval_rubrics as rubrics  # noqa: E402
import h3_env  # noqa: E402
from lineage.probe import scrub_path  # noqa: E402
import preflight_audio as pa  # noqa: E402

h3_env.load()

DEFAULT_LEDGER = REPO / "data" / "results" / "eval_flywheel.jsonl"
DEFAULT_GEMINI_MODEL = "gemini-4-neon"
MAX_INLINE_BYTES = 14 * 1024 * 1024  # Safe raw cap under 20 MB base64 CLI limit

VIDEO_EXTS: frozenset[str] = frozenset({".mp4", ".mov", ".mkv", ".webm", ".avi"})
AUDIO_EXTS: frozenset[str] = frozenset({".flac", ".wav", ".mp3", ".m4a", ".aac", ".ogg", ".opus"})
IMAGE_EXTS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp"})
_DIALOGUE_TAG_RE = re.compile(r"<d>\s*(?:\[[^\]]+\]\s*)?(.*?)</d>", re.DOTALL)
_TRIM_START_RE = re.compile(r"(?:start|start_seconds)\s*=\s*(\d+(?:\.\d+)?)")
_TRIM_DUR_RE = re.compile(r"dur\s*=\s*(\d+(?:\.\d+)?)")
_ENCODE_DUR_RE = re.compile(r"\(\s*\d+f\s*=\s*(\d+(?:\.\d+)?)s\s*\)")


# ---------------------------------------------------------------------------
# Path & Ledger Safety Guards
# ---------------------------------------------------------------------------

def validate_ledger_path(ledger: Path) -> Path:
    """Refuse writing private evaluation ledgers inside git-tracked repo folders."""
    resolved = Path(os.path.expandvars(str(ledger))).expanduser().resolve()
    repo_root = REPO.resolve()
    allowed_roots: list[Path] = [
        (repo_root / "data").resolve(),
        Path(tempfile.gettempdir()).resolve(),
    ]
    for env_key in ("H3_OUTPUT_DIR", "H3_COMFY_OUTPUT"):
        val = os.environ.get(env_key)
        if val:
            allowed_roots.append(Path(val).expanduser().resolve())

    if resolved == (repo_root / "data" / "AGENTS.md").resolve():
        raise ValueError(f"Refusing to overwrite tracked repo file: {resolved}")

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
    if not ledger.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in ledger.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        rows.append(json.loads(s))
    return rows


def latest_by_clip_id(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Merge append-only rows by `clip_id`, keeping latest values per top-level block."""
    merged: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row.get("record_type") == "pairwise":
            continue
        cid = str(row.get("clip_id") or "").strip()
        if not cid:
            continue
        if cid not in merged:
            merged[cid] = dict(row)
        else:
            cur = merged[cid]
            for k, v in row.items():
                if v is None:
                    continue
                if isinstance(v, dict) and isinstance(cur.get(k), dict):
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
    fd = os.open(str(safe), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, line.encode("utf-8"))
    finally:
        os.close(fd)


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


def discover_target(target: Path) -> dict[str, Any]:
    """Discover media files, optional refs, expected lyrics, and generic recipe metadata."""
    p = Path(os.path.expandvars(str(target))).expanduser()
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
        "expected_lyrics": None,
        "recipe": {},
    }

    if p.is_file():
        ext = p.suffix.lower()
        if ext in VIDEO_EXTS:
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

    manifest_path = p / "audio_chain_manifest.json"
    if manifest_path.is_file():
        info["model_family"] = "minimax_h3"
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        recipe["pipeline"] = m.get("mode")
        recipe["use_sol"] = bool(m.get("sol_attention"))
        dc = m.get("dual_channel_unfreeze")
        if isinstance(dc, dict):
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
                recipe["ref1_kind"] = _infer_stem_kind(fspec)
                if resolved is not None:
                    info["ref_audio"] = resolved
                    info["ref_audio_window"] = win
            elif "frozen" in role.lower() or "<Audio 2>" in role:
                recipe["source_guide_kind"] = _infer_stem_kind(fspec)
                if resolved is not None:
                    info["source_audio"] = resolved
                    info["source_audio_window"] = win
        if isinstance(m.get("sol_attention"), dict) and "steps" not in recipe:
            recipe["steps"] = m["sol_attention"].get("steps")

    # Inspect graph JSONs generically for LoadImage / LoadAudio / BasicScheduler / prompt stats
    graph_candidates = (
        sorted(p.glob("pass2*graph*.json"))
        + sorted(p.glob("dual_channel*graph*.json"))
        + sorted(p.glob("*graph*.json"))
        + sorted(p.glob("*cover*.json"))
    )
    seen_graphs: set[Path] = set()
    for gp in graph_candidates:
        if gp in seen_graphs:
            continue
        seen_graphs.add(gp)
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
            elif ct == "MiniMaxH3EncodeReferences" and isinstance(ins.get("length"), int) and ins["length"] > 0:
                target_dur_s = round(ins["length"] / 24.0, 4)
            elif ct == "BasicScheduler" and "steps" not in recipe and isinstance(ins.get("steps"), int):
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
                info["expected_lyrics"] = _extract_dialogue_lyrics(ptxt)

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

        ref_nid: str | None = None
        if not info["ref_audio"] and load_audios:
            non_frozen = [(n, path) for n, path in load_audios if n != frozen_src_nid]
            pick_nid, pick_path = non_frozen[0] if non_frozen else load_audios[0]
            ref_nid = pick_nid
            info["ref_audio"] = pick_path
            info["ref_audio_window"] = audio_windows.get(pick_nid)
            recipe.setdefault("ref1_kind", _infer_stem_kind(str(pick_path)))
        if not info["source_audio"] and load_audios:
            src_pick: tuple[str, Path] | None = None
            if frozen_src_nid and frozen_src_nid in load_audio_map and frozen_src_nid != ref_nid:
                src_pick = (frozen_src_nid, load_audio_map[frozen_src_nid])
            else:
                rem = [(n, path) for n, path in load_audios if n != ref_nid]
                if rem:
                    src_pick = rem[0]
            if src_pick is not None:
                info["source_audio"] = src_pick[1]
                info["source_audio_window"] = audio_windows.get(src_pick[0])
                recipe.setdefault("source_guide_kind", _infer_stem_kind(str(src_pick[1])))
        if info["ref_images"] or info["ref_audio"]:
            break

    prompts_path = p / "prompts.json"
    if prompts_path.is_file():
        try:
            pr = json.loads(prompts_path.read_text(encoding="utf-8"))
            if isinstance(pr, dict):
                # Prefer dual_channel or pass2 prompt if present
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
                    info["expected_lyrics"] = _extract_dialogue_lyrics(prompt_text)
        except Exception:
            pass

    recipe["n_ref_images"] = len(info["ref_images"])
    info["recipe"] = {k: v for k, v in recipe.items() if v is not None}
    return info


# ---------------------------------------------------------------------------
# Local $0 Deterministic Audio + Video Physics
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
    vals = []
    for i in range(0, len(x) - n_fft + 1, hop):
        spec = np.abs(np.fft.rfft(x[i : i + n_fft] * win))[mask]
        vals.append(float(np.sqrt(np.mean(spec * spec))))
    return np.asarray(vals, dtype=np.float64)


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
    for i in range(0, len(x) - n_fft + 1, hop):
        mag2 = np.abs(np.fft.rfft(x[i : i + n_fft] * win))[mask] ** 2
        for b in range(12):
            pc[b] += float(mag2[bins == b].sum())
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


def _video_stability_metrics(mp4: Path) -> dict[str, Any]:
    """Compute mean frame delta, unintended cut count, and 17*k seam luma jumps locally."""
    import cv2

    cap = cv2.VideoCapture(str(mp4))
    if not cap.isOpened():
        return {}
    lumas: list[float] = []
    deltas: list[float] = []
    prev: np.ndarray | None = None
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, (160, 120), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            lumas.append(float(small.mean()))
            if prev is not None:
                deltas.append(float(np.abs(small - prev).mean()))
            prev = small
    finally:
        cap.release()

    if not deltas:
        return {"video_frames": len(lumas)}
    d_arr = np.asarray(deltas, dtype=np.float64)
    luma_diffs = np.abs(np.diff(np.asarray(lumas, dtype=np.float64)))
    seam_idx = [i - 1 for i in range(17, len(lumas), 17) if i - 1 < len(luma_diffs)]
    max_seam_luma = float(np.max(luma_diffs[seam_idx])) * 255.0 if seam_idx else 0.0
    med_luma = float(np.median(luma_diffs)) * 255.0 if len(luma_diffs) else 0.0
    return {
        "video_frames": len(lumas),
        "mean_frame_delta": round(float(d_arr.mean()), 5),
        "max_frame_delta": round(float(d_arr.max()), 5),
        "frozen_frame_frac": round(float(np.mean(d_arr < 0.001)), 4),
        "unintended_cut_count": int(np.sum(d_arr > 0.12)),
        "max_17k_seam_luma_jump": round(max_seam_luma, 3),
        "median_luma_step": round(med_luma, 3),
    }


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
    cand_mono: np.ndarray | None = None
    cand_dur: float | None = None

    if audio is not None and audio.is_file():
        rep, metrics = pa.inspect_slice(audio, role="output")
        cand_dur = float(metrics.duration_s)
        air_db = None
        if isinstance(metrics.psd_bands_db, dict):
            air_db = metrics.psd_bands_db.get("3k-8k")
            if air_db is None:
                for bk, bv in metrics.psd_bands_db.items():
                    if "3" in bk and "8" in bk:
                        air_db = bv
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
            "lr_mid": round(float(metrics.lr_mid), 4),
            "lr_high": round(float(metrics.lr_high), 4),
            "side_mid_full_db": round(sm_full, 2),
            "side_mid_mid_db": round(sm_mid, 2),
            "side_mid_high_db": round(sm_high, 2),
            "mono_collapse": mono_collapse,
            "clipped": int(metrics.clipped_samples),
            "preflight_verdict": rep.get("verdict"),
        }
        try:
            cand_mono = _decode_mono_32k(audio, start_s=0.0, duration_s=min(30.0, cand_dur + 0.5))
            jump_db = _midclip_rms_jump_db(cand_mono)
            if jump_db is not None:
                out["midclip_rms_jump_db"] = jump_db
        except Exception:
            cand_mono = None

    if cand_mono is not None and ref_audio is not None and ref_audio.is_file():
        try:
            r_start, r_dur = ref_audio_window or (0.0, 15.0)
            ref_mono = _decode_mono_32k(ref_audio, start_s=r_start, duration_s=r_dur or 15.0)
            out["sub180_corr_vs_ref"] = _best_lag_corr(
                _sub_bass_envelope(cand_mono), _sub_bass_envelope(ref_mono)
            )
            c_cand = _chroma_110_1200(cand_mono)
            c_ref = _chroma_110_1200(ref_mono)
            out["chroma_sim_vs_ref"] = round(float(np.dot(c_cand, c_ref)), 4)
        except Exception:
            pass

    if cand_mono is not None and source_audio is not None and source_audio.is_file():
        try:
            s_start, s_dur = source_audio_window or (0.0, cand_dur or 15.0)
            src_mono = _decode_mono_32k(source_audio, start_s=s_start, duration_s=s_dur or cand_dur or 15.0)
            out["sub180_corr_vs_source"] = _best_lag_corr(
                _sub_bass_envelope(cand_mono), _sub_bass_envelope(src_mono)
            )
            c_cand = _chroma_110_1200(cand_mono)
            c_src = _chroma_110_1200(src_mono)
            out["chroma_sim_vs_source"] = round(float(np.dot(c_cand, c_src)), 4)
        except Exception:
            pass

    if mp4 is not None and mp4.is_file():
        try:
            out["video_stability"] = _video_stability_metrics(mp4)
        except Exception:
            pass

        try:
            import measure_audio_video_coupling as mavc

            aud_arg = str(audio) if (audio is not None and audio.is_file()) else None
            beat_rec = mavc.measure("clip", str(mp4), "beat", aud_arg, 4)
            mouth_rec = mavc.measure("clip", str(mp4), "mouth", aud_arg, 4)
            out["av_coupling"] = {
                "beat_corr_lag0": beat_rec.get("beat", {}).get("corr_lag0"),
                "beat_z_lag0": beat_rec.get("beat", {}).get("z_lag0"),
                "mouth_corr_lag0": mouth_rec.get("mouth", {}).get("corr_lag0"),
                "mouth_z_lag0": mouth_rec.get("mouth", {}).get("z_lag0"),
                "mouth_loud_quiet_ratio": mouth_rec.get("mouth", {}).get("loud_to_quiet_motion_ratio"),
            }
        except Exception:
            pass

    return out


# ---------------------------------------------------------------------------
# Zero-Key-Exposure `gemini-api generate` Subprocess Wrapper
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
    parsed = json.loads(joined)
    if not isinstance(parsed, dict):
        raise RuntimeError("gemini-api structured response was not a JSON object")
    return parsed, usage if isinstance(usage, dict) else {}


def build_gemini_command(
    *,
    attachments: list[tuple[str, Path]],
    response_format: dict[str, Any],
    prompt: str,
    model: str,
    dry_run: bool = False,
) -> tuple[list[str], int]:
    """Assemble safe `shell=False` argv for `gemini-api generate` and verify inline byte budget."""
    total_bytes = 0
    for _role, path in attachments:
        if not path.is_file():
            raise FileNotFoundError(f"Attachment not found: {path}")
        total_bytes += path.stat().st_size
    if total_bytes > MAX_INLINE_BYTES:
        raise ValueError(
            f"Combined inline attachments ({total_bytes / (1024 * 1024):.2f} MB) exceed "
            f"safe inline cap ({MAX_INLINE_BYTES / (1024 * 1024):.0f} MB). "
            "Trim/compress attachments rather than silently uploading to Files API."
        )
    body = {"store": False, "response_format": response_format}
    cmd = ["gemini-api", "generate", "-m", model, "--stream=false", "--output-format", "json"]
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
    model: str = DEFAULT_GEMINI_MODEL,
    dry_run: bool = False,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Invoke `gemini-api generate` without touching credentials in Python."""
    if not shutil.which("gemini-api"):
        raise RuntimeError("`gemini-api` CLI not found on PATH.")
    cmd, total_bytes = build_gemini_command(
        attachments=attachments,
        response_format=response_format,
        prompt=prompt,
        model=model,
        dry_run=dry_run,
    )
    print(
        f"[eval_flywheel] {'DRY-RUN' if dry_run else 'SENDING'} "
        f"{len(attachments)} inline attachment(s) ({total_bytes / (1024 * 1024):.2f} MB total) "
        f"to gemini-api generate -m {model} (store=false):",
        file=sys.stderr,
    )
    for idx, (role, path) in enumerate(attachments, 1):
        print(
            f"  {idx}. [{role}] {scrub_path(path)} ({path.stat().st_size / 1024:.0f} KB)",
            file=sys.stderr,
        )

    proc = subprocess.run(cmd, capture_output=True, text=True, shell=False, check=False)
    if proc.returncode != 0:
        err_snip = (proc.stderr or proc.stdout).strip()[:500]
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
    factors = perceptual.get("factors") if isinstance(perceptual, dict) else {}
    if isinstance(factors, dict):
        for k, v in factors.items():
            if v in rubrics.SEVERITY_RANK:
                # Store as defect severity 0/1/2 (negative r vs owner tier means defect lowers tier)
                feats[f"factor.{k}"] = float(rubrics.SEVERITY_RANK[v])
    return feats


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
    tag_metrics: dict[str, dict[str, Any]] = {}
    for r in rated:
        owner_tags = {rubrics.normalize_tag(t) for t in (r["owner"].get("tags") or [])}
        factors = (r.get("perceptual") or {}).get("factors") or {}
        if not factors:
            continue
        seen_factors: set[str] = set()
        for tag_key, factor_key in rubrics.TAG_TO_FACTOR.items():
            if factor_key not in factors or factor_key in seen_factors:
                continue
            seen_factors.add(factor_key)
            bucket = tag_metrics.setdefault(
                factor_key, {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
            )
            pred_pos = rubrics.SEVERITY_RANK.get(str(factors[factor_key]), 0) >= 2
            true_pos = any(
                rubrics.TAG_TO_FACTOR.get(t) == factor_key for t in owner_tags
            )
            if pred_pos and true_pos:
                bucket["tp"] += 1
            elif pred_pos and not true_pos:
                bucket["fp"] += 1
            elif not pred_pos and true_pos:
                bucket["fn"] += 1
            else:
                bucket["tn"] += 1

    for fk, b in tag_metrics.items():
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
        if not r.get("perceptual"):
            continue
        ah = (r.get("dsp_cv") or {}).get("audio_health") or {}
        fac = (r.get("perceptual") or {}).get("factors") or {}
        fails = sorted(k for k, v in fac.items() if rubrics.SEVERITY_RANK.get(str(v), 0) >= 3)
        majors = sorted(k for k, v in fac.items() if rubrics.SEVERITY_RANK.get(str(v), 0) == 2)
        minors = sorted(k for k, v in fac.items() if rubrics.SEVERITY_RANK.get(str(v), 0) == 1)
        passes = sum(1 for v in fac.values() if rubrics.SEVERITY_RANK.get(str(v), 0) == 0)
        per_clip_calibration.append({
            "clip_id": r["clip_id"],
            "owner_tier": r["owner"]["tier"],
            "owner_tags": r["owner"].get("tags") or [],
            "pred_tier": (r.get("rollup") or {}).get("tier"),
            "passes": passes,
            "fails": fails,
            "majors": majors,
            "minor_count": len(minors),
            "side_mid_full_db": ah.get("side_mid_full_db"),
            "crest_db": ah.get("crest_db"),
            "flatness_1k_4k": ah.get("flatness_1k_4k"),
        })

    return {
        "total_clips": len(records),
        "rated_clips": len(rated),
        "unrated_clips": len(unrated),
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
            lines.append(
                f"  {row['clip_id']:48s} owner={row['owner_tier']:9s} pred={str(row['pred_tier']):9s} "
                f"pass={row['passes']:2d} min={row['minor_count']:2d} maj={row['majors']} fail={row['fails']} "
                f"S/M={row['side_mid_full_db']} CR={row['crest_db']}"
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
    proc = subprocess.run(cmd, capture_output=True, text=True, shell=False, check=False)
    if proc.returncode == 0 and out_flac.is_file() and out_flac.stat().st_size > 0:
        return out_flac
    return path


def cmd_ingest(args: argparse.Namespace) -> int:
    info = discover_target(Path(args.target))
    clip_id = args.clip_id or info["clip_id"]
    mp4 = Path(args.video).expanduser() if args.video else info["mp4"]
    audio = Path(args.audio).expanduser() if args.audio else info["audio"]
    ref_images = [Path(p).expanduser() for p in (args.ref_image or [])] or info["ref_images"]
    ref_audio = Path(args.ref_audio).expanduser() if args.ref_audio else info["ref_audio"]
    source_audio = Path(args.source_audio).expanduser() if args.source_audio else info["source_audio"]
    ref_audio_window = None if args.ref_audio else info.get("ref_audio_window")
    source_audio_window = None if args.source_audio else info.get("source_audio_window")
    expected_lyrics = args.lyrics or info["expected_lyrics"]
    model_family = args.model_family or info["model_family"]

    has_video = mp4 is not None and mp4.is_file()
    has_audio = audio is not None and audio.is_file()
    eff_task = rubrics.resolve_task(
        args.task,
        has_video=has_video,
        has_audio=has_audio,
        has_ref_audio=ref_audio is not None and ref_audio.is_file(),
        has_source_audio=source_audio is not None and source_audio.is_file(),
    )

    dsp_cv = collect_local_dsp_cv(
        mp4=mp4 if has_video else None,
        audio=audio if has_audio else None,
        ref_audio=ref_audio if (ref_audio and ref_audio.is_file()) else None,
        source_audio=source_audio if (source_audio and source_audio.is_file()) else None,
        ref_audio_window=ref_audio_window,
        source_audio_window=source_audio_window,
    )

    perceptual: dict[str, Any] | None = None
    rollup: dict[str, Any] | None = None
    if args.with_gemini or args.dry_run:
        active_factors = rubrics.select_active_factors(
            eff_task,
            has_video=has_video,
            has_audio=has_audio,
            has_ref_image=bool(ref_images),
            has_ref_audio=ref_audio is not None and ref_audio.is_file(),
            has_source_audio=source_audio is not None and source_audio.is_file(),
        )
        with tempfile.TemporaryDirectory(prefix="eval_flywheel_inline_") as td:
            tmp_dir = Path(td)
            attachments: list[tuple[str, Path]] = []
            if ref_images:
                attachments.append(("Visual reference still for target subject and setting", ref_images[0]))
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
            if has_video and mp4 is not None:
                attachments.append(("Candidate generated video with audio", mp4))
            if has_audio and audio is not None and audio != mp4:
                cand_att = _prepare_inline_audio_attachment(
                    audio, window=None, tmp_dir=tmp_dir, tag="cand_audio", max_untrimmed_s=None
                )
                attachments.append(("Candidate generated lossless audio track", cand_att))

            dsp_summary = None
            if getattr(args, "pass_dsp_context", False):
                ah = dsp_cv.get("audio_health") or {}
                dsp_summary = {
                    "rms_dbfs": ah.get("rms_dbfs"),
                    "crest_db": ah.get("crest_db"),
                    "flatness_1k_4k": ah.get("flatness_1k_4k"),
                    "air_3k_8k_db": ah.get("air_3k_8k_db"),
                    "lr_high": ah.get("lr_high"),
                    "sub180_corr_vs_ref": dsp_cv.get("sub180_corr_vs_ref"),
                    "sub180_corr_vs_source": dsp_cv.get("sub180_corr_vs_source"),
                    "chroma_sim_vs_source": dsp_cv.get("chroma_sim_vs_source"),
                }
            prompt = rubrics.build_eval_prompt(
                [role for role, _ in attachments],
                active_factors,
                expected_lyrics=expected_lyrics,
                dsp_context=dsp_summary,
            )
            schema = rubrics.build_response_schema(active_factors)
            parsed, usage = run_gemini_eval(
                attachments=attachments,
                response_format=schema,
                prompt=prompt,
                model=args.gemini_model,
                dry_run=args.dry_run,
            )
        if args.dry_run:
            return 0
        assert parsed is not None
        perceptual = {
            "model": args.gemini_model,
            "factors": parsed.get("factors") or {},
            "primary_defects": parsed.get("primary_defects") or [],
            "moments": parsed.get("moments") or [],
            "summary": parsed.get("summary") or "",
            "usage": usage,
        }
        rollup = rubrics.rollup_tier(perceptual["factors"], dsp_cv)

    row: dict[str, Any] = {
        "record_type": "clip_eval",
        "clip_id": clip_id,
        "ingested_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "task": eff_task,
        "model_family": model_family,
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
    append_ledger_row(Path(args.ledger), row)
    if args.json:
        print(json.dumps(row, indent=2))
    else:
        tier_str = rollup["tier"] if rollup else "local_only"
        print(f"INGESTED {clip_id} (task={eff_task}, tier={tier_str}) -> {scrub_path(args.ledger)}")
        if rollup:
            print(
                f"  broken={rollup['broken_triggers']} bad={rollup['bad_triggers']} "
                f"bottlenecks={rollup['bottlenecks_blocking_good']}"
            )
        if perceptual and perceptual.get("summary"):
            print(f"  summary: {perceptual['summary']}")
        if perceptual and perceptual.get("moments"):
            for m in perceptual["moments"]:
                print(
                    f"  moment @{m.get('t_start_s', 0):.1f}-{m.get('t_end_s', 0):.1f}s "
                    f"[{m.get('severity')}] {m.get('factor')}: {m.get('detail')}"
                )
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
        # Support suite JSON shape (`baseline_*` + `runs: {id: {...}}`) or list of dicts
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
                    extra["recipe"] = {
                        "steps": data.get("steps"),
                        "router_wired": item["router"].get("wired"),
                        "melody_end_percent": item["router"].get("melody_end_percent"),
                        "timbre_gain_late": item["router"].get("timbre_gain_late"),
                    }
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
    ref_images = [Path(p).expanduser() for p in (args.ref_image or [])] or a_info["ref_images"]
    ref_audio = Path(args.ref_audio).expanduser() if args.ref_audio else (a_info["ref_audio"] or b_info["ref_audio"])
    source_audio = Path(args.source_audio).expanduser() if args.source_audio else (a_info["source_audio"] or b_info["source_audio"])
    lyrics = args.lyrics or a_info["expected_lyrics"] or b_info["expected_lyrics"]

    ref_audio_window = None if args.ref_audio else (a_info.get("ref_audio_window") or b_info.get("ref_audio_window"))
    source_audio_window = None if args.source_audio else (a_info.get("source_audio_window") or b_info.get("source_audio_window"))
    dsp_a = collect_local_dsp_cv(
        mp4=a_info["mp4"], audio=a_info["audio"], ref_audio=ref_audio, source_audio=source_audio,
        ref_audio_window=ref_audio_window, source_audio_window=source_audio_window,
    )
    dsp_b = collect_local_dsp_cv(
        mp4=b_info["mp4"], audio=b_info["audio"], ref_audio=ref_audio, source_audio=source_audio,
        ref_audio_window=ref_audio_window, source_audio_window=source_audio_window,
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
        has_video = bool(a_info["mp4"] and b_info["mp4"])
        has_audio = bool(a_info["audio"] and b_info["audio"])
        active = rubrics.select_active_factors(
            args.task,
            has_video=has_video,
            has_audio=has_audio,
            has_ref_image=bool(ref_images),
            has_ref_audio=bool(ref_audio and ref_audio.is_file()),
            has_source_audio=bool(source_audio and source_audio.is_file()),
        )
        with tempfile.TemporaryDirectory(prefix="eval_flywheel_cmp_") as td:
            tmp_dir = Path(td)
            attachments: list[tuple[str, Path]] = []
            if ref_images:
                attachments.append(("Visual reference still", ref_images[0]))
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
                attachments.append(("Candidate A video with audio", a_info["mp4"]))
                attachments.append(("Candidate B video with audio", b_info["mp4"]))
            elif has_audio:
                attachments.append((
                    "Candidate A audio",
                    _prepare_inline_audio_attachment(
                        a_info["audio"], window=None, tmp_dir=tmp_dir, tag="cand_a_audio", max_untrimmed_s=None
                    ),
                ))
                attachments.append((
                    "Candidate B audio",
                    _prepare_inline_audio_attachment(
                        b_info["audio"], window=None, tmp_dir=tmp_dir, tag="cand_b_audio", max_untrimmed_s=None
                    ),
                ))

            prompt = rubrics.build_pairwise_prompt([r for r, _ in attachments], active, expected_lyrics=lyrics)
            schema = rubrics.build_pairwise_schema(active)
            parsed, usage = run_gemini_eval(
                attachments=attachments,
                response_format=schema,
                prompt=prompt,
                model=args.gemini_model,
                dry_run=args.dry_run,
            )
        if args.dry_run:
            return 0
        result["pairwise"] = {"model": args.gemini_model, "result": parsed, "usage": usage}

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

    p_ing = sub.add_parser("ingest", help="Extract local DSP/CV physics and opt-in Gemini perceptual rubric for a clip or job dir.")
    p_ing.add_argument("target", help="Media file (.mp4/.flac/.wav) or ComfyUI job directory.")
    p_ing.add_argument("--clip-id", default=None, help="Stable identifier for the clip (defaults to filename stem / dir name).")
    p_ing.add_argument("--task", choices=rubrics.TASKS, default="auto", help="Evaluation rubric task profile.")
    p_ing.add_argument("--model-family", default=None, help="Optional generator family label (e.g. minimax_h3, gemini_omni, ltx).")
    p_ing.add_argument("--video", default=None, help="Explicit video override.")
    p_ing.add_argument("--audio", default=None, help="Explicit lossless audio override.")
    p_ing.add_argument("--ref-image", action="append", default=None, help="Optional visual reference still (repeatable).")
    p_ing.add_argument("--ref-audio", default=None, help="Optional timbre/vocalist reference audio.")
    p_ing.add_argument("--source-audio", default=None, help="Optional source melody/timing guide audio.")
    p_ing.add_argument("--lyrics", default=None, help="Optional expected sung/spoken text.")
    p_ing.add_argument("--with-gemini", action="store_true", help="Opt-in: send inline attachments (<14 MB, store=false) to gemini-api generate.")
    p_ing.add_argument("--pass-dsp-context", action="store_true", help="Optional: include numeric local DSP metrics in the Gemini prompt (off by default to prevent metric anchoring).")
    p_ing.add_argument("--gemini-model", default=DEFAULT_GEMINI_MODEL, help=f"Gemini model ID (default: {DEFAULT_GEMINI_MODEL}).")
    p_ing.add_argument("--dry-run", action="store_true", help="Preview redacted gemini-api request offline without sending or writing ledger.")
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

    p_cmp = sub.add_parser("compare", help="Run pairwise A/B local DSP delta and optional Gemini forced-choice comparison.")
    p_cmp.add_argument("clip_a", help="Candidate A media file or job directory.")
    p_cmp.add_argument("clip_b", help="Candidate B media file or job directory.")
    p_cmp.add_argument("--task", choices=rubrics.TASKS, default="auto")
    p_cmp.add_argument("--ref-image", action="append", default=None)
    p_cmp.add_argument("--ref-audio", default=None)
    p_cmp.add_argument("--source-audio", default=None)
    p_cmp.add_argument("--lyrics", default=None)
    p_cmp.add_argument("--with-gemini", action="store_true")
    p_cmp.add_argument("--gemini-model", default=DEFAULT_GEMINI_MODEL)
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

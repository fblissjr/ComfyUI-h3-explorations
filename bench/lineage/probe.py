"""Single-pass PCM probing, cached ffprobe metadata, path scrubbing, and cache/source discovery."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent.parent
REPO = BENCH_DIR.parent
for _p in (str(REPO), str(BENCH_DIR), str(REPO / "workflows")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import h3_audio_rules as ar  # noqa: E402
import h3_env  # noqa: E402
import preflight_audio as pa  # noqa: E402

from .models import AUDIO_MEDIA_EXTS  # noqa: E402

h3_env.load()

_SUBPROCESS_ENV = {
    k: v
    for k, v in os.environ.items()
    if k in ("PATH", "HOME", "TMPDIR", "TEMP", "TMP", "LANG", "LC_ALL", "LD_LIBRARY_PATH")
}

_SHA_CACHE: dict[str, str] = {}
_STREAM_CACHE: dict[str, dict[str, Any]] = {}


def scrub_path(val: str | Path | None) -> str | None:
    if val is None:
        return None
    s = str(val)
    for key in ("H3_OUTPUT_DIR", "H3_COMFY_OUTPUT", "H3_INPUT_DIR", "H3_COMFY_INPUT", "H3_MODEL_STORE"):
        root = os.environ.get(key)
        if root and s.startswith(root):
            return f"${key}" + s[len(root):]
    repo_s = str(REPO)
    if s.startswith(repo_s):
        return s[len(repo_s):].lstrip("/") or "."
    return s


def expand_scrubbed_path(spec: str | None) -> Path | None:
    if not spec:
        return None
    s = os.path.expandvars(str(spec))
    p = Path(s).expanduser()
    if p.exists():
        return p
    resolved = pa.resolve_media_path(s)
    if resolved is not None:
        return resolved
    return p


def sha256_file(path: Path) -> str:
    """Lazy, cached SHA-256 hex digest (computed only when explicitly needed for source/pack lookup)."""
    key = str(path.resolve())
    if key in _SHA_CACHE:
        return _SHA_CACHE[key]
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    digest = h.hexdigest()
    _SHA_CACHE[key] = digest
    return digest


def _float_or_none(v: Any) -> float | None:
    if v in (None, "", "N/A"):
        return None
    try:
        val = float(v)
        return val if math.isfinite(val) else None
    except (TypeError, ValueError):
        return None


def _int_or_none(v: Any) -> int | None:
    if v in (None, "", "N/A"):
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def probe_stream_details(path: Path, *, known_sha256: str | None = None) -> dict[str, Any]:
    """Probe container/codec/bitrate/sample-format metadata via `ffprobe` (cached, zero full-file hashing)."""
    key = str(path.resolve())
    if key in _STREAM_CACHE:
        cached = dict(_STREAM_CACHE[key])
        if known_sha256 and not cached.get("sha256_12"):
            cached["sha256_12"] = known_sha256[:12]
        return cached

    info: dict[str, Any] = {
        "file_size_bytes": path.stat().st_size if path.is_file() else None,
        "sha256_12": known_sha256[:12] if known_sha256 else (_SHA_CACHE[key][:12] if key in _SHA_CACHE else None),
        "container": path.suffix.lstrip(".").lower() or "unknown",
        "codec": "unknown",
        "profile": None,
        "sample_fmt": None,
        "bits_per_sample": None,
        "sample_rate": None,
        "channels": None,
        "bit_rate_kbps": None,
        "duration_s": None,
        "has_video": False,
        "av_offset_s": None,
    }

    ffprobe = shutil.which("ffprobe")
    if ffprobe and path.is_file():
        try:
            raw = subprocess.check_output(
                [
                    ffprobe, "-v", "error",
                    "-show_entries",
                    "stream=index,codec_type,codec_name,profile,sample_fmt,sample_rate,channels,bit_rate,bits_per_raw_sample,bits_per_sample,duration,start_time",
                    "-show_entries",
                    "format=format_name,duration,bit_rate,size",
                    "-of", "json",
                    str(path),
                ],
                stderr=subprocess.PIPE,
                text=True,
                env=_SUBPROCESS_ENV,
            )
            data = json.loads(raw)
            fmt = data.get("format") or {}
            streams = data.get("streams") or []
            a_st = next((s for s in streams if s.get("codec_type") == "audio"), None)
            v_st = next((s for s in streams if s.get("codec_type") == "video"), None)
            if fmt.get("format_name"):
                info["container"] = str(fmt["format_name"])
            if v_st is not None:
                info["has_video"] = True
            if a_st is not None:
                info["codec"] = str(a_st.get("codec_name") or "unknown")
                prof = a_st.get("profile")
                if prof and str(prof).lower() != "unknown":
                    info["profile"] = str(prof)
                info["sample_fmt"] = a_st.get("sample_fmt")
                info["sample_rate"] = _int_or_none(a_st.get("sample_rate"))
                info["channels"] = _int_or_none(a_st.get("channels"))
                bps = _int_or_none(a_st.get("bits_per_raw_sample")) or _int_or_none(a_st.get("bits_per_sample"))
                if bps and bps > 0:
                    info["bits_per_sample"] = bps
                br = _float_or_none(a_st.get("bit_rate"))
                if br is None and v_st is None:
                    br = _float_or_none(fmt.get("bit_rate"))
                if br is not None and br > 0:
                    info["bit_rate_kbps"] = round(br / 1000.0, 1)
                dur = _float_or_none(a_st.get("duration")) or _float_or_none(fmt.get("duration"))
                if dur is not None:
                    info["duration_s"] = round(dur, 4)
                a0 = _float_or_none(a_st.get("start_time"))
                v0 = _float_or_none(v_st.get("start_time")) if v_st is not None else None
                if a0 is not None and v0 is not None:
                    info["av_offset_s"] = round(a0 - v0, 6)
        except Exception:
            pass

    if info["sample_rate"] is None and path.is_file():
        try:
            p = pa.probe_audio_stream(path)
            info["sample_rate"] = p.get("sample_rate")
            info["channels"] = p.get("channels")
            info["duration_s"] = round(float(p["duration_s"]), 4) if p.get("duration_s") is not None else None
            info["codec"] = str(p.get("codec_name") or info["codec"])
        except Exception:
            pass

    # Infer bitrate for uncompressed PCM if ffprobe returned None
    if info["bit_rate_kbps"] is None and info["sample_rate"] and info["channels"]:
        codec = str(info["codec"])
        bits = info["bits_per_sample"]
        if codec.startswith("pcm_f32") or codec.startswith("pcm_s32"):
            bits = 32
        elif codec.startswith("pcm_s24"):
            bits = 24
        elif codec.startswith("pcm_s16"):
            bits = 16
        if bits:
            info["bits_per_sample"] = bits
            info["bit_rate_kbps"] = round(info["sample_rate"] * info["channels"] * bits / 1000.0, 1)

    _STREAM_CACHE[key] = dict(info)
    return info


def measure_audio_metrics(
    path: Path,
    *,
    role: str,
    start_s: float = 0.0,
    duration_s: float | None = None,
    volume_db: float = 0.0,
    stream: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Single-pass decode + canonical `h3_audio_rules.analyze_pcm_32k` metrics + BigVGAN saturation."""
    if not path.is_file():
        return {}
    try:
        st = stream if (stream and stream.get("sample_rate") and stream.get("channels")) else probe_stream_details(path)
        sr = int(st["sample_rate"])
        ch = int(st["channels"])
        src_dur = st.get("duration_s")
        gain = 10.0 ** (float(volume_db) / 20.0) if volume_db else 1.0

        # Single native float32 PCM decode (reused directly for 32 kHz stereo, or sinc-resampled in memory)
        native_arr = pa._decode_f32(
            path,
            start_s=start_s,
            duration_s=duration_s,
            sample_rate=sr,
            channels=ch,
        )
        if gain != 1.0:
            native_arr = native_arr * gain

        abs_a = np.abs(native_arr)
        native_peak = float(np.max(abs_a))
        native_clipped = int(np.sum(abs_a >= ar.DIGITAL_CLIP_THRESHOLD))
        native_dc = float(np.mean(native_arr))
        sat_099 = int(np.sum(abs_a >= 0.99))
        sat_0998 = int(np.sum(abs_a >= 0.998))

        # Match stereo 32 kHz layout for canonical `h3_audio_rules.analyze_pcm_32k` without re-decoding the file
        if native_arr.shape[0] == 1:
            stereo_native = np.repeat(native_arr, 2, axis=0)
        elif native_arr.shape[0] == 2:
            stereo_native = native_arr
        else:
            stereo_native = native_arr[:2]

        if sr == ar.AUDIO_SAMPLE_RATE:
            stereo_32k = stereo_native
        else:
            try:
                stereo_32k = pa._comfy_sinc_resample(stereo_native, sr, ar.AUDIO_SAMPLE_RATE)
            except Exception:
                stereo_32k = pa._decode_f32(
                    path,
                    start_s=start_s,
                    duration_s=duration_s,
                    sample_rate=ar.AUDIO_SAMPLE_RATE,
                    channels=ar.AUDIO_CHANNELS,
                )
                if gain != 1.0:
                    stereo_32k = stereo_32k * gain

        m = ar.analyze_pcm_32k(
            stereo_32k,
            role=role,
            start_s=start_s,
            source_sr=sr,
            source_ch=ch,
            source_dur_s=float(src_dur) if isinstance(src_dur, (int, float)) else None,
            native_peak=native_peak,
            native_clipped=native_clipped,
            native_dc=native_dc,
        )
    except Exception as exc:
        return {"error": str(exc), "verdict": "FAIL"}

    findings = ar.evaluate_health(m)
    verdict = "PASS"
    for lvl in ("FAIL", "WARN"):
        if any(f.level == lvl for f in findings):
            verdict = lvl
            break

    bands = m.psd_bands_db
    b_1_3k = bands.get("1k_3khz", 0.0)
    b_3_8k = bands.get("3k_8khz", 0.0)
    honk_db = round(b_1_3k - b_3_8k, 2)

    return {
        "duration_s": round(m.duration_s, 4),
        "samples_32k": int(m.samples_32k),
        "rms_dbfs": round(m.rms_dbfs, 2),
        "peak_dbfs": round(m.peak_dbfs, 2),
        "peak_linear": round(m.peak, 5),
        "crest_db": round(m.crest_db, 2),
        "dyn_range_db": round(m.dyn_range_db, 2),
        "flatness_1k_4k": round(m.flatness_1k_4k, 3),
        "sub_120hz_db": round(bands.get("lt_120hz", 0.0), 2),
        "mid_1_3k_db": round(b_1_3k, 2),
        "air_3k_8k_db": round(b_3_8k, 2),
        "hi_8k_16k_db": round(bands.get("8k_16khz", 0.0), 2),
        "honk_1_3k_vs_3_8k_db": honk_db,
        "lr_full": round(m.lr_full, 3),
        "lr_mid": round(m.lr_mid, 3),
        "lr_high": round(m.lr_high, 3),
        "side_mid_high_db": round(m.side_mid_high_db, 2),
        "dc_offset": round(m.dc_offset, 6),
        "clipped": int(m.clipped_samples),
        "samples_ge_099": sat_099,
        "samples_ge_0998": sat_0998,
        "mono_identical_lr": bool(m.mono_identical_lr),
        "verdict": verdict,
        "health_codes": [f.code for f in findings if f.level in ("WARN", "FAIL")],
        "health_findings": [asdict(f) for f in findings if f.level in ("WARN", "FAIL")],
    }


def compute_metric_deltas(parent_m: dict[str, Any], child_m: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, dkey in (
        ("rms_dbfs", "d_rms_db"),
        ("crest_db", "d_crest_db"),
        ("flatness_1k_4k", "d_flatness"),
        ("air_3k_8k_db", "d_air_db"),
        ("honk_1_3k_vs_3_8k_db", "d_honk_db"),
        ("lr_high", "d_lrh"),
    ):
        a = parent_m.get(key)
        b = child_m.get(key)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            prec = 3 if key in ("flatness_1k_4k", "lr_high") else 2
            out[dkey] = round(float(b) - float(a), prec)
    return out


# ---------------------------------------------------------------------------
# Cache & raw-source discovery helpers
# ---------------------------------------------------------------------------

def _search_roots(kind: str) -> list[Path]:
    return pa._find_dirs(kind)


def _prep_cache_roots(extra_cache: Path | None = None) -> list[Path]:
    roots: list[Path] = []
    if extra_cache is not None:
        roots.append(extra_cache)
    for out_d in _search_roots("output"):
        cand = out_d / "audio_prep"
        if cand.is_dir():
            roots.append(cand)
    seen: set[Path] = set()
    uniq: list[Path] = []
    for r in roots:
        try:
            rr = r.resolve()
        except OSError:
            rr = r
        if rr not in seen:
            seen.add(rr)
            uniq.append(r)
    return uniq


def find_track_analysis(
    slug: str | None,
    sha256: str | None = None,
    *,
    extra_cache: Path | None = None,
) -> tuple[Path | None, dict[str, Any] | None]:
    """Locate `audio_prep/<slug>/track_analysis.json` matching `slug` or `ingest.sha256`."""
    roots = _prep_cache_roots(extra_cache)
    if slug:
        for r in roots:
            cand = r / slug / "track_analysis.json"
            if cand.is_file():
                try:
                    data = json.loads(cand.read_text())
                    if not sha256 or data.get("ingest", {}).get("sha256") == sha256:
                        return cand.parent, data
                except Exception:
                    pass
    if sha256:
        for r in roots:
            for meta_p in sorted(r.glob("*/track_analysis.json")):
                try:
                    data = json.loads(meta_p.read_text())
                    if data.get("ingest", {}).get("sha256") == sha256:
                        return meta_p.parent, data
                except Exception:
                    pass
    return None, None


def find_raw_source_file(
    slug: str | None,
    sha256: str | None = None,
    hint_path: str | None = None,
    *,
    extra_input_dirs: list[Path] | None = None,
) -> Path | None:
    """Locate the original source media file (`mp4`/`webm`/`wav`/`mp3`) by hint, slug, or lazy sha256."""
    if hint_path:
        p = expand_scrubbed_path(hint_path)
        if p is not None and p.is_file():
            return p

    dirs = list(extra_input_dirs or []) + _search_roots("input")
    seen_dirs: set[Path] = set()
    uniq_dirs: list[Path] = []
    for d in dirs:
        if not d.is_dir():
            continue
        try:
            rd = d.resolve()
        except OSError:
            rd = d
        if rd not in seen_dirs:
            seen_dirs.add(rd)
            uniq_dirs.append(d)

    # 1. Check fast exact slug matches first (avoids scanning/hashing unrelated files)
    slug_hits: list[Path] = []
    if slug:
        for d in uniq_dirs:
            for ext in AUDIO_MEDIA_EXTS:
                p = d / f"{slug}{ext}"
                if p.is_file() and p not in slug_hits:
                    slug_hits.append(p)
        if sha256:
            for p in slug_hits:
                try:
                    if sha256_file(p) == sha256:
                        return p
                except OSError:
                    continue
        elif slug_hits:
            return slug_hits[0]

    # 2. Only scan other top-level media files when sha256 didn't match a slug hit
    if sha256:
        for d in uniq_dirs:
            for p in sorted(d.iterdir()):
                if p.is_file() and p.suffix.lower() in AUDIO_MEDIA_EXTS and p not in slug_hits:
                    try:
                        if sha256_file(p) == sha256:
                            return p
                    except OSError:
                        continue

    return slug_hits[0] if slug_hits else None


def find_cover_packs_for_sha(sha256: str, *, extra_input_dirs: list[Path] | None = None) -> list[Path]:
    """Find any `$H3_INPUT_DIR/*/manifest.json` cover-packs referencing `sha256`."""
    hits: list[Path] = []
    dirs = list(extra_input_dirs or []) + _search_roots("input")
    seen: set[Path] = set()
    for d in dirs:
        if not d.is_dir():
            continue
        for mp in sorted(d.glob("*/manifest.json")):
            try:
                rmp = mp.resolve()
            except OSError:
                rmp = mp
            if rmp in seen:
                continue
            seen.add(rmp)
            try:
                m = json.loads(mp.read_text())
            except Exception:
                continue
            src_sha = (m.get("source_track") or {}).get("sha256")
            tgt_sha = (m.get("target_track") or {}).get("sha256")
            if sha256 and sha256 in (src_sha, tgt_sha):
                hits.append(mp)
    return hits

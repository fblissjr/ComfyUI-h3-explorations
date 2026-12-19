#!/usr/bin/env python3
"""Pre-queue Audio Preflight for MiniMax H3 raw media files and API graphs.

Inspects raw audio/video sources AND compiled ComfyUI API workflow JSONs across
all H3 audio lanes (`ref_audio_1..3`, `freeze_audio`, `output`, `GuideLatent`,
`SoundCues`) against the single source of truth in `h3_audio_rules.py`
(`32 kHz / 40 Hz / 24 fps`, `39 + 51m` dual-clock vs `17n + 5` `[1,4,4,4,4]` grid,
`0.250 s` 5-clock refs, `<= 3` clips / `<= 15.0 s` Ref2VA budget, SGLang
`frame_count / 24` per-clip truncation cap on `MiniMaxH3EncodeReferences` — `FAIL`
on explicit trims, `WARN` on untrimmed `LoadAudio`, stereo dual-mono policy,
headroom/clipping, `3-8 kHz` HF air, `1-4 kHz` spectral flatness, and L/R coherence).

Usage:
  "$PY" bench/preflight_audio.py "$H3_INPUT_DIR/pinky.webm" --role ref_audio_2 --start 24.0 --duration 10.125 --length 243 --other-ref-dur 4.75
  "$PY" bench/preflight_audio.py --graph "$H3_OUTPUT_DIR/Video/cover_proofs/pass2_cover.json"
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "workflows") not in sys.path:
    sys.path.insert(0, str(REPO / "workflows"))

import h3_audio_rules as ar  # noqa: E402
import h3_env  # noqa: E402
import h3_rules  # noqa: E402
import reference_order  # noqa: E402

h3_env.load()

_SUBPROCESS_ENV = {
    k: v
    for k, v in os.environ.items()
    if k in ("PATH", "HOME", "TMPDIR", "TEMP", "TMP", "LANG", "LC_ALL", "LD_LIBRARY_PATH")
}


class PreflightIOError(RuntimeError):
    """Unreadable file, missing CLI tool, or non-API workflow format (exit 2)."""


def _find_dirs(kind: str) -> list[Path]:
    dirs: list[Path] = []
    env_keys = ("H3_INPUT_DIR", "H3_COMFY_INPUT") if kind == "input" else ("H3_OUTPUT_DIR", "H3_COMFY_OUTPUT")
    flag = "--input-directory" if kind == "input" else "--output-directory"
    for k in env_keys:
        v = os.environ.get(k)
        if v:
            dirs.append(Path(v).expanduser())
    start = REPO.parent.parent / "start.sh"
    if start.is_file():
        for cand in re.findall(rf"{flag}\s+(\S+)", start.read_text()):
            if cand.startswith(("/", "~", "$")):
                dirs.append(Path(os.path.expandvars(cand)).expanduser())
    dirs.append(REPO.parent.parent / kind)
    seen: set[Path] = set()
    out: list[Path] = []
    for d in dirs:
        try:
            r = d.resolve()
        except OSError:
            r = d
        if r not in seen:
            seen.add(r)
            out.append(d)
    return out


def resolve_media_path(spec: str) -> Path | None:
    """Resolve explicit path or ComfyUI annotated filename (`foo.mp3`, `sub/bar.flac [output]`)."""
    s = str(spec).strip()
    if not s:
        return None
    direct = Path(os.path.expandvars(s)).expanduser()
    if direct.is_file():
        return direct
    if s.endswith(" [output]"):
        rel = s[:-9]
        search = _find_dirs("output")
    elif s.endswith(" [input]"):
        rel = s[:-8]
        search = _find_dirs("input")
    elif s.endswith(" [temp]"):
        rel = s[:-7]
        search = [REPO.parent.parent / "temp"]
    else:
        rel = s
        search = [*_find_dirs("input"), *_find_dirs("output")]
    for d in search:
        cand = d / rel
        if cand.is_file():
            return cand
    return None


def _require_tool(name: str) -> str:
    found = shutil.which(name)
    if not found:
        raise PreflightIOError(f"required tool `{name}` not found on PATH")
    return found


def _probe_audio_stream_pyav(path: Path) -> dict[str, Any]:
    import av

    try:
        with av.open(str(path)) as container:
            if not container.streams.audio:
                raise PreflightIOError(f"no audio stream found in {path}")
            st = container.streams.audio[0]
            sr = int(st.rate or 0)
            ch = int(st.channels or 0)
            dur_s: float | None = None
            if st.duration is not None and st.time_base is not None:
                dur_s = float(st.duration * st.time_base)
            elif container.duration is not None:
                dur_s = float(container.duration) / 1_000_000.0
            codec = str(getattr(st.codec_context, "name", None) or "unknown")
    except PreflightIOError:
        raise
    except Exception as exc:
        raise PreflightIOError(f"PyAV probe failed on {path}: {exc}") from exc
    if sr <= 0 or ch <= 0:
        raise PreflightIOError(f"invalid audio stream metadata in {path}: sr={sr} ch={ch}")
    return {
        "sample_rate": sr,
        "channels": ch,
        "duration_s": dur_s,
        "codec_name": codec,
    }


def probe_audio_stream(path: Path) -> dict[str, Any]:
    """Return `{sample_rate, channels, duration_s, codec_name}` via PyAV (or `ffprobe` fallback)."""
    if not path.is_file():
        raise PreflightIOError(f"audio/video file not found: {path}")
    try:
        import av  # noqa: F401
        return _probe_audio_stream_pyav(path)
    except ImportError:
        pass
    ffprobe = _require_tool("ffprobe")
    try:
        raw = subprocess.check_output(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=sample_rate,channels,duration,codec_name",
                "-show_entries",
                "format=duration",
                "-of",
                "json",
                str(path),
            ],
            stderr=subprocess.PIPE,
            text=True,
            env=_SUBPROCESS_ENV,
        )
    except subprocess.CalledProcessError as exc:
        raise PreflightIOError(f"ffprobe failed on {path}: {exc.stderr.strip()}") from exc
    data = json.loads(raw)
    streams = data.get("streams") or []
    if not streams:
        raise PreflightIOError(f"no audio stream found in {path}")
    st = streams[0]
    sr = int(st.get("sample_rate") or 0)
    ch = int(st.get("channels") or 0)
    dur_raw = st.get("duration") or (data.get("format") or {}).get("duration")
    dur_s = float(dur_raw) if dur_raw not in (None, "N/A", "") else None
    if sr <= 0 or ch <= 0:
        raise PreflightIOError(f"invalid audio stream metadata in {path}: {st}")
    return {
        "sample_rate": sr,
        "channels": ch,
        "duration_s": dur_s,
        "codec_name": str(st.get("codec_name") or "unknown"),
    }


def _comfy_sinc_resample(arr: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Resample `[C, N]` float32 PCM via ComfyUI's bandlimited sinc resampler."""
    if int(src_sr) == int(dst_sr):
        return arr
    import torch

    comfy_root = REPO.parent.parent
    if (comfy_root / "comfy").is_dir() and str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))
    try:
        from comfy.audio import resample as sinc_resample
    except ImportError:
        import torchaudio

        sinc_resample = torchaudio.functional.resample
    t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).unsqueeze(0)
    out = sinc_resample(t, int(src_sr), int(dst_sr))
    return out.squeeze(0).cpu().numpy()


def _pyav_decode_f32_pass(
    path: Path,
    *,
    start_s: float,
    duration_s: float | None,
    sample_rate: int,
    channels: int,
    allow_seek: bool,
) -> tuple[np.ndarray, float]:
    import av

    with av.open(str(path)) as container:
        if not container.streams.audio:
            raise PreflightIOError(f"no audio stream found in {path}")
        st = container.streams.audio[0]
        src_sr = int(st.rate or 0)
        if src_sr <= 0:
            raise PreflightIOError(f"invalid sample_rate in {path}")
        layout = "stereo" if int(channels) == 2 else ("mono" if int(channels) == 1 else st.layout)
        resampler = av.AudioResampler(format="fltp", layout=layout, rate=src_sr)
        if allow_seek and start_s > 0.5 and st.time_base:
            seek_ts = int(max(0.0, start_s - 0.5) / float(st.time_base))
            container.seek(seek_ts, any_frame=False, stream=st)
        chunks: list[np.ndarray] = []
        first_s: float | None = None
        decoded_n = 0
        for pkt in container.demux(st):
            for fr in pkt.decode():
                if first_s is None and fr.pts is not None and st.time_base:
                    first_s = float(fr.pts * st.time_base)
                for rf in resampler.resample(fr):
                    a = rf.to_ndarray()
                    if a.shape[1]:
                        chunks.append(a.astype(np.float32, copy=False))
                        decoded_n += int(a.shape[1])
            if duration_s is not None and first_s is not None:
                if first_s + decoded_n / float(src_sr) >= start_s + duration_s + 0.05:
                    break
        for rf in resampler.resample(None):
            a = rf.to_ndarray()
            if a.shape[1]:
                chunks.append(a.astype(np.float32, copy=False))
                decoded_n += int(a.shape[1])
    if not chunks:
        raise PreflightIOError(f"decoded 0 audio bytes from {path} (start={start_s}, dur={duration_s})")
    base_s = first_s if first_s is not None else 0.0
    if allow_seek and base_s > start_s + 1e-3:
        return np.empty((0, 0), dtype=np.float32), base_s
    full = np.concatenate(chunks, axis=1)
    i0 = max(0, int(round((start_s - base_s) * src_sr)))
    if i0 >= full.shape[1]:
        raise PreflightIOError(f"decoded 0 audio bytes from {path} (start={start_s}, dur={duration_s})")
    if duration_s is not None and duration_s > 0.0:
        i1 = i0 + int(round(duration_s * src_sr))
        sliced = full[:, i0:i1]
    else:
        sliced = full[:, i0:]
    if sliced.shape[1] == 0:
        raise PreflightIOError(f"decoded 0 audio bytes from {path} (start={start_s}, dur={duration_s})")
    if sliced.shape[0] == 1 and int(channels) == 2:
        sliced = np.repeat(sliced, 2, axis=0)
    elif sliced.shape[0] > int(channels):
        sliced = sliced[: int(channels)]
    if int(sample_rate) != src_sr:
        sliced = _comfy_sinc_resample(sliced, src_sr, int(sample_rate))
    return np.ascontiguousarray(sliced, dtype=np.float32), base_s


def _pyav_decode_f32(
    path: Path,
    *,
    start_s: float,
    duration_s: float | None,
    sample_rate: int,
    channels: int,
) -> np.ndarray:
    arr, base_s = _pyav_decode_f32_pass(
        path,
        start_s=start_s,
        duration_s=duration_s,
        sample_rate=sample_rate,
        channels=channels,
        allow_seek=True,
    )
    if arr.size == 0 and base_s > start_s + 1e-3:
        arr, _ = _pyav_decode_f32_pass(
            path,
            start_s=start_s,
            duration_s=duration_s,
            sample_rate=sample_rate,
            channels=channels,
            allow_seek=False,
        )
    if arr.size == 0:
        raise PreflightIOError(f"decoded 0 audio bytes from {path} (start={start_s}, dur={duration_s})")
    return arr


def _decode_f32(
    path: Path,
    *,
    start_s: float,
    duration_s: float | None,
    sample_rate: int,
    channels: int,
) -> np.ndarray:
    try:
        import av  # noqa: F401
        import torch  # noqa: F401
        return _pyav_decode_f32(
            path,
            start_s=start_s,
            duration_s=duration_s,
            sample_rate=sample_rate,
            channels=channels,
        )
    except ImportError:
        return _ffmpeg_decode_f32(
            path,
            start_s=start_s,
            duration_s=duration_s,
            sample_rate=sample_rate,
            channels=channels,
        )


def _ffmpeg_decode_f32(
    path: Path,
    *,
    start_s: float,
    duration_s: float | None,
    sample_rate: int,
    channels: int,
) -> np.ndarray:
    ffmpeg = _require_tool("ffmpeg")
    cmd = [ffmpeg, "-v", "error"]
    if start_s > 0.0:
        cmd += ["-ss", f"{start_s:.6f}"]
    cmd += ["-i", str(path), "-vn", "-sn", "-dn"]
    if duration_s is not None and duration_s > 0.0:
        cmd += ["-t", f"{duration_s:.6f}"]
    cmd += ["-ar", str(int(sample_rate)), "-ac", str(int(channels)), "-f", "f32le", "-"]
    try:
        raw = subprocess.check_output(cmd, stderr=subprocess.PIPE, env=_SUBPROCESS_ENV)
    except subprocess.CalledProcessError as exc:
        raise PreflightIOError(f"ffmpeg decode failed on {path}: {exc.stderr.decode(errors='replace').strip()}") from exc
    if len(raw) == 0:
        raise PreflightIOError(f"decoded 0 audio bytes from {path} (start={start_s}, dur={duration_s})")
    arr = np.frombuffer(raw, dtype=np.float32)
    rem = len(arr) % int(channels)
    if rem:
        arr = arr[:-rem]
    return arr.reshape(-1, int(channels)).T.copy()  # [C, N]


def inspect_slice(
    path: Path,
    *,
    role: str,
    start_s: float = 0.0,
    duration_s: float | None = None,
    volume_db: float = 0.0,
) -> tuple[dict[str, Any], ar.AudioMetrics]:
    """Probe and analyze one file/slice at native PCM and 32 kHz stereo float32."""
    probe = probe_audio_stream(path)
    sr = int(probe["sample_rate"])
    ch = int(probe["channels"])
    gain = 10.0 ** (float(volume_db) / 20.0) if volume_db else 1.0

    native_arr = _decode_f32(path, start_s=start_s, duration_s=duration_s, sample_rate=sr, channels=ch)
    if gain != 1.0:
        native_arr = native_arr * gain
    native_peak = float(np.max(np.abs(native_arr)))
    native_clipped = int(np.sum(np.abs(native_arr) >= ar.DIGITAL_CLIP_THRESHOLD))
    native_dc = float(np.mean(native_arr))

    stereo_32k = _decode_f32(
        path,
        start_s=start_s,
        duration_s=duration_s,
        sample_rate=ar.AUDIO_SAMPLE_RATE,
        channels=ar.AUDIO_CHANNELS,
    )
    if gain != 1.0:
        stereo_32k = stereo_32k * gain

    metrics = ar.analyze_pcm_32k(
        stereo_32k,
        role=role,
        start_s=start_s,
        source_sr=sr,
        source_ch=ch,
        source_dur_s=probe["duration_s"],
        native_peak=native_peak,
        native_clipped=native_clipped,
        native_dc=native_dc,
    )
    return probe, metrics


# ---------------------------------------------------------------------------
# ComfyUI API Graph Audio Walker
# ---------------------------------------------------------------------------

def _as_link(val: Any) -> tuple[str, int] | None:
    if isinstance(val, list) and len(val) == 2 and not isinstance(val[1], bool) and isinstance(val[1], int):
        return str(val[0]), int(val[1])
    return None


_FREEZE_SPAN_RE = re.compile(
    r"^\s*([+-]?\d+(?:\.\d+)?)\s*s?\s*-\s*([+-]?\d+(?:\.\d+)?)\s*s?\s*$"
)


def _parse_freeze_spans(spec: str | None, audio_t: int | None) -> list[tuple[int, int]]:
    """Parse clip-relative `<start>-<end>` seconds spans onto 40 Hz audio latent steps."""
    if spec is None or not str(spec).strip():
        return []
    raw_lines = [line.split("#", 1)[0] for line in str(spec).splitlines()]
    entries = [tok.strip() for line in raw_lines for tok in line.split(",") if tok.strip()]
    if not entries:
        return []
    fps = int(ar.AUDIO_LATENT_FPS)
    parsed: list[tuple[int, int]] = []
    for entry in entries:
        m = _FREEZE_SPAN_RE.match(entry)
        if m is None:
            raise ValueError(
                f"malformed freeze_spans entry {entry!r}; expected '<start>-<end>' in seconds "
                "(e.g. '0.0-2.0, 4.0-4.5')"
            )
        start_s = float(m.group(1))
        end_s = float(m.group(2))
        if start_s < 0.0 or end_s < 0.0 or start_s >= end_s:
            raise ValueError(
                f"invalid freeze_spans range {entry!r}; start and end must be >= 0 with start < end"
            )
        s = int(round(start_s * fps))
        e = int(round(end_s * fps))
        if s >= e:
            raise ValueError(
                f"freeze_spans entry {entry!r} collapses to empty span on {fps} Hz grid"
            )
        if audio_t is not None and e > int(audio_t):
            max_s = float(audio_t) / float(fps)
            raise ValueError(
                f"freeze_spans entry {entry!r} exceeds clip length ({max_s:.3f}s / {int(audio_t)} steps)"
            )
        parsed.append((s, e))
    parsed.sort()
    merged: list[tuple[int, int]] = []
    for s, e in parsed:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def _audio_link_traces_to(graph: dict[str, Any], link: Any, target_nid: str, target_slot: int) -> bool:
    """True if `link` directly or through audio passthroughs resolves to `[target_nid, target_slot]`."""
    cur = _as_link(link)
    seen: set[tuple[str, int]] = set()
    want = (str(target_nid), int(target_slot))
    while cur is not None and cur not in seen:
        if cur == want:
            return True
        seen.add(cur)
        nid, _slot = cur
        node = graph.get(nid)
        if not isinstance(node, dict):
            return False
        ins = node.get("inputs") or {}
        nxt = _as_link(ins.get("audio"))
        if nxt is None:
            return False
        cur = nxt
    return False


def _trace_audio_chain(graph: dict[str, Any], link: Any) -> dict[str, Any]:
    """Trace backward through TrimAudioDuration, AudioAdjustVolume, LoadAudio, and VHS loaders."""
    cur = _as_link(link)
    seen: set[tuple[str, int]] = set()
    start_s = 0.0
    duration_s: float | None = None
    has_trim = False
    volume_db = 0.0
    source_node: dict[str, Any] | None = None
    source_name: str | None = None
    source_class: str | None = None
    unresolved_node: str | None = None

    while cur is not None and cur not in seen:
        seen.add(cur)
        nid, _slot = cur
        node = graph.get(nid)
        if not isinstance(node, dict):
            break
        cls = str(node.get("class_type") or "")
        ins = node.get("inputs") or {}

        if cls == "TrimAudioDuration":
            has_trim = True
            si = float(ins.get("start_index", 0.0) or 0.0)
            dur = ins.get("duration")
            if duration_s is None and isinstance(dur, (int, float)) and not isinstance(dur, bool):
                duration_s = float(dur)
            start_s += si
            cur = _as_link(ins.get("audio"))
            continue

        if cls == "AudioAdjustVolume":
            vol = ins.get("volume", 0)
            if isinstance(vol, (int, float)) and not isinstance(vol, bool):
                volume_db += float(vol)
            cur = _as_link(ins.get("audio"))
            continue

        if cls in ("AudioEqualizer3Band", "SplitAudioChannels"):
            cur = _as_link(ins.get("audio"))
            continue

        if cls in ("LoadAudio", "VHS_LoadAudio", "VHS_LoadAudioUpload"):
            source_node = node
            source_class = cls
            source_name = str(ins.get("audio") or ins.get("audio_file") or "")
            break

        if cls in ("VHS_LoadVideo", "VHS_LoadVideoPath", "VHS_LoadVideoFFmpeg", "VHS_LoadVideoFFmpegPath"):
            source_node = node
            source_class = cls
            source_name = str(ins.get("video") or "")
            skip_f = float(ins.get("skip_first_frames", 0) or 0.0)
            fps = float(ins.get("force_rate", 0) or 0.0) or float(ar.VIDEO_FPS)
            st = float(ins.get("start_time", 0.0) or 0.0)
            start_s += st + (skip_f / fps if skip_f > 0 else 0.0)
            break

        unresolved_node = f"{cls}#{nid}"
        break

    return {
        "source_node": source_node,
        "source_class": source_class,
        "source_name": source_name,
        "start_s": start_s,
        "trim_duration_s": duration_s,
        "has_trim": has_trim,
        "volume_db": volume_db,
        "unresolved_node": unresolved_node,
    }


def _find_target_length(graph: dict[str, Any]) -> int | None:
    priority = (
        "MiniMaxH3AudioFreezeSong",
        "MiniMaxH3PromptOnReferences",
        "MiniMaxH3EncodeReferences",
        "MiniMaxH3ReferenceConditioning",
        "MiniMaxH3ReferenceToVideo",
        "MiniMaxH3Conditioning",
        "EmptyMiniMaxH3LatentAV",
        "MiniMaxH3Resolution",
    )
    for cls_want in priority:
        for _nid, node in sorted(graph.items()):
            if not isinstance(node, dict) or node.get("class_type") != cls_want:
                continue
            val = (node.get("inputs") or {}).get("length")
            if isinstance(val, (int, float)) and not isinstance(val, bool) and int(val) > 0:
                return int(val)
    return None


def _record_row(
    rows: list[dict[str, Any]],
    findings: list[ar.AudioFinding],
    *,
    role: str,
    source_spec: str,
    start_s: float,
    duration_s: float | None,
    length: int | None,
    volume_db: float,
    channel_mode: str,
    other_ref_durs: list[float],
    require_dual_clock: bool,
    require_five_clock: bool,
    resample_margin_applied: bool,
    explicit_duration: bool = True,
    cap_to_target_duration: bool = True,
) -> None:
    path = resolve_media_path(source_spec)
    if path is None:
        findings.append(ar.AudioFinding("FAIL", "source_missing", f"{role}: cannot resolve media path {source_spec!r}"))
        rows.append({
            "role": role,
            "source": source_spec,
            "slice": f"{start_s:.3f}s+{duration_s:.3f}s" if duration_s else f"{start_s:.3f}s..EOF",
            "sr_ch": "?/?",
            "rms_dbfs": None,
            "peak_dbfs": None,
            "crest_db": None,
            "flatness_1k_4k": None,
            "air_3k_8k_db": None,
            "lr_mid": None,
            "lr_high": None,
            "clipped": None,
            "verdict": "FAIL",
        })
        return

    probe, metrics = inspect_slice(path, role=role, start_s=start_s, duration_s=duration_s, volume_db=volume_db)
    local_findings: list[ar.AudioFinding] = []
    local_findings.append(ar.validate_role_channels(metrics.source_channels, role, mode=channel_mode))  # type: ignore[arg-type]

    # Check whether resample margin was needed (only on trimmed refs where source != 32 kHz)
    margin_ok = True
    if channel_mode in ("typed", "native") and duration_s is not None and metrics.source_sample_rate != ar.AUDIO_SAMPLE_RATE:
        if not resample_margin_applied:
            margin_ok = False

    # Check timing & budget against effective target duration (subtracting +0.05 margin if included in trim)
    effective_dur = duration_s
    if resample_margin_applied and duration_s is not None and length is not None:
        want_dur = length / float(ar.VIDEO_FPS)
        if abs(duration_s - (want_dur + ar.RESAMPLE_MARGIN_SECONDS)) <= 1e-3:
            effective_dur = want_dur

    local_findings.extend(
        ar.audit_timing(
            role=role,
            length=length,
            start_s=start_s,
            duration_s=effective_dur,
            source_duration_s=metrics.source_duration_s,
            other_ref_durations_s=other_ref_durs,
            require_dual_clock=require_dual_clock,
            require_five_clock=require_five_clock,
            resample_margin_ok=margin_ok,
            explicit_duration=explicit_duration,
            cap_to_target_duration=cap_to_target_duration,
        )
    )
    local_findings.extend(ar.evaluate_health(metrics))
    if volume_db:
        local_findings.append(ar.AudioFinding(
            "INFO",
            "volume_gain_applied",
            f"{role}: graph applies AudioAdjustVolume({volume_db:+.0f} dB) before evaluation",
        ))

    findings.extend(local_findings)
    verdict = "PASS"
    for rank, lvl in ((3, "FAIL"), (2, "WARN")):
        if any(f.level == lvl for f in local_findings):
            verdict = lvl
            break
    rows.append({
        "role": role,
        "source": path.name + (f" ({volume_db:+.0f}dB)" if volume_db else ""),
        "slice": f"{start_s:.3f}+{metrics.duration_s:.3f}s",
        "sr_ch": f"{metrics.source_sample_rate // 1000 if metrics.source_sample_rate % 1000 == 0 else metrics.source_sample_rate / 1000:.1f}k/{metrics.source_channels}ch",
        "rms_dbfs": round(metrics.rms_dbfs, 2),
        "peak_dbfs": round(metrics.peak_dbfs, 2),
        "crest_db": round(metrics.crest_db, 2),
        "flatness_1k_4k": round(metrics.flatness_1k_4k, 3),
        "air_3k_8k_db": round(metrics.psd_bands_db.get("3k_8khz", 0.0), 2),
        "lr_mid": round(metrics.lr_mid, 3),
        "lr_high": round(metrics.lr_high, 3),
        "clipped": metrics.clipped_samples,
        "codec": probe["codec_name"],
        "verdict": verdict,
        "metrics": asdict(metrics),
    })


def audit_graph(graph_path: Path) -> dict[str, Any]:
    """Walk all H3 audio nodes in a ComfyUI API graph JSON file and return rows + findings."""
    try:
        raw = json.loads(graph_path.read_text())
    except Exception as exc:
        raise PreflightIOError(f"cannot read JSON {graph_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise PreflightIOError(f"{graph_path} is not a JSON object")
    if "nodes" in raw and isinstance(raw["nodes"], list):
        raise PreflightIOError(f"{graph_path} is a ComfyUI UI workflow ('nodes' list); export API format instead")
    return audit_graph_dict(raw, target_label=str(graph_path))


def audit_graph_dict(raw: dict[str, Any], *, target_label: str = "<graph>") -> dict[str, Any]:
    """Walk all H3 audio nodes in an in-memory ComfyUI API graph dict and return rows + findings."""
    if not isinstance(raw, dict):
        raise PreflightIOError(f"{target_label} is not a JSON object")
    if "nodes" in raw and isinstance(raw["nodes"], list):
        raise PreflightIOError(f"{target_label} is a ComfyUI UI workflow ('nodes' list); export API format instead")

    length = _find_target_length(raw)
    findings: list[ar.AudioFinding] = []
    rows: list[dict[str, Any]] = []

    # Check router topology
    router_nodes = [
        (nid, n) for nid, n in sorted(raw.items())
        if isinstance(n, dict) and n.get("class_type") == "MiniMaxH3AudioRefRouter"
    ]
    has_ref_router_a2 = any(
        (n.get("inputs") or {}).get("melody_source") == "ref_audio_2" for _, n in router_nodes
    )
    for nid, rnode in router_nodes:
        rins = rnode.get("inputs") or {}
        cl = float(rins.get("melody_clean_level", 1.0) or 1.0)
        if abs(cl - 1.0) > 1e-6:
            findings.append(ar.AudioFinding(
                "WARN",
                "router_melody_softening",
                f"MiniMaxH3AudioRefRouter#{nid}: melody_clean_level={cl:.2f} injects Gaussian noise at mismatched AdaLN seg_t=1.0",
            ))

    # Check decode nodes (MiniMaxH3DecodeAudio vs VAEDecodeAudio)
    has_h3_decode = any(
        isinstance(n, dict) and n.get("class_type") == "MiniMaxH3DecodeAudio" for n in raw.values()
    )
    has_core_decode = any(
        isinstance(n, dict) and n.get("class_type") == "VAEDecodeAudio" for n in raw.values()
    )
    if has_core_decode and not has_h3_decode:
        findings.append(ar.AudioFinding(
            "WARN",
            "core_vae_decode_crush",
            f"graph uses core VAEDecodeAudio (applies std*5.0 crush when std > {ar.CORE_DECODE_STD_CRUSH_THRESHOLD:.2f}); prefer MiniMaxH3DecodeAudio",
        ))
    elif has_h3_decode:
        findings.append(ar.AudioFinding("PASS", "unity_decode_node", "graph decodes via unity-gain MiniMaxH3DecodeAudio"))

    # Check FreezeAudio nodes
    freeze_sources: set[str] = set()
    for nid, node in sorted(raw.items()):
        if not isinstance(node, dict):
            continue
        cls = node.get("class_type")
        if cls in ("MiniMaxH3FreezeAudio", "MiniMaxH3FreezeAudioWindow", "MiniMaxH3AudioFreezeSong", "MiniMaxH3FreezeAudioChannel"):
            ins = node.get("inputs") or {}
            trace = _trace_audio_chain(raw, ins.get("audio"))
            freeze_start_s = float(ins.get("start_seconds", 0.0) or 0.0)
            st_s = freeze_start_s + float(trace["start_s"])
            n_len = int(ins.get("length")) if isinstance(ins.get("length"), int) else length
            dur = (n_len / float(ar.VIDEO_FPS)) if (n_len and not h3_rules.is_single_frame(n_len)) else None
            has_prev = ins.get("previous") is not None
            if cls == "MiniMaxH3AudioFreezeSong" and n_len is not None and n_len not in ar.CHAIN_FRAMES:
                findings.append(ar.AudioFinding(
                    "FAIL",
                    "off_chain_frames",
                    f"{cls}#{nid}: length={n_len} must be in CHAIN_FRAMES {ar.CHAIN_FRAMES}",
                ))
            ctx = ins.get("context_frames")
            if isinstance(ctx, int) and not ar.is_dual_clock(ctx):
                findings.append(ar.AudioFinding(
                    "FAIL",
                    "off_dual_clock_context",
                    f"{cls}#{nid}: context_frames={ctx} must be on 39+51m dual clock {ar.DUAL_CLOCK_FRAMES}",
                ))

            parsed_spans: list[tuple[int, int]] = []
            max_frozen_end_s: float | None = None
            if cls == "MiniMaxH3FreezeAudio":
                raw_spans = ins.get("freeze_spans")
                audio_t_freeze: int | None = None
                if n_len and not h3_rules.is_single_frame(n_len):
                    snapped_len = h3_rules.snap_length(n_len)
                    audio_t_freeze = int(round(snapped_len * ar.AUDIO_LATENT_FPS / float(ar.VIDEO_FPS)))
                if isinstance(raw_spans, list):
                    findings.append(ar.AudioFinding(
                        "WARN",
                        "freeze_spans_linked",
                        f"{cls}#{nid}: freeze_spans is linked ({raw_spans!r}) and cannot be validated statically",
                    ))
                elif isinstance(raw_spans, str) and raw_spans.strip():
                    try:
                        parsed_spans = _parse_freeze_spans(raw_spans, audio_t_freeze)
                    except ValueError as exc:
                        findings.append(ar.AudioFinding(
                            "FAIL",
                            "invalid_freeze_spans",
                            f"{cls}#{nid}: {exc}",
                        ))
                    if parsed_spans:
                        frozen_steps = sum(e - s for s, e in parsed_spans)
                        max_frozen_end_s = max(e for _, e in parsed_spans) / float(ar.AUDIO_LATENT_FPS)
                        span_desc = ", ".join(
                            f"{s / ar.AUDIO_LATENT_FPS:.3f}-{e / ar.AUDIO_LATENT_FPS:.3f}s"
                            for s, e in parsed_spans
                        )
                        is_partial = (audio_t_freeze is None) or (frozen_steps < audio_t_freeze)
                        raw_am = ins.get("audio_mask", 0.0)
                        if (
                            isinstance(raw_am, (int, float))
                            and not isinstance(raw_am, bool)
                            and float(raw_am) >= 0.999
                        ):
                            findings.append(ar.AudioFinding(
                                "WARN",
                                "freeze_spans_mask_noop",
                                f"{cls}#{nid}: audio_mask={float(raw_am):g} >= 0.999 is dropped by core, "
                                f"making freeze_spans [{span_desc}] a no-op",
                            ))
                        if is_partial:
                            step_detail = (
                                f"{frozen_steps}/{audio_t_freeze} steps frozen, "
                                f"{audio_t_freeze - frozen_steps} open"
                                if audio_t_freeze is not None
                                else f"{frozen_steps} steps frozen"
                            )
                            findings.append(ar.AudioFinding(
                                "INFO",
                                "freeze_spans_partial",
                                f"{cls}#{nid}: partial freeze_spans [{span_desc}] ({step_detail})",
                            ))
                            for mid, mnode in sorted(raw.items()):
                                if not isinstance(mnode, dict):
                                    continue
                                mcls = mnode.get("class_type")
                                if mcls not in ("VHS_VideoCombine", "CreateVideo"):
                                    continue
                                mins = mnode.get("inputs") or {}
                                if _audio_link_traces_to(raw, mins.get("audio"), str(nid), 1):
                                    findings.append(ar.AudioFinding(
                                        "FAIL",
                                        "partial_freeze_muxes_clip_audio",
                                        f"{cls}#{nid}: partial freeze_spans [{span_desc}] still wires "
                                        f"{mcls}#{mid}.audio to clip_audio ([{nid}, 1]), silently discarding "
                                        f"H3-generated audio in open regions; decode via MiniMaxH3DecodeAudio instead",
                                    ))
                        if trace["trim_duration_s"] is not None:
                            avail_trimmed = max(0.0, float(trace["trim_duration_s"]) - freeze_start_s)
                            if max_frozen_end_s > avail_trimmed + 1e-3:
                                findings.append(ar.AudioFinding(
                                    "WARN",
                                    "slice_past_eof",
                                    f"{cls}#{nid}: freeze_spans reaches {max_frozen_end_s:.3f}s "
                                    f"but upstream TrimAudioDuration only provides {avail_trimmed:.3f}s "
                                    f"after start_seconds={freeze_start_s:.3f}s",
                                ))

            if trace["source_name"]:
                freeze_sources.add(trace["source_name"])
                eff_vol_db = float(trace["volume_db"])
                if cls == "MiniMaxH3FreezeAudioChannel":
                    raw_gdb = ins.get("gain_db", -10.0)
                    if isinstance(raw_gdb, (int, float)):
                        eff_vol_db += float(raw_gdb)
                if max_frozen_end_s is not None:
                    # Partial/span freeze only requires the source track to cover the frozen spans;
                    # trailing open steps past EOF are generated fresh by H3 and must not trigger
                    # a false `slice_past_eof` warning.
                    eval_dur = (
                        min(float(trace["trim_duration_s"]), max_frozen_end_s)
                        if trace["trim_duration_s"] is not None
                        else max_frozen_end_s
                    )
                else:
                    eval_dur = trace["trim_duration_s"] or dur
                _record_row(
                    rows,
                    findings,
                    role="freeze_audio",
                    source_spec=trace["source_name"],
                    start_s=st_s,
                    duration_s=eval_dur,
                    length=n_len,
                    volume_db=eff_vol_db,
                    channel_mode="freeze_audio",
                    other_ref_durs=[],
                    require_dual_clock=True,
                    require_five_clock=has_prev,
                    resample_margin_applied=True,  # AudioFreeze resamples full/long waveform directly
                )
            elif trace["unresolved_node"]:
                findings.append(ar.AudioFinding("WARN", "unresolved_source", f"{cls}#{nid}: upstream {trace['unresolved_node']} could not be traced to LoadAudio"))

    # Check Ref2VA typed chains & native sockets
    ref_nodes = [
        (nid, n) for nid, n in sorted(raw.items())
        if isinstance(n, dict) and n.get("class_type") in (
            "MiniMaxH3EncodeReferences",
            "MiniMaxH3ReferenceConditioning",
            "MiniMaxH3ReferenceToVideo",
        )
    ]
    for nid, node in ref_nodes:
        ins = node.get("inputs") or {}
        if "references" in ins:
            link = _as_link(ins.get("references"))
            if not link:
                continue
            entries = reference_order.resolve_chain_entries(raw, link[0])
            aud_items: list[tuple[str, str, dict[str, Any]]] = []
            aud_idx = 0
            for eid, enode, kind in entries:
                eins = enode.get("inputs") or {}
                if kind == "video" and eins.get("soundtrack") is not None:
                    aud_idx += 1
                    aud_items.append((f"ref_audio_{aud_idx}", f"video_soundtrack#{eid}", eins["soundtrack"]))
                elif kind == "audio":
                    aud_idx += 1
                    aud_items.append((f"ref_audio_{aud_idx}", f"append_audio#{eid}", eins.get("audio")))
            traces = [(role, tag, _trace_audio_chain(raw, alink)) for role, tag, alink in aud_items]
            eff_durs: list[float] = []
            want_target = (length / float(ar.VIDEO_FPS)) if (length and not h3_rules.is_single_frame(length)) else None
            for _role, _tag, tr in traces:
                td = tr["trim_duration_s"]
                if td is not None:
                    if want_target is not None and abs(td - (want_target + ar.RESAMPLE_MARGIN_SECONDS)) <= 1e-3:
                        eff_durs.append(want_target)
                    else:
                        eff_durs.append(td)
                elif want_target is not None:
                    eff_durs.append(want_target)
            for idx, (role, tag, tr) in enumerate(traces):
                others = [d for j, d in enumerate(eff_durs) if j != idx]
                d_val = tr["trim_duration_s"] or want_target
                same_as_freeze = bool(tr["source_name"] and tr["source_name"] in freeze_sources)
                margin_ok = True
                if tr["has_trim"] and d_val is not None and want_target is not None:
                    if abs(d_val - want_target) <= 1e-3 and tr["source_name"] not in freeze_sources:
                        # Check later if source != 32k inside _record_row
                        margin_ok = False
                if tr["has_trim"] and want_target is not None and abs(tr["trim_duration_s"] - (want_target + ar.RESAMPLE_MARGIN_SECONDS)) <= 1e-3:
                    margin_ok = True
                elif tr["has_trim"] and tr["trim_duration_s"] is not None and d_val is not None and not margin_ok:
                    margin_ok = False
                if tr["source_name"]:
                    _record_row(
                        rows,
                        findings,
                        role=role,
                        source_spec=tr["source_name"],
                        start_s=tr["start_s"],
                        duration_s=tr["trim_duration_s"] or want_target,
                        length=length,
                        volume_db=tr["volume_db"],
                        channel_mode="typed",
                        other_ref_durs=others,
                        require_dual_clock=bool(freeze_sources or len(traces) >= 2),
                        require_five_clock=bool(same_as_freeze or has_ref_router_a2 or role == "ref_audio_2"),
                        resample_margin_applied=margin_ok or not tr["has_trim"],
                        explicit_duration=bool(tr["has_trim"]),
                        cap_to_target_duration=True,
                    )
                else:
                    findings.append(ar.AudioFinding("WARN", "unresolved_source", f"{role} ({tag}): could not trace audio source"))
        else:
            # Native sockets
            want_target = (length / float(ar.VIDEO_FPS)) if (length and not h3_rules.is_single_frame(length)) else None
            native_links = [
                (k, v) for k, v in sorted(ins.items())
                if (k.startswith("ref_audios.") or k.startswith("ref_video_audios.")) and v is not None
            ]
            for idx, (k, v) in enumerate(native_links, start=1):
                tr = _trace_audio_chain(raw, v)
                role = f"ref_audio_{idx}"
                if not tr["has_trim"]:
                    findings.append(ar.AudioFinding(
                        "WARN",
                        "untrimmed_native_ref",
                        f"{cls_name_label(node, nid)} {k}: untrimmed on native socket (wire TrimAudioDuration)",
                    ))
                if tr["source_name"]:
                    others = [want_target] * max(0, len(native_links) - 1) if want_target else []
                    _record_row(
                        rows,
                        findings,
                        role=role,
                        source_spec=tr["source_name"],
                        start_s=tr["start_s"],
                        duration_s=tr["trim_duration_s"] or want_target,
                        length=length,
                        volume_db=tr["volume_db"],
                        channel_mode="native",
                        other_ref_durs=others,
                        require_dual_clock=bool(freeze_sources),
                        require_five_clock=False,
                        resample_margin_applied=True,
                        explicit_duration=bool(tr["has_trim"]),
                        cap_to_target_duration=(node.get("class_type") != "MiniMaxH3ReferenceToVideo"),
                    )

    # Check GuideLatent audio & SoundCues
    for nid, node in sorted(raw.items()):
        if not isinstance(node, dict):
            continue
        cls = node.get("class_type")
        ins = node.get("inputs") or {}
        if cls == "MiniMaxH3GuideLatent" and ins.get("audio") is not None:
            tr = _trace_audio_chain(raw, ins.get("audio"))
            if tr["source_name"]:
                _record_row(
                    rows,
                    findings,
                    role="guide_audio",
                    source_spec=tr["source_name"],
                    start_s=tr["start_s"],
                    duration_s=tr["trim_duration_s"],
                    length=length,
                    volume_db=tr["volume_db"],
                    channel_mode="guide",
                    other_ref_durs=[],
                    require_dual_clock=False,
                    require_five_clock=False,
                    resample_margin_applied=True,
                )
        elif cls == "MiniMaxH3SoundCues":
            snap = bool(ins.get("snap_to_3f", True))
            if not snap:
                findings.append(ar.AudioFinding(
                    "WARN",
                    "sound_cues_unsnapped",
                    f"MiniMaxH3SoundCues#{nid}: snap_to_3f=False risks fractional FRAME_RESCALE (5/3) audio RoPE jitter",
                ))
            else:
                findings.append(ar.AudioFinding(
                    "PASS",
                    "sound_cues_snapped",
                    f"MiniMaxH3SoundCues#{nid}: snap_to_3f=True ({ar.SOUND_CUE_FRAME_STEP}f = 125 ms grid)",
                ))

    return {
        "target": target_label,
        "kind": "graph",
        "length": length,
        "dual_clock_ok": ar.is_dual_clock(length) if (length and length > 1) else None,
        "rows": [{k: v for k, v in r.items() if k != "metrics"} | {"metrics": r["metrics"]} if "metrics" in r else r for r in rows],
        "findings": [asdict(f) for f in findings],
    }


def cls_name_label(node: dict[str, Any], nid: str) -> str:
    return f"{node.get('class_type', '?')}#{nid}"


def audit_raw_target(
    file_spec: str,
    *,
    role: str,
    start_s: float,
    duration_s: float | None,
    length: int | None,
    other_ref_durs: list[float],
    volume_db: float,
) -> dict[str, Any]:
    path = resolve_media_path(file_spec)
    if path is None:
        raise PreflightIOError(f"cannot resolve media file: {file_spec!r}")
    rows: list[dict[str, Any]] = []
    findings: list[ar.AudioFinding] = []
    ch_mode = "freeze_audio" if role == "freeze_audio" else ("output" if role == "output" else "typed")
    _record_row(
        rows,
        findings,
        role=role,
        source_spec=str(path),
        start_s=start_s,
        duration_s=duration_s,
        length=length,
        volume_db=volume_db,
        channel_mode=ch_mode,
        other_ref_durs=other_ref_durs,
        require_dual_clock=(role in ("freeze_audio", "ref_audio_2", "output")),
        require_five_clock=role.startswith("ref_audio_"),
        resample_margin_applied=True,
    )
    return {
        "target": str(path),
        "kind": "raw",
        "length": length,
        "dual_clock_ok": ar.is_dual_clock(length) if (length and length > 1) else None,
        "rows": rows,
        "findings": [asdict(f) for f in findings],
    }


def format_report(reports: list[dict[str, Any]]) -> str:
    b = ar.DEFAULT_HEALTH_BANDS
    lines: list[str] = []
    for rep in reports:
        length = rep.get("length")
        dc = rep.get("dual_clock_ok")
        grid_tag = ""
        if length is not None:
            grid_tag = f" | length={length}f ({length / ar.VIDEO_FPS:.3f}s)"
            if dc is True:
                grid_tag += f" [39+51m OK: {(length * ar.AUDIO_LATENT_FPS) // ar.VIDEO_FPS} audio toks]"
            elif dc is False:
                grid_tag += f" [OFF 39+51m!]"
        lines.append(f"=== Audio Preflight: {rep['target']}{grid_tag} ===")
        lines.append(
            f"Expected healthy targets: SR={ar.AUDIO_SAMPLE_RATE}Hz dual-mono | "
            f"RMS {b.target_rms_min_dbfs:.0f}..{b.target_rms_max_dbfs:.0f} dBFS | "
            f"Peak <= 0.0 dBFS | Crest >= {b.brickwall_crest_db:.0f} dB | "
            f"1-4k flat >= {b.low_flatness_1k_4k:.2f} | 3-8k air >= {b.dark_air_3k_8k_db:.0f} dB"
        )
        rows = rep.get("rows") or []
        if rows:
            lines.append(
                f"{'ROLE':12} {'SOURCE':28} {'SLICE':15} {'SR/CH':10} "
                f"{'RMS':>7} {'PEAK':>7} {'CREST':>6} {'FLAT1-4':>7} {'3-8k':>7} {'LRm/LRh':>11} {'CLIP':>5} {'VERDICT':>7}"
            )
            for r in rows:
                rms_s = f"{r['rms_dbfs']:6.1f}" if r["rms_dbfs"] is not None else "    n/a"
                pk_s = f"{r['peak_dbfs']:+6.1f}" if r["peak_dbfs"] is not None else "    n/a"
                cr_s = f"{r['crest_db']:5.1f}" if r["crest_db"] is not None else "   n/a"
                fl_s = f"{r['flatness_1k_4k']:6.3f}" if r["flatness_1k_4k"] is not None else "    n/a"
                air_s = f"{r['air_3k_8k_db']:6.1f}" if r["air_3k_8k_db"] is not None else "    n/a"
                lr_s = f"{r['lr_mid']:+.2f}/{r['lr_high']:+.2f}" if r["lr_mid"] is not None else "   n/a     "
                clp_s = f"{r['clipped']:5d}" if r["clipped"] is not None else "  n/a"
                lines.append(
                    f"{r['role']:12} {str(r['source'])[:28]:28} {r['slice'][:15]:15} {r['sr_ch']:10} "
                    f"{rms_s:>7} {pk_s:>7} {cr_s:>6} {fl_s:>7} {air_s:>7} {lr_s:>11} {clp_s:>5} {r['verdict']:>7}"
                )
        for f in rep.get("findings") or []:
            lines.append(f"  [{f['level']:4}] {f['code']}: {f['message']}")
    return "\n".join(lines)


def _exit_code(reports: list[dict[str, Any]], *, strict: bool, fail_on_error: bool = False) -> int:
    if not strict and not fail_on_error:
        return 0
    has_fail = any(f["level"] == "FAIL" for r in reports for f in r.get("findings") or [])
    if has_fail:
        return 1
    if strict and any(f["level"] == "WARN" for r in reports for f in r.get("findings") or []):
        return 1
    return 0


def run_preflight(argv: list[str] | None = None) -> tuple[int, list[dict[str, Any]], str]:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("targets", nargs="*", help="Audio/video files (or API .json graphs) to inspect")
    ap.add_argument("--graph", action="append", default=[], help="ComfyUI API graph JSON path (repeatable)")
    ap.add_argument(
        "--role",
        choices=("ref_audio_1", "ref_audio_2", "ref_audio_3", "freeze_audio", "output"),
        default="ref_audio_1",
        help="Role for raw file targets (default: ref_audio_1)",
    )
    ap.add_argument("--start", type=float, default=0.0, help="Slice start seconds for raw files (default: 0.0)")
    ap.add_argument("--duration", type=float, default=None, help="Slice duration seconds for raw files")
    ap.add_argument("--length", type=int, default=None, help="Target 24 fps frame count for timing/budget checks")
    ap.add_argument(
        "--other-ref-dur",
        action="append",
        type=float,
        default=[],
        help="Sibling <Audio> clip duration(s) when checking Ref2VA 15.0 s budget on a raw file",
    )
    ap.add_argument("--volume-db", type=float, default=0.0, help="Optional gain preview (dB) matching AudioAdjustVolume")
    ap.add_argument("--json", dest="json_out", default=None, help="Write structured JSON report to this path")
    ap.add_argument("--strict", action="store_true", help="Exit 1 on WARN or FAIL (default: non-blocking exit 0)")
    ap.add_argument("--fail-on-error", action="store_true", help="Exit 1 on FAIL only (default: non-blocking exit 0)")
    ap.add_argument("--report-only", action="store_true", help="Deprecated alias (reporting is non-blocking by default)")
    args = ap.parse_args(argv)

    if not args.targets and not args.graph:
        ap.error("provide at least one file path or --graph <api.json>")

    reports: list[dict[str, Any]] = []
    for gspec in args.graph:
        reports.append(audit_graph(Path(os.path.expandvars(gspec)).expanduser()))
    for tspec in args.targets:
        tp = Path(os.path.expandvars(tspec)).expanduser()
        if tspec.endswith(".json") and tp.is_file():
            reports.append(audit_graph(tp))
        else:
            reports.append(
                audit_raw_target(
                    tspec,
                    role=args.role,
                    start_s=args.start,
                    duration_s=args.duration,
                    length=args.length,
                    other_ref_durs=list(args.other_ref_dur or []),
                    volume_db=args.volume_db,
                )
            )

    text = format_report(reports)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({"reports": reports}, indent=2) + "\n")
    fail_flag = bool(args.fail_on_error and not args.report_only)
    strict_flag = bool(args.strict and not args.report_only)
    return _exit_code(reports, strict=strict_flag, fail_on_error=fail_flag), reports, text


def main(argv: list[str] | None = None) -> int:
    try:
        rc, _reports, text = run_preflight(argv)
        print(text)
        return rc
    except PreflightIOError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

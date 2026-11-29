#!/usr/bin/env python3
"""3-Pass Pure-Base MiniMax H3 Bidirectional AV + Dual-<Audio> Cover Pipeline.

Zero LoRA training, zero external voice-conversion/music models, zero ffmpeg
pitch-shifting (`0.0 st`, `1.0x`), zero BigVGAN gradient backprop, and zero
YIN / mean-MFCC win-gating.

Supports both single-window (`--mode single`) and full-song chained multi-window
(`--mode song`, dual-clock `39 + 51m` windows with causal `39f` / `65`-step audio
tail overlap) covers on Pure Base-28 `minimax_h3_ref2va_pruned_int8_convrot`:

  0. `prepare`:
     - Single mode: slice exact dual-clock window at 32 kHz stereo (`soxr`,
       `0.0 st`, capped scalar RMS normalization, `rem800 == 0`) and extract
       an unshifted (`0.0 st`) clean vocal stem via `MelBand-RoFormer`.
     - Song mode: separate the entire source track ONCE via `MelBand-RoFormer`
       at 44.1 kHz float32 (`0.0 st`), resample ONCE via `soxr` to 32 kHz,
       assemble optional `--segments` (`start:end`, `gap=sec`, `tail=sec`),
       apply ONE global active-vocal scalar RMS gain (`max_gain_db=12.0`),
       slice overlapping `window_frames` / `context_frames` windows, flag
       instrumental-only windows (`voc_active_frac < 0.08`), and write
       `song_plan.json`.
  1. `pass1` (Audio -> Video kinematic driver): Freeze the 0-st clean vocal
     stem (`MiniMaxH3FreezeAudio` or chained `MiniMaxH3EncodeTrack` +
     `MiniMaxH3FreezeAudioWindow`) + `MiniMaxH3QueryRouter(soundscape_to_audio)`
     and `<Picture 1..N>` ONLY (no `<Audio 1>`), saving lossless `video.latent`
     for zero-roundtrip Pass-2 conditioning and window-to-window visual chaining.
  2. `pass2` (Video + Dual `<Audio>` + Optional Previous Audio Tail -> Cover Audio):
     Freeze Pass-1 video (`LoadLatent` or `LoadVideo -> VAEEncode`) via
     `MiniMaxH3AudioRefineMask(video_mask=0.0, audio_mask=1.0, previous_audio=...,
     context_audio_steps=65)`, attach `<Audio 1>` (target performer timbre) +
     `<Audio 2>` (0-st clean vocal stem, omitted automatically on instrumental-only
     windows), route through `MiniMaxH3AudioRefRouter(melody_source="ref_audio_2",
     split_block=38, melody_end_percent=0.48)` -> `MiniMaxH3DecodeAudio(clip_guard)`
     and save lossless `pass2_audio.latent`. In song mode, stitches all window
     `.flac` clips across their bit-identical `1.625 s` frozen overlaps via a
     200 ms equal-amplitude Hann crossfade into `pass2_cover_full.flac`.
  3. `pass3` (Cover Audio -> Final Locked Video): Freeze Pass-2's studio-clean
     `.flac` back into `MiniMaxH3FreezeAudio` / chained `MiniMaxH3FreezeAudioWindow`
     + `MiniMaxH3QueryRouter`, trimming `context_frames` overlaps and muxing with
     `pass2_cover_full.flac` (`256k` AAC, `bt709`) into `pass3_final_full.mp4`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import wavfile

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "workflows"))
import h3_config  # noqa: E402

DEFAULT_URL = "http://127.0.0.1:8188"
DUAL_CLOCK_LENGTHS = (39, 90, 141, 192, 243, 294, 345)
AUDIO_SR = 32000
AUDIO_HOP = 800
AUDIO_LATENT_FPS = 40.0
VIDEO_FPS = 24.0


def validate_dual_clock_length(length: int) -> int:
    """Validate that `length` lies on H3's dual-clock `39 + 51m` grid."""
    n = int(length)
    if n not in DUAL_CLOCK_LENGTHS:
        raise ValueError(
            f"length must be on H3's dual-clock 39 + 51m grid {DUAL_CLOCK_LENGTHS}, got {length!r}"
        )
    return n


def validate_context_frames(length: int, context_frames: int) -> int:
    """Validate dual-clock `context_frames` (`39 + 51k`) strictly shorter than `length`."""
    n = validate_dual_clock_length(length)
    c = int(context_frames)
    if c not in DUAL_CLOCK_LENGTHS or c >= n:
        allowed = [x for x in DUAL_CLOCK_LENGTHS if x < n]
        raise ValueError(
            f"context_frames must be in {allowed} for length={n}, got {context_frames!r}"
        )
    return c


def context_frames_to_audio_steps(context_frames: int) -> int:
    """Convert dual-clock `context_frames` (24 fps) to exact 40 Hz audio latent steps."""
    c = validate_dual_clock_length(context_frames)
    steps_num = c * 5
    if steps_num % 3 != 0:
        raise ValueError(f"context_frames={c} does not land on 40 Hz audio grid")
    return steps_num // 3


def _scalar_rms_norm(
    x: np.ndarray,
    target_rms_db: float = -17.0,
    peak_cap: float = 0.95,
    max_gain_db: float = 12.0,
) -> np.ndarray:
    """Apply pure linear scalar gain to `target_rms_db` with max-gain and peak ceilings (no EQ/compression)."""
    xf = x.astype(np.float64)
    rms = float(np.sqrt(np.mean(xf ** 2)) + 1e-12)
    gain = (10.0 ** (float(target_rms_db) / 20.0)) / rms
    max_gain = 10.0 ** (float(max_gain_db) / 20.0)
    gain = min(gain, max_gain)
    y = xf * gain
    pk = float(np.max(np.abs(y))) if y.size else 0.0
    if pk > float(peak_cap) and pk > 0.0:
        y = y * (float(peak_cap) / pk)
    return y.astype(np.float32)


def _active_rms_scalar_gain(
    x: np.ndarray,
    *,
    sr: int = AUDIO_SR,
    target_rms_db: float = -17.0,
    active_thresh_db: float = -38.0,
    peak_cap: float = 0.95,
    max_gain_db: float = 12.0,
) -> float:
    """Compute ONE global scalar gain over active 50 ms frames (above `active_thresh_db`)."""
    xf = x.astype(np.float64)
    block = max(1, int(round(0.05 * sr)))
    n_blocks = len(xf) // block
    if n_blocks == 0:
        return 1.0
    framed = xf[: n_blocks * block].reshape(n_blocks, block, -1)
    rms_blocks = np.sqrt(np.mean(framed ** 2, axis=(1, 2)) + 1e-12)
    thresh_lin = 10.0 ** (float(active_thresh_db) / 20.0)
    active = rms_blocks[rms_blocks >= thresh_lin]
    ref_rms = float(np.sqrt(np.mean(active ** 2))) if active.size else float(np.sqrt(np.mean(xf ** 2)) + 1e-12)
    gain = (10.0 ** (float(target_rms_db) / 20.0)) / max(ref_rms, 1e-12)
    gain = min(gain, 10.0 ** (float(max_gain_db) / 20.0))
    pk = float(np.max(np.abs(xf))) if xf.size else 0.0
    if pk * gain > float(peak_cap) and pk > 0.0:
        gain = float(peak_cap) / pk
    return float(gain)


def vocal_activity_fraction(x: np.ndarray, *, sr: int = AUDIO_SR, active_thresh_db: float = -38.0) -> float:
    """Return fraction of 50 ms frames whose RMS exceeds `active_thresh_db`."""
    xf = x.astype(np.float64)
    block = max(1, int(round(0.05 * sr)))
    n_blocks = len(xf) // block
    if n_blocks == 0:
        return 0.0
    framed = xf[: n_blocks * block].reshape(n_blocks, block, -1)
    rms_blocks = np.sqrt(np.mean(framed ** 2, axis=(1, 2)) + 1e-12)
    thresh_lin = 10.0 ** (float(active_thresh_db) / 20.0)
    return float(np.mean(rms_blocks >= thresh_lin))


def parse_segment_spec(spec: str) -> list[dict[str, Any]]:
    """Parse generic comma-separated segment tokens: `start:end`, `gap=sec`, `tail=sec`."""
    tokens = [t.strip() for t in (spec or "").split(",") if t.strip()]
    if not tokens:
        raise ValueError("segment spec is empty")
    out: list[dict[str, Any]] = []
    for tok in tokens:
        low = tok.lower()
        if low.startswith("gap=") or low.startswith("tail="):
            kind, val_s = tok.split("=", 1)
            dur = float(val_s)
            if not math.isfinite(dur) or dur <= 0.0:
                raise ValueError(f"invalid {kind} duration in segment token {tok!r}")
            out.append({"kind": kind.lower(), "duration_s": dur})
        elif ":" in tok:
            a_s, b_s = tok.split(":", 1)
            start_s, end_s = float(a_s), float(b_s)
            if not (math.isfinite(start_s) and math.isfinite(end_s)) or start_s < 0.0 or end_s <= start_s:
                raise ValueError(f"invalid start:end range in segment token {tok!r}")
            out.append({"kind": "slice", "start_s": start_s, "end_s": end_s, "duration_s": end_s - start_s})
        else:
            raise ValueError(f"unrecognized segment token {tok!r}; expected start:end, gap=sec, or tail=sec")
    return out


def _apply_edge_fades(x: np.ndarray, fade_samples: int) -> np.ndarray:
    """Apply short linear edge fades in-place on a copy to prevent splice clicks."""
    y = x.astype(np.float32).copy()
    n = len(y)
    f = min(int(fade_samples), n // 2)
    if f > 0:
        ramp = np.linspace(0.0, 1.0, f, dtype=np.float32)[:, None]
        y[:f] *= ramp
        y[-f:] *= ramp[::-1]
    return y


def _write_pcm16_wav(path: Path, x: np.ndarray, sr: int = AUDIO_SR) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    i16 = (np.clip(x, -1.0, 1.0) * 32767.0).round().astype(np.int16)
    wavfile.write(str(path), int(sr), i16)


def _read_audio_32k_f32(path: Path) -> np.ndarray:
    """Decode any audio file (WAV/FLAC/MP3/WEBM) to 32 kHz stereo float32 via ffmpeg."""
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(path),
        "-af", f"aresample={AUDIO_SR}:resampler=soxr:precision=28",
        "-ac", "2", "-f", "f32le", "pipe:1",
    ])
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).copy()


def prepare_unshifted_slice(
    source_audio: Path,
    out_dir: Path,
    in_dir: Path,
    *,
    start_s: float,
    length: int = 192,
    target_rms_db: float = -17.0,
    peak_cap: float = 0.95,
    max_gain_db: float = 12.0,
    device: str = "cuda",
) -> dict[str, Any]:
    """Slice exact `length / 24` s at 32 kHz (`0.0 st`, `rem800 = 0`) and extract clean 0-st vocal stem."""
    import torch

    sys.path.insert(0, str(REPO / "bench"))
    import h3_stem_sep as stem_sep

    length = validate_dual_clock_length(length)
    src = Path(source_audio)
    if not src.is_file():
        raise FileNotFoundError(f"source audio not found: {src}")

    out_dir.mkdir(parents=True, exist_ok=True)
    in_dir.mkdir(parents=True, exist_ok=True)
    dur_s = length / VIDEO_FPS
    target_samps = int(round(dur_s * AUDIO_SR))
    assert target_samps % AUDIO_HOP == 0, (length, target_samps)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        raw_44k = td_p / "slice_44k.wav"
        subprocess.check_call([
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{float(start_s):.4f}", "-i", str(src),
            "-t", f"{dur_s + 0.25:.4f}",
            "-ac", "2", "-ar", "44100", "-c:a", "pcm_f32le", str(raw_44k),
        ])
        mix_32k_tmp = td_p / "mix_32k.wav"
        subprocess.check_call([
            "ffmpeg", "-y", "-v", "error",
            "-i", str(raw_44k),
            "-af", f"aresample={AUDIO_SR}:resampler=soxr:precision=28",
            "-ac", "2", "-c:a", "pcm_f32le", str(mix_32k_tmp),
        ])
        sr_m, mix_np = wavfile.read(str(mix_32k_tmp))
        assert sr_m == AUDIO_SR
        mix_np = _scalar_rms_norm(mix_np[:target_samps], target_rms_db, peak_cap, max_gain_db=max_gain_db)
        assert len(mix_np) == target_samps, (len(mix_np), target_samps)

        sr44, w44 = wavfile.read(str(raw_44k))
        assert sr44 == 44100
        w44_t = torch.from_numpy(w44.astype(np.float32).T)
        voc_44, _ = stem_sep.separate_vocals_roformer(w44_t, device=device)
        voc_44_path = td_p / "voc_44k.wav"
        wavfile.write(str(voc_44_path), 44100, voc_44.cpu().numpy().T.astype(np.float32))

        voc_32k_tmp = td_p / "voc_32k.wav"
        subprocess.check_call([
            "ffmpeg", "-y", "-v", "error",
            "-i", str(voc_44_path),
            "-af", f"aresample={AUDIO_SR}:resampler=soxr:precision=28",
            "-ac", "2", "-c:a", "pcm_f32le", str(voc_32k_tmp),
        ])
        sr_v, voc_np = wavfile.read(str(voc_32k_tmp))
        assert sr_v == AUDIO_SR
        voc_np = _scalar_rms_norm(voc_np[:target_samps], target_rms_db, peak_cap, max_gain_db=max_gain_db)
        assert len(voc_np) == target_samps, (len(voc_np), target_samps)

    for d in (in_dir, out_dir):
        _write_pcm16_wav(d / "target_mix_32k.wav", mix_np)
        _write_pcm16_wav(d / "target_voc_32k.wav", voc_np)

    return {
        "length": length,
        "duration_s": dur_s,
        "samples_32k": target_samps,
        "rem800": target_samps % AUDIO_HOP,
        "mix_wav": str(out_dir / "target_mix_32k.wav"),
        "voc_wav": str(out_dir / "target_voc_32k.wav"),
    }


def prepare_song_track(
    source_audio: Path,
    out_dir: Path,
    in_dir: Path | None = None,
    *,
    segments_spec: str | None = None,
    window_frames: int = 243,
    context_frames: int = 39,
    target_rms_db: float = -17.0,
    peak_cap: float = 0.95,
    max_gain_db: float = 12.0,
    instrumental_thresh: float = 0.08,
    fade_ms: float = 20.0,
    device: str = "cuda",
    prep_mode: str = "roformer_vocal",
    mute_voc_spans: list[tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Prepare full source track (RoFormer vocal separation or passthrough), assemble segments, normalize globally, and slice overlapping windows."""
    if prep_mode not in ("roformer_vocal", "passthrough"):
        raise ValueError(f"prep_mode must be 'roformer_vocal' or 'passthrough', got {prep_mode!r}")

    window_frames = validate_dual_clock_length(window_frames)
    context_frames = validate_context_frames(window_frames, context_frames)
    stride_frames = window_frames - context_frames
    ctx_audio_steps = context_frames_to_audio_steps(context_frames)

    src = Path(source_audio)
    if not src.is_file():
        raise FileNotFoundError(f"source audio not found: {src}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target_dirs: list[Path] = [out_dir]
    if in_dir is not None:
        in_dir = Path(in_dir)
        in_dir.mkdir(parents=True, exist_ok=True)
        target_dirs.append(in_dir)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        if prep_mode == "roformer_vocal":
            import torch

            sys.path.insert(0, str(REPO / "bench"))
            import h3_stem_sep as stem_sep

            full_44k = td_p / "full_44k.wav"
            subprocess.check_call([
                "ffmpeg", "-y", "-v", "error", "-i", str(src),
                "-ac", "2", "-ar", "44100", "-c:a", "pcm_f32le", str(full_44k),
            ])
            sr44, w44 = wavfile.read(str(full_44k))
            assert sr44 == 44100
            w44_t = torch.from_numpy(w44.astype(np.float32).T)
            voc_44, _ = stem_sep.separate_vocals_roformer(w44_t, device=device)
            voc_44_path = td_p / "full_voc_44k.wav"
            wavfile.write(str(voc_44_path), 44100, voc_44.cpu().numpy().T.astype(np.float32))

            mix_32k_path = td_p / "full_mix_32k.wav"
            voc_32k_path = td_p / "full_voc_32k.wav"
            for src_p, dst_p in ((full_44k, mix_32k_path), (voc_44_path, voc_32k_path)):
                subprocess.check_call([
                    "ffmpeg", "-y", "-v", "error", "-i", str(src_p),
                    "-af", f"aresample={AUDIO_SR}:resampler=soxr:precision=28",
                    "-ac", "2", "-c:a", "pcm_f32le", str(dst_p),
                ])
            sr_m, full_mix_raw = wavfile.read(str(mix_32k_path))
            sr_v, full_voc_raw = wavfile.read(str(voc_32k_path))
            assert sr_m == AUDIO_SR and sr_v == AUDIO_SR
            n_raw = min(len(full_mix_raw), len(full_voc_raw))
            full_mix_raw = full_mix_raw[:n_raw].astype(np.float32)
            full_voc_raw = full_voc_raw[:n_raw].astype(np.float32)
        else:
            mix_32k_path = td_p / "full_mix_32k.wav"
            subprocess.check_call([
                "ffmpeg", "-y", "-v", "error", "-i", str(src),
                "-af", f"aresample={AUDIO_SR}:resampler=soxr:precision=28",
                "-ac", "2", "-c:a", "pcm_f32le", str(mix_32k_path),
            ])
            sr_m, full_mix_raw = wavfile.read(str(mix_32k_path))
            assert sr_m == AUDIO_SR
            full_mix_raw = full_mix_raw.astype(np.float32)
            full_voc_raw = full_mix_raw.copy()

    raw_dur_s = len(full_mix_raw) / AUDIO_SR
    segs = parse_segment_spec(segments_spec) if segments_spec else [
        {"kind": "slice", "start_s": 0.0, "end_s": raw_dur_s, "duration_s": raw_dur_s}
    ]
    fade_samps = int(round((float(fade_ms) / 1000.0) * AUDIO_SR))

    mix_parts: list[np.ndarray] = []
    voc_parts: list[np.ndarray] = []
    assembled_segs: list[dict[str, Any]] = []
    cursor_samps = 0
    for seg in segs:
        if seg["kind"] == "slice":
            i0 = int(round(seg["start_s"] * AUDIO_SR))
            i1 = min(len(full_mix_raw), int(round(seg["end_s"] * AUDIO_SR)))
            if i1 <= i0:
                raise ValueError(f"empty slice {seg} for track duration {raw_dur_s:.3f}s")
            mp = _apply_edge_fades(full_mix_raw[i0:i1], fade_samps)
            vp = _apply_edge_fades(full_voc_raw[i0:i1], fade_samps)
            mix_parts.append(mp)
            voc_parts.append(vp)
            assembled_segs.append({
                "kind": "slice",
                "source_start_s": round(i0 / AUDIO_SR, 4),
                "source_end_s": round(i1 / AUDIO_SR, 4),
                "out_start_s": round(cursor_samps / AUDIO_SR, 4),
                "out_end_s": round((cursor_samps + len(mp)) / AUDIO_SR, 4),
            })
            cursor_samps += len(mp)
        else:
            n_pad = int(round(seg["duration_s"] * AUDIO_SR))
            z = np.zeros((n_pad, 2), dtype=np.float32)
            mix_parts.append(z)
            voc_parts.append(z)
            assembled_segs.append({
                "kind": seg["kind"],
                "out_start_s": round(cursor_samps / AUDIO_SR, 4),
                "out_end_s": round((cursor_samps + n_pad) / AUDIO_SR, 4),
            })
            cursor_samps += n_pad

    mix_cat = np.concatenate(mix_parts, axis=0)
    voc_cat = np.concatenate(voc_parts, axis=0)

    # Pad to exact dual-clock grid: window_frames + (N - 1) * stride_frames
    win_samps = int(round((window_frames / VIDEO_FPS) * AUDIO_SR))
    stride_samps = int(round((stride_frames / VIDEO_FPS) * AUDIO_SR))
    assert win_samps % AUDIO_HOP == 0 and stride_samps % AUDIO_HOP == 0
    if len(mix_cat) <= win_samps:
        n_windows = 1
    else:
        n_windows = 1 + math.ceil((len(mix_cat) - win_samps) / stride_samps)
    total_frames = window_frames + (n_windows - 1) * stride_frames
    total_samps = int(round((total_frames / VIDEO_FPS) * AUDIO_SR))
    assert total_samps % AUDIO_HOP == 0
    pad_tail = total_samps - len(mix_cat)
    if pad_tail > 0:
        z_tail = np.zeros((pad_tail, 2), dtype=np.float32)
        mix_cat = np.concatenate([mix_cat, z_tail], axis=0)
        voc_cat = np.concatenate([voc_cat, z_tail], axis=0)

    # Apply optional output-timeline vocal mute spans (25 ms raised-cosine edges) before gain & slicing
    applied_mutes: list[list[float]] = []
    if mute_voc_spans:
        ramp = int(round(0.025 * AUDIO_SR))
        n_tot = len(voc_cat)
        for t0, t1 in mute_voc_spans:
            f0, f1 = float(t0), float(t1)
            if f1 <= f0:
                raise ValueError(f"mute_voc span end must exceed start: ({f0}, {f1})")
            i0 = max(0, min(n_tot, int(round(f0 * AUDIO_SR))))
            i1 = max(0, min(n_tot, int(round(f1 * AUDIO_SR))))
            if i1 > i0:
                voc_cat[i0:i1] = 0.0
                if i0 > 0 and ramp > 0:
                    r0 = max(0, i0 - ramp)
                    n_r = i0 - r0
                    if n_r > 0:
                        w = (0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, n_r, dtype=np.float32))))[:, None]
                        voc_cat[r0:i0] *= w
                if i1 < n_tot and ramp > 0:
                    r1 = min(n_tot, i1 + ramp)
                    n_r = r1 - i1
                    if n_r > 0:
                        w = (0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, n_r, dtype=np.float32))))[:, None]
                        voc_cat[i1:r1] *= w
            applied_mutes.append([round(f0, 4), round(f1, 4)])

    # Global track-wide scalar gain over active frames (no per-window bleed pumping)
    g_mix = _active_rms_scalar_gain(mix_cat, target_rms_db=target_rms_db, peak_cap=peak_cap, max_gain_db=max_gain_db)
    g_voc = _active_rms_scalar_gain(voc_cat, target_rms_db=target_rms_db, peak_cap=peak_cap, max_gain_db=max_gain_db)
    mix_norm = np.clip(mix_cat.astype(np.float64) * g_mix, -1.0, 1.0).astype(np.float32)
    voc_norm = np.clip(voc_cat.astype(np.float64) * g_voc, -1.0, 1.0).astype(np.float32)

    for d in target_dirs:
        _write_pcm16_wav(d / "full_mix_32k.wav", mix_norm)
        _write_pcm16_wav(d / "full_voc_32k.wav", voc_norm)

    windows_meta: list[dict[str, Any]] = []
    for i in range(n_windows):
        s0 = i * stride_samps
        s1 = s0 + win_samps
        w_mix = mix_norm[s0:s1]
        w_voc = voc_norm[s0:s1]
        assert len(w_mix) == win_samps and len(w_voc) == win_samps
        voc_frac = vocal_activity_fraction(w_voc)
        is_inst = bool(voc_frac < float(instrumental_thresh))
        w_sub = Path("windows") / f"w{i:02d}"
        for d in target_dirs:
            _write_pcm16_wav(d / w_sub / "target_mix_32k.wav", w_mix)
            _write_pcm16_wav(d / w_sub / "target_voc_32k.wav", w_voc)
        start_f = i * stride_frames
        new_start_f = 0 if i == 0 else start_f + context_frames
        windows_meta.append({
            "index": i,
            "name": f"w{i:02d}",
            "start_frame": start_f,
            "end_frame": start_f + window_frames,
            "new_start_frame": new_start_f,
            "start_s": round(start_f / VIDEO_FPS, 4),
            "end_s": round((start_f + window_frames) / VIDEO_FPS, 4),
            "new_start_s": round(new_start_f / VIDEO_FPS, 4),
            "length": window_frames,
            "context_frames": 0 if i == 0 else context_frames,
            "context_audio_steps": 0 if i == 0 else ctx_audio_steps,
            "voc_active_frac": round(voc_frac, 4),
            "is_instrumental": is_inst,
        })

    plan = {
        "prep_mode": prep_mode,
        "mute_voc_spans": applied_mutes,
        "window_frames": window_frames,
        "context_frames": context_frames,
        "stride_frames": stride_frames,
        "context_audio_steps": ctx_audio_steps,
        "n_windows": n_windows,
        "total_frames": total_frames,
        "total_duration_s": round(total_frames / VIDEO_FPS, 4),
        "total_samples_32k": total_samps,
        "rem800": total_samps % AUDIO_HOP,
        "global_mix_gain_db": round(20.0 * math.log10(max(g_mix, 1e-12)), 3),
        "global_voc_gain_db": round(20.0 * math.log10(max(g_voc, 1e-12)), 3),
        "segments": assembled_segs,
        "windows": windows_meta,
    }
    (out_dir / "song_plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    return plan


def _base_backbone_and_refs(
    *,
    ref_images: list[str],
    ref_audio_1: str | None = None,
    ref_audio_2: str | None = None,
    width: int = 1024,
    height: int = 768,
    length: int = 192,
    use_pika: bool = False,
) -> dict[str, Any]:
    """H3 `unet_ref2va` backbone (Pure-Base or optional 6-step Pika LoRA) + canonical non-upscaled `<Picture 1..N>` (+ `<Audio>`)."""
    length = validate_dual_clock_length(length)
    if not ref_images:
        raise ValueError("at least one reference image is required")

    g: dict[str, Any] = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": h3_config.MODELS["unet_ref2va"], "weight_dtype": "default"}},
        "2": {"class_type": "MiniMaxH3EncoderLoader", "inputs": {"encoder_name": h3_config.MODELS["clip"], "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": h3_config.MODELS["video_vae"]}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": h3_config.MODELS["audio_vae"]}},
    }
    shift_in_model: list[Any] = ["1", 0]
    if use_pika:
        g["18"] = {
            "class_type": "MiniMaxH3LoRABranch",
            "inputs": {
                "model": ["1", 0],
                "lora_name": h3_config.PIKA_REF2VA_SVD995_LORA,
                "strength": float(h3_config.PIKA_STRENGTH),
                "modules": "all",
                "blocks": "all",
                "start_percent": 0.0,
                "end_percent": 1.0,
            },
        }
        shift_in_model = ["18", 0]
    g["119"] = {"class_type": "MiniMaxH3SigmaShift", "inputs": {"model": shift_in_model, "shift_video": 12.0, "shift_audio": 3.0}}
    g["158"] = {"class_type": "ModelAttentionBackend", "inputs": {"model": ["119", 0], "attention": "comfy kitchen attention"}}
    g["121"] = {
        "class_type": "MiniMaxH3Sol",
        "inputs": {
            "model": ["158", 0],
            "tau": 1.0,
            "start_percent": 0.2,
            "end_percent": 1.0,
            "min_tokens": 12288,
            "sink_conditioning": "exact_kv_and_all_rows",
            "verbose": False,
            "dense_blocks": "49",
            "quantizer": "rotated",
            "token_routing": "off",
            "rows": "per segment",
            "rows.text_rows": "exact",
            "rows.reference_rows": "exact",
            "rows.audio_rows": "exact",
            "rows.video_reference_rows": "routed",
        },
    }

    last_ref: list[Any] | None = None
    for i, img_rel in enumerate(ref_images, start=1):
        ld_id = f"15_p{i}"
        ap_id = f"50_p{i}"
        g[ld_id] = {"class_type": "LoadImage", "inputs": {"image": img_rel}}
        ap_in: dict[str, Any] = {
            "image": [ld_id, 0],
            "size_policy": "max",
            "size_policy.dit_short_edge": 2048,
            "size_policy.allow_upscale": False,
            "qwen_view": "separate",
            "qwen_view.qwen_short_edge": 512,
        }
        if last_ref is not None:
            ap_in["references"] = last_ref
        g[ap_id] = {"class_type": "MiniMaxH3AppendRefImage", "inputs": ap_in}
        last_ref = [ap_id, 0]

    if ref_audio_1 is not None:
        g["33_ref1"] = {"class_type": "LoadAudio", "inputs": {"audio": ref_audio_1}}
        g["52_ref1"] = {
            "class_type": "MiniMaxH3AppendRefAudio",
            "inputs": {"audio": ["33_ref1", 0], "references": last_ref},
        }
        last_ref = ["52_ref1", 0]

    if ref_audio_2 is not None:
        g["34_ref2"] = {"class_type": "LoadAudio", "inputs": {"audio": ref_audio_2}}
        g["53_ref2"] = {
            "class_type": "MiniMaxH3AppendRefAudio",
            "inputs": {"audio": ["34_ref2", 0], "references": last_ref},
        }
        last_ref = ["53_ref2", 0]

    g["132"] = {
        "class_type": "MiniMaxH3EncodeReferences",
        "inputs": {
            "clip": ["2", 0],
            "vae": ["3", 0],
            "audio_vae": ["4", 0],
            "references": last_ref,
            "width": int(width),
            "height": int(height),
            "length": int(length),
            "video_policy": "comfy",
            "image_policy": "comfy",
        },
    }
    return g


def build_pass1_kinematic_video_graph(
    *,
    ref_images: list[str],
    freeze_audio_rel: str,
    prompt: str,
    filename_prefix: str,
    width: int = 1024,
    height: int = 768,
    length: int = 192,
    steps: int = 28,
    seed: int = 910427311,
    start_seconds: float = 0.0,
    context_frames: int = 39,
    previous_video_latent_rel: str | None = None,
    save_video_latent_prefix: str | None = None,
    encode_full_track: bool = False,
    use_pika: bool = False,
) -> dict[str, Any]:
    """Pass 1: Pure Base-28 (or optional 6-step Pika) `MiniMaxH3FreezeAudio` / `MiniMaxH3FreezeAudioWindow` -> cadence-locked video."""
    g = _base_backbone_and_refs(
        ref_images=ref_images,
        ref_audio_1=None,
        ref_audio_2=None,
        width=width,
        height=height,
        length=length,
        use_pika=use_pika,
    )
    g["5_w1"] = {"class_type": "MiniMaxH3PromptOnReferences", "inputs": {"encoded_references": ["132", 0], "prompt": prompt}}
    g["26_w1"] = {"class_type": "MiniMaxH3Preflight", "inputs": {"conditioning": ["5_w1", 0], "samples": ["132", 1]}}
    g["80_aud"] = {"class_type": "LoadAudio", "inputs": {"audio": freeze_audio_rel}}

    use_window_node = bool(encode_full_track or previous_video_latent_rel is not None)
    if use_window_node:
        context_frames = validate_context_frames(length, context_frames)
        g["81_trk"] = {
            "class_type": "MiniMaxH3EncodeTrack",
            "inputs": {"audio_vae": ["4", 0], "audio": ["80_aud", 0], "level": "clip_guard"},
        }
        frz_in: dict[str, Any] = {
            "latent": ["26_w1", 1],
            "audio_vae": ["4", 0],
            "audio": ["80_aud", 0],
            "start_seconds": float(start_seconds),
            "context_frames": int(context_frames),
            "audio_mask": 0.0,
            "level": "clip_guard",
            "track_latent": ["81_trk", 0],
            "context_noise": 0.0,
            "context_profile": "flat",
        }
        if previous_video_latent_rel is not None:
            g["70_prevv"] = {"class_type": "LoadLatent", "inputs": {"latent": previous_video_latent_rel}}
            g["71_sepe"] = {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["26_w1", 1]}}
            g["72_prevav"] = {
                "class_type": "LTXVConcatAVLatent",
                "inputs": {"video_latent": ["70_prevv", 0], "audio_latent": ["71_sepe", 1]},
            }
            frz_in["previous"] = ["72_prevav", 0]
        g["82_frz"] = {"class_type": "MiniMaxH3FreezeAudioWindow", "inputs": frz_in}
    else:
        g["82_frz"] = {
            "class_type": "MiniMaxH3FreezeAudio",
            "inputs": {
                "latent": ["26_w1", 1],
                "audio_vae": ["4", 0],
                "audio": ["80_aud", 0],
                "start_seconds": float(start_seconds),
                "audio_mask": 0.0,
                "level": "clip_guard",
            },
        }

    g["122_qr"] = {
        "class_type": "MiniMaxH3QueryRouter",
        "inputs": {
            "model": ["121", 0],
            "section_split": "soundscape_to_audio",
            "video_block_band": "all",
            "audio_block_band": "all",
            "start_percent": 0.0,
            "end_percent": 1.0,
        },
    }
    g["85_noise"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}}
    if use_pika:
        g["86_samp"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": h3_config.PIKA_SAMPLER}}
        g["87_sig"] = {"class_type": "ManualSigmas", "inputs": {"sigmas": h3_config.PIKA_MANUAL_SIGMAS}}
    else:
        g["86_samp"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}}
        g["87_sig"] = {"class_type": "BasicScheduler", "inputs": {"model": ["122_qr", 0], "scheduler": "simple", "steps": int(steps), "denoise": 1.0}}
    g["88_guid"] = {"class_type": "BasicGuider", "inputs": {"model": ["122_qr", 0], "conditioning": ["26_w1", 0]}}
    g["89_run"] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {
            "noise": ["85_noise", 0],
            "guider": ["88_guid", 0],
            "sampler": ["86_samp", 0],
            "sigmas": ["87_sig", 0],
            "latent_image": ["82_frz", 0],
        },
    }
    g["90_sep"] = {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["89_run", 0]}}
    if save_video_latent_prefix is not None:
        g["93_savev"] = {
            "class_type": "SaveLatent",
            "inputs": {"samples": ["90_sep", 0], "filename_prefix": save_video_latent_prefix},
        }
    g["91_vdec"] = {"class_type": "VAEDecode", "inputs": {"samples": ["90_sep", 0], "vae": ["3", 0]}}
    g["92_vhs"] = {
        "class_type": "VHS_VideoCombine",
        "inputs": {
            "images": ["91_vdec", 0],
            "audio": ["82_frz", 1],
            "frame_rate": 24,
            "loop_count": 0,
            "filename_prefix": filename_prefix,
            "format": "video/h264-mp4",
            "pix_fmt": "yuv420p",
            "crf": 19,
            "save_metadata": True,
            "trim_to_audio": False,
            "pingpong": False,
            "save_output": True,
        },
    }
    return g


def build_pass2_ref_audio_2_cover_graph(
    *,
    ref_images: list[str],
    ref_audio_1: str,
    ref_audio_2: str | None,
    frozen_video_rel: str | None,
    prompt: str,
    filename_prefix: str,
    width: int = 1024,
    height: int = 768,
    length: int = 192,
    steps: int = 28,
    seed: int = 910427311,
    use_router: bool = True,
    split_block: int = 38,
    melody_gain_early: float = 3.0,
    melody_gain_late: float = 0.0,
    timbre_gain_early: float = 0.25,
    timbre_gain_late: float = 2.5,
    melody_end_percent: float = 0.48,
    melody_clean_level: float = 1.0,
    observe_x0_prefix: str | None = None,
    frozen_video_latent_rel: str | None = None,
    previous_audio_latent_rel: str | None = None,
    context_audio_steps: int = 65,
    save_audio_latent_prefix: str | None = None,
    use_frozen_video_cache: bool = False,
    cache_precision: str = "fp8",
    cache_refresh_every: int = 0,
) -> dict[str, Any]:
    """Pass 2: Pure Base-28 over frozen kinematic video with `<Audio 1>` + `<Audio 2>` `AudioRefRouter` & optional audio tail lock."""
    if use_router and ref_audio_2 is None:
        raise ValueError("ref_audio_2 is required when use_router=True")
    if frozen_video_latent_rel is None and frozen_video_rel is None:
        raise ValueError("either frozen_video_rel or frozen_video_latent_rel is required")
    if cache_precision not in ("int4", "fp8", "bf16"):
        raise ValueError(f"cache_precision must be one of ('int4', 'fp8', 'bf16'), got {cache_precision!r}")
    if int(cache_refresh_every) < 0:
        raise ValueError(f"cache_refresh_every must be >= 0, got {cache_refresh_every!r}")

    g = _base_backbone_and_refs(
        ref_images=ref_images,
        ref_audio_1=ref_audio_1,
        ref_audio_2=ref_audio_2 if use_router else None,
        width=width,
        height=height,
        length=length,
    )
    g["5_w1"] = {"class_type": "MiniMaxH3PromptOnReferences", "inputs": {"encoded_references": ["132", 0], "prompt": prompt}}
    g["26_w1"] = {"class_type": "MiniMaxH3Preflight", "inputs": {"conditioning": ["5_w1", 0], "samples": ["132", 1]}}

    if frozen_video_latent_rel is not None:
        g["72_vlat"] = {"class_type": "LoadLatent", "inputs": {"latent": frozen_video_latent_rel}}
        vid_lat_ref = ["72_vlat", 0]
    else:
        g["70_vid"] = {"class_type": "LoadVideo", "inputs": {"file": frozen_video_rel}}
        g["71_comp"] = {"class_type": "GetVideoComponents", "inputs": {"video": ["70_vid", 0]}}
        g["72_venc"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["71_comp", 0], "vae": ["3", 0]}}
        vid_lat_ref = ["72_venc", 0]

    g["73_sep"] = {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["26_w1", 1]}}
    g["74_cat"] = {"class_type": "LTXVConcatAVLatent", "inputs": {"video_latent": vid_lat_ref, "audio_latent": ["73_sep", 1]}}

    refmask_in: dict[str, Any] = {"latent": ["74_cat", 0], "video_mask": 0.0, "audio_mask": 1.0}
    if previous_audio_latent_rel is not None:
        g["76_preva"] = {"class_type": "LoadLatent", "inputs": {"latent": previous_audio_latent_rel}}
        refmask_in["previous_audio"] = ["76_preva", 0]
        refmask_in["context_audio_steps"] = int(context_audio_steps)
    g["75_refmask"] = {"class_type": "MiniMaxH3AudioRefineMask", "inputs": refmask_in}

    model_ref = ["121", 0]
    if use_router:
        g["123_arr"] = {
            "class_type": "MiniMaxH3AudioRefRouter",
            "inputs": {
                "model": model_ref,
                "melody_source": "ref_audio_2",
                "split_block": int(split_block),
                "melody_gain_early": float(melody_gain_early),
                "melody_gain_late": float(melody_gain_late),
                "timbre_gain_early": float(timbre_gain_early),
                "timbre_gain_late": float(timbre_gain_late),
                "melody_end_percent": float(melody_end_percent),
                "melody_clean_level": float(melody_clean_level),
            },
        }
        model_ref = ["123_arr", 0]
    if use_frozen_video_cache:
        ref_every = int(cache_refresh_every)
        g["125_fvc"] = {
            "class_type": "MiniMaxH3FrozenVideoCache",
            "inputs": {
                "model": model_ref,
                "precision": str(cache_precision),
                "refresh": bool(ref_every > 0),
                "refresh_every": max(1, ref_every) if ref_every > 0 else 2,
                "verify": False,
                "halo": 0,
            },
        }
        model_ref = ["125_fvc", 0]
    if observe_x0_prefix is not None:
        g["124_obs"] = {
            "class_type": "MiniMaxH3StepX0Observer",
            "inputs": {"model": model_ref, "filename_prefix": observe_x0_prefix, "save_audio": True},
        }
        model_ref = ["124_obs", 0]

    g["85_noise"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}}
    g["86_samp"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}}
    g["87_sig"] = {"class_type": "BasicScheduler", "inputs": {"model": model_ref, "scheduler": "simple", "steps": int(steps), "denoise": 1.0}}
    g["88_guid"] = {"class_type": "BasicGuider", "inputs": {"model": model_ref, "conditioning": ["26_w1", 0]}}
    g["89_run"] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {
            "noise": ["85_noise", 0],
            "guider": ["88_guid", 0],
            "sampler": ["86_samp", 0],
            "sigmas": ["87_sig", 0],
            "latent_image": ["75_refmask", 0],
        },
    }
    if save_audio_latent_prefix is not None:
        g["94_sep"] = {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["89_run", 0]}}
        g["97_savea"] = {
            "class_type": "SaveLatent",
            "inputs": {"samples": ["94_sep", 1], "filename_prefix": save_audio_latent_prefix},
        }
    g["95_dec"] = {
        "class_type": "MiniMaxH3DecodeAudio",
        "inputs": {"audio_vae": ["4", 0], "samples": ["89_run", 0], "level": "clip_guard"},
    }
    g["96_save"] = {
        "class_type": "SaveAudio",
        "inputs": {"audio": ["95_dec", 0], "filename_prefix": filename_prefix},
    }
    return g


def build_pass3_final_video_graph(
    *,
    ref_images: list[str],
    pass2_audio_rel: str,
    prompt: str,
    filename_prefix: str,
    width: int = 1024,
    height: int = 768,
    length: int = 192,
    steps: int = 28,
    seed: int = 910427311,
    start_seconds: float = 0.0,
    context_frames: int = 39,
    previous_video_latent_rel: str | None = None,
    save_video_latent_prefix: str | None = None,
    encode_full_track: bool = False,
    use_pika: bool = False,
) -> dict[str, Any]:
    """Pass 3: Freeze Pass-2's studio-clean cover audio back into `MiniMaxH3FreezeAudio` / `FreezeAudioWindow` for final video."""
    return build_pass1_kinematic_video_graph(
        ref_images=ref_images,
        freeze_audio_rel=pass2_audio_rel,
        prompt=prompt,
        filename_prefix=filename_prefix,
        width=width,
        height=height,
        length=length,
        steps=steps,
        seed=seed,
        start_seconds=start_seconds,
        context_frames=context_frames,
        previous_video_latent_rel=previous_video_latent_rel,
        save_video_latent_prefix=save_video_latent_prefix,
        encode_full_track=encode_full_track,
        use_pika=use_pika,
    )


def stitch_pass2_audio(
    window_flacs: list[Path],
    out_flac: Path,
    *,
    context_frames: int = 39,
    xfade_ms: float = 200.0,
) -> dict[str, Any]:
    """Join overlapping Pass-2 window audio files with an equal-amplitude Hann crossfade inside the bit-identical frozen overlap."""
    if not window_flacs:
        raise ValueError("window_flacs cannot be empty")
    ctx_steps = context_frames_to_audio_steps(context_frames)
    overlap_samps = ctx_steps * AUDIO_HOP  # 65 * 800 = 52,000 samples (1.625 s)
    xfade_samps = int(round((float(xfade_ms) / 1000.0) * AUDIO_SR))
    if xfade_samps <= 0 or xfade_samps >= overlap_samps:
        raise ValueError(f"xfade_ms={xfade_ms} ({xfade_samps} samples) must be in (0, {overlap_samps})")

    clips = [_read_audio_32k_f32(Path(p)) for p in window_flacs]
    center = overlap_samps // 2
    x0 = center - xfade_samps // 2
    x1 = x0 + xfade_samps
    # Equal-amplitude Hann crossfade: w_in + w_out == 1.0 everywhere (zero +3 dB bump on coherent signals)
    t = np.linspace(0.0, math.pi, xfade_samps, dtype=np.float64)
    w_in = (0.5 * (1.0 - np.cos(t)))[:, None]
    w_out = 1.0 - w_in

    stitched = clips[0].astype(np.float64)
    seam_stats: list[dict[str, Any]] = []
    # Interior correlation band [25%..75%] of the frozen overlap (clear of both VAE edges)
    c0, c1 = overlap_samps // 4, (3 * overlap_samps) // 4
    for idx in range(1, len(clips)):
        nxt = clips[idx].astype(np.float64)
        prev_ov = stitched[-overlap_samps:]
        curr_ov = nxt[:overlap_samps]
        a_flat = prev_ov[c0:c1].reshape(-1)
        b_flat = curr_ov[c0:c1].reshape(-1)
        denom = float(np.linalg.norm(a_flat) * np.linalg.norm(b_flat)) + 1e-12
        corr = float(np.dot(a_flat, b_flat) / denom)
        seam_stats.append({
            "seam": f"w{idx - 1:02d}->w{idx:02d}",
            "overlap_corr": round(corr, 4),
            "prev_ov_rms_db": round(20.0 * math.log10(float(np.sqrt(np.mean(a_flat ** 2)) + 1e-12)), 2),
            "curr_ov_rms_db": round(20.0 * math.log10(float(np.sqrt(np.mean(b_flat ** 2)) + 1e-12)), 2),
        })
        blended = np.concatenate([
            prev_ov[:x0],
            prev_ov[x0:x1] * w_out + curr_ov[x0:x1] * w_in,
            curr_ov[x1:],
        ], axis=0)
        stitched = np.concatenate([stitched[:-overlap_samps], blended, nxt[overlap_samps:]], axis=0)

    out_f32 = np.clip(stitched, -1.0, 1.0).astype(np.float32)
    out_flac = Path(out_flac)
    out_flac.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        tmp_wav = Path(td) / "stitched_32k.wav"
        wavfile.write(str(tmp_wav), AUDIO_SR, out_f32)
        subprocess.check_call([
            "ffmpeg", "-y", "-v", "error", "-i", str(tmp_wav),
            "-c:a", "flac", "-sample_fmt", "s32", "-bits_per_raw_sample", "24",
            str(out_flac),
        ])

    return {
        "out_flac": str(out_flac),
        "n_windows": len(clips),
        "samples_32k": len(out_f32),
        "duration_s": round(len(out_f32) / AUDIO_SR, 4),
        "rem800": len(out_f32) % AUDIO_HOP,
        "seams": seam_stats,
    }


def stitch_pass3_video(
    window_mp4s: list[Path],
    master_audio: Path,
    out_mp4: Path,
    *,
    context_frames: int = 39,
    crf: int = 19,
) -> dict[str, Any]:
    """Trim `context_frames` overlap from Pass-3 windows `1..N-1`, concat cleanly at 24 fps BT.709, and mux `master_audio`."""
    if not window_mp4s:
        raise ValueError("window_mp4s cannot be empty")
    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        trimmed: list[Path] = []
        for i, mp4 in enumerate(window_mp4s):
            dst = td_p / f"seg_{i:03d}.mp4"
            cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(mp4), "-an"]
            if i > 0:
                cmd += ["-vf", f"trim=start_frame={int(context_frames)},setpts=PTS-STARTPTS"]
            cmd += [
                "-r", "24", "-c:v", "libx264", "-preset", "medium", "-crf", str(int(crf)),
                "-pix_fmt", "yuv420p",
                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                str(dst),
            ]
            subprocess.check_call(cmd)
            trimmed.append(dst)
        concat_txt = td_p / "concat.txt"
        concat_txt.write_text("".join(f"file '{p}'\n" for p in trimmed), encoding="utf-8")
        subprocess.check_call([
            "ffmpeg", "-y", "-v", "error",
            "-f", "concat", "-safe", "0", "-i", str(concat_txt),
            "-i", str(master_audio),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "256k",
            "-movflags", "+faststart", "-shortest",
            str(out_mp4),
        ])
    return {"out_mp4": str(out_mp4), "n_windows": len(window_mp4s), "master_audio": str(master_audio)}


def _http_json(url: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def queue_and_wait(graph: dict[str, Any], url: str = DEFAULT_URL) -> tuple[str, dict[str, Any], float]:
    t0 = time.time()
    resp = _http_json(f"{url}/prompt", {"prompt": graph})
    if "prompt_id" not in resp:
        raise RuntimeError(f"ComfyUI rejected prompt: {resp}")
    pid = resp["prompt_id"]
    print(f"Queued prompt_id={pid}", flush=True)
    while True:
        time.sleep(3.0)
        hist = _http_json(f"{url}/history/{pid}")
        if pid in hist:
            item = hist[pid]
            status = item.get("status", {}).get("status_str", "unknown")
            dt = time.time() - t0
            print(f"Finished prompt_id={pid} status={status} elapsed={dt:.1f}s", flush=True)
            if status != "success":
                raise RuntimeError(f"Prompt {pid} failed: {json.dumps(item.get('status', {}), indent=2)}")
            return pid, item, dt


def _load_song_prompts(
    prompts_json: Path | None,
    fallback_p1: str,
    fallback_p2: str,
    fallback_p3: str,
    n_windows: int,
) -> list[dict[str, str]]:
    """Return list of `{pass1, pass2, pass3}` prompt dicts for windows `0..n_windows-1`."""
    if prompts_json is None:
        return [{"pass1": fallback_p1, "pass2": fallback_p2, "pass3": fallback_p3} for _ in range(n_windows)]
    raw = json.loads(Path(prompts_json).read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "windows" in raw:
        items = raw["windows"]
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError(f"prompts-json must be a list or dict with 'windows', got {type(raw).__name__}")
    out: list[dict[str, str]] = []
    for i in range(n_windows):
        entry = items[i] if i < len(items) else items[-1]
        p1 = str(entry.get("pass1", fallback_p1)).strip()
        p2 = str(entry.get("pass2", fallback_p2)).strip()
        p3 = str(entry.get("pass3", p1)).strip()
        out.append({"pass1": p1, "pass2": p2, "pass3": p3})
    return out


def _run_song_mode(args: argparse.Namespace) -> int:
    length = validate_dual_clock_length(args.length)
    context_frames = validate_context_frames(length, args.context_frames)
    out_root = Path(os.environ["H3_OUTPUT_DIR"])
    in_root = Path(os.environ["H3_INPUT_DIR"])
    job_dir = Path(args.job_dir)
    in_dir = in_root / args.input_subdir
    graphs_dir = job_dir / "graphs"
    graphs_dir.mkdir(parents=True, exist_ok=True)
    in_dir.mkdir(parents=True, exist_ok=True)

    if args.stage in ("prepare", "all") and not args.dry_run:
        if not args.source_audio:
            raise ValueError("--source-audio is required for --stage prepare/all")
        plan = prepare_song_track(
            Path(args.source_audio),
            job_dir,
            in_dir,
            segments_spec=args.segments,
            window_frames=length,
            context_frames=context_frames,
        )
        print(json.dumps(plan, indent=2), flush=True)
        if args.stage == "prepare":
            return 0

    plan_path = job_dir / "song_plan.json"
    if not plan_path.is_file():
        raise FileNotFoundError(f"song_plan.json not found at {plan_path}; run --stage prepare first")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    windows = plan["windows"]
    n_windows = len(windows)

    fb_p1 = Path(args.prompt_pass1_file).read_text(encoding="utf-8").strip() if args.prompt_pass1_file else ""
    fb_p2 = Path(args.prompt_pass2_file).read_text(encoding="utf-8").strip() if args.prompt_pass2_file else ""
    fb_p3 = Path(args.prompt_pass3_file).read_text(encoding="utf-8").strip() if args.prompt_pass3_file else fb_p1
    prompts = _load_song_prompts(
        Path(args.prompts_json) if args.prompts_json else None, fb_p1, fb_p2, fb_p3, n_windows
    )

    if args.only_window is not None:
        sel = [int(args.only_window)]
    elif args.windows:
        sel = [int(x) for x in args.windows]
    else:
        sel = list(range(n_windows))
    for wi in sel:
        if not (0 <= wi < n_windows):
            raise ValueError(f"window index {wi} out of range 0..{n_windows - 1}")

    rel_out_base = job_dir.resolve().relative_to(out_root.resolve())
    full_voc_rel = f"{args.input_subdir}/full_voc_32k.wav"
    master_p2_rel = f"{args.input_subdir}/pass2_cover_full.flac"

    def _preflight_write(label: str, g: dict[str, Any]) -> None:
        gp = graphs_dir / f"{label}.json"
        gp.write_text(json.dumps(g, indent=2) + "\n", encoding="utf-8")
        subprocess.check_call([sys.executable, str(REPO / "bench/preflight_graph.py"), str(gp)])
        if args.dry_run:
            print(f"[dry-run] {label} preflight PASS ({len(g)} nodes)", flush=True)

    # Pass 1
    if args.stage in ("pass1", "all"):
        for wi in sel:
            w = windows[wi]
            wname = w["name"]
            w_out = job_dir / "windows" / wname
            w_in = in_dir / "windows" / wname
            w_out.mkdir(parents=True, exist_ok=True)
            w_in.mkdir(parents=True, exist_ok=True)
            prev_v_rel = f"{args.input_subdir}/windows/w{wi - 1:02d}/pass1_video.latent" if wi > 0 else None
            g1 = build_pass1_kinematic_video_graph(
                ref_images=args.ref_images,
                freeze_audio_rel=full_voc_rel,
                prompt=prompts[wi]["pass1"],
                filename_prefix=str(rel_out_base / "raw" / f"{wname}_pass1"),
                width=args.width,
                height=args.height,
                length=length,
                steps=args.steps,
                seed=int(args.seed) + wi,
                start_seconds=float(w["start_s"]),
                context_frames=context_frames,
                previous_video_latent_rel=prev_v_rel,
                save_video_latent_prefix=str(rel_out_base / "raw" / f"{wname}_pass1_video"),
                encode_full_track=True,
                use_pika=bool(args.pass1_pika),
            )
            _preflight_write(f"{wname}_pass1_kinematic", g1)
            if args.dry_run:
                continue
            dst_mp4, dst_in_mp4 = w_out / "pass1_kinematic.mp4", w_in / "pass1_kinematic.mp4"
            dst_lat, dst_in_lat = w_out / "pass1_video.latent", w_in / "pass1_video.latent"
            if args.skip_existing and dst_mp4.is_file() and dst_in_lat.is_file():
                print(f"SKIP {wname} pass1 (existing)", flush=True)
                continue
            _, hist, dt = queue_and_wait(g1, url=args.url)
            vinfo = hist["outputs"]["92_vhs"]["gifs"][0]
            src_mp4 = out_root / vinfo.get("subfolder", "") / vinfo["filename"]
            linfo = hist["outputs"]["93_savev"]["latents"][0]
            src_lat = out_root / linfo.get("subfolder", "") / linfo["filename"]
            shutil.copy2(src_mp4, dst_mp4)
            shutil.copy2(src_mp4, dst_in_mp4)
            shutil.copy2(src_lat, dst_lat)
            shutil.copy2(src_lat, dst_in_lat)
            print(f"READY {wname} pass1: {dst_mp4} + {dst_lat} ({dt:.1f}s)", flush=True)

    # Pass 2
    if args.stage in ("pass2", "all"):
        for wi in sel:
            w = windows[wi]
            wname = w["name"]
            w_out = job_dir / "windows" / wname
            w_in = in_dir / "windows" / wname
            w_out.mkdir(parents=True, exist_ok=True)
            w_in.mkdir(parents=True, exist_ok=True)
            is_inst = bool(w.get("is_instrumental", False))
            use_router = not is_inst
            voc_rel = f"{args.input_subdir}/windows/{wname}/target_voc_32k.wav"
            vlat_rel = f"{args.input_subdir}/windows/{wname}/pass1_video.latent"
            prev_a_rel = f"{args.input_subdir}/windows/w{wi - 1:02d}/pass2_audio.latent" if wi > 0 else None
            g2 = build_pass2_ref_audio_2_cover_graph(
                ref_images=args.ref_images,
                ref_audio_1=args.ref_audio,
                ref_audio_2=voc_rel if use_router else None,
                frozen_video_rel=None,
                frozen_video_latent_rel=vlat_rel,
                prompt=prompts[wi]["pass2"],
                filename_prefix=str(rel_out_base / "raw" / f"{wname}_pass2"),
                width=args.width,
                height=args.height,
                length=length,
                steps=args.steps,
                seed=int(args.seed) + wi,
                use_router=use_router,
                split_block=args.split_block,
                melody_end_percent=args.melody_end_percent,
                melody_clean_level=args.melody_clean_level,
                melody_gain_early=args.melody_gain_early,
                timbre_gain_early=args.timbre_gain_early,
                timbre_gain_late=args.timbre_gain_late,
                previous_audio_latent_rel=prev_a_rel,
                context_audio_steps=int(plan["context_audio_steps"]),
                save_audio_latent_prefix=str(rel_out_base / "raw" / f"{wname}_pass2_audio"),
                use_frozen_video_cache=bool(args.pass2_frozen_cache),
                cache_precision=str(args.pass2_cache_precision),
                cache_refresh_every=int(args.pass2_cache_refresh_every),
            )
            _preflight_write(f"{wname}_pass2_cover_audio", g2)
            if args.dry_run:
                continue
            dst_flac, dst_in_flac = w_out / "pass2_cover_audio.flac", w_in / "pass2_cover_audio.flac"
            dst_alat, dst_in_alat = w_out / "pass2_audio.latent", w_in / "pass2_audio.latent"
            if args.skip_existing and dst_flac.is_file() and dst_in_alat.is_file():
                print(f"SKIP {wname} pass2 (existing)", flush=True)
                continue
            _, hist, dt = queue_and_wait(g2, url=args.url)
            ainfo = hist["outputs"]["96_save"]["audio"][0]
            src_flac = out_root / ainfo.get("subfolder", "") / ainfo["filename"]
            linfo = hist["outputs"]["97_savea"]["latents"][0]
            src_alat = out_root / linfo.get("subfolder", "") / linfo["filename"]
            shutil.copy2(src_flac, dst_flac)
            shutil.copy2(src_flac, dst_in_flac)
            shutil.copy2(src_alat, dst_alat)
            shutil.copy2(src_alat, dst_in_alat)
            print(f"READY {wname} pass2 (router={use_router}): {dst_flac} ({dt:.1f}s)", flush=True)

        if not args.dry_run and sel == list(range(len(sel))):
            flacs = [job_dir / "windows" / f"w{wi:02d}" / "pass2_cover_audio.flac" for wi in sel]
            if all(p.is_file() for p in flacs):
                out_full = job_dir / "pass2_cover_full.flac"
                st_meta = stitch_pass2_audio(flacs, out_full, context_frames=context_frames)
                shutil.copy2(out_full, in_dir / "pass2_cover_full.flac")
                (job_dir / "pass2_stitch_report.json").write_text(json.dumps(st_meta, indent=2) + "\n", encoding="utf-8")
                print(f"STITCHED pass2_cover_full: {json.dumps(st_meta, indent=2)}", flush=True)

    # Pass 3
    if args.stage in ("pass3", "all"):
        for wi in sel:
            w = windows[wi]
            wname = w["name"]
            w_out = job_dir / "windows" / wname
            w_in = in_dir / "windows" / wname
            w_out.mkdir(parents=True, exist_ok=True)
            w_in.mkdir(parents=True, exist_ok=True)
            prev_v_rel = f"{args.input_subdir}/windows/w{wi - 1:02d}/pass3_video.latent" if wi > 0 else None
            g3 = build_pass3_final_video_graph(
                ref_images=args.ref_images,
                pass2_audio_rel=master_p2_rel,
                prompt=prompts[wi]["pass3"],
                filename_prefix=str(rel_out_base / "raw" / f"{wname}_pass3"),
                width=args.width,
                height=args.height,
                length=length,
                steps=args.steps,
                seed=int(args.seed) + wi,
                start_seconds=float(w["start_s"]),
                context_frames=context_frames,
                previous_video_latent_rel=prev_v_rel,
                save_video_latent_prefix=str(rel_out_base / "raw" / f"{wname}_pass3_video"),
                encode_full_track=True,
                use_pika=bool(args.pass3_pika),
            )
            _preflight_write(f"{wname}_pass3_final_video", g3)
            if args.dry_run:
                continue
            dst_mp4 = w_out / "pass3_final_video.mp4"
            dst_lat, dst_in_lat = w_out / "pass3_video.latent", w_in / "pass3_video.latent"
            if args.skip_existing and dst_mp4.is_file() and dst_in_lat.is_file():
                print(f"SKIP {wname} pass3 (existing)", flush=True)
                continue
            _, hist, dt = queue_and_wait(g3, url=args.url)
            vinfo = hist["outputs"]["92_vhs"]["gifs"][0]
            src_mp4 = out_root / vinfo.get("subfolder", "") / vinfo["filename"]
            linfo = hist["outputs"]["93_savev"]["latents"][0]
            src_lat = out_root / linfo.get("subfolder", "") / linfo["filename"]
            shutil.copy2(src_mp4, dst_mp4)
            shutil.copy2(src_lat, dst_lat)
            shutil.copy2(src_lat, dst_in_lat)
            print(f"READY {wname} pass3: {dst_mp4} ({dt:.1f}s)", flush=True)

        if not args.dry_run and sel == list(range(len(sel))):
            mp4s = [job_dir / "windows" / f"w{wi:02d}" / "pass3_final_video.mp4" for wi in sel]
            master_flac = job_dir / "pass2_cover_full.flac"
            if master_flac.is_file() and all(p.is_file() for p in mp4s):
                out_vid = job_dir / "pass3_final_full.mp4"
                v_meta = stitch_pass3_video(mp4s, master_flac, out_vid, context_frames=context_frames)
                print(f"STITCHED pass3_final_full: {json.dumps(v_meta, indent=2)}", flush=True)

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="3-Pass Pure-Base H3 Kinematic AV + Dual-<Audio> Cover CLI")
    parser.add_argument("--mode", choices=["single", "song"], default="single", help="Single window or chained full-song mode")
    parser.add_argument("--job-dir", required=True, help="Output directory under $H3_OUTPUT_DIR (stores media, prompts, graphs)")
    parser.add_argument("--input-subdir", required=True, help="Relative subdirectory under $H3_INPUT_DIR for staged WAV/MP4/latent inputs")
    parser.add_argument("--source-audio", help="Source song path for --stage prepare")
    parser.add_argument("--start-s", type=float, default=0.0, help="Start offset (seconds) in source audio (single mode)")
    parser.add_argument("--segments", help="Optional song-mode segment spec: e.g. '8.5:74.0,gap=2.5,99.25:126.1,tail=1.65'")
    parser.add_argument("--ref-audio", required=True, help="Target performer <Audio 1> path relative to $H3_INPUT_DIR")
    parser.add_argument("--ref-images", nargs="+", required=True, help="Target performer <Picture 1..N> paths relative to $H3_INPUT_DIR")
    parser.add_argument("--prompt-pass1-file", help="Text file containing Pass-1 prompt (required in single mode; fallback in song mode)")
    parser.add_argument("--prompt-pass2-file", help="Text file containing Pass-2 dual-audio prompt")
    parser.add_argument("--prompt-pass3-file", help="Optional text file containing Pass-3 prompt (defaults to Pass-1 prompt)")
    parser.add_argument("--prompts-json", help="Song-mode per-window prompts JSON file (stored in job-dir, never git)")
    parser.add_argument("--stage", choices=["prepare", "pass1", "pass2", "pass3", "all"], default="all")
    parser.add_argument("--length", type=int, default=192)
    parser.add_argument("--context-frames", type=int, default=39, help="Causal overlap frames for song mode (39 or 90)")
    parser.add_argument("--windows", nargs="+", type=int, help="Optional subset of window indices for song mode (e.g. --windows 0 1)")
    parser.add_argument("--only-window", type=int, help="Re-render a single window index in song mode")
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--seed", type=int, default=910427311)
    parser.add_argument("--split-block", type=int, default=38)
    parser.add_argument("--melody-end-percent", type=float, default=0.48)
    parser.add_argument("--melody-clean-level", type=float, default=1.0)
    parser.add_argument("--melody-gain-early", type=float, default=3.0)
    parser.add_argument("--timbre-gain-early", type=float, default=0.25)
    parser.add_argument("--timbre-gain-late", type=float, default=2.5)
    parser.add_argument("--pass1-pika", action="store_true", help="Use 6-step Pika Ref2VA LoRA (lcm + PIKA_MANUAL_SIGMAS) for Pass 1 kinematic driver")
    parser.add_argument("--pass3-pika", action="store_true", help="Use 6-step Pika Ref2VA LoRA (lcm + PIKA_MANUAL_SIGMAS) for Pass 3 final video")
    parser.add_argument("--pass2-frozen-cache", action="store_true", help="Attach MiniMaxH3FrozenVideoCache after AudioRefRouter on Pass 2")
    parser.add_argument("--pass2-cache-precision", choices=["int4", "fp8", "bf16"], default="fp8", help="RAM codec for Pass 2 MiniMaxH3FrozenVideoCache")
    parser.add_argument("--pass2-cache-refresh-every", type=int, default=0, help="Optional extra refresh cadence for Pass 2 cache (0 = rebuild only on layout change)")
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    if args.mode == "song":
        return _run_song_mode(args)

    if not args.prompt_pass1_file or not args.prompt_pass2_file:
        raise ValueError("--prompt-pass1-file and --prompt-pass2-file are required in single mode")

    length = validate_dual_clock_length(args.length)
    out_root = Path(os.environ["H3_OUTPUT_DIR"])
    in_root = Path(os.environ["H3_INPUT_DIR"])
    job_dir = Path(args.job_dir)
    in_dir = in_root / args.input_subdir
    graphs_dir = job_dir / "graphs"
    graphs_dir.mkdir(parents=True, exist_ok=True)
    in_dir.mkdir(parents=True, exist_ok=True)

    rel_out_prefix = str(job_dir.resolve().relative_to(out_root.resolve()) / "raw")
    voc_rel = f"{args.input_subdir}/target_voc_32k.wav"
    kin_rel = f"{args.input_subdir}/pass1_kinematic.mp4"
    p2_aud_rel = f"{args.input_subdir}/pass2_cover_audio.flac"

    prompt_p1 = Path(args.prompt_pass1_file).read_text(encoding="utf-8").strip()
    prompt_p2 = Path(args.prompt_pass2_file).read_text(encoding="utf-8").strip()
    prompt_p3 = Path(args.prompt_pass3_file).read_text(encoding="utf-8").strip() if args.prompt_pass3_file else prompt_p1

    if args.stage in ("prepare", "all") and not args.dry_run:
        if not args.source_audio:
            raise ValueError("--source-audio is required for --stage prepare/all")
        meta = prepare_unshifted_slice(
            Path(args.source_audio), job_dir, in_dir, start_s=args.start_s, length=length
        )
        print(json.dumps(meta, indent=2), flush=True)

    g1 = build_pass1_kinematic_video_graph(
        ref_images=args.ref_images,
        freeze_audio_rel=voc_rel,
        prompt=prompt_p1,
        filename_prefix=f"{rel_out_prefix}/pass1_kinematic",
        width=args.width,
        height=args.height,
        length=length,
        steps=args.steps,
        seed=args.seed,
        use_pika=bool(args.pass1_pika),
    )
    g2 = build_pass2_ref_audio_2_cover_graph(
        ref_images=args.ref_images,
        ref_audio_1=args.ref_audio,
        ref_audio_2=voc_rel,
        frozen_video_rel=kin_rel,
        prompt=prompt_p2,
        filename_prefix=f"{rel_out_prefix}/pass2_cover_audio",
        width=args.width,
        height=args.height,
        length=length,
        steps=args.steps,
        seed=args.seed,
        split_block=args.split_block,
        melody_end_percent=args.melody_end_percent,
        melody_clean_level=args.melody_clean_level,
        melody_gain_early=args.melody_gain_early,
        timbre_gain_early=args.timbre_gain_early,
        timbre_gain_late=args.timbre_gain_late,
        use_frozen_video_cache=bool(args.pass2_frozen_cache),
        cache_precision=str(args.pass2_cache_precision),
        cache_refresh_every=int(args.pass2_cache_refresh_every),
    )
    g3 = build_pass3_final_video_graph(
        ref_images=args.ref_images,
        pass2_audio_rel=p2_aud_rel,
        prompt=prompt_p3,
        filename_prefix=f"{rel_out_prefix}/pass3_final_video",
        width=args.width,
        height=args.height,
        length=length,
        steps=args.steps,
        seed=args.seed,
        use_pika=bool(args.pass3_pika),
    )

    for label, g in (("pass1_kinematic", g1), ("pass2_cover_audio", g2), ("pass3_final_video", g3)):
        gp = graphs_dir / f"{label}.json"
        gp.write_text(json.dumps(g, indent=2) + "\n", encoding="utf-8")
        subprocess.check_call([sys.executable, str(REPO / "bench/preflight_graph.py"), str(gp)])
        if args.dry_run:
            print(f"[dry-run] {label} preflight PASS ({len(g)} nodes)")

    if args.dry_run:
        return 0

    if args.stage in ("pass1", "all"):
        dst_out, dst_in = job_dir / "pass1_kinematic.mp4", in_dir / "pass1_kinematic.mp4"
        if not (args.skip_existing and dst_out.is_file() and dst_in.is_file()):
            _, hist, dt = queue_and_wait(g1, url=args.url)
            vinfo = hist["outputs"]["92_vhs"]["gifs"][0]
            src_mp4 = out_root / vinfo.get("subfolder", "") / vinfo["filename"]
            shutil.copy2(src_mp4, dst_out)
            shutil.copy2(src_mp4, dst_in)
            print(f"READY pass1_kinematic: {dst_out} ({dt:.1f}s)", flush=True)

    if args.stage in ("pass2", "all"):
        dst_out, dst_in = job_dir / "pass2_cover_audio.flac", in_dir / "pass2_cover_audio.flac"
        if not (args.skip_existing and dst_out.is_file() and dst_in.is_file()):
            _, hist, dt = queue_and_wait(g2, url=args.url)
            ainfo = hist["outputs"]["96_save"]["audio"][0]
            src_flac = out_root / ainfo.get("subfolder", "") / ainfo["filename"]
            shutil.copy2(src_flac, dst_out)
            shutil.copy2(src_flac, dst_in)
            print(f"READY pass2_cover_audio: {dst_out} ({dt:.1f}s)", flush=True)

    if args.stage in ("pass3", "all"):
        dst_out = job_dir / "pass3_final_video.mp4"
        if not (args.skip_existing and dst_out.is_file()):
            _, hist, dt = queue_and_wait(g3, url=args.url)
            vinfo = hist["outputs"]["92_vhs"]["gifs"][0]
            src_mp4 = out_root / vinfo.get("subfolder", "") / vinfo["filename"]
            shutil.copy2(src_mp4, dst_out)
            print(f"READY pass3_final_video: {dst_out} ({dt:.1f}s)", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

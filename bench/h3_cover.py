#!/usr/bin/env python3
"""Minimal, zero-preprocessing Pure-H3 Audio-Video Cover Builder.

All audio decoding, 32 kHz bandlimited sinc resampling, mono->stereo duplication,
DC offset removal, `clip_guard`, and DAC hop alignment happen natively inside
ComfyUI core (`LoadAudio`, `TrimAudioDuration`) and our `sglang`-aligned custom
nodes (`MiniMaxH3AppendRefAudio`, `MiniMaxH3EncodeReferences`,
`MiniMaxH3FreezeAudio`, `MiniMaxH3DecodeAudio`) in 32-bit float. No external
`ffmpeg` resampling, gain normalization, `int16` temp WAVs, or stem separation
is run inside `h3_cover.py` (callers may pass `--cover-pack <manifest.json>`
from `bench/prep_audio.py cover-pack` or pass prepared `32 kHz` float32 stems
directly via `--source-audio` / `--pass2-source-audio`).

Pipeline (undistilled Base `euler` `simple`, default 16 steps; never Pika):
  Default (`--mode 2pass`):
    Pass 1 (`Base-16` default, `euler`/`simple`): freezes `source_audio` at
    `source_start_s` (`audio_mask=0.0`) with `<Picture 1..N>` to generate
    cadence-locked `pass1_video.latent` + `pass1_kinematic.mp4`.
    Pass 2 (`Base-16` default, `denoise=1.0`): freezes `pass1_video.latent`
    (`video_mask=0.0`), reopens `audio_mask=1.0`, trims `<Audio 1>` and optional
    `<Audio 2>` (`--pass2-source-audio`, defaulting to `--source-audio`) natively
    with `TrimAudioDuration`, routes via `MiniMaxH3AudioRefRouter` (default
    Regime A release-only all-`1.0` gains, `end_percent=melody_end_percent=0.40`;
    or Regime B `split_block=38` late-block firewall for cross-key pop mixes;
    keep `MiniMaxH3QueryRouter` off on Pass-2 music covers), decodes lossless
    `.flac`, and stream-copies (`-c:v copy`) Pass-1 video with Pass-2 audio into
    `cover_muxed.mp4`.

  Alternative (`--mode 1pass`):
    Single Pure Base Joint AV pass (`video_mask=1.0`, `audio_mask=1.0`, zero
    frozen Pass-1 video), writing `cover_audio_*.flac` and `cover_1pass_*.mp4`.

  Alternative (`--mode dual_channel`):
    1-pass dual-channel audio unfreeze on Pure Base: freezes the mono-mixed
    source guide in one audio channel (`MiniMaxH3FreezeAudioChannel`) through
    `SplitSigmas(step=unfreeze_step)`, splices Stage-1 open-channel `x0` +
    selective noise (`MiniMaxH3UnfreezeAudioChannel`) onto that channel, and
    finishes full stereo sampling + `MiniMaxH3DecodeAudio` in one execution.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "workflows") not in sys.path:
    sys.path.insert(0, str(REPO / "workflows"))

import h3_audio_rules  # noqa: E402
import h3_config  # noqa: E402
import h3_env  # noqa: E402
from h3_prompt_contract import MediaManifest, validate_h3_prompt_mechanics  # noqa: E402
import h3_rules  # noqa: E402

VIDEO_FPS = float(h3_audio_rules.VIDEO_FPS)
MAX_REF2VA_AUDIO_SECONDS = float(h3_audio_rules.REF2VA_MAX_AUDIO_SECONDS)
DEFAULT_WIDTH = 1024
DEFAULT_HEIGHT = 768
DEFAULT_LENGTH = 243  # 10.125 s on 39 + 51m grid
DEFAULT_REF_DUR = 4.750  # 19 * 0.250 s exact on 24 fps, 40 Hz, 32k, 44.1k, 48k
DEFAULT_SEED = 420242
DEFAULT_STEPS = int(h3_config.SAMPLING["steps"])  # 16-step Base euler/simple
DEFAULT_BARE_SOURCE_GAIN_DB = -10.0  # matches dual_channel_cover.py node default for raw masters
DEFAULT_SERVER = "http://127.0.0.1:8188"


def default_unfreeze_step(steps: int = DEFAULT_STEPS) -> int:
    """Default Stage-1 -> Stage-2 unfreeze step (~sigma_a 0.64..0.66 across Base step counts)."""
    s = int(steps)
    if s < 2:
        raise ValueError(f"steps must be >= 2, got {steps!r}")
    # 10/16 -> q=0.375, sigma_a=0.643; 17/28 -> q=0.393, sigma_a=0.660
    return max(1, min(s - 1, int(round(s * 17.0 / 28.0))))


def _pictures_phrase(n: int) -> str:
    if n < 1:
        raise ValueError(f"at least one reference image is required, got {n}")
    labels = [f"<Picture {i}>" for i in range(1, n + 1)]
    if len(labels) == 1:
        return labels[0]
    if len(labels) == 2:
        return f"{labels[0]} and {labels[1]}"
    return ", ".join(labels[:-1]) + f", and {labels[-1]}"


def _format_lyric_text(text: str) -> str:
    """Normalize lyric text inside `<d>[Lang] ...`: strip trailing comma and ensure terminal punctuation."""
    s = text.strip()
    if not s:
        return ""
    s = s.rstrip(",;:")
    if s[-1] not in ".!?":
        s += "."
    return s


def validate_cover_timing(
    *,
    length: int,
    source_start_s: float,
    ref_audio_start_s: float,
    ref_audio_dur_s: float,
    check_audio_budget: bool = True,
) -> float:
    """Enforce H3 dual-clock length, 0.250 s source/ref grid, 24 fps ref start, and <=15 s cap."""
    valid_lengths = h3_rules.chain_lengths()
    if int(length) not in valid_lengths:
        raise ValueError(f"length must be in {valid_lengths}, got {length!r}")
    src_s = float(source_start_s)
    if src_s < 0.0:
        raise ValueError(f"source_start_s must be >= 0, got {source_start_s!r}")
    if not h3_audio_rules.is_five_clock_aligned(src_s):
        raise ValueError(
            f"source_start_s={src_s} must be a multiple of {h3_audio_rules.FIVE_CLOCK_STEP_SECONDS:.3f} s "
            "(exact across Pass-1 40 Hz FreezeAudio snap and Pass-2 sample slicing)"
        )
    ref_s = float(ref_audio_start_s)
    if ref_s < 0.0:
        raise ValueError(f"ref_audio_start_s must be >= 0, got {ref_audio_start_s!r}")
    if not h3_audio_rules.is_frame_aligned(ref_s):
        raise ValueError(
            f"ref_audio_start_s={ref_s} must land on a 24 fps frame boundary (multiple of 1/24 s)"
        )
    dur = float(ref_audio_dur_s)
    if dur <= 0.0:
        raise ValueError(f"ref_audio_dur_s must be > 0, got {ref_audio_dur_s!r}")
    if not h3_audio_rules.is_five_clock_aligned(dur):
        raise ValueError(
            f"ref_audio_dur_s={dur} must be a multiple of {h3_audio_rules.FIVE_CLOCK_STEP_SECONDS:.3f} s "
            "(exact integer across 24 fps, 40 Hz DAC, 32 kHz, 44.1 kHz, and 48 kHz)"
        )
    target_dur = int(length) / VIDEO_FPS
    if check_audio_budget:
        total = dur + target_dur
        if total > MAX_REF2VA_AUDIO_SECONDS + 1e-9:
            raise ValueError(
                f"ref_audio_dur_s ({dur:.3f} s) + target ({target_dur:.3f} s) = {total:.3f} s "
                f"exceeds Ref2VA's {MAX_REF2VA_AUDIO_SECONDS:.1f} s audio budget"
            )
    return target_dur


def build_cover_prompt(
    *,
    pass_kind: str,
    n_pictures: int,
    subject_desc: str,
    scene_desc: str,
    shot1_visual: str,
    shot2_visual: str | None = None,
    lyrics_shot1: str = "",
    lyrics_shot2: str = "",
    language: str = "English",
    length: int = DEFAULT_LENGTH,
    include_audio2: bool = True,
    style_opening: str = "The target video is in a cinematic live performance style.",
    non_diegetic_music: str = "N/A",
    no_lyrics: bool = False,
    closing_action: str = "",
) -> str:
    """Build a minimal `ref2va` prompt verified by `validate_h3_prompt_mechanics`."""
    if pass_kind not in ("pass1", "pass2", "1pass"):
        raise ValueError(f"pass_kind must be 'pass1', 'pass2', or '1pass', got {pass_kind!r}")
    has_shot2_vis = bool(shot2_visual and shot2_visual.strip())
    if pass_kind != "pass1" and not no_lyrics and lyrics_shot2.strip() and not has_shot2_vis:
        raise ValueError("lyrics_shot2 requires shot2_visual so Pass 1 and Pass 2 share the same shot count")
    use_audio_refs = pass_kind != "pass1"
    use_a2 = bool(use_audio_refs and include_audio2)
    pics = _pictures_phrase(n_pictures)
    multi_shot = has_shot2_vis
    appears = "[Shot 1], [Shot 2]" if multi_shot else "[Shot 1]"
    closing = _format_lyric_text(closing_action)

    subj_lines = [f"<Subject 1> is {subject_desc.strip()} from {pics}."]
    if use_audio_refs:
        subj_lines.append(
            "<Audio 1> is the voice-timbre and acoustic accompaniment reference for <Subject 1> (S1)."
        )
        if use_a2:
            subj_lines.append(
                "<Audio 2> is the vocal melody, lyric phrasing, and rhythm reference sung by <Subject 1> (S1)."
            )

    if not use_audio_refs:
        summary = f"[reference generation] <Subject 1> performs in {scene_desc.strip()}."
    elif use_a2:
        summary = (
            f"[reference generation + audio reference] <Subject 1> sings in {scene_desc.strip()}, "
            "using <Audio 1>'s voice timbre and acoustic style to perform <Audio 2>'s vocal melody and lyric phrasing."
        )
    else:
        summary = (
            f"[reference generation + audio reference] <Subject 1> sings in {scene_desc.strip()}, "
            "following <Audio 1>'s voice and musical style."
        )

    ret_lines = [
        f"<Subject 1> (appears in {appears}): fully_preserved - "
        f"<Subject 1>'s appearance from {pics} is retained."
    ]
    if use_audio_refs:
        ret_lines.append(
            "<Audio 1>: reference - <Subject 1> follows <Audio 1>'s voice timbre "
            "and acoustic accompaniment style without copying the original signal."
        )
        if use_a2:
            ret_lines.append(
                "<Audio 2>: reference - <Subject 1> follows <Audio 2>'s vocal melody, "
                "lyric phrasing, and rhythmic delivery without copying the original signal."
            )

    style_line = style_opening.strip().rstrip(".") + "."
    s1_vis = shot1_visual.strip().rstrip(".")
    if not use_audio_refs:
        l1 = _format_lyric_text(lyrics_shot1) if not no_lyrics else ""
        if l1:
            shots = [f"[Shot 1] <Subject 1> (S1) {s1_vis}: <d>[{language}] {l1}</d>"]
            if multi_shot:
                s2_vis = (shot2_visual or "").strip().rstrip(".")
                l2 = _format_lyric_text(lyrics_shot2)
                if l2:
                    shots.append(
                        f"[Shot 2] The shot cuts as <Subject 1> (S1) {s2_vis}. "
                        f"Continuing seamlessly across the cut: <d>[{language}] {l2}</d>"
                    )
                else:
                    shots.append(
                        f"[Shot 2] The shot cuts as <Subject 1> {s2_vis} with lips gently closed as the last note rings out."
                    )
        elif no_lyrics:
            shots = [
                f"[Shot 1] <Subject 1> (S1) {s1_vis}, singing earnestly as his lips follow the vocal line and rest still between phrases."
            ]
            if multi_shot:
                s2_vis = (shot2_visual or "").strip().rstrip(".")
                shots.append(
                    f"[Shot 2] The shot cuts as <Subject 1> (S1) {s2_vis}, continuing to sing cleanly with natural lip articulation."
                )
        else:
            shots = [f"[Shot 1] <Subject 1> {s1_vis}."]
            if multi_shot:
                s2_vis = (shot2_visual or "").strip().rstrip(".")
                shots.append(f"[Shot 2] The shot cuts as <Subject 1> {s2_vis}.")
        if closing:
            shots[-1] = shots[-1] + " " + closing
    else:
        if use_a2:
            cue1 = "Using the voice timbre and acoustic style referenced from <Audio 1> while singing the vocal melody and lyric phrasing from <Audio 2>"
        else:
            cue1 = "Matching <Audio 1>'s voice and musical style"
        if no_lyrics:
            shots = [
                f"[Shot 1] <Subject 1> (S1) {s1_vis}. "
                f"{cue1}, <Subject 1> (S1) sings the vocal line cleanly with natural lip articulation and rests still between phrases."
            ]
            if multi_shot:
                s2_vis = (shot2_visual or "").strip().rstrip(".")
                shots.append(
                    f"[Shot 2] The shot cuts as <Subject 1> (S1) {s2_vis}, continuing to sing seamlessly across the cut."
                )
        else:
            l1 = _format_lyric_text(lyrics_shot1)
            if not l1:
                raise ValueError(f"lyrics_shot1 must be non-empty for {pass_kind}")
            shots = [
                f"[Shot 1] <Subject 1> (S1) {s1_vis}. "
                f"{cue1}: <d>[{language}] {l1}</d>"
            ]
            if multi_shot:
                s2_vis = (shot2_visual or "").strip().rstrip(".")
                l2 = _format_lyric_text(lyrics_shot2)
                if l2:
                    shots.append(
                        f"[Shot 2] The shot cuts as <Subject 1> (S1) {s2_vis}. "
                        f"Continuing seamlessly across the cut: "
                        f"<d>[{language}] {l2}</d>"
                    )
                else:
                    shots.append(
                        f"[Shot 2] The shot cuts as <Subject 1> {s2_vis} with lips gently closed as the last note rings out."
                    )
        if closing:
            shots[-1] = shots[-1] + " " + closing

    prompt = "\n\n".join([
        "subject_definitions:\n" + "\n".join(subj_lines),
        "summary:\n" + summary,
        "retention_analysis:\n" + "\n".join(ret_lines),
        f"detailed_description:\n{style_line}\n" + " ".join(shots),
        "overall_soundscape:\nNatural ambient atmosphere continues throughout the video.",
        f"non_diegetic_music:\n{non_diegetic_music.strip() or 'N/A'}",
    ])

    pic_labels = tuple(f"<Picture {i}>" for i in range(1, n_pictures + 1))
    if not use_audio_refs:
        aud_labels: tuple[str, ...] = ()
    elif use_a2:
        aud_labels = ("<Audio 1>", "<Audio 2>")
    else:
        aud_labels = ("<Audio 1>",)
    manifest = MediaManifest(
        labels=pic_labels + aud_labels,
        pictures=pic_labels,
        audios=aud_labels,
        standalone_audios=aud_labels,
    )
    fails, _warns = validate_h3_prompt_mechanics(
        prompt, mode="ref2va", manifest=manifest, length=length, enforce_min_words=False
    )
    if fails:
        raise ValueError(f"built {pass_kind} prompt failed contract: {fails}")
    return prompt


def build_dual_channel_prompt(
    *,
    n_pictures: int,
    lyrics_shot1: str = "",
    language: str = "English",
    length: int = DEFAULT_LENGTH,
    no_lyrics: bool = False,
) -> str:
    """Build the minimal 6-section `<Picture 1..N> + <Audio 1>` prompt for `--mode dual_channel`."""
    pics = _pictures_phrase(n_pictures)
    l1 = _format_lyric_text(lyrics_shot1) if not no_lyrics else ""
    if not no_lyrics and not l1:
        raise ValueError("lyrics_shot1 must be non-empty unless no_lyrics=True")
    shot_line = (
        f"[Shot 1] <Subject 1> (S1) sings: <d>[{language}] {l1}</d>"
        if l1
        else "[Shot 1] <Subject 1> (S1) sings earnestly with lips following every phrase."
    )
    prompt = "\n\n".join([
        "subject_definitions:\n"
        f"<Subject 1> is the singer from {pics}.\n"
        "<Audio 1> is the voice and music reference for <Subject 1> (S1).",
        "summary:\n"
        "[reference generation + audio reference] <Subject 1> sings, following <Audio 1>.",
        "retention_analysis:\n"
        f"<Subject 1> (appears in [Shot 1]): fully_preserved - <Subject 1>'s appearance from {pics} is retained.\n"
        "<Audio 1>: reference - <Subject 1> follows <Audio 1>.",
        f"detailed_description:\n{shot_line}",
        "overall_soundscape:\nNatural ambient atmosphere continues throughout the shot.",
        "non_diegetic_music:\nN/A",
    ])
    pic_labels = tuple(f"<Picture {i}>" for i in range(1, n_pictures + 1))
    manifest = MediaManifest(
        labels=pic_labels + ("<Audio 1>",),
        pictures=pic_labels,
        audios=("<Audio 1>",),
        standalone_audios=("<Audio 1>",),
    )
    fails, _warns = validate_h3_prompt_mechanics(
        prompt, mode="ref2va", manifest=manifest, length=length, enforce_min_words=False
    )
    if fails:
        raise ValueError(f"built dual_channel prompt failed contract: {fails}")
    return prompt


def _base_backbone_and_refs(
    *,
    ref_images: list[str],
    ref_audios: list[tuple[str, float, float] | tuple[str, float, float, int]] | None,
    width: int,
    height: int,
    length: int,
    use_sol: bool = True,
    attention_backend: str = "comfy kitchen attention",
) -> tuple[dict[str, Any], str]:
    """Assemble undistilled `unet_ref2va` backbone, optional `MiniMaxH3Sol`, and typed `<Picture>` / `<Audio>` chain."""
    if not ref_images:
        raise ValueError("at least one reference image is required")
    if attention_backend not in ("comfy kitchen attention", "pytorch attention"):
        raise ValueError(f"Unsupported attention_backend: {attention_backend!r}")
    g: dict[str, Any] = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": h3_config.MODELS["unet_ref2va"], "weight_dtype": "default"}},
        "2": {"class_type": "MiniMaxH3EncoderLoader", "inputs": {"encoder_name": h3_config.MODELS["clip"], "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": h3_config.MODELS["video_vae"]}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": h3_config.MODELS["audio_vae"]}},
    }
    g["119"] = {"class_type": "MiniMaxH3SigmaShift", "inputs": {"model": ["1", 0], "shift_video": 12.0, "shift_audio": 3.0}}
    g["158"] = {"class_type": "ModelAttentionBackend", "inputs": {"model": ["119", 0], "attention": attention_backend}}
    base_model_node = "158"
    if use_sol:
        g["121"] = {
            "class_type": "MiniMaxH3Sol",
            "inputs": {
                "model": ["158", 0],
                "tau": 1.0,
                "start_percent": 0.2,
                "end_percent": 1.0,
                "min_tokens": 12288,
                "sink_conditioning": "exact_kv_and_all_rows",
                "verbose": True,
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
        base_model_node = "121"

    last_ref: list[Any] | None = None
    for i, img_rel in enumerate(ref_images, start=1):
        ld_id, ap_id = f"15_p{i}", f"50_p{i}"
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

    for j, item in enumerate(ref_audios or (), start=1):
        aud_rel, start_s, dur_s = item[0], item[1], item[2]
        vol_db = int(item[3]) if len(item) >= 4 else 0
        la_id, tr_id, ap_id = f"33_ref{j}", f"43_trim{j}", f"52_ref{j}"
        g[la_id] = {"class_type": "LoadAudio", "inputs": {"audio": aud_rel}}
        g[tr_id] = {
            "class_type": "TrimAudioDuration",
            "inputs": {"audio": [la_id, 0], "start_index": float(start_s), "duration": float(dur_s)},
        }
        aud_src: list[Any] = [tr_id, 0]
        if vol_db != 0:
            vol_id = f"44_vol{j}"
            g[vol_id] = {
                "class_type": "AudioAdjustVolume",
                "inputs": {"audio": aud_src, "volume": int(vol_db)},
            }
            aud_src = [vol_id, 0]
        g[ap_id] = {
            "class_type": "MiniMaxH3AppendRefAudio",
            "inputs": {"audio": aud_src, "references": last_ref},
        }
        last_ref = [ap_id, 0]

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
    return g, base_model_node


def _attach_optional_router(
    g: dict[str, Any],
    *,
    base_model_node: str = "121",
    use_router: bool,
    split_block: int,
    melody_gain_early: float,
    melody_gain_late: float,
    timbre_gain_early: float,
    timbre_gain_late: float,
    melody_end_percent: float,
    end_percent: float | None,
    melody_clean_level: float,
) -> tuple[str, float]:
    eff_end = float(melody_end_percent if end_percent is None else end_percent)
    if not use_router:
        return base_model_node, eff_end
    g["123_ar"] = {
        "class_type": "MiniMaxH3AudioRefRouter",
        "inputs": {
            "model": [base_model_node, 0],
            "melody_source": "ref_audio_2",
            "split_block": int(split_block),
            "melody_gain_early": float(melody_gain_early),
            "melody_gain_late": float(melody_gain_late),
            "timbre_gain_early": float(timbre_gain_early),
            "timbre_gain_late": float(timbre_gain_late),
            "melody_end_percent": float(melody_end_percent),
            "melody_clean_level": float(melody_clean_level),
            "start_percent": 0.0,
            "end_percent": eff_end,
        },
    }
    return "123_ar", eff_end


def build_pass1_graph(
    *,
    ref_images: list[str],
    source_audio: str,
    source_start_s: float,
    prompt: str,
    prefix: str,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    length: int = DEFAULT_LENGTH,
    seed: int = DEFAULT_SEED,
    steps: int = DEFAULT_STEPS,
    use_sol: bool = True,
    attention_backend: str = "comfy kitchen attention",
    source_volume_db: int = 0,
    pass1_query_router: bool = False,
    pass1_audio_key_gain: float = 1.0,
    pass1_audio_value_gain: float = 1.0,
) -> dict[str, Any]:
    """Pass 1: Freeze `source_audio` via `MiniMaxH3FreezeAudio` on Pure Base to generate `pass1_video.latent`."""
    validate_cover_timing(
        length=length,
        source_start_s=source_start_s,
        ref_audio_start_s=0.0,
        ref_audio_dur_s=DEFAULT_REF_DUR,
        check_audio_budget=False,
    )
    g, base_model_node = _base_backbone_and_refs(
        ref_images=ref_images,
        ref_audios=None,
        width=width,
        height=height,
        length=length,
        use_sol=use_sol,
        attention_backend=attention_backend,
    )
    model_node = base_model_node
    if pass1_query_router:
        g["122_qr"] = {
            "class_type": "MiniMaxH3QueryRouter",
            "inputs": {
                "model": [model_node, 0],
                "section_split": "soundscape_to_audio",
                "video_block_band": "all",
                "audio_block_band": "all",
                "start_percent": 0.0,
                "end_percent": 1.0,
            },
        }
        model_node = "122_qr"
    if abs(float(pass1_audio_key_gain) - 1.0) > 1e-6 or abs(float(pass1_audio_value_gain) - 1.0) > 1e-6:
        if attention_backend == "comfy kitchen attention" and not pass1_query_router:
            raise ValueError(
                "pass1_audio_key_gain/value_gain with 'comfy kitchen attention' requires "
                "pass1_query_router=True (or attention_backend='pytorch attention') so kv_scale runs at the attention seam"
            )
        g["124_ag"] = {
            "class_type": "MiniMaxH3AudioAttentionGain",
            "inputs": {
                "model": [model_node, 0],
                "key_gain": float(pass1_audio_key_gain),
                "value_gain": float(pass1_audio_value_gain),
                "start_percent": 0.0,
                "end_percent": 1.0,
                "blocks": "0-29",
                "include_reference_rows": False,
                "mode": "kv_scale",
            },
        }
        model_node = "124_ag"
    g["5_w1"] = {"class_type": "MiniMaxH3PromptOnReferences", "inputs": {"encoded_references": ["132", 0], "prompt": prompt}}
    g["26_w1"] = {"class_type": "MiniMaxH3Preflight", "inputs": {"conditioning": ["5_w1", 0], "samples": ["132", 1]}}
    g["80_aud"] = {"class_type": "LoadAudio", "inputs": {"audio": source_audio}}
    frz_audio_ref: list[Any] = ["80_aud", 0]
    if int(source_volume_db) != 0:
        g["81_vol"] = {
            "class_type": "AudioAdjustVolume",
            "inputs": {"audio": frz_audio_ref, "volume": int(source_volume_db)},
        }
        frz_audio_ref = ["81_vol", 0]
    g["82_frz"] = {
        "class_type": "MiniMaxH3FreezeAudio",
        "inputs": {
            "latent": ["26_w1", 1],
            "audio_vae": ["4", 0],
            "audio": frz_audio_ref,
            "start_seconds": float(source_start_s),
            "audio_mask": 0.0,
            "level": "clip_guard",
        },
    }
    g["85_noise"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}}
    g["86_samp"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}}
    g["87_sig"] = {"class_type": "BasicScheduler", "inputs": {"model": [model_node, 0], "scheduler": "simple", "steps": int(steps), "denoise": 1.0}}
    g["88_guid"] = {"class_type": "BasicGuider", "inputs": {"model": [model_node, 0], "conditioning": ["26_w1", 0]}}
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
    g["93_savev"] = {"class_type": "SaveLatent", "inputs": {"samples": ["90_sep", 0], "filename_prefix": f"{prefix}/pass1_video"}}
    g["91_vdec"] = {"class_type": "VAEDecode", "inputs": {"samples": ["90_sep", 0], "vae": ["3", 0]}}
    g["92_vhs"] = {
        "class_type": "VHS_VideoCombine",
        "inputs": {
            "images": ["91_vdec", 0],
            "audio": ["82_frz", 1],
            "frame_rate": 24,
            "loop_count": 0,
            "filename_prefix": f"{prefix}/pass1_kinematic",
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


def build_pass2_graph(
    *,
    ref_images: list[str],
    ref_audio: str,
    ref_audio_start_s: float,
    ref_audio_dur_s: float,
    source_audio: str,
    source_start_s: float,
    pass1_video_latent: str,
    prompt: str,
    prefix: str,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    length: int = DEFAULT_LENGTH,
    steps: int = DEFAULT_STEPS,
    seed: int = DEFAULT_SEED,
    include_audio2: bool = True,
    use_router: bool = True,
    split_block: int = 38,
    melody_gain_early: float = 1.0,
    melody_gain_late: float = 1.0,
    timbre_gain_early: float = 1.0,
    timbre_gain_late: float = 1.0,
    melody_end_percent: float = 0.40,
    end_percent: float | None = None,
    melody_clean_level: float = 1.0,
    use_sol: bool = True,
    attention_backend: str = "comfy kitchen attention",
    ref1_volume_db: int = 0,
    ref2_volume_db: int = 0,
    preserve_lip_sync: bool = False,
) -> dict[str, Any]:
    """Pass 2: Pure Base native cover audio refinement over frozen Pass-1 video."""
    target_dur = validate_cover_timing(
        length=length,
        source_start_s=source_start_s,
        ref_audio_start_s=ref_audio_start_s,
        ref_audio_dur_s=ref_audio_dur_s,
        check_audio_budget=include_audio2,
    )
    # Give torchaudio sinc resampling a 50 ms trailing margin; MiniMaxH3EncodeReferences caps at exact target_dur.
    src_trim_dur = round(target_dur + h3_audio_rules.RESAMPLE_MARGIN_SECONDS, 4)
    ref_audios: list[tuple[str, float, float] | tuple[str, float, float, int]] = [
        (ref_audio, ref_audio_start_s, ref_audio_dur_s, int(ref1_volume_db))
    ]
    if include_audio2:
        ref_audios.append((source_audio, source_start_s, src_trim_dur, int(ref2_volume_db)))
    eff_use_router = bool(use_router and include_audio2)
    if preserve_lip_sync and eff_use_router:
        gains = (melody_gain_early, melody_gain_late, timbre_gain_early, timbre_gain_late)
        if any(abs(float(g_val) - 1.0) > 1e-6 for g_val in gains):
            raise ValueError(
                "preserve_lip_sync cannot combine with non-1.0 AudioRefRouter gains (both splice Q_aud side-SDPA)"
            )

    g, base_model_node = _base_backbone_and_refs(
        ref_images=ref_images,
        ref_audios=ref_audios,
        width=width,
        height=height,
        length=length,
        use_sol=use_sol,
        attention_backend=attention_backend,
    )
    g["5_w1"] = {"class_type": "MiniMaxH3PromptOnReferences", "inputs": {"encoded_references": ["132", 0], "prompt": prompt}}
    g["26_w1"] = {"class_type": "MiniMaxH3Preflight", "inputs": {"conditioning": ["5_w1", 0], "samples": ["132", 1]}}
    g["72_vlat"] = {"class_type": "LoadLatent", "inputs": {"latent": pass1_video_latent}}
    g["73_sep"] = {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["26_w1", 1]}}
    g["74_cat"] = {"class_type": "LTXVConcatAVLatent", "inputs": {"video_latent": ["72_vlat", 0], "audio_latent": ["73_sep", 1]}}
    g["75_refmask"] = {"class_type": "MiniMaxH3AudioRefineMask", "inputs": {"latent": ["74_cat", 0], "video_mask": 0.0, "audio_mask": 1.0}}
    model_node, _eff_end = _attach_optional_router(
        g,
        base_model_node=base_model_node,
        use_router=eff_use_router,
        split_block=split_block,
        melody_gain_early=melody_gain_early,
        melody_gain_late=melody_gain_late,
        timbre_gain_early=timbre_gain_early,
        timbre_gain_late=timbre_gain_late,
        melody_end_percent=melody_end_percent,
        end_percent=end_percent,
        melody_clean_level=melody_clean_level,
    )
    if preserve_lip_sync:
        g["125_pls"] = {
            "class_type": "MiniMaxH3QueryRouter",
            "inputs": {
                "model": [model_node, 0],
                "section_split": "off",
                "video_block_band": "all",
                "audio_block_band": "all",
                "start_percent": 0.0,
                "end_percent": 1.0,
                "aud_to_vid_gain": 0.0,
                "aud_to_vid_mode": "preserve_lip_sync",
            },
        }
        model_node = "125_pls"
    g["85_noise"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}}
    g["86_samp"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}}
    g["87_sig"] = {"class_type": "BasicScheduler", "inputs": {"model": [model_node, 0], "scheduler": "simple", "steps": int(steps), "denoise": 1.0}}
    g["88_guid"] = {"class_type": "BasicGuider", "inputs": {"model": [model_node, 0], "conditioning": ["26_w1", 0]}}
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
    g["95_dec"] = {"class_type": "MiniMaxH3DecodeAudio", "inputs": {"audio_vae": ["4", 0], "samples": ["89_run", 0], "level": "clip_guard"}}
    g["96_save"] = {"class_type": "SaveAudio", "inputs": {"audio": ["95_dec", 0], "filename_prefix": f"{prefix}/pass2_cover_audio"}}
    return g


def build_1pass_graph(
    *,
    ref_images: list[str],
    ref_audio: str,
    ref_audio_start_s: float,
    ref_audio_dur_s: float,
    source_audio: str,
    source_start_s: float,
    prompt: str,
    prefix: str,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    length: int = DEFAULT_LENGTH,
    steps: int = DEFAULT_STEPS,
    seed: int = DEFAULT_SEED,
    include_audio2: bool = True,
    use_router: bool = True,
    split_block: int = 38,
    melody_gain_early: float = 1.0,
    melody_gain_late: float = 1.0,
    timbre_gain_early: float = 1.0,
    timbre_gain_late: float = 1.0,
    melody_end_percent: float = 0.40,
    end_percent: float | None = None,
    melody_clean_level: float = 1.0,
    use_sol: bool = True,
    attention_backend: str = "comfy kitchen attention",
    ref1_volume_db: int = 0,
    ref2_volume_db: int = 0,
) -> dict[str, Any]:
    """Single-pass Pure Base Joint AV cover (`video_mask=1.0`, `audio_mask=1.0`, zero frozen Pass-1 video)."""
    target_dur = validate_cover_timing(
        length=length,
        source_start_s=source_start_s,
        ref_audio_start_s=ref_audio_start_s,
        ref_audio_dur_s=ref_audio_dur_s,
        check_audio_budget=include_audio2,
    )
    src_trim_dur = round(target_dur + h3_audio_rules.RESAMPLE_MARGIN_SECONDS, 4)
    ref_audios: list[tuple[str, float, float] | tuple[str, float, float, int]] = [
        (ref_audio, ref_audio_start_s, ref_audio_dur_s, int(ref1_volume_db))
    ]
    if include_audio2:
        ref_audios.append((source_audio, source_start_s, src_trim_dur, int(ref2_volume_db)))
    eff_use_router = bool(use_router and include_audio2)

    g, base_model_node = _base_backbone_and_refs(
        ref_images=ref_images,
        ref_audios=ref_audios,
        width=width,
        height=height,
        length=length,
        use_sol=use_sol,
        attention_backend=attention_backend,
    )
    g["5_w1"] = {"class_type": "MiniMaxH3PromptOnReferences", "inputs": {"encoded_references": ["132", 0], "prompt": prompt}}
    g["26_w1"] = {"class_type": "MiniMaxH3Preflight", "inputs": {"conditioning": ["5_w1", 0], "samples": ["132", 1]}}
    model_node, _eff_end = _attach_optional_router(
        g,
        base_model_node=base_model_node,
        use_router=eff_use_router,
        split_block=split_block,
        melody_gain_early=melody_gain_early,
        melody_gain_late=melody_gain_late,
        timbre_gain_early=timbre_gain_early,
        timbre_gain_late=timbre_gain_late,
        melody_end_percent=melody_end_percent,
        end_percent=end_percent,
        melody_clean_level=melody_clean_level,
    )
    g["85_noise"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}}
    g["86_samp"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}}
    g["87_sig"] = {"class_type": "BasicScheduler", "inputs": {"model": [model_node, 0], "scheduler": "simple", "steps": int(steps), "denoise": 1.0}}
    g["88_guid"] = {"class_type": "BasicGuider", "inputs": {"model": [model_node, 0], "conditioning": ["26_w1", 0]}}
    g["89_run"] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {
            "noise": ["85_noise", 0],
            "guider": ["88_guid", 0],
            "sampler": ["86_samp", 0],
            "sigmas": ["87_sig", 0],
            "latent_image": ["26_w1", 1],
        },
    }
    g["90_sep"] = {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["89_run", 0]}}
    g["91_vdec"] = {"class_type": "VAEDecode", "inputs": {"samples": ["90_sep", 0], "vae": ["3", 0]}}
    g["95_dec"] = {"class_type": "MiniMaxH3DecodeAudio", "inputs": {"audio_vae": ["4", 0], "samples": ["90_sep", 1], "level": "clip_guard"}}
    g["96_save"] = {"class_type": "SaveAudio", "inputs": {"audio": ["95_dec", 0], "filename_prefix": f"{prefix}/cover_audio"}}
    g["97_vhs"] = {
        "class_type": "VHS_VideoCombine",
        "inputs": {
            "images": ["91_vdec", 0],
            "audio": ["95_dec", 0],
            "frame_rate": 24,
            "loop_count": 0,
            "filename_prefix": f"{prefix}/cover_1pass",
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


def build_dual_channel_cover_graph(
    *,
    ref_images: list[str],
    ref_audio: str,
    ref_audio_start_s: float,
    ref_audio_dur_s: float,
    source_audio: str,
    source_start_s: float,
    prompt: str,
    prefix: str,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    length: int = DEFAULT_LENGTH,
    steps: int = DEFAULT_STEPS,
    unfreeze_step: int | None = None,
    seed: int = DEFAULT_SEED,
    unfreeze_seed: int | None = None,
    frozen_channel: str = "left",
    source_gain_db: float = DEFAULT_BARE_SOURCE_GAIN_DB,
    mono_mix: bool = True,
    use_sol: bool = True,
    attention_backend: str = "comfy kitchen attention",
    ref1_volume_db: int = 0,
) -> dict[str, Any]:
    """1-pass dual-channel audio unfreeze cover graph (`MiniMaxH3FreezeAudioChannel` -> `MiniMaxH3UnfreezeAudioChannel`)."""
    validate_cover_timing(
        length=length,
        source_start_s=source_start_s,
        ref_audio_start_s=ref_audio_start_s,
        ref_audio_dur_s=ref_audio_dur_s,
        check_audio_budget=False,
    )
    if float(ref_audio_dur_s) > MAX_REF2VA_AUDIO_SECONDS + 1e-9:
        raise ValueError(
            f"ref_audio_dur_s={ref_audio_dur_s:.3f} s exceeds Ref2VA's {MAX_REF2VA_AUDIO_SECONDS:.1f} s audio budget"
        )
    eff_unfreeze_step = default_unfreeze_step(steps) if unfreeze_step is None else int(unfreeze_step)
    if not (1 <= eff_unfreeze_step < int(steps)):
        raise ValueError(f"unfreeze_step={eff_unfreeze_step} must satisfy 1 <= unfreeze_step < steps ({steps})")
    eff_unfreeze_seed = int(seed + 1009) if unfreeze_seed is None else int(unfreeze_seed)

    g, base_model_node = _base_backbone_and_refs(
        ref_images=ref_images,
        ref_audios=[(ref_audio, ref_audio_start_s, ref_audio_dur_s, int(ref1_volume_db))],
        width=width,
        height=height,
        length=length,
        use_sol=use_sol,
        attention_backend=attention_backend,
    )
    g["5_w1"] = {"class_type": "MiniMaxH3PromptOnReferences", "inputs": {"encoded_references": ["132", 0], "prompt": prompt}}
    g["26_w1"] = {"class_type": "MiniMaxH3Preflight", "inputs": {"conditioning": ["5_w1", 0], "samples": ["132", 1]}}
    g["48_src"] = {"class_type": "LoadAudio", "inputs": {"audio": source_audio}}
    g["82_frz"] = {
        "class_type": "MiniMaxH3FreezeAudioChannel",
        "inputs": {
            "latent": ["26_w1", 1],
            "audio_vae": ["4", 0],
            "audio": ["48_src", 0],
            "start_seconds": float(source_start_s),
            "frozen_channel": frozen_channel,
            "gain_db": float(source_gain_db),
            "mono_mix": bool(mono_mix),
            "level": "clip_guard",
        },
    }
    g["85_noise"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}}
    g["86_samp"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}}
    g["87_sig"] = {"class_type": "BasicScheduler", "inputs": {"model": [base_model_node, 0], "scheduler": "simple", "steps": int(steps), "denoise": 1.0}}
    g["84_spl"] = {"class_type": "SplitSigmas", "inputs": {"sigmas": ["87_sig", 0], "step": eff_unfreeze_step}}
    g["88_guid"] = {"class_type": "BasicGuider", "inputs": {"model": [base_model_node, 0], "conditioning": ["26_w1", 0]}}
    g["89_run"] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {
            "noise": ["85_noise", 0],
            "guider": ["88_guid", 0],
            "sampler": ["86_samp", 0],
            "sigmas": ["84_spl", 0],
            "latent_image": ["82_frz", 0],
        },
    }
    g["90_ufrz"] = {
        "class_type": "MiniMaxH3UnfreezeAudioChannel",
        "inputs": {
            "samples": ["89_run", 0],
            "denoised": ["89_run", 1],
            "noise_seed": eff_unfreeze_seed,
            "channel": "from_mask",
        },
    }
    g["91_guid2"] = {"class_type": "BasicGuider", "inputs": {"model": [base_model_node, 0], "conditioning": ["26_w1", 0]}}
    g["92_run2"] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {
            "noise": ["90_ufrz", 1],
            "guider": ["91_guid2", 0],
            "sampler": ["86_samp", 0],
            "sigmas": ["84_spl", 1],
            "latent_image": ["90_ufrz", 0],
        },
    }
    g["93_sep"] = {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["92_run2", 0]}}
    g["94_vdec"] = {"class_type": "VAEDecode", "inputs": {"samples": ["93_sep", 0], "vae": ["3", 0]}}
    g["95_dec"] = {"class_type": "MiniMaxH3DecodeAudio", "inputs": {"audio_vae": ["4", 0], "samples": ["93_sep", 1], "level": "clip_guard"}}
    g["96_save"] = {"class_type": "SaveAudio", "inputs": {"audio": ["95_dec", 0], "filename_prefix": f"{prefix}/cover_audio"}}
    g["97_vhs"] = {
        "class_type": "VHS_VideoCombine",
        "inputs": {
            "images": ["94_vdec", 0],
            "audio": ["95_dec", 0],
            "frame_rate": 24,
            "loop_count": 0,
            "filename_prefix": f"{prefix}/cover_dual_channel",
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


def build_audio_chain_manifest(
    *,
    mode: str,
    ref_audio: str,
    ref_audio_start_s: float,
    ref_audio_dur_s: float,
    source_audio: str,
    source_start_s: float,
    length: int,
    steps: int = DEFAULT_STEPS,
    include_audio2: bool,
    use_router: bool,
    split_block: int,
    melody_gain_early: float,
    melody_gain_late: float,
    timbre_gain_early: float,
    timbre_gain_late: float,
    melody_end_percent: float,
    end_percent: float | None,
    melody_clean_level: float,
    use_sol: bool = True,
    attention_backend: str = "comfy kitchen attention",
    no_lyrics: bool = False,
    pass1_query_router: bool = False,
    pass1_audio_key_gain: float = 1.0,
    pass1_audio_value_gain: float = 1.0,
    preserve_lip_sync: bool = False,
    unfreeze_step: int | None = None,
    frozen_channel: str = "left",
    source_gain_db: float = DEFAULT_BARE_SOURCE_GAIN_DB,
    seed: int = DEFAULT_SEED,
    pass2_source_audio: str | None = None,
    pass2_source_start_s: float | None = None,
    cover_pack: str | None = None,
) -> dict[str, Any]:
    """Explicit upfront manifest of every component touching audio and why."""
    target_dur = int(length) / VIDEO_FPS
    is_dual = mode == "dual_channel"
    eff_unfreeze_step = default_unfreeze_step(steps) if unfreeze_step is None else int(unfreeze_step)
    eff_p2_src = pass2_source_audio if pass2_source_audio else source_audio
    eff_p2_start = float(source_start_s if pass2_source_start_s is None else pass2_source_start_s)
    eff_audio2 = bool(include_audio2 and not is_dual)
    eff_router = bool(use_router and eff_audio2)
    eff_pls = bool(preserve_lip_sync and not is_dual)
    eff_end = float(melody_end_percent if end_percent is None else end_percent)
    gains = (melody_gain_early, melody_gain_late, timbre_gain_early, timbre_gain_late)
    any_bias = eff_router and any(abs(float(g) - 1.0) > 1e-6 for g in gains)
    inputs: list[dict[str, Any]] = [
        {
            "role": "<Audio 1> timbre & style ref",
            "file": ref_audio,
            "loader": "LoadAudio (float32 native sr)",
            "trim": f"TrimAudioDuration(start={ref_audio_start_s}, dur={ref_audio_dur_s})",
            "encode": "MiniMaxH3EncodeReferences: single sinc resample -> 32kHz, DC>0.01 check, clip>1.0->0.999, hop=800 pad",
        }
    ]
    if is_dual:
        inputs.append({
            "role": f"Stage-1 frozen {frozen_channel} channel guide (discarded at step {eff_unfreeze_step})",
            "file": source_audio,
            "loader": "LoadAudio (float32 native sr)",
            "trim": (
                f"MiniMaxH3FreezeAudioChannel(start_seconds={source_start_s}, "
                f"frozen_channel={frozen_channel!r}, gain_db={source_gain_db}, "
                "mono_mix=True, level='clip_guard')"
            ),
            "encode": f"32kHz sinc resample + mono mix + {source_gain_db:+.1f} dB + clip_guard -> AudioVAE ({length}f = {target_dur:.3f}s)",
        })
    elif eff_audio2:
        inputs.append({
            "role": "<Audio 2> melody & timing ref",
            "file": eff_p2_src,
            "loader": "LoadAudio (float32 native sr)",
            "trim": f"TrimAudioDuration(start={eff_p2_start}, dur={round(target_dur + 0.05, 4)})",
            "encode": f"MiniMaxH3EncodeReferences: single sinc resample -> 32kHz, post-resample cap {target_dur:.3f}s ({length}f), hop=800 pad",
        })
    if mode == "2pass":
        latent_mask: Any = {
            "node": "MiniMaxH3AudioRefineMask",
            "video_mask": 0.0,
            "audio_mask": 1.0,
            "purpose": "freeze Pass-1 video, generate Pass-2 audio from scratch",
        }
    elif is_dual:
        latent_mask = {
            "node": "MiniMaxH3FreezeAudioChannel -> MiniMaxH3UnfreezeAudioChannel",
            "stage1": f"steps 0..{eff_unfreeze_step - 1}: video_mask=1.0, {frozen_channel}=0.0, open_channel=1.0",
            "stage2": f"steps {eff_unfreeze_step}..{steps - 1}: noise_mask=None (full stereo open)",
        }
    else:
        latent_mask = f"none (joint 1-pass Base-{steps}: video_mask=1.0, audio_mask=1.0)"
    return {
        "mode": mode,
        "cover_pack": cover_pack,
        "no_lyrics": bool(no_lyrics),
        "external_preprocessing": "none inside h3_cover.py (loads --ref-audio and --source-audio directly via LoadAudio float32)",
        "native_audio_inputs": inputs,
        "pass1_freeze_audio": (
            {
                "node": "MiniMaxH3FreezeAudio",
                "backbone": f"Base-{steps}",
                "file": source_audio,
                "start_seconds": source_start_s,
                "audio_mask": 0.0,
                "level": "clip_guard",
                "query_router_soundscape": bool(pass1_query_router),
                "audio_key_gain": float(pass1_audio_key_gain),
                "audio_value_gain": float(pass1_audio_value_gain),
                "purpose": "generates cadence-locked pass1_video.latent",
            }
            if mode == "2pass"
            else None
        ),
        "dual_channel_unfreeze": (
            {
                "freeze_node": "MiniMaxH3FreezeAudioChannel",
                "unfreeze_node": "MiniMaxH3UnfreezeAudioChannel",
                "frozen_channel": frozen_channel,
                "start_seconds": source_start_s,
                "gain_db": float(source_gain_db),
                "unfreeze_step": eff_unfreeze_step,
                "steps": int(steps),
                "unfreeze_noise_seed": int(seed) + 1009,
            }
            if is_dual
            else None
        ),
        "latent_mask": latent_mask,
        "audio_ref_router": {
            "wired": eff_router,
            "active_window": f"0.0 -> {eff_end:.2f}" if eff_router else "N/A",
            "melody_end_percent": melody_end_percent if eff_router else None,
            "end_percent": eff_end if eff_router else None,
            "post_release_routing_active": bool(eff_router and eff_end > melody_end_percent + 1e-6),
            "split_block": split_block if eff_router else None,
            "melody_gain_early": melody_gain_early if eff_router else None,
            "melody_gain_late": melody_gain_late if eff_router else None,
            "timbre_gain_early": timbre_gain_early if eff_router else None,
            "timbre_gain_late": timbre_gain_late if eff_router else None,
            "melody_clean_level": melody_clean_level if eff_router else None,
            "any_logit_bias_active": any_bias,
            "query_router_wired": eff_pls,
            "aud_to_vid_mode": "preserve_lip_sync" if eff_pls else "stock",
        },
        "attention_backend": attention_backend,
        "sol_attention": (
            {
                "node": "MiniMaxH3Sol",
                "start_percent": 0.2,
                "end_percent": 1.0,
                "dense_blocks": "49",
                "rows_audio_rows": "exact",
                "rows_reference_rows": "exact",
                "steps": steps,
            }
            if use_sol
            else None
        ),
        "audio_decode": {"node": "MiniMaxH3DecodeAudio", "level": "clip_guard", "format": "32kHz stereo float32 -> SaveAudio FLAC"},
        "final_mux": (
            "ffmpeg -c:v copy (Pass-1 MP4) + -c:a aac -b:a 256k (Pass-2 FLAC)"
            if mode == "2pass"
            else "VHS_VideoCombine 24fps H.264 crf=19 + AAC + SaveAudio FLAC"
        ),
    }


_LYRICS_D_RE = re.compile(r"^\s*<d>\s*(?:\[([^\]]+)\]\s*)?(.*?)\s*</d>\s*$", re.S)


def _strip_lyrics_d(lyrics_d: str) -> tuple[str | None, str]:
    """Unwrap `<d>[Language] text</d>` into `(language_or_none, plain_text)`."""
    raw = str(lyrics_d or "").strip()
    if not raw:
        return None, ""
    m = _LYRICS_D_RE.match(raw)
    if m:
        lang = (m.group(1) or "").strip() or None
        return lang, (m.group(2) or "").strip()
    return None, raw


def _slice_comfy_rel(
    item: dict[str, Any],
    *,
    manifest_dir: Path,
    job_slug: str,
    input_root: Path | None,
) -> str:
    """Resolve a `prep_audio.py cover-pack` slice entry to a ComfyUI `$H3_INPUT_DIR`-relative POSIX path."""
    comfy_rel = item.get("comfy_rel")
    if isinstance(comfy_rel, str) and comfy_rel.strip():
        return comfy_rel.strip()
    name = str(item.get("name") or "").strip()
    raw_file = str(item.get("file") or "").strip()
    cand_path: Path | None = None
    if raw_file:
        expanded = Path(os.path.expandvars(raw_file)).expanduser()
        if expanded.is_absolute():
            cand_path = expanded
    if cand_path is None and name:
        cand_path = manifest_dir / name
    if cand_path is not None and input_root is not None:
        try:
            return cand_path.resolve().relative_to(input_root.resolve()).as_posix()
        except Exception:
            pass
    if job_slug and name:
        return f"{job_slug}/{name}"
    if name:
        return name
    raise ValueError(f"cover-pack slice entry missing file/name: {item!r}")


def load_cover_pack(
    manifest_path: str | Path,
    *,
    mode: str,
    prefer_melody_shelf: bool = False,
    input_root: Path | None = None,
) -> dict[str, Any]:
    """Read a `bench/prep_audio.py cover-pack` `manifest.json` into resolved `h3_cover.py` defaults."""
    mp = Path(os.path.expandvars(str(manifest_path))).expanduser()
    if mp.is_dir():
        mp = mp / "manifest.json"
    if not mp.is_file():
        raise FileNotFoundError(f"cover-pack manifest not found: {mp}")
    data = json.loads(mp.read_text(encoding="utf-8"))
    slices = data.get("slices") or {}
    window = data.get("window") or {}
    job_slug = str(data.get("job") or mp.parent.name)
    if input_root is None:
        in_env = os.environ.get("H3_COMFY_INPUT") or os.environ.get("H3_INPUT_DIR")
        input_root = Path(in_env) if in_env else None

    def _rel(key: str) -> str | None:
        entry = slices.get(key)
        if not isinstance(entry, dict):
            return None
        return _slice_comfy_rel(entry, manifest_dir=mp.parent, job_slug=job_slug, input_root=input_root)

    if mode == "dual_channel":
        ref_key = "ref1_long_mix" if isinstance(slices.get("ref1_long_mix"), dict) else "ref1_short_mix"
    else:
        ref_key = "ref1_short_mix" if isinstance(slices.get("ref1_short_mix"), dict) else "ref1_long_mix"
    ref_entry = slices.get(ref_key)
    if not isinstance(ref_entry, dict):
        raise ValueError(f"cover-pack manifest missing {ref_key!r} slice: {mp}")
    ref_audio = _slice_comfy_rel(ref_entry, manifest_dir=mp.parent, job_slug=job_slug, input_root=input_root)
    ref_dur = float(
        ref_entry.get("duration_s")
        or window.get("ref1_long_dur_s" if ref_key == "ref1_long_mix" else "ref1_short_dur_s")
        or DEFAULT_REF_DUR
    )

    melody_keys = (
        ("src_vocals_melody_shelf", "src_melody_guide", "src_vocals_key_matched", "src_vocals_0st", "src_mix_0st")
        if prefer_melody_shelf
        else ("src_melody_guide", "src_vocals_key_matched", "src_vocals_0st", "src_mix_0st")
    )
    melody_audio = next((_rel(k) for k in melody_keys if _rel(k) is not None), None)
    if melody_audio is None:
        raise ValueError(f"cover-pack manifest has no source guide slice: {mp}")

    if mode == "2pass":
        # Pass-1 lip kinematics prefer unshifted full-bandwidth vocals; Pass-2 <Audio 2> takes melody guide.
        pass1_audio = _rel("src_vocals_0st") or _rel("src_mix_0st") or melody_audio
        pass2_audio = melody_audio
    else:
        pass1_audio = melody_audio
        pass2_audio = melody_audio

    length_val = int(window.get("length_frames") or DEFAULT_LENGTH)
    lang, lyrics_plain = _strip_lyrics_d(str(data.get("lyrics_d") or ""))
    rec_gain = float(data.get("recommended_source_gain_db", 0.0))

    return {
        "manifest_path": str(mp),
        "job": job_slug,
        "length": length_val,
        "ref_audio": ref_audio,
        "ref_audio_start_s": 0.0,
        "ref_audio_dur_s": ref_dur,
        "source_audio": pass1_audio,
        "source_start_s": 0.0,
        "pass2_source_audio": pass2_audio,
        "pass2_source_start_s": 0.0,
        "source_gain_db": rec_gain,
        "language": lang,
        "lyrics_shot1": lyrics_plain,
    }


def resolve_cli_cover_args(args: argparse.Namespace) -> argparse.Namespace:
    """Apply `--cover-pack` defaults (with explicit CLI flags winning) and resolve Base step defaults."""
    pack: dict[str, Any] | None = None
    if getattr(args, "cover_pack", None):
        pack = load_cover_pack(
            args.cover_pack,
            mode=args.mode,
            prefer_melody_shelf=bool(getattr(args, "use_melody_shelf", False)),
        )

    def _pick(attr: str, pack_key: str, fallback: Any) -> Any:
        val = getattr(args, attr, None)
        if val is not None:
            return val
        if pack is not None and pack.get(pack_key) is not None:
            return pack[pack_key]
        return fallback

    args.length = int(_pick("length", "length", DEFAULT_LENGTH))
    args.steps = int(args.steps) if getattr(args, "steps", None) is not None else DEFAULT_STEPS
    args.unfreeze_step = (
        int(args.unfreeze_step)
        if getattr(args, "unfreeze_step", None) is not None
        else default_unfreeze_step(args.steps)
    )
    args.ref_audio = _pick("ref_audio", "ref_audio", None)
    args.ref_audio_start_s = _pick("ref_audio_start_s", "ref_audio_start_s", None)
    args.ref_audio_dur_s = float(_pick("ref_audio_dur_s", "ref_audio_dur_s", DEFAULT_REF_DUR))
    args.source_audio = _pick("source_audio", "source_audio", None)
    args.source_start_s = _pick("source_start_s", "source_start_s", None)
    args.pass2_source_audio = _pick("pass2_source_audio", "pass2_source_audio", args.source_audio)
    args.pass2_source_start_s = _pick("pass2_source_start_s", "pass2_source_start_s", args.source_start_s)
    args.source_gain_db = float(_pick("source_gain_db", "source_gain_db", DEFAULT_BARE_SOURCE_GAIN_DB))

    if not getattr(args, "language", None):
        args.language = (pack.get("language") if pack else None) or "English"
    if not (getattr(args, "lyrics_shot1", "") or "").strip() and pack and pack.get("lyrics_shot1"):
        args.lyrics_shot1 = str(pack["lyrics_shot1"])

    missing = [
        flag
        for flag, val in (
            ("--ref-audio", args.ref_audio),
            ("--ref-audio-start-s", args.ref_audio_start_s),
            ("--source-audio", args.source_audio),
            ("--source-start-s", args.source_start_s),
        )
        if val is None
    ]
    if missing:
        raise ValueError(
            f"Missing required audio flags ({', '.join(missing)}); pass them explicitly or provide --cover-pack <manifest.json>"
        )
    args.ref_audio_start_s = float(args.ref_audio_start_s)
    args.source_start_s = float(args.source_start_s)
    args.pass2_source_start_s = float(args.pass2_source_start_s)
    return args


def _warn_bare_dual_channel_level(args: argparse.Namespace) -> None:
    """Warn on bare (non-pack) dual_channel runs if measured RMS + source_gain_db sits outside [-22, -14] dBFS."""
    if args.mode != "dual_channel" or getattr(args, "cover_pack", None):
        return
    bench_dir = Path(__file__).resolve().parent
    if str(bench_dir) not in sys.path:
        sys.path.insert(0, str(bench_dir))
    try:
        import preflight_audio  # noqa: E402

        resolved = preflight_audio.resolve_media_path(args.source_audio)
        if resolved is None:
            return
        rep = preflight_audio.audit_raw_target(
            str(resolved),
            role="freeze_audio",
            start_s=float(args.source_start_s),
            duration_s=float(args.length) / VIDEO_FPS,
            length=int(args.length),
            volume_db=0.0,
        )
        row = (rep.get("rows") or [{}])[0]
        raw_rms = row.get("rms_dbfs")
        if raw_rms is None:
            return
        eff_rms = float(raw_rms) + float(args.source_gain_db)
        if eff_rms < -22.0 or eff_rms > -14.0:
            print(
                f"WARNING: bare dual_channel source_audio ({Path(args.source_audio).name}) measures "
                f"{raw_rms:.1f} dBFS + source_gain_db {args.source_gain_db:+.1f} dB = {eff_rms:.1f} dBFS "
                "(outside [-22, -14] dBFS sweet spot). Use --cover-pack <manifest.json> (sets 0.0 dB "
                "for prep_audio.py slices) or adjust --source-gain-db.",
                file=sys.stderr,
                flush=True,
            )
    except Exception:
        return


def _http_json(url: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body}") from exc


def _submit_and_wait(server: str, graph: dict[str, Any], label: str) -> tuple[dict[str, Any], float]:
    res = _http_json(f"{server}/prompt", {"prompt": graph})
    pid = res["prompt_id"]
    print(f"Queued {label} prompt_id={pid}", flush=True)
    t0 = time.monotonic()
    while True:
        hist = _http_json(f"{server}/history/{pid}")
        if pid in hist:
            entry = hist[pid]
            status = entry.get("status", {})
            if status.get("status_str") != "success":
                raise RuntimeError(f"{label} failed: {json.dumps(status, indent=2)}")
            dt = time.monotonic() - t0
            print(f"Finished {label} prompt_id={pid} elapsed={dt:.1f}s", flush=True)
            return entry, dt
        time.sleep(2.0)


def mux_cover_mp4(video_mp4: Path, audio_flac: Path, out_mp4: Path) -> None:
    """Lossless `-c:v copy` mux of Pass-1 video and Pass-2 FLAC cover audio into MP4 (`256k` AAC)."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-i", str(video_mp4),
        "-i", str(audio_flac),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "256k",
        "-movflags", "+faststart", "-shortest",
        str(out_mp4),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg mux failed: {proc.stderr}")


def _output_path(item: dict[str, Any], out_root: Path) -> Path:
    sub = item.get("subfolder") or ""
    return out_root / sub / item["filename"] if sub else out_root / item["filename"]


def _annotated_output(item: dict[str, Any]) -> str:
    sub = (item.get("subfolder") or "").strip("/")
    rel = f"{sub}/{item['filename']}" if sub else item["filename"]
    return f"{rel} [{item.get('type', 'output')}]"


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Minimal Pure-H3 Base cover generator (16-step euler default; --cover-pack aware).")
    p.add_argument("--job-subdir", required=True, help="Subdirectory under $H3_OUTPUT_DIR/Video/ for outputs & graphs.")
    p.add_argument("--mode", choices=["2pass", "1pass", "dual_channel"], default="2pass", help="2pass, 1pass, or dual_channel unfreeze.")
    p.add_argument("--cover-pack", default=None, help="Optional prep_audio.py cover-pack manifest.json (or dir) auto-wiring ref/source/length/0 dB gain/lyrics.")
    p.add_argument("--use-melody-shelf", action="store_true", help="When --cover-pack contains src_vocals_melody_shelf, select it for Pass-2 <Audio 2> / Stage-1 guide.")
    p.add_argument("--unfreeze-step", type=int, default=None, help="SplitSigmas step where dual_channel unfreezes (default: scaled ~sigma_a 0.64..0.66, e.g. 10 at 16 steps, 17 at 28 steps).")
    p.add_argument("--source-gain-db", type=float, default=None, help="Gain (dB) on frozen channel in dual_channel mode (default: 0.0 with --cover-pack; -10.0 on bare raw masters).")
    p.add_argument("--frozen-channel", choices=["left", "right"], default="left", help="Frozen ear in dual_channel mode.")
    p.add_argument("--ref-images", nargs="+", required=True, help="Comfy input-relative reference images (<Picture 1..N>).")
    p.add_argument("--ref-audio", default=None, help="Comfy input-relative natural-mix <Audio 1> reference audio (optional with --cover-pack).")
    p.add_argument("--ref-audio-start-s", type=float, default=None, help="24 fps frame-aligned start offset in ref_audio (optional with --cover-pack).")
    p.add_argument("--ref-audio-dur-s", type=float, default=None, help="Multiple of 0.250 s; + length/24 <= 15.0 s in 1pass/2pass (or <= 15.0 s solo in dual_channel).")
    p.add_argument("--source-audio", default=None, help="Comfy input-relative source guide audio (Pass 1 FreezeAudio in 2pass; <Audio 2> in 1pass; frozen Stage-1 channel in dual_channel).")
    p.add_argument("--source-start-s", type=float, default=None, help="Multiple of 0.250 s start offset in source_audio (optional with --cover-pack).")
    p.add_argument("--pass2-source-audio", default=None, help="Optional Pass-2 <Audio 2> override in 2pass mode (defaults to --source-audio, or src_melody_guide with --cover-pack).")
    p.add_argument("--pass2-source-start-s", type=float, default=None, help="Optional start offset (s) for --pass2-source-audio (defaults to --source-start-s).")
    p.add_argument("--subject-desc", default="", help="Concise <Subject 1> visual description (required for 1pass/2pass).")
    p.add_argument("--scene-desc", default="", help="Concise performance setting description (required for 1pass/2pass).")
    p.add_argument("--shot1-visual", default="", help="Visual action for [Shot 1] (required for 1pass/2pass).")
    p.add_argument("--shot2-visual", default="", help="Optional visual action for [Shot 2].")
    p.add_argument("--lyrics-shot1", default="", help="Lyrics for [Shot 1] (optional when --cover-pack supplies lyrics_d or --no-lyrics is set).")
    p.add_argument("--lyrics-shot2", default="", help="Optional lyrics for [Shot 2].")
    p.add_argument("--no-lyrics", action="store_true", help="Omit <d> lyric blocks cleanly in both Pass 1 and Pass 2.")
    p.add_argument("--closing-action", default="", help="Optional closing visual sentence after the final sung line.")
    p.add_argument("--language", default=None, help="Spoken/sung language tag inside <d>[Lang] ... (default: from --cover-pack or English).")
    p.add_argument("--non-diegetic-music", default="N/A")
    p.add_argument("--length", type=int, default=None, help=f"Dual-clock 39+51m frame count (default: from --cover-pack or {DEFAULT_LENGTH}).")
    p.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    p.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--steps", type=int, default=None, help=f"Undistilled Base euler step count (default: {DEFAULT_STEPS}; 28 also supported).")
    p.add_argument("--pass1-query-router", action="store_true", help="Wire MiniMaxH3QueryRouter(soundscape_to_audio) on Pass 1.")
    p.add_argument("--pass1-audio-key-gain", type=float, default=1.0, help="[DEPRECATED / FLASH RISK on comfy kitchen] Pass-1 MiniMaxH3AudioAttentionGain(blocks=0-29) key_gain.")
    p.add_argument("--pass1-audio-value-gain", type=float, default=1.0, help="[DEPRECATED / FLASH RISK on comfy kitchen] Pass-1 MiniMaxH3AudioAttentionGain(blocks=0-29) value_gain.")
    p.add_argument("--preserve-lip-sync", action="store_true", help="[DEPRECATED ON MUSIC COVERS] Wire MiniMaxH3QueryRouter(preserve_lip_sync) on Pass 2; 0.88%% open mass gets drowned out by <Audio 1> music refs.")
    p.add_argument("--no-sol", action="store_true", help="Disable MiniMaxH3Sol sparse attention (run dense attention).")
    p.add_argument(
        "--attention-backend",
        choices=["comfy kitchen attention", "pytorch attention"],
        default="comfy kitchen attention",
        help="ModelAttentionBackend implementation.",
    )
    p.add_argument("--pass1-latent", default="", help="Optional annotated LoadLatent path to skip Pass 1.")
    p.add_argument("--pass1-video", default="", help="Optional existing pass1_kinematic.mp4 path for final muxing.")
    p.add_argument("--no-router", action="store_true", help="Do not wire MiniMaxH3AudioRefRouter at all.")
    p.add_argument("--no-audio2", action="store_true", help="Omit <Audio 2> source song (timbre-only ceiling control).")
    p.add_argument("--split-block", type=int, default=38)
    p.add_argument("--melody-gain-early", type=float, default=1.0)
    p.add_argument("--melody-gain-late", type=float, default=1.0)
    p.add_argument("--timbre-gain-early", type=float, default=1.0)
    p.add_argument("--timbre-gain-late", type=float, default=1.0)
    p.add_argument("--melody-end-percent", type=float, default=0.40)
    p.add_argument("--end-percent", type=float, default=None, help="Router end_percent (defaults to melody_end_percent).")
    p.add_argument("--melody-clean-level", type=float, default=1.0)
    p.add_argument("--source-volume-db", type=int, default=0, help="Optional float32 AudioAdjustVolume gain (dB) on Pass-1 FreezeAudio.")
    p.add_argument("--ref1-volume-db", type=int, default=0, help="Optional float32 AudioAdjustVolume gain (dB) on <Audio 1>.")
    p.add_argument("--ref2-volume-db", type=int, default=0, help="Optional float32 AudioAdjustVolume gain (dB) on <Audio 2>.")
    p.add_argument("--skip-audio-preflight", action="store_true", help="Skip automatic bench/preflight_audio.py check.")
    p.add_argument("--server", default=DEFAULT_SERVER)
    p.add_argument("--dry-run", action="store_true", help="Write graphs & prompts without calling ComfyUI.")
    return p.parse_args(argv)


def _run_preflight_graphs(paths: list[Path], out_json: Path | None = None) -> None:
    bench_dir = Path(__file__).resolve().parent
    if str(bench_dir) not in sys.path:
        sys.path.insert(0, str(bench_dir))
    import preflight_audio  # noqa: E402
    import preflight_transform  # noqa: E402

    for p in paths:
        raw = json.loads(p.read_text())
        print(preflight_transform.format_transform_report(preflight_transform.inspect_graph(raw, label=str(p))), flush=True)
    if out_json is not None:
        argv = []
        for p in paths:
            argv.extend(["--graph", str(p)])
        argv.extend(["--json", str(out_json)])
        preflight_audio.run_preflight(argv)


def _run_preflight_output(audio_path: Path, *, length: int, out_json: Path | None = None, muxed_path: Path | None = None) -> None:
    bench_dir = Path(__file__).resolve().parent
    if str(bench_dir) not in sys.path:
        sys.path.insert(0, str(bench_dir))
    import preflight_audio  # noqa: E402
    import preflight_transform  # noqa: E402

    argv = [str(audio_path), "--role", "output", "--length", str(int(length))]
    if out_json is not None:
        argv.extend(["--json", str(out_json)])
    _rc, _reps, text = preflight_audio.run_preflight(argv)
    print(text, flush=True)
    if muxed_path is not None and muxed_path.is_file():
        print(
            preflight_transform.format_transform_report(
                preflight_transform.inspect_media_file(str(muxed_path), role="output", length=length)
            ),
            flush=True,
        )


def main(argv: list[str] | None = None) -> int:
    h3_env.load()
    args = resolve_cli_cover_args(_parse_args(argv))
    out_dir_env = os.environ.get("H3_COMFY_OUTPUT") or os.environ.get("H3_OUTPUT_DIR")
    if not out_dir_env:
        raise RuntimeError("H3_OUTPUT_DIR / H3_COMFY_OUTPUT not set (load h3.env)")
    comfy_out = Path(out_dir_env)
    sub = args.job_subdir.strip("/")
    prefix = f"Video/{sub}"
    job_dir = comfy_out / prefix
    job_dir.mkdir(parents=True, exist_ok=True)

    include_audio2 = not bool(args.no_audio2)
    use_router = not bool(args.no_router) and include_audio2
    use_sol = not bool(args.no_sol)
    if args.preserve_lip_sync and args.mode != "dual_channel":
        print(
            "WARNING: --preserve-lip-sync seals 99.64% of Q_aud->K_vid heads and gets drowned out by <Audio 1> "
            "music refs on Pass-2 music covers; omit it unless running a diagnostic ablation.",
            file=sys.stderr,
        )
    if abs(float(args.pass1_audio_key_gain) - 1.0) > 1e-6 or abs(float(args.pass1_audio_value_gain) - 1.0) > 1e-6:
        print(
            "WARNING: Pass-1 MiniMaxH3AudioAttentionGain induces 17*k luma flashes on comfy kitchen attention; "
            "use MiniMaxH3ArticulationRouter (ARTIC_9) instead.",
            file=sys.stderr,
        )
    _warn_bare_dual_channel_level(args)
    if args.mode != "dual_channel" and not (args.subject_desc.strip() and args.scene_desc.strip() and args.shot1_visual.strip()):
        raise ValueError("--subject-desc, --scene-desc, and --shot1-visual are required for 1pass/2pass")
    if not args.no_lyrics and not args.lyrics_shot1.strip():
        raise ValueError("--lyrics-shot1 is required unless --no-lyrics is set (or --cover-pack supplies lyrics_d)")

    manifest = build_audio_chain_manifest(
        mode=args.mode,
        ref_audio=args.ref_audio,
        ref_audio_start_s=args.ref_audio_start_s,
        ref_audio_dur_s=args.ref_audio_dur_s,
        source_audio=args.source_audio,
        source_start_s=args.source_start_s,
        length=args.length,
        steps=args.steps,
        include_audio2=include_audio2,
        use_router=use_router,
        split_block=args.split_block,
        melody_gain_early=args.melody_gain_early,
        melody_gain_late=args.melody_gain_late,
        timbre_gain_early=args.timbre_gain_early,
        timbre_gain_late=args.timbre_gain_late,
        melody_end_percent=args.melody_end_percent,
        end_percent=args.end_percent,
        melody_clean_level=args.melody_clean_level,
        use_sol=use_sol,
        attention_backend=args.attention_backend,
        no_lyrics=bool(args.no_lyrics),
        pass1_query_router=bool(args.pass1_query_router),
        pass1_audio_key_gain=float(args.pass1_audio_key_gain),
        pass1_audio_value_gain=float(args.pass1_audio_value_gain),
        preserve_lip_sync=bool(args.preserve_lip_sync),
        unfreeze_step=args.unfreeze_step,
        frozen_channel=args.frozen_channel,
        source_gain_db=args.source_gain_db,
        seed=args.seed,
        pass2_source_audio=args.pass2_source_audio,
        pass2_source_start_s=args.pass2_source_start_s,
        cover_pack=args.cover_pack,
    )
    (job_dir / "audio_chain_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print("AUDIO CHAIN MANIFEST:\n" + json.dumps(manifest, indent=2), flush=True)

    if args.mode == "dual_channel":
        dc_prompt = build_dual_channel_prompt(
            n_pictures=len(args.ref_images),
            lyrics_shot1=args.lyrics_shot1,
            language=args.language,
            length=args.length,
            no_lyrics=bool(args.no_lyrics),
        )
        (job_dir / "prompts.json").write_text(
            json.dumps({"dual_channel": dc_prompt}, indent=2) + "\n", encoding="utf-8"
        )
        gdc = build_dual_channel_cover_graph(
            ref_images=args.ref_images,
            ref_audio=args.ref_audio,
            ref_audio_start_s=args.ref_audio_start_s,
            ref_audio_dur_s=args.ref_audio_dur_s,
            source_audio=args.source_audio,
            source_start_s=args.source_start_s,
            prompt=dc_prompt,
            prefix=prefix,
            width=args.width,
            height=args.height,
            length=args.length,
            steps=args.steps,
            unfreeze_step=args.unfreeze_step,
            seed=args.seed,
            frozen_channel=args.frozen_channel,
            source_gain_db=args.source_gain_db,
            use_sol=use_sol,
            attention_backend=args.attention_backend,
            ref1_volume_db=args.ref1_volume_db,
        )
        gdc_path = job_dir / "dual_channel_graph.json"
        gdc_path.write_text(json.dumps(gdc, indent=2) + "\n", encoding="utf-8")
        if not args.skip_audio_preflight:
            _run_preflight_graphs([gdc_path], out_json=job_dir / "audio_preflight_in.json")
        if args.dry_run:
            print(f"DRY RUN wrote {gdc_path}")
            return 0
        hdc, _ = _submit_and_wait(args.server, gdc, "dual_channel")
        outs = hdc.get("outputs", {})
        aud_item = outs["96_save"]["audio"][0]
        cover_flac = _output_path(aud_item, comfy_out)
        print(f"READY cover_audio: {cover_flac}")
        gifs = outs.get("97_vhs", {}).get("gifs") or []
        cover_mp4 = _output_path(gifs[0], comfy_out) if gifs else None
        if cover_mp4 is not None:
            print(f"READY cover_dual_channel_mp4: {cover_mp4}")
        if not args.skip_audio_preflight:
            _run_preflight_output(cover_flac, length=args.length, out_json=job_dir / "audio_preflight_out.json", muxed_path=cover_mp4)
        return 0

    if args.mode == "1pass":
        p1p_prompt = build_cover_prompt(
            pass_kind="1pass",
            n_pictures=len(args.ref_images),
            subject_desc=args.subject_desc,
            scene_desc=args.scene_desc,
            shot1_visual=args.shot1_visual,
            shot2_visual=args.shot2_visual or None,
            lyrics_shot1=args.lyrics_shot1,
            lyrics_shot2=args.lyrics_shot2,
            language=args.language,
            length=args.length,
            include_audio2=include_audio2,
            non_diegetic_music=args.non_diegetic_music,
            no_lyrics=bool(args.no_lyrics),
            closing_action=args.closing_action,
        )
        (job_dir / "prompts.json").write_text(
            json.dumps({"1pass": p1p_prompt}, indent=2) + "\n", encoding="utf-8"
        )
        g1p = build_1pass_graph(
            ref_images=args.ref_images,
            ref_audio=args.ref_audio,
            ref_audio_start_s=args.ref_audio_start_s,
            ref_audio_dur_s=args.ref_audio_dur_s,
            source_audio=args.source_audio,
            source_start_s=args.source_start_s,
            prompt=p1p_prompt,
            prefix=prefix,
            width=args.width,
            height=args.height,
            length=args.length,
            steps=args.steps,
            seed=args.seed,
            include_audio2=include_audio2,
            use_router=use_router,
            split_block=args.split_block,
            melody_gain_early=args.melody_gain_early,
            melody_gain_late=args.melody_gain_late,
            timbre_gain_early=args.timbre_gain_early,
            timbre_gain_late=args.timbre_gain_late,
            melody_end_percent=args.melody_end_percent,
            end_percent=args.end_percent,
            melody_clean_level=args.melody_clean_level,
            use_sol=use_sol,
            attention_backend=args.attention_backend,
            ref1_volume_db=args.ref1_volume_db,
            ref2_volume_db=args.ref2_volume_db,
        )
        g1p_path = job_dir / "1pass_graph.json"
        g1p_path.write_text(json.dumps(g1p, indent=2) + "\n", encoding="utf-8")
        if not args.skip_audio_preflight:
            _run_preflight_graphs([g1p_path], out_json=job_dir / "audio_preflight_in.json")
        if args.dry_run:
            print(f"DRY RUN wrote {g1p_path}")
            return 0
        h1p, _ = _submit_and_wait(args.server, g1p, "1pass")
        outs = h1p.get("outputs", {})
        aud_item = outs["96_save"]["audio"][0]
        cover_flac = _output_path(aud_item, comfy_out)
        print(f"READY cover_audio: {cover_flac}")
        if not args.skip_audio_preflight:
            _run_preflight_output(cover_flac, length=args.length, out_json=job_dir / "audio_preflight_out.json")
        gifs = outs.get("97_vhs", {}).get("gifs") or []
        if gifs:
            print(f"READY cover_1pass_mp4: {_output_path(gifs[0], comfy_out)}")
        return 0

    p1_prompt = build_cover_prompt(
        pass_kind="pass1",
        n_pictures=len(args.ref_images),
        subject_desc=args.subject_desc,
        scene_desc=args.scene_desc,
        shot1_visual=args.shot1_visual,
        shot2_visual=args.shot2_visual or None,
        lyrics_shot1=args.lyrics_shot1,
        lyrics_shot2=args.lyrics_shot2,
        language=args.language,
        length=args.length,
        non_diegetic_music=args.non_diegetic_music,
        no_lyrics=bool(args.no_lyrics),
        closing_action=args.closing_action,
    )
    p2_prompt = build_cover_prompt(
        pass_kind="pass2",
        n_pictures=len(args.ref_images),
        subject_desc=args.subject_desc,
        scene_desc=args.scene_desc,
        shot1_visual=args.shot1_visual,
        shot2_visual=args.shot2_visual or None,
        lyrics_shot1=args.lyrics_shot1,
        lyrics_shot2=args.lyrics_shot2,
        language=args.language,
        length=args.length,
        include_audio2=include_audio2,
        non_diegetic_music=args.non_diegetic_music,
        no_lyrics=bool(args.no_lyrics),
        closing_action=args.closing_action,
    )
    (job_dir / "prompts.json").write_text(
        json.dumps({"pass1": p1_prompt, "pass2": p2_prompt}, indent=2) + "\n",
        encoding="utf-8",
    )

    p1_graph = build_pass1_graph(
        ref_images=args.ref_images,
        source_audio=args.source_audio,
        source_start_s=args.source_start_s,
        prompt=p1_prompt,
        prefix=prefix,
        width=args.width,
        height=args.height,
        length=args.length,
        seed=args.seed,
        steps=args.steps,
        use_sol=use_sol,
        attention_backend=args.attention_backend,
        source_volume_db=args.source_volume_db,
        pass1_query_router=bool(args.pass1_query_router),
        pass1_audio_key_gain=float(args.pass1_audio_key_gain),
        pass1_audio_value_gain=float(args.pass1_audio_value_gain),
    )
    p1_path = job_dir / "pass1_graph.json"
    p1_path.write_text(json.dumps(p1_graph, indent=2) + "\n", encoding="utf-8")

    p1_latent_arg = args.pass1_latent or f"{prefix}/pass1_video_00001_.latent [output]"
    p2_graph = build_pass2_graph(
        ref_images=args.ref_images,
        ref_audio=args.ref_audio,
        ref_audio_start_s=args.ref_audio_start_s,
        ref_audio_dur_s=args.ref_audio_dur_s,
        source_audio=args.pass2_source_audio,
        source_start_s=args.pass2_source_start_s,
        pass1_video_latent=p1_latent_arg,
        prompt=p2_prompt,
        prefix=prefix,
        width=args.width,
        height=args.height,
        length=args.length,
        steps=args.steps,
        seed=args.seed,
        include_audio2=include_audio2,
        use_router=use_router,
        split_block=args.split_block,
        melody_gain_early=args.melody_gain_early,
        melody_gain_late=args.melody_gain_late,
        timbre_gain_early=args.timbre_gain_early,
        timbre_gain_late=args.timbre_gain_late,
        melody_end_percent=args.melody_end_percent,
        end_percent=args.end_percent,
        melody_clean_level=args.melody_clean_level,
        use_sol=use_sol,
        attention_backend=args.attention_backend,
        ref1_volume_db=args.ref1_volume_db,
        ref2_volume_db=args.ref2_volume_db,
        preserve_lip_sync=bool(args.preserve_lip_sync),
    )
    p2_path = job_dir / "pass2_graph.json"
    p2_path.write_text(json.dumps(p2_graph, indent=2) + "\n", encoding="utf-8")
    if not args.skip_audio_preflight:
        _run_preflight_graphs([p1_path, p2_path], out_json=job_dir / "audio_preflight_in.json")
    if args.dry_run:
        print(f"DRY RUN wrote {p1_path} and {p2_path}")
        return 0

    pass1_video_mp4 = Path(args.pass1_video) if args.pass1_video else None
    if not args.pass1_latent:
        h1, _ = _submit_and_wait(args.server, p1_graph, "pass1")
        outs1 = h1.get("outputs", {})
        p1_latent_arg = _annotated_output(outs1["93_savev"]["latents"][0])
        p2_graph["72_vlat"]["inputs"]["latent"] = p1_latent_arg
        p2_path.write_text(json.dumps(p2_graph, indent=2) + "\n", encoding="utf-8")
        gifs = outs1.get("92_vhs", {}).get("gifs") or []
        if gifs:
            pass1_video_mp4 = _output_path(gifs[0], comfy_out)

    h2, _ = _submit_and_wait(args.server, p2_graph, "pass2")
    aud_item = h2["outputs"]["96_save"]["audio"][0]
    pass2_flac = _output_path(aud_item, comfy_out)
    print(f"READY pass2_cover_audio: {pass2_flac}")
    if pass1_video_mp4 is not None and pass1_video_mp4.is_file():
        mux_out = job_dir / "cover_muxed.mp4"
        mux_cover_mp4(pass1_video_mp4, pass2_flac, mux_out)
        print(f"READY cover_muxed: {mux_out}")
        if not args.skip_audio_preflight:
            _run_preflight_output(pass2_flac, length=args.length, out_json=job_dir / "audio_preflight_out.json", muxed_path=mux_out)
    elif not args.skip_audio_preflight:
        _run_preflight_output(pass2_flac, length=args.length, out_json=job_dir / "audio_preflight_out.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

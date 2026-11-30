#!/usr/bin/env python3
"""Minimal, zero-preprocessing 2-Pass Pure-H3 Audio-Video Cover Builder.

All audio decoding, 32 kHz bandlimited sinc resampling, mono->stereo duplication,
DC offset removal, `clip_guard`, and DAC hop alignment happen natively inside
ComfyUI core (`LoadAudio`, `TrimAudioDuration`) and our `sglang`-aligned custom
nodes (`MiniMaxH3AppendRefAudio`, `MiniMaxH3EncodeReferences`,
`MiniMaxH3FreezeAudio`, `MiniMaxH3DecodeAudio`) in 32-bit float. No external
`ffmpeg` resampling, gain normalization, `int16` temp WAVs, or `MelBand-RoFormer`
stem separation is ever run.

Pipeline:
  Pass 1 (`Pika-6` default or `Base-28`): freezes raw `source_audio` at
  `source_start_s` (`audio_mask=0.0`) with `<Picture 1..N>` to generate
  cadence-locked `pass1_video.latent` + `pass1_kinematic.mp4`.

  Pass 2 (`Base-28` undistilled): freezes `pass1_video.latent` (`video_mask=0.0`),
  reopens `audio_mask=1.0`, trims raw `<Audio 1>` (target performer/style) and
  raw `<Audio 2>` (source melody) natively with `TrimAudioDuration`, routes via
  `MiniMaxH3AudioRefRouter` (`melody_clean_level=1.0`, `timbre_gain_late=2.5`,
  zero `MiniMaxH3QueryRouter`), decodes lossless `.flac`, and stream-copies
  (`-c:v copy`) the Pass-1 video with Pass-2 audio into `cover_muxed.mp4`.
"""

from __future__ import annotations

import argparse
import json
import os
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

import h3_config  # noqa: E402
import h3_env  # noqa: E402
from h3_prompt_contract import MediaManifest, validate_h3_prompt_mechanics  # noqa: E402
import h3_rules  # noqa: E402

VIDEO_FPS = 24.0
MAX_REF2VA_AUDIO_SECONDS = 15.0
DEFAULT_WIDTH = 1024
DEFAULT_HEIGHT = 768
DEFAULT_LENGTH = 243  # 10.125 s on 39 + 51m grid
DEFAULT_REF_DUR = 4.750  # 19 * 0.250 s exact on 24 fps, 40 Hz, 32k, 44.1k, 48k
DEFAULT_SEED = 420242
DEFAULT_SERVER = "http://127.0.0.1:8188"


def _pictures_phrase(n: int) -> str:
    if n < 1:
        raise ValueError(f"at least one reference image is required, got {n}")
    labels = [f"<Picture {i}>" for i in range(1, n + 1)]
    if len(labels) == 1:
        return labels[0]
    if len(labels) == 2:
        return f"{labels[0]} and {labels[1]}"
    return ", ".join(labels[:-1]) + f", and {labels[-1]}"


def validate_cover_timing(
    *,
    length: int,
    source_start_s: float,
    ref_audio_start_s: float,
    ref_audio_dur_s: float,
) -> float:
    """Enforce H3 dual-clock length, 24 fps starts, 0.250 s 5-clock ref grid, and <=15 s cap."""
    valid_lengths = h3_rules.chain_lengths()
    if int(length) not in valid_lengths:
        raise ValueError(f"length must be in {valid_lengths}, got {length!r}")
    for name, val in (
        ("source_start_s", source_start_s),
        ("ref_audio_start_s", ref_audio_start_s),
    ):
        if float(val) < 0.0:
            raise ValueError(f"{name} must be >= 0, got {val!r}")
        frames = float(val) * VIDEO_FPS
        if abs(frames - round(frames)) > 1e-4:
            raise ValueError(
                f"{name}={val} must land on a 24 fps frame boundary (multiple of 1/24 s)"
            )
    dur = float(ref_audio_dur_s)
    if dur <= 0.0:
        raise ValueError(f"ref_audio_dur_s must be > 0, got {ref_audio_dur_s!r}")
    quarters = dur * 4.0
    if abs(quarters - round(quarters)) > 1e-6:
        raise ValueError(
            f"ref_audio_dur_s={dur} must be a multiple of 0.250 s "
            "(exact integer across 24 fps, 40 Hz DAC, 32 kHz, 44.1 kHz, and 48 kHz)"
        )
    target_dur = int(length) / VIDEO_FPS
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
) -> str:
    """Build a minimal `fun`-style `ref2va` prompt verified by `validate_h3_prompt_mechanics`."""
    if pass_kind not in ("pass1", "pass2"):
        raise ValueError(f"pass_kind must be 'pass1' or 'pass2', got {pass_kind!r}")
    pics = _pictures_phrase(n_pictures)
    multi_shot = bool(shot2_visual and shot2_visual.strip()) or (
        pass_kind == "pass2" and bool(lyrics_shot2.strip())
    )
    appears = "[Shot 1], [Shot 2]" if multi_shot else "[Shot 1]"

    subj_lines = [f"<Subject 1> is {subject_desc.strip()} from {pics}."]
    if pass_kind == "pass2":
        subj_lines.append(
            "<Audio 1> is the voice-timbre and musical accompaniment reference for <Subject 1> (S1)."
        )
        subj_lines.append("<Audio 2> is the melody and vocal phrasing guide.")

    if pass_kind == "pass1":
        summary = f"[reference generation] <Subject 1> performs in {scene_desc.strip()}."
    else:
        summary = (
            f"[reference generation + audio reference] <Subject 1> sings in {scene_desc.strip()}, "
            "following <Audio 1>'s voice and musical style and <Audio 2>'s melody."
        )

    ret_lines = [
        f"<Subject 1> (appears in {appears}): fully_preserved - "
        f"<Subject 1>'s appearance from {pics} is retained."
    ]
    if pass_kind == "pass2":
        ret_lines.append(
            "<Audio 1>: reference - <Subject 1> follows <Audio 1>'s voice timbre "
            "and musical accompaniment style without copying the original signal."
        )
        ret_lines.append(
            "<Audio 2>: reference - <Subject 1> follows <Audio 2>'s melody "
            "and vocal timing without copying the original voice."
        )

    s1_vis = shot1_visual.strip().rstrip(".") + "."
    if pass_kind == "pass1":
        shots = [f"[Shot 1] <Subject 1> {s1_vis}"]
        if multi_shot:
            s2_vis = (shot2_visual or shot1_visual).strip().rstrip(".") + "."
            shots.append(f"[Shot 2] <Subject 1> {s2_vis}")
    else:
        l1 = lyrics_shot1.strip()
        if not l1:
            raise ValueError("lyrics_shot1 must be non-empty for pass2")
        shots = [
            f"[Shot 1] <Subject 1> (S1) {s1_vis} <Subject 1> (S1) sings in the voice "
            f"and style of <Audio 1> following <Audio 2>'s melody: "
            f"<|lyrics_start|><d>[{language}] {l1}</d><|lyrics_end|>."
        ]
        if multi_shot:
            s2_vis = (shot2_visual or shot1_visual).strip().rstrip(".") + "."
            l2 = lyrics_shot2.strip()
            if l2:
                shots.append(
                    f"[Shot 2] <Subject 1> (S1) {s2_vis} <Subject 1> (S1) continues singing: "
                    f"<|lyrics_start|><d>[{language}] {l2}</d><|lyrics_end|>."
                )
            else:
                shots.append(f"[Shot 2] <Subject 1> (S1) {s2_vis}")

    prompt = "\n\n".join([
        "subject_definitions:\n" + "\n".join(subj_lines),
        "summary:\n" + summary,
        "retention_analysis:\n" + "\n".join(ret_lines),
        "detailed_description:\n" + " ".join(shots),
        "overall_soundscape:\nNatural ambient atmosphere continues throughout the shot.",
        "non_diegetic_music:\nN/A",
    ])

    pic_labels = tuple(f"<Picture {i}>" for i in range(1, n_pictures + 1))
    aud_labels = ("<Audio 1>", "<Audio 2>") if pass_kind == "pass2" else ()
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


def _base_backbone_and_refs(
    *,
    ref_images: list[str],
    ref_audios: list[tuple[str, float, float]] | None,
    width: int,
    height: int,
    length: int,
    use_pika: bool,
) -> dict[str, Any]:
    """Assemble `unet_ref2va` backbone, `MiniMaxH3Sol`, and typed `<Picture>` / `<Audio>` chain."""
    if not ref_images:
        raise ValueError("at least one reference image is required")
    g: dict[str, Any] = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": h3_config.MODELS["unet_ref2va"], "weight_dtype": "default"}},
        "2": {"class_type": "MiniMaxH3EncoderLoader", "inputs": {"encoder_name": h3_config.MODELS["clip"], "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": h3_config.MODELS["video_vae"]}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": h3_config.MODELS["audio_vae"]}},
    }
    shift_in: list[Any] = ["1", 0]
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
        shift_in = ["18", 0]
    g["119"] = {"class_type": "MiniMaxH3SigmaShift", "inputs": {"model": shift_in, "shift_video": 12.0, "shift_audio": 3.0}}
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

    for j, (aud_rel, start_s, dur_s) in enumerate(ref_audios or (), start=1):
        la_id, tr_id, ap_id = f"33_ref{j}", f"43_trim{j}", f"52_ref{j}"
        g[la_id] = {"class_type": "LoadAudio", "inputs": {"audio": aud_rel}}
        g[tr_id] = {
            "class_type": "TrimAudioDuration",
            "inputs": {"audio": [la_id, 0], "start_index": float(start_s), "duration": float(dur_s)},
        }
        g[ap_id] = {
            "class_type": "MiniMaxH3AppendRefAudio",
            "inputs": {"audio": [tr_id, 0], "references": last_ref},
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
    return g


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
    use_pika: bool = True,
    steps: int = 28,
) -> dict[str, Any]:
    """Pass 1: Freeze raw `source_audio` via `MiniMaxH3FreezeAudio` to generate `pass1_video.latent`."""
    validate_cover_timing(
        length=length,
        source_start_s=source_start_s,
        ref_audio_start_s=0.0,
        ref_audio_dur_s=DEFAULT_REF_DUR,
    )
    g = _base_backbone_and_refs(
        ref_images=ref_images,
        ref_audios=None,
        width=width,
        height=height,
        length=length,
        use_pika=use_pika,
    )
    g["5_w1"] = {"class_type": "MiniMaxH3PromptOnReferences", "inputs": {"encoded_references": ["132", 0], "prompt": prompt}}
    g["26_w1"] = {"class_type": "MiniMaxH3Preflight", "inputs": {"conditioning": ["5_w1", 0], "samples": ["132", 1]}}
    g["80_aud"] = {"class_type": "LoadAudio", "inputs": {"audio": source_audio}}
    g["82_frz"] = {
        "class_type": "MiniMaxH3FreezeAudio",
        "inputs": {
            "latent": ["26_w1", 1],
            "audio_vae": ["4", 0],
            "audio": ["80_aud", 0],
            "start_seconds": float(source_start_s),
            "audio_mask": 0.0,
            "level": "clip_guard",
        },
    }
    g["85_noise"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}}
    if use_pika:
        g["86_samp"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": h3_config.PIKA_SAMPLER}}
        g["87_sig"] = {"class_type": "ManualSigmas", "inputs": {"sigmas": h3_config.PIKA_MANUAL_SIGMAS}}
    else:
        g["86_samp"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}}
        g["87_sig"] = {"class_type": "BasicScheduler", "inputs": {"model": ["121", 0], "scheduler": "simple", "steps": int(steps), "denoise": 1.0}}
    g["88_guid"] = {"class_type": "BasicGuider", "inputs": {"model": ["121", 0], "conditioning": ["26_w1", 0]}}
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
    steps: int = 28,
    seed: int = DEFAULT_SEED,
    split_block: int = 38,
    melody_gain_early: float = 1.6,
    melody_gain_late: float = 0.0,
    timbre_gain_early: float = 0.25,
    timbre_gain_late: float = 2.5,
    melody_end_percent: float = 0.40,
    melody_clean_level: float = 1.0,
) -> dict[str, Any]:
    """Pass 2: Pure Base-28 native dual-`<Audio>` cover audio refinement over frozen Pass-1 video."""
    target_dur = validate_cover_timing(
        length=length,
        source_start_s=source_start_s,
        ref_audio_start_s=ref_audio_start_s,
        ref_audio_dur_s=ref_audio_dur_s,
    )
    # Give torchaudio sinc resampling a 50 ms trailing margin; MiniMaxH3EncodeReferences caps at exact target_dur.
    src_trim_dur = round(target_dur + 0.05, 4)
    g = _base_backbone_and_refs(
        ref_images=ref_images,
        ref_audios=[
            (ref_audio, ref_audio_start_s, ref_audio_dur_s),
            (source_audio, source_start_s, src_trim_dur),
        ],
        width=width,
        height=height,
        length=length,
        use_pika=False,
    )
    g["5_w1"] = {"class_type": "MiniMaxH3PromptOnReferences", "inputs": {"encoded_references": ["132", 0], "prompt": prompt}}
    g["26_w1"] = {"class_type": "MiniMaxH3Preflight", "inputs": {"conditioning": ["5_w1", 0], "samples": ["132", 1]}}
    g["72_vlat"] = {"class_type": "LoadLatent", "inputs": {"latent": pass1_video_latent}}
    g["73_sep"] = {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["26_w1", 1]}}
    g["74_cat"] = {"class_type": "LTXVConcatAVLatent", "inputs": {"video_latent": ["72_vlat", 0], "audio_latent": ["73_sep", 1]}}
    g["75_refmask"] = {"class_type": "MiniMaxH3AudioRefineMask", "inputs": {"latent": ["74_cat", 0], "video_mask": 0.0, "audio_mask": 1.0}}
    g["123_ar"] = {
        "class_type": "MiniMaxH3AudioRefRouter",
        "inputs": {
            "model": ["121", 0],
            "melody_source": "ref_audio_2",
            "split_block": int(split_block),
            "melody_gain_early": float(melody_gain_early),
            "melody_gain_late": float(melody_gain_late),
            "timbre_gain_early": float(timbre_gain_early),
            "timbre_gain_late": float(timbre_gain_late),
            "melody_end_percent": float(melody_end_percent),
            "melody_clean_level": float(melody_clean_level),
            "start_percent": 0.0,
            "end_percent": 1.0,
        },
    }
    g["85_noise"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}}
    g["86_samp"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}}
    g["87_sig"] = {"class_type": "BasicScheduler", "inputs": {"model": ["123_ar", 0], "scheduler": "simple", "steps": int(steps), "denoise": 1.0}}
    g["88_guid"] = {"class_type": "BasicGuider", "inputs": {"model": ["123_ar", 0], "conditioning": ["26_w1", 0]}}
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
    p = argparse.ArgumentParser(description="Minimal zero-preprocessing 2-pass H3 cover generator.")
    p.add_argument("--job-subdir", required=True, help="Subdirectory under $H3_OUTPUT_DIR/Video/ for outputs & graphs.")
    p.add_argument("--ref-images", nargs="+", required=True, help="Comfy input-relative reference images (<Picture 1..N>).")
    p.add_argument("--ref-audio", required=True, help="Comfy input-relative raw <Audio 1> reference audio.")
    p.add_argument("--ref-audio-start-s", type=float, required=True, help="24 fps frame-aligned start offset in ref_audio.")
    p.add_argument("--ref-audio-dur-s", type=float, default=DEFAULT_REF_DUR, help="Multiple of 0.250 s; + length/24 <= 15.0 s.")
    p.add_argument("--source-audio", required=True, help="Comfy input-relative raw <Audio 2> source song.")
    p.add_argument("--source-start-s", type=float, required=True, help="24 fps frame-aligned start offset in source_audio.")
    p.add_argument("--subject-desc", required=True, help="Concise <Subject 1> visual description.")
    p.add_argument("--scene-desc", required=True, help="Concise performance setting description.")
    p.add_argument("--shot1-visual", required=True, help="Visual action for [Shot 1].")
    p.add_argument("--shot2-visual", default="", help="Optional visual action for [Shot 2].")
    p.add_argument("--lyrics-shot1", required=True, help="Lyrics for [Shot 1].")
    p.add_argument("--lyrics-shot2", default="", help="Optional lyrics for [Shot 2].")
    p.add_argument("--language", default="English")
    p.add_argument("--length", type=int, default=DEFAULT_LENGTH)
    p.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    p.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--steps", type=int, default=28)
    p.add_argument("--pass1-base", action="store_true", help="Use Base-28 instead of Pika-6 for Pass 1.")
    p.add_argument("--pass1-latent", default="", help="Optional annotated LoadLatent path to skip Pass 1.")
    p.add_argument("--pass1-video", default="", help="Optional existing pass1_kinematic.mp4 path for final muxing.")
    p.add_argument("--split-block", type=int, default=38)
    p.add_argument("--melody-gain-early", type=float, default=1.6)
    p.add_argument("--melody-gain-late", type=float, default=0.0)
    p.add_argument("--timbre-gain-early", type=float, default=0.25)
    p.add_argument("--timbre-gain-late", type=float, default=2.5)
    p.add_argument("--melody-end-percent", type=float, default=0.40)
    p.add_argument("--melody-clean-level", type=float, default=1.0)
    p.add_argument("--server", default=DEFAULT_SERVER)
    p.add_argument("--dry-run", action="store_true", help="Write graphs & prompts without calling ComfyUI.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    h3_env.load()
    args = _parse_args(argv)
    out_dir_env = os.environ.get("H3_COMFY_OUTPUT") or os.environ.get("H3_OUTPUT_DIR")
    if not out_dir_env:
        raise RuntimeError("H3_OUTPUT_DIR / H3_COMFY_OUTPUT not set (load h3.env)")
    comfy_out = Path(out_dir_env)
    sub = args.job_subdir.strip("/")
    prefix = f"Video/{sub}"
    job_dir = comfy_out / prefix
    job_dir.mkdir(parents=True, exist_ok=True)

    p1_prompt = build_cover_prompt(
        pass_kind="pass1",
        n_pictures=len(args.ref_images),
        subject_desc=args.subject_desc,
        scene_desc=args.scene_desc,
        shot1_visual=args.shot1_visual,
        shot2_visual=args.shot2_visual or None,
        language=args.language,
        length=args.length,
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
        use_pika=not args.pass1_base,
        steps=args.steps,
    )
    (job_dir / "pass1_graph.json").write_text(json.dumps(p1_graph, indent=2) + "\n", encoding="utf-8")

    p1_latent_arg = args.pass1_latent or f"{prefix}/pass1_video_00001_.latent [output]"
    p2_graph = build_pass2_graph(
        ref_images=args.ref_images,
        ref_audio=args.ref_audio,
        ref_audio_start_s=args.ref_audio_start_s,
        ref_audio_dur_s=args.ref_audio_dur_s,
        source_audio=args.source_audio,
        source_start_s=args.source_start_s,
        pass1_video_latent=p1_latent_arg,
        prompt=p2_prompt,
        prefix=prefix,
        width=args.width,
        height=args.height,
        length=args.length,
        steps=args.steps,
        seed=args.seed,
        split_block=args.split_block,
        melody_gain_early=args.melody_gain_early,
        melody_gain_late=args.melody_gain_late,
        timbre_gain_early=args.timbre_gain_early,
        timbre_gain_late=args.timbre_gain_late,
        melody_end_percent=args.melody_end_percent,
        melody_clean_level=args.melody_clean_level,
    )
    (job_dir / "pass2_graph.json").write_text(json.dumps(p2_graph, indent=2) + "\n", encoding="utf-8")
    if args.dry_run:
        print(f"DRY RUN wrote {job_dir / 'pass1_graph.json'} and {job_dir / 'pass2_graph.json'}")
        return 0

    pass1_video_mp4 = Path(args.pass1_video) if args.pass1_video else None
    if not args.pass1_latent:
        h1, _ = _submit_and_wait(args.server, p1_graph, "pass1")
        outs1 = h1.get("outputs", {})
        p1_latent_arg = _annotated_output(outs1["93_savev"]["latents"][0])
        p2_graph["72_vlat"]["inputs"]["latent"] = p1_latent_arg
        (job_dir / "pass2_graph.json").write_text(json.dumps(p2_graph, indent=2) + "\n", encoding="utf-8")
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

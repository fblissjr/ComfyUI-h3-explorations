#!/usr/bin/env python3
"""3-Pass Pure-Base MiniMax H3 Bidirectional AV + Dual-<Audio> Cover Pipeline.

Zero LoRA training, zero external voice-conversion/music models, zero ffmpeg
pitch-shifting (`0.0 st`, `1.0x`), zero BigVGAN gradient backprop, and zero
YIN / mean-MFCC win-gating.

Pipeline stages (100% Pure Base-28 `minimax_h3_ref2va_pruned_int8_convrot`):
  0. `prepare`: Slice exact dual-clock (`39 + 51m`) window at 32 kHz stereo
     (`soxr`, `0.0 st`, scalar RMS normalization, `rem800 == 0`) and extract
     an unshifted (`0.0 st`) clean vocal stem via `MelBand-RoFormer`.
  1. `pass1` (Audio -> Video kinematic driver): Freeze the 0-st clean vocal
     stem with `MiniMaxH3FreezeAudio` + `MiniMaxH3QueryRouter(soundscape_to_audio)`
     and `<Picture 1..N>` ONLY (no `<Audio 1>`) to generate a performance video
     whose mouth articulation, breaths, and strumming are locked to the target
     song's exact syllable cadence at `t >= 0`.
  2. `pass2` (Video + Dual `<Audio>` -> Cover Audio): Freeze Pass-1 video via
     `MiniMaxH3AudioRefineMask(video_mask=0.0, audio_mask=1.0)`, attach
     `<Audio 1>` (target performer timbre) + `<Audio 2>` (0-st clean vocal stem),
     and route through `MiniMaxH3AudioRefRouter(melody_source="ref_audio_2",
     split_block=38, melody_end_percent=0.48)` -> `MiniMaxH3DecodeAudio(clip_guard)`.
  3. `pass3` (Cover Audio -> Final Locked Video): Freeze Pass-2's studio-clean
     `.flac` back into `MiniMaxH3FreezeAudio` + `MiniMaxH3QueryRouter` to render
     the final lip- and strum-locked music video.
"""

from __future__ import annotations

import argparse
import json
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
VIDEO_FPS = 24.0


def validate_dual_clock_length(length: int) -> int:
    """Validate that `length` lies on H3's dual-clock `39 + 51m` grid."""
    n = int(length)
    if n not in DUAL_CLOCK_LENGTHS:
        raise ValueError(
            f"length must be on H3's dual-clock 39 + 51m grid {DUAL_CLOCK_LENGTHS}, got {length!r}"
        )
    return n


def _scalar_rms_norm(x: np.ndarray, target_rms_db: float = -17.0, peak_cap: float = 0.95) -> np.ndarray:
    """Apply pure linear scalar gain to `target_rms_db` with a hard peak ceiling (no EQ/compression)."""
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12)
    gain = (10.0 ** (float(target_rms_db) / 20.0)) / rms
    y = x.astype(np.float64) * gain
    pk = float(np.max(np.abs(y)))
    if pk > float(peak_cap):
        y = y * (float(peak_cap) / pk)
    return y.astype(np.float32)


def prepare_unshifted_slice(
    source_audio: Path,
    out_dir: Path,
    in_dir: Path,
    *,
    start_s: float,
    length: int = 192,
    target_rms_db: float = -17.0,
    peak_cap: float = 0.95,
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
        mix_np = _scalar_rms_norm(mix_np[:target_samps], target_rms_db, peak_cap)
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
        voc_np = _scalar_rms_norm(voc_np[:target_samps], target_rms_db, peak_cap)
        assert len(voc_np) == target_samps, (len(voc_np), target_samps)

    mix_i16 = (np.clip(mix_np, -1.0, 1.0) * 32767.0).round().astype(np.int16)
    voc_i16 = (np.clip(voc_np, -1.0, 1.0) * 32767.0).round().astype(np.int16)
    for d in (in_dir, out_dir):
        wavfile.write(str(d / "target_mix_32k.wav"), AUDIO_SR, mix_i16)
        wavfile.write(str(d / "target_voc_32k.wav"), AUDIO_SR, voc_i16)

    return {
        "length": length,
        "duration_s": dur_s,
        "samples_32k": target_samps,
        "rem800": target_samps % AUDIO_HOP,
        "mix_wav": str(out_dir / "target_mix_32k.wav"),
        "voc_wav": str(out_dir / "target_voc_32k.wav"),
    }


def _base_backbone_and_refs(
    *,
    ref_images: list[str],
    ref_audio_1: str | None = None,
    ref_audio_2: str | None = None,
    width: int = 1024,
    height: int = 768,
    length: int = 192,
) -> dict[str, Any]:
    """Pure-Base H3 backbone (`unet_ref2va`, zero Pika) + canonical non-upscaled `<Picture 1..N>` (+ `<Audio>`)."""
    length = validate_dual_clock_length(length)
    if not ref_images:
        raise ValueError("at least one reference image is required")

    g: dict[str, Any] = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": h3_config.MODELS["unet_ref2va"], "weight_dtype": "default"}},
        "2": {"class_type": "MiniMaxH3EncoderLoader", "inputs": {"encoder_name": h3_config.MODELS["clip"], "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": h3_config.MODELS["video_vae"]}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": h3_config.MODELS["audio_vae"]}},
        "119": {"class_type": "MiniMaxH3SigmaShift", "inputs": {"model": ["1", 0], "shift_video": 12.0, "shift_audio": 3.0}},
        "158": {"class_type": "ModelAttentionBackend", "inputs": {"model": ["119", 0], "attention": "comfy kitchen attention"}},
        "121": {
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
) -> dict[str, Any]:
    """Pass 1: Pure Base-28 `MiniMaxH3FreezeAudio` on 0-st clean vocal stem -> cadence-locked video."""
    g = _base_backbone_and_refs(
        ref_images=ref_images,
        ref_audio_1=None,
        ref_audio_2=None,
        width=width,
        height=height,
        length=length,
    )
    g["5_w1"] = {"class_type": "MiniMaxH3PromptOnReferences", "inputs": {"encoded_references": ["132", 0], "prompt": prompt}}
    g["26_w1"] = {"class_type": "MiniMaxH3Preflight", "inputs": {"conditioning": ["5_w1", 0], "samples": ["132", 1]}}
    g["80_aud"] = {"class_type": "LoadAudio", "inputs": {"audio": freeze_audio_rel}}
    g["82_frz"] = {
        "class_type": "MiniMaxH3FreezeAudio",
        "inputs": {
            "latent": ["26_w1", 1],
            "audio_vae": ["4", 0],
            "audio": ["80_aud", 0],
            "start_seconds": 0.0,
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
    frozen_video_rel: str,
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
) -> dict[str, Any]:
    """Pass 2: Pure Base-28 over frozen kinematic video with `<Audio 1>` + `<Audio 2>` `AudioRefRouter`."""
    if use_router and ref_audio_2 is None:
        raise ValueError("ref_audio_2 is required when use_router=True")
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
    g["70_vid"] = {"class_type": "LoadVideo", "inputs": {"file": frozen_video_rel}}
    g["71_comp"] = {"class_type": "GetVideoComponents", "inputs": {"video": ["70_vid", 0]}}
    g["72_venc"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["71_comp", 0], "vae": ["3", 0]}}
    g["73_sep"] = {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["26_w1", 1]}}
    g["74_cat"] = {"class_type": "LTXVConcatAVLatent", "inputs": {"video_latent": ["72_venc", 0], "audio_latent": ["73_sep", 1]}}
    g["75_refmask"] = {"class_type": "MiniMaxH3AudioRefineMask", "inputs": {"latent": ["74_cat", 0], "video_mask": 0.0, "audio_mask": 1.0}}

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
) -> dict[str, Any]:
    """Pass 3: Freeze Pass-2's studio-clean cover audio back into `MiniMaxH3FreezeAudio` for final video."""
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
    )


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


def main() -> int:
    parser = argparse.ArgumentParser(description="3-Pass Pure-Base H3 Kinematic AV + Dual-<Audio> Cover CLI")
    parser.add_argument("--job-dir", required=True, help="Output directory under $H3_OUTPUT_DIR (stores media, prompts, graphs)")
    parser.add_argument("--input-subdir", required=True, help="Relative subdirectory under $H3_INPUT_DIR for staged WAV/MP4 inputs")
    parser.add_argument("--source-audio", help="Source song path for --stage prepare")
    parser.add_argument("--start-s", type=float, default=0.0, help="Start offset (seconds) in source audio")
    parser.add_argument("--ref-audio", required=True, help="Target performer <Audio 1> path relative to $H3_INPUT_DIR")
    parser.add_argument("--ref-images", nargs="+", required=True, help="Target performer <Picture 1..N> paths relative to $H3_INPUT_DIR")
    parser.add_argument("--prompt-pass1-file", required=True, help="Text file containing Pass-1 prompt")
    parser.add_argument("--prompt-pass2-file", required=True, help="Text file containing Pass-2 dual-audio prompt")
    parser.add_argument("--prompt-pass3-file", help="Optional text file containing Pass-3 prompt (defaults to Pass-1 prompt)")
    parser.add_argument("--stage", choices=["prepare", "pass1", "pass2", "pass3", "all"], default="all")
    parser.add_argument("--length", type=int, default=192)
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
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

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

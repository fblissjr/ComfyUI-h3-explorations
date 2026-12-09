#!/usr/bin/env python3
"""Multi-Beat Stage 2 Music Video runner (`fl2va` or face-locked `ref2va`).

Chains N dual-clock (`39 + 51m`, default `192f = 8.000 s`) frozen-audio beats into one seamless
music video muxed against the untouched master track:
  1. Optional directed 4 MP `MiniMax-H3-Image` hero opening still (then `POST /free`).
  2. Seamless inter-beat continuity chaining (`Beat k` final frame -> `Beat k+1` frame 0):
     - `fl2va` mode: wires `LoadImage` -> `MiniMaxH3Conditioning.first_frame` on
       `workflows/h3_text_to_video_pika_audio_freeze_beat_cut_api.json`.
     - `ref2va` mode: wires `<Picture 1>` cast ref (`MiniMaxH3AppendRefImage(1024)`) +
       `MiniMaxH3GuideLatent(frame_idx=0, single_frame=False)` on
       `workflows/h3_r2v_pika_audio_freeze_beat_cut_api.json` so `MiniMaxH3SpatialQueryRouter`
       (`isolation="all_0_49"`) walls `f0` into before-cut while sharing `<Picture 1>` across cuts.
  3. Exact `17*m` musical-hit smash cuts via `MiniMaxH3DepthBeatMask(mode="audio_beat_cut")`.
  4. Constant-24fps H.264 master stitch muxed with the untouched continuous `48 kHz` master audio
     plus a labeled 5-column storyboard contact sheet.

Prompt discipline (`AGENTS.md`): zero hardcoded prompt templates live here. Every beat reads
hand-crafted prompt files (`base_prompt_file` and `region_prompt_file`) from the storyboard JSON.

Usage:
    # 1. Inspect a track to find exact 17*m downbeat cut frames per 8s beat
    $PY bench/run_multibeat_mv.py --analyze-audio "$H3_INPUT_DIR/song.mp3" --start 17.875 --beats 4

    # 2. Validate storyboard + emit graphs without contacting :8188
    $PY bench/run_multibeat_mv.py --storyboard my_plan.json --dry-run

    # 3. Render all beats, stitch master MP4, and build contact sheet
    $PY bench/run_multibeat_mv.py --storyboard my_plan.json
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import h3_rules
from workflows import h3_config, h3_env

IMAGE_WORKFLOW = REPO_ROOT / "workflows/image/h3_image_t2i_api.json"
FL2VA_BEAT_WORKFLOW = REPO_ROOT / "workflows/h3_text_to_video_pika_audio_freeze_beat_cut_api.json"
REF2VA_BEAT_WORKFLOW = REPO_ROOT / "workflows/h3_r2v_pika_audio_freeze_beat_cut_api.json"

VALID_MODES = ("fl2va", "ref2va")
DEFAULT_WIDTH = 1344
DEFAULT_HEIGHT = 768
DEFAULT_BEAT_FRAMES = 192
DEFAULT_BASE_URL = "http://127.0.0.1:8188"


def _expand_path(raw: str, base_dir: Path | None = None) -> Path:
    p = Path(os.path.expandvars(os.path.expanduser(str(raw))))
    if not p.is_absolute() and base_dir is not None:
        cand = base_dir / p
        if cand.exists():
            return cand
    return p


def _load_camera_trajectory():
    """Import the pack's `camera_trajectory` module cleanly from a standalone CLI script."""
    from bench._lib import COMFY, bootstrap

    custom_nodes = str(REPO_ROOT.parent)
    if custom_nodes not in sys.path:
        sys.path.append(custom_nodes)
    bootstrap(cpu=True)
    if str(COMFY) != sys.path[0]:
        sys.path.insert(0, str(COMFY))
    return importlib.import_module(f"{REPO_ROOT.name}.camera_trajectory")


def _normalize_beat_camera(
    plan_cam: Any,
    beat_cam: Any,
    *,
    beat_frames: int,
    mode: str,
    beat_name: str,
) -> dict[str, Any] | None:
    """Merge optional plan-level & per-beat `camera` dicts into a validated `MiniMaxH3AppendCameraTrajectory` config."""
    if beat_cam is False:
        return None
    if beat_cam is None and not plan_cam:
        return None
    merged: dict[str, Any] = {}
    if isinstance(plan_cam, dict):
        merged.update(plan_cam)
    elif plan_cam not in (None, False):
        raise ValueError("storyboard 'camera' must be an object")
    if isinstance(beat_cam, dict):
        merged.update(beat_cam)
    elif beat_cam is not None:
        raise ValueError(f"beat {beat_name!r}: 'camera' must be an object or false")
    if merged.get("enabled") is False:
        return None
    if mode != "ref2va":
        raise ValueError(
            f"beat {beat_name!r}: 3D camera trajectory requires mode='ref2va' (got mode={mode!r})"
        )

    cam_mod = _load_camera_trajectory()

    preset = str(merged.get("preset", "orbit_right")).strip().lower()
    if preset not in cam_mod.CAMERA_PRESETS:
        raise ValueError(
            f"beat {beat_name!r}: camera.preset must be one of {cam_mod.CAMERA_PRESETS}, got {preset!r}"
        )
    strength = float(merged.get("strength", 1.0))
    if not (0.1 <= strength <= 2.0):
        raise ValueError(f"beat {beat_name!r}: camera.strength must lie in [0.1, 2.0], got {strength}")
    fov_mode = str(merged.get("fov_mode", "cinema_50")).strip().lower()
    if fov_mode not in cam_mod.FOV_MODES:
        raise ValueError(
            f"beat {beat_name!r}: camera.fov_mode must be one of {cam_mod.FOV_MODES}, got {fov_mode!r}"
        )
    fov_x_deg = float(merged.get("fov_x_deg", 50.0))
    if not (20.0 <= fov_x_deg <= 110.0):
        raise ValueError(f"beat {beat_name!r}: camera.fov_x_deg must lie in [20.0, 110.0], got {fov_x_deg}")
    void_fill = str(merged.get("void_fill", "blur_inpaint")).strip().lower()
    if void_fill not in cam_mod.VOID_FILL_MODES:
        raise ValueError(
            f"beat {beat_name!r}: camera.void_fill must be one of {cam_mod.VOID_FILL_MODES}, got {void_fill!r}"
        )
    beat_speed_gain = float(merged.get("beat_speed_gain", 0.0))
    if not (0.0 <= beat_speed_gain <= 2.0):
        raise ValueError(
            f"beat {beat_name!r}: camera.beat_speed_gain must lie in [0.0, 2.0], got {beat_speed_gain}"
        )
    video_end_percent = float(merged.get("video_end_percent", 0.33))
    if not (0.0 < video_end_percent <= 1.0):
        raise ValueError(
            f"beat {beat_name!r}: camera.video_end_percent must lie in (0.0, 1.0], got {video_end_percent}"
        )
    keyframes = str(
        merged.get(
            "keyframes",
            "0: yaw=0.0, pitch=0.0, dolly=0.0, truck=0.0, rise=0.0\n"
            "-1: yaw=12.0, pitch=0.0, dolly=0.28, truck=0.0, rise=0.04",
        )
    )
    if preset == "custom_keyframes":
        cam_mod.parse_camera_keyframes(keyframes, beat_frames)

    return {
        "preset": preset,
        "strength": round(strength, 4),
        "keyframes": keyframes,
        "fov_mode": fov_mode,
        "fov_x_deg": round(fov_x_deg, 2),
        "void_fill": void_fill,
        "beat_speed_gain": round(beat_speed_gain, 4),
        "video_end_percent": round(video_end_percent, 4),
        "use_vae": bool(merged.get("use_vae", True)),
    }


def validate_storyboard(plan: dict[str, Any], plan_dir: Path | None = None) -> dict[str, Any]:
    """Validate storyboard contract (dual-clock lengths, 17*m cuts, prompt files, mode)."""
    mode = str(plan.get("mode", "fl2va")).strip().lower()
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")

    beat_frames = int(plan.get("beat_frames", DEFAULT_BEAT_FRAMES))
    if not h3_rules.on_both_clocks(beat_frames):
        raise ValueError(
            f"beat_frames={beat_frames} must sit on the 39 + 51m dual-clock grid "
            "(e.g. 90, 141, 192, 243)"
        )

    width = int(plan.get("width", DEFAULT_WIDTH))
    height = int(plan.get("height", DEFAULT_HEIGHT))
    if width % 32 != 0 or height % 32 != 0:
        raise ValueError(f"width={width} and height={height} must be multiples of 32")

    beats = plan.get("beats")
    if not isinstance(beats, list) or not beats:
        raise ValueError("storyboard must contain a non-empty 'beats' list")

    plan_camera = plan.get("camera")
    resolved_beats: list[dict[str, Any]] = []
    for idx, raw_b in enumerate(beats, start=1):
        if not isinstance(raw_b, dict):
            raise ValueError(f"beats[{idx - 1}] must be an object")
        name = str(raw_b.get("name") or f"beat{idx}").strip()
        label = str(raw_b.get("label") or name).strip()
        cut_raw = raw_b.get("cut_frame", "auto")
        cut_frame: int | None
        if cut_raw is None or (isinstance(cut_raw, str) and cut_raw.strip().lower() in ("none", "off")):
            beat_timing = "none"
            cut_frame = None
        elif isinstance(cut_raw, str) and cut_raw.strip().lower() == "auto":
            beat_timing = "auto_from_audio"
            cut_frame = 85
        else:
            beat_timing = "manual_frame"
            cut_frame = int(cut_raw)
            if cut_frame <= 0 or cut_frame >= beat_frames - 1 or (cut_frame % 17) != 0:
                raise ValueError(
                    f"beat {name!r}: cut_frame={cut_frame} must be a 17*m causal anchor "
                    f"strictly inside (0, {beat_frames - 1}), 'auto', or 'none'"
                )
        base_pf = _expand_path(raw_b["base_prompt_file"], plan_dir)
        if not base_pf.is_file():
            raise FileNotFoundError(f"beat {name!r}: missing base_prompt_file {base_pf}")
        reg_prompt = ""
        reg_pf_str = ""
        if beat_timing != "none":
            reg_pf = _expand_path(raw_b["region_prompt_file"], plan_dir)
            if not reg_pf.is_file():
                raise FileNotFoundError(f"beat {name!r}: missing region_prompt_file {reg_pf}")
            reg_prompt = reg_pf.read_text(encoding="utf-8").strip()
            reg_pf_str = str(reg_pf)

        beat_cam = _normalize_beat_camera(
            plan_camera,
            raw_b.get("camera"),
            beat_frames=beat_frames,
            mode=mode,
            beat_name=name,
        )

        resolved_beats.append({
            "idx": idx,
            "name": name,
            "label": label,
            "start_seconds": round((idx - 1) * (beat_frames / float(h3_rules.FPS)), 6),
            "beat_timing": beat_timing,
            "cut_frame": cut_frame,
            "seed": int(raw_b.get("seed", 730451891 + idx)),
            "base_prompt_file": str(base_pf),
            "region_prompt_file": reg_pf_str,
            "base_prompt": base_pf.read_text(encoding="utf-8").strip(),
            "region_prompt": reg_prompt,
            "camera": beat_cam,
        })

    hero = plan.get("hero_still")
    if not isinstance(hero, dict) or not (hero.get("image") or hero.get("prompt_file")):
        raise ValueError("storyboard must define 'hero_still' with either 'image' or 'prompt_file'")
    hero_resolved: dict[str, Any] = {}
    if hero.get("image"):
        img_p = _expand_path(hero["image"], plan_dir)
        if not img_p.is_file():
            raise FileNotFoundError(f"hero_still.image not found: {img_p}")
        hero_resolved["image"] = str(img_p)
    else:
        pf = _expand_path(hero["prompt_file"], plan_dir)
        if not pf.is_file():
            raise FileNotFoundError(f"hero_still.prompt_file not found: {pf}")
        hero_resolved["prompt_file"] = str(pf)
        hero_resolved["prompt"] = pf.read_text(encoding="utf-8").strip()
        hero_resolved["seed"] = int(hero.get("seed", 730451892))
        hero_resolved["megapixels"] = float(hero.get("megapixels", 4.0))
        hero_resolved["shape"] = str(hero.get("shape", "16:9"))

    cast_ref_raw = plan.get("cast_ref")
    cast_ref: str | None = None
    if mode == "ref2va":
        if not cast_ref_raw:
            raise ValueError("mode='ref2va' requires 'cast_ref' (image path or 'from_hero_still_crop')")
        if str(cast_ref_raw).strip() == "from_hero_still_crop":
            cast_ref = "from_hero_still_crop"
        else:
            cp = _expand_path(str(cast_ref_raw), plan_dir)
            if not cp.is_file():
                raise FileNotFoundError(f"cast_ref image not found: {cp}")
            cast_ref = str(cp)

    release_refs_end = plan.get("release_refs_end")
    if release_refs_end is not None:
        release_refs_end = float(release_refs_end)
        if not (0.0 < release_refs_end <= 1.0):
            raise ValueError(f"release_refs_end must be in (0.0, 1.0], got {release_refs_end}")

    audio_raw = plan.get("audio")
    if not audio_raw:
        raise ValueError("storyboard must specify 'audio' path")
    audio_path = _expand_path(str(audio_raw), plan_dir)

    return {
        "title": str(plan.get("title") or "Multi-Beat Music Video").strip(),
        "mode": mode,
        "audio": str(audio_path),
        "start_seconds": float(plan.get("start_seconds", 0.0)),
        "headroom_db": float(plan.get("headroom_db", -1.0)),
        "width": width,
        "height": height,
        "beat_frames": beat_frames,
        "out_subdir": str(plan.get("out_subdir") or "Video/h3_multibeat_mv").strip("/"),
        "hero_still": hero_resolved,
        "cast_ref": cast_ref,
        "release_refs_end": release_refs_end,
        "beats": resolved_beats,
    }


def build_hero_still_graph(plan: dict[str, Any]) -> dict[str, Any]:
    g = json.loads(IMAGE_WORKFLOW.read_text(encoding="utf-8"))
    hero = plan["hero_still"]
    g["4"]["inputs"]["shape"] = hero["shape"]
    g["4"]["inputs"]["megapixels"] = hero["megapixels"]
    g["4"]["inputs"]["generate_megapixels"] = hero["megapixels"]
    g["6"]["inputs"]["noise_seed"] = hero["seed"]
    g["5"]["inputs"]["prompt"] = hero["prompt"]
    g["13"] = {
        "class_type": "SaveImage",
        "inputs": {
            "images": ["12", 0],
            "filename_prefix": f"{plan['out_subdir']}/hero_opening_still",
        },
    }
    return g


def build_beat_graph(
    plan: dict[str, Any],
    beat: dict[str, Any],
    *,
    audio_input_name: str,
    first_frame_input_name: str,
    cast_ref_input_name: str | None = None,
) -> dict[str, Any]:
    """Construct one beat's ComfyUI API graph in `fl2va` or `ref2va` mode."""
    mode = plan["mode"]
    template = REF2VA_BEAT_WORKFLOW if mode == "ref2va" else FL2VA_BEAT_WORKFLOW
    g = json.loads(template.read_text(encoding="utf-8"))

    g["6"]["inputs"]["noise_seed"] = int(beat["seed"])
    g["27"]["inputs"]["length"] = int(plan["beat_frames"])
    g["13"]["inputs"]["filename_prefix"] = f"{plan['out_subdir']}/{beat['name']}"

    # Base + Region prompts
    g["5"]["inputs"]["prompt"] = beat["base_prompt"]
    g["148"]["inputs"]["prompt"] = beat["region_prompt"]

    if mode == "fl2va":
        # Anchor f0 via LoadImage -> MiniMaxH3Conditioning.first_frame
        g["15"] = {"class_type": "LoadImage", "inputs": {"image": first_frame_input_name}}
        g["5"]["inputs"]["canvas"] = "explicit"
        g["5"]["inputs"]["first_frame"] = ["15", 0]
        g["148"]["inputs"]["canvas"] = "explicit"
    else:
        if not cast_ref_input_name:
            raise ValueError("ref2va beat graph requires cast_ref_input_name")
        # Node 15 = <Picture 1> cast ref; Node 185 = f0 carry-over frame via MiniMaxH3GuideLatent(0)
        g["15"]["inputs"]["image"] = cast_ref_input_name
        g["185"]["inputs"]["image"] = first_frame_input_name
        g["70"]["inputs"]["frame_idx"] = 0
        g["70"]["inputs"]["single_frame"] = False

        if plan.get("release_refs_end") is not None:
            # Optional MiniMaxH3ReleaseReferences between Sol (node 21) and SpatialQueryRouter (node 149)
            g["67"] = {
                "class_type": "MiniMaxH3ReleaseReferences",
                "inputs": {
                    "model": g["149"]["inputs"]["model"],
                    "end_percent": float(plan["release_refs_end"]),
                    "audio_end_percent": 1.0,
                    "guide_end_percent": 1.0,
                },
            }
            g["149"]["inputs"]["model"] = ["67", 0]

        cam = beat.get("camera")
        if cam is not None:
            # Append 2D-Gaussian 3D camera trajectory splatted from the beat's opening frame (node 185 = f0 carry)
            # while <Picture 1> (node 15) stays anchored for cast identity.
            cam_inputs: dict[str, Any] = {
                "image": ["185", 0],
                "length": ["27", 2],
                "preset": cam["preset"],
                "strength": float(cam["strength"]),
                "keyframes": cam["keyframes"],
                "fov_mode": cam["fov_mode"],
                "fov_x_deg": float(cam["fov_x_deg"]),
                "void_fill": cam["void_fill"],
                "canvas_width": int(h3_config.CAMERA_TRAJECTORY_DEFAULTS["canvas_width"]),
                "canvas_height": int(h3_config.CAMERA_TRAJECTORY_DEFAULTS["canvas_height"]),
                "beat_speed_gain": float(cam["beat_speed_gain"]),
                "references": list(g["132"]["inputs"]["references"]),
                "use_vae": bool(cam["use_vae"]),
            }
            if float(cam["beat_speed_gain"]) > 0.0:
                start_s = float(beat["start_seconds"])
                if start_s > 1e-6:
                    g["212"] = {
                        "class_type": "TrimAudioDuration",
                        "inputs": {
                            "audio": ["48", 0],
                            "start_index": round(start_s, 3),
                            "duration": round(float(plan["beat_frames"]) / float(h3_rules.FPS), 3),
                        },
                    }
                    cam_inputs["audio"] = ["212", 0]
                else:
                    cam_inputs["audio"] = ["48", 0]

            g["51"] = {
                "class_type": h3_config.CAMERA_TRAJECTORY_NODE,
                "inputs": cam_inputs,
            }
            g["132"]["inputs"]["references"] = ["51", 0]

            # Release <Video 1> mid-sample (default 0.33) while preserving f0 carry (guide=1.0) & cast ref policy
            if "67" in g:
                g["67"]["inputs"]["video_end_percent"] = float(cam["video_end_percent"])
            else:
                g["67"] = {
                    "class_type": "MiniMaxH3ReleaseReferences",
                    "inputs": {
                        "model": g["149"]["inputs"]["model"],
                        "end_percent": 1.0,
                        "audio_end_percent": 1.0,
                        "video_end_percent": float(cam["video_end_percent"]),
                        "guide_end_percent": 1.0,
                    },
                }
                g["149"]["inputs"]["model"] = ["67", 0]

    # Frozen audio slice
    g["48"]["inputs"]["audio"] = audio_input_name
    g["49"]["inputs"]["start_seconds"] = float(beat["start_seconds"])
    g["49"]["inputs"]["audio_mask"] = 0.0
    g["49"]["inputs"]["level"] = "clip_guard"

    # Beat-cut mask & SpatialQueryRouter (optional: omit on pure continuous 3D tracking beats with cut_frame='none')
    if beat["beat_timing"] == "none":
        g["9"]["inputs"]["model"] = g["149"]["inputs"]["model"]
        for gone in ("149", "198", "148"):
            g.pop(gone, None)
    else:
        g["198"]["inputs"]["mode"] = "audio_beat_cut"
        g["198"]["inputs"]["beat_timing"] = beat["beat_timing"]
        g["198"]["inputs"]["cut_frame"] = int(beat["cut_frame"])
        g["149"]["inputs"]["isolation"] = "all_0_49"
        g["149"]["inputs"]["audio_zone"] = "base"
    return g


def analyze_audio_beats(audio_path: Path, start_seconds: float, num_beats: int, beat_frames: int) -> list[dict[str, Any]]:
    """Measure 25 ms RMS jumps per beat window and suggest nearest 17*m causal cut frames."""
    import numpy as np

    if not h3_rules.on_both_clocks(beat_frames):
        raise ValueError(f"beat_frames={beat_frames} is not on the 39 + 51m dual-clock grid")
    beat_dur = beat_frames / float(h3_rules.FPS)
    total_dur = beat_dur * num_beats
    sr = 32000
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(audio_path),
        "-ss", f"{start_seconds:.6f}", "-t", f"{total_dur:.6f}",
        "-f", "f32le", "-ac", "1", "-ar", str(sr), "pipe:1",
    ])
    mono = np.frombuffer(raw, dtype=np.float32)
    hop = 800  # 25 ms (40 Hz)
    results: list[dict[str, Any]] = []
    for b in range(num_beats):
        s0 = int(round(b * beat_dur * sr))
        s1 = int(round((b + 1) * beat_dur * sr))
        seg = mono[s0:s1]
        n_hops = len(seg) // hop
        if n_hops < 8:
            continue
        rms = np.array([np.sqrt(np.mean(seg[i * hop:(i + 1) * hop] ** 2) + 1e-12) for i in range(n_hops)])
        db = 20.0 * np.log10(rms)
        jumps = [float(db[i] - np.min(db[max(0, i - 4):i])) if i > 0 else 0.0 for i in range(len(db))]
        # Restrict peak search strictly inside [17, beat_frames - 18]
        lo_h = int((17 / float(h3_rules.FPS)) / 0.025)
        hi_h = min(len(jumps) - 1, int(((beat_frames - 18) / float(h3_rules.FPS)) / 0.025))
        best_i = lo_h + int(np.argmax(jumps[lo_h:hi_h + 1]))
        t_rel = best_i * 0.025
        frame_f = t_rel * float(h3_rules.FPS)
        cut_17 = max(17, min(beat_frames - 17, int(round(frame_f / 17.0)) * 17))
        results.append({
            "beat": b + 1,
            "source_start_s": round(start_seconds + b * beat_dur, 3),
            "rel_peak_s": round(t_rel, 3),
            "jump_db": round(jumps[best_i], 1),
            "peak_rms_db": round(float(db[best_i]), 1),
            "suggested_cut_frame": cut_17,
            "cut_time_s": round(cut_17 / float(h3_rules.FPS), 3),
        })
    return results


def _http_json(url: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    else:
        req = urllib.request.Request(url)
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = resp.read().decode("utf-8")
        return json.loads(body) if body.strip() else {}


def _queue_and_wait(base_url: str, graph: dict[str, Any], label: str, out_node: str = "13") -> tuple[float, dict[str, Any]]:
    t0 = time.monotonic()
    res = _http_json(f"{base_url}/prompt", {"prompt": graph})
    if "error" in res or res.get("node_errors"):
        raise RuntimeError(f"Queue rejected {label}: {res}")
    pid = res["prompt_id"]
    print(f"[{label}] queued prompt_id={pid}", flush=True)
    while True:
        hist = _http_json(f"{base_url}/history/{pid}")
        if pid in hist:
            entry = hist[pid]
            status = entry.get("status", {})
            if status.get("status_str") == "error":
                raise RuntimeError(f"Execution failed for {label}: {status}")
            if status.get("completed"):
                elapsed = time.monotonic() - t0
                outs = entry.get("outputs", {}).get(out_node, {})
                print(f"[{label}] DONE in {elapsed:.1f}s", flush=True)
                return elapsed, outs
        time.sleep(1.5)


def _center_crop_resize(src_png: Path, dst_png: Path, target_w: int, target_h: int) -> None:
    from PIL import Image

    im = Image.open(src_png).convert("RGB")
    sw, sh = im.size
    target_ar = target_w / float(target_h)
    src_ar = sw / float(sh)
    if src_ar > target_ar:
        new_w = int(round(sh * target_ar))
        x0 = (sw - new_w) // 2
        im = im.crop((x0, 0, x0 + new_w, sh))
    elif src_ar < target_ar:
        new_h = int(round(sw / target_ar))
        y0 = (sh - new_h) // 2
        im = im.crop((0, y0, sw, y0 + new_h))
    im.resize((target_w, target_h), Image.Resampling.LANCZOS).save(dst_png)


def _portrait_crop_from_hero(src_png: Path, dst_png: Path, size: int = 1024) -> None:
    """Square center-upper portrait crop from a wide hero still so background leaks less into ref2va."""
    from PIL import Image

    im = Image.open(src_png).convert("RGB")
    sw, sh = im.size
    side = min(sw, sh)
    x0 = (sw - side) // 2
    y0 = max(0, int((sh - side) * 0.25))
    im.crop((x0, y0, x0 + side, y0 + side)).resize((size, size), Image.Resampling.LANCZOS).save(dst_png)


def _extract_last_frame(mp4_path: Path, dst_png: Path) -> None:
    import cv2
    from PIL import Image

    cap = cv2.VideoCapture(str(mp4_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total - 1))
    ok, bgr = cap.read()
    cap.release()
    if not ok or bgr is None:
        raise RuntimeError(f"Failed to read last frame of {mp4_path}")
    Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).save(dst_png)


def _stitch_master(beat_mp4s: list[Path], master_wav: Path, out_mp4: Path) -> None:
    cmd = ["ffmpeg", "-y", "-v", "error"]
    for p in beat_mp4s:
        cmd += ["-i", str(p)]
    cmd += ["-i", str(master_wav)]
    v_in = "".join(f"[{i}:v:0]" for i in range(len(beat_mp4s)))
    cmd += [
        "-filter_complex", f"{v_in}concat=n={len(beat_mp4s)}:v=1:a=0[vout]",
        "-map", "[vout]",
        "-map", f"{len(beat_mp4s)}:a:0",
        "-r", str(h3_rules.FPS),
        "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-c:a", "aac", "-b:a", "320k", "-ar", "48000",
        "-shortest",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True)


def _build_contact_sheet(plan: dict[str, Any], records: list[dict[str, Any]], out_dir: Path) -> Path:
    import cv2
    from PIL import Image, ImageDraw, ImageFont

    tile_w, tile_h = 384, 220
    label_h, pad, header_h = 34, 8, 48
    cols, rows = 5, len(records)
    canvas = Image.new("RGB", (pad + cols * (tile_w + pad), header_h + rows * (label_h + tile_h + pad) + pad), (16, 16, 20))
    draw = ImageDraw.Draw(canvas)
    try:
        font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
        font_row = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
        font_small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
    except Exception:
        font_title = font_row = font_small = ImageFont.load_default()

    total_s = len(records) * (plan["beat_frames"] / float(h3_rules.FPS))
    draw.text(
        (pad, 12),
        f"{plan['title']} ({plan['mode'].upper()}) — {total_s:.1f}s ({len(records)} x {plan['beat_frames']}f)",
        fill=(242, 242, 248),
        font=font_title,
    )
    last_f = plan["beat_frames"] - 1
    for r_idx, rec in enumerate(records):
        if rec.get("cut_frame") is None:
            picks = [
                (0, "f000 (anchor)"),
                (last_f // 4, f"f{last_f // 4:03d} (25%)"),
                (last_f // 2, f"f{last_f // 2:03d} (50%)"),
                ((3 * last_f) // 4, f"f{(3 * last_f) // 4:03d} (75%)"),
                (last_f, f"f{last_f:03d} (carry)"),
            ]
        else:
            cut = int(rec["cut_frame"])
            mid_b = min(last_f, cut + (last_f - cut) // 2)
            picks = [
                (0, "f000 (anchor)"),
                (max(1, cut - 4), f"f{cut - 4:03d} (pre-cut)"),
                (cut, f"f{cut:03d} (CUT)"),
                (mid_b, f"f{mid_b:03d} (world B)"),
                (last_f, f"f{last_f:03d} (carry)"),
            ]
        y_top = header_h + r_idx * (label_h + tile_h + pad)
        draw.text((pad, y_top + 8), f"{rec['label']}  |  {rec['elapsed_s']:.1f}s", fill=(255, 220, 125), font=font_row)
        cap = cv2.VideoCapture(str(rec["mp4_path"]))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for c_idx, (fi, tag) in enumerate(picks):
            fi_c = min(fi, max(0, total - 1))
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi_c)
            ok, bgr = cap.read()
            x_left = pad + c_idx * (tile_w + pad)
            y_tile = y_top + label_h
            if ok and bgr is not None:
                im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).resize((tile_w, tile_h), Image.Resampling.LANCZOS)
                canvas.paste(im, (x_left, y_tile))
                bg = (165, 28, 42) if "CUT" in tag else (0, 0, 0)
                draw.rectangle([x_left + 4, y_tile + 4, x_left + 124, y_tile + 23], fill=bg)
                draw.text((x_left + 8, y_tile + 6), tag, fill=(255, 255, 255), font=font_small)
        cap.release()
    sheet_path = out_dir / "sheet_multibeat_mv.jpg"
    canvas.save(sheet_path, quality=92)
    return sheet_path


def run_storyboard(plan: dict[str, Any], *, base_url: str, dry_run: bool, dry_run_dir: Path | None = None) -> dict[str, Any]:
    h3_env.load()
    run_tag = f"tmp_mv_{os.getpid()}"
    audio_input_name = f"{run_tag}_32k_f32.wav"
    cast_ref_input_name = f"{run_tag}_cast_ref.png" if plan["mode"] == "ref2va" else None

    if dry_run:
        gdir = dry_run_dir or (Path(os.environ["H3_OUTPUT_DIR"]) / plan["out_subdir"] / "graphs")
        gdir.mkdir(parents=True, exist_ok=True)
        written: list[str] = []
        if "prompt" in plan["hero_still"]:
            hp = gdir / "hero_opening_still.json"
            hp.write_text(json.dumps(build_hero_still_graph(plan), indent=2), encoding="utf-8")
            written.append(str(hp))
        for b in plan["beats"]:
            bg = build_beat_graph(
                plan,
                b,
                audio_input_name=audio_input_name,
                first_frame_input_name=f"{run_tag}_beat{b['idx']}_f0.png",
                cast_ref_input_name=cast_ref_input_name,
            )
            bp = gdir / f"{b['name']}.json"
            bp.write_text(json.dumps(bg, indent=2), encoding="utf-8")
            written.append(str(bp))
        return {"dry_run": True, "graphs": written}

    h3_in = Path(os.environ["H3_INPUT_DIR"])
    h3_out = Path(os.environ["H3_OUTPUT_DIR"])
    out_dir = h3_out / plan["out_subdir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    audio_src = Path(plan["audio"])
    if not audio_src.is_file():
        raise FileNotFoundError(f"Master audio file not found: {audio_src}")

    total_dur = len(plan["beats"]) * (plan["beat_frames"] / float(h3_rules.FPS))
    wav32 = h3_in / audio_input_name
    master_wav = out_dir / "master_48k.wav"
    af = f"volume={plan['headroom_db']:.2f}dB"
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-i", str(audio_src),
        "-ss", f"{plan['start_seconds']:.6f}", "-t", f"{total_dur:.6f}",
        "-af", af, "-ar", "32000", "-ac", "2", "-c:a", "pcm_f32le", str(wav32),
    ], check=True)
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-i", str(audio_src),
        "-ss", f"{plan['start_seconds']:.6f}", "-t", f"{total_dur:.6f}",
        "-af", af, "-ar", "48000", "-ac", "2", "-c:a", "pcm_s24le", str(master_wav),
    ], check=True)

    tmp_files: list[Path] = [wav32]
    try:
        hero_elapsed = 0.0
        if "image" in plan["hero_still"]:
            hero_path = Path(plan["hero_still"]["image"])
        else:
            hero_elapsed, outs = _queue_and_wait(base_url, build_hero_still_graph(plan), "hero_opening_still", out_node="13")
            imgs = outs.get("images") or []
            if not imgs:
                raise RuntimeError(f"hero_opening_still returned no images: {outs}")
            rel = f"{imgs[0].get('subfolder', '')}/{imgs[0]['filename']}".lstrip("/")
            hero_path = h3_out / rel
            _http_json(f"{base_url}/free", {"unload_models": True, "free_memory": True})

        beat1_anchor = h3_in / f"{run_tag}_beat1_f0.png"
        _center_crop_resize(hero_path, beat1_anchor, plan["width"], plan["height"])
        tmp_files.append(beat1_anchor)

        if plan["mode"] == "ref2va" and cast_ref_input_name is not None:
            cast_dst = h3_in / cast_ref_input_name
            if plan["cast_ref"] == "from_hero_still_crop":
                _portrait_crop_from_hero(hero_path, cast_dst, size=1024)
            else:
                _center_crop_resize(Path(plan["cast_ref"]), cast_dst, 1024, 1024)
            tmp_files.append(cast_dst)

        records: list[dict[str, Any]] = []
        beat_mp4s: list[Path] = []
        for idx, b in enumerate(plan["beats"]):
            bg = build_beat_graph(
                plan,
                b,
                audio_input_name=audio_input_name,
                first_frame_input_name=f"{run_tag}_beat{b['idx']}_f0.png",
                cast_ref_input_name=cast_ref_input_name,
            )
            elapsed, outs = _queue_and_wait(base_url, bg, b["name"], out_node="13")
            gifs = outs.get("gifs") or outs.get("videos") or []
            if not gifs:
                raise RuntimeError(f"Beat {b['name']} produced no video: {outs}")
            rel = f"{gifs[0].get('subfolder', '')}/{gifs[0]['filename']}".lstrip("/")
            mp4_path = h3_out / rel
            beat_mp4s.append(mp4_path)
            records.append({**b, "elapsed_s": round(elapsed, 2), "rel_path": rel, "mp4_path": str(mp4_path)})

            if idx + 1 < len(plan["beats"]):
                nxt = h3_in / f"{run_tag}_beat{b['idx'] + 1}_f0.png"
                _extract_last_frame(mp4_path, nxt)
                tmp_files.append(nxt)
                _extract_last_frame(mp4_path, out_dir / f"carry_beat{b['idx']}_to_beat{b['idx'] + 1}.png")

        master_mp4 = out_dir / "master_multibeat.mp4"
        _stitch_master(beat_mp4s, master_wav, master_mp4)
        sheet_path = _build_contact_sheet(plan, records, out_dir)
        return {
            "hero_still": str(hero_path),
            "hero_elapsed_s": round(hero_elapsed, 2),
            "master_mp4": str(master_mp4),
            "master_wav": str(master_wav),
            "contact_sheet": str(sheet_path),
            "beats": records,
        }
    finally:
        for tp in tmp_files:
            try:
                if tp.exists():
                    tp.unlink()
            except Exception:
                pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Multi-Beat Stage 2 Music Video runner (fl2va or ref2va).")
    ap.add_argument("--storyboard", type=Path, help="Path to storyboard JSON file.")
    ap.add_argument("--dry-run", action="store_true", help="Validate storyboard and emit graphs without queueing.")
    ap.add_argument("--dry-run-dir", type=Path, default=None, help="Directory for dry-run graph JSONs.")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL, help="ComfyUI server URL.")
    ap.add_argument("--analyze-audio", type=Path, default=None, help="Inspect an audio file and print 17*m cut suggestions.")
    ap.add_argument("--start", type=float, default=0.0, help="Start offset in seconds for --analyze-audio.")
    ap.add_argument("--beats", type=int, default=4, help="Number of beats for --analyze-audio.")
    ap.add_argument("--beat-frames", type=int, default=DEFAULT_BEAT_FRAMES, help="Frames per beat (39+51m) for --analyze-audio.")
    args = ap.parse_args(argv)

    h3_env.load()
    if args.analyze_audio is not None:
        rows = analyze_audio_beats(args.analyze_audio, args.start, args.beats, args.beat_frames)
        for r in rows:
            print(
                f"Beat {r['beat']} (src {r['source_start_s']:6.3f}s): "
                f"max jump +{r['jump_db']:4.1f} dB @ +{r['rel_peak_s']:.3f}s "
                f"(rms {r['peak_rms_db']:5.1f} dB) -> cut_frame={r['suggested_cut_frame']} (+{r['cut_time_s']:.3f}s)"
            )
        return 0

    if args.storyboard is None:
        ap.error("pass --storyboard <plan.json> or --analyze-audio <file>")

    raw = json.loads(args.storyboard.read_text(encoding="utf-8"))
    plan = validate_storyboard(raw, plan_dir=args.storyboard.resolve().parent)
    summary = run_storyboard(plan, base_url=args.base_url, dry_run=args.dry_run, dry_run_dir=args.dry_run_dir)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

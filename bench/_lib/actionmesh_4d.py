"""Shared ActionMeshV2 4D moving-camera constants, clip preparation, and command builders.

Mesh-only (`representation="mesh"`): strictly zero TripoSplat and zero DINOv3.
Runs cleanly in ComfyUI's `.venv` and H3 Studio (`app/`) without importing torch,
diso, mitsuba, or actionmeshv2. Heavy lifting and Mitsuba clay rendering run in
the isolated `H3_ACTIONMESH_PYTHON` interpreter via `bench/_lib/actionmesh_4d_worker.py`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, NamedTuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import h3_audio_rules  # noqa: E402
import h3_rules  # noqa: E402

#: Exit code matching `app/performance_face.py::BUSY` when the GPU lock is held.
BUSY_EXIT_CODE = 75
#: Dual-clock `39 + 51m` lengths usable for 4D moving-subject shots (`>= 90` frames).
ACTIONMESH_LENGTHS: tuple[int, ...] = tuple(n for n in h3_audio_rules.DUAL_CLOCK_FRAMES if n >= 90)
#: Default `MiniMaxH3ReleaseReferences.video_end_percent` for clay `<Video 1>` guides.
DEFAULT_VIDEO_RELEASE_END = 0.33
#: Maximum input long edge before feeding frames to ActionMeshV2.
LONGEST_SIDE = 1080
#: iPhone HDR transfers tonemapped to BT.709 before frame extraction.
_HDR_TRANSFERS = frozenset({"arib-std-b67", "smpte2084"})
_FROM_HDR = "zscale=t=linear:npl=203,format=gbrpf32le,zscale=p=bt709,tonemap=mobius:desat=0,zscale=t=bt709:m=bt709:r=tv,"
#: Restrict ffmpeg/ffprobe inputs to local container files (mirrors `app/performance_clip.py`).
_CLIP_INPUT = ("-protocol_whitelist", "file", "-format_whitelist", "mov,matroska", "-i")
_STRIP_TAGS = ("-map_metadata", "-1", "-map_metadata:s", "-1", "-map_chapters", "-1", "-fflags", "+bitexact")
WORKER_PATH = Path(__file__).resolve().parent / "actionmesh_4d_worker.py"


class CameraPreset(NamedTuple):
    """Virtual camera trajectory starting at `az_start = 0.0` to match a straight-on `<Picture 2>`."""

    key: str
    label: str
    az_start: float
    az_end: float
    el_start: float
    el_end: float
    prompt_cue: str


CAMERA_PRESETS: dict[str, CameraPreset] = {
    p.key: p
    for p in (
        CameraPreset(
            "static",
            "Static front",
            0.0,
            0.0,
            10.0,
            10.0,
            "a steady, locked-off wide static shot looking straight-on across the room",
        ),
        CameraPreset(
            "orbit_right_60",
            "Orbit right 60°",
            0.0,
            60.0,
            10.0,
            18.0,
            "a smooth arc shot sweeping rightward around the subject at slow speed while rising gently to a three-quarter view on the right",
        ),
        CameraPreset(
            "orbit_left_60",
            "Orbit left 60°",
            0.0,
            -60.0,
            10.0,
            18.0,
            "a smooth arc shot sweeping leftward around the subject at slow speed while rising gently to a three-quarter view on the left",
        ),
        CameraPreset(
            "orbit_right_90",
            "Orbit right 90°",
            0.0,
            90.0,
            8.0,
            20.0,
            "a smooth arc shot sweeping ninety degrees rightward around the subject at slow speed while rising gently to a high three-quarter view on the right",
        ),
        CameraPreset(
            "crane_orbit",
            "Crane up + orbit",
            0.0,
            45.0,
            6.0,
            28.0,
            "a sweeping arc shot rising smoothly around the subject at slow speed to a high elevated three-quarter viewpoint",
        ),
        CameraPreset(
            "low_heroic",
            "Low heroic arc",
            0.0,
            35.0,
            -8.0,
            4.0,
            "a low-angle arc shot sweeping rightward around the subject from below at slow speed",
        ),
    )
}


def resolve_env(env: Mapping[str, str] | None = None) -> tuple[Path, Path, Path]:
    """Return `(actionmesh_python, actionmesh_repo, model_store)` from env / `h3.env`."""
    source: dict[str, str] = dict(os.environ if env is None else env)
    if env is None:
        wf_dir = str(REPO_ROOT / "workflows")
        if wf_dir not in sys.path:
            sys.path.insert(0, wf_dir)
        import h3_env

        h3_env.load()
        source = dict(os.environ)

    keys = ("H3_ACTIONMESH_PYTHON", "H3_ACTIONMESH_REPO", "H3_MODEL_STORE")
    missing = [k for k in keys if not source.get(k, "").strip() or not Path(source[k].strip()).exists()]
    if missing:
        raise RuntimeError(
            f"ActionMeshV2 4D is not set up here: h3.env has no usable {', '.join(missing)}"
        )
    return Path(source["H3_ACTIONMESH_PYTHON"]), Path(source["H3_ACTIONMESH_REPO"]), Path(source["H3_MODEL_STORE"])


def _run_ff(*args: str) -> str:
    done = subprocess.run(args, capture_output=True, text=True, timeout=300)
    if done.returncode:
        raise ValueError((done.stderr.strip().splitlines() or ["The clip could not be read"])[-1])
    return done.stderr + done.stdout


def probe_video(path: Path) -> dict[str, Any]:
    """Probe duration, resolution, HDR transfer, and audio presence on a local clip."""
    try:
        raw = _run_ff(
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,width,height,duration,color_transfer:format=duration",
            "-of",
            "json",
            *_CLIP_INPUT,
            str(path),
        )
    except ValueError:
        raise ValueError("There is no video in that file, or it is not an MP4, MOV, MKV or WebM") from None
    info = json.loads(raw)
    streams = info.get("streams", [])
    videos = [s for s in streams if s.get("codec_type") == "video"]
    if not videos:
        raise ValueError("There is no video in that file")
    v0 = videos[0]
    dur = float(v0.get("duration") or info.get("format", {}).get("duration") or 0.0)
    if dur <= 0:
        raise ValueError("The clip does not say how long it is")
    return {
        "seconds": dur,
        "width": int(v0.get("width") or 0),
        "height": int(v0.get("height") or 0),
        "has_sound": any(s.get("codec_type") == "audio" for s in streams),
        "hdr": v0.get("color_transfer") in _HDR_TRANSFERS,
    }


def longest_length(seconds: float, start_s: float = 0.0) -> int:
    """Return the longest `ACTIONMESH_LENGTHS` frame count that fits from `start_s`."""
    room = round((seconds - start_s) * h3_rules.FPS)
    fits = [n for n in ACTIONMESH_LENGTHS if n <= room]
    if not fits:
        need = ACTIONMESH_LENGTHS[0] / h3_rules.FPS
        raise ValueError(f"The clip needs at least {need:.1f} seconds from its start")
    return fits[-1]


def prepare_clip(
    src: Path,
    out_mp4: Path,
    *,
    start_s: float = 0.0,
    frames: int | None = None,
    longest_side: int = LONGEST_SIDE,
) -> int:
    """Write a metadata-stripped, upright, `24 fps` BT.709 `yuv420p` clip snapped to `ACTIONMESH_LENGTHS`."""
    info = probe_video(src)
    if not 0.0 <= start_s < info["seconds"]:
        raise ValueError("The start is outside the clip")
    longest = longest_length(info["seconds"], start_s)
    chosen = longest if frames is None else int(frames)
    if chosen not in ACTIONMESH_LENGTHS or chosen > longest:
        allowed = ", ".join(str(n) for n in ACTIONMESH_LENGTHS if n <= longest)
        raise ValueError(f"The length must be one of {allowed} frames")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    scale = (
        f"scale=w='min(iw,{int(longest_side)})':h='min(ih,{int(longest_side)})'"
        ":force_original_aspect_ratio=decrease:force_divisible_by=2"
    )
    vf = (
        f"trim=start={start_s:.6f},setpts=PTS-STARTPTS,fps={h3_rules.FPS},"
        f"tpad=stop=3:stop_mode=clone,{scale},setsar=1,"
        f"{_FROM_HDR if info['hdr'] else ''}format=yuv420p"
    )
    _run_ff(
        "ffmpeg",
        "-v",
        "error",
        "-y",
        *_CLIP_INPUT,
        str(src),
        "-map",
        "0:v:0",
        "-vf",
        vf,
        "-frames:v",
        str(chosen),
        *_STRIP_TAGS,
        "-c:v",
        "libx264",
        "-crf",
        "12",
        "-preset",
        "fast",
        "-an",
        str(out_mp4),
    )
    return chosen


def parse_size(size: str) -> tuple[int, int]:
    parts = str(size).lower().split("x")
    if len(parts) != 2 or not all(p.isdigit() for p in parts):
        raise ValueError(f"Expected WxH size, got {size!r}")
    w, h = int(parts[0]), int(parts[1])
    if w < 128 or h < 128:
        raise ValueError(f"Size too small: {size!r}")
    return w, h


def build_lift_cmd(
    python_exe: Path | str,
    *,
    input_path: Path | str,
    output_dir: Path | str,
    asset: Path | str | None = None,
    mask_video: Path | str | None = None,
    start_frame: int = 0,
    stride: int = 2,
    max_frames: int | None = None,
    target_frames: int | None = None,
    fps: float = 24.0,
    seed: int = 42,
    padding: float = 0.1,
    face_decimation: int = 100_000,
    no_gpu_gate: bool = False,
) -> list[str]:
    """Build the isolated worker command for mesh-only 4D lifting."""
    cmd = [
        str(python_exe),
        str(WORKER_PATH),
        "lift",
        "--input",
        str(input_path),
        "--output",
        str(output_dir),
        "--start-frame",
        str(int(start_frame)),
        "--stride",
        str(int(stride)),
        "--fps",
        str(float(fps)),
        "--seed",
        str(int(seed)),
        "--padding",
        str(float(padding)),
        "--face-decimation",
        str(int(face_decimation)),
    ]
    if asset is not None:
        cmd += ["--asset", str(asset)]
    if mask_video is not None:
        cmd += ["--mask-video", str(mask_video)]
    if max_frames is not None:
        cmd += ["--max-frames", str(int(max_frames))]
    if target_frames is not None:
        cmd += ["--target-frames", str(int(target_frames))]
    if no_gpu_gate:
        cmd.append("--no-gpu-gate")
    return cmd


def build_render_cmd(
    python_exe: Path | str,
    *,
    verts_path: Path | str,
    out_mp4: Path | str,
    size: str = "1024x768",
    preset: str | None = "orbit_right_60",
    az_start: float | None = None,
    az_end: float | None = None,
    el_start: float | None = None,
    el_end: float | None = None,
    fov: float = 40.0,
    margin: float = 1.05,
    floor: bool = True,
    spp: int = 4,
    mi_variant: str = "llvm_ad_rgb",
    sheet: Path | str | None = None,
) -> list[str]:
    """Build the isolated worker command for CPU/GPU Mitsuba analytical clay rendering."""
    parse_size(size)
    cmd = [
        str(python_exe),
        str(WORKER_PATH),
        "render",
        "--verts",
        str(verts_path),
        "--out",
        str(out_mp4),
        "--size",
        str(size),
        "--fov",
        str(float(fov)),
        "--margin",
        str(float(margin)),
        "--spp",
        str(int(spp)),
        "--mi-variant",
        str(mi_variant),
        "--floor" if floor else "--no-floor",
    ]
    if preset is not None:
        if preset not in CAMERA_PRESETS:
            raise ValueError(f"Unknown preset {preset!r}; choose from {', '.join(CAMERA_PRESETS)}")
        cmd += ["--preset", preset]
    else:
        for flag, val in (
            ("--az-start", az_start),
            ("--az-end", az_end),
            ("--el-start", el_start),
            ("--el-end", el_end),
        ):
            if val is not None:
                cmd += [flag, str(float(val))]
    if sheet is not None:
        cmd += ["--sheet", str(sheet)]
    return cmd


def build_composite_cmd(
    python_exe: Path | str,
    *,
    gbuffer_path: Path | str,
    verts_path: Path | str,
    out_mp4: Path | str,
    mask_out: Path | str | None = None,
    sheet: Path | str | None = None,
    scale: float = 0.78,
    spp: int = 4,
    z_bias: float = 0.015,
    mi_variant: str = "llvm_ad_rgb",
) -> list[str]:
    """Build the isolated worker command for shared-camera surfel + 4D mesh Z-compositing."""
    cmd = [
        str(python_exe),
        str(WORKER_PATH),
        "composite",
        "--gbuffer",
        str(gbuffer_path),
        "--verts",
        str(verts_path),
        "--out",
        str(out_mp4),
        "--scale",
        str(float(scale)),
        "--spp",
        str(int(spp)),
        "--z-bias",
        str(float(z_bias)),
        "--mi-variant",
        str(mi_variant),
    ]
    if mask_out is not None:
        cmd += ["--mask-out", str(mask_out)]
    if sheet is not None:
        cmd += ["--sheet", str(sheet)]
    return cmd

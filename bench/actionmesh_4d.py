#!/usr/bin/env python3
"""ActionMeshV2 4D moving-subject camera-orbit CLI (mesh-only, zero DINOv3 / zero TripoSplat).

Examples:
    <comfy venv python> bench/actionmesh_4d.py presets
    <comfy venv python> bench/actionmesh_4d.py lift clip.mp4 --out-dir DIR --start-s 0.5 --frames 141 --preset orbit_right_60
    <comfy venv python> bench/actionmesh_4d.py lift clip.mp4 --out-dir DIR --mask-video sam31_mask.mp4 --preset crane_orbit
    <comfy venv python> bench/actionmesh_4d.py render --verts DIR/anim_verts.npz --out DIR/orbit_left.mp4 --preset orbit_left_60
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parent
if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))

from _lib import actionmesh_4d as am  # noqa: E402


def _cmd_presets() -> int:
    print(f"{'PRESET':<16} {'AZIMUTH':<14} {'ELEVATION':<12} LABEL")
    for p in am.CAMERA_PRESETS.values():
        az = f"{p.az_start:+.0f}°→{p.az_end:+.0f}°"
        el = f"{p.el_start:+.0f}°→{p.el_end:+.0f}°"
        print(f"{p.key:<16} {az:<14} {el:<12} {p.label}")
        print(f"  cue: {p.prompt_cue}")
    return 0


def _run_worker(cmd: list[str], env: dict[str, str]) -> int:
    done = subprocess.run(cmd, env=env)
    return int(done.returncode)


def _cmd_lift(args: argparse.Namespace) -> int:
    py_exe, _repo, model_store = am.resolve_env()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "H3_MODEL_STORE": str(model_store), "PYTHONDONTWRITEBYTECODE": "1"}

    inp = Path(args.input)
    prep_clip: Path | None = None
    target_frames = args.frames
    start_frame = args.start_frame
    if inp.is_file() and not args.raw_input:
        prep_clip = out_dir / "prepared_clip.mp4"
        chosen = am.prepare_clip(inp, prep_clip, start_s=args.start_s, frames=args.frames)
        inp = prep_clip
        target_frames = chosen
        start_frame = 0
        print(f"Prepared clean clip ({chosen}f @ 24 fps) -> {prep_clip}", flush=True)

    lift_cmd = am.build_lift_cmd(
        py_exe,
        input_path=inp,
        output_dir=out_dir,
        asset=args.asset,
        mask_video=args.mask_video,
        start_frame=start_frame,
        stride=args.stride,
        max_frames=args.max_frames,
        target_frames=target_frames,
        fps=args.fps,
        seed=args.seed,
        padding=args.padding,
        face_decimation=args.face_decimation,
    )
    rc = _run_worker(lift_cmd, env)
    if prep_clip is not None and args.cleanup_prep and prep_clip.exists():
        prep_clip.unlink()
    if rc != 0:
        return rc

    if args.preset:
        out_mp4 = out_dir / f"{args.preset}_{args.size}.mp4"
        sheet = out_dir / f"{args.preset}_{args.size}_sheet.jpg" if not args.no_sheet else None
        render_cmd = am.build_render_cmd(
            py_exe,
            verts_path=out_dir / "anim_verts.npz",
            out_mp4=out_mp4,
            size=args.size,
            preset=args.preset,
            floor=args.floor,
            spp=args.spp,
            mi_variant=args.mi_variant,
            sheet=sheet,
        )
        return _run_worker(render_cmd, env)
    return 0


def _cmd_render(args: argparse.Namespace) -> int:
    py_exe, _repo, model_store = am.resolve_env()
    env = {**os.environ, "H3_MODEL_STORE": str(model_store), "PYTHONDONTWRITEBYTECODE": "1"}
    cmd = am.build_render_cmd(
        py_exe,
        verts_path=args.verts,
        out_mp4=args.out,
        size=args.size,
        preset=args.preset,
        az_start=args.az_start,
        az_end=args.az_end,
        el_start=args.el_start,
        el_end=args.el_end,
        fov=args.fov,
        margin=args.margin,
        floor=args.floor,
        spp=args.spp,
        mi_variant=args.mi_variant,
        sheet=args.sheet,
    )
    return _run_worker(cmd, env)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("presets", help="List built-in camera presets and prompt cues")

    pl = sub.add_parser("lift", help="Prepare a clip, lift a 4D mesh, and optionally render a clay guide")
    pl.add_argument("input", help="Source video file or folder of RGBA frames")
    pl.add_argument("--out-dir", required=True)
    pl.add_argument("--asset", default=None, help="Optional Y-up GLB/OBJ posed as frame 0 ({Video + 3D} -> 4D)")
    pl.add_argument("--mask-video", default=None, help="Optional external mask video or RGBA PNG folder (e.g. SAM 3.1)")
    pl.add_argument("--start-s", type=float, default=0.0, help="Start offset in seconds (video prep)")
    pl.add_argument("--frames", type=int, default=141, help="Target dual-clock frames (90, 141, 192, ...)")
    pl.add_argument("--start-frame", type=int, default=0, help="Used only for folders or --raw-input")
    pl.add_argument("--stride", type=int, default=2, help="Sample every n-th frame before CubicSpline upsample")
    pl.add_argument("--max-frames", type=int, default=None)
    pl.add_argument("--fps", type=float, default=24.0)
    pl.add_argument("--seed", type=int, default=42)
    pl.add_argument("--padding", type=float, default=0.1)
    pl.add_argument("--face-decimation", type=int, default=100_000)
    pl.add_argument("--raw-input", action="store_true", help="Skip ffmpeg clip prep")
    pl.add_argument("--cleanup-prep", action="store_true", help="Delete prepared_clip.mp4 after lifting")
    pl.add_argument("--preset", choices=tuple(am.CAMERA_PRESETS), default="orbit_right_60")
    pl.add_argument("--size", default="1024x768")
    pl.add_argument("--floor", action=argparse.BooleanOptionalAction, default=True)
    pl.add_argument("--spp", type=int, default=4)
    pl.add_argument("--mi-variant", default="llvm_ad_rgb")
    pl.add_argument("--no-sheet", action="store_true")

    pr = sub.add_parser("render", help="Re-render an existing anim_verts.npz from any camera angle (CPU)")
    pr.add_argument("--verts", required=True)
    pr.add_argument("--out", required=True)
    pr.add_argument("--size", default="1024x768")
    pr.add_argument("--preset", choices=tuple(am.CAMERA_PRESETS), default=None)
    pr.add_argument("--az-start", type=float, default=None)
    pr.add_argument("--az-end", type=float, default=None)
    pr.add_argument("--el-start", type=float, default=None)
    pr.add_argument("--el-end", type=float, default=None)
    pr.add_argument("--fov", type=float, default=40.0)
    pr.add_argument("--margin", type=float, default=1.05)
    pr.add_argument("--floor", action=argparse.BooleanOptionalAction, default=True)
    pr.add_argument("--spp", type=int, default=4)
    pr.add_argument("--mi-variant", default="llvm_ad_rgb")
    pr.add_argument("--sheet", default=None)

    args = ap.parse_args()
    if args.command == "presets":
        return _cmd_presets()
    if args.command == "lift":
        return _cmd_lift(args)
    return _cmd_render(args)


if __name__ == "__main__":
    raise SystemExit(main())

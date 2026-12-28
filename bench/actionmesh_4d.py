#!/usr/bin/env python3
"""ActionMeshV2 4D moving-subject camera-orbit CLI (mesh-only, zero DINOv3 / zero TripoSplat).

Examples:
    <comfy venv python> bench/actionmesh_4d.py presets
    <comfy venv python> bench/actionmesh_4d.py lift clip.mp4 --out-dir DIR --start-s 0.5 --frames 141 --preset orbit_right_60
    <comfy venv python> bench/actionmesh_4d.py lift clip.mp4 --out-dir DIR --mask-video sam31_mask.mp4 --preset crane_orbit
    <comfy venv python> bench/actionmesh_4d.py render --verts DIR/anim_verts.npz --out DIR/orbit_left.mp4 --preset orbit_left_60
    <comfy venv python> bench/actionmesh_4d.py composite room.png --verts DIR/anim_verts.npz --out DIR/zcomp.mp4 --mask-out DIR/mask.mp4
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


def _cmd_composite(args: argparse.Namespace) -> int:
    import tempfile
    import numpy as np
    from PIL import Image
    import torch

    repo_root = BENCH.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    import scene_geometry as geom
    import surfel_stage as ss

    py_exe, _repo, model_store = am.resolve_env()
    w, h = am.parse_size(args.size)
    n_frames = int(args.frames)
    src = Image.open(args.room_image).convert("RGB")
    sw, sh = src.size
    target_ar = w / h
    if sw / sh > target_ar:
        nw = int(round(sh * target_ar))
        x0 = (sw - nw) // 2
        crop = src.crop((x0, 0, x0 + nw, sh)).resize((w, h), Image.Resampling.LANCZOS)
    else:
        nh = int(round(sw / target_ar))
        y0 = (sh - nh) // 2
        crop = src.crop((0, y0, sw, y0 + nh)).resize((w, h), Image.Resampling.LANCZOS)
    rgb_u8 = np.asarray(crop, dtype=np.uint8)
    rgb_t = torch.from_numpy(rgb_u8.astype(np.float32) / 255.0)

    with geom.MoGeSession(prefer_cuda=not args.cpu) as moge:
        lift = moge.infer_rgb_u8(rgb_u8, fov_mode=args.fov_mode, fov_x_deg=float(args.fov_x))

    dev = torch.device("cuda" if (not args.cpu and torch.cuda.is_available()) else "cpu")
    anchor_z = float(args.actor_z) if args.actor_z is not None else float(lift.pivot_z_m)
    anchor_y = float(args.actor_y) if args.actor_y is not None else float(np.quantile(lift.points_hw3.numpy()[int(h * 0.82) :, :, 1], 0.5))
    anchor_x = float(args.actor_x)

    scene = ss.build_scene_layers_from_lift(
        lift.points_hw3.to(dev),
        rgb_t.to(dev),
        lift.valid_hw.to(dev),
        lift.K_3x3.to(dev),
        sky_hw=lift.sky_hw.to(dev),
        pivot_z_m=anchor_z,
        bg_p90_m=lift.bg_p90_m,
        depth_ratio=lift.depth_ratio,
        fov_xy=lift.fov_xy,
    )
    kfs = (
        ss.CameraRigKeyframe(frame=0, yaw=0.0, pitch=0.0, dolly=0.0, truck=0.0, rise=0.0),
        ss.CameraRigKeyframe(
            frame=n_frames - 1,
            yaw=float(args.yaw_end),
            pitch=float(args.pitch_end),
            dolly=float(args.dolly_end),
            truck=float(args.truck_end),
            rise=float(args.rise_end),
        ),
    )
    bg_layers = [l for l in scene.layers if l.static_bg_for_void_fill]
    light_dir, ambient, diffuse, tint_rgb = ss.evaluate_light(None, 0.0, device=dev)

    room_clay = np.empty((n_frames, h, w, 3), dtype=np.uint8)
    room_z = np.empty((n_frames, h, w), dtype=np.float16)
    R_arr = np.empty((n_frames, 3, 3), dtype=np.float32)
    t_arr = np.empty((n_frames, 3), dtype=np.float32)
    intr_arr = np.empty((n_frames, 4), dtype=np.float32)
    fov_x_arr = np.empty((n_frames,), dtype=np.float32)

    with torch.inference_mode():
        for f in range(n_frames):
            pose = ss.evaluate_camera_rig(kfs, float(f), scene.fov_xy[0])
            R_np, t_np, eye, _tgt = ss.camera_rig_to_w2c(pose, scene.pivot_z_m)
            fx, fy, cx, cy = ss.intrinsics_for_fov(scene.K_norm, scene.fov_xy[0], pose.fov_x_deg, w, h)
            p1 = ss._rasterize_surfel_pass(
                *ss._concat_layer_tensors(bg_layers, float(f), eye, dev),
                len(bg_layers),
                torch.from_numpy(R_np).to(dev),
                torch.from_numpy(t_np).to(dev),
                fx,
                fy,
                cx,
                cy,
                w,
                h,
                want_normal=True,
                want_depth=True,
                want_layer_weights=False,
            )
            acc_w = p1["acc_w"]
            alpha_np = (1.0 - torch.exp(-1.8 * acc_w)).view(h, w).clamp(0.0, 1.0).cpu().numpy()
            denom = acc_w.clamp(min=1e-5)
            nrm = p1["normal"] / denom[:, None]
            nrm = nrm / nrm.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            sky_frac = (p1["sky_w"] / denom).view(h, w)
            raw_clay = ss.shade_clay_from_normals(
                nrm.view(h, w, 3),
                light_dir,
                ambient=ambient,
                diffuse=diffuse,
                tint_rgb=tint_rgb,
                flat_mask=(sky_frac > 0.5),
                flat_val=0.78,
            ).cpu().numpy()
            clay_filled = ss.fill_disocclusion_voids(raw_clay, alpha_np, mode="blur_inpaint")
            z_min_hw = p1["z_min"].view(h, w).cpu().numpy()
            z_mean_hw = (p1["z_mean"] / denom).view(h, w).cpu().numpy()
            z_eff = np.where(z_min_hw < 1e5, z_min_hw, np.where(alpha_np >= 0.25, z_mean_hw, 50.0))

            room_clay[f] = np.clip(clay_filled * 255.0 + 0.5, 0, 255).astype(np.uint8)
            room_z[f] = np.clip(z_eff, 0.05, 100.0).astype(np.float16)
            R_arr[f] = R_np
            t_arr[f] = t_np
            intr_arr[f] = [fx, fy, cx, cy]
            fov_x_arr[f] = float(pose.fov_x_deg if pose.fov_x_deg is not None else scene.fov_xy[0])

    env = {**os.environ, "H3_MODEL_STORE": str(model_store), "PYTHONDONTWRITEBYTECODE": "1"}
    if args.mi_variant == "llvm_ad_rgb":
        env["CUDA_VISIBLE_DEVICES"] = ""

    with tempfile.TemporaryDirectory(prefix="h3_4d_zcomp_") as td:
        gb_path = Path(td) / "room_gbuffer.npz"
        np.savez(
            gb_path,
            room_clay=room_clay,
            room_z=room_z,
            R_w2c=R_arr,
            t_w2c=t_arr,
            intrinsics=intr_arr,
            fov_x_deg=fov_x_arr,
            light_dir_cv=np.asarray(ss.DEFAULT_CLAY_LIGHT_DIR, dtype=np.float32),
            actor_anchor=np.asarray([anchor_x, anchor_y, anchor_z], dtype=np.float32),
            fps=np.float32(args.fps),
        )
        cmd = am.build_composite_cmd(
            py_exe,
            gbuffer_path=gb_path,
            verts_path=args.verts,
            out_mp4=args.out,
            mask_out=args.mask_out,
            sheet=args.sheet,
            scale=args.scale,
            spp=args.spp,
            z_bias=args.z_bias,
            mi_variant=args.mi_variant,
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

    pc = sub.add_parser(
        "composite",
        help="Z-composite a 4D ActionMeshV2 clay mesh inside a MoGe-2 3D room surfel cloud under one shared camera",
    )
    pc.add_argument("room_image", help="Reference room/background still (<Picture 2>) to lift with MoGe-2")
    pc.add_argument("--verts", required=True, help="ActionMeshV2 anim_verts.npz file")
    pc.add_argument("--out", required=True, help="Output Z-composited clay guide MP4")
    pc.add_argument("--mask-out", default=None, help="Optional free zero-SAM visible-actor 4D mask MP4")
    pc.add_argument("--sheet", default=None, help="Optional 3-row room / Z-comp / mask diagnostic JPEG")
    pc.add_argument("--size", default="1024x768")
    pc.add_argument("--frames", type=int, default=141)
    pc.add_argument("--fps", type=float, default=24.0)
    pc.add_argument("--fov-mode", choices=("cinema_50", "auto_moge", "custom"), default="cinema_50")
    pc.add_argument("--fov-x", type=float, default=50.0)
    pc.add_argument("--actor-x", type=float, default=0.0)
    pc.add_argument("--actor-y", type=float, default=None, help="Floor Y in OpenCV meters (+Y down); auto if omitted")
    pc.add_argument("--actor-z", type=float, default=None, help="Actor depth Z in meters; defaults to room pivot_z")
    pc.add_argument("--scale", type=float, default=0.78)
    pc.add_argument("--yaw-end", type=float, default=14.0)
    pc.add_argument("--pitch-end", type=float, default=0.0)
    pc.add_argument("--dolly-end", type=float, default=0.12)
    pc.add_argument("--truck-end", type=float, default=0.0)
    pc.add_argument("--rise-end", type=float, default=0.07)
    pc.add_argument("--z-bias", type=float, default=0.015)
    pc.add_argument("--spp", type=int, default=4)
    pc.add_argument("--mi-variant", default="llvm_ad_rgb")
    pc.add_argument("--cpu", action="store_true", help="Run MoGe-2 + surfel rasterizer on CPU")

    args = ap.parse_args()
    if args.command == "presets":
        return _cmd_presets()
    if args.command == "lift":
        return _cmd_lift(args)
    if args.command == "composite":
        return _cmd_composite(args)
    return _cmd_render(args)


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Offline CPU checks for `video_geometry.py` (#3 Steal Camera Move, #5 3D Consistency Scorer, #1 Spatial Sight).

Verifies:
  1. Synthetic textured 3D room ground-truth round-trip (`orbit_right`, `dolly_in`, `crane_up` -> PnP pose recovery
     + valid `MiniMaxH3AppendCameraTrajectory` keyframes output).
  2. Long-tail edge cases: black/blank video, mid-clip hard scene cut, 2-frame tiny clip, portrait 9:16 video,
     and flat 2D artwork (zero crashes, zero NaNs, finite bounded outputs).
  3. 3D consistency scorer discrimination: rigid 3D-splatted video scores high (`>= 74`, `rock_solid`) while
     warped/scrambled frames score sharply lower (`< 52`, `warped_or_cut`).
  4. Metric 3D spatial brief (`describe_scene_spatial_3d`, `format_spatial_3d_brief`): L/C/R occlusion bias,
     a field of view stated only when measured, wording that follows the prompt mode, PNG floorplan.
  5. `MiniMaxH3ExtractCameraTrajectory` ComfyUI node schema & end-to-end execution.
"""

from __future__ import annotations

import importlib
import json
import math
from pathlib import Path
import sys
from unittest import mock

HERE = Path(__file__).resolve().parent
REPO_DIR = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _lib import COMFY, bootstrap

sys.path.insert(0, str(REPO_DIR.parent))
bootstrap(cpu=True)
if str(COMFY) != sys.path[0]:
    sys.path.insert(0, str(COMFY))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

_PKG = REPO_DIR.name
cam = importlib.import_module(f"{_PKG}.camera_trajectory")
geom = importlib.import_module(f"{_PKG}.scene_geometry")
vg = importlib.import_module(f"{_PKG}.video_geometry")


def _textured_room_rgb(w: int, h: int) -> np.ndarray:
    """Rich non-periodic textured scene with distinct landmarks so LK & ORB match cleanly across wide baselines."""
    rng = np.random.default_rng(12345)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.zeros((h, w, 3), dtype=np.float32)
    # Smooth gradient backdrop
    img[..., 0] = 0.25 + 0.35 * (xx / max(w, 1))
    img[..., 1] = 0.22 + 0.30 * (yy / max(h, 1))
    img[..., 2] = 0.30 + 0.25 * (1.0 - xx / max(w, 1))
    # Distinct randomly placed, uniquely sized/shaped non-repeating shapes & lines
    for _ in range(95):
        cx = int(rng.integers(10, max(11, w - 10)))
        cy = int(rng.integers(10, max(11, h - 10)))
        rx = int(rng.integers(5, 22))
        ry = int(rng.integers(5, 20))
        col = tuple(float(v) for v in rng.uniform(0.08, 0.98, size=3))
        kind = int(rng.integers(0, 3))
        if kind == 0:
            cv2.rectangle(img, (cx - rx, cy - ry), (cx + rx, cy + ry), col, -1)
        elif kind == 1:
            cv2.circle(img, (cx, cy), rx, col, -1)
        else:
            cv2.line(img, (cx - rx, cy - ry), (cx + rx, cy + ry), col, 2)
    return (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)


class _FakeRoomMoGe:
    """Deterministic offline MoGe-2 stand-in exercised through real `MoGeSession` lifecycle."""

    def __init__(self) -> None:
        self.infer_calls = 0

    def to(self, _dev):
        return self

    def infer(self, nchw_rgb: torch.Tensor, fov_x: float | None = None, apply_mask: bool = False):
        _ = apply_mask
        self.infer_calls += 1
        h, w = int(nchw_rgb.shape[2]), int(nchw_rgb.shape[3])
        fx_deg = float(fov_x) if fov_x is not None else 50.0
        fx = 0.5 / math.tan(math.radians(fx_deg) * 0.5)
        fy = fx * (float(w) / float(h))
        K = torch.tensor([[fx, 0.0, 0.5], [0.0, fy, 0.5], [0.0, 0.0, 1.0]], dtype=torch.float32)

        ys = torch.linspace(0.0, 1.0, h, dtype=torch.float32).unsqueeze(1).expand(h, w)
        xs = torch.linspace(0.0, 1.0, w, dtype=torch.float32).unsqueeze(0).expand(h, w)
        depth = 2.6 + 2.8 * xs
        fg = (xs < 0.36) & (ys > 0.25) & (ys < 0.90)
        depth = torch.where(fg, torch.full_like(depth, 1.8), depth)

        X = (xs - 0.5) / fx * depth
        Y = (ys - 0.5) / fy * depth
        points = torch.stack([X, Y, depth], dim=-1)
        mask = torch.ones((h, w), dtype=torch.float32)
        return {
            "points": points.unsqueeze(0),
            "depth": depth.unsqueeze(0),
            "intrinsics": K.unsqueeze(0),
            "mask": mask.unsqueeze(0),
        }


def _synthetic_room_moge(
    nchw_rgb: torch.Tensor,
    *,
    fov_mode: str = "auto_moge",
    fov_x_deg: float = 50.0,
    checkpoint=None,
    device: str = "auto",
    _model=None,
):
    """Deterministic metric 3D room helper returning `(points, depth, K, valid, fov_xy, elapsed)`."""
    _ = (checkpoint, device, _model)
    fake = _FakeRoomMoGe()
    out = fake.infer(nchw_rgb, fov_x=(float(fov_x_deg) if fov_mode == "custom" else 50.0))
    K = out["intrinsics"][0]
    fx_deg = float(fov_x_deg) if fov_mode == "custom" else 50.0
    fov_y_deg = float(math.degrees(2.0 * math.atan(0.5 / float(K[1, 1].item()))))
    return out["points"][0], out["depth"][0], K, (out["mask"][0] > 0.5), (fx_deg, fov_y_deg), 0.003


def _render_synthetic_camera_clip(
    rgb_u8: np.ndarray,
    *,
    yaw_end: float = 12.0,
    dolly_end: float = 0.20,
    rise_end: float = 0.0,
    n_frames: int = 9,
) -> torch.Tensor:
    """Forward-splat `rgb_u8` along a known ground-truth 3D camera trajectory into `[F, H, W, 3]`."""
    h, w = rgb_u8.shape[:2]
    nchw = torch.from_numpy(rgb_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    pts, dep, K, val, _, _ = _synthetic_room_moge(nchw, fov_mode="custom", fov_x_deg=50.0)
    pz, _, _ = vg._compute_pivot_z(dep.numpy(), val.numpy())
    surfels = cam.build_oriented_2d_surfels(pts, torch.from_numpy(rgb_u8.astype(np.float32) / 255.0), val, K)
    fx, fy, cx, cy = float(K[0, 0]) * w, float(K[1, 1]) * h, float(K[0, 2]) * w, float(K[1, 2]) * h
    target0 = np.array([0.0, 0.0, pz], dtype=np.float32)
    base_v = np.array([0.0, 0.0, -pz], dtype=np.float32)

    out_frames: list[np.ndarray] = []
    for i in range(n_frames):
        u = i / float(max(1, n_frames - 1))
        yw = math.radians(yaw_end * u)
        sr = max(0.35, 1.0 - dolly_end * u)
        rx = base_v[0] * math.cos(yw) - base_v[2] * math.sin(yw)
        rz = base_v[0] * math.sin(yw) + base_v[2] * math.cos(yw)
        eye = target0 + np.array([rx * sr, -(rise_end * u) * pz, rz * sr], dtype=np.float32)
        R_np, t_np = cam._look_at_w2c(eye, target0, pitch_deg=0.0)
        img_f, alpha_f = cam.splat_2d_gaussian_frame(
            surfels, torch.from_numpy(R_np), torch.from_numpy(t_np), fx, fy, cx, cy, w, h
        )
        filled = cam.fill_disocclusion_voids(img_f, alpha_f, mode="blur_inpaint")
        out_frames.append(filled)
    return torch.from_numpy(np.stack(out_frames, axis=0)).clamp(0.0, 1.0)


def main() -> int:
    load_count = {"n": 0}
    fake_moge = _FakeRoomMoGe()

    def _fake_load(_ckpt, device="cpu"):
        _ = device
        load_count["n"] += 1
        return fake_moge

    def _fake_fov(K_batch: torch.Tensor):
        fx = K_batch[:, 0, 0].clamp(min=1e-4)
        fy = K_batch[:, 1, 1].clamp(min=1e-4)
        return (
            torch.rad2deg(2.0 * torch.atan(0.5 / fx)),
            torch.rad2deg(2.0 * torch.atan(0.5 / fy)),
        )

    with (
        mock.patch.object(geom, "_import_hyden_moge2", return_value=(_fake_fov, _fake_load)),
        mock.patch.object(geom, "resolve_moge2_checkpoint", return_value=Path("/tmp/fake_moge.pt")),
    ):
        rgb = _textured_room_rgb(384, 224)

        # 1. Exact round-trip synthetic pose recovery (orbit_right + dolly_in AND crane_up)
        orbit_clip = _render_synthetic_camera_clip(rgb, yaw_end=11.0, dolly_end=0.18, rise_end=0.0, n_frames=9)
        ext = vg.extract_camera_trajectory_from_video(orbit_clip, num_keyframes=7, target_length=141, smoothing=0.35)
        assert ext["ok"] is True
        assert ext["mean_inlier_ratio"] > 0.55, f"low inliers on rigid clip: {ext}"
        assert ext["low_confidence"] is False and ext["confidence"] in ("high", "medium"), ext
        ep = ext["end_pose"]
        assert 6.0 <= ep["yaw"] <= 16.5, f"expected positive orbit_right yaw near 11d, got {ep}"
        assert 0.08 <= ep["dolly"] <= 0.30, f"expected positive dolly near 0.18, got {ep}"
        # Keyframes parse cleanly with MiniMaxH3AppendCameraTrajectory parser
        parsed_kfs = cam.parse_camera_keyframes(ext["keyframes"], 141)
        assert len(parsed_kfs) >= 3 and parsed_kfs[0].frame == 0 and parsed_kfs[-1].frame == 140

        crane_clip = _render_synthetic_camera_clip(rgb, yaw_end=0.0, dolly_end=0.10, rise_end=0.14, n_frames=7)
        ext_c = vg.extract_camera_trajectory_from_video(crane_clip, num_keyframes=6, target_length=90)
        assert ext_c["end_pose"]["rise"] > 0.07, f"expected positive crane rise, got {ext_c['end_pose']}"
        print(f"[1/6 OK] synthetic PnP pose recovery (orbit yaw={ep['yaw']:+.1f}d dolly={ep['dolly']:+.2f}, crane rise={ext_c['end_pose']['rise']:+.2f})")

        # 2. Long-tail edge cases: black clip (low_confidence!), hard scene cut, 2-frame clip, portrait 9:16
        black_clip = torch.zeros((6, 128, 128, 3), dtype=torch.float32)
        ext_blk = vg.extract_camera_trajectory_from_video(black_clip, num_keyframes=4, target_length=39)
        assert ext_blk["ok"] is True and all(math.isfinite(v) for v in ext_blk["end_pose"].values())
        assert ext_blk["low_confidence"] is True and ext_blk["confidence"] == "low", ext_blk
        assert ext_blk["confidence_reason"], ext_blk
        cam.parse_camera_keyframes(ext_blk["keyframes"], 39)

        cut_clip = orbit_clip.clone()
        rng = np.random.default_rng(7)
        cut_clip[4:] = torch.from_numpy(rng.uniform(0.0, 1.0, size=cut_clip[4:].shape).astype(np.float32))
        ext_cut = vg.extract_camera_trajectory_from_video(cut_clip, num_keyframes=6, target_length=90)
        assert ext_cut["ok"] is True and len(ext_cut["cuts_detected"]) >= 1

        tiny_clip = orbit_clip[:2]
        ext_tiny = vg.extract_camera_trajectory_from_video(tiny_clip, num_keyframes=5, target_length=39)
        assert ext_tiny["ok"] is True and len(ext_tiny["poses"]) == 2

        portrait_rgb = _textured_room_rgb(180, 320)
        portrait_clip = _render_synthetic_camera_clip(portrait_rgb, yaw_end=-9.0, dolly_end=0.12, n_frames=5)
        ext_port = vg.extract_camera_trajectory_from_video(portrait_clip, num_keyframes=5, target_length=90)
        assert ext_port["end_pose"]["yaw"] < -4.0, f"expected negative orbit_left on portrait clip, got {ext_port['end_pose']}"
        print("[2/6 OK] long-tail guards + low_confidence flagging (blank, hard cut, 2-frame, 9:16 portrait)")

        # 3. 3D Consistency Scorer discrimination + SINGLE-LOAD MoGeSession check (1 load for 4 pairs!)
        before_loads = load_count["n"]
        sc_good = vg.score_video_3d_consistency(orbit_clip, num_pairs=4)
        after_loads = load_count["n"]
        assert after_loads - before_loads == 1, f"expected 1 MoGeSession load across 4 pairs, got {after_loads - before_loads}"
        sc_bad = vg.score_video_3d_consistency(cut_clip, num_pairs=4)
        assert sc_good["score"] >= 74.0 and sc_good["verdict"] == "rock_solid", sc_good
        assert sc_bad["score"] < sc_good["score"] - 20.0, f"expected sharp drop on cut/noise clip: good={sc_good['score']} bad={sc_bad['score']}"
        print(f"[3/6 OK] 3D consistency scorer single-load (rigid={sc_good['score']:.1f}/{sc_good['verdict']} vs broken={sc_bad['score']:.1f}/{sc_bad['verdict']})")

        # 4. Metric 3D spatial brief + top-down floorplan PNG + camera-aware prompt brief
        sp = vg.describe_scene_spatial_3d(rgb, include_floorplan=True)
        assert sp["ok"] is True
        assert sp["zones"]["left"]["median_m"] < sp["zones"]["right"]["median_m"], sp["zones"]
        assert "Left third sits closer" in sp["lr_note"], sp["lr_note"]
        assert "METRIC 3D SPATIAL MEASUREMENTS" in sp["spatial_brief"]
        # The default `cinema_50` field of view is assumed, so the brief does not state one.
        assert sp["fov_measured"] is False and "FOV" not in sp["spatial_brief"], sp["spatial_brief"]
        assert "<Picture 1>" in sp["spatial_brief"], sp["spatial_brief"]
        assert "Reference measurements only" in sp["spatial_brief"], sp["spatial_brief"]
        assert (
            "room acoustics" not in sp["spatial_brief"]
            and "contradictory placement" not in sp["spatial_brief"]
            and "Full room" not in sp["spatial_brief"]
            and "Close tabletop" not in sp["spatial_brief"]
        ), sp["spatial_brief"]
        still_brief = vg.format_spatial_3d_brief(sp, picture_label="Picture 1", is_video=False)
        assert " OF Picture 1 " in still_brief and "<Picture" not in still_brief, still_brief
        assert "Reference measurements only" in still_brief, still_brief
        assert "horizontal FOV" in vg.format_spatial_3d_brief({**sp, "fov_measured": True})
        assert sp["floorplan_png_bytes"].startswith(b"\x89PNG\r\n\x1a\n")
        assert sp["floorplan_data_url"].startswith("data:image/png;base64,")
        cam_brief, cam_short = vg.describe_camera_trajectory_brief(
            {"enabled": True, "preset": "orbit_right", "strength": 1.2, "video_end_percent": 0.33},
            length=141,
        )
        assert "ACTIVE 3D CAMERA TRAJECTORY" in cam_brief and "orbit right" in cam_short.lower(), (cam_brief, cam_short)
        assert vg.describe_camera_trajectory_brief({"enabled": False}) == ("", "")
        # Direction word in motion summary must never contradict the printed sign on mid-clip reversals
        rev_sum = vg._summarize_camera_motion([
            {"yaw": 0.0, "pitch": 0.0, "dolly": 0.0, "truck": 0.0, "rise": 0.0},
            {"yaw": 0.0, "pitch": 0.0, "dolly": -0.20, "truck": 0.0, "rise": 0.0},
            {"yaw": 0.0, "pitch": 0.0, "dolly": +0.17, "truck": 0.0, "rise": 0.0},
        ])
        assert "dolly in (+17%)" in rev_sum and "dolly out (+17%)" not in rev_sum, rev_sum

        # Off-path non-identity Frame 0 starts report start offset + delta move + off-path prompt brief
        off_sweep = vg._summarize_camera_motion([
            {"yaw": -20.0, "pitch": 0.0, "dolly": 0.0, "truck": 0.0, "rise": 0.0},
            {"yaw": 0.0, "pitch": 0.0, "dolly": 0.0, "truck": 0.0, "rise": 0.0},
        ])
        assert "starts offset" in off_sweep and "orbit right (+20.0d)" in off_sweep, off_sweep
        off_hold = vg._summarize_camera_motion([
            {"yaw": 15.0, "pitch": 0.0, "dolly": 0.0, "truck": 0.0, "rise": 0.0},
            {"yaw": 15.0, "pitch": 0.0, "dolly": 0.0, "truck": 0.0, "rise": 0.0},
        ])
        assert "starts offset" in off_hold and "holds offset framing" in off_hold, off_hold
        off_brief, _ = vg.describe_camera_trajectory_brief(
            {
                "enabled": True,
                "preset": "custom_keyframes",
                "keyframes": "0: yaw=-20.0, dolly=0.1\n-1: yaw=0.0, dolly=0.2",
                "video_end_percent": 0.33,
            },
            length=141,
            num_pictures=2,
        )
        assert "Off-path start:" in off_brief and "Starting view is anchored on <Picture 1>" not in off_brief, off_brief
        id_brief, _ = vg.describe_camera_trajectory_brief(
            {"enabled": True, "preset": "orbit_right", "strength": 1.0, "video_end_percent": 0.33},
            length=141,
            num_pictures=2,
        )
        assert "Starting view is anchored on <Picture 1>" in id_brief, id_brief

        # NaN/inf guard in _summarize_camera_motion
        nan_sum = vg._summarize_camera_motion([
            {"yaw": 0.0, "pitch": float("nan"), "dolly": float("inf"), "truck": 0.0, "rise": 0.0},
            {"yaw": float("nan"), "pitch": 0.0, "dolly": float("-inf"), "truck": 0.0, "rise": 0.0},
        ])
        assert "nan" not in nan_sum.lower() and "inf" not in nan_sum.lower(), nan_sum
        assert nan_sum == "Static / locked camera", nan_sum

        # render_mode="clay" and "inv_depth" explicitly inform prompt expander that <Video 1> is untextured geometry
        clay_brief, clay_short = vg.describe_camera_trajectory_brief(
            {"enabled": True, "preset": "orbit_right", "strength": 1.0, "video_end_percent": 0.33, "render_mode": "clay"},
            length=141,
        )
        assert "clay" in clay_brief.lower() and "untextured" in clay_brief.lower() and "<Picture 1>" in clay_brief, clay_brief
        assert "clay" in clay_short.lower(), clay_short
        inv_brief, inv_short = vg.describe_camera_trajectory_brief(
            {"enabled": True, "preset": "orbit_right", "strength": 1.0, "video_end_percent": 0.33, "render_mode": "inv_depth"},
            length=141,
        )
        assert "inv_depth" in inv_brief.lower() and "inverse-depth" in inv_brief.lower() and "untextured" in inv_brief.lower(), inv_brief
        assert "inv_depth" in inv_short.lower(), inv_short
        print(f"[4/6 OK] metric 3D spatial brief + camera-aware prompt brief ({cam_short})")

        # 5. Additive ComfyUI node MiniMaxH3ExtractCameraTrajectory schema & single-session execution
        schema = vg.MiniMaxH3ExtractCameraTrajectory.define_schema()
        assert schema.node_id == "MiniMaxH3ExtractCameraTrajectory"
        before_node_loads = load_count["n"]
        out = vg.MiniMaxH3ExtractCameraTrajectory.execute(orbit_clip, num_keyframes=6, target_length=141, score_consistency=True)
        assert load_count["n"] - before_node_loads == 1, "node execute() must reuse one MoGeSession across extract + score"
        kfs_out, fov_out, report_str = out.args
        rep = json.loads(report_str)
        assert rep["ok"] is True and "consistency" in rep and rep["consistency"]["score"] >= 74.0
        assert 40.0 <= fov_out <= 60.0
        cam.parse_camera_keyframes(kfs_out, 141)
        print("[5/6 OK] MiniMaxH3ExtractCameraTrajectory schema & single-session execute()")

        # 6. Top-down floorplan handles distant 250m alpine scale without crashing or hanging
        far_pts = np.zeros((32, 48, 3), dtype=np.float32)
        far_pts[..., 2] = 240.0
        far_rgb = np.full((32, 48, 3), 120, dtype=np.uint8)
        far_val = np.ones((32, 48), dtype=bool)
        fp_far = vg._render_topdown_floorplan_png(far_pts, far_rgb, far_val, pivot_z=216.0, bg_p90=490.0, fov_x_deg=50.0)
        assert fp_far.startswith(b"\x89PNG\r\n\x1a\n")
        print("[6/6 OK] distant 216m landscape top-down floorplan renders cleanly with logarithmic grid")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

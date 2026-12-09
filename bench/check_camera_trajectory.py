#!/usr/bin/env python3
"""Offline CPU check for `MiniMaxH3AppendCameraTrajectory` (`camera_trajectory.py`).

Tests keyframe parsing and refusals, all 4 built-in presets, WAV beat-flux
progress warping, oriented 2D-Gaussian surfel parallax + disocclusion void
filling, `HyDenMoGe.tiny_for_tests()` end-to-end execution, `H3References`
chain append (`allow_upscale=False`), and `reference_order` / `preflight_graph`
static graph resolution — with zero GPU or heavy weights required.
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

import numpy as np  # noqa: E402
import torch  # noqa: E402

_PKG = REPO_DIR.name
cam_mod = importlib.import_module(f"{_PKG}.camera_trajectory")
reference_order = importlib.import_module(f"{_PKG}.reference_order")
rc_mod = importlib.import_module(f"{_PKG}.reference_conditioning")
moge_mod = importlib.import_module(f"{_PKG}.vendor.meta_moge2.hyden_moge2")
from check_ref_prompt_labels import wired_labels  # noqa: E402
from preflight_graph import _reference_media, reference_video_report  # noqa: E402

MiniMaxH3AppendRefImage = rc_mod.MiniMaxH3AppendRefImage
RuntimeVideoReference = rc_mod.RuntimeVideoReference
HyDenMoGe = moge_mod.HyDenMoGe


def _synthetic_beat_audio(duration_s: float = 6.0, sr: int = 24000, hit_frame: int = 70) -> dict:
    n = int(round(duration_s * sr))
    wav = torch.zeros((1, 2, n), dtype=torch.float32)
    t = torch.arange(n, dtype=torch.float32) / float(sr)
    wav += 0.002 * torch.sin(2.0 * math.pi * 110.0 * t)
    s0 = int(round((hit_frame / 24.0) * sr))
    span = int(0.12 * sr)
    env = torch.exp(-torch.arange(span, dtype=torch.float32) / (0.025 * sr))
    wav[:, :, s0 : s0 + span] += 0.90 * env
    return {"waveform": wav, "sample_rate": sr}


def test_keyframes_and_presets() -> None:
    kfs = cam_mod.parse_camera_keyframes(
        "2.0s: yaw=6.0, dolly=0.12 # comment\n-1: yaw=12.0, dolly=0.24, rise=0.05\n",
        141,
    )
    assert len(kfs) == 3, kfs
    assert kfs[0].frame == 0 and kfs[0].yaw == 0.0
    assert kfs[1].frame == 48 and math.isclose(kfs[1].yaw, 6.0)
    assert kfs[2].frame == 140 and math.isclose(kfs[2].rise, 0.05)

    for bad in (
        "",
        "0: roll=5.0",
        "1.5: yaw=4.0",
        "-0.5s: yaw=4.0",
        "999: yaw=4.0",
        "0: yaw",
    ):
        try:
            cam_mod.parse_camera_keyframes(bad, 141)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for invalid keyframes {bad!r}")

    for preset in ("orbit_right", "orbit_left", "dolly_in", "crane_up", "truck_right", "truck_left"):
        pk = cam_mod.build_preset_keyframes(preset, 141, strength=1.0, depth_ratio=3.2)
        assert len(pk) == 2 and pk[0].frame == 0 and pk[1].frame == 140
        mid = cam_mod.evaluate_camera_pose(pk, 70.0)
        assert math.isclose(mid.yaw, 0.5 * pk[1].yaw, abs_tol=1e-4)
        assert math.isclose(mid.dolly, 0.5 * pk[1].dolly, abs_tol=1e-4)
        assert math.isclose(mid.rise, 0.5 * pk[1].rise, abs_tol=1e-4)

    # Shallow-depth interiors scale orbit_right amplitude up cleanly vs deep portraits
    deep_orb = cam_mod.build_preset_keyframes("orbit_right", 141, depth_ratio=3.2)[1]
    shallow_orb = cam_mod.build_preset_keyframes("orbit_right", 141, depth_ratio=1.24)[1]
    assert shallow_orb.yaw > deep_orb.yaw * 1.5, (deep_orb, shallow_orb)
    # dolly_in stays universally bold regardless of depth ratio
    assert math.isclose(
        cam_mod.build_preset_keyframes("dolly_in", 141, depth_ratio=3.2)[1].dolly,
        cam_mod.build_preset_keyframes("dolly_in", 141, depth_ratio=1.24)[1].dolly,
    )


def test_beat_progress_curve() -> None:
    aud = _synthetic_beat_audio(hit_frame=70)
    lin_none = cam_mod.compute_beat_progress_curve(141, None, 1.0)
    lin_zero = cam_mod.compute_beat_progress_curve(141, aud, 0.0)
    expected = np.linspace(0.0, 140.0, 141)
    assert np.allclose(lin_none, expected, atol=1e-6)
    assert np.allclose(lin_zero, expected, atol=1e-6)

    warped = cam_mod.compute_beat_progress_curve(141, aud, 1.2)
    diffs = np.diff(warped)
    assert math.isclose(float(warped[0]), 0.0, abs_tol=1e-6)
    assert math.isclose(float(warped[-1]), 140.0, abs_tol=1e-6)
    assert bool(np.all(diffs >= 0.0)), "beat progress curve must stay monotonic"
    beat_step = float(diffs[69:73].mean())
    quiet_step = float(diffs[10:25].mean())
    assert beat_step > quiet_step * 1.35, f"expected beat acceleration ({beat_step:.3f} vs {quiet_step:.3f})"


def test_2d_surfel_parallax_and_void_fill() -> None:
    H, W = 64, 96
    fx_n, fy_n = 1.0, 1.5
    K = torch.tensor([[fx_n, 0.0, 0.5], [0.0, fy_n, 0.5], [0.0, 0.0, 1.0]], dtype=torch.float32)

    ys = (torch.arange(H, dtype=torch.float32) + 0.5) / H
    xs = (torch.arange(W, dtype=torch.float32) + 0.5) / W
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")

    depth = torch.full((H, W), 6.0, dtype=torch.float32)
    rgb = torch.full((H, W, 3), 0.20, dtype=torch.float32)
    rgb[..., 2] = 0.80  # blue background plane at 6.0 m

    # Red foreground pillar at 2.0 m in center
    fg = (yy >= 0.30) & (yy <= 0.70) & (xx >= 0.40) & (xx <= 0.60)
    depth[fg] = 2.0
    rgb[fg] = torch.tensor([0.92, 0.12, 0.12], dtype=torch.float32)

    pts_x = (xx - 0.5) / fx_n * depth
    pts_y = (yy - 0.5) / fy_n * depth
    pts = torch.stack([pts_x, pts_y, depth], dim=-1)
    valid = torch.ones((H, W), dtype=torch.bool)

    surfels = cam_mod.build_oriented_2d_surfels(pts, rgb, valid, K)
    assert 0 < int(surfels["pos"].shape[0]) < H * W, "silhouette depth edges must be pruned"

    fx, fy, cx, cy = fx_n * W, fy_n * H, 0.5 * W, 0.5 * H

    def _render_yaw(yaw_deg: float) -> tuple[np.ndarray, np.ndarray]:
        pivot_z = 2.0
        yaw = math.radians(yaw_deg)
        eye = np.array([pivot_z * math.sin(yaw), 0.0, pivot_z - pivot_z * math.cos(yaw)], dtype=np.float32)
        target = np.array([0.0, 0.0, pivot_z], dtype=np.float32)
        R_np, t_np = cam_mod._look_at_w2c(eye, target)
        return cam_mod.splat_2d_gaussian_frame(
            surfels,
            torch.from_numpy(R_np),
            torch.from_numpy(t_np),
            fx,
            fy,
            cx,
            cy,
            W,
            H,
        )

    img0, a0 = _render_yaw(0.0)
    img_r, a_r = _render_yaw(+12.0)
    img_l, a_l = _render_yaw(-12.0)

    assert float((a0 < 0.25).mean()) < 0.08
    # Disocclusion void appears on opposite sides of the foreground pillar under +12 vs -12 deg
    left_void_r = float((a_r[22:42, 20:42] < 0.25).mean())
    right_void_r = float((a_r[22:42, 54:76] < 0.25).mean())
    left_void_l = float((a_l[22:42, 20:42] < 0.25).mean())
    right_void_l = float((a_l[22:42, 54:76] < 0.25).mean())
    assert right_void_r > left_void_r and left_void_l > right_void_l, (
        f"expected opposite-side parallax disocclusion voids: R=({left_void_r:.3f},{right_void_r:.3f}) "
        f"L=({left_void_l:.3f},{right_void_l:.3f})"
    )

    for mode in ("blur_inpaint", "grey"):
        filled = cam_mod.fill_disocclusion_voids(img_r, a_r, mode=mode)
        assert filled.shape == (H, W, 3) and np.isfinite(filled).all()
        assert float(filled.min()) >= 0.0 and float(filled.max()) <= 1.0


def test_node_execute_and_static_graph() -> None:
    tiny = HyDenMoGe.tiny_for_tests().cpu()
    fake_img = torch.rand((1, 64, 96, 3), dtype=torch.float32)

    # 1. Direct render_camera_trajectory_from_image with tiny MoGe-2
    frames, stats = cam_mod.render_camera_trajectory_from_image(
        fake_img,
        length=12,
        preset="orbit_right",
        canvas_width=128,
        canvas_height=128,
        moge_supersample=1,
        device="cpu",
        _model=tiny,
    )
    assert frames.shape == (12, 128, 128, 3), frames.shape
    assert torch.isfinite(frames).all() and stats["canvas"] == [128, 128]

    # 2. Full MiniMaxH3AppendCameraTrajectory.execute chained after MiniMaxH3AppendRefImage
    orig_infer = cam_mod.infer_moge2_points

    def _tiny_infer(nchw_rgb, **kwargs):
        kwargs["device"] = "cpu"
        kwargs["_model"] = tiny
        return orig_infer(nchw_rgb, **kwargs)

    still_out = MiniMaxH3AppendRefImage.execute(
        fake_img,
        {"size_policy": "max", "dit_short_edge": 1024, "allow_upscale": False},
        {"qwen_view": "separate", "qwen_short_edge": 512},
    )
    with mock.patch.object(cam_mod, "infer_moge2_points", side_effect=_tiny_infer):
        out = cam_mod.MiniMaxH3AppendCameraTrajectory.execute(
            fake_img,
            length=12,
            preset="crane_up",
            canvas_width=128,
            canvas_height=128,
            references=still_out[0],
        )
    refs, preview, report_json, splat_hud = out[0], out[1], out[2], out[3]
    assert len(refs) == 2 and isinstance(refs[1], RuntimeVideoReference)
    assert refs[1].loaded_fps == 24.0
    assert refs[1].soundtrack is None
    assert refs[1].allow_upscale is False
    assert refs[1].use_vae is True
    assert preview.shape == (12, 128, 128, 3)
    assert splat_hud.shape == (12, 128, 384, 3), splat_hud.shape
    assert torch.isfinite(splat_hud).all()
    assert isinstance(out.ui, dict) and "images" in out.ui and "text" in out.ui, out.ui
    parsed = json.loads(report_json)
    assert parsed["preset"] == "crane_up" and parsed["frames"] == 12
    assert "depth_ratio" in parsed and "resolved_end_pose" in parsed

    # 3. Static reference_order + preflight_graph chain resolution
    graph = {
        "10": {"class_type": "LoadImage", "inputs": {"image": "still.png"}},
        "1": {"class_type": "MiniMaxH3AppendRefImage", "inputs": {"image": ["10", 0]}},
        "2": {
            "class_type": "MiniMaxH3AppendCameraTrajectory",
            "inputs": {
                "references": ["1", 0],
                "image": ["10", 0],
                "length": 141,
                "preset": "orbit_right",
            },
        },
        "3": {
            "class_type": "MiniMaxH3ReferenceConditioning",
            "inputs": {
                "references": ["2", 0],
                "prompt": "test",
                "width": 1344,
                "height": 768,
                "length": 141,
            },
        },
    }
    plan = reference_order.plan_for(graph["3"]["inputs"], graph)
    assert reference_order.assign_labels(plan) == ["<Picture 1>", "<Video 1>"], plan
    media, _, typed = _reference_media(graph["3"]["inputs"], graph)
    assert typed and media["ref_videos.ref_video_0"] == ["2", 1], media

    broken = json.loads(json.dumps(graph))
    del broken["2"]["inputs"]["image"]
    try:
        reference_order.plan_for(broken["3"]["inputs"], broken)
    except reference_order.ChainError:
        pass
    else:
        raise AssertionError("missing image link on MiniMaxH3AppendCameraTrajectory must raise ChainError")


def test_shipped_camera_splat_workflow() -> None:
    wf_path = REPO_DIR / "workflows" / "h3_image_ref_camera_splat_pika_api.json"
    assert wf_path.is_file(), f"missing shipped workflow {wf_path}"
    g = json.loads(wf_path.read_text(encoding="utf-8"))
    assert g["51"]["class_type"] == "MiniMaxH3AppendCameraTrajectory"
    assert g["70"]["class_type"] == "MiniMaxH3GuideLatent"
    assert g["70"]["inputs"]["frame_idx"] == 0 and g["70"]["inputs"]["single_frame"] is False
    assert g["135"]["class_type"] == "MiniMaxH3ReleaseReferences"
    assert math.isclose(float(g["135"]["inputs"]["video_end_percent"]), 0.33, abs_tol=1e-6)
    labels = wired_labels(g["5"]["inputs"], g)
    assert labels == ["<Picture 1>", "<Video 1>"], labels
    media, _policies, typed = _reference_media(g["5"]["inputs"], g)
    assert typed is True and "ref_videos.ref_video_0" in media
    rep = "\n".join(reference_video_report(media, g, 141))
    assert "448x256" in rep, rep


def main() -> int:
    test_keyframes_and_presets()
    print("[1/5 OK] keyframe parsing, refusals, presets & cosine interpolation")
    test_beat_progress_curve()
    print("[2/5 OK] WAV beat-flux progress curve (identity at 0.0, monotonic acceleration on hits)")
    test_2d_surfel_parallax_and_void_fill()
    print("[3/5 OK] oriented 2D-Gaussian surfels: depth-edge pruning, opposite-side parallax voids & fill modes")
    test_node_execute_and_static_graph()
    print("[4/5 OK] HyDenMoGe.tiny_for_tests() execute(), H3References chain & static preflight resolution")
    test_shipped_camera_splat_workflow()
    print("[5/5 OK] h3_image_ref_camera_splat_pika_api.json wiring + static reference walkers")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

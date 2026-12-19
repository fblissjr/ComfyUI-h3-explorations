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
geom_mod = importlib.import_module(f"{_PKG}.scene_geometry")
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
    orig_lift = cam_mod.lift_scene_geometry

    def _tiny_lift(nchw_rgb, **kwargs):
        kwargs["device"] = "cpu"
        kwargs["_model"] = tiny
        return orig_lift(nchw_rgb, **kwargs)

    still_out = MiniMaxH3AppendRefImage.execute(
        fake_img,
        {"size_policy": "max", "dit_short_edge": 1024, "allow_upscale": False},
        {"qwen_view": "separate", "qwen_short_edge": 512},
    )
    with mock.patch.object(cam_mod, "lift_scene_geometry", side_effect=_tiny_lift):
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
    assert parsed["preset"] == "crane_up" and parsed["frames"] == 12 and parsed["render_mode"] == "rgb"
    assert "depth_ratio" in parsed and "resolved_end_pose" in parsed

    # 2b. Verify render_mode="clay" and render_mode="inv_depth" via MiniMaxH3AppendCameraTrajectory
    with mock.patch.object(cam_mod, "lift_scene_geometry", side_effect=_tiny_lift):
        out_clay = cam_mod.MiniMaxH3AppendCameraTrajectory.execute(
            fake_img,
            length=12,
            preset="crane_up",
            canvas_width=128,
            canvas_height=128,
            references=still_out[0],
            render_mode="clay",
        )
        out_inv = cam_mod.MiniMaxH3AppendCameraTrajectory.execute(
            fake_img,
            length=12,
            preset="crane_up",
            canvas_width=128,
            canvas_height=128,
            references=still_out[0],
            render_mode="inv_depth",
        )
    assert out_clay[1].shape == (12, 128, 128, 3) and torch.isfinite(out_clay[1]).all()
    assert float(out_clay[1].min()) >= 0.0 and float(out_clay[1].max()) <= 1.0
    assert float((out_clay[1] - preview).abs().mean()) > 0.02, "clay mode must differ from rgb mode"
    assert json.loads(out_clay[2])["render_mode"] == "clay"
    assert out_inv[1].shape == (12, 128, 128, 3) and torch.isfinite(out_inv[1]).all()
    assert float((out_inv[1][..., 0] - out_inv[1][..., 1]).abs().max()) < 1e-4, "inv_depth must be grayscale"
    assert json.loads(out_inv[2])["render_mode"] == "inv_depth"
    try:
        cam_mod.render_camera_trajectory_from_image(fake_img, length=12, render_mode="wireframe", _model=tiny)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for invalid render_mode")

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


def test_scene_geometry_hygiene_sky_dome_and_grid() -> None:
    # 1. Letterbox border detection excludes black cinema bars without masking uniform synthetic frames
    H, W = 120, 200
    rng = np.random.default_rng(42)
    scene = rng.uniform(0.2, 0.9, size=(H, W, 3)).astype(np.float32)
    scene[:16, :, :] = 0.0
    scene[-16:, :, :] = 0.0
    lb = geom_mod.detect_letterbox_mask(scene)
    assert bool(lb[:14, :].all()) and bool(lb[-14:, :].all()), "top/bottom cinema bars must be detected"
    assert not bool(lb[22:-22, :].any()), "active scene interior must stay unmasked"
    # Uniform blank frame must NOT be fully masked
    blank = np.zeros((H, W, 3), dtype=np.float32)
    assert not bool(geom_mod.detect_letterbox_mask(blank).any())

    # 2. Depth TURBO colormap pins masked sky to far navy (never bright foreground red) and letterbox to charcoal
    depth = np.full((H, W), 4.0, dtype=np.float32)
    depth[16:40, :] = 0.0  # masked sky band
    depth[60:90, 70:130] = 1.2  # near foreground
    moge_ok = np.ones((H, W), dtype=bool)
    moge_ok[16:40, :] = False
    val, sky, border = geom_mod.clean_depth_masks(scene, depth, moge_ok, apply_border_hygiene=True)
    assert bool(border[:14, :].all()) and bool(sky[20:36, :].all())
    turbo = geom_mod.depth_to_turbo_rgb(depth, val, sky_hw=sky, border_hw=border)
    sky_patch = turbo[22:34, 50:150]
    assert int(sky_patch[..., 0].mean()) < 50 and int(sky_patch[..., 2].mean()) >= int(sky_patch[..., 0].mean()), (
        f"sky pixels must stay cool/dark navy, not foreground red: {sky_patch.mean(axis=(0, 1))}"
    )

    # 3. Sky-dome surfels fill outdoor horizons cleanly under camera orbit
    fx_n, fy_n = 1.0, 1.5
    K = torch.tensor([[fx_n, 0.0, 0.5], [0.0, fy_n, 0.5], [0.0, 0.0, 1.0]], dtype=torch.float32)
    ys = (torch.arange(H, dtype=torch.float32) + 0.5) / H
    xs = (torch.arange(W, dtype=torch.float32) + 0.5) / W
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    d_t = torch.from_numpy(np.where(val, depth, 4.0))
    pts = torch.stack([(xx - 0.5) / fx_n * d_t, (yy - 0.5) / fy_n * d_t, d_t], dim=-1)
    rgb_t = torch.from_numpy(scene)
    s_no_sky = cam_mod.build_oriented_2d_surfels(pts, rgb_t, torch.from_numpy(val), K)
    s_with_sky = cam_mod.build_oriented_2d_surfels(
        pts, rgb_t, torch.from_numpy(val), K, sky_hw=torch.from_numpy(sky), sky_dome_z=30.0
    )
    assert int(s_with_sky["pos"].shape[0]) > int(s_no_sky["pos"].shape[0])
    # Splat at f0: sky-dome drops void fraction across the sky band dramatically
    eye0 = np.zeros(3, dtype=np.float32)
    R0, t0 = cam_mod._look_at_w2c(eye0, np.array([0.0, 0.0, 2.0], dtype=np.float32))
    _, a_no = cam_mod.splat_2d_gaussian_frame(s_no_sky, torch.from_numpy(R0), torch.from_numpy(t0), fx_n * W, fy_n * H, 0.5 * W, 0.5 * H, W, H)
    _, a_yes = cam_mod.splat_2d_gaussian_frame(s_with_sky, torch.from_numpy(R0), torch.from_numpy(t0), fx_n * W, fy_n * H, 0.5 * W, 0.5 * H, W, H)
    assert float((a_yes[20:36, :] < 0.25).mean()) < float((a_no[20:36, :] < 0.25).mean()) - 0.5

    # 4. Logarithmic grid step scales cleanly from macro (0.8m) to alpine (500m)
    assert geom_mod.nice_grid_step(0.8) <= 0.25
    assert geom_mod.nice_grid_step(12.0) == 2.0
    assert 50.0 <= geom_mod.nice_grid_step(500.0) <= 100.0


def test_shipped_camera_splat_workflow() -> None:
    for fname, expect_extract, expect_base in (
        ("h3_image_ref_camera_splat_pika_api.json", False, False),
        ("h3_video_extract_camera_transfer_pika_api.json", True, False),
        ("h3_image_ref_camera_splat_base_api.json", False, True),
    ):
        wf_path = REPO_DIR / "workflows" / fname
        assert wf_path.is_file(), f"missing shipped workflow {wf_path}"
        g = json.loads(wf_path.read_text(encoding="utf-8"))
        assert g["51"]["class_type"] == "MiniMaxH3AppendCameraTrajectory", fname
        assert g["70"]["class_type"] == "MiniMaxH3GuideLatent", fname
        assert g["70"]["inputs"]["frame_idx"] == 0 and g["70"]["inputs"]["single_frame"] is False, fname
        assert g["135"]["class_type"] == "MiniMaxH3ReleaseReferences", fname
        assert math.isclose(float(g["135"]["inputs"]["video_end_percent"]), 0.33, abs_tol=1e-6), fname
        if expect_extract:
            assert g["214"]["class_type"] == "MiniMaxH3ExtractCameraTrajectory", fname
            assert g["51"]["inputs"]["preset"] == "custom_keyframes", fname
            assert g["51"]["inputs"]["keyframes"] == ["214", 0], fname
            assert g["51"]["inputs"]["fov_mode"] == "custom", fname
            assert g["51"]["inputs"]["fov_x_deg"] == ["214", 1], fname
        if expect_base:
            assert not any(n.get("class_type") == "MiniMaxH3LoRABranch" for n in g.values()), fname
        labels = wired_labels(g["5"]["inputs"], g)
        assert labels == ["<Picture 1>", "<Video 1>"], (fname, labels)
        media, _policies, typed = _reference_media(g["5"]["inputs"], g)
        assert typed is True and "ref_videos.ref_video_0" in media
        rep = "\n".join(reference_video_report(media, g, 141))
        assert "448x256" in rep, (fname, rep)


def test_depth_to_grayscale_rgb() -> None:
    from PIL import Image

    h, w = 25, 41
    depth = np.linspace(1.0, 10.0, h * w, dtype=np.float32).reshape(h, w)
    valid = np.ones((h, w), dtype=bool)
    valid[:3, :] = False  # sky / invalid band
    depth[0, :] = 0.0
    depth[1, :] = float("nan")

    gray_np = geom_mod.depth_to_grayscale_rgb(depth, valid)
    gray_t = geom_mod.depth_to_grayscale_rgb(torch.from_numpy(depth), torch.from_numpy(valid))
    assert gray_np.shape == (h, w, 3) and gray_np.dtype == np.uint8
    assert np.array_equal(gray_np, gray_t), "NumPy and PyTorch inputs must produce identical grayscale maps"
    assert np.array_equal(gray_np[..., 0], gray_np[..., 1]) and np.array_equal(gray_np[..., 0], gray_np[..., 2])
    assert np.all(gray_np[:3, :, :] == 0), "invalid pixels must remain pure black (0, 0, 0)"
    # Nearer valid pixels are strictly brighter than farther valid pixels; farthest valid sits at floor ~ 15
    assert int(gray_np[3, 0, 0]) == 255
    assert int(gray_np[-1, -1, 0]) == round(0.06 * 255)
    assert int(gray_np[3, 0, 0]) > int(gray_np[h // 2, w // 2, 0]) > int(gray_np[-1, -1, 0])

    # Exact pixel-for-pixel agreement with make_geometry_pictures.py formula (valid depth > 0.05)
    dep_t = torch.from_numpy(depth)
    val_t = torch.from_numpy(valid) & torch.isfinite(dep_t) & (dep_t > 0.05)
    inv_t = torch.where(val_t, 1.0 / dep_t.clamp(min=0.05), torch.zeros_like(dep_t))
    lo_t, hi_t = torch.quantile(inv_t[val_t], 0.02), torch.quantile(inv_t[val_t], 0.98)
    d_ref = ((inv_t - lo_t) / (hi_t - lo_t).clamp(min=1e-6)).clamp(0.0, 1.0)
    d_ref = torch.where(val_t, 0.06 + 0.94 * d_ref, torch.zeros_like(d_ref))
    arr_ref = (d_ref.numpy() * 255.0 + 0.5).astype(np.uint8)
    rgb_ref = np.asarray(Image.fromarray(arr_ref, mode="L").resize((82, 50), Image.BICUBIC).convert("RGB"), dtype=np.uint8)
    resized = geom_mod.depth_to_grayscale_rgb(depth, valid, size_wh=(82, 50))
    assert resized.shape == (50, 82, 3) and resized.dtype == np.uint8
    assert np.array_equal(geom_mod.depth_to_grayscale_rgb(depth, valid), np.repeat(arr_ref[..., None], 3, axis=2))
    assert np.array_equal(resized, rgb_ref)

    # Equivalence with nearness_to_grayscale_rgb (as computed by app/camera_preview._measure_focus_depth)
    zs = depth[valid]
    z_near = float(np.quantile(zs, 0.02))
    z_far = float(np.quantile(zs, 0.98))
    nearness = np.zeros_like(depth, dtype=np.float32)
    inv_gap = 1.0 / z_near - 1.0 / z_far
    nearness[valid] = np.clip((1.0 / depth[valid] - 1.0 / z_far) / inv_gap, 0.0, 1.0)
    from_near = geom_mod.nearness_to_grayscale_rgb(nearness, valid)
    assert int(np.max(np.abs(gray_np.astype(np.int16) - from_near.astype(np.int16)))) <= 1

    # Edge cases: all-invalid -> all zeros; constant valid -> floor on valid, 0 on invalid
    all_zero = geom_mod.depth_to_grayscale_rgb(depth, np.zeros_like(valid))
    assert np.all(all_zero == 0)
    const_dep = np.full((8, 8), 3.0, dtype=np.float32)
    const_val = np.ones((8, 8), dtype=bool)
    const_val[0, 0] = False
    const_gray = geom_mod.depth_to_grayscale_rgb(const_dep, const_val)
    assert np.all(const_gray[0, 0] == 0) and np.all(const_gray[1:, 1:] == round(0.06 * 255))

    # Validation refusals
    for bad_call in (
        lambda: geom_mod.depth_to_grayscale_rgb(depth, valid[:10, :]),
        lambda: geom_mod.depth_to_grayscale_rgb(depth, valid, quantiles=(0.8, 0.2)),
        lambda: geom_mod.depth_to_grayscale_rgb(depth, valid, valid_floor=1.0),
        lambda: geom_mod.depth_to_grayscale_rgb(depth, valid, size_wh=(0, 32)),
        lambda: geom_mod.nearness_to_grayscale_rgb(nearness, valid[:5, :]),
    ):
        try:
            bad_call()
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError for invalid grayscale depth inputs")


def test_psd_clamp_nan_points_and_hud_render_mode() -> None:
    # 1. Strongly anisotropic grazing surfel where naive independent clamp breaks PSD -> zero NaN/inf
    surfels = {
        "pos": torch.tensor([[0.0, 0.0, 0.80]], dtype=torch.float32),
        "tu": torch.tensor([[0.30, 0.025, 0.0]], dtype=torch.float32),
        "tv": torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32),
        "rgb": torch.tensor([[0.8, 0.4, 0.2]], dtype=torch.float32),
    }
    R = torch.eye(3, dtype=torch.float32)
    t = torch.zeros(3, dtype=torch.float32)
    img, alp = cam_mod.splat_2d_gaussian_frame(surfels, R, t, 200.0, 200.0, 32.0, 32.0, 64, 64)
    assert np.isfinite(img).all() and np.isfinite(alp).all(), "PSD clamp must prevent NaN/inf on grazing anisotropic splats"
    assert float(alp[32, 32]) > 0.2

    # 2. NaN in invalid points_hw3 pixel does not poison neighbor surfels
    H, W = 32, 48
    K = torch.tensor([[1.0, 0.0, 0.5], [0.0, 1.5, 0.5], [0.0, 0.0, 1.0]], dtype=torch.float32)
    ys = (torch.arange(H, dtype=torch.float32) + 0.5) / H
    xs = (torch.arange(W, dtype=torch.float32) + 0.5) / W
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    d = torch.full((H, W), 3.0, dtype=torch.float32)
    pts = torch.stack([(xx - 0.5) * d, (yy - 0.5) / 1.5 * d, d], dim=-1)
    pts[16, 24, :] = float("nan")
    val = torch.ones((H, W), dtype=torch.bool)
    val[16, 24] = False
    s_nan = cam_mod.build_oriented_2d_surfels(pts, torch.full((H, W, 3), 0.5), val, K)
    assert torch.isfinite(s_nan["pos"]).all() and torch.isfinite(s_nan["tu"]).all() and torch.isfinite(s_nan["tv"]).all()

    # 3. Preview sheet Tile #4 header includes render_mode and clay+grey HUD avoids double-blending
    dummy = np.full((64, 64, 3), 128, dtype=np.uint8)
    dummy_f = np.full((64, 64, 3), 0.5, dtype=np.float32)
    base_stats = {
        "fov_deg": [50.0, 30.0],
        "pivot_z_m": 2.5,
        "bg_p90_m": 4.0,
        "preset": "orbit_right",
        "resolved_end_pose": {"yaw": 10.0, "dolly": 0.2, "rise": 0.0},
        "void_frac_max": 0.05,
        "canvas": [448, 256],
        "void_fill": "blur_inpaint",
    }
    sh_rgb = cam_mod._build_node_preview_sheet(dummy, dummy, dummy_f, dummy_f, {**base_stats, "render_mode": "rgb"})
    sh_clay = cam_mod._build_node_preview_sheet(dummy, dummy, dummy_f, dummy_f, {**base_stats, "render_mode": "clay"})
    # Bottom-right tile header strip (row 1, col 1) must differ when render_mode changes
    y_hdr = 8 + (256 + 22 + 8)
    x_hdr = 8 + (448 + 8)
    assert float((sh_rgb[0, y_hdr : y_hdr + 22, x_hdr : x_hdr + 448] - sh_clay[0, y_hdr : y_hdr + 22, x_hdr : x_hdr + 448]).abs().sum()) > 0.5

    tiny = HyDenMoGe.tiny_for_tests().cpu()
    fake_img = torch.rand((1, 64, 96, 3), dtype=torch.float32)
    frames_c, stats_c, hud_c, sheet_c = cam_mod.render_camera_trajectory_with_diagnostics(
        fake_img,
        length=6,
        preset="orbit_right",
        void_fill="grey",
        render_mode="clay",
        canvas_width=128,
        canvas_height=128,
        moge_supersample=1,
        device="cpu",
        _model=tiny,
        build_diagnostics=True,
    )
    assert hud_c is not None and sheet_c is not None and torch.isfinite(hud_c).all() and stats_c["render_mode"] == "clay"


def main() -> int:
    test_keyframes_and_presets()
    print("[1/8 OK] keyframe parsing, refusals, presets & cosine interpolation")
    test_beat_progress_curve()
    print("[2/8 OK] WAV beat-flux progress curve (identity at 0.0, monotonic acceleration on hits)")
    test_2d_surfel_parallax_and_void_fill()
    print("[3/8 OK] oriented 2D-Gaussian surfels: depth-edge pruning, opposite-side parallax voids & fill modes")
    test_scene_geometry_hygiene_sky_dome_and_grid()
    print("[4/8 OK] scene_geometry hygiene (letterbox mask, non-red sky depth, sky-dome surfels, nice grid)")
    test_depth_to_grayscale_rgb()
    print("[5/8 OK] scene_geometry grayscale inverse-depth helper (depth/nearness, resize, edge cases, refusals)")
    test_node_execute_and_static_graph()
    print("[6/8 OK] HyDenMoGe.tiny_for_tests() execute(), H3References chain & static preflight resolution")
    test_shipped_camera_splat_workflow()
    print("[7/8 OK] shipped camera splat workflows (pika, steal-transfer, base 16-step) + static walkers")
    test_psd_clamp_nan_points_and_hud_render_mode()
    print("[8/8 OK] PSD covariance clamp, NaN point guard, Tile #4 render_mode label & raw clay HUD")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Offline CPU verification suite for `surfel_stage.py` unified 2D-Gaussian stage engine.

Verifies without CUDA, MoGe-2 weights, or ComfyUI server:
  1. Legacy RGB & alpha parity vs `camera_trajectory.splat_2d_gaussian_frame` (`MAE < 1e-4`).
  2. Smoothed half-Lambert clay normals, sky `0.78` parity, and monotonic relighting sweeps.
  3. Globally locked `inv_depth` stability across camera motion (zero frame-to-frame flicker).
  4. Two-pass 3D Z-occlusion, opacity `> 0.5` z-gate (halo-free feathered edges), and void isolation.
  5. `carve_mask` ghost elimination on Layer 0 prior to foreground actor insertion.
  6. Vertigo dolly-zoom (`fov_x_deg` keyframing) and rack-focus `dof_rgb`.
  7. Camera-space 3D stereo audio panning (`@pan`, `@gain`) parsed by `sound_cues.parse_sound_cues`.
  8. Moving-camera `depth_band_mask` & `disocclusion_mask` -> `codec_prune.compute_prune_masks(valid_mask=...)`.

    CUDA_VISIBLE_DEVICES= <comfy venv python> bench/check_surfel_stage.py
"""

from __future__ import annotations

import importlib
import json
import math
import sys
from pathlib import Path
from unittest import mock

from _lib import COMFY, bootstrap, case, finish

bootstrap(cpu=True)

REPO = Path(__file__).resolve().parent.parent
if str(REPO.parent) not in sys.path:
    sys.path.insert(0, str(REPO.parent))
if str(COMFY) != sys.path[0]:
    sys.path.insert(0, str(COMFY))

import numpy as np  # noqa: E402
import torch  # noqa: E402

_PKG = REPO.name
cam = importlib.import_module(f"{_PKG}.camera_trajectory")
cp = importlib.import_module(f"{_PKG}.codec_prune")
geom = importlib.import_module(f"{_PKG}.scene_geometry")
sc = importlib.import_module(f"{_PKG}.sound_cues")
ss = importlib.import_module(f"{_PKG}.surfel_stage")
ssn = importlib.import_module(f"{_PKG}.surfel_stage_nodes")
rc_mod = importlib.import_module(f"{_PKG}.reference_conditioning")
reference_order = importlib.import_module(f"{_PKG}.reference_order")
moge_mod = importlib.import_module(f"{_PKG}.vendor.meta_moge2.hyden_moge2")


def _make_synthetic_room(
    h: int = 96,
    w: int = 160,
    *,
    fov_deg: float = 50.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build a deterministic sloped room depth map + K_norm + RGB + valid + sky masks."""
    fx_n = 0.5 / math.tan(math.radians(fov_deg * 0.5))
    fy_n = fx_n * (float(w) / float(h))
    K = torch.tensor([[fx_n, 0.0, 0.5], [0.0, fy_n, 0.5], [0.0, 0.0, 1.0]], dtype=torch.float32)

    yy, xx = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
    u_n = (xx + 0.5) / float(w)
    v_n = (yy + 0.5) / float(h)

    # Corner-shaped room: left half slopes closer (`2.0..4.0m`), right half sits at `3.0..4.5m`
    z = 3.2 - 1.2 * (1.0 - v_n) + 0.8 * (u_n - 0.5).abs()
    # Add foreground pillar in the center-left (`x` around 0.35..0.48) at z = 1.5m
    pillar = (u_n >= 0.36) & (u_n <= 0.46) & (v_n >= 0.20)
    z = torch.where(pillar, torch.full_like(z, 1.50), z)

    x_m = ((u_n - 0.5) / fx_n) * z
    y_m = ((v_n - 0.5) / fy_n) * z
    pts = torch.stack([x_m, y_m, z], dim=-1)

    rgb = torch.zeros((h, w, 3), dtype=torch.float32)
    rgb[..., 0] = 0.25 + 0.50 * torch.sin(u_n * 6.0) * 0.5 + 0.25
    rgb[..., 1] = 0.30 + 0.40 * v_n
    rgb[..., 2] = 0.35 + 0.35 * (1.0 - u_n)
    rgb[pillar] = torch.tensor([0.72, 0.42, 0.22])

    sky = (v_n < 0.14) & (~pillar)
    valid = ~sky
    return pts, rgb, valid, sky, K


def _r2v_pose(cam_kf: cam.CameraKeyframe, pivot_z: float) -> ss.CameraRigKeyframe:
    return ss.CameraRigKeyframe(
        frame=cam_kf.frame,
        yaw=cam_kf.yaw,
        pitch=cam_kf.pitch,
        dolly=cam_kf.dolly,
        truck=cam_kf.truck,
        rise=cam_kf.rise,
    )


def case_legacy_rgb_parity() -> None:
    pts, rgb, valid, sky, K = _make_synthetic_room()
    pz, p90, dr = geom.compute_pivot_z(pts[..., 2], valid)
    sky_z = max(p90 * 2.8, pz * 5.0)
    legacy_surfels = cam.build_oriented_2d_surfels(pts, rgb, valid, K, sky_hw=sky, sky_dome_z=sky_z)
    scene = ss.build_scene_layers_from_lift(
        pts, rgb, valid, K, sky_hw=sky, sky_dome_z=sky_z, pivot_z_m=pz, bg_p90_m=p90, depth_ratio=dr
    )
    assert scene.num_surfels() == int(legacy_surfels["pos"].shape[0])

    out_w, out_h = 160, 96
    fx = float(K[0, 0].item()) * out_w
    fy = float(K[1, 1].item()) * out_h
    cx = float(K[0, 2].item()) * out_w
    cy = float(K[1, 2].item()) * out_h

    for preset in ("orbit_right", "crane_up"):
        kfs = cam.build_preset_keyframes(preset, 61, strength=1.0, depth_ratio=dr)
        for frame_t in (0.0, 30.0, 60.0):
            lp = cam.evaluate_camera_pose(kfs, frame_t)
            rig_p = _r2v_pose(lp, pz)
            R_np, t_np, _, _ = ss.camera_rig_to_w2c(rig_p, pz)
            img_ref, alp_ref = cam.splat_2d_gaussian_frame(
                legacy_surfels, torch.from_numpy(R_np), torch.from_numpy(t_np), fx, fy, cx, cy, out_w, out_h
            )
            fil_ref = cam.fill_disocclusion_voids(img_ref, alp_ref, mode="blur_inpaint")
            res = ss.splat_stage_frame(scene, rig_p, frame_t, out_w, out_h, channels=("rgb",), void_fill="blur_inpaint")
            mae_rgb = float(np.abs(res["rgb"] - fil_ref).mean())
            mae_alp = float(np.abs(res["alpha"] - alp_ref).mean())
            assert mae_rgb < 1e-4, f"{preset} f={frame_t} RGB MAE={mae_rgb}"
            assert mae_alp < 1e-4, f"{preset} f={frame_t} Alpha MAE={mae_alp}"


def case_clay_normals_and_relighting() -> None:
    h, w = 96, 160
    K = torch.tensor([[1.0, 0.0, 0.5], [0.0, 1.0 * w / h, 0.5], [0.0, 0.0, 1.0]], dtype=torch.float32)
    yy, xx = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
    u_n = (xx + 0.5) / float(w)
    v_n = (yy + 0.5) / float(h)
    # V-shaped corridor: left wall slopes away toward center (+X/+Z -> normal faces right-front),
    # right wall slopes away from center (-X/+Z -> normal faces left-front).
    z = 3.2 - 1.2 * (u_n - 0.5).abs()
    pts = torch.stack([((u_n - 0.5) / float(K[0, 0])) * z, ((v_n - 0.5) / float(K[1, 1])) * z, z], dim=-1)
    rgb = torch.full((h, w, 3), 0.5, dtype=torch.float32)
    sky = v_n < 0.15
    valid = ~sky

    scene = ss.build_scene_layers_from_lift(pts, rgb, valid, K, sky_hw=sky, sky_dome_z=20.0, pivot_z_m=2.8, bg_p90_m=3.5, depth_ratio=1.3)
    pose0 = ss.CameraRigKeyframe(frame=0)

    # Default light keeps sky near 0.78 flat clay value and walls between 0.3..0.9
    res_def = ss.splat_stage_frame(scene, pose0, 0.0, w, h, channels=("clay",))
    clay_def = res_def["clay"]
    assert abs(float(clay_def[4, w // 2, 0]) - 0.78) < 0.02, f"expected sky ~0.78, got {clay_def[4, w // 2, 0]}"

    # Relighting sweep: az=-70 (light on left; right wall facing left receives more light) vs az=+70
    l_left = (ss.LightKeyframe(frame=0, azimuth_deg=-70.0, elevation_deg=15.0),)
    l_right = (ss.LightKeyframe(frame=0, azimuth_deg=+70.0, elevation_deg=15.0),)
    c_left = ss.splat_stage_frame(scene, pose0, 0.0, w, h, channels=("clay",), light_kfs=l_left)["clay"]
    c_right = ss.splat_stage_frame(scene, pose0, 0.0, w, h, channels=("clay",), light_kfs=l_right)["clay"]

    lw_under_left = float(c_left[h // 2, w // 4, 0])
    rw_under_left = float(c_left[h // 2, (3 * w) // 4, 0])
    lw_under_right = float(c_right[h // 2, w // 4, 0])
    rw_under_right = float(c_right[h // 2, (3 * w) // 4, 0])
    assert rw_under_left > lw_under_left + 0.08, (rw_under_left, lw_under_left)
    assert lw_under_right > rw_under_right + 0.08, (lw_under_right, rw_under_right)


def case_locked_inv_depth_stability() -> None:
    pts, rgb, valid, sky, K = _make_synthetic_room()
    scene = ss.build_scene_layers_from_lift(pts, rgb, valid, K, sky_hw=sky)
    w, h = 160, 96
    res0 = ss.splat_stage_frame(scene, ss.CameraRigKeyframe(frame=0), 0.0, w, h, channels=("inv_depth",))
    res1 = ss.splat_stage_frame(scene, ss.CameraRigKeyframe(frame=10, truck=0.05), 10.0, w, h, channels=("inv_depth",))
    inv0, inv1 = res0["inv_depth"], res1["inv_depth"]
    # Foreground pillar (`u ~ 0.41, v ~ 0.5`) must be much brighter than far upper wall (`u ~ 0.85, v ~ 0.25`)
    near_val = float(inv0[int(0.55 * h), int(0.41 * w), 0])
    far_val = float(inv0[int(0.25 * h), int(0.85 * w), 0])
    sky_val = float(inv0[4, int(0.80 * w), 0])
    assert near_val > far_val + 0.35, (near_val, far_val)
    assert sky_val <= far_val and sky_val < 0.12, sky_val
    # Locked global z bounds: stationary yaw/truck should not cause exposure jumps on background patch
    assert abs(far_val - float(inv1[int(0.25 * h), int(0.80 * w), 0])) < 0.08


def case_z_occlusion_opacity_and_void_isolation() -> None:
    pts, rgb, valid, sky, K = _make_synthetic_room()
    scene = ss.build_scene_layers_from_lift(pts, rgb, valid, K, sky_hw=sky, pivot_z_m=2.8, bg_p90_m=3.6, depth_ratio=1.5)

    # Bright green actor card with soft feathered alpha edge (`op < 0.5` on border, `1.0` interior)
    ah, aw = 64, 48
    ay, ax = torch.meshgrid(torch.linspace(-1, 1, ah), torch.linspace(-1, 1, aw), indexing="ij")
    dist = torch.sqrt(ax * ax + ay * ay)
    alpha_card = (1.0 - (dist - 0.55) / 0.45).clamp(0.0, 1.0)
    rgb_card = torch.zeros((ah, aw, 3), dtype=torch.float32)
    rgb_card[..., 1] = 0.95  # vivid green

    # Start in front of pillar (x=-0.3m, z=1.1m), move behind pillar (x=-0.22m, z=2.4m), pillar is at z=1.5m
    traj = ss.ActorTrajectory(
        waypoints=(
            ss.ActorWaypoint(frame=0, x_m=-0.22, y_m=0.35, z_m=1.10),
            ss.ActorWaypoint(frame=10, x_m=-0.22, y_m=0.35, z_m=2.40),
        )
    )
    actor = ss.build_planar_card_layer(
        rgb_card, alpha_card, layer_id=2, name="actor", kind="actor_card",
        width_m=0.75, orientation_mode="cylindrical_y", max_grid=64, trajectory=traj,
    )
    # Shadow decal with opacity <= 0.42 (< 0.5 z-gate)
    shadow = ss.build_shadow_decal_layer(layer_id=3, trajectory=traj)
    assert float(shadow.opacity.max().item()) <= 0.48

    scene2 = scene.with_layer(actor).with_layer(shadow)
    w, h = 160, 96

    # Frame 0 (z=1.1m in front of z=1.5m pillar): visible mask high over pillar center `(y=55, x=65)`
    r_front = ss.splat_stage_frame(
        scene2, ss.CameraRigKeyframe(frame=0), 0.0, w, h, channels=("rgb", "layer_masks"), void_fill="blur_inpaint"
    )
    m_front = r_front["layer_masks"][2]
    assert float(m_front[int(0.55 * h), int(0.41 * w)]) > 0.70, float(m_front[int(0.55 * h), int(0.41 * w)])

    # Frame 10 (z=2.4m behind z=1.5m pillar): pillar pixels hide the actor (`layer_mask < 0.15`)
    r_back = ss.splat_stage_frame(
        scene2, ss.CameraRigKeyframe(frame=10), 10.0, w, h, channels=("rgb", "layer_masks"), void_fill="blur_inpaint"
    )
    m_back = r_back["layer_masks"][2]
    assert float(m_back[int(0.55 * h), int(0.41 * w)]) < 0.15, float(m_back[int(0.55 * h), int(0.41 * w)])

    # Void-isolation test: shift camera hard left (yaw=-28°) so left edge has disocclusion voids;
    # green actor centered on screen must NOT smear bright green into the far-right/left void border!
    r_pan = ss.splat_stage_frame(
        scene2, ss.CameraRigKeyframe(frame=0, yaw=-28.0), 0.0, w, h, channels=("rgb", "disocclusion_mask"), void_fill="blur_inpaint"
    )
    void_px = r_pan["disocclusion_mask"] > 0.5
    if bool(void_px.any()):
        far_void_g = float(r_pan["rgb"][:, :6, 1].mean())
        assert far_void_g < 0.75, f"green actor leaked into void border: g={far_void_g}"


def case_carve_mask_ghost_removal() -> None:
    pts, rgb, valid, sky, K = _make_synthetic_room()
    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    # Paint a bright magenta target box inside Layer 0 and carve it out
    carve = torch.zeros((h, w), dtype=torch.float32)
    carve[40:70, 90:120] = 1.0
    rgb_c = rgb.clone()
    rgb_c[carve > 0.5] = torch.tensor([1.0, 0.0, 1.0])

    scene_carved = ss.build_scene_layers_from_lift(pts, rgb_c, valid, K, sky_hw=sky, carve_mask=carve)
    res = ss.splat_stage_frame(scene_carved, ss.CameraRigKeyframe(frame=0), 0.0, w, h, channels=("rgb",))
    # Inside carved patch, bright magenta (`R~1, G~0, B~1`) was replaced by Telea room fill (`G > 0.15`)
    patch_g = float(res["rgb"][50:60, 100:110, 1].mean())
    assert patch_g > 0.15, f"expected Telea fill replacing carved magenta box, got green={patch_g}"


def case_dolly_zoom_and_rack_focus() -> None:
    pts, rgb, valid, sky, K = _make_synthetic_room()
    scene = ss.build_scene_layers_from_lift(pts, rgb, valid, K, sky_hw=sky, pivot_z_m=1.5)
    w, h = 160, 96

    # Place centered bright box card at z=1.5m (width_m=0.6m)
    card = ss.build_planar_card_layer(
        torch.ones((32, 32, 3)), torch.ones((32, 32)), layer_id=2, name="fg_box",
        width_m=0.60, anchor="center", orientation_mode="world_fixed", max_grid=48,
        trajectory=ss.ActorTrajectory(waypoints=(ss.ActorWaypoint(frame=0, x_m=0.0, y_m=0.0, z_m=1.50),)),
    )
    scene_box = scene.with_layer(card)

    # Compare baseline (`dolly=0, fov=50`) vs Vertigo zoom-out (`dolly=+0.4 -> eye at z=0.6, dist=0.9`, fov widened)
    base_fov = float(scene.fov_xy[0])
    # Exact Vertigo scale: new distance = 0.9 vs old distance = 1.5 -> tan(fov_new/2) = tan(fov_base/2) * (1.5 / 0.9)
    vertigo_fov = math.degrees(2.0 * math.atan(math.tan(math.radians(base_fov * 0.5)) * (1.5 / 0.9)))
    r_a = ss.splat_stage_frame(scene_box, ss.CameraRigKeyframe(frame=0, dolly=0.0, fov_x_deg=base_fov), 0.0, w, h, channels=("layer_masks",))
    r_b = ss.splat_stage_frame(scene_box, ss.CameraRigKeyframe(frame=1, dolly=0.40, fov_x_deg=vertigo_fov), 1.0, w, h, channels=("layer_masks",))
    area_a = float((r_a["layer_masks"][2] > 0.5).sum())
    area_b = float((r_b["layer_masks"][2] > 0.5).sum())
    assert 0.78 <= (area_b / max(area_a, 1.0)) <= 1.25, f"vertigo box area drifted too far: {area_a} vs {area_b}"

    # Rack-focus `dof_rgb`: high-frequency checkerboard card at z=1.5m vs background.
    yy, xx = np.mgrid[0:32, 0:32]
    chk = (((yy // 2) + (xx // 2)) % 2).astype(np.float32)
    chk_rgb = torch.from_numpy(np.stack([chk, chk, chk], axis=-1))
    card_chk = ss.build_planar_card_layer(
        chk_rgb, torch.ones((32, 32)), layer_id=2, name="chk",
        width_m=0.80, anchor="center", max_grid=48,
        trajectory=ss.ActorTrajectory(waypoints=(ss.ActorWaypoint(frame=0, x_m=0.0, y_m=0.0, z_m=1.50),)),
    )
    scene_chk = scene.with_layer(card_chk)
    r_sharp = ss.splat_stage_frame(
        scene_chk, ss.CameraRigKeyframe(frame=0, focus_z_m=1.50, aperture_px=8.0), 0.0, w, h, channels=("rgb", "dof_rgb")
    )
    r_blur = ss.splat_stage_frame(
        scene_chk, ss.CameraRigKeyframe(frame=0, focus_z_m=4.50, aperture_px=8.0), 0.0, w, h, channels=("rgb", "dof_rgb")
    )
    # Contrast on centered checkerboard (`y: 28..68, x: 60..100`) must be much higher when focused at 1.5m than 4.5m!
    std_sharp = float(r_sharp["dof_rgb"][28:68, 60:100].std())
    std_blur = float(r_blur["dof_rgb"][28:68, 60:100].std())
    assert std_sharp > std_blur + 0.05, (std_sharp, std_blur)


def case_spatial_audio_panning_and_parser() -> None:
    pts, rgb, valid, sky, K = _make_synthetic_room()
    scene = ss.build_scene_layers_from_lift(pts, rgb, valid, K, sky_hw=sky, pivot_z_m=2.5)
    traj = ss.ActorTrajectory(
        waypoints=(
            ss.ActorWaypoint(frame=0, x_m=-1.2, y_m=0.4, z_m=2.5),
            ss.ActorWaypoint(frame=12, x_m=0.0, y_m=0.4, z_m=2.5),
            ss.ActorWaypoint(frame=24, x_m=+1.2, y_m=0.4, z_m=1.2),
        ),
        audio_cue_preset="step",
        audio_cue_frames=(0, 12, 24),
    )
    actor = ss.build_planar_card_layer(
        torch.ones((24, 24, 3)), torch.ones((24, 24)), layer_id=2, name="walker", max_grid=32, trajectory=traj
    )
    scene2 = scene.with_layer(actor)
    res = ss.render_stage_sequence(
        scene2,
        (ss.CameraRigKeyframe(frame=0), ss.CameraRigKeyframe(frame=24)),
        length=25,
        out_w=160,
        out_h=96,
        channels=("rgb", "layer_masks"),
    )
    evs = sorted(res.spatial_audio_events, key=lambda e: e.frame)
    assert len(evs) == 3
    assert evs[0].pan < -0.5 and abs(evs[1].pan) < 0.05 and evs[2].pan > 0.5, evs
    assert evs[2].gain > evs[1].gain, f"closer step at z=1.2m should be louder than z=2.5m: {evs}"
    parsed = sc.parse_sound_cues(res.sound_cues_text, frame_count=25)
    assert len(parsed) == 3 and abs(parsed[0].pan - evs[0].pan) < 0.02, parsed


def case_depth_band_and_disocclusion_valid_mask() -> None:
    pts, rgb, valid, sky, K = _make_synthetic_room()
    scene = ss.build_scene_layers_from_lift(pts, rgb, valid, K, sky_hw=sky)
    kfs = (
        ss.CameraRigKeyframe(frame=0, yaw=0.0),
        ss.CameraRigKeyframe(frame=21, yaw=22.0),
    )
    res = ss.render_stage_sequence(
        scene,
        kfs,
        length=22,
        out_w=128,
        out_h=128,
        channels=("rgb", "disocclusion_mask", "depth_band_mask"),
        depth_band=(0.60, 1.0, 0.08),
    )
    assert res.rgb is not None and res.rgb.shape == (22, 128, 128, 3)
    assert res.disocclusion_mask is not None and res.disocclusion_mask.shape == (22, 128, 128)
    assert res.depth_band_mask is not None and res.depth_band_mask.shape == (22, 128, 128)
    assert 0.0 <= float(res.depth_band_mask.min()) <= float(res.depth_band_mask.max()) <= 1.0

    # Disocclusion mask feeds directly into Stage 0.1 `codec_prune.compute_prune_masks(valid_mask=...)`
    keep_valid = torch.from_numpy(1.0 - res.disocclusion_mask)
    vid_t = torch.from_numpy(res.rgb)
    pruned = cp.compute_prune_masks(
        vid_t, kind="video", mode="priority", drop_rate=0.25, vlm_drop=True, valid_mask=keep_valid
    )
    assert pruned is not None and int(pruned.dit_keep.sum().item()) >= 1


def case_surfel_stage_node_execute_and_ref_chain() -> None:
    tiny = moge_mod.HyDenMoGe.tiny_for_tests()
    orig_lift = cam.lift_scene_geometry

    def _tiny_lift(nchw_rgb, **kwargs):
        kwargs["device"] = "cpu"
        kwargs["_model"] = tiny
        return orig_lift(nchw_rgb, **kwargs)

    img = torch.rand((1, 96, 160, 3), dtype=torch.float32)
    carve = torch.zeros((1, 96, 160), dtype=torch.float32)
    carve[:, 30:70, 55:105] = 1.0
    actor_rgb = torch.rand((1, 48, 48, 3), dtype=torch.float32)
    actor_alp = torch.ones((1, 48, 48), dtype=torch.float32)

    still_out = rc_mod.MiniMaxH3AppendRefImage.execute(
        img,
        {"size_policy": "max", "dit_short_edge": 1024, "allow_upscale": False},
        {"qwen_view": "separate", "qwen_short_edge": 512},
    )

    with mock.patch.object(cam, "lift_scene_geometry", side_effect=_tiny_lift):
        out_clay = ssn.MiniMaxH3SurfelStage.execute(
            img,
            length=15,
            preset="dolly_zoom",
            render_mode="clay",
            canvas_width=128,
            canvas_height=128,
            carve_mask=carve,
            actor_image=actor_rgb,
            actor_mask=actor_alp,
            actor_keyframes="0: x=-0.6, y=0.2, z=2.5, scale=0.8\n-1: x=0.6, y=0.2, z=1.5, scale=0.9",
            actor_audio_cue="step @frames=0,7,14",
            cast_actor_shadow=True,
            light_keyframes="0: az=-40, el=35\n-1: az=40, el=35",
            depth_band_enabled=True,
            depth_band_near_q=0.45,
            depth_band_far_q=0.95,
            depth_band_feather=0.08,
            references=still_out[0],
        )
        out_dof = ssn.MiniMaxH3SurfelStage.execute(
            img,
            length=10,
            preset="orbit_right",
            render_mode="dof_rgb",
            canvas_width=128,
            canvas_height=128,
            focus_z_m=2.2,
            aperture_px=8.0,
        )

    refs, preview, disc_m, band_m, cues_txt, report_json = out_clay[0], out_clay[1], out_clay[2], out_clay[3], out_clay[4], out_clay[5]
    assert len(refs) == 2 and isinstance(refs[1], rc_mod.RuntimeVideoReference)
    assert preview.shape == (15, 128, 128, 3) and torch.isfinite(preview).all()
    assert disc_m.shape == (15, 128, 128) and band_m.shape == (15, 128, 128)
    assert "@pan=" in cues_txt
    parsed_cues = sc.parse_sound_cues(cues_txt, frame_count=15)
    assert len(parsed_cues) == 3 and parsed_cues[0].pan < 0.0 < parsed_cues[-1].pan, parsed_cues
    rep = json.loads(report_json)
    assert rep["render_mode"] == "clay" and rep["has_actor"] is True and rep["has_carve_mask"] is True
    assert rep["num_layers"] >= 3 and rep["audio_cue_events"] == 3
    assert out_dof[1].shape == (10, 128, 128, 3) and json.loads(out_dof[5])["render_mode"] == "dof_rgb"

    graph = {
        "10": {"class_type": "LoadImage", "inputs": {"image": "still.png"}},
        "1": {"class_type": "MiniMaxH3AppendRefImage", "inputs": {"image": ["10", 0]}},
        "2": {"class_type": "MiniMaxH3SurfelStage", "inputs": {"references": ["1", 0], "image": ["10", 0], "length": 141}},
        "3": {"class_type": "MiniMaxH3ReferenceConditioning", "inputs": {"references": ["2", 0], "prompt": "test", "width": 1344, "height": 768, "length": 141}},
    }
    plan = reference_order.plan_for(graph["3"]["inputs"], graph)
    assert reference_order.assign_labels(plan) == ["<Picture 1>", "<Video 1>"], plan

    # Invalid actor_audio_cue & render_mode refusals
    for bad_call in (
        lambda: ssn.MiniMaxH3SurfelStage.execute(img, length=10, render_mode="invalid"),
        lambda: ssn.parse_actor_keyframes("0: x=0, y=0, z=2", 10, audio_cue_spec="step @every=0"),
    ):
        try:
            bad_call()
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError for invalid MiniMaxH3SurfelStage input")


def main() -> int:
    case("legacy RGB & alpha parity with camera_trajectory", case_legacy_rgb_parity)
    case("smoothed clay normals, 0.78 sky & monotonic relighting", case_clay_normals_and_relighting)
    case("globally locked inv_depth stability across motion", case_locked_inv_depth_stability)
    case("3D z-occlusion, opacity z-gate & bg void isolation", case_z_occlusion_opacity_and_void_isolation)
    case("carve_mask removes subject ghost from Layer 0", case_carve_mask_ghost_removal)
    case("Vertigo dolly-zoom fov_x_deg & rack-focus dof_rgb", case_dolly_zoom_and_rack_focus)
    case("3D stereo @pan & @gain parse cleanly via sound_cues", case_spatial_audio_panning_and_parser)
    case("depth_band_mask & disocclusion valid_mask -> codec_prune", case_depth_band_and_disocclusion_valid_mask)
    case("MiniMaxH3SurfelStage execute(), @pan SoundCues & reference chain", case_surfel_stage_node_execute_and_ref_chain)
    return finish()


if __name__ == "__main__":
    sys.exit(main())

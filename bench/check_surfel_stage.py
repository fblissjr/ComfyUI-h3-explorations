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
        lambda: ssn.parse_actor_keyframes("0: x=0, y=0, z=2", 10, audio_cue_spec="laser_beam @every=4"),
    ):
        try:
            bad_call()
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError for invalid MiniMaxH3SurfelStage input")

    # Valid trailing comma in @frames=...
    p_preset, p_frames = ssn._parse_actor_audio_cue("step @frames=0,7,14,", 20)
    assert p_preset == "step" and p_frames == (0, 7, 14), (p_preset, p_frames)

    # RuntimeVideoReference carries valid_mask=(1 - disocclusion_mask) matching disc_m
    assert refs[1].valid_mask is not None
    assert refs[1].valid_mask.shape == disc_m.shape
    assert torch.allclose(refs[1].valid_mask, (1.0 - disc_m).clamp(0.0, 1.0), atol=1e-5)


def case_empty_passes_and_psd_roll_nan_guard() -> None:
    pts, rgb, valid, sky, K = _make_synthetic_room()
    scene = ss.build_scene_layers_from_lift(pts, rgb, valid, K, sky_hw=sky)
    w, h = 128, 80

    # 1. Off-screen actor & camera turned completely past the scene across all modes -> zero TypeError, finite outputs
    far_actor = ss.build_planar_card_layer(
        torch.ones((24, 24, 3)),
        torch.ones((24, 24)),
        layer_id=2,
        name="offscreen",
        max_grid=32,
        trajectory=ss.ActorTrajectory(waypoints=(ss.ActorWaypoint(frame=0, x_m=30.0, y_m=0.0, z_m=2.0),)),
    )
    scene_off = scene.with_layer(far_actor)
    all_ch = ("rgb", "clay", "inv_depth", "dof_rgb", "depth_band_mask", "layer_masks")
    res_off_actor = ss.splat_stage_frame(scene_off, ss.CameraRigKeyframe(frame=0, focus_z_m=2.0, aperture_px=6.0), 0.0, w, h, channels=all_ch)
    for k in ("rgb", "clay", "inv_depth", "dof_rgb", "depth_band_mask", "alpha"):
        assert np.isfinite(res_off_actor[k]).all(), f"non-finite in {k}"
    assert 2 in res_off_actor["layer_masks"] and float(res_off_actor["layer_masks"][2].max()) == 0.0

    # Camera facing opposite direction (yaw=180 -> empty bg pass + empty fg pass)
    res_empty_bg = ss.splat_stage_frame(scene_off, ss.CameraRigKeyframe(frame=0, yaw=180.0, dolly=-0.5, focus_z_m=2.0, aperture_px=6.0), 0.0, w, h, channels=all_ch)
    for k in ("rgb", "clay", "inv_depth", "dof_rgb", "depth_band_mask", "alpha"):
        assert np.isfinite(res_empty_bg[k]).all(), f"non-finite on empty bg pass in {k}"

    # 2. Grazing ground shadow_decal at roll=5 deg (and -5/15 deg) must remain strictly PSD with zero NaN/inf
    sh_traj = ss.ActorTrajectory(waypoints=(ss.ActorWaypoint(frame=0, x_m=0.0, y_m=0.22, z_m=0.90),))
    shadow = ss.build_shadow_decal_layer(layer_id=2, radius_x_m=0.45, radius_z_m=0.30, trajectory=sh_traj)
    scene_sh = scene.with_layer(shadow)
    for roll_deg in (5.0, -5.0, 15.0):
        res_r = ss.splat_stage_frame(
            scene_sh,
            ss.CameraRigKeyframe(frame=0, roll=roll_deg, pitch=-10.0),
            0.0,
            w,
            h,
            channels=("rgb", "clay", "inv_depth"),
        )
        for k in ("rgb", "clay", "inv_depth", "alpha"):
            assert np.isfinite(res_r[k]).all(), f"NaN/inf at roll={roll_deg} in {k}"


def case_partial_focus_z_custom_dof_and_hitchcock_default() -> None:
    # Partial focus_z_m keyframes (frame 0 omitted -> None on one side) must never TypeError
    kfs_tail = ssn.parse_stage_camera_keyframes("10: yaw=4.0, focus_z=3.2, aperture=6.0", 20)
    assert kfs_tail[0].frame == 0 and kfs_tail[0].focus_z_m is None
    mid_tail = ss.evaluate_camera_rig(kfs_tail, 5.0, 50.0)
    assert mid_tail.focus_z_m is not None and math.isclose(mid_tail.focus_z_m, 3.2, abs_tol=1e-5), mid_tail

    kfs_head = ssn.parse_stage_camera_keyframes("0: focus_z=1.8\n10: yaw=6.0", 20)
    mid_head = ss.evaluate_camera_rig(kfs_head, 5.0, 50.0)
    assert mid_head.focus_z_m is not None and math.isclose(mid_head.focus_z_m, 1.8, abs_tol=1e-5), mid_head

    # Default Hitchcock dolly-zoom keyframes widen FoV (> 50 deg) when dollying closer (+0.30)
    h3_rules = importlib.import_module(f"{_PKG}.h3_rules")
    def_kfs = ssn.parse_stage_camera_keyframes(h3_rules.SURFEL_STAGE_DEFAULTS["camera_keyframes"], 141)
    assert def_kfs[-1].dolly > 0.2 and def_kfs[-1].fov_x_deg is not None and def_kfs[-1].fov_x_deg > 65.0, def_kfs

    # custom_keyframes + dof_rgb inherits node focus_z_m & aperture_px widgets when omitted in spec
    kfs_dof = ssn.parse_stage_camera_keyframes(
        "0: yaw=0.0\n-1: yaw=5.0",
        20,
        default_focus_z_m=1.4,
        default_aperture_px=10.0,
    )
    assert all(k.focus_z_m == 1.4 and k.aperture_px == 10.0 for k in kfs_dof), kfs_dof

    tiny = moge_mod.HyDenMoGe.tiny_for_tests()
    orig_lift = cam.lift_scene_geometry

    def _tiny_lift(nchw_rgb, **kwargs):
        kwargs["device"] = "cpu"
        kwargs["_model"] = tiny
        return orig_lift(nchw_rgb, **kwargs)

    # High-contrast checkerboard so DoF blur measurably reduces contrast vs rgb
    yy, xx = np.mgrid[0:96, 0:160]
    chk = (((yy // 3) + (xx // 3)) % 2).astype(np.float32)
    img_chk = torch.from_numpy(np.stack([chk, chk, chk], axis=-1)).unsqueeze(0)
    with mock.patch.object(cam, "lift_scene_geometry", side_effect=_tiny_lift):
        out_rgb = ssn.MiniMaxH3SurfelStage.execute(
            img_chk, length=8, preset="custom_keyframes", camera_keyframes="0: yaw=0\n-1: yaw=3",
            render_mode="rgb", canvas_width=128, canvas_height=128,
        )
        out_dof = ssn.MiniMaxH3SurfelStage.execute(
            img_chk, length=8, preset="custom_keyframes", camera_keyframes="0: yaw=0\n-1: yaw=3",
            render_mode="dof_rgb", canvas_width=128, canvas_height=128, focus_z_m=0.3, aperture_px=14.0,
        )
    assert float((out_dof[1] - out_rgb[1]).abs().mean()) > 0.02, "custom_keyframes dof_rgb must apply focus_z_m/aperture_px"


def case_rgba_actor_card_sizing_and_zero_alpha() -> None:
    # 1. RGBA 4-channel card slices [:3] and does NOT upscale small cards below max_grid
    rgba_small = torch.rand((32, 32, 4), dtype=torch.float32)
    alp_small = torch.ones((32, 32), dtype=torch.float32)
    card_small = ss.build_planar_card_layer(rgba_small, alp_small, layer_id=2, name="small", max_grid=192)
    assert int(card_small.rgb.shape[-1]) == 3 and int(card_small.pos.shape[0]) == 32 * 32

    rgb_big = torch.rand((256, 256, 3), dtype=torch.float32)
    alp_big = torch.ones((256, 256), dtype=torch.float32)
    card_big = ss.build_planar_card_layer(rgb_big, alp_big, layer_id=3, name="big", max_grid=192)
    assert int(card_big.pos.shape[0]) == 192 * 192

    # 2. All-zero alpha card emits 0 surfels and does NOT dilute an overlapping opaque Pass-2 actor
    pts, rgb, valid, sky, K = _make_synthetic_room()
    scene = ss.build_scene_layers_from_lift(pts, rgb, valid, K, sky_hw=sky)
    traj = ss.ActorTrajectory(waypoints=(ss.ActorWaypoint(frame=0, x_m=0.0, y_m=0.2, z_m=1.5),))
    empty_card = ss.build_planar_card_layer(torch.ones((32, 32, 3)), torch.zeros((32, 32)), layer_id=2, name="empty", trajectory=traj)
    assert int(empty_card.pos.shape[0]) == 0
    green_rgb = torch.zeros((32, 32, 3), dtype=torch.float32)
    green_rgb[..., 1] = 1.0
    solid_card = ss.build_planar_card_layer(green_rgb, torch.ones((32, 32)), layer_id=3, name="solid", width_m=0.80, anchor="center", trajectory=traj)
    res_both = ss.splat_stage_frame(scene.with_layer(empty_card).with_layer(solid_card), ss.CameraRigKeyframe(frame=0), 0.0, 160, 96, channels=("rgb", "layer_masks"))
    assert float(res_both["layer_masks"][3][48, 80]) > 0.90

    # 3. Node execute() with [1, H, W, 4] RGBA actor_image and actor_mask=None uses channel 3 as alpha
    tiny = moge_mod.HyDenMoGe.tiny_for_tests()
    orig_lift = cam.lift_scene_geometry

    def _tiny_lift(nchw_rgb, **kwargs):
        kwargs["device"] = "cpu"
        kwargs["_model"] = tiny
        return orig_lift(nchw_rgb, **kwargs)

    bg_img = torch.full((1, 96, 160, 3), 0.2, dtype=torch.float32)
    act_rgba = torch.zeros((1, 48, 48, 4), dtype=torch.float32)
    act_rgba[..., 1] = 0.95
    act_rgba[:, :, 24:, 3] = 1.0  # right half opaque, left half transparent
    with mock.patch.object(cam, "lift_scene_geometry", side_effect=_tiny_lift):
        out_rgba = ssn.MiniMaxH3SurfelStage.execute(
            bg_img,
            length=6,
            preset="static",
            render_mode="rgb",
            canvas_width=128,
            canvas_height=128,
            actor_image=act_rgba,
            actor_mask=None,
            actor_keyframes="0: x=0.0, y=0.3, z=1.5, scale=1.0\n-1: x=0.0, y=0.3, z=1.5, scale=1.0",
            actor_audio_cue="",
            cast_actor_shadow=False,
        )
    assert out_rgba[1].shape == (6, 128, 128, 3) and torch.isfinite(out_rgba[1]).all()

    # 4. All-zero-alpha actor with cast_actor_shadow=True must NOT emit an orphan floor shadow puddle
    zero_act_rgb = torch.ones((1, 48, 48, 3), dtype=torch.float32)
    zero_act_mask = torch.zeros((1, 48, 48), dtype=torch.float32)
    solid_act_mask = torch.ones((1, 48, 48), dtype=torch.float32)
    with mock.patch.object(cam, "lift_scene_geometry", side_effect=_tiny_lift):
        out_no_act = ssn.MiniMaxH3SurfelStage.execute(
            bg_img,
            length=6,
            preset="static",
            render_mode="clay",
            canvas_width=128,
            canvas_height=128,
            actor_image=None,
            cast_actor_shadow=True,
        )
        out_zero_act = ssn.MiniMaxH3SurfelStage.execute(
            bg_img,
            length=6,
            preset="static",
            render_mode="clay",
            canvas_width=128,
            canvas_height=128,
            actor_image=zero_act_rgb,
            actor_mask=zero_act_mask,
            actor_keyframes="0: x=0.0, y=0.35, z=1.6, scale=1.0\n-1: x=0.0, y=0.35, z=1.6, scale=1.0",
            cast_actor_shadow=True,
        )
        out_solid_act = ssn.MiniMaxH3SurfelStage.execute(
            bg_img,
            length=6,
            preset="static",
            render_mode="clay",
            canvas_width=128,
            canvas_height=128,
            actor_image=zero_act_rgb,
            actor_mask=solid_act_mask,
            actor_keyframes="0: x=0.0, y=0.35, z=1.6, scale=1.0\n-1: x=0.0, y=0.35, z=1.6, scale=1.0",
            cast_actor_shadow=True,
        )
    assert torch.allclose(out_zero_act[1], out_no_act[1], atol=1e-6), "all-zero-alpha actor must not cast orphan shadow"
    rep_no_act = json.loads(out_no_act[5])
    rep_zero_act = json.loads(out_zero_act[5])
    rep_solid_act = json.loads(out_solid_act[5])
    assert rep_zero_act["num_layers"] == rep_no_act["num_layers"] + 1, (rep_no_act, rep_zero_act)
    assert rep_solid_act["num_layers"] == rep_no_act["num_layers"] + 2, (rep_no_act, rep_solid_act)


def case_shadow_clay_inv_depth_and_feet_opacity() -> None:
    # Flat horizontal floor at y=+0.35m viewed from slightly above so shadow sits cleanly on the floor
    h, w = 96, 160
    fov_deg = 50.0
    fx_n = 0.5 / math.tan(math.radians(fov_deg * 0.5))
    fy_n = fx_n * (float(w) / float(h))
    K = torch.tensor([[fx_n, 0.0, 0.5], [0.0, fy_n, 0.5], [0.0, 0.0, 1.0]], dtype=torch.float32)
    yy, xx = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
    u_n = (xx + 0.5) / float(w)
    v_n = (yy + 0.5) / float(h)
    # Sloped back wall + floor geometry (`z` varies 1.6..4.0m)
    z = 3.8 - 1.6 * v_n
    pts = torch.stack([((u_n - 0.5) / fx_n) * z, ((v_n - 0.5) / fy_n) * z, z], dim=-1)
    rgb = torch.full((h, w, 3), 0.55, dtype=torch.float32)
    valid = torch.ones((h, w), dtype=torch.bool)
    scene_bg = ss.build_scene_layers_from_lift(pts, rgb, valid, K, pivot_z_m=2.4, bg_p90_m=3.6, depth_ratio=2.0)

    # Actor standing at (0, 0.35, 1.8) with wide contact shadow underneath
    traj = ss.ActorTrajectory(waypoints=(ss.ActorWaypoint(frame=0, x_m=0.0, y_m=0.35, z_m=1.80),))
    shadow = ss.build_shadow_decal_layer(layer_id=2, radius_x_m=0.55, radius_z_m=0.35, max_opacity=0.42, trajectory=traj)
    green_rgb = torch.zeros((48, 32, 3), dtype=torch.float32)
    green_rgb[..., 1] = 0.96
    actor = ss.build_planar_card_layer(
        green_rgb, torch.ones((48, 32)), layer_id=3, name="actor", width_m=0.50, anchor="bottom_center", trajectory=traj
    )
    pose = ss.CameraRigKeyframe(frame=0, rise=0.18, pitch=-8.0)

    # 1. Shadow alone darkens clay (never brightens to ~0.766) and does NOT alter inv_depth
    r_bg = ss.splat_stage_frame(scene_bg, pose, 0.0, w, h, channels=("rgb", "clay", "inv_depth"))
    r_sh = ss.splat_stage_frame(scene_bg.with_layer(shadow), pose, 0.0, w, h, channels=("rgb", "clay", "inv_depth", "layer_masks"))
    sh_mask = r_sh["layer_masks"][2] > 0.25
    assert bool(sh_mask.any()), "expected visible contact shadow on floor"
    assert float(r_sh["clay"][sh_mask].mean()) < float(r_bg["clay"][sh_mask].mean()) - 0.10, (
        float(r_sh["clay"][sh_mask].mean()), float(r_bg["clay"][sh_mask].mean())
    )
    assert float(np.abs(r_sh["inv_depth"] - r_bg["inv_depth"]).max()) < 1e-6, "shadow_decal must not overwrite inv_depth"

    # 2. Actor standing on shadow: opaque feet stay >= 0.90 (not diluted by 0.42 shadow) and bright green
    r_act = ss.splat_stage_frame(scene_bg.with_layer(shadow).with_layer(actor), pose, 0.0, w, h, channels=("rgb", "layer_masks"))
    act_mask = r_act["layer_masks"][3] > 0.5
    ys_act, xs_act = np.nonzero(act_mask)
    assert ys_act.size > 0
    foot_row = int(ys_act.max()) - 2
    foot_cols = xs_act[ys_act == foot_row]
    assert foot_cols.size > 0
    foot_alpha = float(r_act["layer_masks"][3][foot_row, foot_cols].mean())
    foot_green = float(r_act["rgb"][foot_row, foot_cols, 1].mean())
    assert foot_alpha > 0.90, f"actor feet diluted by shadow: alpha={foot_alpha}"
    assert foot_green > 0.85, f"actor feet semi-transparent over background: g={foot_green}"


def case_carve_mask_crop_parity_and_pass2_disocclusion() -> None:
    # 1. Non-7:4 (160x160 1:1) carve_mask (NHWC [1,160,160,1]) must center-crop exactly like _fit_cover_tensor
    sq_h, sq_w = 160, 160
    cw, ch = 224, 128  # exact 7:4 aspect
    carve_nhwc = torch.zeros((1, sq_h, sq_w, 1), dtype=torch.float32)
    carve_nhwc[:, 4:24, :, :] = 1.0          # top strip cropped off by 7:4 cover fit (y0=34)
    carve_nhwc[:, 72:88, 64:96, :] = 1.0     # dead-center box preserved inside 7:4 crop
    fitted = ss._fit_cover_mask_hw(carve_nhwc, ch, cw, torch.device("cpu"))
    assert fitted.shape == (ch, cw)
    assert float(fitted[:10, :].max().item()) < 0.05, "cropped-off top strip leaked into visible 7:4 mask"
    assert float(fitted[ch // 2 - 4 : ch // 2 + 4, cw // 2 - 12 : cw // 2 + 12].mean().item()) > 0.95

    # Compare directly against _fit_cover_tensor on an identical 3-channel mask image
    mask_img = carve_nhwc.expand(-1, -1, -1, 3)
    img_fit = cam._fit_cover_tensor(mask_img, cw, ch)[0, 0]
    assert float((fitted - img_fit).abs().mean().item()) < 0.03

    # 2. Pass-2 opaque actor covering a carved background hole clears disocclusion_mask & matches void_fracs
    pts, rgb, valid, sky, K = _make_synthetic_room()
    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    carve = torch.zeros((h, w), dtype=torch.float32)
    carve[32:64, 64:96] = 1.0
    scene_hole = ss.build_scene_layers_from_lift(pts, rgb, valid, K, sky_hw=sky, carve_mask=carve)
    # Without actor: center hole is a disocclusion void (disocclusion_mask == 1.0)
    r_hole = ss.splat_stage_frame(scene_hole, ss.CameraRigKeyframe(frame=0), 0.0, w, h, channels=("rgb", "disocclusion_mask"))
    assert float(r_hole["disocclusion_mask"][44:52, 76:84].mean()) > 0.90

    # Place opaque actor directly over the center hole
    actor = ss.build_planar_card_layer(
        torch.ones((32, 32, 3)), torch.ones((32, 32)), layer_id=2, name="cover_actor",
        width_m=0.80, anchor="center",
        trajectory=ss.ActorTrajectory(waypoints=(ss.ActorWaypoint(frame=0, x_m=0.0, y_m=0.0, z_m=1.6),)),
    )
    seq = ss.render_stage_sequence(
        scene_hole.with_layer(actor),
        (ss.CameraRigKeyframe(frame=0), ss.CameraRigKeyframe(frame=4)),
        length=5,
        out_w=w,
        out_h=h,
        channels=("rgb", "disocclusion_mask"),
    )
    assert seq.disocclusion_mask is not None
    assert float(seq.disocclusion_mask[0, 44:52, 76:84].mean()) < 0.05, "Pass-2 opaque actor must clear disocclusion_mask"
    for f in range(5):
        assert math.isclose(seq.void_fracs[f], float(seq.disocclusion_mask[f].mean()), abs_tol=1e-6)


def case_inv_depth_grey_voids_clay_fringe_flat_and_depth_band() -> None:
    pts, rgb, valid, sky, K = _make_synthetic_room()
    w, h = 160, 96
    scene = ss.build_scene_layers_from_lift(pts, rgb, valid, K, sky_hw=sky)

    # 1. inv_depth with void_fill="grey" fills voids with 0.04 far depth, NOT 0.50 mid-depth
    r_inv_grey = ss.splat_stage_frame(
        scene, ss.CameraRigKeyframe(frame=0, yaw=-30.0), 0.0, w, h, channels=("inv_depth", "disocclusion_mask"), void_fill="grey"
    )
    voids = r_inv_grey["disocclusion_mask"] > 0.5
    assert bool(voids.any()), "expected disocclusion voids under yaw=-30"
    assert float(r_inv_grey["inv_depth"][voids].max()) < 0.06, float(r_inv_grey["inv_depth"][voids].max())

    # 2. clay fringe (0.15 < alpha < 0.25) on dark-shaded geometry does NOT leak 0.78 sky flat value
    no_sky_valid = torch.ones((h, w), dtype=torch.bool)
    scene_dark = ss.build_scene_layers_from_lift(pts, rgb, no_sky_valid, K, sky_hw=None)
    # Light from behind camera's opposite angle so front wall faces away -> dark clay (~0.35)
    dark_light = (ss.LightKeyframe(frame=0, azimuth_deg=180.0, elevation_deg=-45.0, ambient=0.20, diffuse=0.60),)
    r_clay = ss.splat_stage_frame(
        scene_dark, ss.CameraRigKeyframe(frame=0, yaw=-28.0), 0.0, w, h,
        channels=("clay",), void_fill="blur_inpaint", light_kfs=dark_light, return_raw=True,
    )
    fringe = (r_clay["alpha"] > 0.15) & (r_clay["alpha"] < 0.25)
    assert bool(fringe.any()), "expected partial-alpha fringe pixels"
    assert float(r_clay["raw_clay"][fringe].max()) < 0.65, f"0.78 flat leak in clay fringe: {r_clay['raw_clay'][fringe].max()}"

    # 3. Flat constant-depth scene renders mid-grey inv_depth (~0.52), not collapsed to 0.04
    flat_z = torch.full((h, w), 3.0, dtype=torch.float32)
    yy, xx = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
    u_n = (xx + 0.5) / float(w)
    v_n = (yy + 0.5) / float(h)
    flat_pts = torch.stack([((u_n - 0.5) / float(K[0, 0])) * flat_z, ((v_n - 0.5) / float(K[1, 1])) * flat_z, flat_z], dim=-1)
    scene_flat = ss.build_scene_layers_from_lift(flat_pts, rgb, no_sky_valid, K)
    r_flat = ss.splat_stage_frame(scene_flat, ss.CameraRigKeyframe(frame=0), 0.0, w, h, channels=("inv_depth",))
    flat_mean = float(r_flat["inv_depth"][10:-10, 10:-10, 0].mean())
    assert 0.40 <= flat_mean <= 0.65, f"flat constant-depth scene collapsed: {flat_mean}"

    # 4. depth_band_mask reaches 1.0 at q_hi=1.0 (far/sky) and at q_lo=0.0 (nearest foreground)
    r_far_band = ss.splat_stage_frame(scene, ss.CameraRigKeyframe(frame=0), 0.0, w, h, depth_band=(0.55, 1.0, 0.08))
    assert float(r_far_band["depth_band_mask"][4, w // 2]) > 0.99, float(r_far_band["depth_band_mask"][4, w // 2])
    r_near_band = ss.splat_stage_frame(scene, ss.CameraRigKeyframe(frame=0), 0.0, w, h, depth_band=(0.0, 0.45, 0.08))
    assert float(r_near_band["depth_band_mask"][int(0.55 * h), int(0.41 * w)]) > 0.99, float(r_near_band["depth_band_mask"][int(0.55 * h), int(0.41 * w)])


def case_beat_audio_hop_billboard_sort_nan_and_mask_flag() -> None:
    pts, rgb, valid, sky, K = _make_synthetic_room()
    w, h = 160, 96

    # 1. NaN in invalid points_hw3 pixel must NOT poison adjacent valid surfels
    pts_nan = pts.clone()
    valid_nan = valid.clone()
    pts_nan[48, 80, :] = float("nan")
    valid_nan[48, 80] = False
    scene_nan = ss.build_scene_layers_from_lift(pts_nan, rgb, valid_nan, K, sky_hw=sky)
    for l in scene_nan.layers:
        assert torch.isfinite(l.pos).all() and torch.isfinite(l.tu).all() and torch.isfinite(l.tv).all() and torch.isfinite(l.normal).all()
    r_nan = ss.splat_stage_frame(scene_nan, ss.CameraRigKeyframe(frame=0), 0.0, w, h, channels=("rgb", "clay", "inv_depth"))
    for k in ("rgb", "clay", "inv_depth"):
        assert np.isfinite(r_nan[k]).all()

    # 2. Unsorted waypoints in evaluate_actor_pose sort cleanly
    unsorted_traj = ss.ActorTrajectory(
        waypoints=(
            ss.ActorWaypoint(frame=20, x_m=2.0, y_m=0.0, z_m=2.0),
            ss.ActorWaypoint(frame=0, x_m=0.0, y_m=0.0, z_m=2.0),
        )
    )
    wp_mid = ss.evaluate_actor_pose(unsorted_traj, 10.0)
    assert math.isclose(wp_mid.x_m, 1.0, abs_tol=1e-4), wp_mid

    # 3. full_billboard faces elevated cam_eye in full 3D vs cylindrical_y staying upright
    bb_traj = ss.ActorTrajectory(waypoints=(ss.ActorWaypoint(frame=0, x_m=0.0, y_m=0.0, z_m=2.0),))
    cam_high = np.array([0.0, -2.0, 0.0], dtype=np.float32)
    bb_layer = ss.build_planar_card_layer(torch.ones((16, 16, 3)), torch.ones((16, 16)), layer_id=2, name="bb", orientation_mode="full_billboard", trajectory=bb_traj)
    cyl_layer = ss.build_planar_card_layer(torch.ones((16, 16, 3)), torch.ones((16, 16)), layer_id=3, name="cyl", orientation_mode="cylindrical_y", trajectory=bb_traj)
    _, _, _, n_bb, _ = ss.transform_layer_to_world(bb_layer, 0.0, cam_high)
    _, _, _, n_cyl, _ = ss.transform_layer_to_world(cyl_layer, 0.0, cam_high)
    to_cam_u = np.array([0.0, -2.0, -2.0], dtype=np.float32)
    to_cam_u /= float(np.linalg.norm(to_cam_u))
    assert float((n_bb[0].numpy() * to_cam_u).sum()) > 0.999 and float(n_bb[0, 1].item()) < -0.5
    assert abs(float(n_cyl[0, 1].item())) < 1e-5

    # 4. want_layer_weights respects want_masks (empty dict when layer_masks not requested)
    r_no_mask = ss.splat_stage_frame(scene_nan.with_layer(cyl_layer), ss.CameraRigKeyframe(frame=0), 0.0, w, h, channels=("rgb",))
    assert r_no_mask["layer_masks"] == {}

    # 5. Beat-warped t_val + hop_lift_m + off-screen/missing-mask occlusion in spatial audio events
    walk_traj = ss.ActorTrajectory(
        waypoints=(
            ss.ActorWaypoint(frame=0, x_m=-1.0, y_m=0.2, z_m=2.4, hop_lift_m=0.0),
            ss.ActorWaypoint(frame=24, x_m=+1.0, y_m=0.2, z_m=2.4, hop_lift_m=2.0),
        ),
        audio_cue_preset="step",
        audio_cue_frames=(12,),
    )
    walker = ss.build_planar_card_layer(torch.ones((20, 20, 3)), torch.ones((20, 20)), layer_id=2, name="walker", trajectory=walk_traj)
    t_curve = np.linspace(0.0, 24.0, 25)
    t_curve[12] = 22.0  # beat-warped far right of raw frame 12 (where x would be 0.0)
    seq_warp = ss.render_stage_sequence(
        scene_nan.with_layer(walker),
        (ss.CameraRigKeyframe(frame=0), ss.CameraRigKeyframe(frame=24)),
        length=25,
        out_w=w,
        out_h=h,
        channels=("rgb",),
        t_curve=t_curve,
    )
    assert len(seq_warp.spatial_audio_events) == 1
    ev_w = seq_warp.spatial_audio_events[0]
    assert ev_w.frame == 12 and ev_w.pan > 0.35, f"expected beat-warped right pan, got {ev_w}"

    # hop_lift_m increases 3D distance from camera origin vs unlifted
    ev_flat = ss.compute_spatial_audio_event(walker, 0, ss.CameraRigKeyframe(frame=0), scene_nan, 50.0, np.ones((8, 8), dtype=np.float32), t_eval=0.0)
    ev_hop = ss.compute_spatial_audio_event(walker, 24, ss.CameraRigKeyframe(frame=0), scene_nan, 50.0, np.ones((8, 8), dtype=np.float32), t_eval=24.0)
    assert ev_hop.distance_m > ev_flat.distance_m + 0.3, (ev_flat, ev_hop)

    # Missing mask (None) and off-screen actor both mark occluded=True
    ev_none = ss.compute_spatial_audio_event(walker, 0, ss.CameraRigKeyframe(frame=0), scene_nan, 50.0, None, t_eval=0.0)
    assert ev_none.occluded is True and ev_none.gain < ev_flat.gain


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
    case("empty/offscreen passes & PSD roll=5 deg shadow NaN guard", case_empty_passes_and_psd_roll_nan_guard)
    case("partial focus_z keyframes, custom DoF & Hitchcock default", case_partial_focus_z_custom_dof_and_hitchcock_default)
    case("RGBA actor_image, no-upscale card sizing & zero-alpha layer", case_rgba_actor_card_sizing_and_zero_alpha)
    case("shadow clay darkening, inv_depth preservation & feet opacity", case_shadow_clay_inv_depth_and_feet_opacity)
    case("non-7:4 carve_mask crop parity & Pass-2 disocclusion_mask", case_carve_mask_crop_parity_and_pass2_disocclusion)
    case("inv_depth grey voids, clay fringe, flat depth & depth_band", case_inv_depth_grey_voids_clay_fringe_flat_and_depth_band)
    case("beat-warped audio, hop lift, full_billboard, NaN & cues", case_beat_audio_hop_billboard_sort_nan_and_mask_flag)
    return finish()


if __name__ == "__main__":
    sys.exit(main())

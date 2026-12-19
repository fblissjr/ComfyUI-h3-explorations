"""Unified Multi-Layer 2D-Gaussian Surfel Stage Engine (`surfel_stage.py`).

Consolidates metric scene depth lifting, smoothed surface-normal clay shading,
globally locked inverse-depth proxies, Z-buffered 3D actor cutouts and portals,
ground-plane contact shadows, dynamic camera rigs (6-DOF + rack-FoV + rack-focus),
keyframed relighting, and camera-space 3D spatial stereo audio cue generation on
one OpenCV right-handed metric coordinate contract (`+X right, +Y down, +Z forward`,
world up `-Y`, units in meters).

Pure PyTorch + NumPy + OpenCV with zero ComfyUI core patches and zero model weights
retained during sampling.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import cv2
import numpy as np
import torch
import torch.nn.functional as F

try:
    from . import scene_geometry as _geom
except ImportError:  # standalone invocation from repo root
    import scene_geometry as _geom


RENDER_MODES: tuple[str, ...] = ("rgb", "clay", "inv_depth")
LAYER_KINDS: tuple[str, ...] = (
    "scene_rigid",
    "sky_dome",
    "actor_card",
    "portal_plane",
    "shadow_decal",
)
ORIENTATION_MODES: tuple[str, ...] = ("world_fixed", "cylindrical_y", "full_billboard")
VOID_FILL_MODES: tuple[str, ...] = ("blur_inpaint", "grey")

#: Verified default clay light direction from `data/results/2026-12-12_camera_clay_guide/render_guides.py`.
DEFAULT_CLAY_LIGHT_DIR: tuple[float, float, float] = (-0.35, -0.55, -0.75)


def _ease_cosine(u: float) -> float:
    c = max(0.0, min(1.0, float(u)))
    return 0.5 - 0.5 * math.cos(math.pi * c)


@dataclass(frozen=True)
class ActorWaypoint:
    """Metric 3D waypoint for dynamic actor cutouts, portals, or shadow decals."""

    frame: int
    x_m: float
    y_m: float
    z_m: float
    scale: float = 1.0
    yaw_deg: float = 0.0
    flip_x: bool = False
    hop_lift_m: float = 0.0


@dataclass(frozen=True)
class ActorTrajectory:
    """Keyframe trajectory and optional timed audio cue spec for a dynamic layer."""

    waypoints: tuple[ActorWaypoint, ...]
    audio_cue_preset: str = ""
    audio_cue_frames: tuple[int, ...] = ()


@dataclass(frozen=True)
class SurfelLayer:
    """One semantic layer of oriented 2D-Gaussian surfels in world space."""

    layer_id: int
    name: str
    kind: str
    pos: torch.Tensor      # [N, 3] float32 (meters)
    tu: torch.Tensor       # [N, 3] float32 tangent U
    tv: torch.Tensor       # [N, 3] float32 tangent V
    rgb: torch.Tensor      # [N, 3] float32 [0, 1]
    normal: torch.Tensor   # [N, 3] float32 unit world normal
    opacity: torch.Tensor  # [N] float32 [0, 1]; > 0.5 gates z_min occlusion
    orientation_mode: str = "world_fixed"
    static_bg_for_void_fill: bool = True
    is_sky: bool = False
    trajectory: ActorTrajectory | None = None

    def __post_init__(self) -> None:
        if self.kind not in LAYER_KINDS:
            raise ValueError(f"Unknown SurfelLayer kind {self.kind!r}; expected one of {LAYER_KINDS}")
        if self.orientation_mode not in ORIENTATION_MODES:
            raise ValueError(
                f"Unknown orientation_mode {self.orientation_mode!r}; expected one of {ORIENTATION_MODES}"
            )


@dataclass(frozen=True)
class CameraRigKeyframe:
    """6-DOF + lens camera rig keyframe compatible with `camera_trajectory.CameraKeyframe`."""

    frame: int
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    dolly: float = 0.0
    truck: float = 0.0
    rise: float = 0.0
    fov_x_deg: float | None = None
    focus_z_m: float | None = None
    aperture_px: float = 0.0


@dataclass(frozen=True)
class LightKeyframe:
    """Directional half-Lambert keyframe for clay relighting sweeps."""

    frame: int
    azimuth_deg: float = -25.0
    elevation_deg: float = 35.0
    ambient: float = 0.30
    diffuse: float = 0.60
    tint_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0)


@dataclass(frozen=True)
class StageScene:
    """Complete multi-layer metric 3D stage with globally locked depth bounds."""

    layers: tuple[SurfelLayer, ...]
    K_norm: torch.Tensor
    fov_xy: tuple[float, float]
    pivot_z_m: float
    bg_p90_m: float
    depth_ratio: float
    sky_dome_z: float
    source_size: tuple[int, int]
    z_near_global: float
    z_far_global: float

    def with_layer(self, layer: SurfelLayer) -> StageScene:
        """Return a new `StageScene` appending `layer` without mutating this instance."""
        return StageScene(
            layers=self.layers + (layer,),
            K_norm=self.K_norm,
            fov_xy=self.fov_xy,
            pivot_z_m=self.pivot_z_m,
            bg_p90_m=self.bg_p90_m,
            depth_ratio=self.depth_ratio,
            sky_dome_z=self.sky_dome_z,
            source_size=self.source_size,
            z_near_global=self.z_near_global,
            z_far_global=self.z_far_global,
        )

    def num_surfels(self) -> int:
        return sum(int(layer.pos.shape[0]) for layer in self.layers)


@dataclass(frozen=True)
class SpatialAudioEvent:
    """3D camera-space audio cue with stereo pan and inverse-distance gain."""

    frame: int
    layer_id: int
    name: str
    preset: str
    pan: float
    gain: float
    distance_m: float
    occluded: bool


@dataclass
class StageRenderResult:
    """Rendered multi-channel G-buffer outputs and spatial audio events across a clip."""

    rgb: np.ndarray | None
    clay: np.ndarray | None
    inv_depth: np.ndarray | None
    dof_rgb: np.ndarray | None
    alpha: np.ndarray
    disocclusion_mask: np.ndarray | None
    layer_masks: dict[int, np.ndarray]
    depth_band_mask: np.ndarray | None
    spatial_audio_events: list[SpatialAudioEvent]
    sound_cues_text: str
    void_fracs: list[float]
    stats: dict[str, Any]


def compute_smoothed_normals(
    points_hw3: torch.Tensor,
    valid_hw: torch.Tensor,
    *,
    smooth_kernel: int = 15,
    diff_step: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute camera-facing smoothed surface normals matching `render_guides.py`."""
    k = max(3, int(smooth_kernel) | 1)
    pad = k // 2
    s = max(1, int(diff_step))

    v = (valid_hw & torch.isfinite(points_hw3).all(dim=-1)).to(dtype=torch.float32)
    p = torch.nan_to_num(points_hw3.to(dtype=torch.float32), nan=0.0, posinf=0.0, neginf=0.0) * v[..., None]
    p_nchw = p.permute(2, 0, 1)[None]
    w = F.avg_pool2d(v[None, None], k, stride=1, padding=pad, count_include_pad=False)
    ps = F.avg_pool2d(p_nchw, k, stride=1, padding=pad, count_include_pad=False) / w.clamp(min=1e-6)
    ps = ps[0].permute(1, 2, 0)

    h, w_px = int(ps.shape[0]), int(ps.shape[1])
    du = torch.zeros_like(ps)
    dv = torch.zeros_like(ps)
    if w_px > 2 * s:
        du[:, s:-s] = ps[:, 2 * s :] - ps[:, : -2 * s]
    elif w_px > 2:
        du[:, 1:-1] = ps[:, 2:] - ps[:, :-2]
    if h > 2 * s:
        dv[s:-s, :] = ps[2 * s :, :] - ps[: -2 * s, :]
    elif h > 2:
        dv[1:-1, :] = ps[2:, :] - ps[:-2, :]

    n = -torch.cross(du, dv, dim=-1)
    n_norm = n.norm(dim=-1, keepdim=True)
    n = torch.where((n[..., 2] > 0)[..., None], -n, n)
    fallback = torch.zeros_like(n)
    fallback[..., 2] = -1.0
    n_valid = (v > 0.5) & (n_norm[..., 0] >= 1e-6)
    n_unit = torch.where(n_valid[..., None], n / n_norm.clamp(min=1e-8), fallback)
    return n_unit.contiguous(), n_valid.contiguous()


def light_dir_from_angles(azimuth_deg: float, elevation_deg: float) -> torch.Tensor:
    """Convert `(azimuth_deg, elevation_deg)` into an OpenCV unit vector pointing toward the light."""
    az = math.radians(float(azimuth_deg))
    el = math.radians(float(elevation_deg))
    lx = math.sin(az) * math.cos(el)
    ly = -math.sin(el)
    lz = -math.cos(az) * math.cos(el)
    vec = torch.tensor([lx, ly, lz], dtype=torch.float32)
    return vec / vec.norm().clamp(min=1e-8)


def evaluate_light(
    keyframes: tuple[LightKeyframe, ...] | None,
    t_frame: float,
    *,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, float, float, torch.Tensor]:
    """Evaluate unit light vector, ambient, diffuse, and tint RGB at frame `t_frame`."""
    if not keyframes:
        light = torch.tensor(DEFAULT_CLAY_LIGHT_DIR, device=device, dtype=torch.float32)
        light = light / light.norm().clamp(min=1e-8)
        tint = torch.ones(3, device=device, dtype=torch.float32)
        return light, 0.30, 0.60, tint

    kfs = tuple(sorted(keyframes, key=lambda k: int(k.frame)))
    if t_frame <= kfs[0].frame:
        k = kfs[0]
    elif t_frame >= kfs[-1].frame:
        k = kfs[-1]
    else:
        k = kfs[-1]
        for a, b in zip(kfs[:-1], kfs[1:]):
            if a.frame <= t_frame <= b.frame:
                span = max(float(b.frame - a.frame), 1e-6)
                u = _ease_cosine((t_frame - float(a.frame)) / span)
                k = LightKeyframe(
                    frame=int(round(t_frame)),
                    azimuth_deg=a.azimuth_deg + u * (b.azimuth_deg - a.azimuth_deg),
                    elevation_deg=a.elevation_deg + u * (b.elevation_deg - a.elevation_deg),
                    ambient=a.ambient + u * (b.ambient - a.ambient),
                    diffuse=a.diffuse + u * (b.diffuse - a.diffuse),
                    tint_rgb=(
                        a.tint_rgb[0] + u * (b.tint_rgb[0] - a.tint_rgb[0]),
                        a.tint_rgb[1] + u * (b.tint_rgb[1] - a.tint_rgb[1]),
                        a.tint_rgb[2] + u * (b.tint_rgb[2] - a.tint_rgb[2]),
                    ),
                )
                break
    light = light_dir_from_angles(k.azimuth_deg, k.elevation_deg).to(device=device, dtype=torch.float32)
    tint = torch.tensor(k.tint_rgb, device=device, dtype=torch.float32).clamp(0.0, 2.0)
    return light, float(k.ambient), float(k.diffuse), tint


def shade_clay_from_normals(
    normals: torch.Tensor,
    light_dir: torch.Tensor,
    *,
    ambient: float = 0.30,
    diffuse: float = 0.60,
    tint_rgb: torch.Tensor | None = None,
    flat_mask: torch.Tensor | None = None,
    flat_val: float = 0.78,
) -> torch.Tensor:
    """Half-Lambert clay shading from unit world normals, matching `render_guides.py`."""
    l_vec = light_dir.to(device=normals.device, dtype=torch.float32)
    l_vec = l_vec / l_vec.norm().clamp(min=1e-8)
    ndotl = (normals * l_vec).sum(dim=-1)
    shade = float(ambient) + float(diffuse) * (0.5 + 0.5 * ndotl)
    if flat_mask is not None:
        shade = torch.where(flat_mask.to(device=shade.device, dtype=torch.bool), torch.full_like(shade, flat_val), shade)
    rgb = shade[..., None].expand(*shade.shape, 3)
    if tint_rgb is not None:
        rgb = rgb * tint_rgb.to(device=rgb.device, dtype=torch.float32)
    return rgb.clamp(0.0, 1.0).contiguous()


def evaluate_actor_pose(traj: ActorTrajectory, t_frame: float) -> ActorWaypoint:
    """Cosine-interpolate metric 3D actor waypoint at `t_frame`."""
    if not traj.waypoints:
        raise ValueError("ActorTrajectory requires at least one waypoint")
    wps = tuple(sorted(traj.waypoints, key=lambda w: int(w.frame)))
    if len(wps) == 1 or t_frame <= wps[0].frame:
        return wps[0]
    if t_frame >= wps[-1].frame:
        return wps[-1]
    for a, b in zip(wps[:-1], wps[1:]):
        if a.frame <= t_frame <= b.frame:
            span = max(float(b.frame - a.frame), 1e-6)
            u = _ease_cosine((t_frame - float(a.frame)) / span)
            return ActorWaypoint(
                frame=int(round(t_frame)),
                x_m=a.x_m + u * (b.x_m - a.x_m),
                y_m=a.y_m + u * (b.y_m - a.y_m),
                z_m=a.z_m + u * (b.z_m - a.z_m),
                scale=a.scale + u * (b.scale - a.scale),
                yaw_deg=a.yaw_deg + u * (b.yaw_deg - a.yaw_deg),
                flip_x=a.flip_x if u < 0.5 else b.flip_x,
                hop_lift_m=a.hop_lift_m + u * (b.hop_lift_m - a.hop_lift_m),
            )
    return wps[-1]


def evaluate_camera_rig(
    keyframes: tuple[CameraRigKeyframe, ...],
    t_frame: float,
    base_fov_x_deg: float,
) -> CameraRigKeyframe:
    """Cosine-interpolate 6-DOF camera rig + optional FoV & focus keyframes."""
    if not keyframes:
        return CameraRigKeyframe(frame=int(round(t_frame)), fov_x_deg=float(base_fov_x_deg))
    kfs = tuple(sorted(keyframes, key=lambda k: int(k.frame)))

    def _interp_opt(va: float | None, vb: float | None, default: float | None, u: float) -> float | None:
        if va is None and vb is None:
            return default
        if va is None:
            va = vb if default is None else default
        if vb is None:
            vb = va if default is None else default
        a_eff = float(va)
        b_eff = float(vb)
        return a_eff + u * (b_eff - a_eff)

    if t_frame <= kfs[0].frame:
        k = kfs[0]
        return CameraRigKeyframe(
            frame=k.frame,
            yaw=k.yaw,
            pitch=k.pitch,
            roll=k.roll,
            dolly=k.dolly,
            truck=k.truck,
            rise=k.rise,
            fov_x_deg=float(base_fov_x_deg) if k.fov_x_deg is None else float(k.fov_x_deg),
            focus_z_m=k.focus_z_m,
            aperture_px=k.aperture_px,
        )
    if t_frame >= kfs[-1].frame:
        k = kfs[-1]
        return CameraRigKeyframe(
            frame=k.frame,
            yaw=k.yaw,
            pitch=k.pitch,
            roll=k.roll,
            dolly=k.dolly,
            truck=k.truck,
            rise=k.rise,
            fov_x_deg=float(base_fov_x_deg) if k.fov_x_deg is None else float(k.fov_x_deg),
            focus_z_m=k.focus_z_m,
            aperture_px=k.aperture_px,
        )
    for a, b in zip(kfs[:-1], kfs[1:]):
        if a.frame <= t_frame <= b.frame:
            span = max(float(b.frame - a.frame), 1e-6)
            u = _ease_cosine((t_frame - float(a.frame)) / span)
            return CameraRigKeyframe(
                frame=int(round(t_frame)),
                yaw=a.yaw + u * (b.yaw - a.yaw),
                pitch=a.pitch + u * (b.pitch - a.pitch),
                roll=a.roll + u * (b.roll - a.roll),
                dolly=a.dolly + u * (b.dolly - a.dolly),
                truck=a.truck + u * (b.truck - a.truck),
                rise=a.rise + u * (b.rise - a.rise),
                fov_x_deg=_interp_opt(a.fov_x_deg, b.fov_x_deg, float(base_fov_x_deg), u),
                focus_z_m=_interp_opt(a.focus_z_m, b.focus_z_m, None, u),
                aperture_px=a.aperture_px + u * (b.aperture_px - a.aperture_px),
            )
    return kfs[-1]


def _look_at_w2c_roll(
    eye: np.ndarray,
    target: np.ndarray,
    *,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """OpenCV `(R_w2c, t_w2c)` matching `camera_trajectory._look_at_w2c` with optional roll."""
    up = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    forward = (target - eye).astype(np.float64)
    forward /= max(float(np.linalg.norm(forward)), 1e-8)
    right = np.cross(forward, up)
    rn = float(np.linalg.norm(right))
    right = np.array([1.0, 0.0, 0.0], dtype=np.float64) if rn < 1e-6 else right / rn
    down = np.cross(forward, right)
    down /= max(float(np.linalg.norm(down)), 1e-8)

    R = np.stack([right, down, forward], axis=0)
    if abs(pitch_deg) > 1e-6:
        rad = math.radians(pitch_deg)
        c, s = math.cos(rad), math.sin(rad)
        R_pitch = np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]], dtype=np.float64)
        R = R_pitch @ R
    if abs(roll_deg) > 1e-6:
        rad_r = math.radians(roll_deg)
        cr, sr = math.cos(rad_r), math.sin(rad_r)
        R_roll = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        R = R_roll @ R
    t = -R @ eye.astype(np.float64)
    return R.astype(np.float32), t.astype(np.float32)


def camera_rig_to_w2c(pose: CameraRigKeyframe, pivot_z: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert `CameraRigKeyframe` + `pivot_z` to `(R_w2c, t_w2c, eye, look_target)`."""
    target0 = np.array([0.0, 0.0, float(pivot_z)], dtype=np.float32)
    base_v = np.array([0.0, 0.0, -float(pivot_z)], dtype=np.float32)
    yaw_rad = math.radians(pose.yaw)
    scale_r = max(0.35, 1.0 - float(pose.dolly))
    rx = base_v[0] * math.cos(yaw_rad) - base_v[2] * math.sin(yaw_rad)
    rz = base_v[0] * math.sin(yaw_rad) + base_v[2] * math.cos(yaw_rad)
    eye = target0 + np.array(
        [rx * scale_r + float(pose.truck) * float(pivot_z), -float(pose.rise) * float(pivot_z), rz * scale_r],
        dtype=np.float32,
    )
    look_target = target0 + np.array([float(pose.truck) * float(pivot_z), 0.0, 0.0], dtype=np.float32)
    R_np, t_np = _look_at_w2c_roll(eye, look_target, pitch_deg=float(pose.pitch), roll_deg=float(pose.roll))
    return R_np, t_np, eye, look_target


def intrinsics_for_fov(
    K_norm: torch.Tensor,
    base_fov_x_deg: float,
    fov_x_deg: float | None,
    out_w: int,
    out_h: int,
) -> tuple[float, float, float, float]:
    """Resolve pixel intrinsics `(fx, fy, cx, cy)` with optional dynamic `fov_x_deg` zoom."""
    fx_base = float(K_norm[0, 0].item()) * float(out_w)
    fy_base = float(K_norm[1, 1].item()) * float(out_h)
    cx = float(K_norm[0, 2].item()) * float(out_w)
    cy = float(K_norm[1, 2].item()) * float(out_h)
    if fov_x_deg is None or abs(float(fov_x_deg) - float(base_fov_x_deg)) < 1e-4:
        return fx_base, fy_base, cx, cy
    tan_base = math.tan(math.radians(max(5.0, min(170.0, float(base_fov_x_deg))) * 0.5))
    tan_new = math.tan(math.radians(max(5.0, min(170.0, float(fov_x_deg))) * 0.5))
    scale = tan_base / max(tan_new, 1e-5)
    return fx_base * scale, fy_base * scale, cx, cy


def fill_disocclusion_voids(
    img_rgb: np.ndarray,
    alpha: np.ndarray,
    mode: str = "blur_inpaint",
    *,
    grey_val: float = 0.50,
) -> np.ndarray:
    """Fill static-background disocclusion voids via Telea + blur feather or flat background value."""
    if mode == "grey":
        bg = np.full_like(img_rgb, float(grey_val))
        return np.clip(img_rgb * alpha[..., None] + bg * (1.0 - alpha[..., None]), 0.0, 1.0)
    if mode != "blur_inpaint":
        raise ValueError(f"Unknown void_fill mode {mode!r} (expected one of {VOID_FILL_MODES})")
    void_mask = (alpha < 0.25).astype(np.uint8) * 255
    if int(void_mask.sum()) == 0:
        return img_rgb
    u8 = np.clip(np.round(img_rgb * 255.0), 0, 255).astype(np.uint8)
    inpainted = cv2.inpaint(u8, void_mask, inpaintRadius=7, flags=cv2.INPAINT_TELEA)
    blurred = cv2.GaussianBlur(inpainted, (0, 0), sigmaX=3.0).astype(np.float32) / 255.0
    a = np.clip((alpha - 0.15) / 0.55, 0.0, 1.0)[..., None]
    return np.clip(img_rgb * a + blurred * (1.0 - a), 0.0, 1.0)


def _mask_to_hw(mask: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Normalize a 2D/3D/4D ComfyUI mask (`[H,W]`, `[B,H,W]`, `[H,W,1]`, `[B,H,W,1]`, `[B,1,H,W]`) to `[H, W]`."""
    cm = mask.detach().to(device=device, dtype=torch.float32)
    if cm.ndim == 4:
        if int(cm.shape[-1]) == 1 and int(cm.shape[1]) > 1:
            cm = cm[0, ..., 0]
        else:
            cm = cm[0, 0]
    elif cm.ndim == 3:
        if int(cm.shape[-1]) == 1 and int(cm.shape[0]) > 1:
            cm = cm[..., 0]
        else:
            cm = cm[0]
    elif cm.ndim != 2:
        raise ValueError(f"Expected 2D/3D/4D mask tensor, got shape {tuple(cm.shape)}")
    return cm


def _fit_cover_mask_hw(mask: torch.Tensor, height: int, width: int, device: torch.device) -> torch.Tensor:
    """Center-crop and bilinear-resize a mask to `(height, width)` matching `camera_trajectory._fit_cover_tensor`."""
    cm = _mask_to_hw(mask, device=device)
    sh, sw = int(cm.shape[0]), int(cm.shape[1])
    if sh == int(height) and sw == int(width):
        return cm.clamp(0.0, 1.0)
    target_ar = float(width) / float(max(height, 1))
    src_ar = float(sw) / float(max(sh, 1))
    if src_ar > target_ar:
        new_w = max(1, int(round(sh * target_ar)))
        x0 = max(0, (sw - new_w) // 2)
        cm = cm[:, x0 : x0 + new_w]
    elif src_ar < target_ar:
        new_h = max(1, int(round(sw / target_ar)))
        y0 = max(0, (sh - new_h) // 2)
        cm = cm[y0 : y0 + new_h, :]
    if int(cm.shape[0]) != int(height) or int(cm.shape[1]) != int(width):
        cm = F.interpolate(cm[None, None], size=(int(height), int(width)), mode="bilinear", align_corners=False)[0, 0]
    return cm.clamp(0.0, 1.0)


def build_scene_layers_from_lift(
    points_hw3: torch.Tensor,
    rgb_hw3: torch.Tensor,
    valid_hw: torch.Tensor,
    K_3x3: torch.Tensor,
    *,
    edge_rel_thresh: float = 0.035,
    sky_hw: torch.Tensor | None = None,
    sky_dome_z: float | None = None,
    carve_mask: torch.Tensor | None = None,
    pivot_z_m: float | None = None,
    bg_p90_m: float | None = None,
    depth_ratio: float | None = None,
    fov_xy: tuple[float, float] | None = None,
) -> StageScene:
    """Lift a MoGe-2 depth map into `StageScene` (`scene_rigid` + optional `sky_dome`)."""
    h, w, _ = points_hw3.shape
    dev = points_hw3.device
    pts_raw = points_hw3.to(dtype=torch.float32)
    pts_finite = torch.isfinite(pts_raw).all(dim=-1)
    pts = torch.nan_to_num(pts_raw, nan=0.0, posinf=0.0, neginf=0.0)
    rgb = rgb_hw3.to(device=dev, dtype=torch.float32)
    val = valid_hw.to(device=dev, dtype=torch.bool) & pts_finite
    z = pts[..., 2].clamp(min=1e-3)

    if pivot_z_m is None or bg_p90_m is None or depth_ratio is None:
        pz, p90, dr = _geom.compute_pivot_z(z, val)
        pivot_z_m = pz if pivot_z_m is None else float(pivot_z_m)
        bg_p90_m = p90 if bg_p90_m is None else float(bg_p90_m)
        depth_ratio = dr if depth_ratio is None else float(depth_ratio)
    if sky_dome_z is None:
        sky_dome_z = max(float(bg_p90_m) * 2.8, float(pivot_z_m) * 5.0)
    if fov_xy is None:
        fx_n = max(float(K_3x3[0, 0].item()), 1e-4)
        fy_n = max(float(K_3x3[1, 1].item()), 1e-4)
        fov_xy = (
            math.degrees(2.0 * math.atan(0.5 / fx_n)),
            math.degrees(2.0 * math.atan(0.5 / fy_n)),
        )

    normals_hw3, _ = compute_smoothed_normals(pts, val)

    du_r = torch.zeros_like(pts)
    du_l = torch.zeros_like(pts)
    dv_d = torch.zeros_like(pts)
    dv_u = torch.zeros_like(pts)
    du_r[:, :-1] = pts[:, 1:] - pts[:, :-1]
    du_l[:, 1:] = pts[:, 1:] - pts[:, :-1]
    dv_d[:-1, :] = pts[1:, :] - pts[:-1, :]
    dv_u[1:, :] = pts[1:, :] - pts[:-1, :]

    dz_r = (z[:, 1:] - z[:, :-1]).abs() / torch.minimum(z[:, 1:], z[:, :-1]).clamp(min=1e-3)
    dz_d = (z[1:, :] - z[:-1, :]).abs() / torch.minimum(z[1:, :], z[:-1, :]).clamp(min=1e-3)
    jump_r = F.pad(dz_r > edge_rel_thresh, (0, 1, 0, 0), value=True)
    jump_l = F.pad(dz_r > edge_rel_thresh, (1, 0, 0, 0), value=True)
    jump_d = F.pad(dz_d > edge_rel_thresh, (0, 0, 0, 1), value=True)
    jump_u = F.pad(dz_d > edge_rel_thresh, (0, 0, 1, 0), value=True)

    fx = max(float(K_3x3[0, 0].item()) * w, 1.0)
    fy = max(float(K_3x3[1, 1].item()) * h, 1.0)
    iso_u = torch.zeros_like(pts)
    iso_u[..., 0] = z / fx
    iso_v = torch.zeros_like(pts)
    iso_v[..., 1] = z / fy

    tu = torch.where(
        ((~jump_r) & (~jump_l))[..., None],
        0.5 * (du_r + du_l),
        torch.where((~jump_r)[..., None], du_r, torch.where((~jump_l)[..., None], du_l, iso_u)),
    )
    tv = torch.where(
        ((~jump_d) & (~jump_u))[..., None],
        0.5 * (dv_d + dv_u),
        torch.where((~jump_d)[..., None], dv_d, torch.where((~jump_u)[..., None], dv_u, iso_v)),
    )

    max_u = (2.2 * z / fx)[..., None]
    max_v = (2.2 * z / fy)[..., None]
    tu = tu * torch.minimum(torch.ones_like(z[..., None]), max_u / tu.norm(dim=-1, keepdim=True).clamp(min=1e-6))
    tv = tv * torch.minimum(torch.ones_like(z[..., None]), max_v / tv.norm(dim=-1, keepdim=True).clamp(min=1e-6))

    any_jump = jump_r | jump_l | jump_d | jump_u
    jump_dil = F.max_pool2d(any_jump.float()[None, None], kernel_size=5, stride=1, padding=2)[0, 0] > 0.5
    z_min3 = -F.max_pool2d(-z[None, None], kernel_size=3, stride=1, padding=1)[0, 0]
    z_max3 = F.max_pool2d(z[None, None], kernel_size=3, stride=1, padding=1)[0, 0]
    mixed_edge = jump_dil & (((z_max3 - z_min3) / z_min3.clamp(min=1e-3)) > 0.10)
    keep = val & torch.isfinite(z) & (z > 0.05) & (~mixed_edge)
    if not bool(keep.any()):
        keep = val & torch.isfinite(z) & (z > 0.05)

    carved_hw: torch.Tensor | None = None
    if carve_mask is not None:
        cm = _fit_cover_mask_hw(carve_mask, h, w, dev)
        carved_hw = cm > 0.5
        keep_rigid = keep & (~carved_hw)
        if bool(keep_rigid.any()):
            keep = keep_rigid

    z_valid = z[keep]
    if int(z_valid.numel()) > 0:
        inv_valid = 1.0 / z_valid.clamp(min=0.05)
        q_lo = float(torch.quantile(inv_valid, 0.02).item())
        q_hi = float(torch.quantile(inv_valid, 0.98).item())
        if q_hi - q_lo < 1e-4:
            inv_mid = max(0.5 * (q_lo + q_hi), 1e-4)
            half_span = max(0.25 * inv_mid, 1e-3)
            inv_lo = max(inv_mid - half_span, 1e-4)
            inv_hi = inv_mid + half_span
            z_far_global = 1.0 / inv_lo
            z_near_global = 1.0 / inv_hi
        else:
            z_far_global = 1.0 / max(q_lo, 1e-4)
            z_near_global = 1.0 / max(q_hi, max(q_lo + 1e-4, 1e-4))
    else:
        z_near_global, z_far_global = 0.5, 20.0

    pos_rigid = pts[keep].contiguous()
    rigid_layer = SurfelLayer(
        layer_id=0,
        name="scene_rigid",
        kind="scene_rigid",
        pos=pos_rigid,
        tu=tu[keep].contiguous(),
        tv=tv[keep].contiguous(),
        rgb=rgb[keep].contiguous(),
        normal=normals_hw3[keep].contiguous(),
        opacity=torch.ones((int(pos_rigid.shape[0]),), device=dev, dtype=torch.float32),
        orientation_mode="world_fixed",
        static_bg_for_void_fill=True,
        is_sky=False,
    )
    layers: list[SurfelLayer] = [rigid_layer]

    if sky_hw is not None and float(sky_dome_z) > 0.5:
        sky_mask = sky_hw.to(device=dev, dtype=torch.bool) & (~keep)
        if carved_hw is not None:
            sky_mask = sky_mask & (~carved_hw)
        if bool(sky_mask.any()):
            z_sky = float(sky_dome_z)
            fx_n = max(float(K_3x3[0, 0].item()), 1e-4)
            fy_n = max(float(K_3x3[1, 1].item()), 1e-4)
            cx_n = float(K_3x3[0, 2].item())
            cy_n = float(K_3x3[1, 2].item())
            ys, xs = torch.nonzero(sky_mask, as_tuple=True)
            u_n = (xs.to(dtype=torch.float32) + 0.5) / float(w)
            v_n = (ys.to(dtype=torch.float32) + 0.5) / float(h)
            sky_pos = torch.stack(
                [((u_n - cx_n) / fx_n) * z_sky, ((v_n - cy_n) / fy_n) * z_sky, torch.full_like(u_n, z_sky)],
                dim=-1,
            ).contiguous()
            sky_tu = torch.zeros_like(sky_pos)
            sky_tu[:, 0] = (1.30 * z_sky) / fx
            sky_tv = torch.zeros_like(sky_pos)
            sky_tv[:, 1] = (1.30 * z_sky) / fy
            sky_norm = torch.zeros_like(sky_pos)
            sky_norm[:, 2] = -1.0
            layers.append(
                SurfelLayer(
                    layer_id=1,
                    name="sky_dome",
                    kind="sky_dome",
                    pos=sky_pos,
                    tu=sky_tu.contiguous(),
                    tv=sky_tv.contiguous(),
                    rgb=rgb[ys, xs].contiguous(),
                    normal=sky_norm.contiguous(),
                    opacity=torch.ones((int(sky_pos.shape[0]),), device=dev, dtype=torch.float32),
                    orientation_mode="world_fixed",
                    static_bg_for_void_fill=True,
                    is_sky=True,
                )
            )

    return StageScene(
        layers=tuple(layers),
        K_norm=K_3x3.detach().to(device=dev, dtype=torch.float32),
        fov_xy=fov_xy,
        pivot_z_m=float(pivot_z_m),
        bg_p90_m=float(bg_p90_m),
        depth_ratio=float(depth_ratio),
        sky_dome_z=float(sky_dome_z),
        source_size=(h, w),
        z_near_global=float(z_near_global),
        z_far_global=float(z_far_global),
    )


def build_planar_card_layer(
    rgb_hw3: torch.Tensor,
    alpha_hw: torch.Tensor,
    *,
    layer_id: int,
    name: str,
    kind: str = "actor_card",
    width_m: float = 0.80,
    anchor: str = "bottom_center",
    orientation_mode: str = "cylindrical_y",
    max_grid: int = 192,
    trajectory: ActorTrajectory | None = None,
) -> SurfelLayer:
    """Turn an RGB+alpha cutout into oriented metric surfels ready for Z-buffered splatting."""
    if kind not in ("actor_card", "portal_plane"):
        raise ValueError(f"build_planar_card_layer expects actor_card or portal_plane, got {kind!r}")
    dev = rgb_hw3.device
    rgb = rgb_hw3[..., :3].to(dtype=torch.float32).clamp(0.0, 1.0)
    if int(rgb.shape[-1]) == 1:
        rgb = rgb.expand(-1, -1, 3)
    alp = alpha_hw.to(device=dev, dtype=torch.float32).clamp(0.0, 1.0)
    h, w = int(rgb.shape[0]), int(rgb.shape[1])

    long_edge = max(h, w)
    if max_grid > 0 and long_edge > int(max_grid):
        scale = float(max_grid) / float(long_edge)
        nh = max(16, int(round(h * scale)))
        nw = max(16, int(round(w * scale)))
        rgb = F.interpolate(rgb.permute(2, 0, 1)[None], size=(nh, nw), mode="area")[0].permute(1, 2, 0)
        alp = F.interpolate(alp[None, None], size=(nh, nw), mode="area")[0, 0]
        h, w = nh, nw

    keep = alp > 0.08
    if not bool(keep.any()):
        e3 = torch.empty((0, 3), device=dev, dtype=torch.float32)
        e1 = torch.empty((0,), device=dev, dtype=torch.float32)
        return SurfelLayer(
            layer_id=int(layer_id),
            name=str(name),
            kind=kind,
            pos=e3,
            tu=e3,
            tv=e3,
            rgb=e3,
            normal=e3,
            opacity=e1,
            orientation_mode=orientation_mode,
            static_bg_for_void_fill=False,
            is_sky=False,
            trajectory=trajectory,
        )

    height_m = float(width_m) * (float(h) / float(max(w, 1)))
    dx = float(width_m) / float(max(w, 1))
    dy = height_m / float(max(h, 1))
    ys, xs = torch.nonzero(keep, as_tuple=True)
    x_loc = ((xs.to(dtype=torch.float32) + 0.5) / float(w) - 0.5) * float(width_m)
    if anchor == "center":
        y_loc = ((ys.to(dtype=torch.float32) + 0.5) / float(h) - 0.5) * height_m
    else:  # "bottom_center" (actor feet sit at y=0, body rises toward -Y)
        y_loc = ((ys.to(dtype=torch.float32) + 0.5) / float(h) - 1.0) * height_m
    z_loc = torch.zeros_like(x_loc)
    pos = torch.stack([x_loc, y_loc, z_loc], dim=-1).contiguous()

    n_pts = int(pos.shape[0])
    tu = torch.zeros((n_pts, 3), device=dev, dtype=torch.float32)
    tu[:, 0] = dx
    tv = torch.zeros((n_pts, 3), device=dev, dtype=torch.float32)
    tv[:, 1] = dy
    norm = torch.zeros((n_pts, 3), device=dev, dtype=torch.float32)
    norm[:, 2] = -1.0

    return SurfelLayer(
        layer_id=int(layer_id),
        name=str(name),
        kind=kind,
        pos=pos,
        tu=tu.contiguous(),
        tv=tv.contiguous(),
        rgb=rgb[ys, xs].contiguous(),
        normal=norm.contiguous(),
        opacity=alp[ys, xs].contiguous(),
        orientation_mode=orientation_mode,
        static_bg_for_void_fill=False,
        is_sky=False,
        trajectory=trajectory,
    )


def build_shadow_decal_layer(
    *,
    layer_id: int,
    name: str = "contact_shadow",
    radius_x_m: float = 0.35,
    radius_z_m: float = 0.22,
    max_opacity: float = 0.42,
    trajectory: ActorTrajectory | None = None,
    grid_n: int = 25,
    device: torch.device | str = "cpu",
) -> SurfelLayer:
    """Ground-plane soft elliptical shadow decal with `opacity < 0.5` (never blocks z_min)."""
    g = max(7, int(grid_n))
    max_op = max(0.05, min(0.48, float(max_opacity)))
    xs = torch.linspace(-float(radius_x_m), float(radius_x_m), g, device=device, dtype=torch.float32)
    zs = torch.linspace(-float(radius_z_m), float(radius_z_m), g, device=device, dtype=torch.float32)
    gx, gz = torch.meshgrid(xs, zs, indexing="xy")
    r2 = (gx / max(float(radius_x_m), 1e-4)) ** 2 + (gz / max(float(radius_z_m), 1e-4)) ** 2
    op_grid = max_op * torch.exp(-2.6 * r2)
    keep = op_grid > 0.03
    px = gx[keep]
    pz = gz[keep]
    py = torch.full_like(px, -0.004)  # tiny offset above ground plane to prevent bg z-fighting
    pos = torch.stack([px, py, pz], dim=-1).contiguous()

    n_pts = int(pos.shape[0])
    dx = (2.0 * float(radius_x_m)) / float(max(g - 1, 1))
    dz = (2.0 * float(radius_z_m)) / float(max(g - 1, 1))
    tu = torch.zeros((n_pts, 3), device=device, dtype=torch.float32)
    tu[:, 0] = dx
    tv = torch.zeros((n_pts, 3), device=device, dtype=torch.float32)
    tv[:, 2] = dz
    norm = torch.zeros((n_pts, 3), device=device, dtype=torch.float32)
    norm[:, 1] = -1.0
    rgb = torch.full((n_pts, 3), 0.06, device=device, dtype=torch.float32)

    return SurfelLayer(
        layer_id=int(layer_id),
        name=str(name),
        kind="shadow_decal",
        pos=pos,
        tu=tu.contiguous(),
        tv=tv.contiguous(),
        rgb=rgb,
        normal=norm.contiguous(),
        opacity=op_grid[keep].contiguous(),
        orientation_mode="world_fixed",
        static_bg_for_void_fill=False,
        is_sky=False,
        trajectory=trajectory,
    )


def _rot_y_matrix(angle_rad: float, device: torch.device) -> torch.Tensor:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], device=device, dtype=torch.float32)


def transform_layer_to_world(
    layer: SurfelLayer,
    t_frame: float,
    cam_eye: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate dynamic layer orientation, position, flip, scale, and hop attenuation at `t_frame`."""
    pos = layer.pos
    tu = layer.tu
    tv = layer.tv
    norm = layer.normal
    op = layer.opacity
    if layer.trajectory is None:
        return pos, tu, tv, norm, op

    wp = evaluate_actor_pose(layer.trajectory, t_frame)
    dev = pos.device
    scale = max(0.05, float(wp.scale))

    loc_pos = pos * scale
    loc_tu = tu * scale
    loc_tv = tv * scale
    loc_norm = norm
    if wp.flip_x:
        loc_pos = loc_pos.clone()
        loc_pos[:, 0] = -loc_pos[:, 0]
        loc_tu = loc_tu.clone()
        loc_tu[:, 0] = -loc_tu[:, 0]

    lift_y = 0.0 if layer.kind == "shadow_decal" else -float(wp.hop_lift_m)
    yaw_rad = math.radians(float(wp.yaw_deg))
    if layer.orientation_mode == "full_billboard" and layer.kind != "shadow_decal":
        if abs(yaw_rad) > 1e-6:
            R_y = _rot_y_matrix(yaw_rad, dev)
            loc_pos = loc_pos @ R_y.T
            loc_tu = loc_tu @ R_y.T
            loc_tv = loc_tv @ R_y.T
            loc_norm = loc_norm @ R_y.T
        anchor_w = np.array([float(wp.x_m), float(wp.y_m) + lift_y, float(wp.z_m)], dtype=np.float64)
        to_cam = cam_eye.astype(np.float64) - anchor_w
        dist = float(np.linalg.norm(to_cam))
        if dist > 1e-6:
            z_axis = -to_cam / dist  # local -Z normal points toward cam_eye
            up = np.array([0.0, -1.0, 0.0], dtype=np.float64)
            x_axis = np.cross(z_axis, up)
            xn = float(np.linalg.norm(x_axis))
            if xn < 1e-6:
                x_axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            else:
                x_axis /= xn
            y_axis = np.cross(z_axis, x_axis)
            y_axis /= max(float(np.linalg.norm(y_axis)), 1e-8)
            R_bb = torch.from_numpy(np.stack([x_axis, y_axis, z_axis], axis=1).astype(np.float32)).to(device=dev)
            loc_pos = loc_pos @ R_bb.T
            loc_tu = loc_tu @ R_bb.T
            loc_tv = loc_tv @ R_bb.T
            loc_norm = loc_norm @ R_bb.T
    else:
        if layer.orientation_mode == "cylindrical_y" and layer.kind != "shadow_decal":
            dx = float(cam_eye[0]) - float(wp.x_m)
            dz = float(cam_eye[2]) - float(wp.z_m)
            if dx * dx + dz * dz > 1e-6:
                # Local card normal starts along -Z; rotate so -Z points toward (dx, dz).
                yaw_rad += math.atan2(-dx, -dz)

        if abs(yaw_rad) > 1e-6:
            R_y = _rot_y_matrix(yaw_rad, dev)
            loc_pos = loc_pos @ R_y.T
            loc_tu = loc_tu @ R_y.T
            loc_tv = loc_tv @ R_y.T
            loc_norm = loc_norm @ R_y.T

    trans = torch.tensor([float(wp.x_m), float(wp.y_m) + lift_y, float(wp.z_m)], device=dev, dtype=torch.float32)
    if layer.kind == "shadow_decal" and abs(float(wp.hop_lift_m)) > 1e-4:
        op = op * math.exp(-2.2 * max(0.0, float(wp.hop_lift_m)))

    return (loc_pos + trans[None, :]).contiguous(), loc_tu.contiguous(), loc_tv.contiguous(), loc_norm.contiguous(), op.contiguous()


def _rasterize_surfel_pass(
    pos: torch.Tensor,
    tu: torch.Tensor,
    tv: torch.Tensor,
    rgb: torch.Tensor,
    normal: torch.Tensor,
    opacity: torch.Tensor,
    is_sky: torch.Tensor,
    layer_idx: torch.Tensor,
    n_layers: int,
    R_t: torch.Tensor,
    t_t: torch.Tensor,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    out_w: int,
    out_h: int,
    *,
    init_z_min: torch.Tensor | None = None,
    want_normal: bool = False,
    want_depth: bool = False,
    want_layer_weights: bool = False,
    splat_scale: float = 0.85,
    radius_px: int = 2,
    depth_beta: float = 18.0,
) -> dict[str, Any]:
    """Single soft-z anisotropic EWA splatting pass with opacity z-gate and optional G-buffers."""
    dev = pos.device
    n_pix = out_h * out_w
    z_min_base = torch.full((n_pix,), 1e6, device=dev, dtype=torch.float32) if init_z_min is None else init_z_min.clone()
    empty = {
        "rgb": torch.zeros((n_pix, 3), device=dev, dtype=torch.float32),
        "acc_w": torch.zeros((n_pix,), device=dev, dtype=torch.float32),
        "geom_w": torch.zeros((n_pix,), device=dev, dtype=torch.float32),
        "z_min": z_min_base,
        "normal": torch.zeros((n_pix, 3), device=dev, dtype=torch.float32) if want_normal else None,
        "inv_z": torch.zeros((n_pix,), device=dev, dtype=torch.float32) if want_depth else None,
        "z_mean": torch.zeros((n_pix,), device=dev, dtype=torch.float32) if want_depth else None,
        "sky_w": torch.zeros((n_pix,), device=dev, dtype=torch.float32) if want_normal else None,
        "layer_acc_w": torch.zeros((n_layers, n_pix), device=dev, dtype=torch.float32) if want_layer_weights and n_layers > 0 else None,
        "layer_geom_w": torch.zeros((n_layers, n_pix), device=dev, dtype=torch.float32) if want_layer_weights and n_layers > 0 else None,
    }
    if int(pos.shape[0]) == 0:
        return empty

    p_cam = pos @ R_t.T + t_t[None, :]
    z = p_cam[:, 2]
    in_front = z > 0.10
    if not bool(in_front.any()):
        return empty

    p_cam = p_cam[in_front]
    z = z[in_front]
    tu_c = tu[in_front] @ R_t.T
    tv_c = tv[in_front] @ R_t.T
    col = rgb[in_front]
    op = opacity[in_front]
    norm_f = normal[in_front] if want_normal else None
    sky_f = is_sky[in_front].to(dtype=torch.float32) if want_normal else None
    lid_f = layer_idx[in_front] if want_layer_weights else None

    inv_z = 1.0 / z
    u = fx * p_cam[:, 0] * inv_z + cx
    v = fy * p_cam[:, 1] * inv_z + cy
    in_view = (u >= -radius_px) & (u < out_w + radius_px) & (v >= -radius_px) & (v < out_h + radius_px)
    if not bool(in_view.any()):
        return empty

    p_cam = p_cam[in_view]
    z = z[in_view]
    inv_z = inv_z[in_view]
    u = u[in_view]
    v = v[in_view]
    tu_c = tu_c[in_view]
    tv_c = tv_c[in_view]
    col = col[in_view]
    op = op[in_view]
    if norm_f is not None:
        norm_f = norm_f[in_view]
    if sky_f is not None:
        sky_f = sky_f[in_view]
    if lid_f is not None:
        lid_f = lid_f[in_view]

    inv_z2 = inv_z * inv_z
    j00 = fx * inv_z
    j02 = -fx * p_cam[:, 0] * inv_z2
    j11 = fy * inv_z
    j12 = -fy * p_cam[:, 1] * inv_z2

    su_x = (j00 * tu_c[:, 0] + j02 * tu_c[:, 2]) * splat_scale
    su_y = (j11 * tu_c[:, 1] + j12 * tu_c[:, 2]) * splat_scale
    sv_x = (j00 * tv_c[:, 0] + j02 * tv_c[:, 2]) * splat_scale
    sv_y = (j11 * tv_c[:, 1] + j12 * tv_c[:, 2]) * splat_scale

    sxx = (su_x * su_x + sv_x * sv_x + 0.30).clamp(min=1e-4, max=6.0)
    syy = (su_y * su_y + sv_y * sv_y + 0.30).clamp(min=1e-4, max=6.0)
    max_sxy = torch.clamp(0.99 * torch.sqrt(sxx * syy), max=3.0)
    sxy = torch.clamp(su_x * su_y + sv_x * sv_y, min=-max_sxy, max=max_sxy)
    det = (sxx * syy - sxy * sxy).clamp(min=1e-4)
    inv_det = 1.0 / det
    ixx = syy * inv_det
    iyy = sxx * inv_det
    ixy = -sxy * inv_det

    z_min = z_min_base
    ui = torch.round(u).to(torch.int64)
    vi = torch.round(v).to(torch.int64)

    cached = []
    for dy in range(-radius_px, radius_px + 1):
        for dx in range(-radius_px, radius_px + 1):
            px = ui + dx
            py = vi + dy
            ok = (px >= 0) & (px < out_w) & (py >= 0) & (py < out_h)
            if not bool(ok.any()):
                continue
            idx = py[ok] * out_w + px[ok]
            du_p = px[ok].float() - u[ok]
            dv_p = py[ok].float() - v[ok]
            maha = (ixx[ok] * du_p * du_p + 2.0 * ixy[ok] * du_p * dv_p + iyy[ok] * dv_p * dv_p).clamp(min=0.0)
            g = torch.exp(-0.5 * maha)
            strong = g > 0.05
            if not bool(strong.any()):
                continue
            idx_s = idx[strong]
            g_s = g[strong]
            z_s = z[ok][strong]
            op_s = op[ok][strong]
            col_s = col[ok][strong]
            core = (g_s > 0.15) & (op_s > 0.50)
            if bool(core.any()):
                z_min.scatter_reduce_(0, idx_s[core], z_s[core], reduce="amin", include_self=True)
            cached.append(
                (
                    idx_s,
                    g_s,
                    z_s,
                    op_s,
                    col_s,
                    norm_f[ok][strong] if norm_f is not None else None,
                    sky_f[ok][strong] if sky_f is not None else None,
                    inv_z[ok][strong] if want_depth else None,
                    lid_f[ok][strong] if lid_f is not None else None,
                )
            )

    acc_rgb = torch.zeros((n_pix, 3), device=dev, dtype=torch.float32)
    acc_w = torch.zeros((n_pix,), device=dev, dtype=torch.float32)
    geom_w = torch.zeros((n_pix,), device=dev, dtype=torch.float32)
    acc_norm = torch.zeros((n_pix, 3), device=dev, dtype=torch.float32) if want_normal else None
    acc_sky = torch.zeros((n_pix,), device=dev, dtype=torch.float32) if want_normal else None
    acc_inv_z = torch.zeros((n_pix,), device=dev, dtype=torch.float32) if want_depth else None
    acc_z = torch.zeros((n_pix,), device=dev, dtype=torch.float32) if want_depth else None
    layer_acc_w = torch.zeros((n_layers, n_pix), device=dev, dtype=torch.float32) if want_layer_weights and n_layers > 0 else None
    layer_geom_w = torch.zeros((n_layers, n_pix), device=dev, dtype=torch.float32) if want_layer_weights and n_layers > 0 else None

    for idx_s, g_s, z_s, op_s, col_s, norm_s, sky_s, inv_zs, lid_s in cached:
        z_front = z_min[idx_s]
        rel_behind = (z_s - z_front).clamp(min=0.0) / z_front.clamp(min=0.1)
        vis_g = g_s * torch.exp(-depth_beta * rel_behind)
        w = op_s * vis_g
        acc_w.scatter_add_(0, idx_s, w)
        geom_w.scatter_add_(0, idx_s, vis_g)
        acc_rgb.scatter_add_(0, idx_s[:, None].expand(-1, 3), col_s * w[:, None])
        if acc_norm is not None and norm_s is not None:
            acc_norm.scatter_add_(0, idx_s[:, None].expand(-1, 3), norm_s * w[:, None])
        if acc_sky is not None and sky_s is not None:
            acc_sky.scatter_add_(0, idx_s, sky_s * w)
        if acc_inv_z is not None and acc_z is not None and inv_zs is not None:
            acc_inv_z.scatter_add_(0, idx_s, inv_zs * w)
            acc_z.scatter_add_(0, idx_s, z_s * w)
        if layer_acc_w is not None and layer_geom_w is not None and lid_s is not None:
            for li in range(n_layers):
                sel = lid_s == li
                if bool(sel.any()):
                    layer_acc_w[li].scatter_add_(0, idx_s[sel], w[sel])
                    layer_geom_w[li].scatter_add_(0, idx_s[sel], vis_g[sel])

    return {
        "rgb": acc_rgb,
        "acc_w": acc_w,
        "geom_w": geom_w,
        "z_min": z_min,
        "normal": acc_norm,
        "inv_z": acc_inv_z,
        "z_mean": acc_z,
        "sky_w": acc_sky,
        "layer_acc_w": layer_acc_w,
        "layer_geom_w": layer_geom_w,
    }


def _concat_layer_tensors(
    layers: Sequence[SurfelLayer],
    t_frame: float,
    cam_eye: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    if not layers:
        e3 = torch.empty((0, 3), device=device, dtype=torch.float32)
        e1 = torch.empty((0,), device=device, dtype=torch.float32)
        eb = torch.empty((0,), device=device, dtype=torch.bool)
        ei = torch.empty((0,), device=device, dtype=torch.int64)
        return e3, e3, e3, e3, e3, e1, eb, ei

    pos_l, tu_l, tv_l, rgb_l, nrm_l, op_l, sky_l, lid_l = [], [], [], [], [], [], [], []
    for li, layer in enumerate(layers):
        p, u, v, n, o = transform_layer_to_world(layer, t_frame, cam_eye)
        count = int(p.shape[0])
        pos_l.append(p.to(device=device))
        tu_l.append(u.to(device=device))
        tv_l.append(v.to(device=device))
        rgb_l.append(layer.rgb.to(device=device))
        nrm_l.append(n.to(device=device))
        op_l.append(o.to(device=device))
        sky_l.append(torch.full((count,), bool(layer.is_sky), device=device, dtype=torch.bool))
        lid_l.append(torch.full((count,), li, device=device, dtype=torch.int64))
    return (
        torch.cat(pos_l, dim=0),
        torch.cat(tu_l, dim=0),
        torch.cat(tv_l, dim=0),
        torch.cat(rgb_l, dim=0),
        torch.cat(nrm_l, dim=0),
        torch.cat(op_l, dim=0),
        torch.cat(sky_l, dim=0),
        torch.cat(lid_l, dim=0),
    )


def _apply_dof_blur(
    rgb_hw3: np.ndarray,
    z_hw: np.ndarray,
    focus_z_m: float,
    aperture_px: float,
) -> np.ndarray:
    """Apply smooth 2-level depth-of-field bokeh weighted by circle of confusion."""
    if float(aperture_px) <= 0.1 or float(focus_z_m) <= 0.05:
        return rgb_hw3
    fz = float(focus_z_m)
    z_safe = np.maximum(z_hw, 0.10)
    coc = np.abs(1.0 / z_safe - 1.0 / fz) * fz * (float(aperture_px) / 4.0)
    coc = np.clip(coc, 0.0, 1.0)[..., None].astype(np.float32)
    b1 = cv2.GaussianBlur(rgb_hw3, (0, 0), sigmaX=max(0.8, float(aperture_px) * 0.35))
    b2 = cv2.GaussianBlur(rgb_hw3, (0, 0), sigmaX=max(1.6, float(aperture_px) * 0.80))
    w1 = np.clip(coc * 2.0, 0.0, 1.0)
    w2 = np.clip((coc - 0.35) / 0.65, 0.0, 1.0)
    out = rgb_hw3 * (1.0 - w1) + b1 * w1
    out = out * (1.0 - w2) + b2 * w2
    return np.clip(out, 0.0, 1.0).astype(np.float32)


@torch.inference_mode()
def splat_stage_frame(
    scene: StageScene,
    pose: CameraRigKeyframe,
    t_frame: float,
    out_w: int,
    out_h: int,
    *,
    channels: Sequence[str] = ("rgb",),
    void_fill: str = "blur_inpaint",
    light_kfs: tuple[LightKeyframe, ...] | None = None,
    depth_band: tuple[float, float, float] | None = None,
    splat_scale: float = 0.85,
    radius_px: int = 2,
    depth_beta: float = 18.0,
    return_raw: bool = False,
) -> dict[str, Any]:
    """Render requested G-buffer channels for one frame via void-isolated EWA splatting."""
    ch_set = set(channels)
    want_rgb = "rgb" in ch_set or "dof_rgb" in ch_set
    want_dof = "dof_rgb" in ch_set
    want_clay = "clay" in ch_set
    want_inv_d = "inv_depth" in ch_set
    want_depth_band = depth_band is not None or "depth_band_mask" in ch_set
    want_depth = want_inv_d or want_dof or want_depth_band
    want_masks = "layer_masks" in ch_set

    dev = scene.K_norm.device
    R_np, t_np, eye, _target = camera_rig_to_w2c(pose, scene.pivot_z_m)
    R_t = torch.from_numpy(R_np).to(device=dev)
    t_t = torch.from_numpy(t_np).to(device=dev)
    fx, fy, cx, cy = intrinsics_for_fov(scene.K_norm, scene.fov_xy[0], pose.fov_x_deg, out_w, out_h)

    bg_layers = [l for l in scene.layers if l.static_bg_for_void_fill]
    shadow_layers = [l for l in scene.layers if (not l.static_bg_for_void_fill) and l.kind == "shadow_decal"]
    fg_layers = [l for l in scene.layers if (not l.static_bg_for_void_fill) and l.kind != "shadow_decal"]

    bg_buf = _concat_layer_tensors(bg_layers, t_frame, eye, dev)
    p1 = _rasterize_surfel_pass(
        *bg_buf,
        len(bg_layers),
        R_t,
        t_t,
        fx,
        fy,
        cx,
        cy,
        out_w,
        out_h,
        want_normal=want_clay,
        want_depth=want_depth,
        want_layer_weights=False,
        splat_scale=splat_scale,
        radius_px=radius_px,
        depth_beta=depth_beta,
    )

    bg_acc_w = p1["acc_w"]
    bg_alpha_t = (1.0 - torch.exp(-1.8 * bg_acc_w)).view(out_h, out_w).clamp(0.0, 1.0)
    bg_alpha_np = bg_alpha_t.cpu().numpy()
    bg_denom = bg_acc_w.clamp(min=1e-5)

    out: dict[str, Any] = {
        "alpha": bg_alpha_np,
        "disocclusion_mask": (bg_alpha_np < 0.25).astype(np.float32),
        "layer_masks": {},
    }

    bg_rgb_filled: np.ndarray | None = None
    if want_rgb:
        raw_bg = (p1["rgb"] / bg_denom[:, None]).view(out_h, out_w, 3).clamp(0.0, 1.0).cpu().numpy()
        if return_raw:
            out["raw_rgb"] = raw_bg.astype(np.float32)
        bg_rgb_filled = fill_disocclusion_voids(raw_bg, bg_alpha_np, mode=void_fill)

    bg_clay_filled: np.ndarray | None = None
    light_dir, ambient, diffuse, tint_rgb = (None, 0.30, 0.60, None)
    if want_clay:
        light_dir, ambient, diffuse, tint_rgb = evaluate_light(light_kfs, t_frame, device=dev)
        nrm_raw = p1["normal"] / bg_denom[:, None]
        nrm_unit = nrm_raw / nrm_raw.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        sky_frac = (p1["sky_w"] / bg_denom).view(out_h, out_w)
        flat_bg = sky_frac > 0.5
        raw_clay = shade_clay_from_normals(
            nrm_unit.view(out_h, out_w, 3),
            light_dir,
            ambient=ambient,
            diffuse=diffuse,
            tint_rgb=tint_rgb,
            flat_mask=flat_bg,
            flat_val=0.78,
        ).cpu().numpy()
        if return_raw:
            out["raw_clay"] = raw_clay.astype(np.float32)
        bg_clay_filled = fill_disocclusion_voids(raw_clay, bg_alpha_np, mode=void_fill)

    inv_near = 1.0 / max(scene.z_near_global, 0.05)
    inv_far = 1.0 / max(scene.z_far_global, 0.05)
    if inv_near - inv_far < 1e-5:
        inv_mid = max(0.5 * (inv_near + inv_far), 1e-4)
        half_span = max(0.25 * inv_mid, 1e-3)
        inv_far = max(inv_mid - half_span, 1e-4)
        inv_near = inv_mid + half_span
    inv_span = max(inv_near - inv_far, 1e-6)

    bg_inv_filled: np.ndarray | None = None
    bg_z_hw: np.ndarray | None = None
    if want_depth:
        avg_inv_bg = (p1["inv_z"] / bg_denom).view(out_h, out_w)
        bg_z_hw = (p1["z_mean"] / bg_denom).view(out_h, out_w).cpu().numpy()
        bg_z_hw = np.where(bg_alpha_np >= 0.25, bg_z_hw, scene.sky_dome_z)
        if want_inv_d:
            near_bg = ((avg_inv_bg - inv_far) / inv_span).clamp(0.0, 1.0)
            gray_bg = torch.where(bg_alpha_t >= 0.25, 0.04 + 0.96 * near_bg, torch.full_like(near_bg, 0.04))
            raw_inv = gray_bg[..., None].expand(-1, -1, 3).cpu().numpy()
            if return_raw:
                out["raw_inv_depth"] = raw_inv.astype(np.float32)
            bg_inv_filled = fill_disocclusion_voids(raw_inv, bg_alpha_np, mode=void_fill, grey_val=0.04)

    init_z: torch.Tensor | None = None
    if shadow_layers or fg_layers:
        init_z = torch.where(bg_alpha_t.reshape(-1) >= 0.25, p1["z_min"], torch.full_like(p1["z_min"], 1e6))

    # Pass 1.5: multiplicative contact shadows on background (never brighten clay, overwrite depth, or dilute actor feet)
    if shadow_layers and init_z is not None:
        sh_buf = _concat_layer_tensors(shadow_layers, t_frame, eye, dev)
        p_sh = _rasterize_surfel_pass(
            *sh_buf,
            len(shadow_layers),
            R_t,
            t_t,
            fx,
            fy,
            cx,
            cy,
            out_w,
            out_h,
            init_z_min=init_z,
            want_normal=False,
            want_depth=False,
            want_layer_weights=want_masks,
            splat_scale=splat_scale,
            radius_px=radius_px,
            depth_beta=depth_beta,
        )
        sh_acc_w = p_sh["acc_w"]
        sh_geom_w = p_sh["geom_w"]
        sh_mean_op = (sh_acc_w / sh_geom_w.clamp(min=1e-5)).clamp(0.0, 1.0)
        sh_geom_cov = (1.0 - torch.exp(-3.2 * sh_geom_w)).clamp(0.0, 1.0)
        sh_cov_np = (sh_mean_op * sh_geom_cov).view(out_h, out_w).clamp(0.0, 1.0).cpu().numpy()

        if want_masks and p_sh["layer_acc_w"] is not None and p_sh["layer_geom_w"] is not None:
            for li, layer in enumerate(shadow_layers):
                la = p_sh["layer_acc_w"][li]
                lg = p_sh["layer_geom_w"][li]
                lm_op = (la / lg.clamp(min=1e-5)).clamp(0.0, 1.0)
                lm_cov = (1.0 - torch.exp(-3.2 * lg)).clamp(0.0, 1.0)
                out["layer_masks"][layer.layer_id] = (lm_op * lm_cov).view(out_h, out_w).clamp(0.0, 1.0).cpu().numpy()

        if want_rgb and bg_rgb_filled is not None:
            sh_rgb = (p_sh["rgb"] / sh_acc_w.clamp(min=1e-5)[:, None]).view(out_h, out_w, 3).clamp(0.0, 1.0).cpu().numpy()
            bg_rgb_filled = np.clip(bg_rgb_filled * (1.0 - sh_cov_np[..., None] * (1.0 - sh_rgb)), 0.0, 1.0)
        if want_clay and bg_clay_filled is not None:
            bg_clay_filled = np.clip(bg_clay_filled * (1.0 - sh_cov_np[..., None]), 0.0, 1.0)

    fg_z_hw: np.ndarray | None = None
    fg_cov_np: np.ndarray | None = None
    if fg_layers and init_z is not None:
        fg_buf = _concat_layer_tensors(fg_layers, t_frame, eye, dev)
        p2 = _rasterize_surfel_pass(
            *fg_buf,
            len(fg_layers),
            R_t,
            t_t,
            fx,
            fy,
            cx,
            cy,
            out_w,
            out_h,
            init_z_min=init_z,
            want_normal=want_clay,
            want_depth=want_depth,
            want_layer_weights=want_masks,
            splat_scale=splat_scale,
            radius_px=radius_px,
            depth_beta=depth_beta,
        )
        fg_acc_w = p2["acc_w"]
        fg_geom_w = p2["geom_w"]
        fg_g_denom = fg_geom_w.clamp(min=1e-5)
        fg_w_denom = fg_acc_w.clamp(min=1e-5)
        mean_op = (fg_acc_w / fg_g_denom).clamp(0.0, 1.0)
        geom_cov = (1.0 - torch.exp(-3.2 * fg_geom_w)).clamp(0.0, 1.0)
        fg_cov_t = (mean_op * geom_cov).view(out_h, out_w).clamp(0.0, 1.0)
        fg_cov_np = fg_cov_t.cpu().numpy()
        comp_w = fg_cov_np[..., None]

        if want_masks and p2["layer_acc_w"] is not None and p2["layer_geom_w"] is not None:
            for li, layer in enumerate(fg_layers):
                la = p2["layer_acc_w"][li]
                lg = p2["layer_geom_w"][li]
                lm_op = (la / lg.clamp(min=1e-5)).clamp(0.0, 1.0)
                lm_cov = (1.0 - torch.exp(-3.2 * lg)).clamp(0.0, 1.0)
                out["layer_masks"][layer.layer_id] = (lm_op * lm_cov).view(out_h, out_w).clamp(0.0, 1.0).cpu().numpy()

        if want_rgb and bg_rgb_filled is not None:
            fg_rgb = (p2["rgb"] / fg_w_denom[:, None]).view(out_h, out_w, 3).clamp(0.0, 1.0).cpu().numpy()
            bg_rgb_filled = np.clip(bg_rgb_filled * (1.0 - comp_w) + fg_rgb * comp_w, 0.0, 1.0)

        if want_clay and bg_clay_filled is not None and light_dir is not None:
            fg_n = p2["normal"] / fg_w_denom[:, None]
            fg_n_unit = fg_n / fg_n.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            fg_clay = shade_clay_from_normals(
                fg_n_unit.view(out_h, out_w, 3),
                light_dir,
                ambient=ambient,
                diffuse=diffuse,
                tint_rgb=tint_rgb,
                flat_mask=(fg_cov_t < 0.02),
                flat_val=0.78,
            ).cpu().numpy()
            bg_clay_filled = np.clip(bg_clay_filled * (1.0 - comp_w) + fg_clay * comp_w, 0.0, 1.0)

        if want_depth:
            fg_z_hw = (p2["z_mean"] / fg_w_denom).view(out_h, out_w).cpu().numpy()
            if bg_z_hw is not None:
                bg_z_hw = np.where(fg_cov_np > 0.45, fg_z_hw, bg_z_hw)
            if want_inv_d and bg_inv_filled is not None:
                fg_inv_avg = (p2["inv_z"] / fg_w_denom).view(out_h, out_w)
                fg_near = ((fg_inv_avg - inv_far) / inv_span).clamp(0.0, 1.0)
                fg_gray = (0.04 + 0.96 * fg_near)[..., None].expand(-1, -1, 3).cpu().numpy()
                bg_inv_filled = np.clip(bg_inv_filled * (1.0 - comp_w) + fg_gray * comp_w, 0.0, 1.0)

        out["alpha"] = np.clip(np.maximum(bg_alpha_np, fg_cov_np), 0.0, 1.0)
        out["disocclusion_mask"] = (out["alpha"] < 0.25).astype(np.float32)

    if "rgb" in ch_set and bg_rgb_filled is not None:
        out["rgb"] = bg_rgb_filled.astype(np.float32)
    if want_dof and bg_rgb_filled is not None and bg_z_hw is not None:
        focus = float(pose.focus_z_m) if pose.focus_z_m is not None else float(scene.pivot_z_m)
        out["dof_rgb"] = _apply_dof_blur(bg_rgb_filled, bg_z_hw, focus, float(pose.aperture_px))
    if want_clay and bg_clay_filled is not None:
        out["clay"] = bg_clay_filled.astype(np.float32)
    if want_inv_d and bg_inv_filled is not None:
        out["inv_depth"] = bg_inv_filled.astype(np.float32)

    if want_depth_band and bg_z_hw is not None:
        q_lo, q_hi, feather = depth_band if depth_band is not None else (0.55, 1.0, 0.08)
        q_lo_c = max(0.0, min(1.0, float(q_lo)))
        q_hi_c = max(q_lo_c, min(1.0, float(q_hi)))
        z_valid_px = bg_z_hw[out["alpha"] >= 0.25]
        if z_valid_px.size > 0:
            d_lo, d_hi = np.quantile(z_valid_px, [q_lo_c, q_hi_c])
        else:
            d_lo, d_hi = scene.z_near_global, scene.z_far_global
        span = max(float(d_hi - d_lo), 1e-4)
        rel = (bg_z_hw - float(d_lo)) / span
        edge = max(float(feather), 1e-4)
        if q_lo_c <= 1e-6:
            rise_w = np.ones_like(rel, dtype=np.float32)
        else:
            rise_w = 0.5 - 0.5 * np.cos(math.pi * np.clip((rel + edge) / (2.0 * edge), 0.0, 1.0))
        if q_hi_c >= 1.0 - 1e-6:
            fall_w = np.ones_like(rel, dtype=np.float32)
        else:
            fall_w = 0.5 - 0.5 * np.cos(math.pi * np.clip((1.0 - rel + edge) / (2.0 * edge), 0.0, 1.0))
        out["depth_band_mask"] = np.clip(rise_w * fall_w, 0.0, 1.0).astype(np.float32)

    return out


def compute_spatial_audio_event(
    layer: SurfelLayer,
    frame: int,
    pose: CameraRigKeyframe,
    scene: StageScene,
    fov_x_deg: float,
    layer_mask_hw: np.ndarray | None,
    *,
    t_eval: float | None = None,
) -> SpatialAudioEvent:
    """Compute stereo pan (`[-1, 1]`) and inverse-distance gain for an actor/portal cue."""
    if layer.trajectory is None:
        return SpatialAudioEvent(
            frame=int(frame),
            layer_id=layer.layer_id,
            name=layer.name,
            preset="step",
            pan=0.0,
            gain=1.0,
            distance_m=scene.pivot_z_m,
            occluded=False,
        )
    R_np, t_np, _eye, _tgt = camera_rig_to_w2c(pose, scene.pivot_z_m)
    eval_t = float(frame) if t_eval is None else float(t_eval)
    wp = evaluate_actor_pose(layer.trajectory, eval_t)
    lift_y = 0.0 if layer.kind == "shadow_decal" else -float(wp.hop_lift_m)
    p_world = np.array([wp.x_m, wp.y_m + lift_y, wp.z_m], dtype=np.float32)
    p_cam = R_np @ p_world + t_np
    z_cam_raw = float(p_cam[2])
    z_cam = max(z_cam_raw, 0.15)
    x_cam = float(p_cam[0])
    dist = max(float(np.linalg.norm(p_cam)), 0.25)

    half_fov = max(math.radians(float(fov_x_deg)) * 0.5, 1e-3)
    az = math.atan2(x_cam, z_cam)
    pan = max(-1.0, min(1.0, az / half_fov))

    gain = float(scene.pivot_z_m) / dist
    occluded = (
        layer_mask_hw is None
        or layer_mask_hw.size == 0
        or float(layer_mask_hw.max()) < 0.15
        or z_cam_raw <= 0.10
    )
    if occluded:
        gain *= 0.72
    gain = max(0.05, min(2.5, gain))
    return SpatialAudioEvent(
        frame=int(frame),
        layer_id=layer.layer_id,
        name=layer.name,
        preset=(layer.trajectory.audio_cue_preset or "step").strip().lower(),
        pan=round(pan, 3),
        gain=round(gain, 3),
        distance_m=round(dist, 3),
        occluded=occluded,
    )


def render_stage_sequence(
    scene: StageScene,
    keyframes: tuple[CameraRigKeyframe, ...],
    length: int,
    out_w: int,
    out_h: int,
    *,
    channels: Sequence[str] = ("rgb",),
    void_fill: str = "blur_inpaint",
    light_kfs: tuple[LightKeyframe, ...] | None = None,
    depth_band: tuple[float, float, float] | None = None,
    t_curve: np.ndarray | Sequence[float] | None = None,
    splat_scale: float = 0.85,
    radius_px: int = 2,
    depth_beta: float = 18.0,
) -> StageRenderResult:
    """Render an entire `length`-frame `StageScene` sequence across requested G-buffer channels."""
    n_frames = max(1, int(length))
    ch_set = set(channels)
    has_audio_layers = any(
        (not l.static_bg_for_void_fill)
        and l.trajectory is not None
        and l.trajectory.audio_cue_preset
        and l.trajectory.audio_cue_frames
        for l in scene.layers
    )
    eff_channels = list(channels)
    if has_audio_layers and "layer_masks" not in ch_set:
        eff_channels.append("layer_masks")

    rgb_buf = np.empty((n_frames, out_h, out_w, 3), dtype=np.float32) if "rgb" in ch_set else None
    clay_buf = np.empty((n_frames, out_h, out_w, 3), dtype=np.float32) if "clay" in ch_set else None
    inv_buf = np.empty((n_frames, out_h, out_w, 3), dtype=np.float32) if "inv_depth" in ch_set else None
    dof_buf = np.empty((n_frames, out_h, out_w, 3), dtype=np.float32) if "dof_rgb" in ch_set else None
    alpha_buf = np.empty((n_frames, out_h, out_w), dtype=np.float32)
    disc_buf = np.empty((n_frames, out_h, out_w), dtype=np.float32) if "disocclusion_mask" in ch_set else None
    band_buf = np.empty((n_frames, out_h, out_w), dtype=np.float32) if (
        depth_band is not None or "depth_band_mask" in ch_set
    ) else None

    dyn_layers = [l for l in scene.layers if not l.static_bg_for_void_fill]
    layer_masks: dict[int, np.ndarray] = {}
    if "layer_masks" in ch_set:
        for l in dyn_layers:
            layer_masks[l.layer_id] = np.zeros((n_frames, out_h, out_w), dtype=np.float32)

    void_fracs: list[float] = []
    audio_events: list[SpatialAudioEvent] = []
    cue_lookup: dict[int, list[SurfelLayer]] = {}
    for l in dyn_layers:
        if l.trajectory and l.trajectory.audio_cue_preset and l.trajectory.audio_cue_frames:
            for cf in l.trajectory.audio_cue_frames:
                cue_lookup.setdefault(int(cf), []).append(l)

    for f in range(n_frames):
        t_val = float(f) if t_curve is None else float(t_curve[f])
        pose = evaluate_camera_rig(keyframes, t_val, scene.fov_xy[0])
        res = splat_stage_frame(
            scene,
            pose,
            t_val,
            out_w,
            out_h,
            channels=eff_channels,
            void_fill=void_fill,
            light_kfs=light_kfs,
            depth_band=depth_band,
            splat_scale=splat_scale,
            radius_px=radius_px,
            depth_beta=depth_beta,
        )
        alpha_buf[f] = res["alpha"]
        void_fracs.append(float((res["alpha"] < 0.25).mean()))
        if rgb_buf is not None:
            rgb_buf[f] = res["rgb"]
        if clay_buf is not None:
            clay_buf[f] = res["clay"]
        if inv_buf is not None:
            inv_buf[f] = res["inv_depth"]
        if dof_buf is not None:
            dof_buf[f] = res["dof_rgb"]
        if disc_buf is not None:
            disc_buf[f] = res["disocclusion_mask"]
        if band_buf is not None:
            band_buf[f] = res["depth_band_mask"]
        for lid, arr in layer_masks.items():
            if lid in res["layer_masks"]:
                arr[f] = res["layer_masks"][lid]

        if f in cue_lookup:
            eff_fov = float(pose.fov_x_deg if pose.fov_x_deg is not None else scene.fov_xy[0])
            for l in cue_lookup[f]:
                audio_events.append(
                    compute_spatial_audio_event(
                        l, f, pose, scene, eff_fov, res["layer_masks"].get(l.layer_id), t_eval=t_val
                    )
                )

    cues_lines = [
        f"{ev.frame}: {ev.preset} @{ev.gain:.2f} @pan={ev.pan:+.2f}"
        for ev in sorted(audio_events, key=lambda e: (e.frame, e.layer_id))
    ]
    return StageRenderResult(
        rgb=rgb_buf,
        clay=clay_buf,
        inv_depth=inv_buf,
        dof_rgb=dof_buf,
        alpha=alpha_buf,
        disocclusion_mask=disc_buf,
        layer_masks=layer_masks,
        depth_band_mask=band_buf,
        spatial_audio_events=audio_events,
        sound_cues_text="\n".join(cues_lines),
        void_fracs=void_fracs,
        stats={
            "frames": n_frames,
            "canvas": [out_w, out_h],
            "num_layers": len(scene.layers),
            "num_surfels": scene.num_surfels(),
            "void_frac_f0": round(void_fracs[0], 4),
            "void_frac_max": round(max(void_fracs), 4),
            "channels": sorted(ch_set),
        },
    )

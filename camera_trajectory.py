"""Zero-file 2D-Gaussian-splat 3D camera trajectory reference (`MiniMaxH3AppendCameraTrajectory`).

Lifts `image[0]` (`<Picture 1>`) into metric 3D points via `HyDenMoGe` (MoGe-2),
builds depth-edge-pruned oriented 2D Gaussian surfels, forward-splats a compact
`448x256` (exact 7:4 aspect, never upscaled) camera-motion proxy video along a
built-in preset (`orbit_right`, `orbit_left`, `dolly_in`, `crane_up`) or custom
keyframe path (with optional WAV beat-flux progress warping), fills disocclusion
voids, and appends the resulting silent clip directly to `H3References` in memory
as `<Video N>` with zero `.mp4` files on disk.

Pair with `MiniMaxH3GuideLatent(frame_idx=0)` and
`MiniMaxH3ReleaseReferences(end_percent=1.0, video_end_percent=0.33)` so H3 locks
onto the 3D camera parallax and framing during Steps `0..1` (`b = 0.50`) and then
releases `<Video N>` so Steps `2..5` inpaint disoccluded geometry, crisp textures,
natural subject motion, and synchronized audio natively.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from comfy_api.latest import io, ui

try:
    from . import h3_rules as _rules
    from . import scene_geometry as _geom
    from . import surfel_stage as _surfel
    from .reference_conditioning import (
        H3References,
        REFERENCES_CHAIN_TOOLTIP,
        RuntimeVideoReference,
        _appended_preview,
        _image_shape,
        _reference_tuple,
    )
except ImportError:  # run from the repo root by a check
    import h3_rules as _rules
    import scene_geometry as _geom
    import surfel_stage as _surfel
    from reference_conditioning import (
        H3References,
        REFERENCES_CHAIN_TOOLTIP,
        RuntimeVideoReference,
        _appended_preview,
        _image_shape,
        _reference_tuple,
    )

VIDEO_FPS = 24.0
_REPO_ROOT = Path(__file__).resolve().parent

CAMERA_PRESETS: tuple[str, ...] = (
    "orbit_right",
    "orbit_left",
    "dolly_in",
    "crane_up",
    "truck_right",
    "truck_left",
    "custom_keyframes",
)

FOV_MODES: tuple[str, ...] = _geom.FOV_MODES

VOID_FILL_MODES: tuple[str, ...] = (
    "blur_inpaint",
    "grey",
)
RENDER_MODES: tuple[str, ...] = _rules.CAMERA_RENDER_MODES

_PRESET_TARGETS: dict[str, dict[str, float]] = {
    "orbit_right": {"yaw": 12.0, "pitch": 0.0, "dolly": 0.26, "truck": 0.0, "rise": 0.04},
    "orbit_left": {"yaw": -12.0, "pitch": 0.0, "dolly": 0.26, "truck": 0.0, "rise": -0.02},
    "dolly_in": {"yaw": 0.0, "pitch": 0.0, "dolly": 0.44, "truck": 0.0, "rise": 0.0},
    "crane_up": {"yaw": 0.0, "pitch": 0.0, "dolly": 0.26, "truck": 0.0, "rise": 0.16},
    "truck_right": {"yaw": 8.0, "pitch": 0.0, "dolly": 0.28, "truck": 0.11, "rise": 0.02},
    "truck_left": {"yaw": -8.0, "pitch": 0.0, "dolly": 0.28, "truck": -0.11, "rise": 0.02},
}

_KEYFRAME_LINE_RE = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?s?)\s*:\s*(.+?)\s*$")
_ALLOWED_KF_KEYS: frozenset[str] = frozenset({"yaw", "pitch", "dolly", "truck", "rise"})


@dataclass(frozen=True)
class CameraKeyframe:
    frame: int
    yaw: float = 0.0      # degrees around subject pivot (+ = camera orbits right)
    pitch: float = 0.0    # degrees extra camera tilt (+ = tilt up, - = tilt down)
    dolly: float = 0.0    # fraction closer to pivot (+0.24 = 24% closer)
    truck: float = 0.0    # horizontal shift fraction of pivot_z (+ = camera right)
    rise: float = 0.0     # vertical pedestal fraction of pivot_z (+ = camera up)


def _ease_cosine(u: float) -> float:
    return 0.5 - 0.5 * math.cos(math.pi * max(0.0, min(1.0, u)))


def _parse_frame_token(token: str, length: int, *, line_no: int) -> int:
    tok = token.strip()
    if tok.endswith("s"):
        sec = float(tok[:-1])
        if sec < 0.0:
            raise ValueError(
                f"MiniMaxH3AppendCameraTrajectory line {line_no}: negative seconds {tok!r} are not supported"
            )
        resolved = int(round(sec * VIDEO_FPS))
    else:
        if "." in tok:
            raise ValueError(
                f"MiniMaxH3AppendCameraTrajectory line {line_no}: fractional time {tok!r} requires an `s` suffix"
            )
        f_val = int(tok)
        resolved = f_val if f_val >= 0 else length + f_val
    if resolved < 0 or resolved >= length:
        raise ValueError(
            f"MiniMaxH3AppendCameraTrajectory line {line_no}: frame {resolved} ({tok!r}) "
            f"is outside [0, {length - 1}]"
        )
    return resolved


def parse_camera_keyframes(keyframes_text: str, length: int) -> tuple[CameraKeyframe, ...]:
    """Parse multiline camera keyframes into a sorted tuple anchored at Frame 0."""
    if length < 5:
        raise ValueError(f"MiniMaxH3AppendCameraTrajectory requires length >= 5 frames (got {length})")
    if not isinstance(keyframes_text, str) or not keyframes_text.strip():
        raise ValueError("MiniMaxH3AppendCameraTrajectory: `keyframes` schedule is empty for custom_keyframes")

    by_frame: dict[int, CameraKeyframe] = {}
    for line_no, raw_line in enumerate(keyframes_text.splitlines(), 1):
        stripped = raw_line.split("#", 1)[0].strip()
        if not stripped:
            continue
        m = _KEYFRAME_LINE_RE.match(stripped)
        if not m:
            raise ValueError(
                f"MiniMaxH3AppendCameraTrajectory line {line_no}: expected `<frame_or_s>: key=val, ...`, got {stripped!r}"
            )
        frame = _parse_frame_token(m.group(1), length, line_no=line_no)
        vals: dict[str, float] = {}
        for chunk in re.split(r"[,\s]+", m.group(2).strip()):
            if not chunk:
                continue
            if "=" not in chunk:
                raise ValueError(
                    f"MiniMaxH3AppendCameraTrajectory line {line_no}: expected `key=value`, got {chunk!r}"
                )
            k, v = chunk.split("=", 1)
            key = k.strip().lower()
            if key not in _ALLOWED_KF_KEYS:
                raise ValueError(
                    f"MiniMaxH3AppendCameraTrajectory line {line_no}: unknown key {key!r} "
                    f"(expected one of {sorted(_ALLOWED_KF_KEYS)})"
                )
            fval = float(v.strip())
            if not math.isfinite(fval):
                raise ValueError(f"MiniMaxH3AppendCameraTrajectory line {line_no}: non-finite value for {key!r}")
            vals[key] = fval
        by_frame[frame] = CameraKeyframe(
            frame=frame,
            yaw=vals.get("yaw", 0.0),
            pitch=vals.get("pitch", 0.0),
            dolly=vals.get("dolly", 0.0),
            truck=vals.get("truck", 0.0),
            rise=vals.get("rise", 0.0),
        )

    if not by_frame:
        raise ValueError("MiniMaxH3AppendCameraTrajectory: no valid keyframes parsed")
    if 0 not in by_frame:
        by_frame[0] = CameraKeyframe(frame=0)
    return tuple(by_frame[k] for k in sorted(by_frame))


def _depth_boost_for_ratio(depth_ratio: float) -> float:
    """Scale orbit/crane/truck presets up cleanly on shallow-depth interiors without blowing out deep portraits."""
    return max(1.0, min(1.80, 1.90 - 0.42 * (max(1.0, float(depth_ratio)) - 1.0)))


def build_preset_keyframes(
    preset: str,
    length: int,
    strength: float = 1.0,
    *,
    depth_ratio: float = 3.2,
) -> tuple[CameraKeyframe, ...]:
    """Return `(f0_identity, f_end_target)` keyframes for a named preset, adapted smoothly to scene depth ratio."""
    if preset not in _PRESET_TARGETS:
        raise ValueError(f"Unknown camera preset {preset!r} (expected one of {tuple(_PRESET_TARGETS)})")
    s = float(strength)
    tgt = _PRESET_TARGETS[preset]
    boost = 1.0 if preset == "dolly_in" else _depth_boost_for_ratio(depth_ratio)
    extra_dolly = 0.0 if preset == "dolly_in" else 0.13 * (boost - 1.0)
    rise_scale = 1.0 + 0.85 * (boost - 1.0) if preset == "crane_up" else 1.0
    return (
        CameraKeyframe(frame=0),
        CameraKeyframe(
            frame=max(1, int(length) - 1),
            yaw=tgt["yaw"] * boost * s,
            pitch=tgt["pitch"] * s,
            dolly=max(-0.45, min(0.55, (tgt["dolly"] + extra_dolly) * s)),
            truck=tgt["truck"] * boost * s,
            rise=tgt["rise"] * rise_scale * s,
        ),
    )


def compute_audio_beat_flux(
    length: int,
    audio: dict[str, Any] | None,
) -> np.ndarray:
    """Compute smoothed per-24fps-frame onset flux in `[0.0, 2.0]` from a ComfyUI `AUDIO` dict."""
    n = max(1, int(length))
    zeros = np.zeros(n, dtype=np.float64)
    if audio is None or n <= 2:
        return zeros

    wav = audio.get("waveform") if isinstance(audio, dict) else None
    sr = int(audio.get("sample_rate", 0)) if isinstance(audio, dict) else 0
    if not torch.is_tensor(wav) or sr <= 0:
        return zeros

    mono = wav.detach().to(device="cpu", dtype=torch.float32)
    while mono.ndim > 2:
        mono = mono[0]
    if mono.ndim == 2:
        mono = mono.mean(dim=0)
    mono_np = mono.numpy()
    if mono_np.size < 16:
        return zeros

    # Per-24fps-frame RMS energy + positive onset flux
    spf = max(1.0, float(sr) / VIDEO_FPS)
    rms = np.zeros(n, dtype=np.float64)
    for f in range(n):
        s0 = int(round(f * spf))
        s1 = min(mono_np.size, max(s0 + 1, int(round((f + 1) * spf))))
        if s0 < mono_np.size:
            seg = mono_np[s0:s1]
            rms[f] = float(np.sqrt(np.mean(seg * seg) + 1e-12))
    flux = np.maximum(0.0, np.diff(rms, prepend=rms[0]))
    # Smooth flux over ~5 frames (200 ms) so camera velocity stays cinematic, never jittery
    kernel = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float64)
    smooth_flux = np.convolve(flux, kernel, mode="same")
    denom = float(np.percentile(smooth_flux, 95)) + 1e-8
    return np.clip(smooth_flux / denom, 0.0, 2.0)


def compute_beat_progress_curve(
    length: int,
    audio: dict[str, Any] | None,
    beat_speed_gain: float,
) -> np.ndarray:
    """Return monotonic timeline indices `t_eff[f] in [0, length - 1]` warped smoothly by audio flux."""
    n = int(length)
    base_lin = np.linspace(0.0, float(max(n - 1, 1)), n, dtype=np.float64)
    if audio is None or n <= 2:
        return base_lin

    norm_flux = compute_audio_beat_flux(n, audio)
    if not np.any(norm_flux):
        return base_lin

    # Pure continuous blend: gain=0.0 yields exact uniform weights = 1.0
    gain = max(0.0, float(beat_speed_gain))
    weights = 1.0 + gain * norm_flux
    weights[0] = 0.0
    cum = np.cumsum(weights)
    total = float(cum[-1])
    if total <= 1e-12:
        return base_lin
    return (cum / total) * float(n - 1)


def evaluate_camera_pose(
    keyframes: tuple[CameraKeyframe, ...],
    t_frame: float,
) -> CameraKeyframe:
    """Cosine-interpolate camera pose parameters at continuous frame index `t_frame`."""
    if t_frame <= keyframes[0].frame:
        return keyframes[0]
    if t_frame >= keyframes[-1].frame:
        return keyframes[-1]
    for a, b in zip(keyframes[:-1], keyframes[1:]):
        if a.frame <= t_frame <= b.frame:
            span = max(float(b.frame - a.frame), 1e-6)
            u = _ease_cosine((t_frame - float(a.frame)) / span)
            return CameraKeyframe(
                frame=int(round(t_frame)),
                yaw=a.yaw + u * (b.yaw - a.yaw),
                pitch=a.pitch + u * (b.pitch - a.pitch),
                dolly=a.dolly + u * (b.dolly - a.dolly),
                truck=a.truck + u * (b.truck - a.truck),
                rise=a.rise + u * (b.rise - a.rise),
            )
    return keyframes[-1]


def _look_at_w2c(eye: np.ndarray, target: np.ndarray, pitch_deg: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """OpenCV camera convention: +X right, +Y down, +Z forward (world up = -Y)."""
    up = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    forward = (target - eye).astype(np.float64)
    forward /= max(float(np.linalg.norm(forward)), 1e-8)
    right = np.cross(forward, up)
    rn = float(np.linalg.norm(right))
    if rn < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right /= rn
    down = np.cross(forward, right)
    down /= max(float(np.linalg.norm(down)), 1e-8)

    R = np.stack([right, down, forward], axis=0)
    if abs(pitch_deg) > 1e-6:
        # Positive pitch tilts camera UP (rotates camera frame around local +X right axis)
        rad = math.radians(pitch_deg)
        c, s = math.cos(rad), math.sin(rad)
        R_pitch = np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]], dtype=np.float64)
        R = R_pitch @ R
    t = -R @ eye.astype(np.float64)
    return R.astype(np.float32), t.astype(np.float32)


def _fit_cover_tensor(image: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """Center-crop and bilinear-resize `image[0]` (`[B, H, W, C]`) to `[1, 3, height, width]` float32 `[0, 1]`."""
    img0 = image[0:1, ..., :3].detach().to(device="cpu", dtype=torch.float32).clamp(0.0, 1.0)
    sh, sw = int(img0.shape[1]), int(img0.shape[2])
    target_ar = float(width) / float(height)
    src_ar = float(sw) / float(sh)
    if src_ar > target_ar:
        new_w = max(1, int(round(sh * target_ar)))
        x0 = max(0, (sw - new_w) // 2)
        img0 = img0[:, :, x0 : x0 + new_w, :]
    elif src_ar < target_ar:
        new_h = max(1, int(round(sw / target_ar)))
        y0 = max(0, (sh - new_h) // 2)
        img0 = img0[:, y0 : y0 + new_h, :, :]
    nchw = img0.permute(0, 3, 1, 2)
    if int(nchw.shape[2]) != int(height) or int(nchw.shape[3]) != int(width):
        nchw = F.interpolate(nchw, size=(int(height), int(width)), mode="bilinear", align_corners=False, antialias=True)
    return nchw.clamp(0.0, 1.0).contiguous()


def lift_scene_geometry(
    nchw_rgb: torch.Tensor,
    *,
    fov_mode: str = "cinema_50",
    fov_x_deg: float = 50.0,
    checkpoint: Path | str | None = None,
    device: str = "auto",
    apply_border_hygiene: bool = True,
    _model: Any = None,
) -> _geom.SceneDepthLift:
    """Run HyDen MoGe-2 on `[1, 3, H, W]` RGB `[0, 1]` via the shared `scene_geometry.MoGeSession`."""
    with _geom.MoGeSession(
        device=device,
        prefer_cuda=(device != "cpu"),
        checkpoint=checkpoint,
        model=_model,
    ) as moge:
        return moge.infer_nchw(
            nchw_rgb,
            fov_mode=fov_mode,
            fov_x_deg=float(fov_x_deg),
            apply_border_hygiene=apply_border_hygiene,
            output_device=moge.device,
        )


def infer_moge2_points(
    nchw_rgb: torch.Tensor,
    *,
    fov_mode: str = "cinema_50",
    fov_x_deg: float = 50.0,
    checkpoint: Path | str | None = None,
    device: str = "auto",
    _model: Any = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, tuple[float, float], float]:
    """Run HyDen MoGe-2 on `[1, 3, H, W]` raw RGB `[0, 1]`, returning `(points, depth, K, valid, fov_xy, elapsed_s)`."""
    lift = lift_scene_geometry(
        nchw_rgb,
        fov_mode=fov_mode,
        fov_x_deg=fov_x_deg,
        checkpoint=checkpoint,
        device=device,
        apply_border_hygiene=True,
        _model=_model,
    )
    return lift.points_hw3, lift.depth_hw, lift.K_3x3, lift.valid_hw, lift.fov_xy, lift.elapsed_s


def build_oriented_2d_surfels(
    points_hw3: torch.Tensor,
    rgb_hw3: torch.Tensor,
    valid_hw: torch.Tensor,
    K_3x3: torch.Tensor,
    edge_rel_thresh: float = 0.035,
    *,
    sky_hw: torch.Tensor | None = None,
    sky_dome_z: float | None = None,
) -> dict[str, torch.Tensor]:
    """Build depth-edge-pruned oriented 2D Gaussian surfels from metric 3D points.

    When `sky_hw` and `sky_dome_z` are provided, masked sky pixels are projected onto a
    distant sky dome (`z = sky_dome_z`) along their exact camera rays so outdoor horizons
    occlude crisply without leaving 20%+ Telea-blurred sky voids.
    """
    H, W, _ = points_hw3.shape
    pts_raw = points_hw3.to(dtype=torch.float32)
    pts_finite = torch.isfinite(pts_raw).all(dim=-1)
    points_hw3 = torch.nan_to_num(pts_raw, nan=0.0, posinf=0.0, neginf=0.0)
    valid_hw = valid_hw.to(device=points_hw3.device, dtype=torch.bool) & pts_finite
    z = points_hw3[..., 2].clamp(min=1e-3)

    du_r = torch.zeros_like(points_hw3)
    du_l = torch.zeros_like(points_hw3)
    dv_d = torch.zeros_like(points_hw3)
    dv_u = torch.zeros_like(points_hw3)
    du_r[:, :-1] = points_hw3[:, 1:] - points_hw3[:, :-1]
    du_l[:, 1:] = points_hw3[:, 1:] - points_hw3[:, :-1]
    dv_d[:-1, :] = points_hw3[1:, :] - points_hw3[:-1, :]
    dv_u[1:, :] = points_hw3[1:, :] - points_hw3[:-1, :]

    dz_r = (z[:, 1:] - z[:, :-1]).abs() / torch.minimum(z[:, 1:], z[:, :-1]).clamp(min=1e-3)
    dz_d = (z[1:, :] - z[:-1, :]).abs() / torch.minimum(z[1:, :], z[:-1, :]).clamp(min=1e-3)

    jump_r = F.pad(dz_r > edge_rel_thresh, (0, 1, 0, 0), value=True)
    jump_l = F.pad(dz_r > edge_rel_thresh, (1, 0, 0, 0), value=True)
    jump_d = F.pad(dz_d > edge_rel_thresh, (0, 0, 0, 1), value=True)
    jump_u = F.pad(dz_d > edge_rel_thresh, (0, 0, 1, 0), value=True)

    fx = max(float(K_3x3[0, 0].item()) * W, 1.0)
    fy = max(float(K_3x3[1, 1].item()) * H, 1.0)
    iso_u = torch.zeros_like(points_hw3)
    iso_u[..., 0] = z / fx
    iso_v = torch.zeros_like(points_hw3)
    iso_v[..., 1] = z / fy

    both_u = (~jump_r) & (~jump_l)
    tu = torch.where(
        both_u[..., None],
        0.5 * (du_r + du_l),
        torch.where((~jump_r)[..., None], du_r, torch.where((~jump_l)[..., None], du_l, iso_u)),
    )
    both_v = (~jump_d) & (~jump_u)
    tv = torch.where(
        both_v[..., None],
        0.5 * (dv_d + dv_u),
        torch.where((~jump_d)[..., None], dv_d, torch.where((~jump_u)[..., None], dv_u, iso_v)),
    )

    max_u = (2.2 * z / fx)[..., None]
    max_v = (2.2 * z / fy)[..., None]
    tu_norm = tu.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    tv_norm = tv.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    tu = tu * torch.minimum(torch.ones_like(tu_norm), max_u / tu_norm)
    tv = tv * torch.minimum(torch.ones_like(tv_norm), max_v / tv_norm)

    any_jump = jump_r | jump_l | jump_d | jump_u
    jump_dil = F.max_pool2d(any_jump.float()[None, None], kernel_size=5, stride=1, padding=2)[0, 0] > 0.5
    z_min3 = -F.max_pool2d(-z[None, None], kernel_size=3, stride=1, padding=1)[0, 0]
    z_max3 = F.max_pool2d(z[None, None], kernel_size=3, stride=1, padding=1)[0, 0]
    mixed_edge = jump_dil & (((z_max3 - z_min3) / z_min3.clamp(min=1e-3)) > 0.10)
    keep = valid_hw & torch.isfinite(z) & (z > 0.05) & (~mixed_edge)
    if not bool(keep.any()):
        keep = valid_hw & torch.isfinite(z) & (z > 0.05)

    pos_out = points_hw3[keep].contiguous()
    tu_out = tu[keep].contiguous()
    tv_out = tv[keep].contiguous()
    rgb_out = rgb_hw3[keep].contiguous()

    if sky_hw is not None and sky_dome_z is not None and float(sky_dome_z) > 0.5:
        sky_mask = sky_hw.to(device=points_hw3.device, dtype=torch.bool) & (~keep)
        if bool(sky_mask.any()):
            dev = points_hw3.device
            z_sky = float(sky_dome_z)
            fx_n = max(float(K_3x3[0, 0].item()), 1e-4)
            fy_n = max(float(K_3x3[1, 1].item()), 1e-4)
            cx_n = float(K_3x3[0, 2].item())
            cy_n = float(K_3x3[1, 2].item())
            ys, xs = torch.nonzero(sky_mask, as_tuple=True)
            u_n = (xs.to(dtype=torch.float32) + 0.5) / float(W)
            v_n = (ys.to(dtype=torch.float32) + 0.5) / float(H)
            x_sky = ((u_n - cx_n) / fx_n) * z_sky
            y_sky = ((v_n - cy_n) / fy_n) * z_sky
            z_vec = torch.full_like(x_sky, z_sky)
            sky_pos = torch.stack([x_sky, y_sky, z_vec], dim=-1)
            sky_tu = torch.zeros_like(sky_pos)
            sky_tu[:, 0] = (1.30 * z_sky) / fx
            sky_tv = torch.zeros_like(sky_pos)
            sky_tv[:, 1] = (1.30 * z_sky) / fy
            sky_rgb = rgb_hw3[ys, xs].to(device=dev, dtype=torch.float32)
            pos_out = torch.cat([pos_out, sky_pos], dim=0).contiguous()
            tu_out = torch.cat([tu_out, sky_tu], dim=0).contiguous()
            tv_out = torch.cat([tv_out, sky_tv], dim=0).contiguous()
            rgb_out = torch.cat([rgb_out, sky_rgb], dim=0).contiguous()

    return {
        "pos": pos_out,
        "tu": tu_out,
        "tv": tv_out,
        "rgb": rgb_out,
    }


@torch.inference_mode()
def splat_2d_gaussian_frame(
    surfels: dict[str, torch.Tensor],
    R_w2c: torch.Tensor,
    t_w2c: torch.Tensor,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    out_w: int,
    out_h: int,
    splat_scale: float = 0.85,
    radius_px: int = 2,
    depth_beta: float = 18.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Soft-z anisotropic 2D Gaussian splatting (EWA projection) in pure PyTorch."""
    device = surfels["pos"].device
    pos = surfels["pos"]
    tu = surfels["tu"]
    tv = surfels["tv"]
    rgb = surfels["rgb"]

    p_cam = pos @ R_w2c.T + t_w2c[None, :]
    z = p_cam[:, 2]
    in_front = z > 0.10
    p_cam = p_cam[in_front]
    z = z[in_front]
    tu_c = tu[in_front] @ R_w2c.T
    tv_c = tv[in_front] @ R_w2c.T
    col = rgb[in_front]

    inv_z = 1.0 / z
    u = fx * p_cam[:, 0] * inv_z + cx
    v = fy * p_cam[:, 1] * inv_z + cy

    in_view = (u >= -radius_px) & (u < out_w + radius_px) & (v >= -radius_px) & (v < out_h + radius_px)
    p_cam = p_cam[in_view]
    z = z[in_view]
    inv_z = inv_z[in_view]
    u = u[in_view]
    v = v[in_view]
    tu_c = tu_c[in_view]
    tv_c = tv_c[in_view]
    col = col[in_view]

    n_pix = out_h * out_w
    if int(z.numel()) == 0:
        return np.full((out_h, out_w, 3), 0.5, dtype=np.float32), np.zeros((out_h, out_w), dtype=np.float32)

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

    z_min = torch.full((n_pix,), 1e6, device=device, dtype=torch.float32)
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
            col_s = col[ok][strong]
            core = g_s > 0.15
            if bool(core.any()):
                z_min.scatter_reduce_(0, idx_s[core], z_s[core], reduce="amin", include_self=True)
            cached.append((idx_s, g_s, z_s, col_s))

    acc_rgb = torch.zeros((n_pix, 3), device=device, dtype=torch.float32)
    acc_w = torch.zeros((n_pix,), device=device, dtype=torch.float32)
    for idx_s, g_s, z_s, col_s in cached:
        z_front = z_min[idx_s]
        rel_behind = (z_s - z_front).clamp(min=0.0) / z_front.clamp(min=0.1)
        w = g_s * torch.exp(-depth_beta * rel_behind)
        acc_w.scatter_add_(0, idx_s, w)
        acc_rgb.scatter_add_(0, idx_s[:, None].expand(-1, 3), col_s * w[:, None])

    img = (acc_rgb / acc_w.clamp(min=1e-5)[:, None]).view(out_h, out_w, 3).clamp(0.0, 1.0)
    alpha = (1.0 - torch.exp(-1.8 * acc_w)).view(out_h, out_w).clamp(0.0, 1.0)
    return img.cpu().numpy(), alpha.cpu().numpy()


def fill_disocclusion_voids(img_rgb: np.ndarray, alpha: np.ndarray, mode: str = "blur_inpaint") -> np.ndarray:
    """Fill disoccluded regions cleanly via Telea inpaint + soft Gaussian feather or flat mid-grey."""
    if mode == "grey":
        bg = np.full_like(img_rgb, 0.50)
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


def _depth_turbo_rgb(
    depth_hw: np.ndarray,
    valid_hw: np.ndarray,
    *,
    sky_hw: np.ndarray | None = None,
    border_hw: np.ndarray | None = None,
) -> np.ndarray:
    """Colorize inverse metric depth with TURBO colormap (delegates to shared `scene_geometry`)."""
    return _geom.depth_to_turbo_rgb(depth_hw, valid_hw, sky_hw=sky_hw, border_hw=border_hw)


def _make_topdown_cloud_base(
    pts_xz: np.ndarray,
    rgb_01: np.ndarray,
    eyes_xz: np.ndarray,
    pivot_z: float,
    out_w: int,
    out_h: int,
) -> tuple[np.ndarray, Any]:
    """Render static top-down metric 3D point cloud (X-Z in meters) + full trajectory arc."""
    canvas = np.full((out_h, out_w, 3), 16, dtype=np.uint8)
    z_max = max(float(pivot_z * 1.45), 1.5)
    if pts_xz.shape[0] > 0:
        z_max = max(z_max, float(np.percentile(pts_xz[:, 1], 97)) * 1.08)
    z_min = min(-0.35, float(eyes_xz[:, 1].min()) - 0.35) if eyes_xz.shape[0] > 0 else -0.35

    x_abs = max(1.6, float(np.abs(eyes_xz[:, 0]).max()) * 1.35) if eyes_xz.shape[0] > 0 else 1.6
    if pts_xz.shape[0] > 0:
        x_abs = max(x_abs, float(np.percentile(np.abs(pts_xz[:, 0]), 97)) * 1.10)
    # Keep isotropic meter scaling so frustum angles look geometrically true
    z_span = max(z_max - z_min, 0.5)
    pad_px = 14
    avail_w = max(out_w - 2 * pad_px, 16)
    avail_h = max(out_h - 2 * pad_px, 16)
    scale = min(avail_w / max(2.0 * x_abs, 0.5), avail_h / z_span)

    def to_px(x_m: float, z_m: float) -> tuple[int, int]:
        px = int(round(out_w * 0.5 + x_m * scale))
        py = int(round(out_h - pad_px - (z_m - z_min) * scale))
        return px, py

    # Scale-invariant logarithmic world gridlines (1-2-5 x 10^k meters)
    grid_step = _geom.nice_grid_step(z_span, target_lines=6)
    z_g = 0.0
    while z_g <= z_max + 1e-6:
        _, py = to_px(0.0, z_g)
        if 0 <= py < out_h:
            cv2.line(canvas, (0, py), (out_w - 1, py), (30, 34, 46), 1)
            if 14 <= py <= out_h - 6:
                cv2.putText(
                    canvas,
                    _geom.format_meters_label(z_g),
                    (4, py - 3),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.30,
                    (92, 102, 122),
                    1,
                    cv2.LINE_AA,
                )
        z_g += grid_step
    x_count = min(20, int(math.ceil(x_abs / max(grid_step, 1e-3))))
    for ix in range(-x_count, x_count + 1):
        px, _ = to_px(float(ix) * grid_step, 0.0)
        if 0 <= px < out_w:
            cv2.line(canvas, (px, 0), (px, out_h - 1), (30, 34, 46), 1)

    if pts_xz.shape[0] > 0:
        pxs = np.round(out_w * 0.5 + pts_xz[:, 0] * scale).astype(np.int32)
        pys = np.round(out_h - pad_px - (pts_xz[:, 1] - z_min) * scale).astype(np.int32)
        ok = (pxs >= 0) & (pxs < out_w) & (pys >= 0) & (pys < out_h)
        pxs, pys, cols = pxs[ok], pys[ok], (np.clip(rgb_01[ok], 0.0, 1.0) * 255.0).astype(np.uint8)
        order = np.argsort(-pts_xz[ok, 1])  # painter's order far -> near
        canvas[pys[order], pxs[order]] = cols[order]

    # Pivot marker & full trajectory polyline
    pv_px = to_px(0.0, pivot_z)
    cv2.circle(canvas, pv_px, 4, (255, 110, 90), -1, cv2.LINE_AA)
    if eyes_xz.shape[0] >= 2:
        pts_arc = [to_px(float(ex), float(ez)) for ex, ez in eyes_xz]
        for a, b in zip(pts_arc[:-1], pts_arc[1:]):
            cv2.line(canvas, a, b, (95, 120, 165), 2, cv2.LINE_AA)
        cv2.circle(canvas, pts_arc[0], 3, (220, 225, 235), -1, cv2.LINE_AA)

    return canvas, (to_px, z_max)


def _draw_camera_frustum_topdown(
    base_rgb: np.ndarray,
    mapper: tuple[Any, float],
    eye_xz: tuple[float, float],
    target_xz: tuple[float, float],
    fov_x_deg: float,
    color_rgb: tuple[int, int, int],
    *,
    label_top: str,
    label_sub: str,
) -> np.ndarray:
    """Draw a moving camera eye & FOV frustum cone onto a copy of the top-down cloud."""
    img = base_rgb.copy()
    to_px, z_max = mapper
    ex, ez = eye_xz
    tx, tz = target_xz
    eye_px = to_px(ex, ez)
    fwd = np.array([tx - ex, tz - ez], dtype=np.float64)
    fwd /= max(float(np.linalg.norm(fwd)), 1e-6)
    ray_len = max(z_max - ez, 1.0)
    half_rad = math.radians(max(10.0, min(75.0, float(fov_x_deg) * 0.5)))
    for sign in (-1.0, 1.0):
        ang = sign * half_rad
        rx = fwd[0] * math.cos(ang) - fwd[1] * math.sin(ang)
        rz = fwd[0] * math.sin(ang) + fwd[1] * math.cos(ang)
        cv2.line(img, eye_px, to_px(ex + rx * ray_len, ez + rz * ray_len), color_rgb, 1, cv2.LINE_AA)
    cv2.line(img, eye_px, to_px(tx, tz), (120, 130, 155), 1, cv2.LINE_AA)
    cv2.circle(img, eye_px, 5, color_rgb, -1, cv2.LINE_AA)
    cv2.putText(img, label_top, (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (225, 232, 244), 1, cv2.LINE_AA)
    cv2.putText(img, label_sub, (8, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.39, color_rgb, 1, cv2.LINE_AA)
    return img


def _build_node_preview_sheet(
    depth_rgb: np.ndarray,
    topdown_end: np.ndarray,
    raw_end_01: np.ndarray,
    filled_end_01: np.ndarray,
    stats: dict[str, Any],
) -> torch.Tensor:
    """Build a crisp 2x2 diagnostic splat sheet (`[1, H, W, 3]`) shown directly on the ComfyUI node card."""
    sw, sh = 448, 256
    pad, hdr = 8, 22
    W_out = 2 * sw + 3 * pad
    H_out = 2 * (sh + hdr) + 3 * pad
    sheet = np.full((H_out, W_out, 3), 16, dtype=np.uint8)

    d_tile = cv2.resize(depth_rgb, (sw, sh), interpolation=cv2.INTER_AREA)
    td_tile = cv2.resize(topdown_end, (sw, sh), interpolation=cv2.INTER_AREA)
    raw_tile = cv2.resize((np.clip(raw_end_01, 0.0, 1.0) * 255.0).astype(np.uint8), (sw, sh), interpolation=cv2.INTER_AREA)
    fil_tile = cv2.resize((np.clip(filled_end_01, 0.0, 1.0) * 255.0).astype(np.uint8), (sw, sh), interpolation=cv2.INTER_AREA)

    end_pose = stats.get("resolved_end_pose", {})
    tiles = [
        (
            f"1. MoGe-2 Depth (fov={stats['fov_deg'][0]:.0f}d, pivot={stats['pivot_z_m']:.2f}m, bg={stats['bg_p90_m']:.2f}m)",
            d_tile,
            (215, 225, 240),
        ),
        (
            f"2. Top-Down 3D Cloud + Path ({stats['preset']} y={end_pose.get('yaw', 0):+.1f}d d={end_pose.get('dolly', 0)*100:.0f}% r={end_pose.get('rise', 0)*100:.0f}%)",
            td_tile,
            (255, 215, 80),
        ),
        (
            f"3. Raw 2D-Gaussian Splat @ End (grey voids={stats['void_frac_max']*100:.1f}% max)",
            raw_tile,
            (110, 225, 255),
        ),
        (
            f"4. Void-Filled <Video 1> ({stats.get('render_mode', 'rgb')}, {stats['canvas'][0]}x{stats['canvas'][1]}, {stats['void_fill']})",
            fil_tile,
            (150, 245, 165),
        ),
    ]
    for idx, (lbl, tile, col) in enumerate(tiles):
        r, c = divmod(idx, 2)
        x0 = pad + c * (sw + pad)
        y0 = pad + r * (sh + hdr + pad)
        cv2.putText(sheet, lbl, (x0 + 2, y0 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.39, col, 1, cv2.LINE_AA)
        sheet[y0 + hdr : y0 + hdr + sh, x0 : x0 + sw] = tile

    return torch.from_numpy(sheet.astype(np.float32) / 255.0).unsqueeze(0).contiguous()


def render_camera_trajectory_with_diagnostics(
    image: torch.Tensor,
    *,
    length: int = _rules.CAMERA_TRAJECTORY_DEFAULTS["length"],
    preset: str = _rules.CAMERA_TRAJECTORY_DEFAULTS["preset"],
    strength: float = _rules.CAMERA_TRAJECTORY_DEFAULTS["strength"],
    keyframes: str = _rules.CAMERA_TRAJECTORY_DEFAULTS["keyframes"],
    fov_mode: str = _rules.CAMERA_TRAJECTORY_DEFAULTS["fov_mode"],
    fov_x_deg: float = _rules.CAMERA_TRAJECTORY_DEFAULTS["fov_x_deg"],
    void_fill: str = _rules.CAMERA_TRAJECTORY_DEFAULTS["void_fill"],
    canvas_width: int = _rules.CAMERA_TRAJECTORY_DEFAULTS["canvas_width"],
    canvas_height: int = _rules.CAMERA_TRAJECTORY_DEFAULTS["canvas_height"],
    audio: dict[str, Any] | None = None,
    beat_speed_gain: float = _rules.CAMERA_TRAJECTORY_DEFAULTS["beat_speed_gain"],
    render_mode: str = _rules.CAMERA_TRAJECTORY_DEFAULTS["render_mode"],
    moge_supersample: int = 2,
    device: str = "auto",
    checkpoint: Path | str | None = None,
    _model: Any = None,
    build_diagnostics: bool = True,
) -> tuple[torch.Tensor, dict[str, Any], torch.Tensor | None, torch.Tensor | None]:
    """Run MoGe-2 + 2D-Gaussian surfel splatting and return `(frames, stats, splat_hud, preview_sheet)`."""
    n_frames = int(length)
    if n_frames < 5:
        raise ValueError(f"MiniMaxH3AppendCameraTrajectory requires length >= 5 (got {n_frames})")
    if preset not in CAMERA_PRESETS:
        raise ValueError(f"Unknown camera preset {preset!r} (expected one of {CAMERA_PRESETS})")
    if void_fill not in VOID_FILL_MODES:
        raise ValueError(f"Unknown void_fill {void_fill!r} (expected one of {VOID_FILL_MODES})")
    if render_mode not in RENDER_MODES:
        raise ValueError(f"Unknown render_mode {render_mode!r} (expected one of {RENDER_MODES})")

    cw = max(128, (int(canvas_width) // 32) * 32)
    ch = max(128, (int(canvas_height) // 32) * 32)
    ss = max(1, int(moge_supersample))
    moge_w, moge_h = cw * ss, ch * ss

    nchw = _fit_cover_tensor(image, moge_w, moge_h)
    lift = lift_scene_geometry(
        nchw,
        fov_mode=fov_mode,
        fov_x_deg=float(fov_x_deg),
        checkpoint=checkpoint,
        device=device,
        apply_border_hygiene=True,
        _model=_model,
    )
    points_hw3 = lift.points_hw3
    depth_hw = lift.depth_hw
    K_3x3 = lift.K_3x3
    valid_hw = lift.valid_hw
    sky_hw = lift.sky_hw
    border_hw = lift.border_hw
    fov_xy = lift.fov_xy
    moge_s = lift.elapsed_s
    run_dev = points_hw3.device
    rgb_hw3 = nchw[0].permute(1, 2, 0).to(device=run_dev, dtype=torch.float32)

    pivot_z = lift.pivot_z_m
    bg_p90 = lift.bg_p90_m
    depth_ratio = lift.depth_ratio
    depth_boost = 1.0 if preset in ("custom_keyframes", "dolly_in") else _depth_boost_for_ratio(depth_ratio)
    sky_dome_z = max(bg_p90 * 2.8, pivot_z * 5.0)
    letterbox_frac = float(border_hw.float().mean().item())
    sky_frac = float(sky_hw.float().mean().item())

    kfs = (
        parse_camera_keyframes(keyframes, n_frames)
        if preset == "custom_keyframes"
        else build_preset_keyframes(preset, n_frames, strength=float(strength), depth_ratio=depth_ratio)
    )

    surfels = build_oriented_2d_surfels(
        points_hw3,
        rgb_hw3,
        valid_hw,
        K_3x3,
        sky_hw=sky_hw,
        sky_dome_z=sky_dome_z,
    )
    num_surfels = int(surfels["pos"].shape[0])
    stage_scene = (
        _surfel.build_scene_layers_from_lift(
            points_hw3,
            rgb_hw3,
            valid_hw,
            K_3x3,
            sky_hw=sky_hw,
            sky_dome_z=sky_dome_z,
            pivot_z_m=pivot_z,
            bg_p90_m=bg_p90,
            depth_ratio=depth_ratio,
            fov_xy=fov_xy,
        )
        if render_mode != "rgb"
        else None
    )

    fx = float(K_3x3[0, 0].item()) * cw
    fy = float(K_3x3[1, 1].item()) * ch
    cx = float(K_3x3[0, 2].item()) * cw
    cy = float(K_3x3[1, 2].item()) * ch

    eye0 = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    target0 = np.array([0.0, 0.0, pivot_z], dtype=np.float32)
    base_v = eye0 - target0  # [0, 0, -pivot_z]

    t_curve = compute_beat_progress_curve(n_frames, audio, float(beat_speed_gain))
    poses: list[CameraKeyframe] = []
    eyes_list: list[np.ndarray] = []
    targets_list: list[np.ndarray] = []
    for f in range(n_frames):
        pose = evaluate_camera_pose(kfs, float(t_curve[f]))
        yaw = math.radians(pose.yaw)
        scale_r = max(0.35, 1.0 - pose.dolly)
        rx = base_v[0] * math.cos(yaw) - base_v[2] * math.sin(yaw)
        rz = base_v[0] * math.sin(yaw) + base_v[2] * math.cos(yaw)
        eye = target0 + np.array(
            [
                rx * scale_r + pose.truck * pivot_z,
                -pose.rise * pivot_z,
                rz * scale_r,
            ],
            dtype=np.float32,
        )
        look_target = target0 + np.array([pose.truck * pivot_z, 0.0, 0.0], dtype=np.float32)
        poses.append(pose)
        eyes_list.append(eye)
        targets_list.append(look_target)

    out_frames = np.empty((n_frames, ch, cw, 3), dtype=np.float32)
    void_fracs: list[float] = []

    hud_w = min(cw, 384)
    hud_h = max(128, (int(round(hud_w * ch / max(cw, 1))) // 2) * 2)
    splat_hud_np: np.ndarray | None = None
    topdown_base: np.ndarray | None = None
    topdown_mapper: tuple[Any, float] | None = None
    raw_end_01: np.ndarray | None = None
    topdown_end_rgb: np.ndarray | None = None

    t_hud0 = 0.0
    hud_s = 0.0
    if build_diagnostics:
        t_hud0 = time.perf_counter()
        splat_hud_np = np.empty((n_frames, hud_h, hud_w * 3, 3), dtype=np.float32)
        pts_np = surfels["pos"].detach().cpu().numpy()
        rgb_np = surfels["rgb"].detach().cpu().numpy()
        rigid_cloud = pts_np[:, 2] < (sky_dome_z * 0.92)
        if bool(rigid_cloud.any()):
            pts_np = pts_np[rigid_cloud]
            rgb_np = rgb_np[rigid_cloud]
        stride = max(1, int(pts_np.shape[0] // 80000))
        pts_xz = pts_np[::stride, [0, 2]]
        rgb_sub = rgb_np[::stride]
        eyes_xz = np.stack([[float(e[0]), float(e[2])] for e in eyes_list], axis=0)
        topdown_base, topdown_mapper = _make_topdown_cloud_base(pts_xz, rgb_sub, eyes_xz, pivot_z, hud_w, hud_h)
        hud_s += time.perf_counter() - t_hud0

    t_splat0 = time.perf_counter()
    for f in range(n_frames):
        pose = poses[f]
        eye = eyes_list[f]
        look_target = targets_list[f]
        R_np, t_np = _look_at_w2c(eye, look_target, pitch_deg=pose.pitch)
        R_t = torch.from_numpy(R_np).to(device=run_dev)
        t_t = torch.from_numpy(t_np).to(device=run_dev)

        if stage_scene is not None:
            res_f = _surfel.splat_stage_frame(
                stage_scene,
                _surfel.CameraRigKeyframe(
                    frame=f,
                    yaw=pose.yaw,
                    pitch=pose.pitch,
                    dolly=pose.dolly,
                    truck=pose.truck,
                    rise=pose.rise,
                ),
                float(f),
                cw,
                ch,
                channels=(render_mode,),
                void_fill=void_fill,
                return_raw=build_diagnostics,
            )
            alpha_f = res_f["alpha"]
            filled_f = res_f[render_mode]
            raw_pre = res_f.get(f"raw_{render_mode}")
            raw_grey_src = (
                _surfel.fill_disocclusion_voids(raw_pre, alpha_f, mode="grey")
                if raw_pre is not None
                else None
            )
        else:
            img_f, alpha_f = splat_2d_gaussian_frame(surfels, R_t, t_t, fx, fy, cx, cy, cw, ch)
            filled_f = fill_disocclusion_voids(img_f, alpha_f, mode=void_fill)
            raw_grey_src = None
        vf = float((alpha_f < 0.25).mean())
        void_fracs.append(vf)
        out_frames[f] = filled_f

        if build_diagnostics and splat_hud_np is not None and topdown_base is not None and topdown_mapper is not None:
            th0 = time.perf_counter()
            raw_grey_f = raw_grey_src if raw_grey_src is not None else fill_disocclusion_voids(img_f, alpha_f, mode="grey")
            td_f = _draw_camera_frustum_topdown(
                topdown_base,
                topdown_mapper,
                (float(eye[0]), float(eye[2])),
                (float(look_target[0]), float(look_target[2])),
                fov_xy[0],
                (255, 215, 75),
                label_top=f"TOP-DOWN 3D ({preset}) f{f:03d}/{n_frames - 1}",
                label_sub=f"yaw={pose.yaw:+.1f}d dolly={pose.dolly*100:.0f}% rise={pose.rise*100:.0f}%",
            )
            p_raw = cv2.resize((np.clip(raw_grey_f, 0.0, 1.0) * 255.0).astype(np.uint8), (hud_w, hud_h), interpolation=cv2.INTER_AREA)
            p_fil = cv2.resize((np.clip(filled_f, 0.0, 1.0) * 255.0).astype(np.uint8), (hud_w, hud_h), interpolation=cv2.INTER_AREA)
            cv2.putText(p_raw, f"RAW 2D SPLAT (void={vf*100:.1f}%)", (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (110, 230, 255), 1, cv2.LINE_AA)
            cv2.putText(p_fil, f"VOID-FILLED <Video 1> ({render_mode}/{void_fill})", (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 245, 165), 1, cv2.LINE_AA)
            strip = np.concatenate([td_f, p_raw, p_fil], axis=1)
            splat_hud_np[f] = strip.astype(np.float32) / 255.0
            if f == n_frames - 1:
                raw_end_01 = raw_grey_f
                topdown_end_rgb = td_f
            hud_s += time.perf_counter() - th0
    splat_s = time.perf_counter() - t_splat0 - hud_s

    end_p = poses[-1]
    stats = {
        "preset": preset,
        "render_mode": render_mode,
        "strength": round(float(strength), 3),
        "frames": n_frames,
        "canvas": [cw, ch],
        "fov_mode": fov_mode,
        "fov_deg": [round(fov_xy[0], 2), round(fov_xy[1], 2)],
        "pivot_z_m": round(pivot_z, 3),
        "bg_p90_m": round(bg_p90, 3),
        "depth_ratio": round(depth_ratio, 3),
        "depth_boost": round(depth_boost, 3),
        "resolved_end_pose": {
            "yaw": round(end_p.yaw, 2),
            "pitch": round(end_p.pitch, 2),
            "dolly": round(end_p.dolly, 3),
            "truck": round(end_p.truck, 3),
            "rise": round(end_p.rise, 3),
        },
        "num_surfels": num_surfels,
        "void_fill": void_fill,
        "void_frac_f0": round(void_fracs[0], 4),
        "void_frac_max": round(max(void_fracs), 4),
        "letterbox_frac": round(letterbox_frac, 4),
        "sky_frac": round(sky_frac, 4),
        "moge_seconds": round(moge_s, 3),
        "splat_seconds": round(max(0.0, splat_s), 3),
        "hud_seconds": round(hud_s, 3),
        "beat_warped": bool(audio is not None),
        "beat_speed_gain": round(float(beat_speed_gain), 3),
        "keyframe_count": len(kfs),
    }

    preview_sheet_t: torch.Tensor | None = None
    splat_hud_t: torch.Tensor | None = None
    if build_diagnostics and splat_hud_np is not None and topdown_end_rgb is not None and raw_end_01 is not None:
        depth_rgb = _depth_turbo_rgb(
            depth_hw.detach().cpu().numpy(),
            valid_hw.detach().cpu().numpy(),
            sky_hw=sky_hw.detach().cpu().numpy(),
            border_hw=border_hw.detach().cpu().numpy(),
        )
        preview_sheet_t = _build_node_preview_sheet(depth_rgb, topdown_end_rgb, raw_end_01, out_frames[-1], stats)
        splat_hud_t = torch.from_numpy(splat_hud_np).contiguous()

    return torch.from_numpy(out_frames).contiguous(), stats, splat_hud_t, preview_sheet_t


def render_camera_trajectory_from_image(
    image: torch.Tensor,
    *,
    length: int = _rules.CAMERA_TRAJECTORY_DEFAULTS["length"],
    preset: str = _rules.CAMERA_TRAJECTORY_DEFAULTS["preset"],
    strength: float = _rules.CAMERA_TRAJECTORY_DEFAULTS["strength"],
    keyframes: str = _rules.CAMERA_TRAJECTORY_DEFAULTS["keyframes"],
    fov_mode: str = _rules.CAMERA_TRAJECTORY_DEFAULTS["fov_mode"],
    fov_x_deg: float = _rules.CAMERA_TRAJECTORY_DEFAULTS["fov_x_deg"],
    void_fill: str = _rules.CAMERA_TRAJECTORY_DEFAULTS["void_fill"],
    canvas_width: int = _rules.CAMERA_TRAJECTORY_DEFAULTS["canvas_width"],
    canvas_height: int = _rules.CAMERA_TRAJECTORY_DEFAULTS["canvas_height"],
    audio: dict[str, Any] | None = None,
    beat_speed_gain: float = _rules.CAMERA_TRAJECTORY_DEFAULTS["beat_speed_gain"],
    render_mode: str = _rules.CAMERA_TRAJECTORY_DEFAULTS["render_mode"],
    moge_supersample: int = 2,
    device: str = "auto",
    checkpoint: Path | str | None = None,
    _model: Any = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Run MoGe-2 + 2D-Gaussian surfel splatting and return `([F, H, W, 3] float32, stats_dict)`."""
    frames, stats, _, _ = render_camera_trajectory_with_diagnostics(
        image,
        length=length,
        preset=preset,
        strength=strength,
        keyframes=keyframes,
        fov_mode=fov_mode,
        fov_x_deg=fov_x_deg,
        void_fill=void_fill,
        canvas_width=canvas_width,
        canvas_height=canvas_height,
        audio=audio,
        beat_speed_gain=beat_speed_gain,
        render_mode=render_mode,
        moge_supersample=moge_supersample,
        device=device,
        checkpoint=checkpoint,
        _model=_model,
        build_diagnostics=False,
    )
    return frames, stats


class MiniMaxH3AppendCameraTrajectory(io.ComfyNode):
    """Append an in-memory MoGe-2 2D-Gaussian-splat 3D camera trajectory to `H3References` as `<Video N>`."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        d = _rules.CAMERA_TRAJECTORY_DEFAULTS
        return io.Schema(
            node_id="MiniMaxH3AppendCameraTrajectory",
            display_name="Append MiniMax H3 Camera Trajectory",
            category="MiniMaxH3/references",
            description=(
                "Lift `image` (`<Picture 1>`) into metric 3D points via HyDen MoGe-2, "
                "forward-splat depth-edge-pruned oriented 2D Gaussian surfels along a "
                "depth-calibrated 3D camera trajectory (`orbit_right`, `orbit_left`, "
                "`dolly_in`, `crane_up`, `truck_right`, `truck_left`, or `custom_keyframes`), "
                "display a live 2x2 splat diagnostic preview directly on the node card, "
                "and append the silent `448x256` proxy clip directly to `references` as "
                "`<Video N>` with zero `.mp4` files on disk. Wire `splat_hud` to "
                "`VHS_VideoCombine` to inspect the full animated top-down cloud + raw splat "
                "+ void-filled proxy alongside the final H3 render. Pair with "
                "`MiniMaxH3GuideLatent(frame_idx=0)` and "
                "`MiniMaxH3ReleaseReferences(end_percent=1.0, video_end_percent=0.33)`."
            ),
            inputs=[
                io.Image.Input(
                    "image",
                    tooltip="Source still (`<Picture 1>` / Frame 0) lifted into metric 3D surfels.",
                ),
                io.Int.Input(
                    "length",
                    default=d["length"],
                    min=5,
                    max=4097,
                    tooltip="Frame count at 24 fps (wire from `MiniMaxH3Resolution` `length`; 141 or 192 recommended).",
                ),
                io.Combo.Input(
                    "preset",
                    options=list(CAMERA_PRESETS),
                    default=d["preset"],
                    tooltip=(
                        "Built-in 3D camera trajectory preset (`orbit_right`, `orbit_left`, "
                        "`dolly_in`, `crane_up`, `truck_right`, `truck_left`) or `custom_keyframes` "
                        "parsed verbatim from `keyframes`. Built-in presets auto-scale cleanly to "
                        "scene depth ratio so wide interiors move boldly without blowing out deep portraits."
                    ),
                ),
                io.Float.Input(
                    "strength",
                    default=d["strength"],
                    min=0.1,
                    max=2.0,
                    step=0.05,
                    optional=True,
                    tooltip="Amplitude multiplier on built-in camera presets (`1.0` default; ignored in `custom_keyframes`).",
                ),
                io.String.Input(
                    "keyframes",
                    multiline=True,
                    default=d["keyframes"],
                    optional=True,
                    tooltip=(
                        "Used only when `preset=custom_keyframes`. Lines of "
                        "`<frame_or_s>: yaw=<deg>, pitch=<deg>, dolly=<frac>, truck=<frac>, rise=<frac>`."
                    ),
                ),
                io.Combo.Input(
                    "fov_mode",
                    options=list(FOV_MODES),
                    default=d["fov_mode"],
                    optional=True,
                    tooltip=(
                        "Horizontal FoV passed to HyDen MoGe-2: `cinema_50` (50 deg default, avoids "
                        "fisheye collapse on portraits/interiors), `auto_moge` (model-estimated), "
                        "or `custom` (uses `fov_x_deg`)."
                    ),
                ),
                io.Float.Input(
                    "fov_x_deg",
                    default=d["fov_x_deg"],
                    min=20.0,
                    max=110.0,
                    step=1.0,
                    optional=True,
                    tooltip="Horizontal FoV in degrees when `fov_mode=custom` (default 50.0).",
                ),
                io.Combo.Input(
                    "void_fill",
                    options=list(VOID_FILL_MODES),
                    default=d["void_fill"],
                    optional=True,
                    tooltip=(
                        "How disocclusion voids behind foreground silhouettes are filled: "
                        "`blur_inpaint` (Telea + soft Gaussian feather, default) or `grey` (flat mid-grey debug)."
                    ),
                ),
                io.Int.Input(
                    "canvas_width",
                    default=d["canvas_width"],
                    min=128,
                    max=1024,
                    step=32,
                    optional=True,
                    tooltip="Width of the proxy `<Video N>` canvas (`448` default = exact 7:4 aspect, never upscaled).",
                ),
                io.Int.Input(
                    "canvas_height",
                    default=d["canvas_height"],
                    min=128,
                    max=1024,
                    step=32,
                    optional=True,
                    tooltip="Height of the proxy `<Video N>` canvas (`256` default).",
                ),
                io.Audio.Input(
                    "audio",
                    optional=True,
                    tooltip="Optional WAV/audio track to accelerate camera progress along musical beat energy (`beat_speed_gain`).",
                ),
                io.Float.Input(
                    "beat_speed_gain",
                    default=d["beat_speed_gain"],
                    min=0.0,
                    max=2.0,
                    step=0.05,
                    optional=True,
                    tooltip=(
                        "Continuous beat-flux speed modulation when `audio` is wired (`0.0` = uniform cosine ease; "
                        "`0.5-1.2` = camera pushes accelerate smoothly on musical hits while landing cleanly on the end pose)."
                    ),
                ),
                H3References.Input("references", optional=True, tooltip=REFERENCES_CHAIN_TOOLTIP),
                io.Boolean.Input(
                    "use_vae",
                    default=d["use_vae"],
                    optional=True,
                    tooltip=(
                        "On (default): encode into 24 fps Video VAE `ref_img` tokens (pair with "
                        "`MiniMaxH3ReleaseReferences(video_end_percent=0.33)`). Off: 2 fps Qwen3-VL only."
                    ),
                ),
                io.Combo.Input(
                    "render_mode",
                    options=list(RENDER_MODES),
                    default=d["render_mode"],
                    optional=True,
                    tooltip=(
                        "Proxy surface shading mode (`rgb` textured surfels, `clay` half-Lambert "
                        "smoothed geometry without disocclusion smear, or `inv_depth` globally "
                        "locked inverse depth)."
                    ),
                ),
            ],
            outputs=[
                H3References.Output(display_name="references"),
                io.Image.Output(display_name="preview_frames"),
                io.String.Output(display_name="report"),
                io.Image.Output(display_name="splat_hud"),
            ],
        )

    @classmethod
    def execute(
        cls,
        image,
        length: int = _rules.CAMERA_TRAJECTORY_DEFAULTS["length"],
        preset: str = _rules.CAMERA_TRAJECTORY_DEFAULTS["preset"],
        strength: float = _rules.CAMERA_TRAJECTORY_DEFAULTS["strength"],
        keyframes: str = _rules.CAMERA_TRAJECTORY_DEFAULTS["keyframes"],
        fov_mode: str = _rules.CAMERA_TRAJECTORY_DEFAULTS["fov_mode"],
        fov_x_deg: float = _rules.CAMERA_TRAJECTORY_DEFAULTS["fov_x_deg"],
        void_fill: str = _rules.CAMERA_TRAJECTORY_DEFAULTS["void_fill"],
        canvas_width: int = _rules.CAMERA_TRAJECTORY_DEFAULTS["canvas_width"],
        canvas_height: int = _rules.CAMERA_TRAJECTORY_DEFAULTS["canvas_height"],
        audio=None,
        beat_speed_gain: float = _rules.CAMERA_TRAJECTORY_DEFAULTS["beat_speed_gain"],
        references=None,
        use_vae: bool = _rules.CAMERA_TRAJECTORY_DEFAULTS["use_vae"],
        render_mode: str = _rules.CAMERA_TRAJECTORY_DEFAULTS["render_mode"],
    ) -> io.NodeOutput:
        _image_shape(image, "image")
        frames, stats, splat_hud, preview_sheet = render_camera_trajectory_with_diagnostics(
            image,
            length=int(length),
            preset=str(preset),
            strength=float(strength),
            keyframes=str(keyframes),
            fov_mode=str(fov_mode),
            fov_x_deg=float(fov_x_deg),
            void_fill=str(void_fill),
            canvas_width=int(canvas_width),
            canvas_height=int(canvas_height),
            audio=audio,
            beat_speed_gain=float(beat_speed_gain),
            render_mode=str(render_mode),
            build_diagnostics=True,
        )
        records = _reference_tuple(references) + (
            RuntimeVideoReference(
                frames=frames,
                loaded_fps=VIDEO_FPS,
                soundtrack=None,
                use_vae=bool(use_vae),
                allow_upscale=False,
            ),
        )
        cw, ch = stats["canvas"]
        ep = stats["resolved_end_pose"]
        detail = (
            f"camera trajectory ({preset}"
            + (f", mode={render_mode}" if str(render_mode) != "rgb" else "")
            + f"), {cw}x{ch}, {stats['frames']} frames "
            f"(fov={stats['fov_deg'][0]:.0f}d, pivot={stats['pivot_z_m']:.2f}m, "
            f"ratio={stats['depth_ratio']:.2f}x, boost={stats['depth_boost']:.2f}x, "
            f"end=[y={ep['yaw']:+.1f}d, d={ep['dolly']*100:.0f}%, r={ep['rise']*100:.0f}%], "
            f"surfels={stats['num_surfels']:,}, max_void={stats['void_frac_max']*100:.1f}%"
            + (", text encoder only (use_vae off)" if not use_vae else "")
            + ")"
        )
        text_ui = ui.PreviewText(_appended_preview(records, 1, detail)).as_dict()
        shown = (
            {**ui.PreviewImage(preview_sheet, cls=cls).as_dict(), **text_ui}
            if preview_sheet is not None
            else text_ui
        )
        return io.NodeOutput(
            records,
            frames,
            json.dumps(stats, indent=2),
            splat_hud if splat_hud is not None else frames,
            ui=shown,
        )

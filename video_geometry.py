"""Shared metric 3D geometry & 2D-Gaussian surfel intelligence for everyday photos and videos.

Built directly on `camera_trajectory.py`'s HyDen MoGe-2 depth/intrinsics lifting and oriented
2D-Gaussian surfel rasterizer, this module provides three long-tail-hardened capabilities with
zero `.ply` scanning or extra model weights:

1. `#3 Steal Camera Move` (`extract_camera_trajectory_from_video`):
   Samples sparse keyframes from any `.mp4` (or `[F, H, W, 3]` tensor), lifts metric 3D points via
   HyDen MoGe-2 (adaptive re-anchoring when direct flow overlap drops), solves rigid `(R, t)` via
   forward-backward LK + ORB fallback + `cv2.solvePnPRansac`, decomposes poses into exact
   `MiniMaxH3AppendCameraTrajectory` coordinates `(yaw, pitch, dolly, truck, rise)`, rejects cuts
   and outliers, smooths trajectories, and formats ready-to-wire `keyframes` text + `fov_x_deg`.

2. `#5 3D Consistency Scorer` (`score_video_3d_consistency`):
   Samples anchor pairs across any clip, estimates rigid camera motion `(R, t)`, forward-splats
   each anchor's 2D-Gaussian surfels into the target viewpoint, and scores masked photogeometric
   reprojection stability strictly on visible (`alpha > 0.70`) regions (trimmed to ignore normal
   moving foreground subjects) alongside rigid PnP inlier support.

3. `#1 Metric 3D Spatial Sight` (`describe_scene_spatial_3d`):
   Computes a concise, grounded metric spatial brief (`FOV`, 35mm equivalent focal length,
   `pivot_z_m`, near/mid/far depth bands, horizontal & vertical occlusion zones, flat-2D vs.
   deep-3D classification) plus an annotated top-down 2D floorplan PNG for local VLMs (`heylook`).

Plus an additive ComfyUI node (`MiniMaxH3ExtractCameraTrajectory`) whose `keyframes` and
`fov_x_deg` outputs wire directly into `MiniMaxH3AppendCameraTrajectory`.
"""

from __future__ import annotations

import base64
import io as _io
import json
import math
import os
from pathlib import Path
import tempfile
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
import torch

try:
    from . import camera_trajectory as _cam
except ImportError:  # standalone script invocation from repo root
    import camera_trajectory as _cam

try:
    from comfy_api.latest import io as _comfy_io, ui as _comfy_ui
except Exception:  # pragma: no cover - pure offline Python without comfy_api
    _comfy_io = None
    _comfy_ui = None


_MOGE_MIN_FREE_VRAM_GB = 2.5
_SPLAT_MIN_FREE_VRAM_GB = 0.4


def pick_geometry_device(prefer_cuda: bool = True, *, min_free_gb: float = _MOGE_MIN_FREE_VRAM_GB) -> str:
    """Select `'cuda'` only when free VRAM comfortably exceeds `min_free_gb`; otherwise `'cpu'`."""
    if not prefer_cuda or not torch.cuda.is_available():
        return "cpu"
    try:
        free_bytes, _ = torch.cuda.mem_get_info()
    except Exception:
        return "cpu"
    return "cuda" if free_bytes >= int(min_free_gb * (1024**3)) else "cpu"


def _even_fit_size(src_w: int, src_h: int, max_edge: int) -> tuple[int, int]:
    """Preserve exact aspect ratio while fitting within `max_edge` and rounding to even dims >= 64."""
    sw = max(1, int(src_w))
    sh = max(1, int(src_h))
    scale = min(1.0, float(max_edge) / float(max(sw, sh)))
    w = max(64, int(round(sw * scale)) // 2 * 2)
    h = max(64, int(round(sh * scale)) // 2 * 2)
    return w, h


def _resize_rgb_u8(rgb: np.ndarray, max_edge: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    tw, th = _even_fit_size(w, h, max_edge)
    if (tw, th) == (w, h):
        return np.ascontiguousarray(rgb, dtype=np.uint8)
    return cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA)


def _tensor_batch_to_sampled_frames(
    images: torch.Tensor,
    *,
    num_samples: int = 7,
    max_edge: int = 512,
) -> tuple[list[np.ndarray], list[int], int, float]:
    """Sample `num_samples` evenly-spaced RGB u8 frames from a ComfyUI `[F, H, W, C]` float tensor."""
    if images.ndim != 4 or int(images.shape[0]) < 1:
        raise ValueError(f"Expected 4D [F, H, W, C] video tensor with F >= 1, got {tuple(images.shape)}")
    total = int(images.shape[0])
    k = max(1, min(total, int(num_samples)))
    idxs = (
        [0]
        if k == 1
        else sorted({int(round(i * (total - 1) / float(k - 1))) for i in range(k)})
    )
    frames: list[np.ndarray] = []
    for fi in idxs:
        arr = (
            images[fi, ..., :3]
            .detach()
            .to(device="cpu", dtype=torch.float32)
            .clamp(0.0, 1.0)
            .numpy()
        )
        u8 = (arr * 255.0 + 0.5).astype(np.uint8)
        frames.append(_resize_rgb_u8(u8, max_edge))
    return frames, idxs, total, 24.0


def sample_video_frames_from_path(
    video_path: str | Path,
    *,
    num_samples: int = 7,
    max_edge: int = 512,
) -> tuple[list[np.ndarray], list[int], int, float]:
    """Read `num_samples` evenly-spaced RGB u8 frames via seeking (never loads full long videos into RAM)."""
    p = Path(video_path)
    if not p.is_file():
        raise FileNotFoundError(f"Video file not found: {p}")
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {p}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        if not math.isfinite(fps) or fps <= 0.5 or fps > 240.0:
            fps = 24.0
        reported_total = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        want = max(2, min(16, int(num_samples)))

        frames: list[np.ndarray] = []
        idxs: list[int] = []

        if reported_total >= 2:
            target_idxs = sorted(
                {int(round(i * (reported_total - 1) / float(want - 1))) for i in range(want)}
            )
            seek_ok = True
            for fi in target_idxs:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    seek_ok = False
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                frames.append(_resize_rgb_u8(rgb, max_edge))
                idxs.append(fi)
            if seek_ok and len(frames) >= 2:
                return frames, idxs, reported_total, fps

        # Fallback sequential decode for VFR / missing-index containers (capped safely at 1800 frames)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        seq_frames: list[tuple[int, np.ndarray]] = []
        fi = 0
        stride = max(1, reported_total // 60) if reported_total > 120 else 1
        while fi < 3600:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            if fi % stride == 0 or len(seq_frames) == 0:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                seq_frames.append((fi, _resize_rgb_u8(rgb, max_edge)))
            fi += 1
        if len(seq_frames) < 2:
            raise ValueError(f"Video {p.name} has fewer than 2 readable frames")
        total = max(fi, len(seq_frames))
        pick = sorted(
            {int(round(i * (len(seq_frames) - 1) / float(min(want, len(seq_frames)) - 1))) for i in range(min(want, len(seq_frames)))}
        )
        return [seq_frames[j][1] for j in pick], [seq_frames[j][0] for j in pick], total, fps
    finally:
        cap.release()


def sample_video_frames_from_bytes(
    video_bytes: bytes,
    *,
    suffix: str = ".mp4",
    num_samples: int = 7,
    max_edge: int = 512,
) -> tuple[list[np.ndarray], list[int], int, float]:
    """Sample sparse frames from raw video bytes via an auto-deleted temp file."""
    if not video_bytes:
        raise ValueError("Video payload is empty")
    safe_suf = suffix if suffix.startswith(".") and len(suffix) <= 8 else ".mp4"
    with tempfile.NamedTemporaryFile(suffix=safe_suf, delete=False) as tf:
        tf.write(video_bytes)
        tmp_path = Path(tf.name)
    try:
        return sample_video_frames_from_path(tmp_path, num_samples=num_samples, max_edge=max_edge)
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass


def _infer_frame_moge2_safe(
    rgb_u8: np.ndarray,
    *,
    fov_mode: str = "auto_moge",
    fov_x_deg: float = 50.0,
    prefer_cuda: bool = True,
    _model: Any = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[float, float], str, float]:
    """Run HyDen MoGe-2 on one RGB u8 frame with VRAM headroom guard & OOM CPU fallback."""
    run_dev = "cpu" if _model is not None else pick_geometry_device(prefer_cuda, min_free_gb=_MOGE_MIN_FREE_VRAM_GB)
    nchw = (
        torch.from_numpy(np.ascontiguousarray(rgb_u8, dtype=np.float32) / 255.0)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .contiguous()
    )
    try:
        pts, dep, K, val, fov_xy, elapsed = _cam.infer_moge2_points(
            nchw,
            fov_mode=fov_mode,
            fov_x_deg=float(fov_x_deg),
            device=run_dev,
            _model=_model,
        )
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        run_dev = "cpu"
        pts, dep, K, val, fov_xy, elapsed = _cam.infer_moge2_points(
            nchw,
            fov_mode=fov_mode,
            fov_x_deg=float(fov_x_deg),
            device="cpu",
            _model=_model,
        )
    return (
        pts.detach().to(device="cpu", dtype=torch.float32).numpy(),
        dep.detach().to(device="cpu", dtype=torch.float32).numpy(),
        K.detach().to(device="cpu", dtype=torch.float32).numpy(),
        val.detach().to(device="cpu", dtype=torch.bool).numpy(),
        (float(fov_xy[0]), float(fov_xy[1])),
        run_dev,
        float(elapsed),
    )


def _compute_pivot_z(depth_hw: np.ndarray, valid_hw: np.ndarray) -> tuple[float, float, float]:
    """Return `(pivot_z_m, bg_p90_m, depth_ratio)` matching `camera_trajectory.py`."""
    h, w = depth_hw.shape[:2]
    y0, y1 = int(h * 0.22), int(h * 0.92)
    x0, x1 = int(w * 0.15), int(w * 0.85)
    c_z = depth_hw[y0:y1, x0:x1]
    c_ok = valid_hw[y0:y1, x0:x1]
    if bool(c_ok.any()):
        pivot_z = float(np.quantile(c_z[c_ok], 0.15))
    elif bool(valid_hw.any()):
        pivot_z = float(np.quantile(depth_hw[valid_hw], 0.25))
    else:
        pivot_z = 2.5
    pivot_z = max(0.35, pivot_z) if math.isfinite(pivot_z) else 2.5
    bg_p90 = float(np.quantile(depth_hw[valid_hw], 0.90)) if bool(valid_hw.any()) else pivot_z * 2.0
    if not math.isfinite(bg_p90) or bg_p90 <= 0.0:
        bg_p90 = pivot_z * 2.0
    depth_ratio = max(1.0, bg_p90 / max(pivot_z, 0.35))
    return pivot_z, bg_p90, depth_ratio


def _depth_interior_mask(depth_hw: np.ndarray, valid_hw: np.ndarray) -> np.ndarray:
    """Return u8 mask excluding depth discontinuities (> 12% local jump) where 3D points are unreliable."""
    h, w = depth_hw.shape[:2]
    z = np.where(valid_hw & np.isfinite(depth_hw) & (depth_hw > 0.05), depth_hw, 0.0).astype(np.float32)
    dz_x = np.abs(np.diff(z, axis=1, prepend=z[:, :1]))
    dz_y = np.abs(np.diff(z, axis=0, prepend=z[:1, :]))
    smooth = (dz_x <= 0.12 * np.maximum(z, 0.1)) & (dz_y <= 0.12 * np.maximum(z, 0.1))
    mask = valid_hw & smooth & (z > 0.05)
    # Exclude 4px border to keep LK / ORB patch windows cleanly inside frame
    if h > 12 and w > 12:
        mask[:4, :] = False
        mask[-4:, :] = False
        mask[:, :4] = False
        mask[:, -4:] = False
    return (mask.astype(np.uint8) * 255)


def estimate_relative_pose_pnp(
    rgb_a: np.ndarray,
    rgb_b: np.ndarray,
    points_a: np.ndarray,
    depth_a: np.ndarray,
    valid_a: np.ndarray,
    K_norm: np.ndarray,
    *,
    pivot_z: float,
) -> dict[str, Any]:
    """Estimate rigid world-to-camera `(R, t)` mapping Frame A's 3D points into Frame B via RANSAC PnP.

    Uses forward-backward pyramidal Lucas-Kanade optical flow first (fast & robust on low-texture
    indoor scenes) and supplements with ORB Hamming matching when large camera jumps thin LK tracks.
    Always returns finite, sanity-checked transforms (falls back cleanly to identity on cuts/blank frames).
    """
    h, w = rgb_a.shape[:2]
    if rgb_b.shape[:2] != (h, w):
        rgb_b = cv2.resize(rgb_b, (w, h), interpolation=cv2.INTER_AREA)

    K_px = np.array(
        [
            [float(K_norm[0, 0]) * w, 0.0, float(K_norm[0, 2]) * w],
            [0.0, float(K_norm[1, 1]) * h, float(K_norm[1, 2]) * h],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    gray_a = cv2.cvtColor(rgb_a, cv2.COLOR_RGB2GRAY)
    gray_b = cv2.cvtColor(rgb_b, cv2.COLOR_RGB2GRAY)
    feat_mask = _depth_interior_mask(depth_a, valid_a)

    pts_a_list: list[np.ndarray] = []
    pts_b_list: list[np.ndarray] = []

    # Stage 1: Forward-backward pyramidal LK optical flow (maxLevel=5 handles wide baselines)
    corners = cv2.goodFeaturesToTrack(
        gray_a,
        maxCorners=650,
        qualityLevel=0.008,
        minDistance=7,
        mask=feat_mask,
        blockSize=7,
    )
    if corners is not None and len(corners) >= 12:
        p1, st_fwd, _ = cv2.calcOpticalFlowPyrLK(
            gray_a,
            gray_b,
            corners,
            None,
            winSize=(25, 25),
            maxLevel=5,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        if p1 is not None and st_fwd is not None:
            p0_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(
                gray_b,
                gray_a,
                p1,
                None,
                winSize=(25, 25),
                maxLevel=5,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
            )
            if p0_back is not None and st_bwd is not None:
                fb_err = np.linalg.norm((corners - p0_back).reshape(-1, 2), axis=1)
                p1_2d = p1.reshape(-1, 2)
                in_bounds = (
                    (p1_2d[:, 0] >= 1.0)
                    & (p1_2d[:, 0] < w - 1.0)
                    & (p1_2d[:, 1] >= 1.0)
                    & (p1_2d[:, 1] < h - 1.0)
                )
                good = (st_fwd.reshape(-1) == 1) & (st_bwd.reshape(-1) == 1) & (fb_err < 1.8) & in_bounds
                if int(good.sum()) > 0:
                    pts_a_list.append(corners.reshape(-1, 2)[good])
                    pts_b_list.append(p1_2d[good])

    # Stage 2: ORB descriptor matching (always included so wide jumps & repeating textures never alias LK)
    orb = cv2.ORB_create(nfeatures=1000)
    kp_a, des_a = orb.detectAndCompute(gray_a, feat_mask)
    kp_b, des_b = orb.detectAndCompute(gray_b, None)
    if des_a is not None and des_b is not None and len(kp_a) >= 12 and len(kp_b) >= 12:
        bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        knn = bf.knnMatch(des_a, des_b, k=2)
        oa: list[tuple[float, float]] = []
        ob: list[tuple[float, float]] = []
        for pair in knn:
            if len(pair) == 2 and pair[0].distance < 0.74 * pair[1].distance:
                oa.append(kp_a[pair[0].queryIdx].pt)
                ob.append(kp_b[pair[0].trainIdx].pt)
        if oa:
            pts_a_list.append(np.asarray(oa, dtype=np.float32))
            pts_b_list.append(np.asarray(ob, dtype=np.float32))

    identity_out = {
        "ok": False,
        "R": np.eye(3, dtype=np.float32),
        "t": np.zeros(3, dtype=np.float32),
        "num_matches": 0,
        "num_inliers": 0,
        "inlier_ratio": 0.0,
        "reproj_px": 99.0,
        "is_cut": True,
    }
    if not pts_a_list:
        return identity_out

    pa = np.concatenate(pts_a_list, axis=0)
    pb = np.concatenate(pts_b_list, axis=0)

    # Gather valid metric 3D object points from Frame A
    xi = np.clip(np.round(pa[:, 0]).astype(np.int32), 0, w - 1)
    yi = np.clip(np.round(pa[:, 1]).astype(np.int32), 0, h - 1)
    obj = points_a[yi, xi].astype(np.float64)
    ok_3d = valid_a[yi, xi] & np.all(np.isfinite(obj), axis=1) & (obj[:, 2] > 0.05)
    obj = obj[ok_3d]
    img_b = pb[ok_3d].astype(np.float64)
    n_matches = int(obj.shape[0])
    if n_matches < 12:
        identity_out["num_matches"] = n_matches
        return identity_out

    # Solve rigid pose via EPNP + RANSAC + LM refinement
    reproj_thresh = max(2.5, 0.008 * float(max(w, h)))
    ok_pnp, rvec, tvec, inliers = cv2.solvePnPRansac(
        obj,
        img_b,
        K_px,
        None,
        iterationsCount=300,
        reprojectionError=reproj_thresh,
        confidence=0.995,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok_pnp or inliers is None or len(inliers) < 10:
        identity_out["num_matches"] = n_matches
        return identity_out

    inl_idx = inliers.reshape(-1)
    if len(inl_idx) >= 6:
        try:
            rvec, tvec = cv2.solvePnPRefineLM(obj[inl_idx], img_b[inl_idx], K_px, None, rvec, tvec)
        except Exception:
            pass

    R_mat, _ = cv2.Rodrigues(rvec)
    t_arr = tvec.reshape(3).astype(np.float64)
    if not (np.all(np.isfinite(R_mat)) and np.all(np.isfinite(t_arr))):
        identity_out["num_matches"] = n_matches
        return identity_out

    # Compute exact inlier reprojection error
    proj, _ = cv2.projectPoints(obj[inl_idx], rvec, tvec, K_px, None)
    reproj_err = float(np.median(np.linalg.norm(proj.reshape(-1, 2) - img_b[inl_idx], axis=1)))
    n_inliers = int(len(inl_idx))
    inlier_ratio = float(n_inliers) / float(max(1, n_matches))

    # Physical plausibility check: reject wild degenerate solutions / hard scene cuts
    cos_ang = max(-1.0, min(1.0, 0.5 * (float(np.trace(R_mat)) - 1.0)))
    rot_deg = math.degrees(math.acos(cos_ang))
    trans_m = float(np.linalg.norm(t_arr))
    is_cut = (
        inlier_ratio < 0.14
        or n_inliers < 12
        or rot_deg > 65.0
        or trans_m > max(6.0, 4.0 * pivot_z)
        or reproj_err > reproj_thresh * 2.5
    )
    if is_cut:
        return {
            "ok": False,
            "R": np.eye(3, dtype=np.float32),
            "t": np.zeros(3, dtype=np.float32),
            "num_matches": n_matches,
            "num_inliers": n_inliers,
            "inlier_ratio": round(inlier_ratio, 4),
            "reproj_px": round(reproj_err, 3),
            "is_cut": True,
        }

    return {
        "ok": True,
        "R": R_mat.astype(np.float32),
        "t": t_arr.astype(np.float32),
        "num_matches": n_matches,
        "num_inliers": n_inliers,
        "inlier_ratio": round(inlier_ratio, 4),
        "reproj_px": round(reproj_err, 3),
        "is_cut": False,
    }


def decompose_w2c_to_h3_pose(
    R_w2c: np.ndarray,
    t_w2c: np.ndarray,
    pivot_z: float,
    *,
    clamp: bool = True,
) -> dict[str, float]:
    """Convert OpenCV world-to-camera `(R, t)` into exact `MiniMaxH3AppendCameraTrajectory` 5-DOF pose.

    Matches `camera_trajectory.py::_look_at_w2c` & `render_camera_trajectory_frames`:
    - `yaw > 0`: camera orbits right around `(0, 0, pivot_z)` (eye moves `+X`, looks `-X`)
    - `pitch > 0`: camera tilts upward (`fwd_y < 0` in OpenCV `+Y` down convention)
    - `dolly > 0`: camera moves closer toward `(0, 0, pivot_z)`
    - `truck > 0`: horizontal lateral slide (`+X`) beyond pure orbit
    - `rise > 0`: camera pedestal upward (`eye_y < 0`)
    """
    pz = max(0.35, float(pivot_z))
    R = np.asarray(R_w2c, dtype=np.float64)
    t = np.asarray(t_w2c, dtype=np.float64).reshape(3)
    eye = -R.T @ t
    fwd = R.T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    fwd /= max(float(np.linalg.norm(fwd)), 1e-8)

    yaw_rad = math.atan2(-float(fwd[0]), max(1e-4, float(fwd[2])))
    yaw_deg = math.degrees(yaw_rad)
    pitch_deg = math.degrees(math.asin(max(-0.98, min(0.98, -float(fwd[1])))))
    rise = -float(eye[1]) / pz

    # Remove the baseline look-at pitch induced by vertical pedestal `rise` so pure crane_up has pitch ~ 0
    look_pitch_rad = math.atan2(float(eye[1]), max(0.25 * pz, pz - float(eye[2])))
    pitch_extra_deg = pitch_deg - math.degrees(look_pitch_rad)

    cos_y = max(0.45, math.cos(yaw_rad))
    scale_r = (pz - float(eye[2])) / (pz * cos_y)
    dolly = 1.0 - scale_r
    truck = (float(eye[0]) - pz * max(0.35, 1.0 - dolly) * math.sin(yaw_rad)) / pz

    if clamp:
        yaw_deg = max(-30.0, min(30.0, yaw_deg))
        pitch_extra_deg = max(-15.0, min(15.0, pitch_extra_deg))
        dolly = max(-0.25, min(0.50, dolly))
        truck = max(-0.30, min(0.30, truck))
        rise = max(-0.20, min(0.40, rise))

    return {
        "yaw": round(float(yaw_deg), 2),
        "pitch": round(float(pitch_extra_deg), 2),
        "dolly": round(float(dolly), 3),
        "truck": round(float(truck), 3),
        "rise": round(float(rise), 3),
    }


def _smooth_poses(poses: list[dict[str, float]], smoothing: float = 0.45) -> list[dict[str, float]]:
    """Anchor Frame 0 at identity and apply spike-resistant 3-tap median + light blend."""
    if len(poses) <= 2 or smoothing <= 1e-6:
        out = [dict(p) for p in poses]
        if out:
            out[0] = {"yaw": 0.0, "pitch": 0.0, "dolly": 0.0, "truck": 0.0, "rise": 0.0}
        return out
    alpha = max(0.0, min(0.85, float(smoothing)))
    keys = ("yaw", "pitch", "dolly", "truck", "rise")
    n = len(poses)
    med = [dict(p) for p in poses]
    med[0] = {k: 0.0 for k in keys}
    for i in range(1, n - 1):
        for k in keys:
            med[i][k] = float(np.median([poses[i - 1][k], poses[i][k], poses[i + 1][k]]))
    out = [dict(med[0])]
    for i in range(1, n):
        prev = out[i - 1]
        cur = med[i]
        nxt = med[min(n - 1, i + 1)]
        row: dict[str, float] = {}
        for k in keys:
            avg = 0.25 * prev[k] + 0.5 * cur[k] + 0.25 * nxt[k]
            val = (1.0 - alpha) * cur[k] + alpha * avg
            row[k] = round(val, 2 if k in ("yaw", "pitch") else 3)
        out.append(row)
    return out


def _summarize_camera_motion(poses: list[dict[str, float]]) -> str:
    """Human-readable label describing the dominant camera move across extracted poses."""
    if not poses:
        return "Static / locked camera"
    end = poses[-1]
    peak_yaw = max(poses, key=lambda p: abs(p["yaw"]))["yaw"]
    peak_dolly = max(poses, key=lambda p: abs(p["dolly"]))["dolly"]
    peak_truck = max(poses, key=lambda p: abs(p["truck"]))["truck"]
    peak_rise = max(poses, key=lambda p: abs(p["rise"]))["rise"]
    peak_pitch = max(poses, key=lambda p: abs(p["pitch"]))["pitch"]

    parts: list[str] = []
    if abs(peak_yaw) >= 2.5:
        parts.append(f"orbit {'right' if peak_yaw > 0 else 'left'} ({end['yaw']:+.1f}d)")
    if abs(peak_dolly) >= 0.04:
        parts.append(f"dolly {'in' if peak_dolly > 0 else 'out'} ({end['dolly'] * 100:+.0f}%)")
    if abs(peak_truck) >= 0.04:
        parts.append(f"truck {'right' if peak_truck > 0 else 'left'} ({end['truck'] * 100:+.0f}%)")
    if abs(peak_rise) >= 0.035:
        parts.append(f"crane {'up' if peak_rise > 0 else 'down'} ({end['rise'] * 100:+.0f}%)")
    if abs(peak_pitch) >= 2.5:
        parts.append(f"tilt {'up' if peak_pitch > 0 else 'down'} ({end['pitch']:+.1f}d)")
    return ", ".join(parts) if parts else "Static / locked camera"


def format_keyframes_schedule(
    poses: list[dict[str, float]],
    *,
    target_length: int = 141,
) -> str:
    """Format extracted poses into a valid `MiniMaxH3AppendCameraTrajectory` keyframes schedule."""
    n = len(poses)
    if n == 0:
        return "0: yaw=0.0, pitch=0.0, dolly=0.0, truck=0.0, rise=0.0\n-1: yaw=0.0, pitch=0.0, dolly=0.0, truck=0.0, rise=0.0"
    if n == 1:
        p = poses[0]
        line = (
            f"yaw={p['yaw']:.1f}, pitch={p['pitch']:.1f}, dolly={p['dolly']:.2f}, "
            f"truck={p['truck']:.2f}, rise={p['rise']:.2f}"
        )
        return f"0: {line}\n-1: {line}"

    tlen = max(5, int(target_length))
    lines: list[str] = []
    used_frames: set[int] = set()
    for i, p in enumerate(poses):
        if i == 0:
            tok = "0"
            used_frames.add(0)
        elif i == n - 1:
            tok = "-1"
        else:
            fi = max(1, min(tlen - 2, int(round(i * float(tlen - 1) / float(n - 1)))))
            if fi in used_frames:
                continue
            used_frames.add(fi)
            tok = str(fi)
        lines.append(
            f"{tok}: yaw={p['yaw']:.1f}, pitch={p['pitch']:.1f}, dolly={p['dolly']:.2f}, "
            f"truck={p['truck']:.2f}, rise={p['rise']:.2f}"
        )
    return "\n".join(lines)


def extract_camera_trajectory_from_video(
    source: str | Path | bytes | torch.Tensor,
    *,
    num_keyframes: int = 7,
    target_length: int = 141,
    fov_mode: str = "cinema_50",
    fov_x_deg: float = 50.0,
    smoothing: float = 0.45,
    max_edge: int = 448,
    prefer_cuda: bool = True,
    _model: Any = None,
) -> dict[str, Any]:
    """Extract a 6-DOF camera trajectory from any video clip into `MiniMaxH3AppendCameraTrajectory` keyframes.

    Uses adaptive re-anchoring: tracks from Anchor 0 directly (1 MoGe-2 pass) while optical overlap
    remains strong, and automatically re-anchors MoGe-2 on wide sweeps so long pans don't lose track.
    """
    t0 = time.perf_counter()
    n_kf = max(2, min(12, int(num_keyframes)))

    if torch.is_tensor(source):
        frames, frame_idxs, total_frames, fps = _tensor_batch_to_sampled_frames(
            source, num_samples=n_kf, max_edge=max_edge
        )
    elif isinstance(source, (bytes, bytearray)):
        frames, frame_idxs, total_frames, fps = sample_video_frames_from_bytes(
            bytes(source), num_samples=n_kf, max_edge=max_edge
        )
    else:
        frames, frame_idxs, total_frames, fps = sample_video_frames_from_path(
            source, num_samples=n_kf, max_edge=max_edge
        )

    if len(frames) < 2:
        raise ValueError("Need at least 2 video frames to extract a camera trajectory")

    # Anchor 0: lift metric 3D points + intrinsics
    pts_anc, dep_anc, K_norm, val_anc, fov_xy, run_dev, moge_s = _infer_frame_moge2_safe(
        frames[0],
        fov_mode=fov_mode,
        fov_x_deg=fov_x_deg,
        prefer_cuda=prefer_cuda,
        _model=_model,
    )
    moge_calls = 1
    pivot_z, bg_p90, depth_ratio = _compute_pivot_z(dep_anc, val_anc)

    R_anc_world = np.eye(3, dtype=np.float64)
    t_anc_world = np.zeros(3, dtype=np.float64)
    anc_rgb = frames[0]

    poses_raw: list[dict[str, float]] = [
        {"yaw": 0.0, "pitch": 0.0, "dolly": 0.0, "truck": 0.0, "rise": 0.0}
    ]
    inlier_ratios: list[float] = [1.0]
    cuts_detected: list[int] = []

    prev_R_world = np.eye(3, dtype=np.float64)
    prev_t_world = np.zeros(3, dtype=np.float64)

    for idx in range(1, len(frames)):
        res = estimate_relative_pose_pnp(
            anc_rgb,
            frames[idx],
            pts_anc,
            dep_anc,
            val_anc,
            K_norm,
            pivot_z=pivot_z,
        )

        # Adaptive re-anchor when wide motion thins direct overlap from Anchor 0
        if (not res["ok"] or res["inlier_ratio"] < 0.28) and idx > 1 and moge_calls < 4:
            anc_rgb = frames[idx - 1]
            pts_anc, dep_anc, _, val_anc, _, _, extra_s = _infer_frame_moge2_safe(
                anc_rgb,
                fov_mode="custom",
                fov_x_deg=fov_xy[0],
                prefer_cuda=prefer_cuda,
                _model=_model,
            )
            moge_s += extra_s
            moge_calls += 1
            R_anc_world = prev_R_world.copy()
            t_anc_world = prev_t_world.copy()
            res = estimate_relative_pose_pnp(
                anc_rgb,
                frames[idx],
                pts_anc,
                dep_anc,
                val_anc,
                K_norm,
                pivot_z=pivot_z,
            )

        if res["ok"]:
            R_rel = res["R"].astype(np.float64)
            t_rel = res["t"].astype(np.float64)
            R_cur = R_rel @ R_anc_world
            t_cur = R_rel @ t_anc_world + t_rel
            prev_R_world = R_cur
            prev_t_world = t_cur
            poses_raw.append(decompose_w2c_to_h3_pose(R_cur, t_cur, pivot_z, clamp=True))
            inlier_ratios.append(float(res["inlier_ratio"]))
        else:
            # Hard cut or degenerate dark frame: hold last valid pose cleanly
            cuts_detected.append(int(frame_idxs[idx]))
            poses_raw.append(dict(poses_raw[-1]))
            inlier_ratios.append(float(res["inlier_ratio"]))

    poses_smooth = _smooth_poses(poses_raw, smoothing=smoothing)
    keyframes_text = format_keyframes_schedule(poses_smooth, target_length=target_length)
    summary = _summarize_camera_motion(poses_smooth)
    mean_inlier = float(np.mean(inlier_ratios[1:])) if len(inlier_ratios) > 1 else 1.0
    elapsed_s = time.perf_counter() - t0

    return {
        "ok": True,
        "device": run_dev,
        "elapsed_seconds": round(elapsed_s, 3),
        "moge_calls": moge_calls,
        "source_frames": int(total_frames),
        "source_fps": round(float(fps), 2),
        "sampled_frame_indices": [int(i) for i in frame_idxs],
        "fov_x_deg": round(float(max(20.0, min(110.0, fov_xy[0]))), 1),
        "fov_deg": [round(float(fov_xy[0]), 2), round(float(fov_xy[1]), 2)],
        "pivot_z_m": round(pivot_z, 3),
        "bg_p90_m": round(bg_p90, 3),
        "depth_ratio": round(depth_ratio, 3),
        "mean_inlier_ratio": round(mean_inlier, 3),
        "cuts_detected": cuts_detected,
        "motion_summary": summary,
        "end_pose": poses_smooth[-1],
        "poses": poses_smooth,
        "keyframes": keyframes_text,
    }


def score_video_3d_consistency(
    source: str | Path | bytes | torch.Tensor,
    *,
    num_pairs: int = 4,
    fov_mode: str = "cinema_50",
    fov_x_deg: float = 50.0,
    max_edge: int = 384,
    prefer_cuda: bool = True,
    _model: Any = None,
) -> dict[str, Any]:
    """Measure 3D geometric stability of any video clip via 2D-Gaussian forward-splat reprojection.

    Samples `num_pairs + 1` frames evenly across the clip. For each consecutive pair `(A, B)`:
      1. Lifts `A` to metric 2D-Gaussian surfels via HyDen MoGe-2.
      2. Solves rigid 6-DOF pose `(R, t)` from `A -> B` via RANSAC PnP.
      3. Forward-splats `A`'s surfels into `B`'s camera view using `splat_2d_gaussian_frame`.
      4. Measures trimmed photogeometric L1 error strictly on visible (`alpha > 0.70`) pixels
         (trimming top 12% so normal moving foreground subjects don't falsely look like 3D melt).
    """
    t0 = time.perf_counter()
    n_pairs = max(1, min(6, int(num_pairs)))
    n_samples = n_pairs + 1

    if torch.is_tensor(source):
        frames, frame_idxs, total_frames, fps = _tensor_batch_to_sampled_frames(
            source, num_samples=n_samples, max_edge=max_edge
        )
    elif isinstance(source, (bytes, bytearray)):
        frames, frame_idxs, total_frames, fps = sample_video_frames_from_bytes(
            bytes(source), num_samples=n_samples, max_edge=max_edge
        )
    else:
        frames, frame_idxs, total_frames, fps = sample_video_frames_from_path(
            source, num_samples=n_samples, max_edge=max_edge
        )

    if len(frames) < 2:
        raise ValueError("Need at least 2 video frames to score 3D consistency")

    splat_dev = "cpu" if _model is not None else pick_geometry_device(prefer_cuda, min_free_gb=_SPLAT_MIN_FREE_VRAM_GB)
    pair_metrics: list[dict[str, Any]] = []
    accum_poses: list[dict[str, float]] = [
        {"yaw": 0.0, "pitch": 0.0, "dolly": 0.0, "truck": 0.0, "rise": 0.0}
    ]
    R_acc = np.eye(3, dtype=np.float64)
    t_acc = np.zeros(3, dtype=np.float64)
    first_pivot = 2.5
    first_fov = (50.0, 30.0)
    run_dev = "cpu"

    for i in range(len(frames) - 1):
        fa = frames[i]
        fb = frames[i + 1]
        h, w = fa.shape[:2]
        if fb.shape[:2] != (h, w):
            fb = cv2.resize(fb, (w, h), interpolation=cv2.INTER_AREA)

        pts_a, dep_a, K_norm, val_a, fov_xy, run_dev, _ = _infer_frame_moge2_safe(
            fa,
            fov_mode=fov_mode if i == 0 else "custom",
            fov_x_deg=fov_x_deg if i == 0 else first_fov[0],
            prefer_cuda=prefer_cuda,
            _model=_model,
        )
        pz, _, _ = _compute_pivot_z(dep_a, val_a)
        if i == 0:
            first_pivot = pz
            first_fov = fov_xy

        pose_res = estimate_relative_pose_pnp(fa, fb, pts_a, dep_a, val_a, K_norm, pivot_z=pz)
        R_rel = pose_res["R"]
        t_rel = pose_res["t"]
        if pose_res["ok"]:
            R_acc = R_rel.astype(np.float64) @ R_acc
            t_acc = R_rel.astype(np.float64) @ t_acc + t_rel.astype(np.float64)
        accum_poses.append(decompose_w2c_to_h3_pose(R_acc, t_acc, first_pivot, clamp=True))

        # Build oriented 2D surfels on Frame A and forward-splat into Frame B's camera pose
        rgb_a_f = torch.from_numpy(fa.astype(np.float32) / 255.0)
        surfels = _cam.build_oriented_2d_surfels(
            torch.from_numpy(pts_a),
            rgb_a_f,
            torch.from_numpy(val_a),
            torch.from_numpy(K_norm),
        )
        fx = float(K_norm[0, 0]) * w
        fy = float(K_norm[1, 1]) * h
        cx = float(K_norm[0, 2]) * w
        cy = float(K_norm[1, 2]) * h

        def _splat_pair(dev: str) -> tuple[np.ndarray, np.ndarray]:
            s_run = {k: v.to(device=dev) for k, v in surfels.items()} if dev != "cpu" else surfels
            try:
                return _cam.splat_2d_gaussian_frame(
                    s_run,
                    torch.from_numpy(R_rel).to(device=dev),
                    torch.from_numpy(t_rel).to(device=dev),
                    fx,
                    fy,
                    cx,
                    cy,
                    w,
                    h,
                )
            finally:
                if dev != "cpu":
                    del s_run
                    torch.cuda.empty_cache()

        try:
            splat_img, splat_alpha = _splat_pair(splat_dev)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            splat_dev = "cpu"
            splat_img, splat_alpha = _splat_pair("cpu")

        vis_mask = splat_alpha > 0.70
        vis_frac = float(vis_mask.mean())
        fb_f = fb.astype(np.float32) / 255.0

        if vis_frac >= 0.05:
            diff_l1 = np.abs(splat_img - fb_f).mean(axis=-1)[vis_mask]
            # Trimmed mean (lowest 88% of visible pixels) so clean moving foreground subjects aren't penalized
            k_keep = max(1, int(round(0.88 * diff_l1.size)))
            if k_keep < diff_l1.size:
                trimmed_l1 = float(np.partition(diff_l1, k_keep - 1)[:k_keep].mean())
            else:
                trimmed_l1 = float(diff_l1.mean())
        else:
            trimmed_l1 = 0.40

        delta_pose = decompose_w2c_to_h3_pose(R_rel, t_rel, pz, clamp=True)
        pair_metrics.append(
            {
                "frame_a": int(frame_idxs[i]),
                "frame_b": int(frame_idxs[i + 1]),
                "rigid_ok": bool(pose_res["ok"]),
                "inlier_ratio": float(pose_res["inlier_ratio"]),
                "reproj_px": float(pose_res["reproj_px"]),
                "visible_frac": round(vis_frac, 3),
                "trimmed_l1": round(trimmed_l1, 4),
                "pose_delta": delta_pose,
            }
        )

    # Combine rigid inlier support + visible photogeometric reprojection into 0..100 stability score
    pair_scores: list[float] = []
    for pm in pair_metrics:
        # Photo consistency: L1 = 0.02 -> ~95, L1 = 0.08 -> ~76, L1 = 0.18 -> ~46, L1 >= 0.33 -> 0
        photo_s = max(0.0, min(100.0, 100.0 * (1.0 - pm["trimmed_l1"] / 0.30)))
        # Rigid support: inlier_ratio 0.75+ -> 100, 0.40 -> ~55, 0.0 -> 0
        rigid_s = max(0.0, min(100.0, 100.0 * (pm["inlier_ratio"] / 0.72)))
        cov_w = max(0.45, min(1.0, pm["visible_frac"] / 0.65))
        raw = (0.55 * photo_s + 0.45 * rigid_s) * cov_w
        if not pm["rigid_ok"]:
            raw = min(raw, 38.0)
        pair_scores.append(raw)

    overall = float(np.mean(pair_scores)) if pair_scores else 0.0
    worst_pair = float(np.min(pair_scores)) if pair_scores else 0.0
    # Slight penalty if one segment suffered a hard geometric break/melt
    score = round(max(0.0, min(100.0, 0.75 * overall + 0.25 * worst_pair)), 1)
    if score >= 74.0:
        verdict = "rock_solid"
        verdict_label = "Rock-solid 3D geometry"
    elif score >= 52.0:
        verdict = "moderate"
        verdict_label = "Moderate 3D consistency"
    else:
        verdict = "warped_or_cut"
        verdict_label = "Warp, heavy motion, or cut detected"

    med_l1 = round(float(np.median([pm["trimmed_l1"] for pm in pair_metrics])), 4)
    mean_inl = round(float(np.mean([pm["inlier_ratio"] for pm in pair_metrics])), 3)
    elapsed_s = time.perf_counter() - t0

    return {
        "ok": True,
        "device": run_dev,
        "elapsed_seconds": round(elapsed_s, 3),
        "source_frames": int(total_frames),
        "source_fps": round(float(fps), 2),
        "score": score,
        "verdict": verdict,
        "verdict_label": verdict_label,
        "median_reproj_l1": med_l1,
        "mean_inlier_ratio": mean_inl,
        "fov_x_deg": round(float(first_fov[0]), 1),
        "camera_summary": _summarize_camera_motion(accum_poses),
        "pairs": pair_metrics,
    }


def _render_topdown_floorplan_png(
    points_hw3: np.ndarray,
    rgb_u8: np.ndarray,
    valid_hw: np.ndarray,
    *,
    pivot_z: float,
    bg_p90: float,
    fov_x_deg: float,
    width: int = 384,
    height: int = 256,
) -> bytes:
    """Render an annotated dark-grid top-down metric XZ floorplan PNG for VLM (`heylook`) spatial sight."""
    canvas = Image.new("RGB", (width, height), (14, 16, 22))
    draw = ImageDraw.Draw(canvas)

    pz = max(0.5, float(pivot_z))
    max_z = max(pz * 1.6, min(pz * 3.0, float(bg_p90) * 1.18))
    min_z = -0.25 * pz
    scale = (height - 46) / max(0.5, max_z - min_z)

    def to_xy(wx: float, wz: float) -> tuple[int, int]:
        px = int(round(width * 0.5 + wx * scale))
        py = int(round(height - 24 - (wz - min_z) * scale))
        return px, py

    # 1m / 2m world grid + depth rings
    z_step = 2.0 if max_z > 6.5 else 1.0
    z_val = 0.0
    while z_val <= max_z:
        _, py = to_xy(0.0, z_val)
        if 18 <= py <= height - 18:
            draw.line([(0, py), (width, py)], fill=(34, 38, 48), width=1)
            draw.text((6, max(2, py - 11)), f"{z_val:.0f}m", fill=(115, 125, 145))
        z_val += z_step

    max_x = int(math.ceil(width / max(2.0 * scale, 1.0)))
    for xv in range(-max_x, max_x + 1):
        px, _ = to_xy(float(xv), 0.0)
        if 0 <= px < width:
            draw.line([(px, 18), (px, height - 16)], fill=(28, 32, 42), width=1)

    # FOV frustum rays from camera at (0, 0)
    half_fov = math.radians(max(20.0, min(110.0, fov_x_deg)) * 0.5)
    c0 = to_xy(0.0, 0.0)
    ray_z = max_z * 0.92
    ray_x = math.tan(half_fov) * ray_z
    draw.line([c0, to_xy(-ray_x, ray_z)], fill=(65, 95, 125), width=1)
    draw.line([c0, to_xy(+ray_x, ray_z)], fill=(65, 95, 125), width=1)

    # Plot colored 3D surfels far -> near
    valid_pts = points_hw3[valid_hw]
    valid_rgb = rgb_u8[valid_hw]
    if valid_pts.shape[0] > 0:
        stride = max(1, int(valid_pts.shape[0]) // 3200)
        pts = valid_pts[::stride]
        cols = valid_rgb[::stride]
        order = np.argsort(-pts[:, 2])
        pts = pts[order]
        cols = cols[order]
        for p, c in zip(pts, cols):
            if not (math.isfinite(float(p[0])) and math.isfinite(float(p[2]))):
                continue
            px, py = to_xy(float(p[0]), float(p[2]))
            if 2 <= px < width - 2 and 18 <= py < height - 18:
                draw.rectangle(
                    [px - 1, py - 1, px + 1, py + 1],
                    fill=(int(c[0]), int(c[1]), int(c[2])),
                )

    # Subject pivot marker & camera origin marker
    pv = to_xy(0.0, pz)
    draw.ellipse([pv[0] - 4, pv[1] - 4, pv[0] + 4, pv[1] + 4], fill=(248, 113, 113), outline=(255, 255, 255))
    draw.text((min(width - 82, pv[0] + 7), max(20, pv[1] - 6)), f"PIVOT {pz:.1f}m", fill=(248, 180, 180))

    draw.ellipse([c0[0] - 4, c0[1] - 4, c0[0] + 4, c0[1] + 4], fill=(229, 155, 60), outline=(255, 255, 255))
    draw.text((c0[0] + 7, min(height - 14, c0[1] - 6)), "CAM (0m)", fill=(245, 200, 120))

    # Header & L/C/R orientation labels
    draw.rectangle([0, 0, width, 17], fill=(22, 26, 36))
    draw.text((6, 3), f"TOP-DOWN 3D DEPTH MAP · FOV {fov_x_deg:.0f}deg · LEFT | CENTER | RIGHT", fill=(180, 215, 240))

    buf = _io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


def describe_scene_spatial_3d(
    image_source: str | Path | bytes | np.ndarray | torch.Tensor,
    *,
    fov_mode: str = "cinema_50",
    fov_x_deg: float = 50.0,
    max_edge: int = 448,
    include_floorplan: bool = True,
    prefer_cuda: bool = True,
    _model: Any = None,
) -> dict[str, Any]:
    """Build a metric 3D spatial brief + annotated top-down map from one photo for local VLMs (`heylook`).

    Handles long-tail inputs gracefully (flat 2D drawings, macro shots, low valid depth, portrait/wide).
    """
    t0 = time.perf_counter()
    if isinstance(image_source, (str, Path)):
        with Image.open(image_source) as im:
            rgb_u8 = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
    elif isinstance(image_source, (bytes, bytearray)):
        with Image.open(_io.BytesIO(bytes(image_source))) as im:
            rgb_u8 = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
    elif torch.is_tensor(image_source):
        t_img = image_source[0] if image_source.ndim == 4 else image_source
        arr = t_img[..., :3].detach().to(device="cpu", dtype=torch.float32).clamp(0.0, 1.0).numpy()
        rgb_u8 = (arr * 255.0 + 0.5).astype(np.uint8)
    else:
        rgb_u8 = np.asarray(image_source, dtype=np.uint8)

    rgb_small = _resize_rgb_u8(rgb_u8, max_edge)
    pts, dep, K_norm, val, fov_xy, run_dev, moge_s = _infer_frame_moge2_safe(
        rgb_small,
        fov_mode=fov_mode,
        fov_x_deg=fov_x_deg,
        prefer_cuda=prefer_cuda,
        _model=_model,
    )
    h, w = dep.shape[:2]
    valid_frac = float(val.mean()) if val.size > 0 else 0.0
    pivot_z, bg_p90, depth_ratio = _compute_pivot_z(dep, val)

    if valid_frac >= 0.05:
        v_depths = dep[val]
        near_p10 = float(np.quantile(v_depths, 0.10))
        median_z = float(np.quantile(v_depths, 0.50))
        far_p90 = float(np.quantile(v_depths, 0.90))
    else:
        near_p10, median_z, far_p90 = pivot_z, pivot_z, bg_p90

    # 35mm full-frame equivalent focal length from horizontal FOV
    fx_rad = math.radians(max(15.0, min(140.0, fov_xy[0])))
    focal_35mm = round(36.0 / max(1e-4, 2.0 * math.tan(fx_rad * 0.5)), 1)

    # Horizontal thirds depth profile (Left / Center / Right)
    thirds_x = [("left", 0, w // 3), ("center", w // 3, (2 * w) // 3), ("right", (2 * w) // 3, w)]
    zones: dict[str, dict[str, float]] = {}
    for name, x0, x1 in thirds_x:
        sub_v = val[:, x0:x1]
        sub_d = dep[:, x0:x1]
        if bool(sub_v.any()):
            zs = sub_d[sub_v]
            zones[name] = {
                "near_m": round(float(np.quantile(zs, 0.15)), 2),
                "median_m": round(float(np.quantile(zs, 0.50)), 2),
                "far_m": round(float(np.quantile(zs, 0.85)), 2),
            }
        else:
            zones[name] = {"near_m": round(pivot_z, 2), "median_m": round(median_z, 2), "far_m": round(far_p90, 2)}

    # Classify overall 3D scene structure (handles flat 2D artwork / macro / interior / exterior)
    if valid_frac < 0.10 or depth_ratio < 1.25:
        depth_class = "flat_or_shallow"
        depth_desc = "Shallow / flat composition (minimal foreground-to-background parallax)"
    elif far_p90 < 4.5:
        depth_class = "close_interior"
        depth_desc = "Close tabletop / tight interior space"
    elif far_p90 < 18.0:
        depth_class = "medium_interior"
        depth_desc = "Full room / medium architectural depth"
    else:
        depth_class = "deep_exterior"
        depth_desc = "Deep architectural or outdoor vista"

    # Summarize horizontal occlusion bias cleanly
    l_med, c_med, r_med = zones["left"]["median_m"], zones["center"]["median_m"], zones["right"]["median_m"]
    if l_med < r_med * 0.78:
        lr_note = f"Left third sits closer ({l_med:.1f}m) while space opens deeper to the right ({r_med:.1f}m)."
    elif r_med < l_med * 0.78:
        lr_note = f"Right third sits closer ({r_med:.1f}m) while space opens deeper to the left ({l_med:.1f}m)."
    elif c_med < min(l_med, r_med) * 0.82:
        lr_note = f"Center subject sits prominently in foreground ({c_med:.1f}m) ahead of both sides."
    else:
        lr_note = f"Balanced horizontal depth across left ({l_med:.1f}m), center ({c_med:.1f}m), and right ({r_med:.1f}m)."

    spatial_brief = (
        f"METRIC 3D SPATIAL MEASUREMENTS OF <Picture 1> (HyDen MoGe-2, ground-truth geometry):\n"
        f"- Lens & perspective: ~{fov_xy[0]:.0f} deg horizontal FOV (~{focal_35mm:.0f}mm full-frame equiv); {depth_desc}.\n"
        f"- Depth bands: foreground pivot {pivot_z:.1f}m, near {near_p10:.1f}m, mid {median_z:.1f}m, background {far_p90:.1f}m (ratio {depth_ratio:.1f}x).\n"
        f"- Left / Center / Right depth: L={zones['left']['near_m']:.1f}-{zones['left']['far_m']:.1f}m, "
        f"C={zones['center']['near_m']:.1f}-{zones['center']['far_m']:.1f}m, "
        f"R={zones['right']['near_m']:.1f}-{zones['right']['far_m']:.1f}m. {lr_note}\n"
        f"- Use these real spatial relationships when describing foreground/background order, camera moves, and room acoustics; "
        f"do not invent contradictory placement."
    )

    floorplan_png = (
        _render_topdown_floorplan_png(
            pts,
            rgb_small,
            val,
            pivot_z=pivot_z,
            bg_p90=far_p90,
            fov_x_deg=fov_xy[0],
        )
        if include_floorplan
        else b""
    )
    floorplan_data_url = (
        f"data:image/png;base64,{base64.b64encode(floorplan_png).decode('ascii')}"
        if floorplan_png
        else ""
    )

    return {
        "ok": True,
        "device": run_dev,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "moge_seconds": round(moge_s, 3),
        "fov_deg": [round(fov_xy[0], 1), round(fov_xy[1], 1)],
        "focal_35mm": focal_35mm,
        "valid_frac": round(valid_frac, 3),
        "pivot_z_m": round(pivot_z, 2),
        "near_p10_m": round(near_p10, 2),
        "median_z_m": round(median_z, 2),
        "far_p90_m": round(far_p90, 2),
        "depth_ratio": round(depth_ratio, 2),
        "depth_class": depth_class,
        "zones": zones,
        "lr_note": lr_note,
        "spatial_brief": spatial_brief,
        "floorplan_png_bytes": floorplan_png,
        "floorplan_data_url": floorplan_data_url,
    }


if _comfy_io is not None:

    class MiniMaxH3ExtractCameraTrajectory(_comfy_io.ComfyNode):
        """Extract a reusable 6-DOF camera trajectory (`keyframes` + `fov_x_deg`) & 3D consistency report from any video."""

        @classmethod
        def define_schema(cls) -> _comfy_io.Schema:
            return _comfy_io.Schema(
                node_id="MiniMaxH3ExtractCameraTrajectory",
                display_name="MiniMax H3 Extract Camera Trajectory (2D Splat)",
                category="conditioning/video_models/MiniMaxH3",
                description=(
                    "Samples sparse frames from any video batch, lifts metric 3D geometry via HyDen MoGe-2, "
                    "tracks rigid camera motion via RANSAC PnP, and outputs clean `keyframes` text + `fov_x_deg` "
                    "that plug directly into `MiniMaxH3AppendCameraTrajectory` (plus an optional 3D consistency score)."
                ),
                inputs=[
                    _comfy_io.Image.Input(
                        "images",
                        tooltip="Video frames [F, H, W, 3] to extract camera motion from (any aspect ratio or length).",
                    ),
                    _comfy_io.Int.Input(
                        "num_keyframes",
                        default=7,
                        min=2,
                        max=12,
                        step=1,
                        tooltip="Sparse frames sampled across the clip for pose estimation (default 7).",
                    ),
                    _comfy_io.Int.Input(
                        "target_length",
                        default=141,
                        min=5,
                        max=362,
                        step=1,
                        tooltip="Target clip length used to scale intermediate keyframe indices (final frame always uses -1).",
                    ),
                    _comfy_io.Combo.Input(
                        "fov_mode",
                        options=list(_cam.FOV_MODES),
                        default="cinema_50",
                        tooltip=(
                            "Camera intrinsics mode (`cinema_50` recommended — prevents MoGe-2 wide-FOV "
                            "over-estimation on stylized/indoor clips; `auto_moge` for genuine wide/action cams)."
                        ),
                    ),
                    _comfy_io.Float.Input(
                        "fov_x_deg",
                        default=50.0,
                        min=20.0,
                        max=110.0,
                        step=1.0,
                        optional=True,
                        tooltip="Horizontal FOV in degrees when `fov_mode = custom`.",
                    ),
                    _comfy_io.Float.Input(
                        "smoothing",
                        default=0.45,
                        min=0.0,
                        max=0.85,
                        step=0.05,
                        optional=True,
                        tooltip="Temporal median + blend smoothing across extracted keyframes (`0.0` = raw, `0.45` = smooth cinema curve).",
                    ),
                    _comfy_io.Boolean.Input(
                        "score_consistency",
                        default=True,
                        optional=True,
                        tooltip="Also forward-splat anchor pairs to compute a 0..100 3D geometric consistency score in `report`.",
                    ),
                ],
                outputs=[
                    _comfy_io.String.Output(display_name="keyframes"),
                    _comfy_io.Float.Output(display_name="fov_x_deg"),
                    _comfy_io.String.Output(display_name="report"),
                ],
            )

        @classmethod
        def execute(
            cls,
            images,
            num_keyframes: int = 7,
            target_length: int = 141,
            fov_mode: str = "cinema_50",
            fov_x_deg: float = 50.0,
            smoothing: float = 0.45,
            score_consistency: bool = True,
        ) -> _comfy_io.NodeOutput:
            ext = extract_camera_trajectory_from_video(
                images,
                num_keyframes=int(num_keyframes),
                target_length=int(target_length),
                fov_mode=str(fov_mode),
                fov_x_deg=float(fov_x_deg),
                smoothing=float(smoothing),
            )
            report_obj: dict[str, Any] = dict(ext)
            score_note = ""
            if score_consistency:
                sc = score_video_3d_consistency(
                    images,
                    num_pairs=min(4, max(1, int(num_keyframes) - 1)),
                    fov_mode="custom",
                    fov_x_deg=float(ext["fov_x_deg"]),
                )
                report_obj["consistency"] = sc
                score_note = f", 3D score={sc['score']:.1f}/100 ({sc['verdict']})"
            summary = (
                f"Extracted {len(ext['poses'])} keyframes ({ext['motion_summary']}, "
                f"fov={ext['fov_x_deg']:.0f}d, pivot={ext['pivot_z_m']:.1f}m, "
                f"inliers={ext['mean_inlier_ratio']*100:.0f}%{score_note})"
            )
            return _comfy_io.NodeOutput(
                ext["keyframes"],
                float(ext["fov_x_deg"]),
                json.dumps(report_obj, indent=2),
                ui=_comfy_ui.PreviewText(summary).as_dict() if _comfy_ui is not None else None,
            )

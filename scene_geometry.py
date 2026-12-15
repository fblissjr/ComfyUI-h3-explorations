"""Unified metric 3D scene geometry core shared across ComfyUI nodes and H3 Studio.

Single source of truth for:
  - VRAM-headroom-aware device selection (`pick_geometry_device`)
  - Reusable single-load HyDen MoGe-2 inference sessions (`MoGeSession`) so multi-frame
    callers (`Check 3D`, multi-anchor `Steal Camera`) never reload MoGe-2 per frame
  - Input depth hygiene (`detect_letterbox_mask`, `clean_depth_masks`) separating solid
    cinema letterbox/pillarbox bars from distant masked sky pixels
  - Canonical foreground pivot & depth-ratio stats (`compute_pivot_z`)
  - Scale-invariant logarithmic top-down grid spacing (`nice_grid_step`)
  - Clean inverse-depth TURBO colorization (`depth_to_turbo_rgb`) that pins sky to far
    dark navy and masks letterbox bars cleanly (never painting sky bright red)
  - Grayscale inverse-depth layout map rendering (`depth_to_grayscale_rgb`,
    `nearness_to_grayscale_rgb`) with nearer = lighter and invalid/sky pixels pure black
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch


_REPO_ROOT = Path(__file__).resolve().parent
_MOGE2_REL_PATH = Path("facebook_hyden-mogev2-metric-point") / "hyden_mogev2_metric_point_vitl_fp32_f1066593896.pth"


def _real_user_home() -> Path | None:
    """Return the OS account home dir even when a service (e.g. comfyui.service) overrides `$HOME`."""
    try:
        import pwd

        pw_dir = pwd.getpwuid(os.getuid()).pw_dir
        if pw_dir:
            return Path(pw_dir)
    except Exception:
        pass
    return None


def resolve_moge2_checkpoint(checkpoint: Path | str | None = None) -> Path:
    """Resolve the HyDen MoGe-2 checkpoint safely under both interactive shells and systemd services.

    Priority:
      1. Explicit `checkpoint` argument
      2. `H3_MOGE2_CHECKPOINT` environment variable
      3. `$H3_MODEL_STORE` (from env or gitignored `h3.env`) / `facebook_hyden-mogev2-metric-point/...`
      4. ComfyUI `folder_paths.models_dir` (if loaded)
      5. Real OS account home (`pwd.getpwuid`) / `Storage/...` (immune to `HOME=<comfy>` overrides)
      6. `Path.home() / "Storage" / ...` fallback
    """
    if checkpoint is not None and str(checkpoint).strip():
        return Path(checkpoint).expanduser()

    env_ckpt = os.environ.get("H3_MOGE2_CHECKPOINT", "").strip()
    if env_ckpt:
        return Path(env_ckpt).expanduser()

    # Load gitignored h3.env lazily when running inside ComfyUI without shell-exported H3_* vars.
    store_env = os.environ.get("H3_MODEL_STORE", "").strip()
    if not store_env:
        try:
            repo_str = str(_REPO_ROOT)
            if repo_str not in sys.path:
                sys.path.insert(0, repo_str)
            from workflows import h3_env as _h3_env

            _h3_env.load()
            store_env = os.environ.get("H3_MODEL_STORE", "").strip()
        except Exception:
            pass

    candidates: list[Path] = []
    if store_env:
        candidates.append(Path(store_env) / _MOGE2_REL_PATH)

    fp_mod = sys.modules.get("folder_paths")
    models_root = getattr(fp_mod, "models_dir", None) if fp_mod is not None else None
    if models_root:
        candidates.append(Path(models_root) / _MOGE2_REL_PATH)
        candidates.append(Path(models_root) / "depth" / _MOGE2_REL_PATH.name)

    real_home = _real_user_home()
    if real_home is not None:
        candidates.append(real_home / "Storage" / _MOGE2_REL_PATH)

    candidates.append(Path.home() / "Storage" / _MOGE2_REL_PATH)

    for cand in candidates:
        if cand.is_file():
            return cand

    # Fall back to the first meaningful candidate (store_env or real_home) so error messages are actionable.
    return candidates[0]

FOV_MODES: tuple[str, ...] = (
    "cinema_50",
    "auto_moge",
    "custom",
)

MOGE_MIN_FREE_VRAM_GB: float = 2.5
SPLAT_MIN_FREE_VRAM_GB: float = 0.4


@dataclass(frozen=True)
class SceneDepthLift:
    """Metric 3D lift of a single RGB frame with letterbox/sky hygiene applied."""

    points_hw3: torch.Tensor   # [H, W, 3] float32 metric XYZ (OpenCV +X right, +Y down, +Z forward)
    depth_hw: torch.Tensor     # [H, W] float32 metric Z
    K_3x3: torch.Tensor        # [3, 3] float32 normalized intrinsics
    valid_hw: torch.Tensor     # [H, W] bool rigid geometry mask (excludes letterbox & sky)
    sky_hw: torch.Tensor       # [H, W] bool distant sky mask (MoGe-invalid & non-letterbox)
    border_hw: torch.Tensor    # [H, W] bool detected letterbox / pillarbox cinema bars
    fov_xy: tuple[float, float]
    pivot_z_m: float
    bg_p90_m: float
    depth_ratio: float
    device: str
    elapsed_s: float


def pick_geometry_device(
    prefer_cuda: bool = True,
    *,
    min_free_gb: float = MOGE_MIN_FREE_VRAM_GB,
) -> str:
    """Select `'cuda'` only when free VRAM comfortably exceeds `min_free_gb`; otherwise `'cpu'`."""
    if not prefer_cuda or not torch.cuda.is_available():
        return "cpu"
    try:
        free_bytes, _ = torch.cuda.mem_get_info()
    except Exception:
        return "cpu"
    return "cuda" if free_bytes >= int(min_free_gb * (1024**3)) else "cpu"


def nice_grid_step(span: float, *, target_lines: int = 6) -> float:
    """Choose a human-readable logarithmic `1-2-5 x 10^k` world grid step (in meters).

    Works cleanly from macro close-ups (`span = 0.8 m` -> `0.2 m`) up to mountain vistas
    (`span = 500 m` -> `100 m`) without ever flooding a top-down plot with overlapping lines.
    """
    s = float(span)
    if not math.isfinite(s) or s <= 1e-6:
        return 1.0
    raw = s / float(max(2, int(target_lines)))
    exp = math.floor(math.log10(raw))
    base = 10.0**exp
    frac = raw / base
    if frac <= 1.25:
        mult = 1.0
    elif frac <= 2.6:
        mult = 2.0
    elif frac <= 6.0:
        mult = 5.0
    else:
        mult = 10.0
    return float(mult * base)


def format_meters_label(val_m: float) -> str:
    """Format a metric grid tick cleanly (`0.5m`, `2m`, `100m`)."""
    v = float(val_m)
    if abs(v) < 1e-6:
        return "0m"
    if abs(v) < 1.0 or abs(v - round(v)) > 0.05:
        return f"{v:.1f}m"
    return f"{int(round(v))}m"


def detect_letterbox_mask(
    rgb: np.ndarray,
    *,
    max_bar_frac: float = 0.30,
    min_bar_frac: float = 0.025,
    std_thresh: float = 0.024,
    luma_max: float = 0.14,
    margin_px: int = 2,
) -> np.ndarray:
    """Detect solid dark cinema letterbox (top/bottom) and pillarbox (left/right) borders.

    Returns a boolean `[H, W]` mask where `True` marks detected border bar pixels.
    Guarded so uniform synthetic frames (blank test cards, pure solid fills) return all-False
    instead of masking the entire image.
    """
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[0] < 16 or arr.shape[1] < 16:
        h = arr.shape[0] if arr.ndim >= 2 else 1
        w = arr.shape[1] if arr.ndim >= 2 else 1
        return np.zeros((h, w), dtype=bool)

    if arr.dtype == np.uint8:
        img = arr[..., :3].astype(np.float32) / 255.0
    else:
        img = np.clip(arr[..., :3].astype(np.float32), 0.0, 1.0)

    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=bool)

    # Guard: if the overall frame has near-zero contrast (e.g. blank synthetic test image), skip
    if float(img.std()) < 0.03:
        return mask

    # Per-row flatness + dark-matte check (horizontal letterbox bars)
    row_mean = img.mean(axis=1)               # [H, 3]
    row_luma = row_mean.mean(axis=1)          # [H]
    row_std = img.std(axis=(1, 2))            # [H]
    row_flat_dark = (row_std <= std_thresh) & (row_luma <= luma_max)

    max_rows = int(h * max_bar_frac)
    min_rows = max(3, int(round(h * min_bar_frac)))

    top_n = 0
    while top_n < max_rows and bool(row_flat_dark[top_n]):
        if top_n > 0 and float(np.max(np.abs(row_mean[top_n] - row_mean[0]))) > 0.04:
            break
        top_n += 1

    bot_n = 0
    while bot_n < max_rows and bool(row_flat_dark[h - 1 - bot_n]):
        if bot_n > 0 and float(np.max(np.abs(row_mean[h - 1 - bot_n] - row_mean[h - 1]))) > 0.04:
            break
        bot_n += 1

    # Require symmetric or clearly deliberate letterbox bar (>= min_rows)
    if top_n >= min_rows and (bot_n >= min_rows or top_n >= max(min_rows + 2, int(h * 0.05))):
        mask[: min(h, top_n + margin_px), :] = True
    if bot_n >= min_rows and (top_n >= min_rows or bot_n >= max(min_rows + 2, int(h * 0.05))):
        mask[max(0, h - bot_n - margin_px) :, :] = True

    # Per-column flatness + dark-matte check (vertical pillarbox bars)
    col_mean = img.mean(axis=0)               # [W, 3]
    col_luma = col_mean.mean(axis=1)          # [W]
    col_std = img.std(axis=(0, 2))            # [W]
    col_flat_dark = (col_std <= std_thresh) & (col_luma <= luma_max)

    max_cols = int(w * max_bar_frac)
    min_cols = max(3, int(round(w * min_bar_frac)))

    left_n = 0
    while left_n < max_cols and bool(col_flat_dark[left_n]):
        if left_n > 0 and float(np.max(np.abs(col_mean[left_n] - col_mean[0]))) > 0.04:
            break
        left_n += 1

    right_n = 0
    while right_n < max_cols and bool(col_flat_dark[w - 1 - right_n]):
        if right_n > 0 and float(np.max(np.abs(col_mean[w - 1 - right_n] - col_mean[w - 1]))) > 0.04:
            break
        right_n += 1

    if left_n >= min_cols and (right_n >= min_cols or left_n >= max(min_cols + 2, int(w * 0.05))):
        mask[:, : min(w, left_n + margin_px)] = True
    if right_n >= min_cols and (left_n >= min_cols or right_n >= max(min_cols + 2, int(w * 0.05))):
        mask[:, max(0, w - right_n - margin_px) :] = True

    # Safety: never mask more than 60% of the frame
    if float(mask.mean()) > 0.60:
        return np.zeros((h, w), dtype=bool)
    return mask


def clean_depth_masks(
    rgb_hw3: np.ndarray,
    depth_hw: np.ndarray,
    moge_valid_hw: np.ndarray,
    *,
    apply_border_hygiene: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split raw MoGe validity into `(valid_hw, sky_hw, border_hw)` boolean masks.

    - `border_hw`: solid dark letterbox / pillarbox cinema bars (excluded from depth & surfels)
    - `valid_hw`: reliable finite metric scene geometry (`depth > 0.05`, non-border, MoGe-valid)
    - `sky_hw`: pixels MoGe-2 flagged as distant/sky (`~moge_valid_hw` and not in `border_hw`)
    """
    border_hw = (
        detect_letterbox_mask(rgb_hw3)
        if apply_border_hygiene
        else np.zeros(depth_hw.shape[:2], dtype=bool)
    )
    moge_ok = np.asarray(moge_valid_hw, dtype=bool)
    finite_pos = np.isfinite(depth_hw) & (depth_hw > 0.05)
    valid_hw = moge_ok & finite_pos & (~border_hw)
    # Fallback if hygiene ever left zero valid pixels (e.g. ultra-dark stylized frame)
    if not bool(valid_hw.any()) and bool((moge_ok & finite_pos).any()):
        border_hw = np.zeros(depth_hw.shape[:2], dtype=bool)
        valid_hw = moge_ok & finite_pos
    sky_hw = (~moge_ok) & (~border_hw)
    return valid_hw, sky_hw, border_hw


def compute_pivot_z(
    depth_hw: np.ndarray | torch.Tensor,
    valid_hw: np.ndarray | torch.Tensor,
) -> tuple[float, float, float]:
    """Canonical foreground pivot & depth-span stats: `(pivot_z_m, bg_p90_m, depth_ratio)`.

    Uses the 15th-percentile depth of the central subject region (`y: 22%..92%, x: 15%..85%`)
    so close-up foreground props don't collapse the pivot while backgrounds stay separated.
    """
    dep = (
        depth_hw.detach().to(device="cpu", dtype=torch.float32).numpy()
        if torch.is_tensor(depth_hw)
        else np.asarray(depth_hw, dtype=np.float32)
    )
    val = (
        valid_hw.detach().to(device="cpu", dtype=torch.bool).numpy()
        if torch.is_tensor(valid_hw)
        else np.asarray(valid_hw, dtype=bool)
    )
    h, w = dep.shape[:2]
    y0, y1 = int(h * 0.22), int(h * 0.92)
    x0, x1 = int(w * 0.15), int(w * 0.85)
    c_z = dep[y0:y1, x0:x1]
    c_ok = val[y0:y1, x0:x1]
    if bool(c_ok.any()):
        pivot_z = float(np.quantile(c_z[c_ok], 0.15))
    elif bool(val.any()):
        pivot_z = float(np.quantile(dep[val], 0.25))
    else:
        pivot_z = 2.5
    pivot_z = max(0.35, pivot_z) if math.isfinite(pivot_z) else 2.5

    bg_p90 = float(np.quantile(dep[val], 0.90)) if bool(val.any()) else pivot_z * 2.0
    if not math.isfinite(bg_p90) or bg_p90 <= 0.0:
        bg_p90 = pivot_z * 2.0
    depth_ratio = max(1.0, bg_p90 / max(pivot_z, 0.35))
    return pivot_z, bg_p90, depth_ratio


def depth_to_turbo_rgb(
    depth_hw: np.ndarray,
    valid_hw: np.ndarray,
    *,
    sky_hw: np.ndarray | None = None,
    border_hw: np.ndarray | None = None,
) -> np.ndarray:
    """Colorize inverse metric depth with TURBO colormap (`red = near`, `deep blue = far`).

    Unlike naive `1 / clip(depth, 0.1)` coloring, invalid/sky pixels are pinned to `0.0`
    (deep far navy) rather than blowing out to bright foreground red, and letterbox borders
    are rendered as dark matte charcoal `(14, 16, 22)`.
    """
    dep = np.asarray(depth_hw, dtype=np.float32)
    val = np.asarray(valid_hw, dtype=bool)
    ok = val & np.isfinite(dep) & (dep > 0.05)

    inv_d = np.zeros_like(dep, dtype=np.float32)
    inv_d[ok] = 1.0 / np.clip(dep[ok], 0.1, None)

    if bool(ok.any()):
        lo, hi = np.percentile(inv_d[ok], [2, 98])
    else:
        lo, hi = 0.0, 1.0
    denom = max(float(hi - lo), 1e-5)

    d_norm = np.zeros_like(dep, dtype=np.float32)
    d_norm[ok] = np.clip((inv_d[ok] - float(lo)) / denom, 0.0, 1.0)

    # Invalid / sky pixels remain at 0.0 (far dark navy in TURBO); never bright foreground red
    bgr = cv2.applyColorMap((d_norm * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    if sky_hw is not None:
        sky_m = np.asarray(sky_hw, dtype=bool) & (~ok)
        if bool(sky_m.any()):
            rgb[sky_m] = (24, 30, 58)
    if border_hw is not None:
        bm = np.asarray(border_hw, dtype=bool)
        if bool(bm.any()):
            rgb[bm] = (14, 16, 22)
    else:
        # Darken any non-sky invalid pixels slightly so NaNs/zero-depth masks never pop
        bad = (~ok) & (~(np.asarray(sky_hw, dtype=bool) if sky_hw is not None else np.zeros_like(ok)))
        if bool(bad.any()):
            rgb[bad] = (20, 24, 42)
    return rgb


def _to_cpu_numpy_2d(arr: np.ndarray | torch.Tensor, *, dtype: Any, name: str) -> np.ndarray:
    out = (
        arr.detach().to(device="cpu", dtype=torch.bool if dtype is bool else torch.float32).numpy()
        if torch.is_tensor(arr)
        else np.asarray(arr, dtype=dtype)
    )
    if out.ndim != 2:
        raise ValueError(f"{name} must be 2D [H, W], got shape {tuple(out.shape)}")
    return out


def nearness_to_grayscale_rgb(
    nearness_hw: np.ndarray | torch.Tensor,
    valid_hw: np.ndarray | torch.Tensor,
    *,
    valid_floor: float = 0.06,
    size_wh: tuple[int, int] | None = None,
) -> np.ndarray:
    """Render normalized inverse-depth `[0, 1]` nearness as an `[H, W, 3]` uint8 grayscale image.

    Nearer valid pixels approach `255`, farthest valid pixels sit at `valid_floor * 255`,
    and invalid/sky/border pixels remain pure black `(0, 0, 0)`.
    """
    near = _to_cpu_numpy_2d(nearness_hw, dtype=np.float32, name="nearness_hw")
    val = _to_cpu_numpy_2d(valid_hw, dtype=bool, name="valid_hw")
    if val.shape != near.shape:
        raise ValueError(f"nearness_hw {near.shape} and valid_hw {val.shape} shape mismatch")
    floor = float(valid_floor)
    if not math.isfinite(floor) or not (0.0 <= floor < 1.0):
        raise ValueError(f"valid_floor must be in [0, 1), got {valid_floor!r}")

    ok = val & np.isfinite(near)
    scaled = np.zeros_like(near, dtype=np.float32)
    if bool(ok.any()):
        scaled[ok] = floor + (1.0 - floor) * np.clip(near[ok], 0.0, 1.0)
    gray_u8 = np.clip(np.floor(scaled * 255.0 + 0.5), 0.0, 255.0).astype(np.uint8)

    if size_wh is not None:
        if len(size_wh) != 2:
            raise ValueError(f"size_wh must be (width, height), got {size_wh!r}")
        w, h = int(size_wh[0]), int(size_wh[1])
        if w <= 0 or h <= 0:
            raise ValueError(f"size_wh dimensions must be positive, got {size_wh!r}")
        if (w, h) != (gray_u8.shape[1], gray_u8.shape[0]):
            gray_u8 = np.asarray(
                Image.fromarray(gray_u8, mode="L").resize((w, h), Image.BICUBIC),
                dtype=np.uint8,
            )

    return np.ascontiguousarray(np.repeat(gray_u8[..., None], 3, axis=2))


def depth_to_grayscale_rgb(
    depth_hw: np.ndarray | torch.Tensor,
    valid_hw: np.ndarray | torch.Tensor,
    *,
    quantiles: tuple[float, float] = (0.02, 0.98),
    valid_floor: float = 0.06,
    min_depth_m: float = 0.05,
    size_wh: tuple[int, int] | None = None,
) -> np.ndarray:
    """Render metric depth as a quantile-stretched inverse-depth grayscale `[H, W, 3]` RGB image.

    Nearer valid pixels are lighter (stretched across `quantiles` of `1 / depth`), farthest valid
    pixels sit above `valid_floor`, and invalid/sky/border pixels are pure black.
    """
    dep = _to_cpu_numpy_2d(depth_hw, dtype=np.float32, name="depth_hw")
    val = _to_cpu_numpy_2d(valid_hw, dtype=bool, name="valid_hw")
    if val.shape != dep.shape:
        raise ValueError(f"depth_hw {dep.shape} and valid_hw {val.shape} shape mismatch")
    min_d = float(min_depth_m)
    if not math.isfinite(min_d) or min_d <= 0.0:
        raise ValueError(f"min_depth_m must be positive, got {min_depth_m!r}")
    if len(quantiles) != 2:
        raise ValueError(f"quantiles must be a (low, high) pair, got {quantiles!r}")
    q_lo, q_hi = float(quantiles[0]), float(quantiles[1])
    if not (math.isfinite(q_lo) and math.isfinite(q_hi) and 0.0 <= q_lo < q_hi <= 1.0):
        raise ValueError(f"quantiles must satisfy 0.0 <= lo < hi <= 1.0, got {quantiles!r}")

    ok = val & np.isfinite(dep) & (dep > min_d)
    nearness = np.zeros_like(dep, dtype=np.float32)
    if bool(ok.any()):
        inv = 1.0 / np.maximum(dep[ok], min_d)
        lo, hi = np.quantile(inv, [q_lo, q_hi])
        denom = max(float(hi - lo), 1e-6)
        nearness[ok] = np.clip((inv - float(lo)) / denom, 0.0, 1.0)
    return nearness_to_grayscale_rgb(nearness, ok, valid_floor=valid_floor, size_wh=size_wh)


def _import_hyden_moge2() -> tuple[Any, Any]:
    try:
        from .vendor.meta_moge2.hyden_moge2 import fov_deg_from_intrinsics, load_hyden_moge2
    except ImportError:
        repo_str = str(_REPO_ROOT)
        if repo_str not in sys.path:
            sys.path.append(repo_str)
        from vendor.meta_moge2.hyden_moge2 import fov_deg_from_intrinsics, load_hyden_moge2
    return fov_deg_from_intrinsics, load_hyden_moge2


def resolve_fov_arg(fov_mode: str, fov_x_deg: float) -> float | None:
    if fov_mode == "cinema_50":
        return 50.0
    if fov_mode == "custom":
        return float(fov_x_deg)
    if fov_mode == "auto_moge":
        return None
    raise ValueError(f"Unknown fov_mode {fov_mode!r} (expected one of {FOV_MODES})")


class MoGeSession:
    """Reusable single-load HyDen MoGe-2 session with VRAM guard, OOM fallback, and guaranteed cleanup.

    Use as a context manager across multi-frame operations (`Check 3D`, multi-anchor `Steal Camera`)
    so MoGe-2 weights are loaded **once** and offloaded cleanly on exit:

        with MoGeSession(prefer_cuda=True) as moge:
            lift_a = moge.infer_rgb_u8(frame_a, fov_mode="cinema_50")
            lift_b = moge.infer_rgb_u8(frame_b, fov_mode="custom", fov_x_deg=lift_a.fov_xy[0])
    """

    def __init__(
        self,
        *,
        device: str = "auto",
        prefer_cuda: bool = True,
        checkpoint: Path | str | None = None,
        model: Any = None,
        min_free_gb: float = MOGE_MIN_FREE_VRAM_GB,
    ) -> None:
        self._requested_device = device
        self._prefer_cuda = bool(prefer_cuda)
        self._checkpoint = checkpoint
        self._injected_model = model
        self._min_free_gb = float(min_free_gb)
        self._owned_model: Any = None
        self._fov_fn: Any = None
        self.device: str = "cpu"

    def _resolve_device(self) -> str:
        if self._injected_model is not None:
            if self._requested_device != "auto":
                return self._requested_device
            try:
                param = next(self._injected_model.parameters())
                return str(param.device)
            except Exception:
                return "cpu"
        if self._requested_device == "auto":
            return pick_geometry_device(self._prefer_cuda, min_free_gb=self._min_free_gb)
        return self._requested_device

    def __enter__(self) -> MoGeSession:
        fov_fn, load_fn = _import_hyden_moge2()
        self._fov_fn = fov_fn
        self.device = self._resolve_device()
        if self._injected_model is not None:
            try:
                self._injected_model.to(self.device)
            except Exception:
                pass
            return self
        ckpt = resolve_moge2_checkpoint(self._checkpoint)
        try:
            self._owned_model = load_fn(ckpt, device=self.device)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            self.device = "cpu"
            self._owned_model = load_fn(ckpt, device="cpu")
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        if self._owned_model is not None:
            try:
                self._owned_model.to("cpu")
            except Exception:
                pass
            self._owned_model = None
            if self.device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()

    @property
    def active_model(self) -> Any:
        return self._injected_model if self._injected_model is not None else self._owned_model

    def infer_nchw(
        self,
        nchw_rgb: torch.Tensor,
        *,
        fov_mode: str = "cinema_50",
        fov_x_deg: float = 50.0,
        apply_border_hygiene: bool = True,
        output_device: str | None = None,
    ) -> SceneDepthLift:
        """Lift `[1, 3, H, W]` float32 RGB `[0, 1]` into metric 3D geometry with depth hygiene."""
        model = self.active_model
        if model is None:
            raise RuntimeError("MoGeSession must be entered via `with MoGeSession(...) as moge:` before infer()")

        fov_arg = resolve_fov_arg(fov_mode, fov_x_deg)
        t0 = time.perf_counter()
        try:
            with torch.inference_mode():
                out = model.infer(nchw_rgb.to(device=self.device), fov_x=fov_arg, apply_mask=False)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            self.device = "cpu"
            model.to("cpu")
            with torch.inference_mode():
                out = model.infer(nchw_rgb.to(device="cpu"), fov_x=fov_arg, apply_mask=False)
        elapsed_s = time.perf_counter() - t0

        points_hw3 = out["points"][0].detach().to(device="cpu", dtype=torch.float32)
        depth_hw = out["depth"][0].detach().to(device="cpu", dtype=torch.float32)
        K_3x3 = out["intrinsics"][0].detach().to(device="cpu", dtype=torch.float32)
        raw_mask = (
            (out["mask"][0].detach().to(device="cpu") > 0.5).numpy()
            if "mask" in out and torch.is_tensor(out["mask"])
            else np.ones(depth_hw.shape[:2], dtype=bool)
        )
        fx_t, fy_t = self._fov_fn(out["intrinsics"].detach().to(device="cpu"))
        fov_xy = (float(fx_t[0].item()), float(fy_t[0].item()))

        rgb_hw3 = (
            nchw_rgb[0].detach().to(device="cpu", dtype=torch.float32).permute(1, 2, 0).clamp(0.0, 1.0).numpy()
        )
        valid_np, sky_np, border_np = clean_depth_masks(
            rgb_hw3,
            depth_hw.numpy(),
            raw_mask,
            apply_border_hygiene=apply_border_hygiene,
        )
        pivot_z, bg_p90, depth_ratio = compute_pivot_z(depth_hw.numpy(), valid_np)

        valid_t = torch.from_numpy(valid_np)
        sky_t = torch.from_numpy(sky_np)
        border_t = torch.from_numpy(border_np)

        out_dev = output_device or self.device
        if out_dev != "cpu":
            points_hw3 = points_hw3.to(device=out_dev)
            depth_hw = depth_hw.to(device=out_dev)
            K_3x3 = K_3x3.to(device=out_dev)
            valid_t = valid_t.to(device=out_dev)
            sky_t = sky_t.to(device=out_dev)
            border_t = border_t.to(device=out_dev)

        return SceneDepthLift(
            points_hw3=points_hw3,
            depth_hw=depth_hw,
            K_3x3=K_3x3,
            valid_hw=valid_t,
            sky_hw=sky_t,
            border_hw=border_t,
            fov_xy=fov_xy,
            pivot_z_m=pivot_z,
            bg_p90_m=bg_p90,
            depth_ratio=depth_ratio,
            device=self.device,
            elapsed_s=float(elapsed_s),
        )

    def infer_rgb_u8(
        self,
        rgb_u8: np.ndarray,
        *,
        fov_mode: str = "cinema_50",
        fov_x_deg: float = 50.0,
        apply_border_hygiene: bool = True,
    ) -> SceneDepthLift:
        """Convenience wrapper lifting an `[H, W, 3]` uint8 RGB array and returning CPU tensors."""
        nchw = (
            torch.from_numpy(np.ascontiguousarray(rgb_u8, dtype=np.float32) / 255.0)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .contiguous()
        )
        return self.infer_nchw(
            nchw,
            fov_mode=fov_mode,
            fov_x_deg=fov_x_deg,
            apply_border_hygiene=apply_border_hygiene,
            output_device="cpu",
        )

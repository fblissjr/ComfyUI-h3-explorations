"""Native, composable CodecOPSD reference-token pruning for MiniMax-H3 (Ref2VA & H3-Image).

Decouples mask production, DiT sequence dropping (`MiniMaxH3PruneReferences`), and ref-row
LoRAs (`MiniMaxH3LoRABranch(row_scope="ref_img")`) so pruning composes cleanly with:
  - ComfyUI dynamic VRAM (`prefetch_dynamic_vbars` stays enabled)
  - `MiniMaxH3Sol` (`tau` and `selection="spark-attn"`, exact or sparse reference rows)
  - `MiniMaxH3ReleaseReferences`, steering routers, `EditGuider`, and `Layout only` depth maps

Two signal backends sit behind one interface:
  - `"pytorch"` (default): zero external binaries or temp files — pure-PyTorch 16x16 directional
    intra-prediction residual + vectorized coarse block-matching motion.
  - `"codec_wheel"` (optional): uses `codecopsd_codec.read` + `imageio-ffmpeg` x264 for bit-exact
    training-matched masks when that optional wheel is installed.
"""

from __future__ import annotations

import contextlib
import copy
import importlib.util
import logging
import math
import os
import subprocess
import tempfile
import weakref
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from comfy_api.latest import io
from comfy.patcher_extension import WrappersMP

import comfy.ldm.minimax.model as mm_h3

logger = logging.getLogger(__name__)

PRUNE_MODES = ("off", "default", "priority", "threshold")
REF_PRUNE_MODES = ("inherit", "keep", "default", "priority", "threshold")
PRUNE_BACKENDS = ("pytorch", "codec_wheel")

#: MiniMax-H3 causal Video VAE grouping: 4 latent steps of (1, 4, 4, 4, 4) = 17 frames.
MINIMAX_H3_GRID = (4, 17)
TOKEN_PX = 32
FPS = 24
VLM_FPS = 2

#: Area-linear video drop curve from CodecOPSD (`0.66` at 480x832 -> `0.70` at 768x1344).
VIDEO_DROP_HIGH = 0.70
VIDEO_DROP_LOW = 0.66
DROP_AREA_LOW = 480 * 832
DROP_AREA_HIGH = 768 * 1344
DROP_AREA_MIN = 320 * 576

#: CodecOPSD decision defaults (for `codec_wheel` and scaled `pytorch` thresholds).
VLM_PICTURE_SCALE = 0.25
_PRIORITY_LAM = 1.0

_WHEEL_VIDEO_CFG = {
    "preset": "ultrafast",
    "crf": 33,
    "gop": 250,
    "motion_px": 5.0,
    "residual": 1.0,
    "residual_short_side": None,
}
_WHEEL_IMAGE_CFG = {
    "preset": "superfast",
    "crf": 35,
    "gop": 1,
    "motion_px": 4.0,
    "residual": 1.5,
    "residual_short_side": 1024,
}
_PYTORCH_VIDEO_CFG = {
    "motion_px": 5.0,
    "residual": 2.5,
    "residual_short_side": None,
}
_PYTORCH_IMAGE_CFG = {
    "motion_px": 4.0,
    "residual": 4.5,
    "residual_short_side": 1024,
}


def _pause_malloc_graph():
    try:
        from .steering.hooks import pause_malloc_graph_ctx
    except ImportError:
        try:
            from steering.hooks import pause_malloc_graph_ctx
        except ImportError:
            return contextlib.nullcontext()
    return pause_malloc_graph_ctx()


def video_drop_default(height: int, width: int) -> float:
    """Area-linear default drop ratio for video references (`0.66` at 480p -> `0.70` at 768p)."""
    area = min(max(int(height) * int(width), DROP_AREA_MIN), DROP_AREA_HIGH)
    t = (area - DROP_AREA_LOW) / (DROP_AREA_HIGH - DROP_AREA_LOW)
    return VIDEO_DROP_LOW * (1.0 - t) + VIDEO_DROP_HIGH * t


def frame_groups(num_frames: int, grid: tuple[int, int] = MINIMAX_H3_GRID) -> list[int]:
    """Start frame indices of each H3 Video VAE latent temporal step (`[0, 1, 5, 9, 13, 17, ...]`)."""
    t = int(num_frames)
    if t <= 0:
        raise ValueError(f"num_frames must be positive, got {num_frames!r}")
    steps_per_clip, clip_frames = grid
    group_frames = max(1, (clip_frames - 1) // steps_per_clip)
    starts: list[int] = []
    for base in range(0, t, clip_frames):
        starts.append(base)
        for s in range(base + 1, min(base + clip_frames, t), group_frames):
            starts.append(s)
    return starts


def to_rgb24(frames: torch.Tensor) -> torch.Tensor:
    """Normalize `[H, W, C]` or `[T, H, W, C]` tensor to contiguous CPU `uint8` `[T, H, W, 3]`."""
    x = frames.detach().cpu()
    if x.ndim == 3:
        x = x.unsqueeze(0)
    if x.ndim != 4 or x.shape[-1] < 3:
        raise ValueError(f"Expected [T, H, W, 3+] visual tensor, got shape {tuple(x.shape)}")
    x = x[..., :3]
    if x.dtype == torch.uint8:
        return x.contiguous()
    if not x.is_floating_point():
        return x.clamp(0, 255).to(torch.uint8).contiguous()
    return (x.float().clamp(0.0, 1.0) * 255.0 + 0.5).to(torch.uint8).contiguous()


def _pad_multiple(x_nchw: torch.Tensor, mult: int) -> tuple[torch.Tensor, int, int]:
    """Pad `[N, C, H, W]` with replicate padding up to `mult` multiples."""
    h, w = int(x_nchw.shape[-2]), int(x_nchw.shape[-1])
    pad_h = (-h) % mult
    pad_w = (-w) % mult
    if pad_h or pad_w:
        x_nchw = F.pad(x_nchw, (0, pad_w, 0, pad_h), mode="replicate")
    return x_nchw, h + pad_h, w + pad_w


def _reduce_groups_max(mb_tensor: torch.Tensor, starts: list[int]) -> torch.Tensor:
    """Max-reduce `[T, H_tok, W_tok]` over `frame_groups` starts -> `[T', H_tok, W_tok]`."""
    t = int(mb_tensor.shape[0])
    ends = [*starts[1:], t]
    slices = [mb_tensor[s:e].amax(dim=0) for s, e in zip(starts, ends)]
    return torch.stack(slices, dim=0)


@torch.no_grad()
def _signals_pytorch(
    rgb: torch.Tensor,
    kind: str,
    grid: tuple[int, int] = MINIMAX_H3_GRID,
    token_px: int = TOKEN_PX,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch 16x16 intra-prediction residual + vectorized block-match motion `[T', H32, W32]`."""
    t, _, _, _ = rgb.shape
    # BT.601 luma in [0, 255]
    nchw = rgb.permute(0, 3, 1, 2).float()
    nchw, ph, pw = _pad_multiple(nchw, token_px)
    y = 0.299 * nchw[:, 0] + 0.587 * nchw[:, 1] + 0.114 * nchw[:, 2]  # [T, ph, pw]

    h16, w16 = ph // 16, pw // 16
    mb = y.reshape(t, h16, 16, w16, 16).permute(0, 1, 3, 2, 4)  # [T, h16, w16, 16, 16]
    pred_dc = mb.mean(dim=(-2, -1), keepdim=True)
    pred_h = mb.mean(dim=-1, keepdim=True)
    pred_v = mb.mean(dim=-2, keepdim=True)
    intra_res = torch.minimum(
        torch.minimum((mb - pred_dc).abs().mean(dim=(-2, -1)), (mb - pred_h).abs().mean(dim=(-2, -1))),
        (mb - pred_v).abs().mean(dim=(-2, -1)),
    )  # [T, h16, w16]

    motion_mb = torch.zeros_like(intra_res)
    res_mb = intra_res.clone()

    if t > 1 and kind == "video":
        # 2x downsampled coarse block match (`8x8` blocks, radius +-6 -> +-12 px at full res)
        y_half = F.avg_pool2d(y.unsqueeze(1), kernel_size=2, stride=2).squeeze(1)  # [T, ph//2, pw//2]
        hh, ww = int(y_half.shape[1]), int(y_half.shape[2])
        pad = 6
        prev_pad = F.pad(y_half[:-1].unsqueeze(1), (pad, pad, pad, pad), mode="replicate").squeeze(1)
        cur = y_half[1:]
        offsets = (-6, -3, 0, 3, 6)
        maes = []
        dists = []
        for dy in offsets:
            for dx in offsets:
                shifted = prev_pad[:, pad + dy : pad + dy + hh, pad + dx : pad + dx + ww]
                diff = (cur - shifted).abs().reshape(t - 1, h16, 8, w16, 8).mean(dim=(2, 4))
                maes.append(diff)
                dists.append(math.hypot(dx * 2.0, dy * 2.0))
        mae_stack = torch.stack(maes, dim=0)  # [K, T-1, h16, w16]
        best_mae, best_idx = mae_stack.min(dim=0)
        zero_idx = offsets.index(0) * len(offsets) + offsets.index(0)
        zero_mae = mae_stack[zero_idx]
        dist_tbl = torch.tensor(dists, dtype=torch.float32)
        mv = dist_tbl[best_idx]
        # Skip deadzone: if zero-motion is within 0.5 luma MAE, treat as stationary/skip
        stationary = zero_mae <= (best_mae + 0.5)
        mv = torch.where(stationary, torch.zeros_like(mv), mv)

        # Clip anchors (0, 17, 34, ...) stay intra-only like Video VAE clip boundaries
        clip_frames = grid[1]
        for ti in range(1, t):
            if ti % clip_frames == 0:
                continue
            motion_mb[ti] = mv[ti - 1]
            res_mb[ti] = torch.minimum(intra_res[ti], best_mae[ti - 1])

    n_blk = token_px // 16
    ht, wt = ph // token_px, pw // token_px
    motion_tok = motion_mb.reshape(t, ht, n_blk, wt, n_blk).amax(dim=(2, 4))
    res_tok = res_mb.reshape(t, ht, n_blk, wt, n_blk).amax(dim=(2, 4))

    if t == 1:
        return motion_tok, res_tok
    starts = frame_groups(t, grid)
    return _reduce_groups_max(motion_tok, starts), _reduce_groups_max(res_tok, starts)


def codec_wheel_available() -> bool:
    return importlib.util.find_spec("codecopsd_codec") is not None and importlib.util.find_spec("imageio_ffmpeg") is not None


def _signals_codec_wheel(
    rgb: torch.Tensor,
    kind: str,
    grid: tuple[int, int] = MINIMAX_H3_GRID,
    token_px: int = TOKEN_PX,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Optional training-matched signal extractor using `codecopsd_codec.read` + x264."""
    try:
        from codecopsd_codec import read as codec_read
    except ImportError as exc:
        raise ImportError(
            "prune_backend='codec_wheel' requires optional package 'codecopsd-codec'; "
            "switch to prune_backend='pytorch' or install codecopsd-codec."
        ) from exc
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise ImportError(
            "prune_backend='codec_wheel' requires 'imageio-ffmpeg'; "
            "switch to prune_backend='pytorch' or install imageio-ffmpeg."
        ) from exc

    t, h, w, _ = rgb.shape
    if h % token_px != 0 or w % token_px != 0:
        nchw = rgb.permute(0, 3, 1, 2).float()
        nchw, h, w = _pad_multiple(nchw, token_px)
        rgb = nchw.permute(0, 2, 3, 1).clamp(0, 255).to(torch.uint8).contiguous()

    cfg = _WHEEL_VIDEO_CFG if kind == "video" else _WHEEL_IMAGE_CFG
    gop = cfg["gop"]
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "condition.mp4")
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{w}x{h}", "-r", "16", "-i", "-", "-an",
                "-c:v", "libx264", "-preset", cfg["preset"], "-crf", str(cfg["crf"]),
                "-g", str(gop), "-threads", str(max(1, (h + 15) // 16 // 2)),
                "-pix_fmt", "yuv444p",
                "-x264-params", f"keyint={gop}:min-keyint={gop}:scenecut=0:bframes=0:ref=1:aq-mode=0",
                path,
            ],
            input=memoryview(rgb.numpy()).cast("B"),
            check=True,
        )
        signals = codec_read(path, t, h, w, 4)

    motion_np, res_np, skip_np = (
        np.frombuffer(b, d).reshape(t, h // 16, w // 16)
        for b, d in zip(signals, (np.int32, np.int32, np.uint8))
    )
    coded = skip_np == 0
    n_blk = token_px // 16
    ht, wt = h // token_px, w // token_px
    groups = frame_groups(t, grid)
    motion_tok = np.maximum.reduceat(
        (motion_np * coded).reshape(t, ht, n_blk, wt, n_blk).max((2, 4)), groups
    )
    res_tok = np.maximum.reduceat(
        (res_np * coded).reshape(t, ht, n_blk, wt, n_blk).sum((2, 4)), groups
    )
    return (
        torch.sqrt(torch.from_numpy(motion_tok.astype(np.float32))),
        torch.from_numpy(res_tok.astype(np.float32) / np.float32(token_px * token_px)),
    )


def extract_signals(
    rgb_uint8: torch.Tensor,
    kind: str,
    *,
    grid: tuple[int, int] = MINIMAX_H3_GRID,
    backend: str = "pytorch",
    token_px: int = TOKEN_PX,
) -> tuple[torch.Tensor, torch.Tensor]:
    if backend == "pytorch":
        return _signals_pytorch(rgb_uint8, kind, grid=grid, token_px=token_px)
    if backend == "codec_wheel":
        return _signals_codec_wheel(rgb_uint8, kind, grid=grid, token_px=token_px)
    raise ValueError(f"Unknown prune backend {backend!r}; expected one of {PRUNE_BACKENDS}")


def _threshold(motion: torch.Tensor, res: torch.Tensor, cfg: dict[str, Any], h: int, w: int, scale: float = 1.0) -> torch.Tensor:
    motion_px = float(cfg["motion_px"]) * float(scale)
    residual = float(cfg["residual"]) * float(scale)
    s0 = cfg.get("residual_short_side")
    if s0 is not None:
        residual *= (float(s0) / max(float(s0), float(min(h, w)))) ** 0.5
    m_thr = motion_px * ((float(h) * float(w) / (480.0 * 640.0)) ** 0.5)
    return (motion >= m_thr) | (res > residual)


def _rank(x: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
    out = torch.zeros(x.numel(), dtype=torch.float32)
    vals = x.reshape(-1).float()
    if valid is not None:
        v = valid.reshape(-1).bool()
        if int(v.sum().item()) <= 1:
            return out.reshape(x.shape)
        sub = vals[v]
        if bool(sub.max() == sub.min()):
            return out.reshape(x.shape)
        sorted_vals, order = torch.sort(sub)
        _, counts = torch.unique_consecutive(sorted_vals, return_counts=True)
        mean_rank = torch.repeat_interleave(torch.cumsum(counts, 0) - counts + (counts - 1) / 2.0, counts)
        ranks = torch.empty_like(mean_rank)
        ranks[order] = mean_rank
        out[v] = ranks / float(sub.numel() - 1)
        return out.reshape(x.shape)
    if vals.numel() <= 1 or bool(vals.max() == vals.min()):
        return out.reshape(x.shape)
    sorted_vals, order = torch.sort(vals)
    _, counts = torch.unique_consecutive(sorted_vals, return_counts=True)
    mean_rank = torch.repeat_interleave(torch.cumsum(counts, 0) - counts + (counts - 1) / 2.0, counts)
    ranks = torch.empty_like(mean_rank)
    ranks[order] = mean_rank
    out = ranks / float(vals.numel() - 1)
    return out.reshape(x.shape)


def _top_k(score: torch.Tensor, k: int, valid: torch.Tensor | None = None) -> torch.Tensor:
    keep = torch.zeros(score.numel(), dtype=torch.bool)
    flat = score.reshape(-1).float()
    if valid is not None:
        v = valid.reshape(-1).bool()
        n_valid = int(v.sum().item())
        if n_valid == 0:
            return keep.reshape(score.shape)
        k = min(int(k), n_valid)
        flat = flat.masked_fill(~v, float("-inf"))
    keep[torch.argsort(flat, descending=True, stable=True)[:k]] = True
    return keep.reshape(score.shape)


def _priority_drop(
    motion: torch.Tensor,
    res: torch.Tensor,
    drop: float,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    score = _rank(res, valid) * (1.0 + _PRIORITY_LAM * _rank(motion, valid))
    return _top_k(score, max(1, round((1.0 - float(drop)) * motion.numel())), valid=valid)


def _fallback_index(score: torch.Tensor, valid: torch.Tensor | None = None) -> int:
    """Pick the highest-scoring valid flat index (first True on ties), or 0 if none valid."""
    flat = score.reshape(-1).float()
    if valid is not None:
        v = valid.reshape(-1).bool()
        if bool(v.any()):
            return int(torch.argmax(flat.masked_fill(~v, float("-inf"))).item())
    return 0


def _or_resize(keep_2d: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Boolean OR-pool / repeat `keep_2d` `[H_in, W_in]` -> `[height, width]`."""
    def _spans(n_out: int, n_in: int) -> list[tuple[int, int]]:
        return [(i * n_in // n_out, max(-(-(i + 1) * n_in // n_out), i * n_in // n_out + 1)) for i in range(n_out)]

    k = keep_2d.bool().cpu()
    rows = torch.stack([k[lo:hi].any(dim=0) for lo, hi in _spans(height, int(k.shape[0]))], dim=0)
    return torch.stack([rows[:, lo:hi].any(dim=1) for lo, hi in _spans(width, int(k.shape[1]))], dim=1)


def _normalize_mask_3d(mask: torch.Tensor, *, name: str = "keep_mask") -> torch.Tensor:
    """Normalize a 2D/3D/4D ComfyUI MASK tensor to `[T, H, W]` on CPU without corrupting temporal dims."""
    m = mask.detach().cpu()
    if m.ndim == 2:
        return m.unsqueeze(0)
    if m.ndim == 3:
        return m
    if m.ndim == 4:
        if m.shape[-1] == 1:
            return m.squeeze(-1)  # [T, H, W, 1] -> [T, H, W]
        if m.shape[1] == 1:
            return m.squeeze(1)   # [T, 1, H, W] -> [T, H, W]
        if m.shape[0] == 1:
            return m.squeeze(0)   # [1, T, H, W] -> [T, H, W]
        raise ValueError(
            f"{name} 4D tensor must have a singleton dim in [T, H, W, 1], [T, 1, H, W], "
            f"or [1, T, H, W], got shape {tuple(mask.shape)}"
        )
    raise ValueError(f"{name} must be 2D/3D/4D, got shape {tuple(mask.shape)}")


def pool_keep_mask_to_tokens(
    keep_mask: torch.Tensor,
    target_shape: tuple[int, int, int],
    *,
    grid: tuple[int, int] = MINIMAX_H3_GRID,
) -> torch.Tensor:
    """Convert a ComfyUI `MASK` (`[H, W]`, `[1, H, W]`, `[T, H, W]`, or 4D singleton) to `[T', H_tok, W_tok]` bool."""
    m = _normalize_mask_3d(keep_mask, name="keep_mask")
    t_tok, h_tok, w_tok = target_shape
    b_t = m > 0.5
    if b_t.shape[0] == 1 and t_tok > 1:
        frame_bool = _or_resize(b_t[0], h_tok, w_tok)
        return frame_bool.unsqueeze(0).expand(t_tok, -1, -1).clone()
    if b_t.shape[0] != t_tok:
        starts = frame_groups(int(b_t.shape[0]), grid)
        b_t = _reduce_groups_max(b_t, starts)
        if b_t.shape[0] < t_tok:
            pad_n = t_tok - int(b_t.shape[0])
            b_t = torch.cat([b_t, b_t[-1:].expand(pad_n, -1, -1)], dim=0)
        elif b_t.shape[0] > t_tok:
            b_t = b_t[:t_tok]
    return torch.stack([_or_resize(b_t[ti], h_tok, w_tok) for ti in range(t_tok)], dim=0)


@dataclass(frozen=True)
class PruneMasks:
    """Boolean keep masks `[T', H_tok, W_tok]` on CPU."""

    dit_keep: torch.Tensor
    vlm_keep: torch.Tensor | None = None


def compute_prune_masks(
    condition: torch.Tensor,
    *,
    kind: str = "video",
    mode: str = "default",
    drop_rate: float | None = None,
    vlm_drop: bool = True,
    backend: str = "pytorch",
    out_height: int = 768,
    out_width: int = 1344,
    keep_mask: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
    grid: tuple[int, int] = MINIMAX_H3_GRID,
) -> PruneMasks | None:
    """Compute DiT and optional Qwen3-VL keep masks for a still or video reference."""
    if mode not in PRUNE_MODES and mode != "keep":
        raise ValueError(f"Unknown prune mode {mode!r}; expected one of {PRUNE_MODES}")
    if mode in ("off", "keep"):
        return None

    rgb = to_rgb24(condition)
    t, h, w, _ = rgb.shape
    eff_kind = "image" if t == 1 else kind
    if backend == "codec_wheel":
        cfg = _WHEEL_VIDEO_CFG if eff_kind == "video" else _WHEEL_IMAGE_CFG
    else:
        cfg = _PYTORCH_VIDEO_CFG if eff_kind == "video" else _PYTORCH_IMAGE_CFG

    motion, res = extract_signals(rgb, eff_kind, grid=grid, backend=backend)
    floor = _threshold(motion, res, cfg, h, w)

    # Compute spatial/spatio-temporal masks BEFORE priority ranking so high-residual
    # invalid regions (`~valid_tok`) never evict valid tokens from the `(1 - drop)` budget.
    keep_tok: torch.Tensor | None = None
    if keep_mask is not None:
        keep_tok = pool_keep_mask_to_tokens(keep_mask, tuple(floor.shape), grid=grid)

    valid_tok: torch.Tensor | None = None
    if valid_mask is not None:
        valid_tok = pool_keep_mask_to_tokens(valid_mask, tuple(floor.shape), grid=grid)
        if keep_tok is not None:
            valid_tok = valid_tok | keep_tok

    if mode == "threshold":
        dit_keep = floor
    elif mode == "priority":
        raw_drop = float(drop_rate if drop_rate is not None else (video_drop_default(out_height, out_width) if t > 1 else 0.5))
        drop = raw_drop / 100.0 if raw_drop > 1.0 else raw_drop
        if not 0.0 < drop < 1.0:
            raise ValueError(f"drop_rate must be in (0, 1) or (0, 100), got {drop_rate!r}")
        if t > 1:
            dit_keep = _priority_drop(motion, res, drop, valid=valid_tok)
        else:
            dit_keep = _top_k(
                _rank(res, valid_tok),
                max(1, round((1.0 - drop) * res.numel())),
                valid=valid_tok,
            )
    else:  # "default"
        if t > 1:
            drop = video_drop_default(out_height, out_width)
            eff_floor = (floor & valid_tok) if valid_tok is not None else floor
            if 1.0 - float(eff_floor.float().mean()) >= drop:
                dit_keep = eff_floor
            else:
                dit_keep = _priority_drop(motion, res, drop, valid=valid_tok)
        else:
            dit_keep = floor

    if keep_tok is not None:
        dit_keep = dit_keep | keep_tok
    if valid_tok is not None:
        dit_keep = dit_keep & valid_tok

    fallback_idx = _fallback_index(res.float() + motion.float(), valid_tok)
    if not bool(dit_keep.any()):
        dit_keep = dit_keep.clone()
        dit_keep.view(-1)[fallback_idx] = True

    vlm_keep = None
    if vlm_drop:
        if t > 1:
            vlm_keep = dit_keep.clone()
        else:
            vlm_keep = _threshold(motion, res, cfg, h, w, scale=VLM_PICTURE_SCALE) | dit_keep
            if valid_tok is not None:
                vlm_keep = vlm_keep & valid_tok
            if not bool(vlm_keep.any()):
                vlm_keep = vlm_keep.clone()
                vlm_keep.view(-1)[fallback_idx] = True

    return PruneMasks(dit_keep=dit_keep.cpu(), vlm_keep=vlm_keep.cpu() if vlm_keep is not None else None)


def submit_prune(executor, condition: torch.Tensor, **kwargs):
    """Run `compute_prune_masks` on `executor` (overlapping CPU work with GPU VAE encode)."""
    rgb = to_rgb24(condition)
    kw = dict(kwargs)
    for key in ("keep_mask", "valid_mask"):
        val = kw.get(key)
        if isinstance(val, torch.Tensor):
            kw[key] = val.detach().cpu()
    return executor.submit(compute_prune_masks, rgb, **kw)


def _sampled_frames(num_frames: int, fps: int = FPS, sample_fps: int = VLM_FPS) -> list[int]:
    step, at, out = fps / float(sample_fps), 0.0, []
    while round(at) < num_frames:
        idx = round(at)
        if not out or idx > out[-1]:
            out.append(idx)
        at += step
    return out


def vision_tokens_for_item(
    kind: str,
    vlm_keep: torch.Tensor | None,
    block_grids: list[tuple[int, int]],
    *,
    num_frames: int = 1,
    merge: int = 2,
    pairs: int = 2,
    grid: tuple[int, int] = MINIMAX_H3_GRID,
) -> torch.Tensor:
    """Flatten `[T', H_tok, W_tok]` keep mask onto Qwen3-VL vision block token order."""
    if vlm_keep is None:
        total = sum((int(gh) // merge) * (int(gw) // merge) for gh, gw in block_grids)
        return torch.ones(total, dtype=torch.bool)
    keep = vlm_keep.bool().cpu()
    if kind == "image":
        if len(block_grids) != 1:
            raise ValueError(f"Expected 1 vision block for image ref, got {len(block_grids)}")
        gh, gw = block_grids[0]
        m = _or_resize(keep[0], int(gh) // merge, int(gw) // merge).reshape(-1)
        if m.numel() > 0 and not bool(m.any()):
            m = m.clone()
            m[0] = True
        return m
    starts = frame_groups(num_frames, grid)
    token_frame = [sum(s <= f for s in starts) - 1 for f in range(num_frames)]
    picked = _sampled_frames(num_frames, FPS, VLM_FPS)
    out = []
    for b, (gh, gw) in enumerate(block_grids):
        first = 0 if b == 0 else picked[b * pairs - 1] + 1
        last = picked[min((b + 1) * pairs, len(picked)) - 1]
        frames_b = sorted({token_frame[f] for f in range(first, last + 1)})
        pooled = keep[frames_b].any(dim=0)
        m = _or_resize(pooled, int(gh) // merge, int(gw) // merge).reshape(-1)
        if m.numel() > 0 and not bool(m.any()):
            m = m.clone()
            m[0] = True
        out.append(m)
    return torch.cat(out) if out else torch.ones(0, dtype=torch.bool)


class PruneRefEntry:
    """Weak-referenceable CPU-only pruning payload attached to `ref_block['codec_prune']`."""

    def __init__(
        self,
        keep: torch.Tensor,
        *,
        n_kept: int | None = None,
        n_total: int | None = None,
        text_rows: torch.Tensor | None = None,
    ):
        k = keep.bool().cpu().reshape(-1)
        if not bool(k.any()):
            k = k.clone()
            k[0] = True
        self.keep = k
        self.n_total = int(k.numel()) if n_total is None else int(n_total)
        self.n_kept = int(k.sum().item()) if n_kept is None else int(n_kept)
        self.text_rows = text_rows.bool().cpu().reshape(-1) if text_rows is not None else None

    def with_text_rows(self, text_rows: torch.Tensor | None) -> PruneRefEntry:
        return PruneRefEntry(
            self.keep,
            n_kept=self.n_kept,
            n_total=self.n_total,
            text_rows=text_rows,
        )


def attach_text_rows_to_refs(
    ref_blocks: list[dict[str, Any]],
    text_rows: torch.Tensor | None,
) -> list[dict[str, Any]]:
    """Return shallow-copied `ref_blocks` carrying `text_rows` without mutating cached inputs."""
    if text_rows is None or not ref_blocks:
        return ref_blocks
    out = [dict(b) for b in ref_blocks]
    for blk in out:
        entry = blk.get("codec_prune")
        if isinstance(entry, PruneRefEntry):
            blk["codec_prune"] = entry.with_text_rows(text_rows)
            return out
    out[0]["codec_prune_text_rows"] = text_rows.bool().cpu().reshape(-1)
    return out


class _PrunedLayout:
    """Duck-typed `PackedLayout` holding pruned rows and original 3D MM-RoPE positions."""

    pass


_LAYOUT_CACHE: weakref.WeakKeyDictionary[PruneRefEntry, dict[Any, _PrunedLayout]] = weakref.WeakKeyDictionary()


def _extract_prune_info(payload: dict[str, Any]) -> tuple[torch.Tensor | None, list[PruneRefEntry | None]] | None:
    refs = payload.get("refs") or ()
    text_rows = payload.get("codec_prune_text_rows")
    entries: list[PruneRefEntry | None] = []
    any_keep = False
    for r in refs:
        if not isinstance(r, dict):
            continue
        tr = r.get("codec_prune_text_rows")
        if tr is not None and text_rows is None:
            text_rows = tr
        entry = r.get("codec_prune")
        if isinstance(entry, PruneRefEntry):
            if entry.text_rows is not None and text_rows is None:
                text_rows = entry.text_rows
        if r.get("kind") in ("image", "video", "video_audio"):
            if isinstance(entry, PruneRefEntry):
                entries.append(entry)
                any_keep = True
            else:
                entries.append(None)
    if not any_keep and text_rows is None:
        return None
    return text_rows, entries


def rebase_layout_text(layout: Any, new_text_len: int) -> Any:
    """Re-base a `PackedLayout` or `_PrunedLayout` to a new leading text length, preserving 3D RoPE.

    Refuses layouts whose `vlm_drop=True` `text_rows` were already applied when `new_text_len`
    differs from the kept text span, because rewritten context tokens cannot map to the original
    dropped Qwen vision positions.
    """
    if layout is None or not (
        hasattr(layout, "segments")
        and hasattr(layout, "position_ids")
        and hasattr(layout, "img_pos")
        and hasattr(layout, "audio_pos")
        and hasattr(layout, "signature")
    ):
        return layout
    segs = list(layout.segments)
    if not segs or segs[0][2] != "text":
        return layout
    old_start, old_end, _ = segs[0]
    old_text_len = int(old_end) - int(old_start)
    target_len = int(new_text_len)
    if target_len == old_text_len:
        return layout
    if getattr(layout, "_codec_prune_text_applied", False) or getattr(layout, "text_rows", None) is not None:
        raise ValueError(
            f"Cannot re-base vlm_drop layout text span ({old_text_len} -> {target_len}): "
            "vlm_drop=True text_rows conflict with a rewritten DiT context of different length."
        )
    delta = target_len - old_text_len
    pos_ids = layout.position_ids
    text_pos = torch.zeros((target_len, pos_ids.shape[1]), dtype=pos_ids.dtype, device=pos_ids.device)
    text_pos[:, 0] = torch.arange(target_len, dtype=pos_ids.dtype, device=pos_ids.device)
    tail_pos = pos_ids[int(old_end) :].clone()
    if tail_pos.numel() > 0:
        tail_pos[:, 0] += float(delta)

    out = copy.copy(layout)
    out.seq_len = int(layout.seq_len) + delta
    out.position_ids = torch.cat([text_pos, tail_pos], dim=0)
    out.img_pos = layout.img_pos + delta
    out.audio_pos = layout.audio_pos + delta
    out.segments = [(0, target_len, "text")] + [
        (int(a) + delta, int(b) + delta, str(k)) for a, b, k in segs[1:]
    ]
    out.signature = (target_len,) + tuple(layout.signature[1:])
    if hasattr(layout, "full_seq_len"):
        out.full_seq_len = int(layout.full_seq_len) + delta
    return out


def pruned_layout(
    text_len_kept: int,
    latent_t: int,
    lat_h: int,
    lat_w: int,
    audio_t: int,
    keyframes: Any,
    refs: Any,
    text_rows: torch.Tensor | None,
    ref_entries: list[PruneRefEntry | None],
    base_layout: Any = None,
) -> _PrunedLayout:
    """Build a `_PrunedLayout` keeping only unpruned ref rows at their original 3D RoPE positions."""
    target_sig = (int(text_len_kept), int(latent_t), int(lat_h), int(lat_w), int(audio_t))
    base_sig = getattr(base_layout, "signature", None) if base_layout is not None else None
    if (
        base_layout is not None
        and not isinstance(base_layout, _PrunedLayout)
        and hasattr(base_layout, "segments")
        and hasattr(base_layout, "position_ids")
        and hasattr(base_layout, "img_pos")
        and hasattr(base_layout, "audio_pos")
        and (base_sig is None or tuple(base_sig) == target_sig)
    ):
        base = base_layout
    else:
        base = mm_h3.PackedLayout(
            text_len_kept, latent_t, lat_h, lat_w, audio_t, keyframes=keyframes, refs=refs
        )

    pos_ids = base.position_ids
    already_applied = bool(getattr(base, "_codec_prune_text_applied", False))
    if text_rows is not None and not already_applied:
        full_text = int(text_rows.numel())
        kept_text = int(text_rows.sum().item())
        if kept_text != int(text_len_kept):
            raise ValueError(
                f"vlm_drop text_rows kept {kept_text} tokens, but DiT context has {text_len_kept}"
            )
        delta_t = float(full_text - kept_text)
        if delta_t != 0.0 and base.segments and base.segments[0][2] == "text":
            t_end = int(base.segments[0][1])
            pos_ids = pos_ids.clone()
            pos_ids[:t_end, 0] = torch.arange(full_text, dtype=pos_ids.dtype)[text_rows]
            pos_ids[:t_end, 1:] = 0.0
            pos_ids[t_end:, 0] += delta_t

    keep = torch.ones(base.seq_len, dtype=torch.bool)
    segments: list[tuple[str, int]] = []
    ref_i = 0
    for a, b, kind in base.segments:
        if kind == "ref_img":
            entry = ref_entries[ref_i] if ref_i < len(ref_entries) else None
            ref_i += 1
            if entry is not None:
                if entry.keep.numel() != b - a:
                    raise ValueError(
                        f"Prune mask length {entry.keep.numel()} does not match ref_img segment of {b - a} rows"
                    )
                keep[a:b] = entry.keep
        segments.append((kind, int(keep[a:b].sum().item())))

    lay = _PrunedLayout()
    lay.seq_len = int(keep.sum().item())
    lay.position_ids = pos_ids[keep]
    img_keep = keep[base.img_pos]
    aud_keep = keep[base.audio_pos]
    new_index = torch.cumsum(keep.long(), 0) - 1
    lay.img_pos = new_index[base.img_pos[img_keep]]
    lay.img_update = base.img_update[img_keep]
    lay.audio_pos = new_index[base.audio_pos[aud_keep]]
    lay.audio_update = base.audio_update[aud_keep]
    lay.signature = target_sig
    off = 0
    seg_abs: list[tuple[int, int, str]] = []
    for kind, n in segments:
        seg_abs.append((off, off + n, kind))
        off += n
    lay.segments = seg_abs
    lay.full_seq_len = int(base.seq_len)
    lay.cond_keep = img_keep[~base.img_update]
    lay.text_rows = text_rows
    lay._codec_prune_text_applied = bool(already_applied or text_rows is not None)
    return lay


def _step_in_window(transformer_options: dict[str, Any], timestep: Any, start_percent: float, end_percent: float) -> bool:
    try:
        from .steering.hooks import step_in_window
    except ImportError:
        from steering.hooks import step_in_window
    return step_in_window(transformer_options, timestep, start_percent, end_percent)


class DropWrapper:
    """`WrappersMP.DIFFUSION_MODEL` wrapper dropping pruned `ref_img` tokens at DiT entry."""

    def __init__(self, start_percent: float = 0.0, end_percent: float = 1.0):
        self.start_percent = float(start_percent)
        self.end_percent = float(end_percent)

    def __call__(self, executor, x, timestep, context, transformer_options, minimax_payload=None, **kwargs):
        payload = minimax_payload or {}
        info = _extract_prune_info(payload)
        if info is None:
            return executor(x, timestep, context, transformer_options, minimax_payload=minimax_payload, **kwargs)

        text_rows, entries = info
        if (self.start_percent, self.end_percent) != (0.0, 1.0):
            if text_rows is not None:
                raise ValueError(
                    "MiniMaxH3PruneReferences: step-windowed pruning (start_percent/end_percent) "
                    "requires vlm_drop=False on the encode node, because vlm_drop=True already "
                    "dropped Qwen vision tokens at encode time."
                )
            if not _step_in_window(transformer_options, timestep, self.start_percent, self.end_percent):
                return executor(
                    x, timestep, context, transformer_options, minimax_payload=minimax_payload, **kwargs
                )

        is_av = isinstance(x, (list, tuple))
        video_x = x[0] if is_av else x
        audio_t = int(x[1].shape[-1]) if is_av else 0
        lat_t = int(video_x.shape[2])
        lat_h = (int(video_x.shape[3]) + 1) // 2 * 2
        lat_w = (int(video_x.shape[4]) + 1) // 2 * 2
        text_len_kept = int(context.shape[1])

        base_layout = payload.get("layout")
        base_segs = tuple(getattr(base_layout, "segments", ())) if base_layout is not None else ()
        base_pos = getattr(base_layout, "position_ids", None) if base_layout is not None else None
        base_tail_t = float(base_pos[-1, 0]) if (torch.is_tensor(base_pos) and base_pos.numel() > 0) else 0.0
        cache_owner = next((e for e in entries if e is not None), None)
        cache_key = (
            text_len_kept,
            lat_t,
            lat_h,
            lat_w,
            audio_t,
            base_segs,
            base_tail_t,
            tuple(id(e) for e in entries),
            id(text_rows) if text_rows is not None else 0,
        )

        lay = None
        if cache_owner is not None:
            per_entry = _LAYOUT_CACHE.get(cache_owner)
            if per_entry is not None:
                lay = per_entry.get(cache_key)
        if lay is None:
            lay = pruned_layout(
                text_len_kept,
                lat_t,
                lat_h,
                lat_w,
                audio_t,
                payload.get("keyframes"),
                payload.get("refs"),
                text_rows,
                entries,
                base_layout=base_layout,
            )
            if cache_owner is not None:
                per_entry = _LAYOUT_CACHE.setdefault(cache_owner, {})
                per_entry[cache_key] = lay

        new_payload = dict(payload)
        new_payload["layout"] = lay
        if text_rows is not None:
            new_payload["codec_prune_text_rows"] = text_rows

        with _pause_malloc_graph():
            cond_keep = lay.cond_keep.to(video_x.device)

        model = executor.class_obj
        orig_absent = "_cond_video_rows" not in model.__dict__
        prev_fn = model.__dict__.get("_cond_video_rows")
        type_fn = getattr(type(model), "_cond_video_rows")

        def _pruned_cond_rows(p, device):
            rows = type_fn(model, p, device) if orig_absent else prev_fn(p, device)
            if rows is None:
                return None
            if int(rows.shape[0]) == int(cond_keep.shape[0]):
                return rows[cond_keep]
            parts: list[torch.Tensor] = []
            for kf in p.get("keyframes") or ():
                if isinstance(kf, dict) and kf.get("latent") is not None:
                    z = kf["latent"]
                    t = int(z.shape[2]) if z.ndim == 5 else 1
                    n = t * (int(z.shape[-2]) // 2) * (int(z.shape[-1]) // 2)
                    parts.append(torch.ones(n, dtype=torch.bool))
            for rf in p.get("refs") or ():
                if not isinstance(rf, dict) or "latent" not in rf:
                    continue
                ent = rf.get("codec_prune")
                if isinstance(ent, PruneRefEntry):
                    parts.append(ent.keep)
                else:
                    z = rf["latent"]
                    t = int(z.shape[2]) if z.ndim == 5 else 1
                    n = t * (int(z.shape[-2]) // 2) * (int(z.shape[-1]) // 2)
                    parts.append(torch.ones(n, dtype=torch.bool))
            dyn_keep = torch.cat(parts) if parts else torch.empty(0, dtype=torch.bool)
            if int(dyn_keep.shape[0]) != int(rows.shape[0]):
                raise ValueError(
                    f"DropWrapper._pruned_cond_rows row count mismatch: "
                    f"rows={int(rows.shape[0])}, expected={int(cond_keep.shape[0])}, dynamic={int(dyn_keep.shape[0])}"
                )
            with _pause_malloc_graph():
                return rows[dyn_keep.to(device)]

        model._cond_video_rows = _pruned_cond_rows
        try:
            return executor(x, timestep, context, transformer_options, minimax_payload=new_payload, **kwargs)
        finally:
            if orig_absent:
                model.__dict__.pop("_cond_video_rows", None)
            else:
                model._cond_video_rows = prev_fn


def parse_keep_slots(spec: Any) -> frozenset[int]:
    """Parse 1-based slot numbers like `'1, 3'` into `frozenset({1, 3})`."""
    if not spec:
        return frozenset()
    out: set[int] = set()
    for part in str(spec).replace(";", ",").replace(" ", ",").split(","):
        tok = part.strip()
        if not tok:
            continue
        val = int(tok)
        if val < 1:
            raise ValueError(f"keep_slots entries must be 1-based positive integers, got {val!r}")
        out.add(val)
    return frozenset(out)


def codec_pruning_schema_input(*, include_keep_slots: bool = False):
    """Shared append-only `DynamicCombo` for reference encode nodes (`default='off'`)."""
    def _common(with_drop_rate: bool) -> list[Any]:
        items: list[Any] = []
        if with_drop_rate:
            items.append(
                io.Int.Input(
                    "drop_rate",
                    default=66,
                    min=5,
                    max=95,
                    step=1,
                    tooltip="Percent of tokens to drop per pruned reference (priority mode).",
                )
            )
        items.extend([
            io.Boolean.Input(
                "vlm_drop",
                default=True,
                tooltip=(
                    "Also drop pruned vision tokens inside Qwen3-VL (recommended for 1-pass speed; "
                    "turn off if step-windowing MiniMaxH3PruneReferences)."
                ),
            ),
            io.Combo.Input(
                "prune_backend",
                options=list(PRUNE_BACKENDS),
                default="pytorch",
                tooltip=(
                    "'pytorch' (default): zero-binary pure-PyTorch intra/motion residual. "
                    "'codec_wheel': optional x264 + codecopsd-codec binary reader."
                ),
            ),
        ])
        if include_keep_slots:
            items.append(
                io.String.Input(
                    "keep_slots",
                    default="",
                    tooltip=(
                        "Optional 1-based comma-separated picture slots to leave 100% unpruned "
                        "(e.g. '1' to protect hero <Picture 1> or a Layout-only depth map)."
                    ),
                )
            )
        return items

    return io.DynamicCombo.Input(
        "codec_pruning",
        options=[
            io.DynamicCombo.Option("off", []),
            io.DynamicCombo.Option("default", _common(False)),
            io.DynamicCombo.Option("priority", _common(True)),
            io.DynamicCombo.Option("threshold", _common(False)),
        ],
        optional=True,
        tooltip=(
            "CodecOPSD-style reference token pruning ('off' by default). Drops redundant low-motion/"
            "low-residual reference tokens while preserving 3D MM-RoPE positions; wire "
            "MiniMaxH3PruneReferences on the model chain to drop them in the DiT."
        ),
    )


def parse_codec_pruning(raw: Any) -> tuple[str, int, bool, str, frozenset[int]]:
    """Decode `codec_pruning` DynamicCombo -> `(mode, drop_rate, vlm_drop, backend, keep_slots)`."""
    if raw is None:
        return "off", 66, True, "pytorch", frozenset()
    if isinstance(raw, str):
        mode = raw.strip() or "off"
        if mode not in PRUNE_MODES:
            raise ValueError(f"Unknown codec_pruning mode {mode!r}; expected one of {PRUNE_MODES}")
        return mode, 66, True, "pytorch", frozenset()
    if isinstance(raw, dict):
        mode = str(raw.get("codec_pruning") or "off").strip()
        if mode not in PRUNE_MODES:
            raise ValueError(f"Unknown codec_pruning mode {mode!r}; expected one of {PRUNE_MODES}")
        drop_rate = int(raw.get("drop_rate", 66))
        vlm_drop = bool(raw.get("vlm_drop", True))
        backend = str(raw.get("prune_backend", "pytorch")).strip()
        if backend not in PRUNE_BACKENDS:
            raise ValueError(f"Unknown prune_backend {backend!r}; expected one of {PRUNE_BACKENDS}")
        keep_slots = parse_keep_slots(raw.get("keep_slots", ""))
        return mode, drop_rate, vlm_drop, backend, keep_slots
    raise TypeError(f"Expected string or dict for codec_pruning, got {type(raw).__name__}")


class MiniMaxH3PruneReferences(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3PruneReferences",
            display_name="MiniMax H3 Prune References",
            category="model/conditioning/minimax",
            description=(
                "Drop pruned visual reference tokens (`ref_img`) marked by our encode nodes while "
                "keeping exact 3D MM-RoPE positions. Leaves dynamic VRAM prefetch enabled and composes "
                "with MiniMaxH3Sol, MiniMaxH3ReleaseReferences, steering, and MiniMaxH3LoRABranch(row_scope='ref_img')."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Float.Input(
                    "start_percent",
                    default=0.0,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    optional=True,
                    tooltip=(
                        "Fraction of sampling steps where reference pruning starts (default 0.0). "
                        "Raise above 0.0 (with vlm_drop=False on the encode node) to keep Step 0 unpruned."
                    ),
                ),
                io.Float.Input(
                    "end_percent",
                    default=1.0,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    optional=True,
                    tooltip=(
                        "Fraction of sampling steps where reference pruning stops (default 1.0). "
                        "Lower below 1.0 (with vlm_drop=False on the encode node) to restore full references for final detail steps."
                    ),
                ),
            ],
            outputs=[io.Model.Output(display_name="model")],
        )

    @classmethod
    def execute(cls, model, start_percent=0.0, end_percent=1.0) -> io.NodeOutput:
        sp = float(start_percent)
        ep = float(end_percent)
        if not (0.0 <= sp < ep <= 1.0):
            raise ValueError(f"Require 0.0 <= start_percent < end_percent <= 1.0, got ({sp}, {ep})")
        dm = model.get_model_object("diffusion_model")
        if not hasattr(dm, "blocks") or not hasattr(dm, "rope"):
            raise ValueError("MiniMaxH3PruneReferences requires a MiniMax-H3 diffusion model")
        m = model.clone()
        m.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "h3_codec_prune", DropWrapper(sp, ep))
        return io.NodeOutput(m)

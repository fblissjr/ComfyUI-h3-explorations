"""Shared positive-convex LSE attention surgery for MiniMax H3 DiT (`ARTIC_9` & `±log(m)` clause knobs).

Implements exact multiplicative attention scaling `m >= 0` on any small key subset `K_sub`
(`300` audio keys for `Q_vid -> K_aud`, or `~5–30` text-clause keys for `Q_vid / Q_aud -> K_txt`)
without `O(N^2)` attention masks and without subtraction cancellation at `m = 0`:

  1. Partition keys `K = K_other U K_sub` (`|K_sub| << |K_other|`).
  2. Compute `(O_other, lse_other)` over `K_other` using the fast backend:
       - `sage-fork` rotated INT8-QK / FP8-PV (`return_lse=True`, natural-log LSE via `lse / 1.44269504`)
       - fallback to PyTorch `_scaled_dot_product_flash_attention` (bf16/fp16 CUDA)
       - fallback to exact FP32 math (CPU tests & non-Flash shapes).
  3. Compute exact `(O_sub, lse_sub)` over the tiny `K_sub` slice (`< 0.05 ms`, exact bf16/fp32,
     zero INT8 quantization error on target clause/audio keys).
  4. Merge via strictly positive convex weights in float32:
       alpha = sigmoid(lse_sub + log(m) - lse_other)
       O     = (1 - alpha) * O_other + alpha * O_sub

Properties:
  - `m = 0.0` (`log(m) = -inf`) yields `alpha = 0` -> exact `O_other` (zero cancellation even at p_sub -> 1).
  - `m = 1.0` (`log(m) = 0`) reproduces exact full-sequence softmax attention.
  - `m` broadcasts cleanly across `[B, H, Q]` (per-head `ARTIC_9`, per-stream `Q_vid`/`Q_aud`, or per-time-step ramps).

Two ComfyUI nodes built on this single engine:
  - `MiniMaxH3ArticulationRouter` : reverse `Q_vid -> K_aud` surgical control via Sweep 1D `ARTIC_9` (`9 / 2,800 = 0.32%`).
  - `MiniMaxH3ClauseVolume`       : additive `±log(m)` continuous volume knob & temporal ramp on `Q_vid / Q_aud -> K_txt`.
"""

from __future__ import annotations

import functools
import logging
import math
from collections.abc import Mapping
from typing import Any, Sequence

import torch
from comfy_api.latest import io

from . import hooks as _steer_hooks

logger = logging.getLogger(__name__)

#: Cross-scene invariant Sweep 1D reverse Sound -> Sight articulation core (`9 / 2,800 = 0.32%` heads).
#: Verified causal necessity & sufficiency across unseen frozen speech & frozen drum scenes (2026-12-01).
#: Shares strictly 1 head `(23, 50)` with Track C2's forward `DEFAULT_LIP_SYNC_HEADS`.
DEFAULT_ARTIC_9_HEADS: tuple[tuple[int, int], ...] = (
    (22, 22),
    (23, 50),
    (31, 12),
    (31, 48),
    (32, 16),
    (32, 51),
    (34, 53),
    (40, 21),
    (41, 44),
)

ARTIC_MODES: tuple[str, ...] = (
    "off",
    "preserve_articulation",
    "boost_articulation",
    "mute_articulation",
    "zero_all",
)

LSE_BACKENDS: tuple[str, ...] = ("auto", "sage", "flash", "exact")

#: Minimum key length where sm89 `sageattn_qk_int8_pv_fp8_cuda(..., return_lse=True)` is used.
#: Short key slices (`K_sub`, typically 5..300 tokens) always use exact Flash/SDPA (`< 0.05 ms`, zero INT8 noise).
_SAGE_MIN_KEY_LEN = 256


def _resolve_sage_fn():
    """Return `(fn, kwargs)` for `sage-fork` rotated FP8++ with `return_lse=True`, or `None` if unavailable."""
    try:
        import inspect
        import sageattention as sa

        fn = getattr(sa, "sageattn_qk_int8_pv_fp8_cuda", None)
        if fn is None:
            return None
        params = inspect.signature(fn).parameters
        if "return_lse" not in params:
            return None
        kw: dict[str, Any] = {
            "tensor_layout": "HND",
            "is_causal": False,
            "pv_accum_dtype": "fp32+fp16",
            "smooth_k": False,
            "return_lse": True,
        }
        if "qk_rotate" in params:
            kw["qk_rotate"] = True
        return fn, kw
    except Exception:
        return None


def _exact_lse_bhnd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact reference SDPA returning `(out [B,H,Q,D], lse [B,H,Q] natural-log float32/64)`."""
    work_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    s = (float(q.shape[-1]) ** -0.5) if scale is None else float(scale)
    scores = torch.matmul(q.to(work_dtype), k.to(work_dtype).transpose(-2, -1)) * s
    lse = torch.logsumexp(scores, dim=-1)
    probs = torch.exp(scores - lse.unsqueeze(-1))
    out = torch.matmul(probs, v.to(work_dtype)).to(q.dtype)
    lse_out = lse if q.dtype == torch.float64 else lse.to(torch.float32)
    return out, lse_out


def lse_attention_bhnd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    backend: str = "auto",
    scale: float | None = None,
    sage_bundle: tuple[Any, dict[str, Any]] | None = None,
    allow_sage: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run attention in BHND layout and return `(out, lse_natural_log)` via `sage-fork` -> Flash -> Exact."""
    if backend not in LSE_BACKENDS:
        raise ValueError(f"backend must be one of {LSE_BACKENDS}, got {backend!r}")

    is_cuda_bf16 = q.device.type == "cuda" and q.dtype in (torch.bfloat16, torch.float16)
    hd = int(q.shape[-1])
    k_len = int(k.shape[2])

    # 1. Fast sm89 rotated INT8-QK / FP8-PV path (`SageAttention-ada` return_lse=True, natural-log LSE)
    if (
        allow_sage
        and backend in ("auto", "sage")
        and is_cuda_bf16
        and hd <= 128
        and k_len >= _SAGE_MIN_KEY_LEN
    ):
        sb = sage_bundle if sage_bundle is not None else _resolve_sage_fn()
        if sb is not None:
            fn, kw = sb
            try:
                call_kw = dict(kw)
                if scale is not None:
                    call_kw["sm_scale"] = float(scale)
                out, lse = fn(q.contiguous(), k.contiguous(), v.contiguous(), **call_kw)
                return out, lse.to(torch.float32)
            except Exception as exc:
                if backend == "sage":
                    raise
                logger.warning("[h3-lse] sage return_lse failed (%s: %s); falling back to FlashAttention", type(exc).__name__, exc)

    # 2. Exact PyTorch FlashAttention (CUDA bf16/fp16, natural-log LSE)
    if backend in ("auto", "sage", "flash") and is_cuda_bf16 and hd <= 256:
        o, lse = torch.ops.aten._scaled_dot_product_flash_attention(
            q.contiguous(), k.contiguous(), v.contiguous(), 0.0, False, False, scale=scale
        )[:2]
        return o, lse.to(torch.float32)

    # 3. Exact reference math (CPU tests, fp32/fp64, or backend="exact")
    return _exact_lse_bhnd(q, k, v, scale=scale)


def positive_convex_lse_merge(
    o_other: torch.Tensor,
    lse_other: torch.Tensor,
    o_sub: torch.Tensor,
    lse_sub: torch.Tensor,
    log_m: torch.Tensor | float,
) -> torch.Tensor:
    """Merge `(O_other, lse_other)` and `(O_sub, lse_sub)` scaled by `m = exp(log_m)` via positive convex sum.

    Handles `log_m = -inf` (`m = 0.0`) cleanly: `sigmoid(-inf) == 0.0 -> O_other` with zero NaN / cancellation.
    """
    work_dtype = torch.float64 if o_other.dtype == torch.float64 else torch.float32
    lo = lse_other.to(work_dtype)
    ls = lse_sub.to(work_dtype)
    if isinstance(log_m, torch.Tensor):
        lm = log_m.to(device=lo.device, dtype=work_dtype)
    else:
        lm = torch.tensor(float(log_m), device=lo.device, dtype=work_dtype)
    # Guard against (-inf) - (-inf) if a query had -inf on lse_other (degenerate empty K_other)
    diff = torch.where(torch.isneginf(lm), torch.full_like(lo, float("-inf")), ls + lm - lo)
    alpha = torch.sigmoid(diff).unsqueeze(-1)
    merged = (1.0 - alpha) * o_other.to(work_dtype) + alpha * o_sub.to(work_dtype)
    return merged.to(o_other.dtype)


def apply_subset_gain_bhnd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sub_indices: Sequence[int],
    log_m: torch.Tensor | float,
    *,
    backend: str = "auto",
    scale: float | None = None,
    sage_bundle: tuple[Any, dict[str, Any]] | None = None,
) -> torch.Tensor:
    """Apply multiplicative attention gain `exp(log_m)` to `sub_indices` key columns using positive-convex LSE."""
    k_len = int(k.shape[2])
    uniq = sorted({int(i) for i in sub_indices if 0 <= int(i) < k_len})
    if not uniq or len(uniq) == k_len:
        o_full, _ = lse_attention_bhnd(q, k, v, backend=backend, scale=scale, sage_bundle=sage_bundle)
        return o_full

    sub_mask = torch.zeros(k_len, dtype=torch.bool, device=k.device)
    sub_mask[uniq] = True
    keep_idx = torch.nonzero(~sub_mask, as_tuple=False).flatten()
    sub_idx = torch.nonzero(sub_mask, as_tuple=False).flatten()

    k_oth = k.index_select(2, keep_idx)
    v_oth = v.index_select(2, keep_idx)
    o_oth, lse_oth = lse_attention_bhnd(
        q, k_oth, v_oth, backend=backend, scale=scale, sage_bundle=sage_bundle, allow_sage=True
    )

    # Fast exact shortcut when all entries are muted (`log_m == -inf`): skip `K_sub` call completely!
    if isinstance(log_m, torch.Tensor):
        all_muted = bool(torch.isneginf(log_m).all())
    else:
        all_muted = math.isinf(float(log_m)) and float(log_m) < 0.0
    if all_muted:
        return o_oth

    k_sub = k.index_select(2, sub_idx)
    v_sub = v.index_select(2, sub_idx)
    # Never INT8-quantize the tiny target slice (`K_sub`): exact Flash/SDPA takes < 0.05 ms!
    o_sub, lse_sub = lse_attention_bhnd(
        q, k_sub, v_sub, backend=backend, scale=scale, sage_bundle=None, allow_sage=False
    )
    return positive_convex_lse_merge(o_oth, lse_oth, o_sub, lse_sub, log_m)


def heads_to_block_map(heads: Sequence[tuple[int, int]]) -> dict[int, list[int]]:
    mp: dict[int, list[int]] = {}
    for b, h in heads:
        mp.setdefault(int(b), []).append(int(h))
    for b in mp:
        mp[b].sort()
    return mp


_ARTIC_NODE = "MiniMaxH3ArticulationRouter"
_ARTIC_9_PRESET_MAP = heads_to_block_map(DEFAULT_ARTIC_9_HEADS)


def _unpack_qkv_bhnd(q, k, v, heads: int, skip_reshape: bool):
    q_t = q if torch.is_tensor(q) else q.take()
    k_t = k if torch.is_tensor(k) else k.take()
    v_t = v if torch.is_tensor(v) else v.take()
    b = int(q_t.shape[0])
    if skip_reshape and q_t.ndim == 4:
        return q_t, k_t, v_t, b
    hd = int(q_t.shape[-1]) // int(heads)
    qh = q_t.view(b, -1, int(heads), hd).transpose(1, 2).contiguous()
    kh = k_t.view(b, -1, int(heads), hd).transpose(1, 2).contiguous()
    vh = v_t.view(b, -1, int(heads), hd).transpose(1, 2).contiguous()
    return qh, kh, vh, b


def _repack_out(out_bhnd: torch.Tensor, b: int, seq_len: int, skip_output_reshape: bool) -> torch.Tensor:
    if skip_output_reshape:
        return out_bhnd
    return out_bhnd.transpose(1, 2).reshape(b, seq_len, -1)


def apply_vid_to_aud_artic_block_bhnd(
    qh: torch.Tensor,
    kh: torch.Tensor,
    vh: torch.Tensor,
    *,
    tx_seg: tuple[int, int],
    au_seg: tuple[int, int],
    vi_seg: tuple[int, int],
    block_idx: int,
    mode: str,
    head_map: dict[int, list[int]],
    artic_gain: float = 1.0,
    seal_txt_to_aud: bool = True,
    backend: str = "auto",
    scale: float | None = None,
    sage_bundle: tuple[Any, dict[str, Any]] | None = None,
    base_out_bhnd: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute one DiT block's exact positive-convex `Q_vid -> K_aud` (`ARTIC_9`) surgery.

    For `boost_articulation` and `mute_articulation`, when `base_out_bhnd` is supplied from an
    upstream attention override (e.g. `MiniMaxH3Sol`, `comfy kitchen`, or `MiniMaxH3SageAttention`),
    all non-`ARTIC_9` heads keep the upstream output untouched and only the 1-2 `ARTIC_9` heads on
    the 7 active blocks (`B22, B23, B31, B32, B34, B40, B41`) are post-spliced via exact Flash/SDPA
    LSE (~0.32% extra FLOPs, preserving full `Sol` long-video speedup on `243f-345f` renders).
    """
    if mode not in ARTIC_MODES:
        raise ValueError(f"mode must be one of {ARTIC_MODES}, got {mode!r}")
    if mode == "off":
        if base_out_bhnd is not None:
            return base_out_bhnd
        out, _ = lse_attention_bhnd(qh, kh, vh, backend=backend, scale=scale, sage_bundle=sage_bundle)
        return out

    seq_len = int(qh.shape[2])
    n_heads = int(qh.shape[1])
    tx_a, tx_b = tx_seg
    au_a, au_b = au_seg
    vi_a, vi_b = vi_seg
    block_hs = _steer_hooks.heads_for_call(head_map, block_idx, n_heads, what=_ARTIC_NODE)

    # Fast sparse-friendly post-splice path for modes that leave 99.68% of heads untouched:
    # keeps full `MiniMaxH3Sol` / `comfy kitchen` / `sage` output and only updates 1-2 ARTIC_9 heads!
    if mode in ("boost_articulation", "mute_articulation"):
        if base_out_bhnd is not None:
            if not block_hs or (mode == "boost_articulation" and abs(float(artic_gain) - 1.0) <= 1e-6):
                return base_out_bhnd
            out_bhnd = base_out_bhnd.clone()
        else:
            out_bhnd, _ = lse_attention_bhnd(qh, kh, vh, backend=backend, scale=scale, sage_bundle=sage_bundle)
            if not block_hs or (mode == "boost_articulation" and abs(float(artic_gain) - 1.0) <= 1e-6):
                return out_bhnd

        idx = torch.tensor(block_hs, device=qh.device, dtype=torch.long)
        q_vi_h = qh[:, :, vi_a:vi_b, :].index_select(1, idx).contiguous()
        k_no_aud_h = torch.cat([kh[:, :, :au_a, :], kh[:, :, au_b:, :]], dim=2).index_select(1, idx).contiguous()
        v_no_aud_h = torch.cat([vh[:, :, :au_a, :], vh[:, :, au_b:, :]], dim=2).index_select(1, idx).contiguous()

        # Only 1-2 heads (9/2,800 = 0.32% of model): exact Flash/SDPA avoids INT8 noise and int32 risk
        # even at 345f (`> 99,864` packed tokens) at < 0.2 s total overhead.
        o_other, lse_other = lse_attention_bhnd(
            q_vi_h, k_no_aud_h, v_no_aud_h, backend=backend, scale=scale, sage_bundle=None, allow_sage=False
        )
        if mode == "mute_articulation" or float(artic_gain) <= 0.0:
            patched_h = o_other
        else:
            k_aud_h = kh[:, :, au_a:au_b, :].index_select(1, idx).contiguous()
            v_aud_h = vh[:, :, au_a:au_b, :].index_select(1, idx).contiguous()
            o_sub, lse_sub = lse_attention_bhnd(
                q_vi_h, k_aud_h, v_aud_h, backend=backend, scale=scale, sage_bundle=None, allow_sage=False
            )
            patched_h = positive_convex_lse_merge(
                o_other, lse_other, o_sub, lse_sub, math.log(float(artic_gain))
            )
        out_bhnd[:, :, vi_a:vi_b, :].index_copy_(1, idx, patched_h)
        return out_bhnd

    k_aud = kh[:, :, au_a:au_b, :].contiguous()
    v_aud = vh[:, :, au_a:au_b, :].contiguous()
    k_no_aud = torch.cat([kh[:, :, :au_a, :], kh[:, :, au_b:, :]], dim=2).contiguous()
    v_no_aud = torch.cat([vh[:, :, :au_a, :], vh[:, :, au_b:, :]], dim=2).contiguous()

    out_bhnd = torch.empty_like(qh)

    # 1. Audio stream (and any cond/ref spans outside text & video) keep unmodified full attention
    o_au, _ = lse_attention_bhnd(
        qh[:, :, au_a:au_b, :].contiguous(), kh, vh, backend=backend, scale=scale, sage_bundle=sage_bundle
    )
    out_bhnd[:, :, au_a:au_b, :] = o_au

    covered = [(tx_a, tx_b), (au_a, au_b), (vi_a, vi_b)]
    covered.sort()
    cur = 0
    for a, b in covered:
        if cur < a:
            o_gap, _ = lse_attention_bhnd(
                qh[:, :, cur:a, :].contiguous(), kh, vh, backend=backend, scale=scale, sage_bundle=sage_bundle
            )
            out_bhnd[:, :, cur:a, :] = o_gap
        cur = max(cur, b)
    if cur < seq_len:
        o_tail, _ = lse_attention_bhnd(
            qh[:, :, cur:seq_len, :].contiguous(), kh, vh, backend=backend, scale=scale, sage_bundle=sage_bundle
        )
        out_bhnd[:, :, cur:seq_len, :] = o_tail

    # 2. Text stream: seal 1-hop Q_txt -> K_aud on zero_all / preserve_articulation
    q_tx = qh[:, :, tx_a:tx_b, :].contiguous()
    if seal_txt_to_aud and mode in ("zero_all", "preserve_articulation"):
        o_tx, _ = lse_attention_bhnd(q_tx, k_no_aud, v_no_aud, backend=backend, scale=scale, sage_bundle=sage_bundle)
    else:
        o_tx, _ = lse_attention_bhnd(q_tx, kh, vh, backend=backend, scale=scale, sage_bundle=sage_bundle)
    out_bhnd[:, :, tx_a:tx_b, :] = o_tx

    # 3. Video stream: exact per-head positive-convex LSE surgery
    q_vi = qh[:, :, vi_a:vi_b, :].contiguous()

    if mode == "zero_all":
        o_vi, _ = lse_attention_bhnd(q_vi, k_no_aud, v_no_aud, backend=backend, scale=scale, sage_bundle=sage_bundle)
        out_bhnd[:, :, vi_a:vi_b, :] = o_vi
    elif mode == "preserve_articulation":
        o_other, lse_other = lse_attention_bhnd(
            q_vi, k_no_aud, v_no_aud, backend=backend, scale=scale, sage_bundle=sage_bundle
        )
        if block_hs and float(artic_gain) > 0.0:
            idx = torch.tensor(block_hs, device=qh.device, dtype=torch.long)
            o_sub, lse_sub = lse_attention_bhnd(
                q_vi.index_select(1, idx).contiguous(),
                k_aud.index_select(1, idx).contiguous(),
                v_aud.index_select(1, idx).contiguous(),
                backend=backend,
                scale=scale,
                sage_bundle=None,
                allow_sage=False,
            )
            log_g = math.log(float(artic_gain))
            merged = positive_convex_lse_merge(
                o_other.index_select(1, idx),
                lse_other.index_select(1, idx),
                o_sub,
                lse_sub,
                log_g,
            )
            o_other.index_copy_(1, idx, merged)
        out_bhnd[:, :, vi_a:vi_b, :] = o_other

    return out_bhnd


def _build_log_m_curve(
    t_norm: torch.Tensor,
    start_gain: float,
    end_gain: float | None,
    ramp_start_frac: float = 0.22,
    ramp_end_frac: float = 0.82,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build per-query natural-log weight tensor `[Q]` (constant or smooth log-linear temporal ramp)."""
    g0 = float(start_gain)
    if end_gain is None or float(end_gain) < 0.0 or abs(float(end_gain) - g0) <= 1e-6:
        val = float("-inf") if g0 <= 0.0 else math.log(g0)
        return torch.full_like(t_norm, val, dtype=dtype)

    g1 = float(end_gain)
    lo_f = max(0.0, min(1.0, float(ramp_start_frac)))
    hi_f = max(lo_f + 1e-4, min(1.0, float(ramp_end_frac)))
    log0 = math.log(max(g0, 0.05))
    log1 = math.log(max(g1, 0.05))
    frac = ((t_norm.to(dtype) - lo_f) / (hi_f - lo_f)).clamp(0.0, 1.0)
    ramp = log0 + frac * (log1 - log0)
    out = ramp.clone()
    if g0 <= 0.0:
        out = torch.where(t_norm < lo_f, torch.full_like(out, float("-inf")), out)
    if g1 <= 0.0:
        out = torch.where(t_norm > hi_f, torch.full_like(out, float("-inf")), out)
    return out


def _seal_qtxt_late_half_bhnd(
    qh: torch.Tensor,
    kh: torch.Tensor,
    vh: torch.Tensor,
    *,
    base_out_bhnd: torch.Tensor,
    tx_seg: tuple[int, int],
    vi_seg: tuple[int, int],
    au_seg: tuple[int, int] | None,
    video_thw: tuple[int, int, int] | None,
    split_frac: float = 0.5,
    scale: float | None = None,
    h_chunk: int = 8,
) -> torch.Tensor:
    """Seal `Q_txt -> K_vid(t >= vid_cut)` and `Q_txt -> K_aud(t >= aud_cut)` (Sweep 3 `q1`).

    Stops late-clip storm/event tokens from leaking backward into neutral scene text tokens via
    the text scratchpad during temporal ramps, leaving non-text rows untouched. `split_frac` is
    derived from the ramp midpoint and clamped to `[1, T - 1]` so extreme bounds never seal 0% or 100%.
    """
    b, nh, seq_len, hd = qh.shape
    tx_a, tx_b = tx_seg
    vi_a, vi_b = vi_seg
    if tx_b <= tx_a:
        return base_out_bhnd

    sf = float(split_frac)
    blocked: list[int] = []
    if video_thw is not None and int(video_thw[0]) >= 2:
        vt = int(video_thw[0])
        n_vi = vi_b - vi_a
        if n_vi > 0 and n_vi % vt == 0:
            f_rows = n_vi // vt
            vid_cut = max(1, min(vt - 1, int(round(sf * vt))))
            blocked.extend(range(vi_a + vid_cut * f_rows, vi_b))
    if au_seg is not None:
        au_a, au_b = au_seg
        n_au = au_b - au_a
        if n_au >= 4 and n_au % 2 == 0:
            au_t = n_au // 2
            aud_cut = max(1, min(au_t - 1, int(round(sf * au_t))))
            blocked.extend(range(au_a + aud_cut, au_a + au_t))
            blocked.extend(range(au_a + au_t + aud_cut, au_b))
        elif n_au >= 2:
            aud_cut = max(1, min(n_au - 1, int(round(sf * n_au))))
            blocked.extend(range(au_a + aud_cut, au_b))

    if not blocked:
        return base_out_bhnd

    blocked_set = {k for k in blocked if 0 <= k < seq_len}
    keep_keys = [k for k in range(seq_len) if k not in blocked_set]
    if not keep_keys:
        return base_out_bhnd

    dev = qh.device
    work_dtype = torch.float64 if qh.dtype == torch.float64 else torch.float32
    sc = float(scale) if scale is not None else (1.0 / math.sqrt(float(hd)))
    keep_t = torch.tensor(keep_keys, device=dev, dtype=torch.long)

    out_bhnd = base_out_bhnd.clone()
    for bi in range(b):
        q_tx = qh[bi, :, tx_a:tx_b, :]  # [H, N_txt, D]
        k_keep = kh[bi].index_select(1, keep_t)  # [H, N_keep, D]
        v_keep = vh[bi].index_select(1, keep_t)  # [H, N_keep, D]
        chunks = []
        for h0 in range(0, nh, h_chunk):
            h1 = min(nh, h0 + h_chunk)
            qc = q_tx[h0:h1].to(work_dtype)
            kc = k_keep[h0:h1].to(work_dtype)
            vc = v_keep[h0:h1].to(work_dtype)
            attn = torch.softmax(torch.bmm(qc, kc.transpose(1, 2)) * sc, dim=-1)
            chunks.append(torch.bmm(attn, vc).to(base_out_bhnd.dtype))
            del qc, kc, vc, attn
        out_bhnd[bi, :, tx_a:tx_b, :] = torch.cat(chunks, dim=0)
    return out_bhnd


def apply_clause_volume_block_bhnd(
    qh: torch.Tensor,
    kh: torch.Tensor,
    vh: torch.Tensor,
    *,
    tx_seg: tuple[int, int],
    au_seg: tuple[int, int] | None,
    vi_seg: tuple[int, int],
    video_thw: tuple[int, int, int] | None,
    clause_rel_indices: Sequence[int],
    prompt_token_len: int | None = None,
    vid_gain: float = 1.0,
    aud_gain: float = 1.0,
    ramp_end_gain: float | None = None,
    ramp_start_frac: float = 0.22,
    ramp_end_frac: float = 0.82,
    seal_txt_on_mute: bool = True,
    seal_qtxt_late_half: bool = False,
    backend: str = "auto",
    scale: float | None = None,
    sage_bundle: tuple[Any, dict[str, Any]] | None = None,
) -> torch.Tensor:
    """Execute one DiT block's exact positive-convex `±log(m)` clause volume / ramp surgery."""
    seq_len = int(qh.shape[2])
    tx_a, tx_b = tx_seg
    vi_a, vi_b = vi_seg
    # In `fl2va`/`ref2va`, `<Picture N>`/`<Video N>`/`<Audio N>` prefix tokens precede `add_text(prompt)`
    # (`comfy/text_encoders/minimax.py:L208-236`), so right-align prompt-relative indices to the end of `tx_seg`.
    tx_len = tx_b - tx_a
    if prompt_token_len is not None and int(prompt_token_len) > 0:
        shift = max(0, tx_len - int(prompt_token_len))
    else:
        shift = 0
    abs_clause = sorted({tx_a + shift + int(i) for i in clause_rel_indices if tx_a <= tx_a + shift + int(i) < tx_b})
    no_ramp = ramp_end_gain is None or float(ramp_end_gain) < 0.0
    is_identity = no_ramp and abs(float(vid_gain) - 1.0) <= 1e-6 and abs(float(aud_gain) - 1.0) <= 1e-6
    if not abs_clause or is_identity:
        out, _ = lse_attention_bhnd(qh, kh, vh, backend=backend, scale=scale, sage_bundle=sage_bundle)
        return out

    work_dtype = torch.float64 if qh.dtype == torch.float64 else torch.float32
    log_m_all = torch.zeros(seq_len, device=qh.device, dtype=work_dtype)

    n_vi = vi_b - vi_a
    if video_thw is not None and int(video_thw[0]) * int(video_thw[1]) * int(video_thw[2]) == n_vi:
        vt, vh_g, vw_g = int(video_thw[0]), int(video_thw[1]), int(video_thw[2])
        t_steps = torch.arange(vt, device=qh.device, dtype=work_dtype) / max(vt - 1, 1)
        t_vi = t_steps.repeat_interleave(vh_g * vw_g)
    else:
        t_vi = torch.linspace(0.0, 1.0, n_vi, device=qh.device, dtype=work_dtype)
    log_m_all[vi_a:vi_b] = _build_log_m_curve(
        t_vi, vid_gain, None if no_ramp else ramp_end_gain, ramp_start_frac, ramp_end_frac, dtype=work_dtype
    )

    if au_seg is not None:
        au_a, au_b = au_seg
        n_au = au_b - au_a
        au_t = n_au // 2
        if au_t > 0 and au_t * 2 == n_au:
            t_au_1 = torch.arange(au_t, device=qh.device, dtype=work_dtype) / max(au_t - 1, 1)
            t_au = torch.cat([t_au_1, t_au_1], dim=0)
        else:
            t_au = torch.linspace(0.0, 1.0, n_au, device=qh.device, dtype=work_dtype)
        log_m_all[au_a:au_b] = _build_log_m_curve(
            t_au, aud_gain, None if no_ramp else ramp_end_gain, ramp_start_frac, ramp_end_frac, dtype=work_dtype
        )

    # Close 1-hop text relay when full AV mute is requested
    if seal_txt_on_mute and no_ramp and float(vid_gain) <= 0.0 and (au_seg is None or float(aud_gain) <= 0.0):
        log_m_all[tx_a:tx_b] = float("-inf")

    out = apply_subset_gain_bhnd(
        qh,
        kh,
        vh,
        abs_clause,
        log_m_all.view(1, 1, seq_len),
        backend=backend,
        scale=scale,
        sage_bundle=sage_bundle,
    )
    if bool(seal_qtxt_late_half):
        split_frac = (
            0.5 * (float(ramp_start_frac) + float(ramp_end_frac))
            if (ramp_end_gain is not None and float(ramp_end_gain) >= 0.0)
            else 0.5
        )
        out = _seal_qtxt_late_half_bhnd(
            qh,
            kh,
            vh,
            base_out_bhnd=out,
            tx_seg=tx_seg,
            vi_seg=vi_seg,
            au_seg=au_seg,
            video_thw=video_thw,
            split_frac=split_frac,
            scale=scale,
        )
    return out


_FALLBACK_QWEN_HF_TOK: Any | None = None


def _resolve_hf_tokenizer(clip: Any) -> Any | None:
    """Resolve Qwen HF tokenizer from `clip`, falling back to cached CPU `MiniMaxH3Tokenizer`."""
    global _FALLBACK_QWEN_HF_TOK
    from .constants import import_repo_module

    h3_spans = import_repo_module("h3_spans")
    for cand in (clip, getattr(clip, "tokenizer", None)):
        tok = h3_spans.unwrap_hf_tokenizer(cand)
        if tok is not None:
            return tok
    if _FALLBACK_QWEN_HF_TOK is None:
        from comfy.text_encoders.minimax import MiniMaxH3Tokenizer

        _FALLBACK_QWEN_HF_TOK = h3_spans.unwrap_hf_tokenizer(MiniMaxH3Tokenizer())
    return _FALLBACK_QWEN_HF_TOK


def _match_phrases_in_pieces(pieces: Sequence[str], phrases: Sequence[str]) -> tuple[list[int], list[str]]:
    """Locate 0-based token indices in `pieces` overlapping any case-insensitive substring in `phrases`."""
    cleaned = [str(p).strip() for p in phrases if str(p).strip()]
    if not cleaned:
        return [], []
    spans: list[tuple[int, int]] = []
    pos = 0
    for p in pieces:
        spans.append((pos, pos + len(p)))
        pos += len(p)

    joined_low = "".join(pieces).lower()
    hit_ranges: list[tuple[int, int]] = []
    for sub in cleaned:
        start = 0
        sub_low = sub.lower()
        found_any = False
        while True:
            idx = joined_low.find(sub_low, start)
            if idx < 0:
                break
            hit_ranges.append((idx, idx + len(sub_low)))
            start = idx + len(sub_low)
            found_any = True
        if not found_any:
            raise ValueError(f"target phrase {sub!r} not found in prompt")

    selected: list[int] = []
    selected_pieces: list[str] = []
    for ti, (a, b) in enumerate(spans):
        if any(not (b <= ra or a >= rb) for ra, rb in hit_ranges):
            selected.append(ti)
            selected_pieces.append(pieces[ti])
    return selected, selected_pieces


def locate_clause_token_span(clip: Any, prompt: str, phrases: Sequence[str]) -> tuple[list[int], list[str], int]:
    """Locate exact `Qwen3-VL-32B` token indices overlapping any phrase in `phrases`, plus prompt token length."""
    cleaned = [str(p).strip() for p in phrases if str(p).strip()]
    if not cleaned:
        return [], [], 0
    tok_dict = clip.tokenize(prompt)
    key = "qwen3vl_32b" if "qwen3vl_32b" in tok_dict else next(iter(tok_dict))
    pairs = tok_dict[key][0]
    ids = [int(t[0]) for t in pairs]
    tok_container = getattr(clip.tokenizer, key, clip.tokenizer)
    hf_tok = getattr(tok_container, "tokenizer", tok_container)
    pieces = [hf_tok.decode([tid], skip_special_tokens=False) for tid in ids]
    selected, selected_pieces = _match_phrases_in_pieces(pieces, cleaned)
    return selected, selected_pieces, len(ids)


def resolve_clause_indices_from_span_masks(
    span_masks: Any,
    phrases: Sequence[str],
    tx_len: int,
    *,
    clip: Any = None,
) -> list[int] | None:
    """Resolve exact 0-based row indices inside `tx_seg` directly from `h3_span_masks._h3_token_ids`."""
    if not isinstance(span_masks, Mapping) or "scene" not in span_masks or tx_len <= 0:
        return None
    tok_ids = getattr(span_masks["scene"], "_h3_token_ids", None)
    if not isinstance(tok_ids, (tuple, list)) or len(tok_ids) != int(tx_len):
        return None
    hf_tok = _resolve_hf_tokenizer(clip)
    if hf_tok is None:
        return None
    pieces = [hf_tok.decode([int(tid)], skip_special_tokens=False) if int(tid) > 0 else "" for tid in tok_ids]
    selected, _ = _match_phrases_in_pieces(pieces, phrases)
    return selected


def locate_clause_token_indices(clip: Any, prompt: str, phrases: Sequence[str]) -> tuple[list[int], list[str]]:
    """Back-compat wrapper returning `(selected_indices, selected_pieces)`."""
    selected, selected_pieces, _ = locate_clause_token_span(clip, prompt, phrases)
    return selected, selected_pieces


def _pass_through_prev(
    prev_override: Any,
    next_fn: Any,
    q: Any,
    k: Any,
    v: Any,
    n_heads: int,
    mask: Any,
    attn_precision: Any,
    skip_reshape: bool,
    skip_output_reshape: bool,
    kw: dict[str, Any],
):
    """Delegate cleanly to `prev_override`, preserving ComfyUI single-owner `container_function`."""
    if not torch.is_tensor(q):
        if prev_override is not None and getattr(prev_override, "container_function", None) is not None:
            return prev_override.container_function(
                q,
                k,
                v,
                n_heads,
                mask=mask,
                attn_precision=attn_precision,
                skip_reshape=skip_reshape,
                skip_output_reshape=skip_output_reshape,
                **kw,
            )
        q, k, v = q.take(), k.take(), v.take()
    if callable(prev_override):
        return prev_override(
            next_fn,
            q,
            k,
            v,
            n_heads,
            mask=mask,
            attn_precision=attn_precision,
            skip_reshape=skip_reshape,
            skip_output_reshape=skip_output_reshape,
            **kw,
        )
    return next_fn(
        q,
        k,
        v,
        n_heads,
        mask=mask,
        attn_precision=attn_precision,
        skip_reshape=skip_reshape,
        skip_output_reshape=skip_output_reshape,
        **kw,
    )


def _slice_heads_bhnd(t: torch.Tensor, head_idx: torch.Tensor, n_heads: int, skip_reshape: bool) -> torch.Tensor:
    """Extract only `head_idx` heads in `[B, len(head_idx), S, D]` without copying all `n_heads`."""
    if skip_reshape and t.ndim == 4:
        return t.index_select(1, head_idx)
    b = int(t.shape[0])
    hd = int(t.shape[-1]) // int(n_heads)
    return t.view(b, -1, int(n_heads), hd).index_select(2, head_idx).transpose(1, 2)


def attach_vid_to_aud_artic_surgery(
    model: Any,
    *,
    mode: str = "preserve_articulation",
    artic_gain: float = 1.0,
    seal_txt_to_aud: bool = True,
    heads: Sequence[tuple[int, int]] = DEFAULT_ARTIC_9_HEADS,
    backend: str = "auto",
):
    """Attach positive-convex LSE `Q_vid -> K_aud` (`ARTIC_9`) surgery to a cloned H3 model.

    In `boost_articulation` and `mute_articulation`, all 50 blocks delegate the full 56-head pass
    untouched to `prev_override` (`MiniMaxH3Sol`, `comfy kitchen`, or `MiniMaxH3SageAttention`)
    with single-owner `container_function` forwarding intact (releasing raw bf16 Q/K/V on all 50
    blocks), and only the 1-2 `ARTIC_9` heads on the 7 active blocks (`B22, B23, B31, B32, B34,
    B40, B41`) are post-spliced via exact Flash/SDPA LSE (~0.32% extra FLOPs).
    """
    from comfy.patcher_extension import WrappersMP

    if mode not in ARTIC_MODES:
        raise ValueError(f"mode must be one of {ARTIC_MODES}, got {mode!r}")
    m = model.clone() if hasattr(model, "clone") else model
    if mode == "off" or (mode == "boost_articulation" and abs(float(artic_gain) - 1.0) <= 1e-6):
        return m

    hmap = heads_to_block_map(heads)
    dm = getattr(getattr(m, "model", None), "diffusion_model", None)
    _steer_hooks.require_head_geometry(hmap, dm, what=_ARTIC_NODE, atlas_preset=hmap == _ARTIC_9_PRESET_MAP)
    head_counts = _steer_hooks.block_head_counts(dm)
    active_blocks = frozenset(hmap.keys())
    is_sparse_splice = mode in ("boost_articulation", "mute_articulation")
    sage_bundle = _resolve_sage_fn() if (not is_sparse_splice and backend in ("auto", "sage")) else None

    def _wrapper(executor, x, timestep, context, transformer_options, **kwargs):
        to = dict(transformer_options or {})
        if to.get("_h3_spatial_qr_rt") is not None:
            raise ValueError(
                "MiniMaxH3ArticulationRouter cannot share the same sampler step with MiniMaxH3SpatialQueryRouter."
            )
        if to.get("_h3_clause_volume_cfg") is not None:
            raise ValueError(
                "MiniMaxH3ArticulationRouter cannot share the same sampler step with MiniMaxH3ClauseVolume."
            )
        to["_h3_artic_router_active"] = True
        prev_override = to.get("optimized_attention_override")

        def _override(
            next_fn,
            q,
            k,
            v,
            n_heads,
            mask=None,
            attn_precision=None,
            skip_reshape=False,
            skip_output_reshape=False,
            **kw,
        ):
            opts = kw.get("transformer_options") or {}
            b_idx = opts.get("block_index") if isinstance(opts, dict) else None
            # Fast pass-through on the 43 non-ARTIC_9 blocks for boost/mute (zero unpack, full container release!)
            if is_sparse_splice and (b_idx is None or int(b_idx) not in active_blocks):
                return _pass_through_prev(
                    prev_override, next_fn, q, k, v, n_heads, mask, attn_precision,
                    skip_reshape, skip_output_reshape, kw,
                )

            layout = opts.get("minimax_h3_layout") if isinstance(opts, dict) else None
            q_probe = q if torch.is_tensor(q) else q.peek()
            seq_len = int(q_probe.shape[2]) if (skip_reshape and q_probe.ndim == 4) else int(q_probe.shape[1])
            segs = getattr(layout, "segments", ()) if (layout is not None and getattr(layout, "seq_len", None) == seq_len) else ()
            tx_seg = next(((s[0], s[1]) for s in segs if s[2] == "text"), None)
            au_seg = next(((s[0], s[1]) for s in segs if s[2] == "audio"), None)
            vi_seg = next(((s[0], s[1]) for s in segs if s[2] == "video"), None)
            if mask is not None or b_idx is None or not (tx_seg and au_seg and vi_seg):
                del q_probe
                return _pass_through_prev(
                    prev_override, next_fn, q, k, v, n_heads, mask, attn_precision,
                    skip_reshape, skip_output_reshape, kw,
                )

            # Refuse a call the listed heads do not fit (a per-head-group caller, a pruned block).
            block_hs = _steer_hooks.heads_for_call(
                hmap,
                int(b_idx),
                int(n_heads),
                what=_ARTIC_NODE,
                model_heads=(
                    head_counts[int(b_idx)]
                    if head_counts is not None and 0 <= int(b_idx) < len(head_counts)
                    else None
                ),
            )
            if is_sparse_splice:
                if not block_hs:
                    del q_probe
                    return _pass_through_prev(
                        prev_override, next_fn, q, k, v, n_heads, mask, attn_precision,
                        skip_reshape, skip_output_reshape, kw,
                    )
                # Peek containers and copy ONLY the 1-2 ARTIC_9 heads (~3.5% of QKV) BEFORE letting
                # `prev_override.container_function` consume & free the full raw bf16 Q/K/V buffers!
                # If `MiniMaxH3Steer` is active on this block, run its idempotent pre-attention seam
                # first so `block_band` K_txt/V_txt swaps apply equally to ARTIC_9 heads and main attention.
                k_probe = k if torch.is_tensor(k) else k.peek()
                v_probe = v if torch.is_tensor(v) else v.peek()
                steer_ran_sparse = False
                if (
                    skip_reshape
                    and q_probe.ndim == 4
                    and k_probe.ndim == 4
                    and v_probe.ndim == 4
                ):
                    steer_ran_sparse = _steer_hooks.h3_steer_attn_seam_pre(
                        q_probe, k_probe, v_probe, opts, seq_axis=2
                    )
                b = int(q_probe.shape[0])
                hd = int(q_probe.shape[-1]) if (skip_reshape and q_probe.ndim == 4) else (int(q_probe.shape[-1]) // int(n_heads))
                idx = torch.tensor(block_hs, device=q_probe.device, dtype=torch.long)
                au_a, au_b = au_seg
                vi_a, vi_b = vi_seg
                q_h = _slice_heads_bhnd(q_probe, idx, int(n_heads), skip_reshape)
                k_h = _slice_heads_bhnd(k_probe, idx, int(n_heads), skip_reshape)
                v_h = _slice_heads_bhnd(v_probe, idx, int(n_heads), skip_reshape)
                q_vi_h = q_h[:, :, vi_a:vi_b, :].contiguous()
                k_no_aud_h = torch.cat([k_h[:, :, :au_a, :], k_h[:, :, au_b:, :]], dim=2).contiguous()
                v_no_aud_h = torch.cat([v_h[:, :, :au_a, :], v_h[:, :, au_b:, :]], dim=2).contiguous()
                k_aud_h = k_h[:, :, au_a:au_b, :].contiguous() if mode == "boost_articulation" else None
                v_aud_h = v_h[:, :, au_a:au_b, :].contiguous() if mode == "boost_articulation" else None
                del q_probe, k_probe, v_probe, q_h, k_h, v_h

                base_out = _pass_through_prev(
                    prev_override, next_fn, q, k, v, n_heads, mask, attn_precision,
                    skip_reshape, skip_output_reshape, kw,
                )
                if skip_output_reshape and base_out.ndim == 4:
                    out_bhnd = base_out.clone()
                else:
                    out_bhnd = base_out.view(b, seq_len, int(n_heads), hd).transpose(1, 2).contiguous()

                o_other, lse_other = lse_attention_bhnd(
                    q_vi_h, k_no_aud_h, v_no_aud_h, backend=backend, scale=kw.get("scale"),
                    sage_bundle=None, allow_sage=False,
                )
                if mode == "mute_articulation" or float(artic_gain) <= 0.0:
                    patched_h = o_other
                else:
                    o_sub, lse_sub = lse_attention_bhnd(
                        q_vi_h, k_aud_h, v_aud_h, backend=backend, scale=kw.get("scale"),
                        sage_bundle=None, allow_sage=False,
                    )
                    patched_h = positive_convex_lse_merge(
                        o_other, lse_other, o_sub, lse_sub, math.log(float(artic_gain))
                    )
                out_bhnd[:, :, vi_a:vi_b, :].index_copy_(1, idx, patched_h)
                if steer_ran_sparse:
                    _steer_hooks.h3_steer_attn_seam_post(
                        out_bhnd, opts, nhd=False, skip_output_reshape=True
                    )
                return _repack_out(out_bhnd, b, seq_len, skip_output_reshape)

            del q_probe
            qh, kh, vh, b = _unpack_qkv_bhnd(q, k, v, int(n_heads), skip_reshape)
            harvest = opts.get("_h3_self_mask_harvest") if isinstance(opts, dict) else None
            if harvest is not None and b_idx is not None:
                with _steer_hooks.pause_malloc_graph_ctx(), torch.no_grad():
                    harvest.probe_block(int(b_idx), qh, kh, scale=kw.get("scale", None))
            steer_ran = _steer_hooks.h3_steer_attn_seam_pre(qh, kh, vh, opts, seq_axis=2)
            arr_rt = opts.get("_h3_audio_ref_router_rt") if isinstance(opts, dict) else None
            arr_ran = (
                bool(arr_rt.compute_pre_attention(qh, kh, vh, opts, seq_axis=2))
                if (
                    arr_rt is not None
                    and getattr(arr_rt, "active", False)
                    and getattr(arr_rt, "_pending_aud_bhnd", None) is None
                )
                else False
            )
            out = apply_vid_to_aud_artic_block_bhnd(
                qh,
                kh,
                vh,
                tx_seg=tx_seg,
                au_seg=au_seg,
                vi_seg=vi_seg,
                block_idx=int(b_idx),
                mode=mode,
                head_map=hmap,
                artic_gain=float(artic_gain),
                seal_txt_to_aud=bool(seal_txt_to_aud),
                backend=backend,
                scale=kw.get("scale"),
                sage_bundle=sage_bundle,
            )
            if steer_ran:
                _steer_hooks.h3_steer_attn_seam_post(
                    out, opts, nhd=False, skip_output_reshape=True
                )
            if arr_ran and arr_rt is not None:
                arr_rt.splice_post_attention(out, nhd=False, skip_output_reshape=True)
            return _repack_out(out, b, seq_len, skip_output_reshape)

        if getattr(prev_override, "container_function", None) is not None:
            _override.container_function = functools.partial(_override, None)
        to["_h3_force_optimized_attention"] = active_blocks if is_sparse_splice else True
        to["optimized_attention_override"] = _override
        return executor(x, timestep, context, to, **kwargs)

    m.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "h3_lse_artic_surgery", _wrapper)
    return m


def _infer_video_thw(layout: Any, vi_seg: tuple[int, int]) -> tuple[int, int, int] | None:
    """Resolve `(vt, vh_grid, vw_grid)` from `layout.video_thw` or core's `PackedLayout.signature`."""
    explicit = getattr(layout, "video_thw", None)
    if explicit is not None and len(explicit) == 3:
        return (int(explicit[0]), int(explicit[1]), int(explicit[2]))
    n_vi = int(vi_seg[1]) - int(vi_seg[0])
    sig = getattr(layout, "signature", None)
    if sig is not None and len(sig) >= 4:
        vt = int(sig[1])
        if vt > 0 and n_vi % vt == 0:
            lh, lw = int(sig[2]), int(sig[3])
            vh_g, vw_g = lh // 2, lw // 2
            if vh_g * vw_g * vt == n_vi:
                return (vt, vh_g, vw_g)
            return (vt, 1, n_vi // vt)
    return None


def attach_clause_volume_knob(
    model: Any,
    *,
    clause_indices: Sequence[int],
    prompt_token_len: int | None = None,
    phrases: Sequence[str] = (),
    clip: Any = None,
    vid_gain: float = 1.0,
    aud_gain: float = 1.0,
    ramp_end_gain: float | None = None,
    ramp_start_frac: float = 0.22,
    ramp_end_frac: float = 0.82,
    seal_txt_on_mute: bool = True,
    seal_qtxt_late_half: bool = False,
    backend: str = "auto",
):
    """Attach positive-convex LSE `±log(m)` clause volume / ramp surgery to a cloned H3 model."""
    from comfy.patcher_extension import WrappersMP

    m = model.clone() if hasattr(model, "clone") else model
    rel_idx = sorted({int(i) for i in clause_indices if int(i) >= 0})
    cleaned_phrases = [str(p).strip() for p in (phrases or ()) if str(p).strip()]
    no_ramp = ramp_end_gain is None or float(ramp_end_gain) < 0.0
    if (not rel_idx and not cleaned_phrases) or (
        no_ramp and abs(float(vid_gain) - 1.0) <= 1e-6 and abs(float(aud_gain) - 1.0) <= 1e-6
    ):
        return m

    sage_bundle = _resolve_sage_fn() if backend in ("auto", "sage") else None
    span_idx_cache: dict[tuple[int, int], list[int] | None] = {}

    def _wrapper(executor, x, timestep, context, transformer_options, **kwargs):
        to = dict(transformer_options or {})
        cond_or_uncond = to.get("cond_or_uncond")
        if isinstance(cond_or_uncond, (list, tuple)) and cond_or_uncond and 0 not in cond_or_uncond:
            return executor(x, timestep, context, to, **kwargs)
        if to.get("_h3_spatial_qr_rt") is not None:
            raise ValueError(
                "MiniMaxH3ClauseVolume cannot share the same sampler step with MiniMaxH3SpatialQueryRouter."
            )
        if to.get("_h3_artic_router_active"):
            raise ValueError(
                "MiniMaxH3ClauseVolume cannot share the same sampler step with MiniMaxH3ArticulationRouter."
            )
        prev_override = to.get("optimized_attention_override")
        payload = kwargs.get("minimax_payload") or {}
        sm = kwargs.get("h3_span_masks") or payload.get("h3_span_masks")
        if sm is None and payload.get("text_token_tags") is not None:
            sm = getattr(payload.get("text_token_tags"), "_h3_span_masks", None)
        to["_h3_clause_volume_cfg"] = {
            "rel_idx": rel_idx,
            "prompt_token_len": prompt_token_len,
            "cleaned_phrases": cleaned_phrases,
            "clip": clip,
            "sm": sm,
            "span_idx_cache": span_idx_cache,
            "aud_gain": float(aud_gain),
            "ramp_end_gain": None if no_ramp else float(ramp_end_gain),
            "ramp_start_frac": float(ramp_start_frac),
            "ramp_end_frac": float(ramp_end_frac),
        }

        def _override(
            next_fn,
            q,
            k,
            v,
            n_heads,
            mask=None,
            attn_precision=None,
            skip_reshape=False,
            skip_output_reshape=False,
            **kw,
        ):
            opts = kw.get("transformer_options") or {}
            b_idx = opts.get("block_index") if isinstance(opts, dict) else None
            layout = opts.get("minimax_h3_layout") if isinstance(opts, dict) else None
            q_probe = q if torch.is_tensor(q) else q.peek()
            seq_len = int(q_probe.shape[2]) if (skip_reshape and q_probe.ndim == 4) else int(q_probe.shape[1])
            segs = getattr(layout, "segments", ()) if (layout is not None and getattr(layout, "seq_len", None) == seq_len) else ()
            tx_seg = next(((s[0], s[1]) for s in segs if s[2] == "text"), None)
            au_seg = next(((s[0], s[1]) for s in segs if s[2] == "audio"), None)
            vi_seg = next(((s[0], s[1]) for s in segs if s[2] == "video"), None)
            if mask is not None or b_idx is None or not (tx_seg and vi_seg):
                del q_probe
                return _pass_through_prev(
                    prev_override, next_fn, q, k, v, n_heads, mask, attn_precision,
                    skip_reshape, skip_output_reshape, kw,
                )
            del q_probe
            eff_rel_idx = rel_idx
            eff_prompt_len = prompt_token_len
            tx_len = int(tx_seg[1]) - int(tx_seg[0])
            if cleaned_phrases and isinstance(sm, Mapping):
                cache_key = (id(sm), tx_len)
                if cache_key not in span_idx_cache:
                    span_idx_cache[cache_key] = resolve_clause_indices_from_span_masks(
                        sm, cleaned_phrases, tx_len, clip=clip
                    )
                exact_rel = span_idx_cache[cache_key]
                if exact_rel is not None:
                    eff_rel_idx = exact_rel
                    eff_prompt_len = None
            elif not eff_rel_idx and cleaned_phrases:
                raise ValueError(
                    "MiniMaxH3ClauseVolume: prompt is empty and conditioning carries no length-matched "
                    "h3_span_masks._h3_token_ids to locate target_phrases"
                )
            qh, kh, vh, b = _unpack_qkv_bhnd(q, k, v, int(n_heads), skip_reshape)
            harvest = opts.get("_h3_self_mask_harvest") if isinstance(opts, dict) else None
            if harvest is not None and b_idx is not None:
                with _steer_hooks.pause_malloc_graph_ctx(), torch.no_grad():
                    harvest.probe_block(int(b_idx), qh, kh, scale=kw.get("scale", None))
            steer_ran = _steer_hooks.h3_steer_attn_seam_pre(qh, kh, vh, opts, seq_axis=2)
            arr_rt = opts.get("_h3_audio_ref_router_rt") if isinstance(opts, dict) else None
            arr_ran = (
                bool(arr_rt.compute_pre_attention(qh, kh, vh, opts, seq_axis=2))
                if (
                    arr_rt is not None
                    and getattr(arr_rt, "active", False)
                    and getattr(arr_rt, "_pending_aud_bhnd", None) is None
                )
                else False
            )
            out = apply_clause_volume_block_bhnd(
                qh,
                kh,
                vh,
                tx_seg=tx_seg,
                au_seg=au_seg,
                vi_seg=vi_seg,
                video_thw=_infer_video_thw(layout, vi_seg),
                clause_rel_indices=eff_rel_idx,
                prompt_token_len=eff_prompt_len,
                vid_gain=float(vid_gain),
                aud_gain=float(aud_gain),
                ramp_end_gain=None if no_ramp else float(ramp_end_gain),
                ramp_start_frac=float(ramp_start_frac),
                ramp_end_frac=float(ramp_end_frac),
                seal_txt_on_mute=bool(seal_txt_on_mute),
                seal_qtxt_late_half=bool(seal_qtxt_late_half),
                backend=backend,
                scale=kw.get("scale"),
                sage_bundle=sage_bundle,
            )
            if steer_ran:
                _steer_hooks.h3_steer_attn_seam_post(
                    out, opts, nhd=False, skip_output_reshape=True
                )
            if arr_ran and arr_rt is not None:
                arr_rt.splice_post_attention(out, nhd=False, skip_output_reshape=True)
            return _repack_out(out, b, seq_len, skip_output_reshape)

        if getattr(prev_override, "container_function", None) is not None:
            _override.container_function = functools.partial(_override, None)
        to["_h3_force_optimized_attention"] = True
        to["optimized_attention_override"] = _override
        return executor(x, timestep, context, to, **kwargs)

    m.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "h3_lse_clause_volume", _wrapper)
    return m


class MiniMaxH3ArticulationRouter(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3ArticulationRouter",
            display_name="MiniMax H3 Articulation Router (ARTIC_9)",
            category="model/steering/minimax",
            description=(
                "Surgical reverse Sound -> Sight (`Q_vid -> K_aud`) control using Sweep 1D's 9/2,800 "
                "(0.32%) cross-scene articulation heads via positive-convex LSE composition. "
                "`mute_articulation` (verified mode, Sol-native; passed matched-depth RAND_9 mute control) cuts only ARTIC_9 to stop off-screen "
                "vocals from making B-roll characters lip-flap; `preserve_articulation` keeps only "
                "ARTIC_9 open while sealing the remaining 99.68% of heads (~96.8% of total V->Aud mass); `boost_articulation` "
                "(parked/experimental after null Pass-1 lift) scales ARTIC_9 by +log(gain) via Sol/Sage."
            ),
            inputs=[
                io.Model.Input("model", tooltip="MiniMax H3 model (wire before KSampler / BasicGuider)."),
                io.Combo.Input(
                    "mode",
                    options=list(ARTIC_MODES),
                    default="preserve_articulation",
                    tooltip="mute_articulation (verified): cut only ARTIC_9 so off-screen speech/B-roll stops lip-flapping; preserve_articulation: keep only ARTIC_9 open; boost_articulation (experimental/parked — null Pass-1 lift): scale ARTIC_9 by articulation_gain; zero_all: full reverse firewall.",
                ),
                io.Float.Input(
                    "articulation_gain",
                    default=1.0,
                    min=0.25,
                    max=8.0,
                    step=0.25,
                    tooltip="Attention multiplier applied to ARTIC_9 heads in preserve_articulation and experimental boost_articulation modes (1.0 = native).",
                ),
                io.Boolean.Input(
                    "seal_txt_to_aud",
                    default=True,
                    tooltip="Seal 1-hop Q_txt -> K_aud relay on preserve_articulation / zero_all so background audio cannot bypass via text tokens.",
                ),
                io.Combo.Input(
                    "backend",
                    options=["auto", "sage", "flash"],
                    default="auto",
                    tooltip="auto prefers sm89 sage-fork rotated INT8/FP8 return_lse=True (~28s) and falls back to PyTorch FlashAttention.",
                ),
            ],
            outputs=[
                io.Model.Output(display_name="model"),
                io.String.Output(display_name="report"),
            ],
        )

    @classmethod
    def execute(
        cls,
        model,
        mode: str = "preserve_articulation",
        articulation_gain: float = 1.0,
        seal_txt_to_aud: bool = True,
        backend: str = "auto",
    ) -> io.NodeOutput:
        patched = attach_vid_to_aud_artic_surgery(
            model,
            mode=mode,
            artic_gain=float(articulation_gain),
            seal_txt_to_aud=bool(seal_txt_to_aud),
            backend=backend,
        )
        rep = (
            f"MiniMaxH3ArticulationRouter: mode={mode}, heads={len(DEFAULT_ARTIC_9_HEADS)}/2800 (0.32%), "
            f"gain={float(articulation_gain):.2f}x, seal_txt_to_aud={bool(seal_txt_to_aud)}, backend={backend}"
        )
        return io.NodeOutput(patched, rep)


class MiniMaxH3ClauseVolume(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3ClauseVolume",
            display_name="MiniMax H3 Clause Volume (±log m)",
            category="model/steering/minimax",
            description=(
                "Zero-rewrite continuous volume knob (0x exact deletion -> 16x intensification) and optional "
                "single-pass temporal ramp on any target phrase(s) in an H3 prompt via positive-convex Sage/Flash LSE "
                "scaling on DiT `Q_vid / Q_aud -> K_txt`. Supports independent video_gain and audio_gain for cross-modal "
                "deletion, plus an opt-in Sweep 3 `q1` temporal-horizon seal (`seal_ramp_qtxt=True`, calibrated sweet "
                "spot `ramp_end_gain=8.0` for single-shot storm/ambience ramps)."
            ),
            inputs=[
                io.Model.Input("model", tooltip="MiniMax H3 model."),
                io.Clip.Input("clip", tooltip="Loaded MiniMax H3 Qwen3-VL encoder (used only for fast CPU token-span lookup)."),
                io.String.Input("prompt", multiline=True, default="", tooltip="Exact prompt text being sampled."),
                io.String.Input(
                    "target_phrases",
                    multiline=True,
                    default="",
                    tooltip="One or more exact substrings from `prompt` (one per line) whose attention weight will be scaled.",
                ),
                io.Float.Input(
                    "video_gain",
                    default=1.0,
                    min=0.0,
                    max=32.0,
                    step=0.25,
                    tooltip="Multiplicative gain m on Q_vid -> K_clause (0.0 = exact deletion, 0.25 = soften, 1.0 = base, 4.0-16.0 = intensify).",
                ),
                io.Float.Input(
                    "audio_gain",
                    default=1.0,
                    min=0.0,
                    max=32.0,
                    step=0.25,
                    tooltip="Multiplicative gain m on Q_aud -> K_clause (set video_gain=0.0, audio_gain=1.0 for dry visuals with sound).",
                ),
                io.Boolean.Input(
                    "enable_temporal_ramp",
                    default=False,
                    tooltip="When True, smoothly log-ramps gain across clip time from video_gain/audio_gain at start to ramp_end_gain at end.",
                ),
                io.Float.Input(
                    "ramp_end_gain",
                    default=16.0,
                    min=0.0,
                    max=32.0,
                    step=0.25,
                    tooltip="Ending multiplier m at the tail of the clip when enable_temporal_ramp=True (calibrated sweet spot with seal_ramp_qtxt=True on single-shot ramps: 8.0).",
                ),
                io.Combo.Input(
                    "backend",
                    options=["auto", "sage", "flash"],
                    default="auto",
                    tooltip="auto prefers sm89 sage-fork rotated INT8/FP8 return_lse=True (~28s) and falls back to PyTorch FlashAttention.",
                ),
                io.Boolean.Input(
                    "seal_ramp_qtxt",
                    default=False,
                    tooltip="Optional temporal-horizon seal on ramps: blocks text tokens from reading late-half frames so ramped storm/event phrases do not bleed into early frames (single-shot ramps only; leave False on multi-shot or late-dialogue prompts).",
                ),
            ],
            outputs=[
                io.Model.Output(display_name="model"),
                io.String.Output(display_name="report"),
            ],
        )

    @classmethod
    def execute(
        cls,
        model,
        clip,
        prompt: str = "",
        target_phrases: str = "",
        video_gain: float = 1.0,
        audio_gain: float = 1.0,
        enable_temporal_ramp: bool = False,
        ramp_end_gain: float = 16.0,
        backend: str = "auto",
        seal_ramp_qtxt: bool = False,
    ) -> io.NodeOutput:
        phrases = [ln.strip() for ln in str(target_phrases or "").splitlines() if ln.strip()]
        if not phrases:
            return io.NodeOutput(model.clone() if hasattr(model, "clone") else model, "MiniMaxH3ClauseVolume: no target_phrases (pass-through)")
        if str(prompt or "").strip():
            indices, pieces, prompt_len = locate_clause_token_span(clip, prompt, phrases)
            tok_summary = f"{len(indices)}/{prompt_len} token(s) {pieces!r}"
        else:
            indices, prompt_len = [], 0
            tok_summary = f"deferred ({len(phrases)} phrase(s) from conditioning)"
        use_qtxt_seal = bool(enable_temporal_ramp) and bool(seal_ramp_qtxt)
        patched = attach_clause_volume_knob(
            model,
            clause_indices=indices,
            prompt_token_len=prompt_len if prompt_len > 0 else None,
            phrases=phrases,
            clip=clip,
            vid_gain=float(video_gain),
            aud_gain=float(audio_gain),
            ramp_end_gain=float(ramp_end_gain) if bool(enable_temporal_ramp) else None,
            seal_qtxt_late_half=use_qtxt_seal,
            backend=backend,
        )
        rep = (
            f"MiniMaxH3ClauseVolume: {tok_summary} | "
            f"vid={float(video_gain):.2f}x aud={float(audio_gain):.2f}x "
            f"ramp={'->' + f'{float(ramp_end_gain):.2f}x' if enable_temporal_ramp else 'off'} "
            f"qtxt_seal={'on' if use_qtxt_seal else 'off'} backend={backend}"
        )
        return io.NodeOutput(patched, rep)

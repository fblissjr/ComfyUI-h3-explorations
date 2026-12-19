"""Compiler-safe attention-hook runtime (`auto_1x_kv` stream split, `block_band`, and seam helpers)."""

from __future__ import annotations

import contextlib
import functools
import logging
import math
import re
from collections import OrderedDict
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn.functional as F

from .constants import POST_REFINER_DIM, STEER_BLOCK_BANDS, STEER_SPLIT_BACKENDS

logger = logging.getLogger("ComfyUI-h3-explorations.steer_hooks")

_BAND_RANGE_RE = re.compile(r"^(\d+)\s*-\s*(\d+)$")
_WORKSPACE_CACHE_MAX = 2
AUDIO_CHANNEL_MODES: tuple[str, ...] = ("both", "left", "right")
AUD_TO_VID_MODES: tuple[str, ...] = ("uniform", "preserve_lip_sync")
# 10 cross-scene invariant kinematic lip-sync / foley-timing heads from Sweep 1C
# (0.36% of 50x56 = 2,800 heads; 0.88% of Q_aud->K_vid softmax mass).
DEFAULT_LIP_SYNC_HEADS: tuple[tuple[int, int], ...] = (
    (5, 13),
    (5, 29),
    (10, 7),
    (15, 29),
    (18, 2),
    (21, 53),
    (23, 50),
    (23, 54),
    (28, 27),
    (36, 54),
)


def normalize_head_map(
    spec: Sequence[tuple[int, int]] | Mapping[int, Sequence[int]] | None,
) -> dict[int, tuple[int, ...]]:
    """Normalize `(block, head)` pairs or `{block: [heads...]}` into `{block: sorted unique heads}`."""
    if spec is None:
        return {}
    by_block: dict[int, set[int]] = {}
    if isinstance(spec, Mapping):
        for b_raw, h_seq in spec.items():
            b = int(b_raw)
            if b < 0:
                raise ValueError(f"block index must be >= 0, got {b_raw!r}")
            for h_raw in h_seq:
                h = int(h_raw)
                if h < 0:
                    raise ValueError(f"head index must be >= 0, got {h_raw!r}")
                by_block.setdefault(b, set()).add(h)
    else:
        for pair in spec:
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError(f"head spec entry must be a (block, head) pair, got {pair!r}")
            b, h = int(pair[0]), int(pair[1])
            if b < 0 or h < 0:
                raise ValueError(f"(block, head) indices must be >= 0, got {(b, h)!r}")
            by_block.setdefault(b, set()).add(h)
    return {b: tuple(sorted(hs)) for b, hs in by_block.items() if hs}


#: `(blocks, heads per block)` of the model the head atlas was read on: core's defaults for
#: `comfy/ldm/minimax/model.py::MiniMaxH3Model` (`num_layers`, `num_attention_heads`). Each
#: `(block, head)` preset in this pack (`DEFAULT_LIP_SYNC_HEADS` here, `DEFAULT_ARTIC_9_HEADS` in
#: `lse_surgery.py`) names heads of a model of that shape and of no other.
ATLAS_HEAD_GEOMETRY: tuple[int, int] = (50, 56)
_LIP_SYNC_PRESET_MAP = normalize_head_map(DEFAULT_LIP_SYNC_HEADS)


def block_head_counts(dm: Any) -> tuple[int, ...] | None:
    """Attention heads of each DiT block of `dm`, or `None` when `dm` does not expose them."""
    blocks = getattr(dm, "blocks", None)
    if blocks is None:
        return None
    counts: list[int] = []
    try:
        for block in blocks:
            counts.append(int(block.attn.heads))
    except (AttributeError, TypeError, ValueError):
        return None
    return tuple(counts) if counts else None


def require_head_geometry(
    head_map: Mapping[int, Sequence[int]],
    dm: Any,
    *,
    what: str,
    atlas_preset: bool = False,
) -> None:
    """Refuse a `(block, head)` map that does not fit the DiT it is about to steer.

    A head index means nothing outside the model it was read on. On a model with fewer blocks or
    heads a listed head is missing; on a pruned or renumbered one with room for the index it is a
    different head. Both used to pass silently: the head was dropped, or the wrong one steered.

    `atlas_preset=True` marks one of this pack's presets, which needs the exact `ATLAS_HEAD_GEOMETRY`.
    A map the caller wrote only needs every listed head to exist. A `dm` whose blocks cannot be read
    (a test double) is not refused here; `heads_for_call` still checks each attention call.
    """
    if not head_map:
        return
    counts = block_head_counts(dm)
    if counts is None:
        return
    atlas_blocks, atlas_heads = ATLAS_HEAD_GEOMETRY
    if atlas_preset and (len(counts) != atlas_blocks or set(counts) != {atlas_heads}):
        raise ValueError(
            f"{what}: the head preset indexes a model of {atlas_blocks} blocks with {atlas_heads} heads each "
            f"(steering/hooks.py::ATLAS_HEAD_GEOMETRY); this model has {len(counts)} blocks with "
            f"{sorted(set(counts))} heads. Refusing to steer heads the preset was not read on."
        )
    for block_idx in sorted(head_map):
        listed = [int(h) for h in head_map[block_idx]]
        if int(block_idx) >= len(counts):
            raise ValueError(
                f"{what}: block {int(block_idx)} (heads {listed}) does not exist in a model of {len(counts)} blocks"
            )
        missing = [h for h in listed if h >= counts[int(block_idx)]]
        if missing:
            raise ValueError(
                f"{what}: block {int(block_idx)} has {counts[int(block_idx)]} heads, so heads {missing} do not exist"
            )


def heads_for_call(
    head_map: Mapping[int, Sequence[int]],
    block_idx: int,
    call_heads: int,
    *,
    what: str,
    model_heads: int | None = None,
) -> list[int]:
    """The heads `head_map` lists for `block_idx`, refusing an attention call they do not fit.

    A node that calls attention one head group at a time passes the group's head count and no
    offset, so a listed head would land on a different head or on none. `model_heads` is the block's
    own count where it is known; the call must then carry all of them.
    """
    listed = [int(h) for h in head_map.get(int(block_idx), ())]
    if not listed:
        return listed
    n_call = int(call_heads)
    if model_heads is not None and n_call != int(model_heads):
        raise ValueError(
            f"{what}: block {int(block_idx)} attention was called with {n_call} heads on a block of "
            f"{int(model_heads)}. Another node is calling attention per head group, so heads {listed} "
            "cannot be addressed."
        )
    missing = [h for h in listed if not 0 <= h < n_call]
    if missing:
        raise ValueError(
            f"{what}: block {int(block_idx)} lists heads {missing}, but the attention call has {n_call} heads"
        )
    return listed


def pause_malloc_graph_ctx():
    """Return `comfy.model_prefetch.pause_malloc_graph()` when available, else no-op."""
    try:
        import comfy.model_prefetch as _mp

        pause_fn = getattr(_mp, "pause_malloc_graph", None)
        if callable(pause_fn):
            return pause_fn()
    except Exception:
        pass
    return contextlib.nullcontext()


def step_in_window(
    transformer_options: dict[str, Any] | None,
    timestep: Any,
    start_percent: float,
    end_percent: float,
) -> bool:
    """True when the current sampler step lies in `[start_percent, end_percent)`."""
    if start_percent >= end_percent:
        return False
    if start_percent <= 0.0 and end_percent >= 1.0:
        return True
    t_opts = transformer_options or {}
    sched = t_opts.get("sample_sigmas")
    cur = t_opts.get("sigmas")
    if cur is None and timestep is not None:
        cur = timestep
    if sched is not None and cur is not None:
        sched_t = (
            sched.detach().flatten().to(dtype=torch.float64, device="cpu")
            if isinstance(sched, torch.Tensor)
            else torch.tensor(list(sched), dtype=torch.float64)
        )
        if int(sched_t.numel()) >= 2:
            cur_val = float(
                cur.detach().flatten()[0].item()
                if isinstance(cur, torch.Tensor)
                else cur[0]
                if isinstance(cur, (list, tuple))
                else cur
            )
            if cur is timestep and cur_val > 1.0 and float(sched_t.max().item()) <= 1.0001:
                cur_val /= 1000.0
            n_steps = int(sched_t.numel()) - 1
            step_idx = int((sched_t[:n_steps] - cur_val).abs().argmin().item())
            frac = step_idx / n_steps
            return bool(start_percent <= frac < end_percent)
    if cur is not None:
        cur_val = float(
            cur.detach().flatten()[0].item()
            if isinstance(cur, torch.Tensor)
            else cur[0]
            if isinstance(cur, (list, tuple))
            else cur
        )
        if cur is timestep and 1.0 < cur_val <= 1000.0:
            cur_val /= 1000.0
        if 0.0 <= cur_val <= 1.0:
            frac = 1.0 - cur_val
            return bool(start_percent <= frac < end_percent)
    return True


def refine_text_context(
    dm: Any,
    ctx: torch.Tensor,
    transformer_options: dict[str, Any] | None = None,
    *,
    caller_name: str = "H3 query routing",
) -> torch.Tensor:
    """Project and pass pre-refiner `[B, L, 5120]` text states through `TokenRefiner` idempotently."""
    if ctx.ndim == 3 and ctx.shape[-1] == POST_REFINER_DIM:
        return ctx
    if dm is None or not (hasattr(dm, "token_refiner") and hasattr(dm, "condition_proj")):
        raise ValueError(
            f"{caller_name} received context with hidden_size={ctx.shape[-1]} "
            f"(expected {POST_REFINER_DIM}) and could not access diffusion_model.token_refiner"
        )
    # Match core `preprocess_text_embeds`: TokenRefiner runs without DiT attention overrides.
    with pause_malloc_graph_ctx(), torch.no_grad():
        return torch.stack(
            [
                dm.token_refiner(
                    dm.condition_proj(ctx[b_idx]),
                    transformer_options={},
                )
                for b_idx in range(int(ctx.shape[0]))
            ],
            dim=0,
        )


def validate_block_band(band_spec: Any) -> str:
    """Validate `block_band` preset or `'A-B'` range string without requiring model depth."""
    raw = str(band_spec if band_spec is not None else "all").strip() or "all"
    if raw in (*STEER_BLOCK_BANDS, "none"):
        return raw
    m = _BAND_RANGE_RE.match(raw)
    if m:
        lo, hi = int(m.group(1)), int(m.group(2))
        if lo < 0 or hi < lo:
            raise ValueError(f"block_band range 'A-B' requires 0 <= A <= B, got {raw!r}")
        return f"{lo}-{hi}"
    raise ValueError(
        f"block_band must be one of {STEER_BLOCK_BANDS} (or 'none' / 'A-B' range), got {band_spec!r}"
    )


def parse_block_band(band_spec: Any, n_blocks: int = 50) -> frozenset[int]:
    """Resolve `block_band` preset or `'A-B'` inclusive range into block indices in `[0, n_blocks)`."""
    n_b = max(0, int(n_blocks))
    norm = validate_block_band(band_spec)
    if norm == "all":
        return frozenset(range(n_b))
    if norm == "none":
        return frozenset()
    if norm == "mid_late_20_49":
        return frozenset(range(min(20, n_b), n_b))
    if norm == "late_30_49":
        return frozenset(range(min(30, n_b), n_b))
    if norm == "early_0_19":
        return frozenset(range(0, min(20, n_b)))
    m = _BAND_RANGE_RE.match(norm)
    assert m is not None
    lo, hi = int(m.group(1)), int(m.group(2))
    if hi >= n_b and n_b > 0:
        raise ValueError(
            f"block_band range {norm!r} exceeds diffusion model depth (n_blocks={n_b})"
        )
    return frozenset(range(lo, min(hi + 1, n_b)))


def is_hookable_dit(dm: Any) -> bool:
    """True when `dm` exposes ComfyUI's H3 `DiTBlock` sequence (`blocks[i].adaln_proj`)."""
    blocks = getattr(dm, "blocks", None)
    if blocks is None:
        return False
    try:
        n = len(blocks)
    except Exception:
        return False
    if n <= 0:
        return False
    b0 = blocks[0]
    return hasattr(b0, "adaln_proj") and hasattr(b0, "attn") and hasattr(b0, "mlp")


def _slice_rope(rope_freqs: Any, tx_a: int, tx_b: int) -> Any:
    if rope_freqs is None:
        return None
    if rope_freqs.ndim >= 2 and rope_freqs.shape[1] >= tx_b:
        return rope_freqs[:, tx_a:tx_b]
    return rope_freqs[tx_a:tx_b]


def _slice_mod_segments(
    mod_segments: Sequence[tuple[int, int, Any]], tx_a: int, tx_b: int
) -> list[tuple[int, int, Any]]:
    out: list[tuple[int, int, Any]] = []
    for a, b, row in mod_segments:
        if b <= tx_a or a >= tx_b:
            continue
        sa = max(int(a), tx_a)
        sb = min(int(b), tx_b)
        if torch.is_tensor(row) and row.ndim >= 1:
            r_slice = row[sa - int(a) : sb - int(a)]
            out.append((sa - tx_a, sb - tx_a, r_slice))
        else:
            out.append((sa - tx_a, sb - tx_a, row))
    return out


def _adapt_text_mod_segments(
    mod_txt_main: Sequence[tuple[int, int, Any]],
    l_txt_main: int,
    l_txt_shadow: int,
    *,
    shadow_tags: torch.Tensor | None = None,
) -> list[tuple[int, int, Any]]:
    if not mod_txt_main:
        return []
    int_row = next((int(seg[2]) for seg in mod_txt_main if not torch.is_tensor(seg[2])), None)
    if (
        isinstance(shadow_tags, torch.Tensor)
        and int(shadow_tags.numel()) == int(l_txt_shadow)
        and int(l_txt_shadow) > 0
        and int_row is not None
    ):
        row_base = (int_row // 3) * 3
        tags_list = shadow_tags.detach().view(-1).tolist()
        runs: list[tuple[int, int, Any]] = []
        run_start = 0
        for i in range(1, int(l_txt_shadow) + 1):
            if i == int(l_txt_shadow) or int(tags_list[i]) != int(tags_list[run_start]):
                runs.append((run_start, i, row_base + int(tags_list[run_start])))
                run_start = i
        return runs
    if l_txt_shadow == l_txt_main:
        return list(mod_txt_main)
    # Untagged unequal-length text shadow must default to the text AdaLN row (tag 1),
    # never `mod_txt_main[0][2]` which is often a vision pad row (tag 0) on fl2va/ref2va.
    row = next(
        (seg[2] for seg in mod_txt_main if not torch.is_tensor(seg[2]) and (int(seg[2]) % 3) == 1),
        mod_txt_main[-1][2],
    )
    if torch.is_tensor(row) and row.ndim >= 1:
        if row.shape[0] >= l_txt_shadow:
            row_s = row[:l_txt_shadow].clone()
        else:
            row_s = row[0:1].expand(l_txt_shadow, *row.shape[1:]).clone()
        return [(0, int(l_txt_shadow), row_s)]
    return [(0, int(l_txt_shadow), row)]


def _build_shadow_text_rope(
    dm: Any,
    l_txt_main: int,
    l_txt_shadow: int,
    device: torch.device,
    dtype: torch.dtype,
    fallback_rope: Any,
) -> Any:
    if l_txt_shadow == l_txt_main or fallback_rope is None:
        return None
    rope_fn = getattr(dm, "rope_freqs", None)
    if callable(rope_fn):
        pos = torch.zeros(int(l_txt_shadow), 3, dtype=torch.float64)
        pos[:, 0] = torch.arange(int(l_txt_shadow), dtype=torch.float64) + float(
            int(l_txt_main) - int(l_txt_shadow)
        )
        angles = rope_fn(pos, device)
        half = angles.shape[-1] // 2
        ang = angles[:, :half]
        c, s = torch.cos(ang), torch.sin(ang)
        return torch.stack([c, -s, s, c], dim=-1).reshape(1, angles.shape[0], 1, half, 2, 2).to(dtype)
    if torch.is_tensor(fallback_rope) and fallback_rope.ndim >= 2 and fallback_rope.shape[1] >= l_txt_shadow:
        return fallback_rope[:, -int(l_txt_shadow) :].clone()
    return None


def _slice_audio_spans(
    raw_au_spans: Sequence[tuple[int, int]],
    *,
    audio_channel: str = "both",
    audio_time_start: float = 0.0,
    audio_time_end: float = 1.0,
) -> list[tuple[int, int]]:
    """Slice channel-major `(Left[0..T-1], Right[0..T-1])` `audio` spans by channel & time window."""
    ch = str(audio_channel or "both").strip()
    if ch not in AUDIO_CHANNEL_MODES:
        raise ValueError(f"audio_channel must be one of {AUDIO_CHANNEL_MODES}, got {audio_channel!r}")
    t0 = float(audio_time_start)
    t1 = float(audio_time_end)
    if not (0.0 <= t0 < t1 <= 1.0):
        raise ValueError(f"audio_time_start/end must satisfy 0.0 <= start < end <= 1.0, got [{t0}, {t1}]")

    if ch == "both" and t0 <= 1e-6 and t1 >= 1.0 - 1e-6:
        return [(int(sa), int(sb)) for sa, sb in raw_au_spans]

    sliced: list[tuple[int, int]] = []
    for sa, sb in raw_au_spans:
        sa_i, sb_i = int(sa), int(sb)
        span_len = sb_i - sa_i
        if span_len < 2 or (span_len % 2) != 0:
            sliced.append((sa_i, sb_i))
            continue
        t_len = span_len // 2
        i0 = max(0, min(t_len - 1, int(round(t0 * t_len))))
        i1 = max(i0 + 1, min(t_len, int(round(t1 * t_len))))
        if ch == "left":
            sliced.append((sa_i + i0, sa_i + i1))
        elif ch == "right":
            sliced.append((sa_i + t_len + i0, sa_i + t_len + i1))
        elif i0 == 0 and i1 == t_len:
            sliced.append((sa_i, sb_i))
        else:
            sliced.append((sa_i + i0, sa_i + i1))
            sliced.append((sa_i + t_len + i0, sa_i + t_len + i1))
    return sliced


def _complement_spans(
    raw_spans: Sequence[tuple[int, int]],
    target_spans: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Return sorted intervals inside `raw_spans` omitted from `target_spans`."""
    if not raw_spans:
        return []
    targets = sorted((int(a), int(b)) for a, b in target_spans if int(b) > int(a))
    comp: list[tuple[int, int]] = []
    for ra, rb in raw_spans:
        cur = int(ra)
        end = int(rb)
        if end <= cur:
            continue
        for ta, tb in targets:
            if tb <= cur or ta >= end:
                continue
            if ta > cur:
                comp.append((cur, min(ta, end)))
            cur = max(cur, min(tb, end))
            if cur >= end:
                break
        if cur < end:
            comp.append((cur, end))
    return comp


def _build_aud_attn_bias(
    k_len: int,
    vid_spans: Sequence[tuple[int, int]],
    blocked_aud_spans: Sequence[tuple[int, int]],
    txt_delta: int,
    tx_b: int,
    gain: float,
    device: torch.device,
    dtype: torch.dtype,
    *,
    heads: int = 1,
    open_heads: Sequence[int] | None = None,
) -> torch.Tensor | None:
    """Build additive `[1, 1|H, 1, k_len]` logit bias for `Q_aud -> K_vid` and blocked intra-audio spans.

    When `open_heads` is provided and `gain < 1.0`, those head indices keep `0.0` bias on `vid_spans`
    while all other heads receive `log(gain)` (or `-1e4` at `0.0`). `heads` is the head count of the
    attention the bias goes to, and an open head outside it is refused, at any head count.
    `blocked_aud_spans` (intra-audio binaural/temporal isolation) stay `-1e4` on every head.
    """
    g = float(gain)
    has_vid = (g < 1.0 - 1e-6) and bool(vid_spans)
    has_aud = bool(blocked_aud_spans)
    if not has_vid and not has_aud:
        return None
    n_heads = int(heads)
    valid_open: list[int] = []
    if has_vid and open_heads:
        valid_open = [int(h) for h in open_heads]
        missing = [h for h in valid_open if not 0 <= h < n_heads]
        if missing:
            # Dropping them would leave no open head and turn the selective cut into the uniform one.
            raise ValueError(
                f"Q_aud -> K_vid keep-heads {missing} do not exist in an attention call with {n_heads} heads"
            )
    mask_h = n_heads if valid_open else 1
    mask = torch.zeros((1, mask_h, 1, int(k_len)), device=device, dtype=dtype)
    if has_vid:
        bias_val = -1e4 if g <= 1e-6 else float(math.log(g))
        for va, vb in vid_spans:
            sa = int(va) + (txt_delta if int(va) >= tx_b else 0)
            sb = int(vb) + (txt_delta if int(vb) >= tx_b else 0)
            sa_c = max(0, min(int(k_len), sa))
            sb_c = max(sa_c, min(int(k_len), sb))
            if sb_c > sa_c:
                mask[:, :, :, sa_c:sb_c] = bias_val
                if valid_open:
                    mask[:, valid_open, :, sa_c:sb_c] = 0.0
    if has_aud:
        for aa, ab in blocked_aud_spans:
            sa = int(aa) + (txt_delta if int(aa) >= tx_b else 0)
            sb = int(ab) + (txt_delta if int(ab) >= tx_b else 0)
            sa_c = max(0, min(int(k_len), sa))
            sb_c = max(sa_c, min(int(k_len), sb))
            if sb_c > sa_c:
                mask[:, :, :, sa_c:sb_c] = -1e4
    return mask


def _resolve_clause_volume_for_audio(
    options: Any,
    *,
    tx_seg: tuple[int, int],
    au_spans: Sequence[tuple[int, int]],
    raw_au_spans: Sequence[tuple[int, int]],
    txt_delta: int,
    k_len: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[list[int], torch.Tensor] | None:
    """Resolve active `MiniMaxH3ClauseVolume` `(abs_clause_keys, log_m_per_q_aud)` for `Q_aud` side-SDPA.

    Returns `None` when no `ClauseVolume` is active, when `txt_delta != 0` (distinct shadow prompt
    length), or when `aud_gain == 1.0` with no ramp.
    """
    if txt_delta != 0 or not isinstance(options, dict):
        return None
    cfg = options.get("_h3_clause_volume_cfg")
    if not isinstance(cfg, dict):
        return None
    aud_gain = float(cfg.get("aud_gain", 1.0))
    ramp_end = cfg.get("ramp_end_gain")
    no_ramp = ramp_end is None or float(ramp_end) < 0.0
    if no_ramp and abs(aud_gain - 1.0) <= 1e-6:
        return None

    from . import lse_surgery as _lse

    tx_a, tx_b = tx_seg
    tx_len = tx_b - tx_a
    rel_idx = list(cfg.get("rel_idx") or ())
    prompt_len = cfg.get("prompt_token_len")
    cleaned_phrases = cfg.get("cleaned_phrases") or ()
    sm = cfg.get("sm")
    span_cache = cfg.get("span_idx_cache")
    if cleaned_phrases and isinstance(sm, Mapping):
        ck = (id(sm), tx_len)
        if isinstance(span_cache, dict):
            cached_entry = span_cache.get(ck)
            if isinstance(cached_entry, tuple) and len(cached_entry) == 2 and cached_entry[0] is sm:
                exact_rel = cached_entry[1]
            else:
                exact_rel = _lse.resolve_clause_indices_from_span_masks(
                    sm, cleaned_phrases, tx_len, clip=cfg.get("clip")
                )
                if len(span_cache) >= 16:
                    span_cache.clear()
                span_cache[ck] = (sm, exact_rel)
        else:
            exact_rel = _lse.resolve_clause_indices_from_span_masks(
                sm, cleaned_phrases, tx_len, clip=cfg.get("clip")
            )
        if exact_rel is not None:
            rel_idx = exact_rel
            prompt_len = None

    shift = max(0, tx_len - int(prompt_len)) if (prompt_len is not None and int(prompt_len) > 0) else 0
    abs_clause = sorted(
        {tx_a + shift + int(i) for i in rel_idx if tx_a <= tx_a + shift + int(i) < min(tx_b, k_len)}
    )
    if not abs_clause:
        return None

    work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    # Build per-query normalized audio time positions matching `apply_clause_volume_block_bhnd`
    t_parts: list[torch.Tensor] = []
    if raw_au_spans:
        full_a = min(a for a, _ in raw_au_spans)
        full_b = max(b for _, b in raw_au_spans)
        n_full = max(1, full_b - full_a)
        au_t = n_full // 2
        if au_t > 0 and au_t * 2 == n_full:
            t_one = torch.arange(au_t, device=device, dtype=work_dtype) / max(au_t - 1, 1)
            t_full = torch.cat([t_one, t_one], dim=0)
        else:
            t_full = torch.linspace(0.0, 1.0, n_full, device=device, dtype=work_dtype)
        for sa, sb in au_spans:
            lo = max(0, int(sa) - full_a)
            hi = min(n_full, int(sb) - full_a)
            if hi > lo:
                t_parts.append(t_full[lo:hi])
    if not t_parts:
        total_q = sum(b - a for a, b in au_spans)
        t_q = torch.linspace(0.0, 1.0, max(1, total_q), device=device, dtype=work_dtype)
    else:
        t_q = torch.cat(t_parts, dim=0)

    log_m_q = _lse._build_log_m_curve(
        t_q,
        aud_gain,
        None if no_ramp else float(ramp_end),
        float(cfg.get("ramp_start_frac", 0.22)),
        float(cfg.get("ramp_end_frac", 0.82)),
        dtype=work_dtype,
    )
    return abs_clause, log_m_q


def _merge_aud_biases(
    b1: torch.Tensor | None,
    b2: torch.Tensor | None,
) -> torch.Tensor | None:
    if b1 is None:
        return b2
    if b2 is None:
        return b1
    return (b1.to(dtype=torch.float32) + b2.to(dtype=torch.float32)).to(dtype=b1.dtype)


def _run_aud_side_sdpa(
    q_aud: torch.Tensor,
    k_src: torch.Tensor,
    v_src: torch.Tensor,
    *,
    aud_bias: torch.Tensor | None,
    clause_audio: tuple[list[int], torch.Tensor] | None,
) -> torch.Tensor:
    """Compute `Q_aud` side-SDPA composing optional `aud_bias` and `ClauseVolume` `log_m` cleanly."""
    if clause_audio is None:
        return F.scaled_dot_product_attention(
            q_aud, k_src, v_src, attn_mask=aud_bias, dropout_p=0.0, is_causal=False
        )
    abs_clause, log_m_q = clause_audio
    q_len = int(q_aud.shape[2])
    k_len = int(k_src.shape[2])
    if aud_bias is None:
        from . import lse_surgery as _lse

        backend = "exact" if q_aud.device.type == "cpu" else "flash"
        return _lse.apply_subset_gain_bhnd(
            q_aud,
            k_src,
            v_src,
            abs_clause,
            log_m_q.view(1, 1, q_len),
            backend=backend,
        )
    # Compose per-head/per-key `aud_bias` [1, 1|H, 1, K] with per-query `log_m_q` [Q_aud] on `abs_clause`
    comb_dtype = torch.float32 if q_aud.dtype in (torch.float16, torch.bfloat16) else q_aud.dtype
    comb_bias = aud_bias.to(dtype=comb_dtype).expand(1, int(aud_bias.shape[1]), q_len, k_len).clone()
    lm_clamped = torch.where(
        torch.isneginf(log_m_q),
        torch.full_like(log_m_q, -1e4),
        log_m_q,
    ).to(dtype=comb_dtype)
    idx_c = torch.tensor(abs_clause, device=q_aud.device, dtype=torch.long)
    comb_bias[:, :, :, idx_c] = comb_bias[:, :, :, idx_c] + lm_clamped.view(1, 1, q_len, 1)
    return F.scaled_dot_product_attention(
        q_aud, k_src, v_src, attn_mask=comb_bias.to(dtype=q_aud.dtype), dropout_p=0.0, is_causal=False
    )


def _apply_audio_gain_bhnd(k_bh: torch.Tensor, v_bh: torch.Tensor, options: dict[str, Any]) -> bool:
    if not isinstance(options, dict):
        return False
    if options.get("_h3_audio_gain_applied") or not options.get("minimax_h3_audio_gain"):
        return False
    from .constants import import_repo_module
    _h3_attn = import_repo_module("attention")

    _h3_attn.apply_audio_gain(k_bh, v_bh, options, 2)
    options["_h3_audio_gain_applied"] = True
    return True


def _apply_rms_rope_txt(
    block: Any,
    q_s: torch.Tensor,
    k_s: torch.Tensor,
    rope_s: Any,
    *,
    heads: int,
    head_dim: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    l_txt = int(q_s.shape[0])
    if rope_s is not None:
        import comfy.model_management as comfy_mm
        import comfy.quant_ops

        q_r = q_s.view(1, l_txt, heads, head_dim)
        k_r = k_s.view(1, l_txt, heads, head_dim)
        qw = comfy_mm.cast_to(block.attn.q_norm.weight, device=device)
        kw = comfy_mm.cast_to(block.attn.k_norm.weight, device=device)
        rot = int(rope_s.shape[-3]) * 2
        comfy.quant_ops.ck.rms_rope_split_half_(
            q_r, k_r, rope_s, qw, kw, epsilon=block.attn.q_norm.eps, rot_dim=rot
        )
        return q_r[0], k_r[0]
    q_n = block.attn.q_norm(q_s.view(l_txt, heads, head_dim))
    k_n = block.attn.k_norm(k_s.view(l_txt, heads, head_dim))
    return q_n, k_n


class _WorkspaceBuffers:
    __slots__ = (
        "h_shadow_a",
        "h_shadow_b",
        "q_a",
        "k_a",
        "v_a",
        "q_b",
        "k_b",
        "v_b",
        "k_txt_saved",
        "v_txt_saved",
        "aud_out_bhnd",
        "aud_comp_out_bhnd",
    )

    def __init__(
        self,
        *,
        device: torch.device,
        dtype: torch.dtype,
        l_txt_main: int,
        l_txt_a: int,
        l_txt_b: int,
        heads: int,
        head_dim: int,
        hidden_dim: int,
        dual_shadow: bool,
    ) -> None:
        self.h_shadow_a = torch.empty((l_txt_a, hidden_dim), device=device, dtype=dtype)
        self.q_a = torch.empty((1, heads, l_txt_a, head_dim), device=device, dtype=dtype)
        self.k_a = torch.empty((1, heads, l_txt_a, head_dim), device=device, dtype=dtype)
        self.v_a = torch.empty((1, heads, l_txt_a, head_dim), device=device, dtype=dtype)
        self.k_txt_saved = torch.empty((1, heads, l_txt_main, head_dim), device=device, dtype=dtype)
        self.v_txt_saved = torch.empty((1, heads, l_txt_main, head_dim), device=device, dtype=dtype)
        if dual_shadow:
            self.h_shadow_b = torch.empty((l_txt_b, hidden_dim), device=device, dtype=dtype)
            self.q_b = torch.empty((1, heads, l_txt_b, head_dim), device=device, dtype=dtype)
            self.k_b = torch.empty((1, heads, l_txt_b, head_dim), device=device, dtype=dtype)
            self.v_b = torch.empty((1, heads, l_txt_b, head_dim), device=device, dtype=dtype)
        else:
            self.h_shadow_b = None
            self.q_b = None
            self.k_b = None
            self.v_b = None
        self.aud_out_bhnd: torch.Tensor | None = None
        self.aud_comp_out_bhnd: torch.Tensor | None = None

    def ensure_aud_out(
        self, total_aud: int, heads: int, head_dim: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        cur = self.aud_out_bhnd
        if (
            cur is not None
            and cur.device == device
            and cur.dtype == dtype
            and cur.shape == (1, heads, total_aud, head_dim)
        ):
            return cur
        self.aud_out_bhnd = torch.empty((1, heads, total_aud, head_dim), device=device, dtype=dtype)
        return self.aud_out_bhnd

    def ensure_aud_comp_out(
        self, total_comp: int, heads: int, head_dim: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        cur = self.aud_comp_out_bhnd
        if (
            cur is not None
            and cur.device == device
            and cur.dtype == dtype
            and cur.shape == (1, heads, total_comp, head_dim)
        ):
            return cur
        self.aud_comp_out_bhnd = torch.empty((1, heads, total_comp, head_dim), device=device, dtype=dtype)
        return self.aud_comp_out_bhnd


class H3SteerStepWorkspace:
    """Per-clone reusable GPU workspace allocated strictly under `pause_malloc_graph()`."""

    def __init__(self, max_entries: int = _WORKSPACE_CACHE_MAX) -> None:
        self._max_entries = max(1, int(max_entries))
        self._entries: OrderedDict[tuple[Any, ...], _WorkspaceBuffers] = OrderedDict()

    def acquire(
        self,
        *,
        device: torch.device,
        dtype: torch.dtype,
        l_txt: int | None = None,
        l_txt_main: int | None = None,
        l_txt_a: int | None = None,
        l_txt_b: int | None = None,
        heads: int,
        head_dim: int,
        hidden_dim: int,
        dual_shadow: bool,
    ) -> _WorkspaceBuffers:
        l_main = int(l_txt_main if l_txt_main is not None else (l_txt if l_txt is not None else 0))
        if l_main <= 0:
            raise ValueError("l_txt / l_txt_main must be > 0")
        la = int(l_txt_a if l_txt_a is not None else l_main)
        lb = int(l_txt_b if l_txt_b is not None else l_main)
        key = (
            str(device),
            str(dtype),
            l_main,
            la,
            lb if dual_shadow else 0,
            int(heads),
            int(head_dim),
            int(hidden_dim),
            bool(dual_shadow),
        )
        existing = self._entries.get(key)
        if existing is not None:
            self._entries.move_to_end(key)
            return existing
        bufs = _WorkspaceBuffers(
            device=device,
            dtype=dtype,
            l_txt_main=l_main,
            l_txt_a=la,
            l_txt_b=lb,
            heads=heads,
            head_dim=head_dim,
            hidden_dim=hidden_dim,
            dual_shadow=dual_shadow,
        )
        self._entries[key] = bufs
        while len(self._entries) > self._max_entries:
            self._entries.popitem(last=False)
        return bufs

    def clear(self) -> None:
        self._entries.clear()


class H3SteerRuntime:
    """Call-local Mode 1-3 attention routing state attached to `transformer_options`."""

    def __init__(
        self,
        *,
        dm: Any,
        workspace: H3SteerStepWorkspace,
        mode: int,
        main_ctx: torch.Tensor,
        shadow_a_init: torch.Tensor,
        shadow_b_init: torch.Tensor | None,
        swap_blocks: frozenset[int],
        aud_split_blocks: frozenset[int],
        dual_shadow: bool,
        fork_b_at_block: int | None,
        aud_uses_shadow_b: bool,
        aud_unswapped_blocks: frozenset[int] = frozenset(),
        save_aud_k_on_block_exit: bool = True,
        aud_to_vid_gain: float = 1.0,
        audio_channel: str = "both",
        audio_time_start: float = 0.0,
        audio_time_end: float = 1.0,
        ref_img_gain: float = 1.0,
        ref_img_blocks: frozenset[int] = frozenset(),
        ref_audio_only: bool = False,
        shadow_a_tags: torch.Tensor | None = None,
        shadow_b_tags: torch.Tensor | None = None,
        aud_outside_uses_shadow_a: bool = False,
        aud_to_vid_keep_heads: Sequence[tuple[int, int]] | Mapping[int, Sequence[int]] | None = None,
    ) -> None:
        self.dm = dm
        self.workspace = workspace
        self.n_blocks = len(dm.blocks)
        self.mode = int(mode)
        self.main_ctx = main_ctx
        self.shadow_a_init = shadow_a_init
        self.shadow_b_init = shadow_b_init
        self.l_txt_a = int(shadow_a_init.shape[-2])
        self.l_txt_b = int(shadow_b_init.shape[-2]) if shadow_b_init is not None else None
        self.swap_blocks = swap_blocks
        self.aud_split_blocks = aud_split_blocks
        self.aud_unswapped_blocks = aud_unswapped_blocks
        self.dual_shadow = bool(dual_shadow)
        self.fork_b_at_block = fork_b_at_block
        self.aud_uses_shadow_b = bool(aud_uses_shadow_b)
        self.save_aud_k_on_block_exit = bool(save_aud_k_on_block_exit)
        self.aud_to_vid_gain = float(aud_to_vid_gain)
        self._aud_to_vid_keep_map = normalize_head_map(aud_to_vid_keep_heads)
        # Checked where the map is about to be used: this runtime is built per call with the effective
        # gain, so a static gain and a live-policy drop both land here and a full-gain no-op does not.
        if self._aud_to_vid_keep_map and self.aud_to_vid_gain < 1.0 - 1e-6:
            require_head_geometry(
                self._aud_to_vid_keep_map,
                dm,
                what="MiniMaxH3QueryRouter aud_to_vid_keep_heads",
                atlas_preset=self._aud_to_vid_keep_map == _LIP_SYNC_PRESET_MAP,
            )
        self.audio_channel = str(audio_channel or "both").strip()
        self.audio_time_start = float(audio_time_start)
        self.audio_time_end = float(audio_time_end)
        self.ref_img_gain = float(ref_img_gain)
        self.ref_img_blocks = ref_img_blocks
        self.ref_audio_only = bool(ref_audio_only)
        self.shadow_a_tags = shadow_a_tags
        self.shadow_b_tags = shadow_b_tags
        self.aud_outside_uses_shadow_a = bool(aud_outside_uses_shadow_a)
        self._max_aud_outside_block = (
            max(aud_unswapped_blocks)
            if (self.aud_outside_uses_shadow_a and aud_unswapped_blocks)
            else -1
        )
        self.active = True
        self._bufs: _WorkspaceBuffers | None = None
        self._cur: dict[str, Any] | None = None
        self._rope_a: Any = None
        self._rope_b: Any = None
        self.stats: dict[str, Any] = {
            "mode": self.mode,
            "kv_swaps": 0,
            "aud_splices": 0,
            "shadow_blocks": 0,
            "ref_img_damps": 0,
            "ref_audio_isolations": 0,
            "aud_vid_keep_blocks": 0,
            "blocks_touched": [],
        }

    def prepare_block(self, block_index: int, args: dict[str, Any]) -> None:
        self._cur = None
        if not self.active:
            return
        layout = args.get("layout")
        if layout is None or not hasattr(layout, "segments"):
            return
        text_seg = next((s for s in layout.segments if s[2] == "text"), None)
        if text_seg is None:
            return
        tx_a, tx_b, _ = text_seg
        l_txt = int(tx_b - tx_a)
        if l_txt <= 0:
            return
        l_txt_a = self.l_txt_a
        l_txt_b = l_txt if self.fork_b_at_block is not None else (self.l_txt_b if self.l_txt_b is not None else l_txt)
        raw_au_spans = [(int(sa), int(sb)) for (sa, sb, kind) in layout.segments if kind == "audio" and sb > sa]
        in_aud = bool(raw_au_spans) and (block_index in self.aud_split_blocks)
        if in_aud:
            au_spans = _slice_audio_spans(
                raw_au_spans,
                audio_channel=self.audio_channel,
                audio_time_start=self.audio_time_start,
                audio_time_end=self.audio_time_end,
            )
            au_comp_spans = _complement_spans(raw_au_spans, au_spans)
        else:
            au_spans = raw_au_spans
            au_comp_spans = []
        total_aud = sum(b - a for a, b in au_spans)
        total_aud_comp = sum(b - a for a, b in au_comp_spans)
        vid_spans = [(int(sa), int(sb)) for (sa, sb, kind) in layout.segments if kind == "video" and sb > sa]
        ref_img_spans = [(int(sa), int(sb)) for (sa, sb, kind) in layout.segments if kind == "ref_img" and sb > sa]
        ref_audio_spans = [(int(sa), int(sb)) for (sa, sb, kind) in layout.segments if kind == "ref_audio" and sb > sa]

        x_full = args["img"]
        device = x_full.device
        dtype = x_full.dtype
        hidden_dim = int(x_full.shape[-1])
        block = self.dm.blocks[block_index]
        heads = int(block.attn.heads)
        head_dim = int(block.attn.head_dim)

        in_swap = block_index in self.swap_blocks
        if in_swap and l_txt_a != l_txt:
            raise ValueError(
                f"in-place block_band swap at block {block_index} requires equal shadow/main text length "
                f"({l_txt_a} != {l_txt})"
            )

        if self._bufs is None or block_index == 0:
            self._bufs = self.workspace.acquire(
                device=device,
                dtype=dtype,
                l_txt_main=l_txt,
                l_txt_a=l_txt_a,
                l_txt_b=l_txt_b,
                heads=heads,
                head_dim=head_dim,
                hidden_dim=hidden_dim,
                dual_shadow=self.dual_shadow,
            )
        bufs = self._bufs
        if block_index == 0:
            src_a = self.shadow_a_init[0] if self.shadow_a_init.ndim == 3 else self.shadow_a_init
            bufs.h_shadow_a.copy_(src_a.to(device=device, dtype=dtype))
            if self.dual_shadow and self.shadow_b_init is not None and bufs.h_shadow_b is not None:
                src_b = self.shadow_b_init[0] if self.shadow_b_init.ndim == 3 else self.shadow_b_init
                bufs.h_shadow_b.copy_(src_b.to(device=device, dtype=dtype))
            rope_txt_init = _slice_rope(args.get("rope_freqs"), tx_a, tx_b)
            self._rope_a = _build_shadow_text_rope(self.dm, l_txt, l_txt_a, device, dtype, rope_txt_init)
            self._rope_b = (
                _build_shadow_text_rope(self.dm, l_txt, l_txt_b, device, dtype, rope_txt_init)
                if self.dual_shadow
                else None
            )
        if self.dual_shadow and self.fork_b_at_block == block_index and bufs.h_shadow_b is not None:
            bufs.h_shadow_b.copy_(x_full[tx_a:tx_b])

        in_aud = bool(au_spans) and (block_index in self.aud_split_blocks)
        in_aud_unswapped = bool(au_spans) and (not in_aud) and (block_index in self.aud_unswapped_blocks)
        is_last = block_index >= (self.n_blocks - 1)

        need_a_kv = (
            in_swap
            or (in_aud and not self.aud_uses_shadow_b)
            or (self.aud_outside_uses_shadow_a and in_aud_unswapped)
            or (
                not is_last
                and (
                    bool(self.swap_blocks)
                    or (bool(self.aud_split_blocks) and not self.aud_uses_shadow_b)
                    or (self.aud_outside_uses_shadow_a and block_index < self._max_aud_outside_block)
                )
            )
        )
        need_b_kv = bool(
            self.dual_shadow
            and bufs.h_shadow_b is not None
            and ((self.fork_b_at_block is None) or (block_index >= self.fork_b_at_block))
            and (in_aud or not is_last)
        )
        if not need_a_kv and not need_b_kv and not in_aud_unswapped:
            return

        if not need_a_kv and not need_b_kv:
            self._cur = {
                "block_index": block_index,
                "block": block,
                "heads": heads,
                "head_dim": head_dim,
                "tx_a": tx_a,
                "tx_b": tx_b,
                "l_txt": l_txt,
                "l_txt_a": l_txt_a,
                "l_txt_b": l_txt_b,
                "au_spans": au_spans,
                "raw_au_spans": raw_au_spans,
                "total_aud": total_aud,
                "au_comp_spans": au_comp_spans,
                "total_aud_comp": total_aud_comp,
                "vid_spans": vid_spans,
                "ref_img_spans": ref_img_spans,
                "ref_audio_spans": ref_audio_spans,
                "mod_txt_a": (),
                "mod_txt_b": (),
                "gate_msa": None,
                "shift_mlp": None,
                "scale_mlp": None,
                "gate_mlp": None,
                "need_a_kv": False,
                "need_b_kv": False,
                "need_finish_a": False,
                "need_finish_b": False,
                "in_aud_unswapped": in_aud_unswapped,
                "shadow_a_attn_2d": None,
                "shadow_b_attn_2d": None,
                "done_pre": False,
                "has_aud_splice": False,
                "has_aud_comp_splice": False,
            }
            return

        from comfy.ldm.minimax.model import _mod_scale_shift

        mod_txt = _slice_mod_segments(args["mod_segments"], tx_a, tx_b)
        mod_txt_a = _adapt_text_mod_segments(mod_txt, l_txt, l_txt_a, shadow_tags=self.shadow_a_tags)
        mod_txt_b = (
            _adapt_text_mod_segments(mod_txt, l_txt, l_txt_b, shadow_tags=self.shadow_b_tags)
            if self.dual_shadow
            else mod_txt
        )
        rope_txt = _slice_rope(args.get("rope_freqs"), tx_a, tx_b)
        rope_a = rope_txt if l_txt_a == l_txt else self._rope_a
        rope_b = rope_txt if l_txt_b == l_txt else self._rope_b
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = block.adaln_proj(args["t_emb"])

        if need_a_kv:
            h_in_a = _mod_scale_shift(block.norm1(bufs.h_shadow_a), shift_msa, scale_msa, mod_txt_a)
            q_a, k_a, v_a = block.attn.qkv_proj(h_in_a).split(heads * head_dim, dim=-1)
            v_a = v_a.view(l_txt_a, heads, head_dim)
            q_a, k_a = _apply_rms_rope_txt(block, q_a, k_a, rope_a, heads=heads, head_dim=head_dim, device=device)
            bufs.q_a.copy_(q_a.transpose(0, 1).unsqueeze(0))
            bufs.k_a.copy_(k_a.transpose(0, 1).unsqueeze(0))
            bufs.v_a.copy_(v_a.transpose(0, 1).unsqueeze(0))
            del h_in_a, q_a, k_a, v_a

        if need_b_kv and bufs.h_shadow_b is not None:
            assert bufs.q_b is not None and bufs.k_b is not None and bufs.v_b is not None
            h_in_b = _mod_scale_shift(block.norm1(bufs.h_shadow_b), shift_msa, scale_msa, mod_txt_b)
            q_b, k_b, v_b = block.attn.qkv_proj(h_in_b).split(heads * head_dim, dim=-1)
            v_b = v_b.view(l_txt_b, heads, head_dim)
            q_b, k_b = _apply_rms_rope_txt(block, q_b, k_b, rope_b, heads=heads, head_dim=head_dim, device=device)
            bufs.q_b.copy_(q_b.transpose(0, 1).unsqueeze(0))
            bufs.k_b.copy_(k_b.transpose(0, 1).unsqueeze(0))
            bufs.v_b.copy_(v_b.transpose(0, 1).unsqueeze(0))
            del h_in_b, q_b, k_b, v_b

        self._cur = {
            "block_index": block_index,
            "block": block,
            "heads": heads,
            "head_dim": head_dim,
            "tx_a": tx_a,
            "tx_b": tx_b,
            "l_txt": l_txt,
            "l_txt_a": l_txt_a,
            "l_txt_b": l_txt_b,
            "au_spans": au_spans,
            "raw_au_spans": raw_au_spans,
            "total_aud": total_aud,
            "au_comp_spans": au_comp_spans,
            "total_aud_comp": total_aud_comp,
            "vid_spans": vid_spans,
            "ref_img_spans": ref_img_spans,
            "ref_audio_spans": ref_audio_spans,
            "mod_txt_a": mod_txt_a,
            "mod_txt_b": mod_txt_b,
            "gate_msa": gate_msa,
            "shift_mlp": shift_mlp,
            "scale_mlp": scale_mlp,
            "gate_mlp": gate_mlp,
            "need_a_kv": need_a_kv,
            "need_b_kv": need_b_kv,
            "need_finish_a": (not is_last) and need_a_kv,
            "need_finish_b": (not is_last) and need_b_kv,
            "in_aud_unswapped": in_aud_unswapped,
            "shadow_a_attn_2d": None,
            "shadow_b_attn_2d": None,
            "done_pre": False,
            "has_aud_splice": False,
            "has_aud_comp_splice": False,
        }

    def pre_attention(
        self,
        q_p: torch.Tensor,
        k_p: torch.Tensor,
        v_p: torch.Tensor,
        options: dict[str, Any] | None,
        *,
        seq_axis: int,
    ) -> bool:
        cur = self._cur
        bufs = self._bufs
        if not self.active or cur is None or bufs is None or cur["done_pre"]:
            return False
        b_idx = options.get("block_index") if isinstance(options, dict) else None
        if b_idx is not None and int(b_idx) != int(cur["block_index"]):
            return False
        cur["done_pre"] = True

        if seq_axis == 1:
            q_bh = q_p.transpose(1, 2)
            k_bh = k_p.transpose(1, 2)
            v_bh = v_p.transpose(1, 2)
        else:
            q_bh, k_bh, v_bh = q_p, k_p, v_p

        tx_a = cur["tx_a"]
        tx_b = cur["tx_b"]
        l_txt = cur["l_txt"]
        l_txt_a = cur["l_txt_a"]
        l_txt_b = cur["l_txt_b"]
        heads = cur["heads"]
        head_dim = cur["head_dim"]
        inner = heads * head_dim
        au_spans = cur["au_spans"]
        raw_au_spans = cur.get("raw_au_spans", au_spans)
        total_aud = cur["total_aud"]
        au_comp_spans = cur["au_comp_spans"]
        total_aud_comp = cur["total_aud_comp"]
        vid_spans = cur["vid_spans"]
        ref_img_spans = cur["ref_img_spans"]
        ref_audio_spans = cur["ref_audio_spans"]
        block_index = cur["block_index"]
        in_swap = block_index in self.swap_blocks
        in_aud = bool(au_spans) and (block_index in self.aud_split_blocks)
        in_aud_unswapped = bool(cur.get("in_aud_unswapped", False)) and bool(au_spans)
        k_dtype = k_bh.dtype
        v_dtype = v_bh.dtype
        k_len_main = int(k_bh.shape[2])

        def _extract_q_spans(spans: Sequence[tuple[int, int]]) -> torch.Tensor:
            return (
                q_bh[:, :, spans[0][0] : spans[0][1], :].to(dtype=k_dtype)
                if len(spans) == 1
                else torch.cat([q_bh[:, :, a:b, :].to(dtype=k_dtype) for a, b in spans], dim=2)
            )

        arr_rt = options.get("_h3_audio_ref_router_rt") if isinstance(options, dict) else None
        if arr_rt is not None and not getattr(arr_rt, "active", False):
            arr_rt = None

        def _arr_bias(k_len_cur: int, txt_delta_cur: int) -> torch.Tensor | None:
            if arr_rt is None or not hasattr(arr_rt, "build_q_aud_bias"):
                return None
            return arr_rt.build_q_aud_bias(
                k_len_cur,
                options,
                device=k_bh.device,
                dtype=k_dtype,
                txt_delta=txt_delta_cur,
                tx_b=tx_b,
            )

        # Isolate non-target audio rows (`au_comp_spans`) from target `K_aud` while K_txt_main & V[ref_*] are intact.
        if (in_aud or in_aud_unswapped) and au_comp_spans and total_aud_comp > 0:
            comp_bias = _merge_aud_biases(
                _build_aud_attn_bias(
                    k_len_main, (), au_spans, 0, tx_b, 1.0, k_bh.device, k_dtype
                ),
                _arr_bias(k_len_main, 0),
            )
            cv_comp = _resolve_clause_volume_for_audio(
                options,
                tx_seg=(tx_a, tx_b),
                au_spans=au_comp_spans,
                raw_au_spans=raw_au_spans,
                txt_delta=0,
                k_len=k_len_main,
                device=k_bh.device,
                dtype=k_dtype,
            )
            attn_comp = _run_aud_side_sdpa(
                _extract_q_spans(au_comp_spans),
                k_bh,
                v_bh,
                aud_bias=comp_bias,
                clause_audio=cv_comp,
            )
            comp_buf = bufs.ensure_aud_comp_out(total_aud_comp, heads, head_dim, k_bh.device, attn_comp.dtype)
            comp_buf.copy_(attn_comp)
            cur["has_aud_comp_splice"] = True
            del comp_bias, attn_comp

        keep_heads_b = self._aud_to_vid_keep_map.get(block_index)
        used_keep_heads = False

        if in_aud_unswapped and not self.aud_outside_uses_shadow_a:
            q_aud_u = _extract_q_spans(au_spans)
            gain_u = 1.0 if self.aud_split_blocks else self.aud_to_vid_gain
            open_u = keep_heads_b if (gain_u < 1.0 - 1e-6) else None
            aud_bias_u = _merge_aud_biases(
                _build_aud_attn_bias(
                    k_len_main,
                    vid_spans,
                    au_comp_spans,
                    0,
                    tx_b,
                    gain_u,
                    k_bh.device,
                    k_dtype,
                    heads=heads,
                    open_heads=open_u,
                ),
                _arr_bias(k_len_main, 0),
            )
            if open_u and aud_bias_u is not None and int(aud_bias_u.shape[1]) == heads:
                used_keep_heads = True
            cv_aud_u = _resolve_clause_volume_for_audio(
                options,
                tx_seg=(tx_a, tx_b),
                au_spans=au_spans,
                raw_au_spans=raw_au_spans,
                txt_delta=0,
                k_len=k_len_main,
                device=k_bh.device,
                dtype=k_dtype,
            )
            attn_aud_u = _run_aud_side_sdpa(
                q_aud_u, k_bh, v_bh, aud_bias=aud_bias_u, clause_audio=cv_aud_u
            )
            aud_buf = bufs.ensure_aud_out(total_aud, heads, head_dim, k_bh.device, attn_aud_u.dtype)
            aud_buf.copy_(attn_aud_u)
            cur["has_aud_splice"] = True
            del q_aud_u, attn_aud_u, aud_bias_u

        k_slice = k_bh[:, :, tx_a:tx_b, :]
        v_slice = v_bh[:, :, tx_a:tx_b, :]
        did_save = False

        def _save_main() -> None:
            nonlocal did_save
            if not did_save:
                bufs.k_txt_saved.copy_(k_slice)
                bufs.v_txt_saved.copy_(v_slice)
                did_save = True

        def _restore_main() -> None:
            k_slice.copy_(bufs.k_txt_saved.to(dtype=k_dtype))
            v_slice.copy_(bufs.v_txt_saved.to(dtype=v_dtype))

        need_q_a = (
            cur["need_finish_a"]
            or (in_aud and not self.aud_uses_shadow_b)
            or (in_aud_unswapped and self.aud_outside_uses_shadow_a)
        )
        need_q_b = cur["need_finish_b"] or (in_aud and self.aud_uses_shadow_b)

        if self.dual_shadow and cur["need_b_kv"] and need_q_b:
            assert bufs.q_b is not None and bufs.k_b is not None and bufs.v_b is not None
            take_aud_b = in_aud and self.aud_uses_shadow_b
            txt_delta_b = l_txt_b - l_txt
            aud_bias_b = (
                _merge_aud_biases(
                    _build_aud_attn_bias(
                        k_len_main + txt_delta_b,
                        vid_spans,
                        au_comp_spans,
                        txt_delta_b,
                        tx_b,
                        self.aud_to_vid_gain,
                        k_bh.device,
                        k_dtype,
                        heads=heads,
                        open_heads=keep_heads_b,
                    ),
                    _arr_bias(k_len_main + txt_delta_b, txt_delta_b),
                )
                if take_aud_b
                else None
            )
            if keep_heads_b and aud_bias_b is not None and int(aud_bias_b.shape[1]) == heads:
                used_keep_heads = True
            if l_txt_b == l_txt:
                if not in_swap:
                    _save_main()
                k_slice.copy_(bufs.k_b.to(dtype=k_dtype))
                v_slice.copy_(bufs.v_b.to(dtype=v_dtype))
                k_src_b, v_src_b, own_kv_b = k_bh, v_bh, False
            else:
                k_src_b = torch.cat(
                    [k_bh[:, :, :tx_a, :], bufs.k_b.to(dtype=k_dtype), k_bh[:, :, tx_b:, :]],
                    dim=2,
                )
                v_src_b = torch.cat(
                    [v_bh[:, :, :tx_a, :], bufs.v_b.to(dtype=v_dtype), v_bh[:, :, tx_b:, :]],
                    dim=2,
                )
                own_kv_b = True

            cv_aud_b = (
                _resolve_clause_volume_for_audio(
                    options,
                    tx_seg=(tx_a, tx_b),
                    au_spans=au_spans,
                    raw_au_spans=raw_au_spans,
                    txt_delta=txt_delta_b,
                    k_len=k_len_main + txt_delta_b,
                    device=k_bh.device,
                    dtype=k_dtype,
                )
                if take_aud_b
                else None
            )
            if aud_bias_b is None and cv_aud_b is None:
                q_parts_b: list[torch.Tensor] = []
                if cur["need_finish_b"]:
                    q_parts_b.append(bufs.q_b.to(dtype=k_dtype))
                if take_aud_b:
                    q_parts_b.append(_extract_q_spans(au_spans))
                if q_parts_b:
                    q_comb_b = q_parts_b[0] if len(q_parts_b) == 1 else torch.cat(q_parts_b, dim=2)
                    attn_b = F.scaled_dot_product_attention(q_comb_b, k_src_b, v_src_b, dropout_p=0.0, is_causal=False)
                    off_b = 0
                    if cur["need_finish_b"]:
                        cur["shadow_b_attn_2d"] = (
                            attn_b[:, :, :l_txt_b, :][0]
                            .transpose(0, 1)
                            .reshape(l_txt_b, inner)
                            .to(dtype=bufs.h_shadow_a.dtype)
                        )
                        off_b = l_txt_b
                    if take_aud_b:
                        aud_buf = bufs.ensure_aud_out(total_aud, heads, head_dim, k_bh.device, attn_b.dtype)
                        aud_buf.copy_(attn_b[:, :, off_b : off_b + total_aud, :])
                        cur["has_aud_splice"] = True
                    del q_comb_b, attn_b
            else:
                if cur["need_finish_b"]:
                    txt_vid_bias_b = (
                        _build_aud_attn_bias(
                            k_len_main + txt_delta_b,
                            vid_spans,
                            (),
                            txt_delta_b,
                            tx_b,
                            self.aud_to_vid_gain,
                            k_bh.device,
                            k_dtype,
                        )
                        if take_aud_b and (self.aud_to_vid_gain < 1.0 - 1e-6) and bool(vid_spans)
                        else None
                    )
                    attn_tb = F.scaled_dot_product_attention(
                        bufs.q_b.to(dtype=k_dtype),
                        k_src_b,
                        v_src_b,
                        attn_mask=txt_vid_bias_b,
                        dropout_p=0.0,
                        is_causal=False,
                    )
                    cur["shadow_b_attn_2d"] = (
                        attn_tb[0].transpose(0, 1).reshape(l_txt_b, inner).to(dtype=bufs.h_shadow_a.dtype)
                    )
                    del attn_tb, txt_vid_bias_b
                if take_aud_b:
                    q_aud_b = _extract_q_spans(au_spans)
                    attn_ab = _run_aud_side_sdpa(
                        q_aud_b, k_src_b, v_src_b, aud_bias=aud_bias_b, clause_audio=cv_aud_b
                    )
                    aud_buf = bufs.ensure_aud_out(total_aud, heads, head_dim, k_bh.device, attn_ab.dtype)
                    aud_buf.copy_(attn_ab)
                    cur["has_aud_splice"] = True
                    del q_aud_b, attn_ab
                del aud_bias_b
            if own_kv_b:
                del k_src_b, v_src_b
            if l_txt_b == l_txt and not in_swap:
                _restore_main()

        run_shadow_a_sdpa = False
        if cur["need_a_kv"] and need_q_a:
            take_aud_a = (in_aud and not self.aud_uses_shadow_b) or (
                in_aud_unswapped and self.aud_outside_uses_shadow_a
            )
            aud_gain_a = self.aud_to_vid_gain if in_aud else 1.0
            txt_delta_a = l_txt_a - l_txt
            aud_bias_a = (
                _merge_aud_biases(
                    _build_aud_attn_bias(
                        k_len_main + txt_delta_a,
                        vid_spans,
                        au_comp_spans,
                        txt_delta_a,
                        tx_b,
                        aud_gain_a,
                        k_bh.device,
                        k_dtype,
                        heads=heads,
                        open_heads=keep_heads_b if in_aud else None,
                    ),
                    _arr_bias(k_len_main + txt_delta_a, txt_delta_a),
                )
                if take_aud_a
                else None
            )
            if in_aud and keep_heads_b and aud_bias_a is not None and int(aud_bias_a.shape[1]) == heads:
                used_keep_heads = True
            if cur["need_finish_a"] or take_aud_a:
                run_shadow_a_sdpa = True
                if l_txt_a == l_txt:
                    if not in_swap:
                        _save_main()
                    k_slice.copy_(bufs.k_a.to(dtype=k_dtype))
                    v_slice.copy_(bufs.v_a.to(dtype=v_dtype))
                    k_src_a, v_src_a, own_kv_a = k_bh, v_bh, False
                else:
                    k_src_a = torch.cat(
                        [k_bh[:, :, :tx_a, :], bufs.k_a.to(dtype=k_dtype), k_bh[:, :, tx_b:, :]],
                        dim=2,
                    )
                    v_src_a = torch.cat(
                        [v_bh[:, :, :tx_a, :], bufs.v_a.to(dtype=v_dtype), v_bh[:, :, tx_b:, :]],
                        dim=2,
                    )
                    own_kv_a = True

                cv_aud_a = (
                    _resolve_clause_volume_for_audio(
                        options,
                        tx_seg=(tx_a, tx_b),
                        au_spans=au_spans,
                        raw_au_spans=raw_au_spans,
                        txt_delta=txt_delta_a,
                        k_len=k_len_main + txt_delta_a,
                        device=k_bh.device,
                        dtype=k_dtype,
                    )
                    if take_aud_a
                    else None
                )
                if aud_bias_a is None and cv_aud_a is None:
                    q_parts_a: list[torch.Tensor] = []
                    if cur["need_finish_a"]:
                        q_parts_a.append(bufs.q_a.to(dtype=k_dtype))
                    if take_aud_a:
                        q_parts_a.append(_extract_q_spans(au_spans))
                    q_comb_a = q_parts_a[0] if len(q_parts_a) == 1 else torch.cat(q_parts_a, dim=2)
                    attn_a = F.scaled_dot_product_attention(q_comb_a, k_src_a, v_src_a, dropout_p=0.0, is_causal=False)
                    off_a = 0
                    if cur["need_finish_a"]:
                        cur["shadow_a_attn_2d"] = (
                            attn_a[:, :, :l_txt_a, :][0]
                            .transpose(0, 1)
                            .reshape(l_txt_a, inner)
                            .to(dtype=bufs.h_shadow_a.dtype)
                        )
                        off_a = l_txt_a
                    if take_aud_a:
                        aud_buf = bufs.ensure_aud_out(total_aud, heads, head_dim, k_bh.device, attn_a.dtype)
                        aud_buf.copy_(attn_a[:, :, off_a : off_a + total_aud, :])
                        cur["has_aud_splice"] = True
                    del q_comb_a, attn_a
                else:
                    if cur["need_finish_a"]:
                        txt_vid_bias_a = (
                            _build_aud_attn_bias(
                                k_len_main + txt_delta_a,
                                vid_spans,
                                (),
                                txt_delta_a,
                                tx_b,
                                self.aud_to_vid_gain,
                                k_bh.device,
                                k_dtype,
                            )
                            if (
                                take_aud_a
                                and in_aud
                                and (not in_swap)
                                and (self.aud_to_vid_gain < 1.0 - 1e-6)
                                and bool(vid_spans)
                            )
                            else None
                        )
                        attn_ta = F.scaled_dot_product_attention(
                            bufs.q_a.to(dtype=k_dtype),
                            k_src_a,
                            v_src_a,
                            attn_mask=txt_vid_bias_a,
                            dropout_p=0.0,
                            is_causal=False,
                        )
                        cur["shadow_a_attn_2d"] = (
                            attn_ta[0].transpose(0, 1).reshape(l_txt_a, inner).to(dtype=bufs.h_shadow_a.dtype)
                        )
                        del attn_ta, txt_vid_bias_a
                    if take_aud_a:
                        q_aud_a = _extract_q_spans(au_spans)
                        attn_aa = _run_aud_side_sdpa(
                            q_aud_a, k_src_a, v_src_a, aud_bias=aud_bias_a, clause_audio=cv_aud_a
                        )
                        aud_buf = bufs.ensure_aud_out(total_aud, heads, head_dim, k_bh.device, attn_aa.dtype)
                        aud_buf.copy_(attn_aa)
                        cur["has_aud_splice"] = True
                        del q_aud_a, attn_aa
                    del aud_bias_a
                if own_kv_a:
                    del k_src_a, v_src_a
                if l_txt_a == l_txt and not in_swap:
                    _restore_main()
        elif in_swap and cur["need_a_kv"]:
            k_slice.copy_(bufs.k_a.to(dtype=k_dtype))
            v_slice.copy_(bufs.v_a.to(dtype=v_dtype))

        if (cur["has_aud_splice"] or cur["has_aud_comp_splice"]) and arr_rt is not None:
            arr_rt._handled_block = block_index
            arr_rt.reset_pending()

        # Multimodal ref_img / ref_audio in-place V mutations disarmed (safe no-op).

        if used_keep_heads:
            self.stats["aud_vid_keep_blocks"] += 1
        if in_swap:
            self.stats["kv_swaps"] += 1
        if run_shadow_a_sdpa or (self.dual_shadow and cur["need_b_kv"]) or in_aud_unswapped:
            self.stats["shadow_blocks"] += 1
        self.stats["blocks_touched"].append(block_index)
        return True

    def reset_pre_block(self) -> None:
        cur = self._cur
        if cur is not None:
            cur["done_pre"] = False
            cur["has_aud_splice"] = False
            cur["has_aud_comp_splice"] = False

    def post_attention(
        self,
        out_main: torch.Tensor,
        *,
        nhd: bool = False,
        skip_output_reshape: bool = False,
    ) -> None:
        cur = self._cur
        bufs = self._bufs
        if not self.active or cur is None or bufs is None:
            return

        def _splice_spans(src_bhnd: torch.Tensor | None, spans: Sequence[tuple[int, int]], total_len: int) -> bool:
            if src_bhnd is None or not spans or total_len <= 0:
                return False
            off = 0
            if nhd:
                src = src_bhnd.transpose(1, 2).to(dtype=out_main.dtype)
                for a, b in spans:
                    n_seg = b - a
                    out_main[:, a:b, :, :].copy_(src[:, off : off + n_seg, :, :])
                    off += n_seg
            elif skip_output_reshape:
                src = src_bhnd.to(dtype=out_main.dtype)
                for a, b in spans:
                    n_seg = b - a
                    out_main[:, :, a:b, :].copy_(src[:, :, off : off + n_seg, :])
                    off += n_seg
            else:
                inner = cur["heads"] * cur["head_dim"]
                src_2d = src_bhnd[0].transpose(0, 1).reshape(1, total_len, inner).to(dtype=out_main.dtype)
                for a, b in spans:
                    n_seg = b - a
                    out_main[:, a:b, :].copy_(src_2d[:, off : off + n_seg, :])
                    off += n_seg
            return True

        if cur.get("has_aud_splice"):
            if _splice_spans(bufs.aud_out_bhnd, cur["au_spans"], cur["total_aud"]):
                self.stats["aud_splices"] += 1
            cur["has_aud_splice"] = False
        if cur.get("has_aud_comp_splice"):
            _splice_spans(bufs.aud_comp_out_bhnd, cur["au_comp_spans"], cur["total_aud_comp"])
            cur["has_aud_comp_splice"] = False

    def finish_block(self, block_index: int, out: Any) -> None:
        cur = self._cur
        bufs = self._bufs
        self._cur = None
        if not self.active or cur is None or bufs is None:
            return
        if int(cur["block_index"]) != int(block_index) or block_index >= (self.n_blocks - 1):
            return
        from comfy.ldm.minimax.model import _mod_gate, _mod_scale_shift

        block = cur["block"]
        gate_msa = cur["gate_msa"]
        shift_mlp = cur["shift_mlp"]
        scale_mlp = cur["scale_mlp"]
        gate_mlp = cur["gate_mlp"]

        if cur["need_finish_a"] and cur["shadow_a_attn_2d"] is not None:
            mod_txt_a = cur["mod_txt_a"]
            attn_out = block.attn.out_proj(cur["shadow_a_attn_2d"])
            cur["shadow_a_attn_2d"] = None
            _mod_gate(bufs.h_shadow_a, gate_msa, attn_out, mod_txt_a)
            del attn_out
            h_mlp = _mod_scale_shift(block.norm2(bufs.h_shadow_a), shift_mlp, scale_mlp, mod_txt_a)
            _mod_gate(bufs.h_shadow_a, gate_mlp, block.mlp(h_mlp), mod_txt_a)
            del h_mlp

        if (
            cur["need_finish_b"]
            and cur["shadow_b_attn_2d"] is not None
            and bufs.h_shadow_b is not None
        ):
            mod_txt_b = cur["mod_txt_b"]
            attn_out_b = block.attn.out_proj(cur["shadow_b_attn_2d"])
            cur["shadow_b_attn_2d"] = None
            _mod_gate(bufs.h_shadow_b, gate_msa, attn_out_b, mod_txt_b)
            del attn_out_b
            h_mlp_b = _mod_scale_shift(block.norm2(bufs.h_shadow_b), shift_mlp, scale_mlp, mod_txt_b)
            _mod_gate(bufs.h_shadow_b, gate_mlp, block.mlp(h_mlp_b), mod_txt_b)
            del h_mlp_b


class H3SteerBlockPatch:
    """Stateless per-clone `patches_replace['dit'][('double_block', i)]` adapter."""

    def __init__(self, block_index: int, previous: Any = None) -> None:
        self.block_index = int(block_index)
        self.previous = previous

    def __call__(self, args: dict[str, Any], extra_args: dict[str, Any]) -> dict[str, Any]:
        to = args.get("transformer_options")
        rt = to.get("_h3_steer_runtime") if isinstance(to, dict) else None
        if rt is not None and getattr(rt, "active", False):
            with pause_malloc_graph_ctx(), torch.no_grad():
                rt.prepare_block(self.block_index, args)
        orig_blk = extra_args["original_block"]
        out = orig_blk(args) if self.previous is None else self.previous(args, extra_args)
        if rt is not None and getattr(rt, "active", False):
            with pause_malloc_graph_ctx(), torch.no_grad():
                rt.finish_block(self.block_index, out)
        return out

    def to(self, device_or_dtype: Any):
        if hasattr(self.previous, "to"):
            self.previous = self.previous.to(device_or_dtype)
        return self

    def cleanup(self) -> None:
        if hasattr(self.previous, "cleanup"):
            self.previous.cleanup()

    def models(self) -> list[Any]:
        if hasattr(self.previous, "models"):
            return list(self.previous.models())
        return []


def has_steer_block_patch(patch: Any) -> bool:
    """Walk `.previous` chain to detect an already-installed `H3SteerBlockPatch`."""
    cur = patch
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        if isinstance(cur, H3SteerBlockPatch):
            return True
        seen.add(id(cur))
        cur = getattr(cur, "previous", None)
    return False


_RUNTIME_LABELS: dict[str, str] = {
    "_h3_steer_runtime": "an active 1x H3SteerRuntime (MiniMaxH3QueryRouter)",
    "_h3_spatial_qr_rt": "MiniMaxH3SpatialQueryRouter",
    "_h3_clause_volume_cfg": "MiniMaxH3ClauseVolume",
    "_h3_artic_router_active": "MiniMaxH3ArticulationRouter",
    "_h3_audio_ref_router_rt": "MiniMaxH3AudioRefRouter",
    "_h3_reference_binding_rt": "MiniMaxH3ReferenceBinding",
}

_RUNTIME_CONFLICTS: dict[str, tuple[str, ...]] = {
    "_h3_steer_runtime": ("_h3_steer_runtime", "_h3_spatial_qr_rt"),
    "_h3_spatial_qr_rt": (
        "_h3_steer_runtime",
        "_h3_clause_volume_cfg",
        "_h3_artic_router_active",
        "_h3_audio_ref_router_rt",
        "_h3_reference_binding_rt",
    ),
    "_h3_clause_volume_cfg": (
        "_h3_spatial_qr_rt",
        "_h3_artic_router_active",
        "_h3_reference_binding_rt",
    ),
    "_h3_artic_router_active": (
        "_h3_spatial_qr_rt",
        "_h3_clause_volume_cfg",
        "_h3_reference_binding_rt",
    ),
    "_h3_audio_ref_router_rt": ("_h3_spatial_qr_rt",),
    "_h3_reference_binding_rt": (
        "_h3_spatial_qr_rt",
        "_h3_clause_volume_cfg",
        "_h3_artic_router_active",
    ),
}


def check_runtime_conflicts(
    transformer_options: Any,
    current_key: str,
    *,
    current_label: str,
) -> None:
    """Raise ValueError when `transformer_options` holds a step-incompatible H3 runtime."""
    if not isinstance(transformer_options, Mapping):
        return
    for conflict_key in _RUNTIME_CONFLICTS.get(current_key, ()):
        val = transformer_options.get(conflict_key)
        is_active = bool(val) if conflict_key == "_h3_artic_router_active" else (val is not None)
        if is_active:
            other = _RUNTIME_LABELS.get(conflict_key, conflict_key)
            verb = "cannot stack with" if conflict_key == current_key else "cannot share the same sampler step with"
            raise ValueError(
                f"{current_label} {verb} {other}; "
                "separate their start/end_percent windows or disable one of the hooks."
            )


def check_double_block_compatible(
    model_clone: Any,
    *,
    orig_model: Any = None,
    node_label: str,
    frozen_cache_msg: str | None = None,
    forbid_object_patched_attn: bool = False,
) -> dict[Any, Any]:
    """Validate `double_block` hook compatibility and return `patches_replace['dit']`."""
    from comfy.patcher_extension import WrappersMP

    t_opts = getattr(model_clone, "model_options", {}).setdefault("transformer_options", {})
    dm_wrappers = getattr(model_clone, "wrappers", {}).get(WrappersMP.DIFFUSION_MODEL, {})
    dit_replaces = t_opts.get("patches_replace", {}).get("dit", {})
    if (
        (orig_model is not None and hasattr(orig_model, "_h3_frozen_video_cache"))
        or hasattr(model_clone, "_h3_frozen_video_cache")
        or any("frozen_video_cache" in str(wk) for wk in dm_wrappers)
    ):
        raise ValueError(
            frozen_cache_msg
            or f"{node_label} cannot stack with MiniMaxH3FrozenVideoCache (cached steps skip double_block hooks)"
        )
    for b_patch in dit_replaces.values():
        b_mod = getattr(b_patch, "__module__", "") or ""
        b_qname = getattr(b_patch, "__qualname__", "") or ""
        if "nodes_sparse_attention" in b_mod or "make_h3_block_patch" in b_qname:
            raise ValueError(
                f"{node_label} requires dense optimized_attention or MiniMaxH3Sol, "
                "not core chunked BlockSparseAttention"
            )
    if forbid_object_patched_attn:
        for key, patched in getattr(model_clone, "object_patches", {}).items():
            if not str(key).endswith(".forward"):
                continue
            parts = str(key).rsplit(".", 2)
            owner = parts[-2].lower() if len(parts) >= 2 else ""
            if "attn" not in owner or "cross" in owner or owner == "attn2":
                continue
            if getattr(patched, "_uses_optimized_attention", False):
                continue
            raise ValueError(
                f"{node_label} cannot run with object-patched attention forward ({key}, e.g. "
                "MiniMaxH3SageAttention — even under MiniMaxH3Sol, Step 0 bypasses optimized_attention_override). "
                "Use ModelAttentionBackend('comfy kitchen attention') with optional MiniMaxH3Sol instead."
            )
    return dit_replaces


def delegate_attention_override(
    previous: Any,
    func: Any,
    q: Any,
    k: Any,
    v: Any,
    heads: Any,
    *,
    mask: Any = None,
    attn_precision: Any = None,
    skip_reshape: bool = False,
    skip_output_reshape: bool = False,
    **kwargs: Any,
) -> Any:
    """Forward an `optimized_attention_override` call to `previous` or `func`, preserving container ownership."""
    if not torch.is_tensor(q):
        if previous is not None and getattr(previous, "container_function", None) is not None:
            return previous.container_function(
                q,
                k,
                v,
                heads,
                mask=mask,
                attn_precision=attn_precision,
                skip_reshape=skip_reshape,
                skip_output_reshape=skip_output_reshape,
                **kwargs,
            )
        q, k, v = q.take(), k.take(), v.take()
    target = functools.partial(previous, func) if callable(previous) else func
    return target(
        q,
        k,
        v,
        heads,
        mask=mask,
        attn_precision=attn_precision,
        skip_reshape=skip_reshape,
        skip_output_reshape=skip_output_reshape,
        **kwargs,
    )


def make_steer_attention_override(previous: Any = None) -> Callable[..., Any]:
    """Build call-local `optimized_attention_override` delegating cleanly to `previous`."""

    def override(
        func,
        q,
        k,
        v,
        heads,
        mask=None,
        attn_precision=None,
        skip_reshape=False,
        skip_output_reshape=False,
        **kwargs,
    ):
        options = kwargs.get("transformer_options")

        def _pass_through(q_u, k_u, v_u):
            return delegate_attention_override(
                previous,
                func,
                q_u,
                k_u,
                v_u,
                heads,
                mask=mask,
                attn_precision=attn_precision,
                skip_reshape=skip_reshape,
                skip_output_reshape=skip_output_reshape,
                **kwargs,
            )

        rt = options.get("_h3_steer_runtime") if isinstance(options, dict) else None
        if rt is None or not getattr(rt, "active", False) or not skip_reshape or mask is not None:
            return _pass_through(q, k, v)

        q_p = q if torch.is_tensor(q) else q.peek()
        k_p = k if torch.is_tensor(k) else k.peek()
        v_p = v if torch.is_tensor(v) else v.peek()
        if q_p.ndim != 4 or k_p.ndim != 4 or v_p.ndim != 4:
            return _pass_through(q, k, v)

        did_set_gain = False
        ran_pre = False
        try:
            with pause_malloc_graph_ctx(), torch.no_grad():
                did_set_gain = _apply_audio_gain_bhnd(k_p, v_p, options)
                ran_pre = rt.pre_attention(q_p, k_p, v_p, options, seq_axis=2)
            del q_p, k_p, v_p
            out_main = _pass_through(q, k, v)
            if ran_pre:
                with pause_malloc_graph_ctx(), torch.no_grad():
                    rt.post_attention(out_main, nhd=False, skip_output_reshape=bool(skip_output_reshape))
            return out_main
        finally:
            if did_set_gain and isinstance(options, dict):
                options.pop("_h3_audio_gain_applied", None)

    if getattr(previous, "container_function", None) is not None:
        override.container_function = functools.partial(override, None)
    override.h3_steer_override = True
    override.h3_previous = previous
    return override


def h3_steer_attn_seam_pre(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    transformer_options: Any,
    *,
    seq_axis: int = 1,
) -> bool:
    """Seam called from `attention.py::make_minimax_attn_forward` on standalone Sage/LSE paths."""
    rt = transformer_options.get("_h3_steer_runtime") if isinstance(transformer_options, dict) else None
    if rt is None or not getattr(rt, "active", False):
        return False
    with pause_malloc_graph_ctx(), torch.no_grad():
        return bool(rt.pre_attention(q, k, v, transformer_options, seq_axis=seq_axis))


def h3_steer_attn_seam_reset_block(transformer_options: Any) -> None:
    """Reset per-block seam latch if Sage falls back to `_stock_forward`."""
    rt = transformer_options.get("_h3_steer_runtime") if isinstance(transformer_options, dict) else None
    if rt is not None and getattr(rt, "active", False):
        rt.reset_pre_block()


def h3_steer_attn_seam_post(
    out_main: torch.Tensor,
    transformer_options: Any,
    *,
    nhd: bool = True,
    skip_output_reshape: bool = False,
) -> None:
    """Splice `aud_out_bhnd` before `out_proj` on standalone Sage/LSE paths."""
    rt = transformer_options.get("_h3_steer_runtime") if isinstance(transformer_options, dict) else None
    if rt is None or not getattr(rt, "active", False):
        return
    with pause_malloc_graph_ctx(), torch.no_grad():
        rt.post_attention(out_main, nhd=nhd, skip_output_reshape=bool(skip_output_reshape))


def install_steer_block_hooks(
    model_clone: Any,
    dm: Any,
    *,
    key_prefix: str,
    node_label: str = "MiniMaxH3QueryRouter",
) -> H3SteerStepWorkspace:
    """Validate H3 compatibility, attach reusable `H3SteerBlockPatch` hooks, and return workspace."""
    from comfy.patcher_extension import CallbacksMP

    dit_replaces = check_double_block_compatible(
        model_clone,
        node_label=node_label,
        frozen_cache_msg=(
            f"{node_label} block_band / 1x stream split cannot be combined with MiniMaxH3FrozenVideoCache "
            "(cached steps skip double_block hooks)"
        ),
    )
    ws = H3SteerStepWorkspace()
    model_clone.add_callback_with_key(
        CallbacksMP.ON_CLEANUP,
        f"{key_prefix}_workspace",
        lambda *args, _ws=ws, **kwargs: _ws.clear(),
    )
    for b_idx in range(len(dm.blocks)):
        existing = dit_replaces.get(("double_block", b_idx))
        if not has_steer_block_patch(existing):
            model_clone.set_model_patch_replace(
                H3SteerBlockPatch(b_idx, previous=existing),
                "dit",
                "double_block",
                b_idx,
            )
    return ws

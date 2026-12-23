"""SageAttention forward for MiniMax H3's packed self-attention.

H3 runs one unmasked self-attention per DiT block over the whole packed
`[text | cond | audio | video]` sequence -- 56 heads, head_dim 128, no
mask anywhere. That is exactly the shape SageAttention's sm89 INT8-QK /
FP8-PV kernel is built for, and at the node's default canvas it lands
about 2.7x ahead of torch's flash backend.

Replacing the block's `forward` rather than going through ComfyUI's
`optimized_attention` buys two things:

  - q/k/v stay in NHD, the layout `qkv_proj` already produces, instead of
    being transposed into HND and back.
  - the float q/k/v can be handed to sage as a list it takes ownership
    of, so they are released as soon as their quantized forms exist
    rather than at the end of the call.

Everything else -- the fused RMSNorm + split-half RoPE, the output
projection -- is left exactly as the stock forward's *inference* path does
it, including running in place on the qkv buffer. The stock forward also
has a `comfy.model_management.in_training` branch that calls the
non-in-place `rms_rope_split_half`; this file does not mirror it, because
sageattn has no backward and a training step through this forward would
fail at the kernel regardless of which rope variant ran.
"""

from __future__ import annotations

import functools
import inspect
import logging

import torch

# ComfyUI imports this as a package member, so the relative form is correct
# there. `bench/check_override_routing.py` and `bench/check_lowvram_handoff.py`
# import `attention` top-level, where a relative import raises
# "attempted relative import with no known parent package" -- which is exactly
# what happened between 2026-08-13 (when h3_trace arrived) and 2026-08-14: both
# checks died at import and nobody ran them, so the breakage was invisible.
# Support both, rather than making two checks depend on how this file is loaded.
try:
    from . import h3_trace as _trace
    from . import h3_capture as _capture
    from . import h3_layout as _h3layout
    from . import steer_attention_hooks as _steer_hooks
    from .block_spec import parse_blocks as _parse_blocks
    from .steering import lse_surgery as _lse_surgery
except ImportError:                              # loaded as a top-level module
    import h3_trace as _trace
    import h3_capture as _capture
    import h3_layout as _h3layout
    import steer_attention_hooks as _steer_hooks
    from block_spec import parse_blocks as _parse_blocks
    from steering import lse_surgery as _lse_surgery

logger = logging.getLogger(__name__)

_FALLBACK_LOGGED = False


def _log_fallback_once(exc):
    global _FALLBACK_LOGGED
    if not _FALLBACK_LOGGED:
        _FALLBACK_LOGGED = True
        logger.warning(
            "[h3] sage kernel raised (%s: %s); this block and any "
            "later failure fall back to ComfyUI's attention for the rest of "
            "the run. The render continues, just without sage.",
            type(exc).__name__, exc,
        )


def reset_fallback_state():
    """Let the next run report a fallback again instead of staying quiet."""
    global _FALLBACK_LOGGED
    _FALLBACK_LOGGED = False


def _sage():
    """Import sageattention lazily so a missing install is a node-time
    error the user can read, not an import-time traceback at startup."""
    try:
        import sageattention
    except ImportError as exc:
        raise RuntimeError(
            "sageattention is not installed in this ComfyUI's environment. "
            "This node needs the Ada fork (SageAttention-ada) built from "
            "source; see the README."
        ) from exc
    return sageattention


# mode -> (attribute on sageattention, extra kwargs). "auto" lets sage's
# own dispatcher pick, which is correct on every card we support; the
# explicit entries exist so a suspected accuracy problem can be bisected
# without editing code.
#
# A `None` attribute means "go through sageattn_consume", which releases
# the float q/k/v as soon as they are quantized. sageattn_consume applies
# its pv_accum_dtype with setdefault, so naming one here overrides the
# dispatcher's pick without giving up that release -- which matters,
# because on Ada "auto" already resolves to fp8++ and a user picking it
# explicitly would otherwise silently lose ~435 MiB per call for nothing.
# Only the fp16 kernel has no consuming entry point.
# `fp8++` against `fp8` is NOT an isolation of the accumulator, however much
# the key names suggest it. Upstream, `fp32+fp16` also co-varies the V
# quantization scale_max (2.25 against 448.0, `sageattention/core.py`), so the
# two arms differ in the quantized V tensor as well. Any rtol or wall-clock
# delta between them is the pair, not the accumulator -- confirmed against the
# fork's source 2026-08-13. Do not report one as "the cost of fp16 accum".
#
# Related, because it has already caused one wrong assumption: `fp32+fp16` is
# fp16 accumulation at INSTRUCTION granularity flushed into an fp32 register
# accumulator, not pure fp16 accumulation. The pure form is unimplemented
# upstream and trips a `static_assert(..., "half is WIP")`.
#
# This is also the sm89 DEFAULT, which `auto` already resolves to. It is the
# baseline every arm here is measured against, not a knob left unturned.
#
# `auto` IS THE ROTATED MODE since 2026-09-19 (the owner: "auto = fp8++
# rotated"). Until then it passed nothing and let sage's dispatcher pick, which
# on Ada is plain fp8++. The reasoning: `auto` is what someone picks when they
# want the best this node can do, and on H3 captures the rotated quantizer is
# the most accurate INT8 arm on every captured block for about one percent of
# the call (data/results/2026-09-17_sage_qk_rotate_kernel.json). What it
# costs: a graph on `auto` renders a DIFFERENT SAMPLE from the same graph
# before that date, and a record that says `sage_mode: auto` means plain fp8++
# before it and rotated after. `auto (dispatcher)` keeps the old meaning for
# reproducing those. `auto` never raises on an older sage: it drops the
# rotation and says so (see `_resolve_mode`). No clip has been judged with
# rotation against without at the length its prompt was written for; that pair
# is owed.
MODES = {
    "auto": (None, {"pv_accum_dtype": "fp32+fp16", "qk_rotate": True}),
    "auto (dispatcher)": (None, {}),
    "fp8++ (fastest)": (None, {"pv_accum_dtype": "fp32+fp16"}),
    # fp8++ with the fork's per-head q/k channel rebalancing inside the INT8
    # quantizer (sage fork v0.7.19, `qk_balance`): exact for the attention
    # math, gated per head, measured -22.9% INT8 error on H3's block 49 and
    # neutral elsewhere for +0.7% call time and no memory. Off in the fork;
    # this mode is how a graph turns it on. docs/h3_block49_quant_error.md.
    "fp8++ balanced": (None, {"pv_accum_dtype": "fp32+fp16", "qk_balance": True}),
    # fp8++ with the fork's fused Hadamard rotation of q/k inside the INT8
    # quantizer (sage fork v0.7.20, `qk_rotate`): exact for the attention math,
    # no statistics and no gate, the same matrix kitchen's rotated INT8 kernels
    # use. On H3 captures it removes about half of block 49's error where the
    # balanced mode removes about a third, is a few percent better on every
    # other captured block, and costs about one percent of the call
    # (data/results/2026-09-17_sage_qk_rotate_kernel.json). An alternative to
    # the balanced mode, not an addition: with rotation on the balance factor
    # finds nothing to do. No clip has been judged with it yet.
    "fp8++ rotated": (None, {"pv_accum_dtype": "fp32+fp16", "qk_rotate": True}),
    "fp8": (None, {"pv_accum_dtype": "fp32+fp32"}),
    "fp16 (most accurate)": ("sageattn_qk_int8_pv_fp16_cuda", {"pv_accum_dtype": "fp32"}),
}


_CLONE_V_BY_DEVICE = {}


def _prefers_cloned_v(device):
    """Ask sage whether cloning v pays on `device`, once per device.

    This is the half of the clone decision we cannot answer ourselves.
    `mode_releases_qkv` covers the mode; sage covers the arch, and owns
    flipping the answer if its own fused-case peak ever drops below what a
    cloning caller can reach -- at which point the clone becomes a cost while
    the release it depends on is still happening. Gating on the predicate
    rather than on an arch set means that reaches us on upgrade.

    Asked with the device the tensors are actually on, not the one the model
    was patched from: ComfyUI patches before loading or casting, so at patch
    time the model can still be on the CPU, and on a multi-GPU box that bakes
    an answer for the wrong card. The predicate is a list index behind an
    import-time table, so calling it per forward would be free anyway; the
    cache is only here to keep the hot path free of attribute lookups.
    """
    if device.type != "cuda":
        # Our kernels are CUDA-only, so this call is already on its way to a
        # fallback. Sage raises on a non-CUDA device rather than answering,
        # deliberately -- and a raise here would escape the try/except that
        # makes that fallback graceful.
        return False

    index = device.index if device.index is not None else torch.cuda.current_device()
    hit = _CLONE_V_BY_DEVICE.get(index)
    if hit is None:
        predicate = getattr(_sage(), "sageattn_consume_prefers_cloned_v", None)
        # A fork old enough to have `sageattn_consume` but not the predicate
        # keeps the behaviour it already had rather than silently losing the
        # saving. build_kernel is what enforces the floor on fork age.
        hit = True if predicate is None else bool(predicate(index))
        _CLONE_V_BY_DEVICE[index] = hit
    return hit


def mode_releases_qkv(mode):
    """Whether `mode`'s kernel frees the float q/k/v as soon as it quantizes.

    Only the modes that go through `sageattn_consume` do. It decides whether
    cloning v is worth paying for: measured at seq=41822, the clone saves
    286 MiB on a releasing kernel and costs 571 MiB on one that holds q/k/v
    for the whole call. Note that sage itself only takes the early-release
    path on the sm89-family fp8 kernels; on an arch that falls back to the
    ordinary path this still returns True and the clone is a small loss.
    """
    return MODES[mode][0] is None


def build_kernel(mode):
    """Return `(fn(qkv_list, **kw) -> NHD output, kwargs)` for `mode`."""
    sa = _sage()
    if not hasattr(sa, "sageattn_consume"):
        raise RuntimeError(
            "The installed sageattention has no sageattn_consume(). This "
            "node needs the Ada fork at a version that provides it; a stock "
            "SageAttention install will not work."
        )

    attr, extra = MODES[mode]
    # The fork's entry points take **kwargs and ignore what they do not know,
    # so a mode that names a newer keyword would run as a plain call on an
    # older build, with no error and a render that looks like any other.
    for keyword, since in (("qk_balance", "v0.7.19"), ("qk_rotate", "v0.7.20")):
        if keyword in extra:
            import inspect
            params = inspect.signature(sa.sageattn_qk_int8_pv_fp8_cuda).parameters
            if keyword not in params and mode == "auto":
                # `auto` must run everywhere: fall back to what it meant before
                # 2026-09-19 and say so once, rather than refuse a render.
                logging.warning(f"[h3-sage] mode 'auto' wants {keyword} (sage fork {since} or later) and the "
                                "installed sageattention has none; running plain fp8++ instead")
                extra = {k: v for k, v in extra.items() if k != keyword}
                continue
            if keyword not in params:
                raise RuntimeError(
                    f"mode {mode!r} needs a sageattention with {keyword} on "
                    f"sageattn_qk_int8_pv_fp8_cuda (the Ada fork at {since} or later); "
                    "the installed one has no such keyword."
                )
    # A note for anyone arriving from KJNodes' "pad V to CTA_K=128 in H3 mem-eff
    # sage sm90" fix: that bug is not reachable from here. It comes from
    # reimplementing sage's internals and skipping the kv_len pad that the
    # top-level sm90 entry point does. We go through sageattn_consume, whose
    # fp8 dispatch is gated on arch in {sm89, sm100, sm120, sm121} -- sm90
    # never reaches the fp8 kernel on this path.
    base_kwargs = {
        "tensor_layout": "NHD",
        "is_causal": False,
        # H3 self-attention is unmasked, and ComfyUI passes smooth_k=False
        # on its own sage path. Keeping it off avoids a K-mean pass that
        # buys nothing measurable at these shapes.
        #
        # It is also what makes the `clone_v` below pay. With smooth_k=True,
        # `per_thread_int8` allocates q_int8/k_int8 before evaluating
        # `k = k - km`, so a full bf16 copy of K sits on top of them and eats
        # the saving: the clone goes from -286 MiB to +286 MiB at seq=41822.
        # Turning this on means turning that off. Measured in the fork's
        # `tests/test_sageattn_consume.py`.
        "smooth_k": False,
        **extra,
    }

    if attr is None:
        return sa.sageattn_consume, base_kwargs

    # No consuming entry point for this kernel: unpacking the list binds
    # q/k/v into this frame for the duration of the call, so the tensors
    # stay alive and the memory saving is lost. Correct, just heavier --
    # acceptable for a diagnostic mode, and called out in the tooltip.
    kernel = getattr(sa, attr)

    def call_without_release(qkv, **kw):
        q, k, v = qkv
        qkv.clear()
        return kernel(q, k, v, **kw)

    return call_without_release, base_kwargs


def step_sigma(transformer_options) -> float | None:
    """Return the current step's scalar sigma with at most one CUDA->CPU sync per step.

    Caches `(sigmas_tensor, float_value)` inside `transformer_options["_h3_step_sigma_cache"]`
    keyed by tensor identity (`cached[0] is sigmas`), so CPython id recycling across steps
    cannot alias and CPU/list sigmas incur zero synchronization.
    """
    if not isinstance(transformer_options, dict):
        return None
    sig = transformer_options.get("sigmas")
    if sig is None:
        return None
    if not torch.is_tensor(sig):
        return float(sig[0])
    if sig.device.type == "cpu":
        return float(sig.reshape(-1)[0].item())
    cached = transformer_options.get("_h3_step_sigma_cache")
    if cached is not None and cached[0] is sig:
        return cached[1]
    val = float(sig.reshape(-1)[0].item())
    transformer_options["_h3_step_sigma_cache"] = (sig, val)
    return val


def resolve_audio_gain_plan(transformer_options, tokens: int | None = None) -> dict | None:
    """Return an active `minimax_h3_audio_gain` plan for this attention call, or None."""
    if not isinstance(transformer_options, dict):
        return None
    if transformer_options.get("_h3_audio_gain_applied"):
        return None
    cfg = transformer_options.get("minimax_h3_audio_gain")
    if not isinstance(cfg, dict) or not cfg:
        return None
    kg = float(cfg.get("key_gain", 1.0))
    vg = float(cfg.get("value_gain", 1.0))
    if abs(kg - 1.0) <= 1e-6 and abs(vg - 1.0) <= 1e-6:
        return None
    layout = transformer_options.get("minimax_h3_layout")
    if layout is None:
        return None
    lay_seq_len = getattr(layout, "seq_len", None)
    if tokens is not None and lay_seq_len is not None and int(lay_seq_len) != int(tokens):
        return None
    sigma_start = cfg.get("sigma_start")
    sigma_end = cfg.get("sigma_end")
    if sigma_start is not None or sigma_end is not None:
        sigma = step_sigma(transformer_options)
        if sigma is not None:
            if sigma_start is not None and sigma > float(sigma_start):
                return None
            if sigma_end is not None and sigma < float(sigma_end):
                return None
    blocks = cfg.get("blocks")
    if blocks is not None:
        blk = transformer_options.get("block_index")
        if blk is None or int(blk) not in blocks:
            return None
    kinds = {"audio"} | ({"ref_audio", "cond_audio"} if cfg.get("include_reference_rows") else set())
    spans = tuple(
        (int(a), int(b))
        for a, b, kind in getattr(layout, "segments", ())
        if kind in kinds and int(b) > int(a) and (tokens is None or int(b) <= int(tokens))
    )
    if not spans:
        return None
    return {
        "key_gain": kg,
        "value_gain": vg,
        "spans": spans,
    }


def apply_audio_gain(k, v, transformer_options, seq_axis):
    """Scale the audio rows' keys and values in place, when the model carries the knob.

    `MiniMaxH3AudioAttentionGain` (audio_freeze.py) publishes
    `transformer_options["minimax_h3_audio_gain"]`: key_gain, value_gain, a
    sigma window and a block set. The audio rows are read off the packed
    layout the DiT publishes per forward (`minimax_h3_layout.segments`), so
    this is exact for any geometry. Scaling K is a temperature on the audio
    keys for every query; scaling V scales what the audio rows contribute to
    every row's attention output, audio rows included. In place on the
    fresh per-call buffer, so no copy of a 100k-row tensor is made.
    Kernel-agnostic: sage, Sol and the stock path all consume k and v after
    this. Inert when the knob is absent or both gains are one.
    """
    tokens = int(k.shape[seq_axis]) if torch.is_tensor(k) and k.ndim > seq_axis else None
    plan = resolve_audio_gain_plan(transformer_options, tokens=tokens)
    if plan is None:
        return k, v
    kg, vg = plan["key_gain"], plan["value_gain"]
    for a, b in plan["spans"]:
        if kg != 1.0:
            k.narrow(seq_axis, a, b - a).mul_(kg)
        if vg != 1.0:
            v.narrow(seq_axis, a, b - a).mul_(vg)
    return k, v


# ---------------------------------------------------------------------------
# Clean-room mass-conserving within-slice subset attention balance (`return_lse`)
# ---------------------------------------------------------------------------
# Clean-room MIT re-derivation of the exact subset re-splitting identity credited
# in `docs/upstream/periphery.md` (`roycho87/geiru_context_suite`, GPL-3.0,
# no GPL code copied): using native PyTorch `aten._scaled_dot_product_flash_attention`
# (and optionally our `sage-fork`'s `return_lse=True`) at `head_dim = 128` without
# mutating `V` channels or forcing PyTorch `EFFICIENT_ATTENTION` fallback.

_LSE_SCALE_ACCUM_FLOOR = 1e-12


def _normalize_spans(raw_spans, tokens: int) -> tuple[tuple[int, int], ...]:
    """Validate and sort non-overlapping `[start, stop)` spans within `[0, tokens]`."""
    if not raw_spans:
        return ()
    norm: list[tuple[int, int]] = []
    for item in raw_spans:
        a_raw, b_raw = item[0], item[1]
        a = max(0, min(int(a_raw), int(tokens)))
        b = max(0, min(int(b_raw), int(tokens)))
        if b > a:
            norm.append((a, b))
    norm.sort()
    for (_, prev_b), (cur_a, _) in zip(norm, norm[1:]):
        if prev_b > cur_a:
            raise ValueError(f"overlapping attention spans in LSE balance: {norm}")
    return tuple(norm)


def _spans_overlap(spans_a: tuple[tuple[int, int], ...], spans_b: tuple[tuple[int, int], ...]) -> bool:
    """Return True if any interval in sorted `spans_a` intersects sorted `spans_b`."""
    ia = ib = 0
    while ia < len(spans_a) and ib < len(spans_b):
        a0, a1 = spans_a[ia]
        b0, b1 = spans_b[ib]
        if a0 < b1 and b0 < a1:
            return True
        if a1 <= b1:
            ia += 1
        else:
            ib += 1
    return False


def _resolve_span_spec(
    cfg: dict,
    key_spans: str,
    key_kinds: str,
    key_ref_idx: str,
    segs,
    tokens: int,
    *,
    key_ref_audio_idx: str | None = None,
    key_cond_audio_idx: str | None = None,
) -> tuple[tuple[int, int], ...] | None:
    """Resolve explicit tuple spans, layout segment kinds, or 0-based ref_img/ref_audio/cond_audio indices."""
    explicit = cfg.get(key_spans)
    if explicit is not None:
        return _normalize_spans(explicit, tokens)
    kinds = cfg.get(key_kinds)
    if kinds is not None:
        kind_set = set(kinds)
        return _normalize_spans(
            [(a, b) for a, b, k in (segs or ()) if k in kind_set and b > a],
            tokens,
        )
    ref_indices = cfg.get(key_ref_idx)
    if ref_indices is not None:
        ref_imgs = [(a, b) for a, b, k in (segs or ()) if k == "ref_img" and b > a]
        picked = [ref_imgs[int(idx)] for idx in ref_indices if 0 <= int(idx) < len(ref_imgs)]
        return _normalize_spans(picked, tokens)
    if key_ref_audio_idx is not None:
        ref_aud_indices = cfg.get(key_ref_audio_idx)
        if ref_aud_indices is not None:
            ref_auds = [(a, b) for a, b, k in (segs or ()) if k == "ref_audio" and b > a]
            picked = [
                ref_auds[int(idx)] for idx in ref_aud_indices if 0 <= int(idx) < len(ref_auds)
            ]
            return _normalize_spans(picked, tokens)
    if key_cond_audio_idx is not None:
        cond_aud_indices = cfg.get(key_cond_audio_idx)
        if cond_aud_indices is not None:
            cond_auds = [(a, b) for a, b, k in (segs or ()) if k == "cond_audio" and b > a]
            picked = [
                cond_auds[int(idx)] for idx in cond_aud_indices if 0 <= int(idx) < len(cond_auds)
            ]
            return _normalize_spans(picked, tokens)
    return None


def resolve_lse_balance_plan(transformer_options, tokens: int) -> dict | None:
    """Return an active LSE subset balance plan for this attention call, or None."""
    if not isinstance(transformer_options, dict):
        return None
    cfg = transformer_options.get("minimax_h3_lse_balance")
    if not isinstance(cfg, dict):
        return None
    weight = float(cfg.get("weight", 1.0))
    if not (weight > 0.0) or abs(weight - 1.0) <= 1e-6:
        return None

    require_layout = bool(cfg.get("require_layout", True))
    layout = _h3layout.layout_for(transformer_options, tokens)
    if require_layout and layout is None:
        return None

    blocks = cfg.get("blocks")
    block = (
        _h3layout.block_index(transformer_options, tokens)
        if require_layout
        else transformer_options.get("block_index")
    )
    if blocks is not None:
        if block is None or int(block) not in blocks:
            return None

    sigma_start = cfg.get("sigma_start")
    sigma_end = cfg.get("sigma_end")
    if sigma_start is not None or sigma_end is not None:
        sigma = step_sigma(transformer_options)
        if sigma is not None:
            if sigma_start is not None and sigma > float(sigma_start):
                return None
            if sigma_end is not None and sigma < float(sigma_end):
                return None

    segs = _h3layout.segments(transformer_options, tokens) if layout is not None else None
    spans_a = _resolve_span_spec(
        cfg,
        "spans_a",
        "kinds_a",
        "ref_indices_a",
        segs,
        tokens,
        key_ref_audio_idx="ref_audio_indices_a",
        key_cond_audio_idx="cond_audio_indices_a",
    )
    if not spans_a:
        return None
    spans_b = _resolve_span_spec(
        cfg,
        "spans_b",
        "kinds_b",
        "ref_indices_b",
        segs,
        tokens,
        key_ref_audio_idx="ref_audio_indices_b",
        key_cond_audio_idx="cond_audio_indices_b",
    )
    if spans_b is not None:
        if not spans_b:
            return None
        if _spans_overlap(spans_a, spans_b):
            raise ValueError(
                f"spans_a {spans_a} and spans_b {spans_b} must be disjoint for mass-conserving LSE balance"
            )

    q_explicit = cfg.get("query_spans")
    q_kinds = cfg.get("query_kinds")
    if q_explicit is not None or q_kinds is not None:
        query_spans = _resolve_span_spec(cfg, "query_spans", "query_kinds", "_unused", segs, tokens)
        if not query_spans:
            return None
    else:
        query_spans = ((0, int(tokens)),)

    return {
        "weight": weight,
        "spans_a": spans_a,
        "spans_b": spans_b,
        "query_spans": query_spans,
        "block": None if block is None else int(block),
    }


def _gather_spans(t: torch.Tensor, spans: tuple[tuple[int, int], ...], dim: int) -> torch.Tensor:
    """Gather `[a, b)` intervals along `dim`, using zero-copy `narrow` for a single span."""
    if len(spans) == 1:
        a, b = spans[0]
        return t.narrow(dim, a, b - a)
    return torch.cat([t.narrow(dim, a, b - a) for a, b in spans], dim=dim)


def _write_spans_(dst: torch.Tensor, src: torch.Tensor, spans: tuple[tuple[int, int], ...], dim: int) -> None:
    """Write concatenated `src` back into `dst` along `dim` across `spans`."""
    off = 0
    for a, b in spans:
        n = b - a
        dst.narrow(dim, a, n).copy_(src.narrow(dim, off, n).to(dst.dtype))
        off += n


def _kernel_supports_return_lse(kernel_fn) -> bool:
    """Whether `kernel_fn` can accept `return_lse=True`."""
    try:
        params = inspect.signature(kernel_fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == "return_lse" or p.kind == inspect.Parameter.VAR_KEYWORD for p in params)


def _closure_lookup(fn, names, depth: int = 3) -> dict:
    """Resolve closure cells in `fn` and inner closures (not descending into `previous`)."""
    found, queue, seen = {}, [(fn, 0)], set()
    wanted = set(names)
    while queue and len(found) < len(wanted):
        cur, d = queue.pop(0)
        if id(cur) in seen:
            continue
        seen.add(id(cur))
        code = getattr(cur, "__code__", None)
        cells = getattr(cur, "__closure__", None) or ()
        for name, cell in zip(getattr(code, "co_freevars", ()) or (), cells):
            try:
                val = cell.cell_contents
            except ValueError:
                continue
            if name in wanted and name not in found:
                found[name] = val
            if name != "previous" and d < depth and callable(val) and getattr(val, "__code__", None) is not None:
                queue.append((val, d + 1))
    return found


def _next_override(probe):
    """Return the underlying `previous` callable wrapped by `probe`, if any."""
    next_prev = getattr(probe, "h3_previous", None)
    if next_prev is not None:
        return next_prev
    return _closure_lookup(probe, ("previous",)).get("previous")


def _find_sage_kernel(previous):
    """Find `(kernel_fn, kernel_kwargs)` on an underlying `make_sage_override`, if any."""
    probe = previous
    for _ in range(8):
        if probe is None:
            return None
        sk = getattr(probe, "_sage_kernel", None)
        if sk is not None:
            return sk
        probe = _next_override(probe)
    return None


def _flash_or_exact_lse_bhnd(
    qh: torch.Tensor,
    kh: torch.Tensor,
    vh: torch.Tensor,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(output [B, H, Q, D], lse [B, H, Q] in natural log)` via `steering.lse_surgery`."""
    return _lse_surgery.lse_attention_bhnd(qh, kh, vh, backend="flash", scale=scale, allow_sage=False)


def _compute_lse_delta_bhnd(
    o_all_sub: torch.Tensor,
    lse_sub: torch.Tensor,
    q_sub: torch.Tensor,
    ka: torch.Tensor,
    va: torch.Tensor,
    weight: float,
    kb: torch.Tensor | None = None,
    vb: torch.Tensor | None = None,
    scale: float | None = None,
) -> torch.Tensor:
    """Compute mass-conserving subset balance delta for `query_spans` in natural-log space."""
    acc_dtype = torch.float64 if q_sub.dtype == torch.float64 else torch.float32
    oa, lse_a = _flash_or_exact_lse_bhnd(q_sub, ka, va, scale=scale)
    pa = torch.exp(lse_a.to(acc_dtype) - lse_sub.to(acc_dtype)).clamp(0.0, 1.0)
    w = float(weight)

    if kb is not None and vb is not None:
        ob, lse_b = _flash_or_exact_lse_bhnd(q_sub, kb, vb, scale=scale)
        pb = torch.exp(lse_b.to(acc_dtype) - lse_sub.to(acc_dtype)).clamp(0.0, 1.0)
        denom = (w * pa + pb).clamp_min(_LSE_SCALE_ACCUM_FLOOR)
        dpa = ((w - 1.0) * pa * pb) / denom
        return dpa.unsqueeze(-1) * (oa.to(acc_dtype) - ob.to(acc_dtype))

    rem = (1.0 - pa).clamp_min(0.0)
    denom = (w * pa + rem).clamp_min(_LSE_SCALE_ACCUM_FLOOR)
    coeff = ((w - 1.0) * pa) / denom
    return coeff.unsqueeze(-1) * (oa.to(acc_dtype) - o_all_sub.to(acc_dtype))


def lse_subset_balance_bhnd(
    qh: torch.Tensor,
    kh: torch.Tensor,
    vh: torch.Tensor,
    plan: dict,
    scale: float | None = None,
    sage_kernel=None,
) -> torch.Tensor:
    """Run full attention with LSE and shift mass inside `A cup B` (or `A` vs complement)."""
    q_spans = plan["query_spans"]
    spans_a = plan["spans_a"]
    spans_b = plan["spans_b"]
    weight = float(plan["weight"])

    o_all = lse_all = None
    if (
        sage_kernel is not None
        and scale is None
        and qh.device.type == "cuda"
        and qh.dtype in (torch.bfloat16, torch.float16)
        and qh.shape[-1] <= 128
    ):
        kernel_fn, kernel_kwargs = sage_kernel
        if _kernel_supports_return_lse(kernel_fn):
            try:
                o_all, lse_all = kernel_fn(
                    [qh, kh, vh],
                    **dict(kernel_kwargs, tensor_layout="HND", return_lse=True),
                )
            except Exception as exc:
                _log_fallback_once(exc)
                o_all = lse_all = None

    if o_all is None or lse_all is None:
        o_all, lse_all = _flash_or_exact_lse_bhnd(qh, kh, vh, scale=scale)

    if abs(weight - 1.0) <= 1e-6:
        return o_all

    q_sub = _gather_spans(qh, q_spans, 2)
    ka = _gather_spans(kh, spans_a, 2)
    va = _gather_spans(vh, spans_a, 2)
    kb = _gather_spans(kh, spans_b, 2) if spans_b is not None else None
    vb = _gather_spans(vh, spans_b, 2) if spans_b is not None else None
    o_all_sub = _gather_spans(o_all, q_spans, 2)
    lse_sub = _gather_spans(lse_all, q_spans, 2)

    delta = _compute_lse_delta_bhnd(
        o_all_sub, lse_sub, q_sub, ka, va, weight, kb=kb, vb=vb, scale=scale
    )
    acc_dtype = delta.dtype
    updated = o_all_sub.to(acc_dtype) + delta
    out = o_all.clone()
    _write_spans_(out, updated, q_spans, 2)
    return out


def _lse_subset_balance_nhd_box(
    qkv_box: list,
    plan: dict,
    *,
    kernel_fn=None,
    kernel_kwargs=None,
    clone_v: bool = False,
) -> torch.Tensor:
    """NHD wrapper that preserves early QKV consumption when `sage-fork` runs `return_lse=True`."""
    q, k, v = qkv_box
    qkv_box.clear()

    q_spans = plan["query_spans"]
    spans_a = plan["spans_a"]
    spans_b = plan["spans_b"]
    weight = float(plan["weight"])

    can_sage = (
        kernel_fn is not None
        and _kernel_supports_return_lse(kernel_fn)
        and q.device.type == "cuda"
        and q.dtype in (torch.bfloat16, torch.float16)
        and q.shape[-1] <= 128
    )

    q_sub = _gather_spans(q, q_spans, 1).transpose(1, 2).contiguous()
    ka = _gather_spans(k, spans_a, 1).transpose(1, 2).contiguous()
    va = _gather_spans(v, spans_a, 1).transpose(1, 2).contiguous()
    kb = _gather_spans(k, spans_b, 1).transpose(1, 2).contiguous() if spans_b is not None else None
    vb = _gather_spans(v, spans_b, 1).transpose(1, 2).contiguous() if spans_b is not None else None

    if can_sage:
        if clone_v and _prefers_cloned_v(q.device):
            v = v.clone()
        sage_box = [q, k, v]
        del q, k, v
        out_nhd, lse_all = kernel_fn(sage_box, **dict(kernel_kwargs or {}, return_lse=True))
        o_all_sub = _gather_spans(out_nhd, q_spans, 1).transpose(1, 2)
        lse_sub = _gather_spans(lse_all, q_spans, 2)
        delta = _compute_lse_delta_bhnd(o_all_sub, lse_sub, q_sub, ka, va, weight, kb=kb, vb=vb)
        updated_nhd = (o_all_sub.to(delta.dtype) + delta).transpose(1, 2)
        out = out_nhd.clone()
        _write_spans_(out, updated_nhd, q_spans, 1)
        return out

    qh = q.transpose(1, 2)
    kh = k.transpose(1, 2)
    vh = v.transpose(1, 2)
    del q, k, v
    o_all, lse_all = _flash_or_exact_lse_bhnd(qh, kh, vh, scale=None)
    del qh, kh, vh
    o_all_sub = _gather_spans(o_all, q_spans, 2)
    lse_sub = _gather_spans(lse_all, q_spans, 2)
    delta = _compute_lse_delta_bhnd(o_all_sub, lse_sub, q_sub, ka, va, weight, kb=kb, vb=vb)
    updated_bhnd = o_all_sub.to(delta.dtype) + delta
    out_bhnd = o_all.clone()
    _write_spans_(out_bhnd, updated_bhnd, q_spans, 2)
    return out_bhnd.transpose(1, 2).contiguous()


def make_lse_balance_override(previous=None):
    """Build an `optimized_attention_override` executing LSE subset attention balance."""
    sage_kernel = _find_sage_kernel(previous)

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
        held = not torch.is_tensor(q)

        def fallback():
            return _steer_hooks.delegate_attention_override(
                previous,
                func,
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

        options = kwargs.get("transformer_options")
        tq = q if not held else q.peek()
        tk = k if torch.is_tensor(k) else k.peek()
        tv = v if torch.is_tensor(v) else v.peek()
        want_ndim = 4 if skip_reshape else 3
        if mask is not None or tq.ndim != want_ndim or tk.ndim != want_ndim or tv.ndim != want_ndim:
            return fallback()
        tokens = int(tq.shape[2] if skip_reshape else tq.shape[1])
        lse_plan = resolve_lse_balance_plan(options, tokens)
        if lse_plan is None:
            return fallback()

        b = int(tq.shape[0])
        dim_head = int(tq.shape[-1]) if skip_reshape else (int(tq.shape[-1]) // int(heads))
        if dim_head > 256:
            return fallback()

        if held:
            q_t, k_t, v_t = q.take(), k.take(), v.take()
        else:
            q_t, k_t, v_t = q, k, v

        if skip_reshape:
            qh, kh, vh = q_t, k_t, v_t
        else:
            qh, kh, vh = (t.view(b, -1, heads, dim_head).transpose(1, 2) for t in (q_t, k_t, v_t))

        kh, vh = apply_audio_gain(kh, vh, options, 2)
        out_bhnd = lse_subset_balance_bhnd(
            qh,
            kh,
            vh,
            lse_plan,
            scale=kwargs.get("scale"),
            sage_kernel=sage_kernel,
        )
        if skip_output_reshape:
            return out_bhnd
        return out_bhnd.transpose(1, 2).reshape(b, -1, heads * dim_head)

    if getattr(previous, "container_function", None) is not None:
        override.container_function = functools.partial(override, None)
    override.h3_kernel = "lse_balance"
    override.h3_previous = previous
    return override


def _override_has_kernel(override, kernel_name: str, depth: int = 16) -> bool:
    """Return True if an override tagged with `h3_kernel == kernel_name` sits in the chain."""
    probe = override
    for _ in range(depth):
        if probe is None:
            return False
        if getattr(probe, "h3_kernel", None) == kernel_name:
            return True
        probe = _next_override(probe)
    return False


def _override_has_lse_balance(override, depth: int = 16) -> bool:
    """Return True if an `lse_balance` override already sits in the chain."""
    return _override_has_kernel(override, "lse_balance", depth=depth)


def _install_under_sol_override(model, kernel_name: str, factory):
    """Clone `model` and install `factory(previous=...)` cleanly beneath any Sol override."""
    m = model.clone() if hasattr(model, "clone") else model
    opts = getattr(m, "model_options", None)
    if not isinstance(opts, dict):
        return m
    to = opts["transformer_options"] = dict(opts.get("transformer_options") or {})
    current = to.get("optimized_attention_override")
    if _override_has_kernel(current, kernel_name):
        return m

    sol_cbs = []
    if current is not None and "sol_compose" in to and getattr(current, "h3_kernel", None) is None:
        found = _closure_lookup(current, ("dense_blocks", "previous"))
        if "dense_blocks" in found and "previous" in found and hasattr(m, "get_callbacks"):
            try:
                from comfy.patcher_extension import CallbacksMP

                sol_cbs = list(m.get_callbacks(CallbacksMP.ON_PREPARE_STATE, "h3_sol") or ())
            except Exception:
                sol_cbs = []
            if sol_cbs:
                under_sol = found["previous"]
                to["optimized_attention_override"] = factory(previous=under_sol)
                for cb in sol_cbs:
                    cb(m, None, m.model_options)
                return m

    to["optimized_attention_override"] = factory(previous=current)
    return m


def install_lse_balance_override(model):
    """Clone `model` and install `make_lse_balance_override` cleanly beneath any Sol override."""
    return _install_under_sol_override(model, "lse_balance", make_lse_balance_override)


def make_audio_gain_override(previous=None):
    """Build an `optimized_attention_override` applying `minimax_h3_audio_gain` before delegating."""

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
        tk = k if torch.is_tensor(k) else k.peek()
        tv = v if torch.is_tensor(v) else v.peek()
        seq_axis = 2 if skip_reshape else 1
        want_ndim = 4 if skip_reshape else 3
        did_apply = False
        if isinstance(options, dict) and tk.ndim == want_ndim and tv.ndim == want_ndim:
            tokens = int(tk.shape[seq_axis])
            plan = resolve_audio_gain_plan(options, tokens=tokens)
            if plan is not None:
                kg, vg = plan["key_gain"], plan["value_gain"]
                for a, b in plan["spans"]:
                    if kg != 1.0:
                        tk.narrow(seq_axis, a, b - a).mul_(kg)
                    if vg != 1.0:
                        tv.narrow(seq_axis, a, b - a).mul_(vg)
                options["_h3_audio_gain_applied"] = True
                did_apply = True
        del tk, tv
        try:
            return _steer_hooks.delegate_attention_override(
                previous,
                func,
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
        finally:
            if did_apply:
                options.pop("_h3_audio_gain_applied", None)

    if getattr(previous, "container_function", None) is not None:
        override.container_function = functools.partial(override, None)
    override.h3_kernel = "audio_gain"
    override.h3_previous = previous
    return override


def install_audio_gain_override(model):
    """Clone `model` and install `make_audio_gain_override` cleanly beneath any Sol override."""
    return _install_under_sol_override(model, "audio_gain", make_audio_gain_override)


def attach_lse_reference_balance(
    model,
    *,
    ref_indices_a,
    ref_indices_b=None,
    weight: float = 1.0,
    blocks: str = "30-49",
    start_percent: float = 0.0,
    end_percent: float = 1.0,
    query_kinds=("video",),
):
    """Attach clean-room LSE subset balance between `<Picture N>`/`<Video N>` ref slices."""
    w = float(weight)
    if not (w > 0.0):
        raise ValueError(f"weight must be positive, got {weight!r}")
    if abs(w - 1.0) <= 1e-6:
        m = model.clone() if hasattr(model, "clone") else model
        opts = getattr(m, "model_options", None)
        if isinstance(opts, dict):
            to = opts["transformer_options"] = dict(opts.get("transformer_options") or {})
            to.pop("minimax_h3_lse_balance", None)
        return m

    m = install_lse_balance_override(model)
    n_blocks = 50
    if hasattr(m, "get_model_object"):
        try:
            dm = m.get_model_object("diffusion_model")
            blk_list = getattr(dm, "blocks", None)
            if blk_list is not None:
                n_blocks = len(blk_list)
        except Exception:
            pass
    blocks_spec = (blocks or "all").strip().lower()
    block_set = None if blocks_spec in ("", "all") else _parse_blocks(blocks, n_blocks)

    sigma_start = sigma_end = None
    if hasattr(m, "get_model_object") and (float(start_percent) > 0.0 or float(end_percent) < 1.0):
        try:
            ms = m.get_model_object("model_sampling")
            sigma_start = float(ms.percent_to_sigma(float(start_percent)))
            sigma_end = float(ms.percent_to_sigma(float(end_percent)))
        except Exception:
            pass

    to = m.model_options["transformer_options"]
    to["minimax_h3_lse_balance"] = {
        "weight": w,
        "ref_indices_a": tuple(int(i) for i in ref_indices_a),
        "ref_indices_b": None if ref_indices_b is None else tuple(int(i) for i in ref_indices_b),
        "query_kinds": None if query_kinds is None else tuple(str(k) for k in query_kinds),
        "blocks": block_set,
        "sigma_start": sigma_start,
        "sigma_end": sigma_end,
        "require_layout": True,
    }
    return m


def make_sage_override(kernel_fn, kernel_kwargs, previous=None):
    """An `optimized_attention_override` that routes eligible calls to sage.

    The forward patch below is the fast path and handles everything on its
    own -- it calls sage directly and never reaches `optimized_attention`.
    This exists for the case where another patch runs ComfyUI's *stock*
    forward instead of ours, which is how Sol-Attn takes a call: its
    compose gate hands eligible calls to the stock forward so they reach
    its own override.

    Without an override of ours in place, every path Sol-Attn declines
    *after* that point -- a mask, its kernel returning None, or a kernel
    error -- falls through to ComfyUI's default attention rather than back
    to sage. Installing this makes sage the fallback instead, which is
    what Sol-Attn's own `previous` chaining is for.

    `previous` preserves any override already on the model, so this
    composes rather than clobbers.
    """

    def override(func, q, k, v, heads, mask=None, attn_precision=None,
                 skip_reshape=False, skip_output_reshape=False, **kwargs):
        def fallback():
            target = func if previous is None else functools.partial(previous, func)
            return target(q, k, v, heads, mask=mask, attn_precision=attn_precision,
                          skip_reshape=skip_reshape,
                          skip_output_reshape=skip_output_reshape, **kwargs)

        _opts = kwargs.get("transformer_options")
        if isinstance(_opts, dict) and _opts.get("_h3_bypass_kernel_overrides"):
            return fallback()

        # Declining a mask here is deliberate, and the reason changed on
        # 2026-09-20 -- do not relax it without reading which one applies.
        # Until that date the fp8++ kernel's MaskMode::kGeneral applied the
        # mask to its last two K blocks only and silently ignored the rest,
        # so declining was a correctness guard. That is fixed (the sage fork's
        # tests/repros/repro_fp8_mask_window.py is the gate). What stands now:
        # sageattn_qk_int8_pv_fp16_triton is both faster and closer to SDPA
        # than the fixed fp8++ path at every masked shape the fork surveyed
        # (its tests/bench/masked_kernel_survey/, synthetic and isolated).
        # The accuracy half is PV quantized to fp16 rather than fp8; the
        # speed half is not isolated -- Triton also wins on a dense mask, so
        # it is not only Triton skipping fully masked K blocks. And the other
        # CUDA kernels (fp8 with any accumulator but fp32+fp16, fp16_cuda,
        # sm80) still drop a mask whole. If this ever routes masked calls to
        # sage, fp16 *triton* is the one -- fp16 *cuda* is not.
        #
        # H3 itself cannot reach this: its single attention call site passes
        # mask=None as a literal, references included. The guard matters
        # because this override exists to catch calls another patch handed
        # back, and that caller is not H3 and may well mask.
        #
        # A custom softmax scale is not plumbed through here either, and is
        # wrong silently if assumed.
        if mask is not None or kwargs.get("scale") is not None:
            return fallback()

        # Shape joins mask and scale as a reason to decline rather than to
        # raise. This override exists to catch calls another patch handed
        # back, so the one case where a safety net earns its keep is a caller
        # nobody predicted -- and until 2026-08-11 an unexpected ndim killed
        # the render instead of degrading. Our own chain probe was that
        # caller, which is how it was found.
        want_ndim = 4 if skip_reshape else 3
        if q.ndim != want_ndim or k.ndim != want_ndim or v.ndim != want_ndim:
            _log_fallback_once(ValueError(
                f"expected {want_ndim}D q/k/v for skip_reshape={skip_reshape}, "
                f"got {q.ndim}D/{k.ndim}D/{v.ndim}D"))
            return fallback()

        if skip_reshape:
            b, _, _, dim_head = q.shape
            layout = "HND"
        else:
            b, _, dim = q.shape
            dim_head = dim // heads
            q, k, v = (t.view(b, -1, heads, dim_head) for t in (q, k, v))
            layout = "NHD"
        if q.dtype not in (torch.bfloat16, torch.float16) or dim_head > 128:
            return fallback()
        k, v = apply_audio_gain(k, v, kwargs.get("transformer_options"), 2 if layout == "HND" else 1)

        # Deliberately does NOT hand ownership to the kernel here. Dropping
        # q/k/v would free them earlier, but `fallback` closes over those
        # names, so releasing them turns a kernel failure into a NameError
        # instead of a graceful degrade. This path only runs when another
        # patch is driving; a working fallback is worth more here than the
        # per-call saving, which the forward patch still gets.
        try:
            out = kernel_fn([q, k, v], **dict(kernel_kwargs, tensor_layout=layout))
        except Exception as exc:
            _log_fallback_once(exc)
            return fallback()

        if layout == "HND":
            return out if skip_output_reshape else \
                out.transpose(1, 2).reshape(b, -1, heads * dim_head)
        return out.transpose(1, 2) if skip_output_reshape else \
            out.reshape(b, -1, heads * dim_head)

    # Marked so a reader can tell OUR override from Sol-Attn's. Without it,
    # `provenance.py` sees "an attention override is installed", fails to read
    # any Sol setting out of this closure -- there are none, it is not Sol --
    # and reports the render as unattributable. On a sage-only graph that is
    # the difference between "Sol is correctly absent" and "Sol is broken",
    # which is the third-state rule in VISION.md. The chain is exposed for the
    # same reason: whoever inspects this needs to reach what it wrapped.
    override._sage_kernel = (kernel_fn, kernel_kwargs)
    override._h3_is_kernel_override = True
    override.h3_kernel = "sage"
    override.h3_previous = previous
    return override


def make_minimax_attn_forward(kernel_fn, kernel_kwargs, head_chunks=1,
                              clone_v=False, via_optimized_attention=False):
    """Build a replacement `Attention.forward` bound to one sage kernel.

    `kernel_fn(qkv_list, **kernel_kwargs)` must consume the `[q, k, v]`
    list and return an NHD-shaped output.

    `clone_v` gives v its own storage before the hand-off. q, k and v are
    three views of one fused qkv buffer, so a kernel that releases q and k
    as soon as they are quantized frees nothing -- v still pins the whole
    allocation. `sageattn_consume`'s own docstring measures this: the same
    call that saves 858 MiB on separately allocated q/k/v saves exactly
    zero on fused views. Cloning v costs one third of the buffer to let
    the other two thirds go early. ComfyUI does the same thing upstream
    (`comfy/ldm/minimax/model.py`, "Fix peak memory issue with H3").

    Measured on this repo's `bench_minimax_attn.py`, head_chunks=1, one arm
    per process, four canvases at 124 frames: a 9.1% lower peak at every
    shape (-286 MiB at seq=41822 down to -174 MiB at seq=25406) for 0.7-1.0%
    more time. That lands sage a few MiB under the stock forward's own peak
    while staying ~2.1x faster.

    It is not free everywhere, which is why `nodes.py` ties it to
    `mode_releases_qkv` rather than turning it on outright: on the fp16 mode,
    whose kernel holds q/k/v for the whole call, the same clone costs 571 MiB
    at seq=41822.

    It is also off whenever the heads are chunked, measured rather than
    assumed: at seq=41822, chunks=4 costs +572 MiB with the clone (3217 vs
    2645), which is the clone's own size recovered by nothing, and lands
    above the 3148 of chunking nothing and cloning nothing. `_chunked_heads`
    holds q, k and v for the whole loop, so the kernel's per-group release
    has nothing to free.

    `clone_v=True` is a permission, not an instruction: the forward asks
    `_prefers_cloned_v` about the device it is actually running on, and
    checks the resolved chunk count, before paying for the copy.

    **Every number above is per attention call, and that is not a render.**
    Measured 2026-08-11 and worth stating plainly, because the whole reason
    to want the clone was an assumption this contradicts. An e2e run at 124
    frames put head_chunks=4 *higher* on process peak than head_chunks=1 by
    1186 MiB, the opposite direction from the per-call figures, and a second
    run on the same box measured a 2265 MiB spread across two runs of one
    unchanged configuration. So the excursion is larger than the effect and
    the sign cannot be settled at that sample size either way.

    Fragmentation at the call is not the explanation: this bench now reports
    reserved beside allocated and they track within 8 MiB on all three arms,
    so a single call on a clean allocator does not fragment. Whatever drives
    process peak lives in the interaction across 50 blocks and every step
    with a model resident and ComfyUI's dynamic VRAM reallocating -- exactly
    what a per-module bench excludes by construction.

    What survives: the clone is free (0.7% wall-clock, bit-identical output)
    and it lowers the attention call's peak. What does not: any claim that it
    lowers what a user's card reports. Do not spend anything to get it.

    `head_chunks` > 1 runs the heads in that many groups, quantizing and
    attending one group at a time so the kernel's internal transients shrink
    by roughly the group count. It costs that many kernel launches per call
    instead of one. On a 24 GB 4090 the headroom this buys was measured to
    convert to wall-clock at a ~2.6% ceiling (`workflows/h3_config.py`), so
    this defaults off and exists to make the 1-vs-4 A/B that config asks for
    runnable through our node rather than only KJNodes'.

    A `transformer_options["minimax_head_chunks"]` published by KJNodes'
    MiniMaxLowVRAMAttention is honoured when the node's own input is left at
    1. Without that, installing their node alongside ours silently does
    nothing: their head chunking lives in a forward that ours displaces.
    """

    def forward(self, x, rope_freqs=None, transformer_options={}):
        import comfy.model_management
        import comfy.quant_ops
        # `via_optimized_attention` builds the SAME forward but hands the
        # attention to `optimized_attention` instead of to `kernel_fn`, so an
        # installed override -- Sol -- takes it. Everything above the dispatch
        # is shared deliberately: the projection, the fused rope, the capture
        # and the memory handling are what this forward exists for, and a
        # second copy of them would be a second thing to keep correct.

        # KJNodes' MiniMaxLowVRAMAttention patches the *block* forward to hand
        # `x` over in a single-item list, so attention can free the block's
        # normed h right after the qkv GEMM. That block patch is installed
        # whether or not its attn patch won the object-patch key, so this
        # forward sees the list in either node order -- and Sol-Attn's compose
        # gate passes the list through untouched on calls it declines.
        #
        # We take the tensor out but keep holding it, giving up the release
        # KJNodes is buying. `_stock_forward` recomputes from x, and a working
        # fallback is worth more here than ~250 MiB per call -- same trade the
        # override path makes below.
        if isinstance(x, list):
            x = x.pop()

        s = x.shape[0]
        if _trace.enabled:
            # Recorded at entry so the denominator counts EVERY call, not only
            # the ones that reached sage. The fork's get_dispatch_counts gives
            # the numerator; without this, a fallback-heavy render and a
            # fully-sage one are indistinguishable.
            # `module="unknown"`, not "dit": this forward replaces
            # `Attention.forward` on the CLASS, and both `DiTBlock` and
            # `RefinerBlock` in comfy/ldm/minimax/model.py instantiate that
            # same `Attention`, so the call site cannot tell which one it is
            # in. It said "dit" until 2026-09-08, which labelled every refiner
            # call as a DiT one. `seq` separates them -- the refiner's packed
            # sequence is much shorter -- and it is part of the counter key,
            # so the two workloads were always distinguishable by shape even
            # while the label was wrong. Same refusal as
            # `sol_observe.py`'s scope field, for the same reason.
            #
            # has_mask/has_scale are constants because the signature above has
            # nowhere to carry either; they are true by construction on this
            # path, not assumptions.
            _trace.record(seq=s, heads=self.heads, head_dim=self.head_dim,
                          dtype=x.dtype, module="unknown",
                          has_mask=False, has_scale=False, route="entered")
        # One fused projection, split into three views of the same buffer.
        qkv = self.qkv_proj(x)
        if _capture.enabled:
            # BEFORE the in-place RMSNorm+RoPE below rewrites q and k in this
            # buffer: a `pre=` capture takes the fused projection as ComfyUI
            # core's own Sol node consumes it (h3_capture.maybe_capture_pre).
            # Inert unless H3_CAPTURE says `pre=`.
            _capture.maybe_capture_pre(self, qkv, x, rope_freqs,
                                       transformer_options=transformer_options,
                                       length_hint=s)
        q, k, v = qkv.split(self.heads * self.head_dim, dim=-1)
        del qkv   # the views hold the storage; no second reference kept alive
        q = q.view(1, s, self.heads, self.head_dim)
        k = k.view(1, s, self.heads, self.head_dim)
        v = v.view(1, s, self.heads, self.head_dim)

        if rope_freqs is not None:
            # Same fused per-head RMSNorm + partial split-half rope the stock
            # forward uses, in place on the qkv buffer.
            qw = comfy.model_management.cast_to(self.q_norm.weight, device=x.device)
            kw = comfy.model_management.cast_to(self.k_norm.weight, device=x.device)
            comfy.quant_ops.ck.rms_rope_split_half_(
                q, k, rope_freqs, qw, kw,
                epsilon=self.q_norm.eps, rot_dim=rope_freqs.shape[-3] * 2,
            )
        else:
            q = self.q_norm(q)
            k = self.k_norm(k)
        # The audio-gain knob, after norm and rope so it scales exactly what
        # the kernel sees; [1, s, heads, dim], the sequence on axis 1.
        k, v = apply_audio_gain(k, v, transformer_options, 1)

        # Post-RMSNorm, post-RoPE: exactly what the kernel receives, and the
        # only point where capturing means anything. Inert unless H3_CAPTURE
        # is set in the environment -- no node input and no graph change,
        # because a capture at real length writes gigabytes per call and must
        # not be reachable by opening a workflow.
        # On the sage path the kernel is known here, so capture here. On the
        # delegate path it is NOT: `optimized_attention` reaches Sol's
        # override, which decides `dense_blocks`, eligibility and kernel
        # failure itself and can hand the call back to sage. Since 2026-09-19
        # the override captures those calls itself (`h3_capture.seam_begin`,
        # host copy before the call, route tag after), which is also what lets
        # the kitchen chain, with no sage node, be captured at all. Capturing
        # here too would count each delegate call twice and shift every step
        # index after it, so this forward captures only what it runs.
        _force_opt = (
            transformer_options.get("_h3_force_optimized_attention")
            if isinstance(transformer_options, dict)
            else None
        )
        _b_idx = (
            transformer_options.get("block_index")
            if isinstance(transformer_options, dict)
            else None
        )
        delegate_via_opt_attn = via_optimized_attention or (
            _force_opt is True
            or (isinstance(_force_opt, (set, frozenset)) and _b_idx in _force_opt)
        )
        if _capture.enabled and not delegate_via_opt_attn:
            _capture.maybe_capture(
                self, q, k, v, length_hint=s, kernel="sage",
                transformer_options=transformer_options)

        if delegate_via_opt_attn:
            # Hand off with the layout core itself uses: BHND and
            # `skip_reshape=True`. Head chunking is not applied -- the
            # override owns the whole call, and chunking here would hand it
            # head groups it never asked for.
            from comfy.ldm.modules.attention import optimized_attention
            qh, kh, vh = (t[0].transpose(0, 1).unsqueeze(0) for t in (q, k, v))
            if isinstance(transformer_options, dict):
                # Cleared so a stale value from the previous call cannot be
                # read as this one's. An override that publishes nothing then
                # shows as `unknown` rather than as whatever ran last.
                transformer_options.pop("h3_attn_route", None)
                transformer_options["_h3_audio_gain_applied"] = True
            try:
                out = optimized_attention(qh, kh, vh, self.heads, mask=None,
                                          skip_reshape=True,
                                          transformer_options=transformer_options)
            finally:
                if isinstance(transformer_options, dict):
                    transformer_options.pop("_h3_audio_gain_applied", None)
            del q, k, v
            _trace.route(s, "sol_delegate")
            return self.out_proj(out.squeeze(0))

        steer_ran = _steer_hooks.h3_steer_attn_seam_pre(
            q, k, v, transformer_options, seq_axis=1
        )
        aud_router_rt = (
            transformer_options.get("_h3_audio_ref_router_rt")
            if isinstance(transformer_options, dict)
            else None
        )
        aud_router_ran = False
        if aud_router_rt is not None and getattr(aud_router_rt, "active", False):
            with _steer_hooks.pause_malloc_graph_ctx(), torch.no_grad():
                aud_router_ran = bool(
                    aud_router_rt.compute_pre_attention(q, k, v, transformer_options, seq_axis=1)
                )

        n = head_chunks
        if n <= 1 and isinstance(transformer_options, dict):
            n = transformer_options.get("minimax_head_chunks", 1)
        n = max(1, min(int(n), self.heads))

        lse_plan = resolve_lse_balance_plan(transformer_options, s)
        if lse_plan is not None:
            qkv_box = [q, k, v]
            del q, k, v
            use_sage = (n == 1)
            try:
                out = _lse_subset_balance_nhd_box(
                    qkv_box,
                    lse_plan,
                    kernel_fn=kernel_fn if use_sage else None,
                    kernel_kwargs=kernel_kwargs if use_sage else None,
                    clone_v=clone_v,
                )
            except Exception as exc:
                _log_fallback_once(exc)
                _trace.route(s, "fallback_kernel")
                del qkv_box
                if steer_ran:
                    _steer_hooks.h3_steer_attn_seam_reset_block(transformer_options)
                if aud_router_ran:
                    aud_router_rt.reset_pending()
                return _stock_forward(self, x, rope_freqs, transformer_options)
            if steer_ran:
                _steer_hooks.h3_steer_attn_seam_post(out, transformer_options, nhd=True)
            if aud_router_ran:
                with _steer_hooks.pause_malloc_graph_ctx(), torch.no_grad():
                    aud_router_rt.splice_post_attention(out, nhd=True, skip_output_reshape=False)
            _trace.route(s, "lse_balance")
            return self.out_proj(out.view(s, self.heads * self.head_dim))

        # Deliberately below the whole of the `n` resolution above, including
        # the transformer_options read -- not beside the clone's old home. The
        # chunked path keeps q, k and v alive across every group, so the
        # kernel's per-group release frees nothing and the clone is a flat
        # cost with nothing to recover it: measured +572 MiB at seq=41822,
        # which lands chunking-plus-cloning above doing neither. Gating this
        # on `head_chunks` instead of `n` would read 1 in exactly the case
        # that motivated the fix, since KJNodes delivers its value through
        # transformer_options while our own widget stays at 1.
        if n == 1 and clone_v and _prefers_cloned_v(x.device):
            # After rope, which only writes q and k. v's own storage is
            # what lets the fused buffer die once the kernel has consumed
            # q and k; see the docstring above. Three gates, because the
            # question has three halves: `clone_v` is the mode's answer,
            # settled when this forward was built; the predicate is the
            # device's; and `n` is the path's, known only once resolved.
            v = v.clone()

        if n > 1:
            try:
                out = _chunked_heads(self, q, k, v, s, n,
                                     kernel_fn, kernel_kwargs)
            except Exception as exc:
                _log_fallback_once(exc)
                _trace.route(s, "fallback_chunked")
                del q, k, v
                if steer_ran:
                    _steer_hooks.h3_steer_attn_seam_reset_block(transformer_options)
                if aud_router_ran:
                    aud_router_rt.reset_pending()
                return _stock_forward(self, x, rope_freqs, transformer_options)
            del q, k, v  # last refs to the fused qkv buffer, before out_proj
            if steer_ran:
                _steer_hooks.h3_steer_attn_seam_post(out, transformer_options, nhd=True)
            if aud_router_ran:
                with _steer_hooks.pause_malloc_graph_ctx(), torch.no_grad():
                    aud_router_rt.splice_post_attention(out, nhd=True, skip_output_reshape=False)
            _trace.route(s, "sage_chunked")
            return self.out_proj(out.view(s, self.heads * self.head_dim))

        # This branch is load-bearing, not an optimisation for the trivial
        # case. sage measured the release suppressed by a slicing loop of
        # *one* group as completely as by four: the saving tracks whether the
        # caller still holds the parents, not the group count. Routing n=1
        # through `_chunked_heads` would turn -286 MiB into +572 with nothing
        # visible in the output. (`check_clone_v_wiring.py` pinned it until 2026-12-23.)
        qkv = [q, k, v]
        del q, k, v  # the list is now the only owner

        try:
            out = kernel_fn(qkv, **kernel_kwargs)
        except Exception as exc:
            # The kernel consumes the list, so there is nothing left to
            # retry with -- recompute from x through ComfyUI's own forward.
            # Wasteful, but this path only runs when sage has already
            # failed and the alternative is failing the render.
            _log_fallback_once(exc)
            _trace.route(s, "fallback_kernel")
            del qkv
            if steer_ran:
                _steer_hooks.h3_steer_attn_seam_reset_block(transformer_options)
            if aud_router_ran:
                aud_router_rt.reset_pending()
            return _stock_forward(self, x, rope_freqs, transformer_options)

        if steer_ran:
            _steer_hooks.h3_steer_attn_seam_post(out, transformer_options, nhd=True)
        if aud_router_ran:
            with _steer_hooks.pause_malloc_graph_ctx(), torch.no_grad():
                aud_router_rt.splice_post_attention(out, nhd=True, skip_output_reshape=False)
        _trace.route(s, "sage")
        return self.out_proj(out.view(s, self.heads * self.head_dim))

    return forward


def _chunked_heads(self, q, k, v, s, n, kernel_fn, kernel_kwargs):
    """Attend `n` head groups in turn, writing into one output buffer.

    The kernel takes ownership of each group's list, but the groups are
    *views* into the fused qkv buffer, so nothing is actually freed until
    the caller drops q/k/v. The saving here is in the kernel's own
    transients -- the int8/fp8 copies it makes per call -- which scale with
    the head count it is handed, not with what the caller still holds.

    Uneven splits go to the earlier groups (`i < heads % n`), so 56 heads
    over 5 groups is 12/11/11/11/11 rather than a ragged final group of 4.

    **This path carries a flat 572 MiB the single-shot path does not**, at
    S=41822: the `out` buffer below is full size, where the unchunked path
    returns the kernel's own output and allocates nothing extra. Measured
    2026-08-11, extra allocated across the loop:

        n=1  1144 MiB     out 572 + one full-size group output 572
        n=2   858 MiB     out 572 + 286
        n=4   715 MiB     out 572 + 143
        n=8   643 MiB     out 572 + 72

    So the floor for chunking is `full output + largest group transient`, and
    it is why chunking's advantage stops improving: the group term halves with
    n while the 572 does not move. Chunking still measures lower per call
    overall (2645 against 2862 at n=4) because the kernel's own int8/fp8
    transients shrink faster than this costs -- but the constant is the reason
    that lead narrows rather than scaling.

    **"Does not move" above is about `n`, not about `S`.** Read as a claim
    about sequence length it is simply false, and it has been misread that way
    once: `out` is `(1, s, heads, head_dim)`, so it is s-linear like every
    other term here -- 41822 * 56 * 128 * 2 bytes is exactly the 571.79 MiB in
    the table, and it is roughly 2010 MiB at 147k. Nothing here decays with
    scale; the per-call ratio is scale-invariant and the absolute saving grows.

    Not removable by assembling differently: concatenating groups at the end
    would hold every group at once, which is worse. It would need a kernel
    that writes into a caller-provided view.

    That reads as out of reach and may not be. **Reported, not verified:** the
    sm89 kernel appears already stride-aware on its output (`stride_bz_o`,
    `stride_seq_o`, `stride_h_o`), which would make a head slice a contiguous
    head range -- strides unchanged, base pointer shifted, head_dim still
    innermost -- leaving the blocker at the fork's Python and binding layer,
    where `o` is allocated unconditionally. That is a source read from
    upstream, **not a build and not a measurement**, and upstream labelled it
    unverified when handing it over. It is filed there as scoped and
    unscheduled as of 2026-08-13. So: "possibly not impossible", which is a
    weaker thing than the previous wording here implied and a weaker thing
    than it will look like in six months. The direct probe, if we ever want
    one, is a chunked call writing into a head-slice view.
    """
    out = torch.empty((1, s, self.heads, self.head_dim),
                      dtype=q.dtype, device=q.device)
    start = 0
    for i in range(n):
        end = start + self.heads // n + (1 if i < self.heads % n else 0)
        out[:, :, start:end] = kernel_fn(
            [q[:, :, start:end], k[:, :, start:end], v[:, :, start:end]],
            **kernel_kwargs)
        start = end
    return out


def _stock_forward(self, x, rope_freqs, transformer_options):
    """Re-run ComfyUI's own unpatched Attention.forward from scratch."""
    from comfy.ldm.minimax.model import Attention

    return Attention.forward(
        self, x, rope_freqs=rope_freqs, transformer_options=transformer_options
    )

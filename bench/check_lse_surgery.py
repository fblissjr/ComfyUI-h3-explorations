#!/usr/bin/env python3
"""Run every `test_*` function of `bench/test_lse_surgery.py` as a check, one case each.

`bench/run_checks.py` runs `check_*.py` and nothing else, so the CPU tests of
`steering/lse_surgery.py` ran only when somebody ran that file by hand. They are
found here by name, in the order the file defines them, so a test added there is
run here without being listed twice.

They cover the key-subset LSE merge against explicit additive-bias attention, the
clause-volume and `ARTIC_9` contracts of `MiniMaxH3ClauseVolume` and
`MiniMaxH3ArticulationRouter`, and the head-geometry refusals of
`steering/hooks.py` (`require_head_geometry`, `heads_for_call`) as the
articulation router uses them. What each test defends is in its own docstring.

No card, no model file, no server.

    <comfy venv python> bench/check_lse_surgery.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _lib import case, finish  # noqa: E402

import test_lse_surgery  # noqa: E402  (puts ComfyUI on the path and selects the CPU itself)


def _check_nh10_reference_binding_conflicts() -> None:
    """NH-10: _h3_reference_binding_rt refuses non-delegating overrides symmetrically."""
    from steering import hooks as _sh

    for incompat_key, incompat_label in (
        ("_h3_clause_volume_cfg", "MiniMaxH3ClauseVolume"),
        ("_h3_artic_router_active", "MiniMaxH3ArticulationRouter"),
        ("_h3_spatial_qr_rt", "MiniMaxH3SpatialQueryRouter"),
    ):
        # ReferenceBinding upstream -> incompatible override downstream
        try:
            _sh.check_runtime_conflicts(
                {"_h3_reference_binding_rt": object()},
                incompat_key,
                current_label=incompat_label,
            )
            raise AssertionError(f"Expected ValueError for _h3_reference_binding_rt -> {incompat_key}")
        except ValueError as exc:
            assert "MiniMaxH3ReferenceBinding" in str(exc), str(exc)

        # Incompatible override upstream -> ReferenceBinding downstream
        val = True if incompat_key == "_h3_artic_router_active" else object()
        try:
            _sh.check_runtime_conflicts(
                {incompat_key: val},
                "_h3_reference_binding_rt",
                current_label="MiniMaxH3ReferenceBinding",
            )
            raise AssertionError(f"Expected ValueError for {incompat_key} -> _h3_reference_binding_rt")
        except ValueError as exc:
            assert incompat_label in str(exc), str(exc)

    # Delegating hooks (QueryRouter & AudioRefRouter) remain compatible with ReferenceBinding
    _sh.check_runtime_conflicts(
        {"_h3_reference_binding_rt": object()},
        "_h3_steer_runtime",
        current_label="MiniMaxH3QueryRouter",
    )
    _sh.check_runtime_conflicts(
        {"_h3_reference_binding_rt": object()},
        "_h3_audio_ref_router_rt",
        current_label="MiniMaxH3AudioRefRouter",
    )


def _check_nh11_clause_volume_span_cache_identity_and_cleanup() -> None:
    """NH-11: span_idx_cache verifies `sm` identity and clears on CallbacksMP.ON_CLEANUP (both lse_surgery & hooks)."""
    import torch
    from comfy.patcher_extension import CallbacksMP, WrappersMP
    from steering import hooks as _sh
    from steering import lse_surgery as _lse

    class _MockModel:
        def __init__(self) -> None:
            self.wrappers: dict = {}
            self.callbacks: dict = {}

        def clone(self):
            return self

        def add_wrapper_with_key(self, wtype, key, fn):
            self.wrappers.setdefault(wtype, {}).setdefault(key, []).append(fn)

        def add_callback_with_key(self, ctype, key, fn):
            self.callbacks.setdefault(ctype, {}).setdefault(key, []).append(fn)

    m = _MockModel()
    _lse.attach_clause_volume_knob(
        m,
        clause_indices=[],
        phrases=["cat"],
        vid_gain=0.5,
        aud_gain=0.5,
    )
    cleanup_fns = m.callbacks.get(CallbacksMP.ON_CLEANUP, {}).get("h3_lse_clause_volume_spancache", [])
    assert len(cleanup_fns) == 1, f"Expected ON_CLEANUP callback for span_idx_cache, got {m.callbacks}"

    wrapper = m.wrappers[WrappersMP.DIFFUSION_MODEL]["h3_lse_clause_volume"][0]
    captured_cfg: dict = {}
    captured_ov: list = []

    def _exec(x, t, c, to, **kw):
        captured_cfg.clear()
        captured_cfg.update(to["_h3_clause_volume_cfg"])
        captured_ov.clear()
        captured_ov.append(to["optimized_attention_override"])
        return x

    sm1 = {"scene": torch.ones(6, dtype=torch.bool)}
    sm2 = {"scene": torch.ones(6, dtype=torch.bool)}
    orig_resolve = _lse.resolve_clause_indices_from_span_masks
    resolve_calls: list[int] = []

    def _fake_resolve(sm_arg, phrases_arg, tx_len_arg, clip=None):
        resolve_calls.append(id(sm_arg))
        return [1] if sm_arg is sm1 else [4]

    _lse.resolve_clause_indices_from_span_masks = _fake_resolve
    try:
        # 1. Verify hooks._resolve_clause_volume_for_audio checks sm identity on poisoned key
        wrapper(_exec, torch.zeros(1), torch.tensor([500.0]), torch.zeros(1, 6, 4), {}, minimax_payload={"h3_span_masks": sm1})
        span_cache = captured_cfg["span_idx_cache"]
        res1 = _sh._resolve_clause_volume_for_audio(
            {"_h3_clause_volume_cfg": captured_cfg},
            tx_seg=(0, 6),
            au_spans=[(6, 10)],
            raw_au_spans=[(6, 10)],
            txt_delta=0,
            k_len=16,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        assert res1 is not None and res1[0] == [1], res1
        assert len(resolve_calls) == 1
        span_cache[(id(sm2), 6)] = (sm1, [1])  # simulate id(sm) address reuse
        wrapper(_exec, torch.zeros(1), torch.tensor([500.0]), torch.zeros(1, 6, 4), {}, minimax_payload={"h3_span_masks": sm2})
        res2 = _sh._resolve_clause_volume_for_audio(
            {"_h3_clause_volume_cfg": captured_cfg},
            tx_seg=(0, 6),
            au_spans=[(6, 10)],
            raw_au_spans=[(6, 10)],
            txt_delta=0,
            k_len=16,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        assert res2 is not None and res2[0] == [4], f"NH-11(hooks): aliased id(sm) returned stale indices {res2}!"
        assert len(resolve_calls) == 2

        # 2. Verify lse_surgery._override directly also checks sm identity on poisoned key
        from types import SimpleNamespace

        span_cache[(id(sm2), 6)] = (sm1, [1])
        q_t = torch.randn(1, 2, 12, 8)
        k_t = torch.randn(1, 2, 12, 8)
        v_t = torch.randn(1, 2, 12, 8)
        lay = SimpleNamespace(seq_len=12, segments=[(0, 6, "text"), (6, 12, "video")], signature=(6, 1, 2, 12, 0))
        captured_ov[0](
            None, q_t, k_t, v_t, 2,
            skip_reshape=True, skip_output_reshape=True,
            transformer_options={"block_index": 0, "minimax_h3_layout": lay},
        )
        assert span_cache[(id(sm2), 6)][0] is sm2 and span_cache[(id(sm2), 6)][1] == [4], (
            f"NH-11(lse_surgery): override kept poisoned sm1 entry: {span_cache[(id(sm2), 6)]}"
        )
        assert len(resolve_calls) == 3

        # 3. ON_CLEANUP clears span_idx_cache completely
        assert len(span_cache) > 0
        cleanup_fns[0](m)
        assert len(span_cache) == 0, f"NH-11: ON_CLEANUP did not clear span_idx_cache: {span_cache}"
    finally:
        _lse.resolve_clause_indices_from_span_masks = orig_resolve


def main() -> int:
    tests = [
        (name, fn)
        for name, fn in vars(test_lse_surgery).items()
        if name.startswith("test_") and callable(fn)
    ]
    for name, fn in tests:
        case(name, fn)
    case("nh10_reference_binding_conflicts", _check_nh10_reference_binding_conflicts)
    case("nh11_clause_volume_span_cache_identity_and_cleanup", _check_nh11_clause_volume_span_cache_identity_and_cleanup)
    return finish()


if __name__ == "__main__":
    sys.exit(main())

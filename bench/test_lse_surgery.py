#!/usr/bin/env python3
"""CPU-only mathematical parity & contract tests for `steering/lse_surgery.py`.

Verifies exact equivalence between our positive-convex LSE engine (`ARTIC_9` and `±log(m)`
clause volume / temporal ramp / `fl2va` vision-prefix right-alignment) and explicit
additive-bias SDPA without touching any GPU.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

REPO = Path(__file__).resolve().parent.parent
COMFY = REPO.parent.parent
if str(COMFY) not in sys.path:
    sys.path.insert(0, str(COMFY))
if str(REPO) not in sys.path:
    sys.path.insert(1, str(REPO))

import comfy.cli_args

comfy.cli_args.args.cpu = True

from steering.lse_surgery import (
    DEFAULT_ARTIC_9_HEADS,
    MiniMaxH3ArticulationRouter,
    MiniMaxH3ClauseVolume,
    _build_log_m_curve,
    apply_clause_volume_block_bhnd,
    apply_subset_gain_bhnd,
    apply_vid_to_aud_artic_block_bhnd,
    attach_clause_volume_knob,
    attach_vid_to_aud_artic_surgery,
    heads_to_block_map,
    locate_clause_token_span,
)


def _ref_biased_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """Explicit additive-bias reference SDPA in q.dtype (float64/float32)."""
    s = float(q.shape[-1]) ** -0.5
    scores = torch.matmul(q, k.transpose(-2, -1)) * s + bias
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, v)


def test_subset_gain_exact_parity_fp64_and_fp32() -> None:
    g = torch.Generator().manual_seed(42)
    b, h, seq, d = 1, 6, 48, 16
    sub = [3, 7, 8, 19, 41]

    for dtype, tol in [(torch.float64, 1e-12), (torch.float32, 1e-5)]:
        q = torch.randn((b, h, seq, d), generator=g, dtype=dtype)
        k = torch.randn((b, h, seq, d), generator=g, dtype=dtype)
        v = torch.randn((b, h, seq, d), generator=g, dtype=dtype)

        # Scalar m sweep
        for m in [0.0, 0.25, 1.0, 4.0, 16.0]:
            lm = float("-inf") if m == 0.0 else math.log(m)
            got = apply_subset_gain_bhnd(q, k, v, sub, lm, backend="exact")
            bias = torch.zeros((b, h, seq, seq), dtype=dtype)
            bias[:, :, :, sub] = lm
            want = _ref_biased_sdpa(q, k, v, bias)
            err = float((got - want).abs().max())
            assert err < tol, f"dtype={dtype} m={m}: err={err} >= {tol}"

        # Per-query + per-head tensor log_m
        lm_tensor = torch.empty((b, h, seq), dtype=dtype).uniform_(-2.0, 2.8)
        lm_tensor[:, 0, :10] = float("-inf")
        got = apply_subset_gain_bhnd(q, k, v, sub, lm_tensor, backend="exact")
        bias = torch.zeros((b, h, seq, seq), dtype=dtype)
        bias[:, :, :, sub] = lm_tensor.unsqueeze(-1)
        want = _ref_biased_sdpa(q, k, v, bias)
        err = float((got - want).abs().max())
        assert err < tol, f"dtype={dtype} heterogeneous tensor log_m: err={err} >= {tol}"


def test_extreme_saturation_no_cancellation() -> None:
    """When K_sub holds p_sub > 0.9999999999, m=0 must return exact O_other with zero NaN/cancellation."""
    g = torch.Generator().manual_seed(7)
    b, h, seq, d = 1, 4, 32, 16
    sub = [2, 3]
    q = torch.randn((b, h, seq, d), generator=g, dtype=torch.float32)
    k = torch.randn((b, h, seq, d), generator=g, dtype=torch.float32)
    v = torch.randn((b, h, seq, d), generator=g, dtype=torch.float32)

    # Align K_sub strongly with Q so softmax mass on sub approaches 1.0 (e^25 dominance)
    q_unit = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    k[:, :, sub, :] = q_unit[:, :, :1, :] * 100.0
    v[:, :, sub, :] = 1e4

    got = apply_subset_gain_bhnd(q, k, v, sub, float("-inf"), backend="exact")
    assert torch.isfinite(got).all(), "m=0 produced non-finite values under extreme saturation"

    keep = [i for i in range(seq) if i not in sub]
    want = _ref_biased_sdpa(q, k[:, :, keep, :], v[:, :, keep, :], torch.zeros((b, h, seq, len(keep))))
    err = float((got - want).abs().max())
    assert err < 1e-5, f"expected exact O_other parity on m=0 under extreme saturation, got {err}"

    # Verify naive subtraction `(O_all - p_sub * O_sub) / (1 - p_sub)` fails catastrophically on this input!
    s_scale = float(d) ** -0.5
    scores_all = torch.matmul(q, k.transpose(-2, -1)) * s_scale
    probs_all = torch.softmax(scores_all, dim=-1)
    p_sub = probs_all[:, :, :, sub].sum(dim=-1, keepdim=True)
    assert float(p_sub.max()) > 0.999999, "test setup must saturate p_sub > 0.999999"
    o_all = torch.matmul(probs_all, v)
    o_sub = torch.matmul(torch.softmax(scores_all[:, :, :, sub], dim=-1), v[:, :, sub, :])
    naive_o_other = (o_all - p_sub * o_sub) / (1.0 - p_sub)
    assert (not torch.isfinite(naive_o_other).all()) or float((naive_o_other - want).abs().max()) > 1.0, (
        "naive subtraction should exhibit catastrophic cancellation / NaN at extreme saturation"
    )

    # Near-zero finite gain m = 1e-6 should also stay finite and match reference (relative error < 1e-5 since v_sub = 1e4)
    got_tiny = apply_subset_gain_bhnd(q, k, v, sub, math.log(1e-6), backend="exact")
    bias = torch.zeros((b, h, seq, seq), dtype=torch.float32)
    bias[:, :, :, sub] = math.log(1e-6)
    want_tiny = _ref_biased_sdpa(q, k, v, bias)
    assert torch.isfinite(got_tiny).all()
    rel_err = float(((got_tiny - want_tiny).abs() / want_tiny.abs().clamp_min(1.0)).max())
    assert rel_err < 1e-5, f"expected relative err < 1e-5 at m=1e-6 with v=1e4, got {rel_err}"


def test_clause_volume_temporal_ramp_and_cross_modal() -> None:
    g = torch.Generator().manual_seed(101)
    # Segments: text [0, 12), cond [12, 16), audio [16, 36) (stereo 2x10), video [36, 56) (5x2x2)
    tx_seg = (0, 12)
    au_seg = (16, 36)
    vi_seg = (36, 56)
    seq = 56
    video_thw = (5, 2, 2)
    clause = [2, 3, 4]

    q = torch.randn((1, 4, seq, 16), generator=g, dtype=torch.float64)
    k = torch.randn((1, 4, seq, 16), generator=g, dtype=torch.float64)
    v = torch.randn((1, 4, seq, 16), generator=g, dtype=torch.float64)

    # 1. Cross-modal video-only deletion (c6): vid=0.0, aud=1.0 (text remains open for audio)
    got_c6 = apply_clause_volume_block_bhnd(
        q, k, v,
        tx_seg=tx_seg, au_seg=au_seg, vi_seg=vi_seg, video_thw=video_thw,
        clause_rel_indices=clause, vid_gain=0.0, aud_gain=1.0, backend="exact",
    )
    bias_c6 = torch.zeros((1, 4, seq, seq), dtype=torch.float64)
    bias_c6[:, :, vi_seg[0]:vi_seg[1], clause] = float("-inf")
    want_c6 = _ref_biased_sdpa(q, k, v, bias_c6)
    assert float((got_c6 - want_c6).abs().max()) < 1e-12

    # 2. Full AV mute (c1): vid=0.0, aud=0.0, seal_txt_on_mute=True
    got_c1 = apply_clause_volume_block_bhnd(
        q, k, v,
        tx_seg=tx_seg, au_seg=au_seg, vi_seg=vi_seg, video_thw=video_thw,
        clause_rel_indices=clause, vid_gain=0.0, aud_gain=0.0, seal_txt_on_mute=True, backend="exact",
    )
    bias_c1 = torch.zeros((1, 4, seq, seq), dtype=torch.float64)
    bias_c1[:, :, vi_seg[0]:vi_seg[1], clause] = float("-inf")
    bias_c1[:, :, au_seg[0]:au_seg[1], clause] = float("-inf")
    bias_c1[:, :, tx_seg[0]:tx_seg[1], clause] = float("-inf")
    want_c1 = _ref_biased_sdpa(q, k, v, bias_c1)
    assert float((got_c1 - want_c1).abs().max()) < 1e-12

    # 3. Single-pass temporal ramp (c5, unsealed): 0.0 -> 16.0 across video (5x2x2) & stereo audio (2x10)
    got_c5 = apply_clause_volume_block_bhnd(
        q, k, v,
        tx_seg=tx_seg, au_seg=au_seg, vi_seg=vi_seg, video_thw=video_thw,
        clause_rel_indices=clause, vid_gain=0.0, aud_gain=0.0,
        ramp_end_gain=16.0, ramp_start_frac=0.22, ramp_end_frac=0.82,
        seal_qtxt_late_half=False, backend="exact",
    )
    t_vi = (torch.arange(5, dtype=torch.float64) / 4.0).repeat_interleave(4)
    t_au_1 = torch.arange(10, dtype=torch.float64) / 9.0
    t_au = torch.cat([t_au_1, t_au_1], dim=0)
    lm_vi = _build_log_m_curve(t_vi, 0.0, 16.0, 0.22, 0.82, dtype=torch.float64)
    lm_au = _build_log_m_curve(t_au, 0.0, 16.0, 0.22, 0.82, dtype=torch.float64)
    # Check ramp monotonicity and exact endpoints
    assert math.isinf(float(lm_vi[0])) and float(lm_vi[0]) < 0.0
    assert abs(float(lm_vi[-1]) - math.log(16.0)) < 1e-5
    assert float(lm_au[0]) == float(lm_au[10])  # stereo left & right match in time
    assert float(lm_au[4]) < float(lm_au[7]) < float(lm_au[9])

    bias_c5 = torch.zeros((1, 4, seq, seq), dtype=torch.float64)
    bias_c5[:, :, vi_seg[0]:vi_seg[1], clause] = lm_vi.to(torch.float64).view(1, 1, -1, 1)
    bias_c5[:, :, au_seg[0]:au_seg[1], clause] = lm_au.to(torch.float64).view(1, 1, -1, 1)
    want_c5 = _ref_biased_sdpa(q, k, v, bias_c5)
    assert float((got_c5 - want_c5).abs().max()) < 1e-12


def test_fl2va_vision_prefix_right_alignment() -> None:
    """In fl2va/ref2va, vision tokens precede prompt text; right-alignment targets only prompt keys."""
    g = torch.Generator().manual_seed(303)
    # 48 vision prefix tokens + 16 prompt tokens => tx_seg = (0, 64)
    tx_seg = (0, 64)
    au_seg = (64, 72)
    vi_seg = (72, 88)
    seq = 88
    prompt_len = 16
    clause_rel = [3, 4, 5]
    expected_abs = [48 + 3, 48 + 4, 48 + 5]

    q = torch.randn((1, 4, seq, 16), generator=g, dtype=torch.float64)
    k = torch.randn((1, 4, seq, 16), generator=g, dtype=torch.float64)
    v = torch.randn((1, 4, seq, 16), generator=g, dtype=torch.float64)

    got = apply_clause_volume_block_bhnd(
        q, k, v,
        tx_seg=tx_seg, au_seg=au_seg, vi_seg=vi_seg, video_thw=(4, 2, 2),
        clause_rel_indices=clause_rel, prompt_token_len=prompt_len,
        vid_gain=4.0, aud_gain=4.0, backend="exact",
    )
    bias = torch.zeros((1, 4, seq, seq), dtype=torch.float64)
    bias[:, :, au_seg[0]:au_seg[1], expected_abs] = math.log(4.0)
    bias[:, :, vi_seg[0]:vi_seg[1], expected_abs] = math.log(4.0)
    want = _ref_biased_sdpa(q, k, v, bias)
    assert float((got - want).abs().max()) < 1e-12

    # Ensure unshifted keys [3, 4, 5] were NOT modified
    wrong_bias = torch.zeros((1, 4, seq, seq), dtype=torch.float64)
    wrong_bias[:, :, au_seg[0]:au_seg[1], clause_rel] = math.log(4.0)
    wrong_bias[:, :, vi_seg[0]:vi_seg[1], clause_rel] = math.log(4.0)
    wrong = _ref_biased_sdpa(q, k, v, wrong_bias)
    assert float((got - wrong).abs().max()) > 1e-3


def test_artic9_modes_and_1hop_seal() -> None:
    g = torch.Generator().manual_seed(909)
    # Include a cond gap [10, 14) between text and audio to verify gap preservation!
    tx_seg = (0, 10)
    au_seg = (14, 26)
    vi_seg = (26, 42)
    seq = 42
    n_heads = 6
    artic_heads = [(31, 1), (31, 4)]
    hmap = heads_to_block_map(artic_heads)

    q = torch.randn((1, n_heads, seq, 16), generator=g, dtype=torch.float64)
    k = torch.randn((1, n_heads, seq, 16), generator=g, dtype=torch.float64)
    v = torch.randn((1, n_heads, seq, 16), generator=g, dtype=torch.float64)

    # 1. preserve_articulation on block 31 (has 2 ARTIC heads) at gain=1.0 and gain=3.0
    for gain in [1.0, 3.0]:
        for seal in [True, False]:
            got = apply_vid_to_aud_artic_block_bhnd(
                q, k, v,
                tx_seg=tx_seg, au_seg=au_seg, vi_seg=vi_seg,
                block_idx=31, mode="preserve_articulation", head_map=hmap,
                artic_gain=gain, seal_txt_to_aud=seal, backend="exact",
            )
            bias = torch.zeros((1, n_heads, seq, seq), dtype=torch.float64)
            if seal:
                bias[:, :, tx_seg[0]:tx_seg[1], au_seg[0]:au_seg[1]] = float("-inf")
            for h in range(n_heads):
                if h in (1, 4):
                    bias[:, h, vi_seg[0]:vi_seg[1], au_seg[0]:au_seg[1]] = math.log(gain)
                else:
                    bias[:, h, vi_seg[0]:vi_seg[1], au_seg[0]:au_seg[1]] = float("-inf")
            want = _ref_biased_sdpa(q, k, v, bias)
            err = float((got - want).abs().max())
            assert err < 1e-12, f"preserve gain={gain} seal={seal}: err={err}"

    # 2. boost_articulation on block 31 (ONLY heads 1, 4 get +log(gain); all other heads & Q_txt stay 1.0x!)
    for gain in [0.25, 1.0, 2.5, 4.0]:
        got_boost = apply_vid_to_aud_artic_block_bhnd(
            q, k, v,
            tx_seg=tx_seg, au_seg=au_seg, vi_seg=vi_seg,
            block_idx=31, mode="boost_articulation", head_map=hmap,
            artic_gain=gain, seal_txt_to_aud=True, backend="exact",
        )
        bias_boost = torch.zeros((1, n_heads, seq, seq), dtype=torch.float64)
        for h in (1, 4):
            bias_boost[:, h, vi_seg[0]:vi_seg[1], au_seg[0]:au_seg[1]] = math.log(gain)
        want_boost = _ref_biased_sdpa(q, k, v, bias_boost)
        assert float((got_boost - want_boost).abs().max()) < 1e-12, f"boost gain={gain}"

    # 3. mute_articulation on block 31 (cuts ONLY heads 1, 4; Q_txt -> K_aud stays open!)
    got_mute = apply_vid_to_aud_artic_block_bhnd(
        q, k, v,
        tx_seg=tx_seg, au_seg=au_seg, vi_seg=vi_seg,
        block_idx=31, mode="mute_articulation", head_map=hmap,
        seal_txt_to_aud=True, backend="exact",
    )
    bias_mute = torch.zeros((1, n_heads, seq, seq), dtype=torch.float64)
    for h in (1, 4):
        bias_mute[:, h, vi_seg[0]:vi_seg[1], au_seg[0]:au_seg[1]] = float("-inf")
    want_mute = _ref_biased_sdpa(q, k, v, bias_mute)
    assert float((got_mute - want_mute).abs().max()) < 1e-12

    # 4. zero_all on non-ARTIC block 10
    got_zero = apply_vid_to_aud_artic_block_bhnd(
        q, k, v,
        tx_seg=tx_seg, au_seg=au_seg, vi_seg=vi_seg,
        block_idx=10, mode="zero_all", head_map=hmap,
        seal_txt_to_aud=True, backend="exact",
    )
    bias_zero = torch.zeros((1, n_heads, seq, seq), dtype=torch.float64)
    bias_zero[:, :, tx_seg[0]:tx_seg[1], au_seg[0]:au_seg[1]] = float("-inf")
    bias_zero[:, :, vi_seg[0]:vi_seg[1], au_seg[0]:au_seg[1]] = float("-inf")
    want_zero = _ref_biased_sdpa(q, k, v, bias_zero)
    assert float((got_zero - want_zero).abs().max()) < 1e-12


def test_locate_clause_token_span_and_node_contracts() -> None:
    # Exact Sweep 1D 9-head roster integrity
    assert len(DEFAULT_ARTIC_9_HEADS) == 9
    assert len(set(DEFAULT_ARTIC_9_HEADS)) == 9
    assert (23, 50) in DEFAULT_ARTIC_9_HEADS  # sole shared bidirectional lip-sync head

    # Mock Qwen3-VL tokenizer
    vocab = ["A ", "quiet ", "Kyoto ", "alley ", "in ", "heavy ", "pouring ", "rain", " at ", "night."]

    class _FakeTok:
        def decode(self, ids, skip_special_tokens=False):
            return vocab[ids[0]]

    class _FakeClip:
        tokenizer = SimpleNamespace(qwen3vl_32b=SimpleNamespace(tokenizer=_FakeTok()))

        def tokenize(self, text):
            return {"qwen3vl_32b": [[(i, 1.0) for i in range(len(vocab))]]}

    idx, pieces, total_len = locate_clause_token_span(_FakeClip(), "".join(vocab), ["heavy pouring rain"])
    assert idx == [5, 6, 7], f"got {idx}"
    assert pieces == ["heavy ", "pouring ", "rain"], f"got {pieces}"
    assert total_len == len(vocab)

    try:
        locate_clause_token_span(_FakeClip(), "".join(vocab), ["thunderstorm"])
        raise AssertionError("missing phrase should have raised ValueError")
    except ValueError:
        pass

    # Verify schemas & wrapper propagation (`_h3_force_optimized_attention=True` + prev_override pass-through)
    s_art = MiniMaxH3ArticulationRouter.define_schema()
    assert s_art.node_id == "MiniMaxH3ArticulationRouter"
    assert [i.id for i in s_art.inputs] == ["model", "mode", "articulation_gain", "seal_txt_to_aud", "backend"]

    s_cl = MiniMaxH3ClauseVolume.define_schema()
    assert s_cl.node_id == "MiniMaxH3ClauseVolume"
    assert [i.id for i in s_cl.inputs] == [
        "model", "clip", "prompt", "target_phrases", "video_gain",
        "audio_gain", "enable_temporal_ramp", "ramp_end_gain", "backend",
        "seal_ramp_qtxt",
    ]

    class _FakeModel:
        def __init__(self):
            self.wrappers = {}

        def clone(self):
            m = _FakeModel()
            m.wrappers = dict(self.wrappers)
            return m

        def add_wrapper_with_key(self, kind, key, fn):
            self.wrappers[(kind, key)] = fn

    fm = _FakeModel()
    m1 = attach_vid_to_aud_artic_surgery(fm, mode="preserve_articulation", backend="exact")
    w1 = next(iter(m1.wrappers.values()))
    seen = {}

    def _exec(x, ts, ctx, to, **kw):
        seen["force"] = to.get("_h3_force_optimized_attention")
        seen["override"] = to.get("optimized_attention_override")
        return "ok"

    assert w1(_exec, None, None, None, {"optimized_attention_override": lambda *a, **k: "prev_called"}) == "ok"
    assert seen["force"] is True
    # When layout is absent (e.g. TokenRefiner block), must delegate cleanly to prev_override!
    dummy = torch.zeros((1, 4, 8, 16))
    assert seen["override"](lambda *a, **k: "next_called", dummy, dummy, dummy, 4, skip_reshape=True) == "prev_called"

    m2 = attach_clause_volume_knob(fm, clause_indices=[1, 2], prompt_token_len=10, vid_gain=0.0, aud_gain=0.0, backend="exact")
    w2 = next(iter(m2.wrappers.values()))
    seen2 = {}
    assert w2(
        lambda x, ts, ctx, to, **kw: (seen2.update(to), "ok")[1],
        None, None, None, {},
    ) == "ok"
    assert seen2.get("_h3_force_optimized_attention") is True

    # Verify Sol / prev_override passthrough for boost_articulation & mute_articulation:
    # 1. Only the 7 ARTIC_9 blocks are listed in `_h3_force_optimized_attention` (not all 50!)
    # 2. Non-ARTIC_9 blocks return `prev_override` output untouched with zero unpack
    # 3. Active ARTIC_9 blocks call `prev_override` once and preserve non-ARTIC_9 heads bit-for-bit!
    m_noop = attach_vid_to_aud_artic_surgery(fm, mode="boost_articulation", artic_gain=1.0, backend="exact")
    assert len(m_noop.wrappers) == 0, "boost_articulation at gain=1.0 should be a zero-overhead pass-through"

    custom_heads = [(31, 1), (31, 3)]
    for sp_mode, sp_gain in [("boost_articulation", 2.5), ("mute_articulation", 1.0)]:
        m_sp = attach_vid_to_aud_artic_surgery(
            fm, mode=sp_mode, artic_gain=sp_gain, heads=custom_heads, backend="exact"
        )
        w_sp = next(iter(m_sp.wrappers.values()))
        cap = {}
        sol_calls = []

        def _fake_sol_override(next_fn, q, k, v, n_heads, **kw):
            sol_calls.append(kw.get("transformer_options", {}).get("block_index"))
            # Distinct sentinel tensor simulating sparse Sol output
            return torch.full_like(q, 77.0)

        w_sp(
            lambda x, ts, ctx, to, **kw: (cap.update(to), "ok")[1],
            None, None, None, {"optimized_attention_override": _fake_sol_override},
        )
        assert cap["_h3_force_optimized_attention"] == frozenset({31})
        ov = cap["optimized_attention_override"]
        g_sp = torch.Generator().manual_seed(55)
        seq_sp, h_sp, d_sp = 24, 4, 8
        q_sp = torch.randn((1, h_sp, seq_sp, d_sp), generator=g_sp, dtype=torch.float64)
        k_sp = torch.randn((1, h_sp, seq_sp, d_sp), generator=g_sp, dtype=torch.float64)
        v_sp = torch.randn((1, h_sp, seq_sp, d_sp), generator=g_sp, dtype=torch.float64)
        layout = SimpleNamespace(seq_len=seq_sp, segments=[(0, 6, "text"), (6, 14, "audio"), (14, 24, "video")])

        # Non-ARTIC block 10: 100% untouched Sol output!
        out_b10 = ov(
            None, q_sp, k_sp, v_sp, h_sp, skip_reshape=True, skip_output_reshape=True,
            transformer_options={"block_index": 10, "minimax_h3_layout": layout},
        )
        assert torch.equal(out_b10, torch.full_like(q_sp, 77.0))

        # Active ARTIC block 31: Sol called once, heads 0 & 2 + text/audio keep sentinel 77.0 bit-for-bit,
        # while heads 1 & 3 on video [14:24] get exact post-spliced Flash/LSE output!
        out_b31 = ov(
            None, q_sp, k_sp, v_sp, h_sp, skip_reshape=True, skip_output_reshape=True,
            transformer_options={"block_index": 31, "minimax_h3_layout": layout},
        )
        assert sol_calls == [10, 31]
        assert torch.equal(out_b31[:, [0, 2], :, :], torch.full((1, 2, seq_sp, d_sp), 77.0, dtype=torch.float64))
        assert torch.equal(out_b31[:, :, :14, :], torch.full((1, h_sp, 14, d_sp), 77.0, dtype=torch.float64))
        # Compare spliced heads [1, 3] on video [14:24] directly against exact biased SDPA
        bias_sp = torch.zeros((1, h_sp, seq_sp, seq_sp), dtype=torch.float64)
        bias_sp[:, [1, 3], 14:24, 6:14] = float("-inf") if sp_mode == "mute_articulation" else math.log(sp_gain)
        want_sp = _ref_biased_sdpa(q_sp, k_sp, v_sp, bias_sp)
        assert float((out_b31[:, [1, 3], 14:24, :] - want_sp[:, [1, 3], 14:24, :]).abs().max()) < 1e-12

    # Verify single-owner `container_function` forwarding (releases raw Q/K/V on ALL 50 blocks!)
    class _HeldBox:
        def __init__(self, t):
            self._t = t
            self.taken = False

        def peek(self):
            assert not self.taken, "peek after take"
            return self._t

        def take(self):
            assert not self.taken, "double take on single-owner container"
            self.taken = True
            t = self._t
            self._t = None
            return t

    container_events = []

    def _prev_with_cf(next_fn, q, k, v, n_heads, **kw):
        raise AssertionError("should have invoked prev.container_function instead of tensor path")

    def _prev_cf(q_box, k_box, v_box, n_heads, **kw):
        assert not torch.is_tensor(q_box) and not q_box.taken
        qt, kt, vt = q_box.take(), k_box.take(), v_box.take()
        container_events.append((kw.get("transformer_options", {}).get("block_index"), qt.shape))
        return torch.full_like(qt, 55.0)

    _prev_with_cf.container_function = _prev_cf

    m_cf = attach_vid_to_aud_artic_surgery(
        fm, mode="boost_articulation", artic_gain=2.5, heads=[(31, 1), (31, 3)], backend="exact"
    )
    cap_cf = {}
    next(iter(m_cf.wrappers.values()))(
        lambda x, ts, ctx, to, **kw: (cap_cf.update(to), "ok")[1],
        None, None, None, {"optimized_attention_override": _prev_with_cf},
    )
    ov_cf = cap_cf["optimized_attention_override"]
    assert getattr(ov_cf, "container_function", None) is not None

    # Non-ARTIC block 10 via container_function
    qb10, kb10, vb10 = _HeldBox(q_sp), _HeldBox(k_sp), _HeldBox(v_sp)
    o10_cf = ov_cf.container_function(
        qb10, kb10, vb10, h_sp, skip_reshape=True, skip_output_reshape=True,
        transformer_options={"block_index": 10, "minimax_h3_layout": layout},
    )
    assert qb10.taken and kb10.taken and vb10.taken
    assert torch.equal(o10_cf, torch.full_like(q_sp, 55.0))

    # Active ARTIC block 31 via container_function: still hands unconsumed containers to prev.container_function
    # AND produces exact float64 < 1e-12 splice on ARTIC_9 heads [1, 3]!
    qb31, kb31, vb31 = _HeldBox(q_sp), _HeldBox(k_sp), _HeldBox(v_sp)
    o31_cf = ov_cf.container_function(
        qb31, kb31, vb31, h_sp, skip_reshape=True, skip_output_reshape=True,
        transformer_options={"block_index": 31, "minimax_h3_layout": layout},
    )
    assert qb31.taken and kb31.taken and vb31.taken
    assert container_events == [(10, q_sp.shape), (31, q_sp.shape)]
    assert torch.equal(o31_cf[:, [0, 2], :, :], torch.full((1, 2, seq_sp, d_sp), 55.0, dtype=torch.float64))
    bias_cf = torch.zeros((1, h_sp, seq_sp, seq_sp), dtype=torch.float64)
    bias_cf[:, [1, 3], 14:24, 6:14] = math.log(2.5)
    want_cf = _ref_biased_sdpa(q_sp, k_sp, v_sp, bias_cf)
    assert float((o31_cf[:, [1, 3], 14:24, :] - want_cf[:, [1, 3], 14:24, :]).abs().max()) < 1e-12

    # Clause volume pass-through (TokenRefiner block_index=None) also forwards container_function!
    m_cl_cf = attach_clause_volume_knob(fm, clause_indices=[1, 2], prompt_token_len=6, vid_gain=4.0, aud_gain=4.0, backend="exact")
    cap_cl = {}
    next(iter(m_cl_cf.wrappers.values()))(
        lambda x, ts, ctx, to, **kw: (cap_cl.update(to), "ok")[1],
        None, None, None, {"optimized_attention_override": _prev_with_cf},
    )
    ov_cl = cap_cl["optimized_attention_override"]
    assert getattr(ov_cl, "container_function", None) is not None
    q_ref, k_ref, v_ref = _HeldBox(q_sp), _HeldBox(k_sp), _HeldBox(v_sp)
    o_ref = ov_cl.container_function(
        q_ref, k_ref, v_ref, h_sp, skip_reshape=True, skip_output_reshape=True,
        transformer_options={"block_index": None},
    )
    assert q_ref.taken and torch.equal(o_ref, torch.full_like(q_sp, 55.0))

    # Verify `_infer_video_thw` resolves core `PackedLayout.signature = (text, vt, lh, lw, aud_t)`
    from steering.lse_surgery import _infer_video_thw

    assert _infer_video_thw(SimpleNamespace(signature=(111, 27, 48, 84, 150)), (411, 411 + 27 * 24 * 42)) == (27, 24, 42)
    assert _infer_video_thw(SimpleNamespace(video_thw=(5, 2, 2)), (0, 20)) == (5, 2, 2)


def test_head_map_refused_where_it_does_not_fit() -> None:
    """A `(block, head)` map is refused on a model or an attention call it does not fit.

    Before the guard a head the call lacked was dropped and the node carried on, so a pruned model or
    a per-head-group caller steered other heads, or none, with no error.
    """
    from steering import hooks as sh

    class _Patcher:
        def __init__(self, n_blocks: int, n_heads: int) -> None:
            self.geometry = (n_blocks, n_heads)
            self.wrappers: dict = {}
            blocks = [SimpleNamespace(attn=SimpleNamespace(heads=n_heads)) for _ in range(n_blocks)]
            self.model = SimpleNamespace(diffusion_model=SimpleNamespace(blocks=blocks))

        def clone(self):
            cp = _Patcher(*self.geometry)
            cp.wrappers = dict(self.wrappers)
            return cp

        def add_wrapper_with_key(self, kind, key, fn):
            self.wrappers[(kind, key)] = fn

    def _refused(fn, needle: str) -> None:
        try:
            fn()
        except ValueError as exc:
            assert needle in str(exc), f"refused for another reason: {exc}"
            return
        raise AssertionError(f"expected a refusal naming {needle!r}")

    def _attach(n_blocks: int, n_heads: int, **kw):
        return attach_vid_to_aud_artic_surgery(
            _Patcher(n_blocks, n_heads), mode="mute_articulation", backend="exact", **kw
        )

    atlas_blocks, atlas_heads = sh.ATLAS_HEAD_GEOMETRY
    assert max(b for b, _ in DEFAULT_ARTIC_9_HEADS) < atlas_blocks
    assert max(h for _, h in DEFAULT_ARTIC_9_HEADS) < atlas_heads

    # 1. The preset attaches on the atlas geometry and on no other, even one with room for every index.
    assert len(_attach(atlas_blocks, atlas_heads).wrappers) == 1
    _refused(lambda: _attach(atlas_blocks - 5, atlas_heads), "ATLAS_HEAD_GEOMETRY")
    _refused(lambda: _attach(atlas_blocks, atlas_heads // 2), "ATLAS_HEAD_GEOMETRY")
    _refused(lambda: _attach(atlas_blocks + 2, atlas_heads + 8), "ATLAS_HEAD_GEOMETRY")
    # A mode that attaches nothing has nothing to refuse.
    off = attach_vid_to_aud_artic_surgery(_Patcher(4, 4), mode="off", backend="exact")
    assert len(off.wrappers) == 0

    # 2. A map the caller wrote needs only that every listed head exists.
    custom = [(31, 1), (31, 3)]
    assert len(_attach(40, 8, heads=custom).wrappers) == 1
    _refused(lambda: _attach(40, 8, heads=[(31, 1), (31, 9)]), "heads [9] do not exist")
    _refused(lambda: _attach(20, 8, heads=custom), "block 31")

    # 3. An attention call carrying one head group is refused on a listed block and left alone elsewhere.
    cap: dict = {}
    next(iter(_attach(40, 8, heads=custom).wrappers.values()))(
        lambda x, ts, ctx, to, **kw: (cap.update(to), "ok")[1],
        None, None, None,
        {"optimized_attention_override": lambda next_fn, q, k, v, n_heads, **kw: torch.full_like(q, 7.0)},
    )
    ov = cap["optimized_attention_override"]
    layout = SimpleNamespace(seq_len=24, segments=[(0, 6, "text"), (6, 14, "audio"), (14, 24, "video")])
    group = torch.zeros((1, 4, 24, 8), dtype=torch.float64)

    def _call(block_index: int):
        return ov(
            None, group, group, group, 4, skip_reshape=True, skip_output_reshape=True,
            transformer_options={"block_index": block_index, "minimax_h3_layout": layout},
        )

    _refused(lambda: _call(31), "per head group")
    assert torch.equal(_call(10), torch.full_like(group, 7.0))

    # 4. The block function refuses a listed head the call lacks instead of dropping it.
    six = torch.zeros((1, 6, 42, 16), dtype=torch.float64)
    _refused(
        lambda: apply_vid_to_aud_artic_block_bhnd(
            six, six, six,
            tx_seg=(0, 10), au_seg=(14, 26), vi_seg=(26, 42),
            block_idx=31, mode="mute_articulation", head_map={31: [1, 9]},
            artic_gain=1.0, seal_txt_to_aud=True, backend="exact",
        ),
        "attention call has 6 heads",
    )


def test_clause_volume_q1_late_half_qtxt_seal() -> None:
    """Verify opt-in Sweep 3 `q1` temporal-horizon seal and clamped midpoint split (<1e-12 fp64)."""
    g = torch.Generator().manual_seed(303)
    # Segments: text [0, 10), cond [10, 14), stereo audio [14, 34) (2x10), video [34, 54) (5x2x2)
    tx_seg = (0, 10)
    au_seg = (14, 34)
    vi_seg = (34, 54)
    seq = 54
    video_thw = (5, 2, 2)
    clause = [2, 3, 4]

    q = torch.randn((1, 4, seq, 16), generator=g, dtype=torch.float64)
    k = torch.randn((1, 4, seq, 16), generator=g, dtype=torch.float64)
    v = torch.randn((1, 4, seq, 16), generator=g, dtype=torch.float64)

    t_vi = (torch.arange(5, dtype=torch.float64) / 4.0).repeat_interleave(4)
    t_au_1 = torch.arange(10, dtype=torch.float64) / 9.0
    t_au = torch.cat([t_au_1, t_au_1], dim=0)

    def _ref_for(r_start: float, r_end: float, vid_cut: int | None, aud_cut: int | None) -> torch.Tensor:
        lm_vi = _build_log_m_curve(t_vi, 0.0, 8.0, r_start, r_end, dtype=torch.float64)
        lm_au = _build_log_m_curve(t_au, 0.0, 8.0, r_start, r_end, dtype=torch.float64)
        bias = torch.zeros((1, 4, seq, seq), dtype=torch.float64)
        bias[:, :, vi_seg[0]:vi_seg[1], clause] = lm_vi.view(1, 1, -1, 1)
        bias[:, :, au_seg[0]:au_seg[1], clause] = lm_au.view(1, 1, -1, 1)
        if vid_cut is not None:
            bias[:, :, tx_seg[0]:tx_seg[1], vi_seg[0] + vid_cut * 4 : vi_seg[1]] = float("-inf")
        if aud_cut is not None:
            bias[:, :, tx_seg[0]:tx_seg[1], au_seg[0] + aud_cut : au_seg[0] + 10] = float("-inf")
            bias[:, :, tx_seg[0]:tx_seg[1], au_seg[0] + 10 + aud_cut : au_seg[1]] = float("-inf")
        return _ref_biased_sdpa(q, k, v, bias)

    # 1. Default (`seal_qtxt_late_half=False`) leaves Q_txt unmasked
    got_default = apply_clause_volume_block_bhnd(
        q, k, v,
        tx_seg=tx_seg, au_seg=au_seg, vi_seg=vi_seg, video_thw=video_thw,
        clause_rel_indices=clause, vid_gain=0.0, aud_gain=0.0,
        ramp_end_gain=8.0, ramp_start_frac=0.22, ramp_end_frac=0.82, backend="exact",
    )
    assert float((got_default - _ref_for(0.22, 0.82, None, None)).abs().max()) < 1e-12

    # 2. Opt-in (`seal_qtxt_late_half=True`) at default 0.22..0.82 -> split_frac=0.52 (vid_cut=3, aud_cut=5)
    got_q1 = apply_clause_volume_block_bhnd(
        q, k, v,
        tx_seg=tx_seg, au_seg=au_seg, vi_seg=vi_seg, video_thw=video_thw,
        clause_rel_indices=clause, vid_gain=0.0, aud_gain=0.0,
        ramp_end_gain=8.0, ramp_start_frac=0.22, ramp_end_frac=0.82,
        seal_qtxt_late_half=True, backend="exact",
    )
    assert float((got_q1 - _ref_for(0.22, 0.82, 3, 5)).abs().max()) < 1e-12
    assert float((got_q1[:, :, tx_seg[0]:tx_seg[1]] - got_default[:, :, tx_seg[0]:tx_seg[1]]).abs().max()) > 1e-3
    assert float((got_q1[:, :, au_seg[0]:] - got_default[:, :, au_seg[0]:]).abs().max()) < 1e-12

    # 3. Custom late ramp window (0.60..1.00 -> split_frac=0.80 -> vid_cut=4, aud_cut=8)
    got_late = apply_clause_volume_block_bhnd(
        q, k, v,
        tx_seg=tx_seg, au_seg=au_seg, vi_seg=vi_seg, video_thw=video_thw,
        clause_rel_indices=clause, vid_gain=0.0, aud_gain=0.0,
        ramp_end_gain=8.0, ramp_start_frac=0.60, ramp_end_frac=1.00,
        seal_qtxt_late_half=True, backend="exact",
    )
    assert float((got_late - _ref_for(0.60, 1.00, 4, 8)).abs().max()) < 1e-12

    # 4. Extreme fractions clamp strictly to [1, vt-1] and [1, au_t-1]
    got_low = apply_clause_volume_block_bhnd(
        q, k, v,
        tx_seg=tx_seg, au_seg=au_seg, vi_seg=vi_seg, video_thw=video_thw,
        clause_rel_indices=clause, vid_gain=0.0, aud_gain=0.0,
        ramp_end_gain=8.0, ramp_start_frac=0.0, ramp_end_frac=0.0,
        seal_qtxt_late_half=True, backend="exact",
    )
    assert float((got_low - _ref_for(0.0, 0.0, 1, 1)).abs().max()) < 1e-12
    got_high = apply_clause_volume_block_bhnd(
        q, k, v,
        tx_seg=tx_seg, au_seg=au_seg, vi_seg=vi_seg, video_thw=video_thw,
        clause_rel_indices=clause, vid_gain=0.0, aud_gain=0.0,
        ramp_end_gain=8.0, ramp_start_frac=1.0, ramp_end_frac=1.0,
        seal_qtxt_late_half=True, backend="exact",
    )
    assert float((got_high - _ref_for(1.0, 1.0, 4, 9)).abs().max()) < 1e-12

    # 5. Single-frame image (`vt=1`, `au_seg=None`) is a clean no-op
    img_vi = (10, 14)
    q_img = torch.randn((1, 4, 14, 16), generator=g, dtype=torch.float64)
    k_img = torch.randn((1, 4, 14, 16), generator=g, dtype=torch.float64)
    v_img = torch.randn((1, 4, 14, 16), generator=g, dtype=torch.float64)
    got_img_on = apply_clause_volume_block_bhnd(
        q_img, k_img, v_img,
        tx_seg=(0, 10), au_seg=None, vi_seg=img_vi, video_thw=(1, 2, 2),
        clause_rel_indices=clause, vid_gain=0.0, aud_gain=0.0,
        ramp_end_gain=8.0, seal_qtxt_late_half=True, backend="exact",
    )
    got_img_off = apply_clause_volume_block_bhnd(
        q_img, k_img, v_img,
        tx_seg=(0, 10), au_seg=None, vi_seg=img_vi, video_thw=(1, 2, 2),
        clause_rel_indices=clause, vid_gain=0.0, aud_gain=0.0,
        ramp_end_gain=8.0, seal_qtxt_late_half=False, backend="exact",
    )
    assert float((got_img_on - got_img_off).abs().max()) < 1e-12


def test_clause_volume_resolves_from_span_masks_drop_row0_and_empty_prompt() -> None:
    """Verify `attach_clause_volume_knob` reads `h3_span_masks._h3_token_ids` after drop_row0 & on empty prompt."""
    import h3_lens
    import h3_spans
    from comfy.ldm.minimax.model import PackedLayout
    from comfy.patcher_extension import WrappersMP
    from comfy.text_encoders.minimax import MiniMaxH3Tokenizer
    from steering.lse_surgery import resolve_clause_indices_from_span_masks

    tok = MiniMaxH3Tokenizer()
    hf_tok = tok.qwen3vl_32b.tokenizer
    prompt = "A woman in a crimson velvet jacket walks past a stone archway."
    ids = [int(t[0]) for t in tok.tokenize_with_weights(prompt)["qwen3vl_32b"][0]]
    decode = lambda id_seq: hf_tok.decode(list(id_seq), skip_special_tokens=False)
    sm_full = h3_spans.spans(ids, [1] * len(ids), decode)
    sm_drop = h3_lens._slice_span_masks_drop_row0(sm_full)

    # Full sequence vs drop_row0 sequence: drop_row0 indices are shifted by exactly -1
    idx_full = resolve_clause_indices_from_span_masks(sm_full, ["crimson velvet jacket"], len(ids))
    idx_drop = resolve_clause_indices_from_span_masks(sm_drop, ["crimson velvet jacket"], len(ids) - 1)
    assert idx_full and idx_drop == [i - 1 for i in idx_full], (idx_full, idx_drop)

    # MiniMaxH3ClauseVolume.execute with empty prompt="" attaches deferred wrapper and executes via h3_span_masks
    class _ModelStub:
        def __init__(self):
            self.wrappers: dict = {}

        def clone(self):
            c = _ModelStub()
            return c

        def add_wrapper_with_key(self, kind, key, fn):
            self.wrappers.setdefault(kind, {})[key] = fn

    node_out = MiniMaxH3ClauseVolume.execute(
        model=_ModelStub(),
        clip=SimpleNamespace(tokenizer=tok),
        prompt="",
        target_phrases="crimson velvet jacket",
        video_gain=0.0,
        audio_gain=1.0,
        enable_temporal_ramp=False,
        ramp_end_gain=8.0,
        backend="exact",
        seal_ramp_qtxt=False,
    )
    patched = node_out.args[0]
    wrapper = patched.wrappers[WrappersMP.DIFFUSION_MODEL]["h3_lse_clause_volume"]

    tx_len = len(ids) - 1
    vi_len = 8
    au_len = 4
    seq = tx_len + au_len + vi_len
    layout = SimpleNamespace(
        seq_len=seq,
        segments=((0, tx_len, "text"), (tx_len, tx_len + au_len, "audio"), (tx_len + au_len, seq, "video")),
        video_thw=(2, 2, 2),
        signature=(1, 2, 4, 4),
    )
    g = torch.Generator().manual_seed(11)
    q = torch.randn((1, 4, seq, 16), generator=g, dtype=torch.float64)
    k = torch.randn((1, 4, seq, 16), generator=g, dtype=torch.float64)
    v = torch.randn((1, 4, seq, 16), generator=g, dtype=torch.float64)
    captured: dict[str, torch.Tensor] = {}

    def _exec(x, timestep, context, to, **kw):
        override = to["optimized_attention_override"]
        out = override(
            lambda *a, **kwa: None,
            q,
            k,
            v,
            4,
            skip_reshape=True,
            skip_output_reshape=True,
            transformer_options={"block_index": 0, "minimax_h3_layout": layout},
        )
        captured["out"] = out
        return out

    wrapper(_exec, None, None, None, {"cond_or_uncond": [0]}, h3_span_masks=sm_drop)
    expected = apply_clause_volume_block_bhnd(
        q,
        k,
        v,
        tx_seg=(0, tx_len),
        au_seg=(tx_len, tx_len + au_len),
        vi_seg=(tx_len + au_len, seq),
        video_thw=(2, 2, 2),
        clause_rel_indices=idx_drop,
        prompt_token_len=None,
        vid_gain=0.0,
        aud_gain=1.0,
        backend="exact",
    )
    assert float((captured["out"] - expected).abs().max()) < 1e-12


def main() -> int:
    tests = [
        test_subset_gain_exact_parity_fp64_and_fp32,
        test_extreme_saturation_no_cancellation,
        test_clause_volume_temporal_ramp_and_cross_modal,
        test_fl2va_vision_prefix_right_alignment,
        test_artic9_modes_and_1hop_seal,
        test_locate_clause_token_span_and_node_contracts,
        test_head_map_refused_where_it_does_not_fit,
        test_clause_volume_q1_late_half_qtxt_seal,
        test_clause_volume_resolves_from_span_masks_drop_row0_and_empty_prompt,
    ]
    for fn in tests:
        fn()
        print(f"  PASS  {fn.__name__}")
    print(f"All {len(tests)} CPU LSE surgery tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

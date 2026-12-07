"""CPU unit & contract tests for 2026-12-06 steering upgrades:
  1. Row-0 attention-sink exclusion on sectionless prompts (`h3_spans` + `MiniMaxH3Steer`).
  2. Phrase-level targeting (`target_phrases`, `exclude_phrases`) + full-prose `h_bar_mask` centering.
  3. Contrastive PCA `erasure.vr` (`contrastive_alpha > 0.0`) shared-noise suppression & exact orthonormality.
  4. Regime-B smooth half-wave anti-target gating (`erasure_regime == 'b'`) on single & stacked sliders.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "bench"))
from _lib import bootstrap

bootstrap(cpu=True)
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

import control_vector_nodes as cv_nodes
import control_vectors as cv
import h3_spans


def test_row0_exclusion_sectionless() -> list[str]:
    errs: list[str] = []
    tok = h3_spans._get_cpu_tokenizer()
    hf = h3_spans.unwrap_hf_tokenizer(tok)
    prompt = "A brass clockmaker inspecting a warm golden pocket watch at a weathered oak bench."
    L = len(hf.encode(prompt, add_special_tokens=False))
    sm = h3_spans.span_masks_from_prompt(prompt, L, tokenizer=tok)

    for mode in ("scene_only", "look_only", "description_only"):
        m = h3_spans.inference_mask(sm, mode)
        if bool(m[0].item()):
            errs.append(f"sectionless inference_mask({mode!r}) steered row 0")
        if int(m.sum().item()) != L - 1:
            errs.append(f"sectionless inference_mask({mode!r}) expected {L - 1} rows, got {int(m.sum().item())}")

    # non_vision and all_rows stay backward-compatible (row 0 True)
    if not bool(h3_spans.inference_mask(sm, "non_vision")[0].item()):
        errs.append("non_vision unexpectedly cleared row 0")
    if not bool(h3_spans.inference_mask(sm, "all_rows")[0].item()):
        errs.append("all_rows unexpectedly cleared row 0")

    # Core MiniMaxH3ImageConditioning fallback (no span_masks, is_h3_image=True, no vision tokens)
    tags = torch.ones((1, L), dtype=torch.long)
    sp = cv_nodes._AppliedVectorSpec(
        vector_name="test",
        vector=torch.ones((cv.POST_REFINER_DIM,), dtype=torch.float32),
        strength=1.0,
        mode="add_norm_matched_erasure",
        mask="scene_only",
        start_percent=0.0,
        end_percent=1.0,
        metadata={},
        advisories=(),
    )
    m_img = cv_nodes._resolve_custom_inference_mask(
        sp,
        tags_raw=None,
        tags_2d=tags,
        payload={},
        L=L,
        device=torch.device("cpu"),
        is_h3_image=True,
    )
    if m_img is None or bool(m_img[0].item()) or int(m_img.sum().item()) != L - 1:
        errs.append(f"is_h3_image fallback did not exclude row 0: {m_img}")

    # Prefixed sectionless prompt (<Picture 1>: + 2 vision tokens ahead of prompt):
    # first prompt token after prefix MUST NOT be wrongly dropped as row 0!
    prefix_len = 5
    pref_tags = torch.tensor([1, 1, 0, 0, 1] + [1] * L, dtype=torch.long)
    sm_pref = h3_spans.span_masks_from_prompt(prompt, prefix_len + L, tags=pref_tags, tokenizer=tok)
    if sm_pref is None:
        errs.append("prefixed sectionless span_masks_from_prompt returned None")
    else:
        m_pref = h3_spans.inference_mask(sm_pref, "scene_only")
        if bool(m_pref[:prefix_len].any()):
            errs.append("prefixed sectionless scene_only leaked into prefix rows")
        if not bool(m_pref[prefix_len].item()) or int(m_pref[prefix_len:].sum().item()) != L:
            errs.append(
                f"prefixed sectionless scene_only wrongly dropped first prompt token after prefix: "
                f"first={bool(m_pref[prefix_len].item())}, sum={int(m_pref[prefix_len:].sum().item())}/{L}"
            )
    return errs


def test_phrase_targeting_and_hbar_centering() -> list[str]:
    errs: list[str] = []
    tok = h3_spans._get_cpu_tokenizer()
    hf = h3_spans.unwrap_hf_tokenizer(tok)
    prompt = (
        "integrated_multimodal_description: [Shot 1] Live-action, cinematic. "
        "A woman in a crimson velvet coat stands beside a bright sunlit brass lantern on a wooden pier.\n\n"
        "overall_soundscape: Gentle harbour waves lap against pilings.\n\n"
        "non_diegetic_music: N/A"
    )
    L = len(hf.encode(prompt, add_special_tokens=False))
    sm = h3_spans.span_masks_from_prompt(prompt, L, tokenizer=tok)
    tags = torch.ones((1, L), dtype=torch.long)

    # target_phrases narrows mask while preserving full-prose h_bar_mask
    sp_tgt = cv_nodes._AppliedVectorSpec(
        vector_name="test_phrase",
        vector=torch.ones((cv.POST_REFINER_DIM,), dtype=torch.float32),
        strength=1.0,
        mode="add_norm_matched_erasure",
        mask="scene_only",
        start_percent=0.0,
        end_percent=1.0,
        metadata={},
        advisories=(),
        target_phrases="bright sunlit brass lantern",
    )
    steered_m, hbar_m = cv_nodes._resolve_inference_and_hbar_masks(
        sp_tgt,
        tags_raw=None,
        tags_2d=tags,
        payload={"h3_span_masks": sm},
        L=L,
        device=torch.device("cpu"),
    )
    full_scene = h3_spans.inference_mask(sm, "scene_only")
    if steered_m is None or hbar_m is None:
        return ["target_phrases returned None masks"]
    if not torch.equal(hbar_m, full_scene):
        errs.append("h_bar_mask did not preserve full scene_only prose mask")
    if not (2 <= int(steered_m.sum().item()) <= 8):
        errs.append(f"target_phrases matched unexpected token count: {int(steered_m.sum().item())}")

    # exclude_phrases removes only the protected substring from scene_only
    sp_exc = cv_nodes._AppliedVectorSpec(
        vector_name="test_exc",
        vector=torch.ones((cv.POST_REFINER_DIM,), dtype=torch.float32),
        strength=1.0,
        mode="add_norm_matched_erasure",
        mask="scene_only",
        start_percent=0.0,
        end_percent=1.0,
        metadata={},
        advisories=(),
        exclude_phrases="crimson velvet coat",
    )
    steered_x, hbar_x = cv_nodes._resolve_inference_and_hbar_masks(
        sp_exc,
        tags_raw=None,
        tags_2d=tags,
        payload={"h3_span_masks": sm},
        L=L,
        device=torch.device("cpu"),
    )
    if steered_x is None or hbar_x is None:
        return errs + ["exclude_phrases returned None masks"]
    diff_cnt = int(full_scene.sum().item()) - int(steered_x.sum().item())
    if not (2 <= diff_cnt <= 6):
        errs.append(f"exclude_phrases removed unexpected token count: {diff_cnt}")

    # Even a 1-token phrase mask still runs Pole-A erasure when h_bar_mask has >= 2 rows!
    gen = torch.Generator().manual_seed(11)
    D = cv.POST_REFINER_DIM
    ctx = torch.randn((1, L, D), generator=gen) * 10.0
    vr = torch.nn.functional.normalize(torch.randn((4, D), generator=gen), dim=-1)
    vr, _ = torch.linalg.qr(vr.T, mode="reduced")
    vr = vr.T.contiguous()
    diag = torch.tensor([0.9, 0.8, 0.7, 0.6], dtype=torch.float32)
    mu_d = torch.nn.functional.normalize(torch.randn((D,), generator=gen), dim=-1) * 50.0
    one_row_mask = torch.zeros(L, dtype=torch.bool)
    first_scene_idx = int(full_scene.nonzero(as_tuple=False).flatten()[0].item())
    one_row_mask[first_scene_idx] = True

    out_with_hbar = cv.apply_post_refiner(
        ctx,
        tags,
        [(mu_d, 1.0, "add_norm_matched_erasure")],
        mask=one_row_mask,
        erasure_specs=[(vr, diag, mu_d, (), None)],
        h_bar_mask=full_scene,
    )
    out_1d_only = cv.apply_post_refiner(
        ctx,
        tags,
        [(mu_d, 1.0, "add_norm_matched")],
        mask=one_row_mask,
    )
    if torch.allclose(out_with_hbar[0, first_scene_idx], out_1d_only[0, first_scene_idx], atol=1e-3):
        errs.append("1-token phrase erasure with full-prose h_bar_mask fell back to 1D instead of erasing against h_bar")
    # Untargeted rows must be bit-equal
    untargeted = ~one_row_mask
    if not torch.equal(out_with_hbar[0, untargeted], ctx[0, untargeted]):
        errs.append("phrase-targeted apply_post_refiner mutated untargeted rows")
    return errs


def test_contrastive_pca_vr() -> list[str]:
    errs: list[str] = []
    gen = torch.Generator().manual_seed(7)
    D = 256
    # Build orthonormal basis: u_shared (present in BOTH A and B with huge variance),
    # u_pole_a (present ONLY in A), u_pole_b (present ONLY in B).
    q, _ = torch.linalg.qr(torch.randn((D, 6), generator=gen), mode="reduced")
    u_shared = q[:, 0:2]  # 2D shared noise
    u_pole_a = q[:, 2:4]  # 2D Pole-A-only subspace
    u_pole_b = q[:, 4:6]  # 2D Pole-B-only subspace

    n_pairs = 10
    a_spans, b_spans = [], []
    for _ in range(n_pairs):
        t = 12
        shared_coeff = torch.randn((t, 2), generator=gen) * 15.0  # huge shared noise!
        a_only = torch.randn((t, 2), generator=gen) * 6.0
        b_only = torch.randn((t, 2), generator=gen) * 8.0
        a_p = shared_coeff @ u_shared.T + a_only @ u_pole_a.T + torch.randn((t, D), generator=gen) * 0.1
        b_p = shared_coeff @ u_shared.T + b_only @ u_pole_b.T + 5.0 * u_pole_b[:, 0] + torch.randn((t, D), generator=gen) * 0.1
        a_spans.append(a_p)
        b_spans.append(b_p)

    # Classic SVD (alpha=0): top-2 PCs of A_c are dominated by u_shared!
    res0 = cv.build_pole_a_erasure(a_spans, b_spans, max_rank=2, contrastive_alpha=0.0)
    # Contrastive PCA (alpha=1.0): u_shared cancels, top-2 PCs isolate u_pole_a!
    res1 = cv.build_pole_a_erasure(a_spans, b_spans, max_rank=2, contrastive_alpha=1.0)
    if res0 is None or res1 is None:
        return ["build_pole_a_erasure returned None"]
    _mu0, vr0, _d0 = res0
    _mu1, vr1, _d1 = res1

    # Check exact orthonormality of vr1
    gram_err = float((vr1 @ vr1.T - torch.eye(vr1.shape[0])).abs().max().item())
    if gram_err > 1e-5:
        errs.append(f"contrastive vr is not orthonormal: max |V V^T - I| = {gram_err:.2e}")

    # Measure subspace capture of u_shared vs u_pole_a
    shared_cap_0 = float(((vr0 @ u_shared) ** 2).sum().item() / 2.0)
    pole_a_cap_0 = float(((vr0 @ u_pole_a) ** 2).sum().item() / 2.0)
    shared_cap_1 = float(((vr1 @ u_shared) ** 2).sum().item() / 2.0)
    pole_a_cap_1 = float(((vr1 @ u_pole_a) ** 2).sum().item() / 2.0)
    if not (shared_cap_0 > 0.90 and pole_a_cap_0 < 0.10):
        errs.append(f"synthetic setup failed for alpha=0: shared={shared_cap_0:.3f}, pole_a={pole_a_cap_0:.3f}")
    if not (pole_a_cap_1 > 0.85 and shared_cap_1 < 0.15):
        errs.append(f"contrastive_alpha=1.0 failed to isolate Pole-A subspace: shared={shared_cap_1:.3f}, pole_a={pole_a_cap_1:.3f}")
    return errs


def test_regime_b_halfwave_gating() -> list[str]:
    errs: list[str] = []
    gen = torch.Generator().manual_seed(23)
    D = cv.POST_REFINER_DIM
    q, _ = torch.linalg.qr(torch.randn((D, 3), generator=gen), mode="reduced")
    u_tgt = q[:, 0]
    u_orth = q[:, 1]
    # Construct 4 tokens: row 0 strongly anti-target (-u_tgt + u_orth), row 1 strongly pro-target (+u_tgt + u_orth),
    # rows 2-3 neutral around mean.
    base = torch.zeros((4, D), dtype=torch.float64)
    base[0] = -40.0 * u_tgt + 30.0 * u_orth
    base[1] = +40.0 * u_tgt + 30.0 * u_orth
    base[2] = -30.0 * u_orth
    base[3] = -30.0 * u_orth
    vr = torch.stack([u_tgt, u_orth], dim=0).to(dtype=torch.float32)
    diag = torch.tensor([1.0, 1.0], dtype=torch.float32)
    mu_d = (50.0 * u_tgt).to(dtype=torch.float32)

    from steering import runtime as st_runtime

    sh_a = st_runtime._erasure_row_shift64(base, mu_d, 1.0, (vr, diag, mu_d, (), None, "a"))
    sh_b = st_runtime._erasure_row_shift64(base, mu_d, 1.0, (vr, diag, mu_d, (), None, "b"))

    # Under Regime A, pro-target row 1 gets erased along u_orth (non-zero projection along u_orth)
    u_orth64 = u_orth.to(dtype=torch.float64)
    orth_err_a_row1 = abs(float(torch.dot(sh_a[1], u_orth64).item()))
    orth_err_b_row1 = abs(float(torch.dot(sh_b[1], u_orth64).item()))
    orth_err_b_row0 = abs(float(torch.dot(sh_b[0], u_orth64).item()))
    if orth_err_a_row1 < 5.0:
        errs.append(f"expected Regime A to erase pro-target row 1 along u_orth, got {orth_err_a_row1:.3f}")
    if orth_err_b_row1 > 1e-6:
        errs.append(f"Regime B leaked erasure onto already-clean pro-target row 1: {orth_err_b_row1:.4f}")
    if orth_err_b_row0 < 5.0:
        errs.append(f"Regime B failed to erase opposing anti-target row 0: {orth_err_b_row0:.4f}")
    return errs


def test_batched_causal_encode_parity() -> list[str]:
    """Verify batched text-only Qwen3-VL encoding matches B=1 bit-for-bit under causal attention."""
    errs: list[str] = []
    tok = h3_spans._get_cpu_tokenizer()
    hf = h3_spans.unwrap_hf_tokenizer(tok)
    pad_id = 151643
    D = 64

    class _CausalMockClip:
        def __init__(self) -> None:
            self.tokenizer = tok
            self.cond_stage_model = SimpleNamespace(
                qwen3vl_32b=SimpleNamespace(special_tokens={"pad": pad_id})
            )
            self.calls = 0

        def tokenize(self, text: str):
            ids = hf.encode(text, add_special_tokens=False)
            return {"qwen3vl_32b": [[(int(i), 1.0) for i in ids]]}

        def encode_from_tokens_scheduled(self, tokens):
            self.calls += 1
            batches = tokens["qwen3vl_32b"]
            outs = []
            max_l = max(len(b) for b in batches)
            for b in batches:
                # Strictly causal running sum of token-id features (mimics causal self-attention)
                seq = torch.zeros((max_l, D), dtype=torch.float32)
                acc = torch.zeros((D,), dtype=torch.float32)
                for pos, (tid, _w) in enumerate(b):
                    gen_t = torch.Generator().manual_seed(int(tid) * 31 + pos + 1)
                    vec = torch.randn((D,), generator=gen_t)
                    acc = acc * 0.75 + vec
                    seq[pos] = acc
                outs.append(seq.unsqueeze(0))
            cond = torch.cat(outs, dim=1)  # [1, B * max_L, D], exact SDClipModel contract
            tags = torch.ones((max_l,), dtype=torch.long)
            return [[cond, {"minimax_token_tags": tags}]]

    mock_clip = _CausalMockClip()
    ps = cv.PairSet(
        path=Path("<test_batch>"),
        sha256="0" * 64,
        name="batch_test",
        quality="test",
        mode="t2va",
        frame="scene",
        a_side="daylight",
        b_side="moonlight",
        pairs=(
            cv.PairItem(
                index=0,
                a="integrated_multimodal_description: [Shot 1] A harbor pier under bright warm midday sun.\n\noverall_soundscape: Gentle gulls.\n\nnon_diegetic_music: N/A",
                b="integrated_multimodal_description: [Shot 1] A harbor pier under cold silver midnight moonlight with dark water.\n\noverall_soundscape: Gentle gulls.\n\nnon_diegetic_music: N/A",
                weight=1.0,
                a_span="bright warm midday sun",
                b_span="cold silver midnight moonlight with dark water",
            ),
            cv.PairItem(
                index=1,
                a="integrated_multimodal_description: [Shot 1] A brick bakery lane in clear noon light.\n\noverall_soundscape: Quiet street.\n\nnon_diegetic_music: N/A",
                b="integrated_multimodal_description: [Shot 1] A brick bakery lane in pale indigo moonlight.\n\noverall_soundscape: Quiet street.\n\nnon_diegetic_music: N/A",
                weight=1.0,
                a_span="clear noon light",
                b_span="pale indigo moonlight",
            ),
        ),
        holds=(
            cv.HoldItem(
                index=0,
                group="crowd",
                a="integrated_multimodal_description: [Shot 1] Empty quiet cobblestone plaza.\n\noverall_soundscape: Silence.\n\nnon_diegetic_music: N/A",
                b="integrated_multimodal_description: [Shot 1] Packed bustling cobblestone plaza with crowds.\n\noverall_soundscape: Chatter.\n\nnon_diegetic_music: N/A",
                weight=1.0,
                a_span="Empty quiet",
                b_span="Packed bustling",
            ),
        ),
        exclude_shots=(),
    )

    ep, eh, _cens = cv_nodes.encode_pair_set(mock_clip, ps, with_holds=True)
    if mock_clip.calls != 1:
        errs.append(f"expected 1 batched encode call for 2 pairs + 1 hold (6 prompts), got {mock_clip.calls}")
    if len(ep) != 2 or len(eh) != 1:
        errs.append(f"unexpected encoded counts: pairs={len(ep)} holds={len(eh)}")
    # Compare every single pair and hold against B=1 single-prompt encoding
    for idx, p_it in enumerate(ps.pairs):
        ref_a, _, ref_ids_a, _ = cv_nodes.encode_prompt_for_vector(mock_clip, p_it.a)
        ref_b, _, ref_ids_b, _ = cv_nodes.encode_prompt_for_vector(mock_clip, p_it.b)
        if not torch.equal(ep[idx]["enc_a"], ref_a):
            errs.append(f"pair {idx} enc_a diverged from B=1")
        if not torch.equal(ep[idx]["enc_b"], ref_b):
            errs.append(f"pair {idx} enc_b diverged from B=1")
        if ep[idx]["ids_a"] != ref_ids_a or ep[idx]["ids_b"] != ref_ids_b:
            errs.append(f"pair {idx} token_ids diverged from B=1")
    h_ref_a, _, _, _ = cv_nodes.encode_prompt_for_vector(mock_clip, ps.holds[0].a)
    h_ref_b, _, _, _ = cv_nodes.encode_prompt_for_vector(mock_clip, ps.holds[0].b)
    if not torch.equal(eh[0]["enc_a"], h_ref_a) or not torch.equal(eh[0]["enc_b"], h_ref_b):
        errs.append("hold 0 diverged from B=1")

    # Verify chunking when max_batch_tokens forces multiple batches
    mock_clip.calls = 0
    texts6 = [ps.pairs[0].a, ps.pairs[0].b, ps.pairs[1].a, ps.pairs[1].b, ps.holds[0].a, ps.holds[0].b]
    chunked = cv_nodes.encode_prompts_batch_for_vector(mock_clip, texts6, max_batch_size=2)
    if mock_clip.calls != 3:
        errs.append(f"expected 3 chunked calls for 6 prompts with max_batch_size=2, got {mock_clip.calls}")
    if not torch.equal(chunked[0][0], ep[0]["enc_a"]) or not torch.equal(chunked[5][0], eh[0]["enc_b"]):
        errs.append("chunked batch outputs did not preserve original ordering / values")
    return errs


def test_refiner_auto_batch_runner() -> list[str]:
    errs: list[str] = []
    batch_calls = 0

    def _single(x: torch.Tensor) -> torch.Tensor:
        return x * 2.0

    def _batch(xs):
        nonlocal batch_calls
        batch_calls += 1
        return [x * 2.0 for x in xs]

    setattr(_single, "run_batch", _batch)
    xs = [torch.ones((5, 8)), torch.full((7, 8), 3.0)]
    out = cv_nodes.run_refiner_batch(_single, xs)
    if batch_calls != 1 or len(out) != 2 or not torch.equal(out[1], xs[1] * 2.0):
        errs.append(f"run_refiner_batch did not delegate cleanly to .run_batch: calls={batch_calls}")

    # Plain lambda fallback (e.g. unit-test monkeypatches)
    plain_out = cv_nodes.run_refiner_batch(lambda x: x + 1.0, xs)
    if len(plain_out) != 2 or not torch.equal(plain_out[0], xs[0] + 1.0):
        errs.append("run_refiner_batch plain-callable fallback failed")
    return errs


def test_build_hygiene_gates_and_l49_cache() -> list[str]:
    """Verify hold-conflict alarm, bank orthogonality alarm, bus de-scaffolding, and L49 cache round-trip."""
    import tempfile
    from control_vector import build_cmd

    errs: list[str] = []
    gen = torch.Generator().manual_seed(20261206)
    D = 64
    q_mat, _ = torch.linalg.qr(torch.randn((D, 8), generator=gen, dtype=torch.float64))
    u0, u1 = q_mat[:, 0], q_mat[:, 1]

    # 1. Hold-conflict alarm fires when norm loss > 5% OR J-Lens positive_words overlap target
    raw_v = (10.0 * u0 + 5.0 * u1).to(torch.float32)
    fin_bad = (10.0 * u0).to(torch.float32)  # ~10.6% norm loss
    fin_ok = (9.9 * u0 + 4.95 * u1).to(torch.float32)  # 1.0% norm loss
    hc_bad = cv.check_hold_conflict(raw_v, fin_bad, b_side="thermal magenta")
    hc_ok = cv.check_hold_conflict(raw_v, fin_ok, b_side="thermal magenta")
    if not hc_bad["flagged"] or hc_bad["norm_loss_pct"] < 8.0:
        errs.append(f"check_hold_conflict missed >5% norm loss: {hc_bad}")
    if hc_ok["flagged"]:
        errs.append(f"check_hold_conflict false-positive on 1% loss: {hc_ok}")
    # Verify real J-Lens dict format `positive_words: [{'word': ..., 'gain': ...}]` triggers overlap even at 1% norm loss!
    mock_jlens = SimpleNamespace(
        bundle_available=lambda: True,
        decode_vector=lambda _v, space="post_refiner", family="fl2va", top_k=10: {
            "positive_words": [
                {"word": "thermal", "gain": 0.91},
                {"word": "magenta", "gain": 0.84},
                {"word": "glow", "gain": 0.62},
            ]
        },
    )
    hc_jl = cv.check_hold_conflict(raw_v, fin_ok, b_side="thermal magenta infrared", j_lens_mod=mock_jlens)
    if not hc_jl["flagged"] or "thermal" not in hc_jl["overlap_words"] or "magenta" not in hc_jl["overlap_words"]:
        errs.append(f"check_hold_conflict failed to parse J-Lens positive_words dicts: {hc_jl}")
    if "thermal" not in hc_jl["removed_top_words"]:
        errs.append(f"check_hold_conflict missing removed_top_words: {hc_jl}")

    # 2. Bank orthogonality alarm fires at |cos| > 0.55 and skips intentional _neutral sibling
    bank_vecs = {
        "peer_near": (0.8 * u0 + 0.6 * u1),
        "peer_orth": q_mat[:, 2],
        "my_stem_neutral": u0,
    }
    bo = cv.check_bank_orthogonality(u0.to(torch.float32), stem="my_stem", bank_vectors=bank_vecs)
    if not bo["flagged"] or bo["nearest"][0]["stem"] != "peer_near":
        errs.append(f"check_bank_orthogonality failed to flag peer_near / skip _neutral: {bo}")

    # 3. Cross-bus LookPC de-scaffolding WITH non-orthogonal hold_basis preserves BOTH LookPC=0 AND holds=0!
    look_basis = q_mat[:, :4].T.to(torch.float32).contiguous()
    # Build hold_basis H non-orthogonal to BOTH look_basis and aud_vr
    h_vec = torch.nn.functional.normalize(0.5 * q_mat[:, 0] + 0.5 * q_mat[:, 4] + 0.7 * q_mat[:, 6], dim=-1)
    hold_basis = h_vec.unsqueeze(0).to(torch.float32).contiguous()
    aud_vr = torch.stack([0.6 * q_mat[:, 0] + 0.8 * q_mat[:, 4], q_mat[:, 5]], dim=0).to(torch.float32)
    aud_diag = torch.tensor([0.9, 0.7], dtype=torch.float32)
    res_look = cv.descaffold_bus_erasure(aud_vr, aud_diag, bus="look", look_basis=look_basis, hold_basis=hold_basis)
    res_aud = cv.descaffold_bus_erasure(aud_vr, aud_diag, bus="audio", look_basis=look_basis, hold_basis=hold_basis)
    if res_look is not None:
        errs.append("descaffold_bus_erasure should return None for bus='look'")
    if res_aud is None or res_aud[2] < 0.15 or res_aud[3] > 1e-6:
        errs.append(f"descaffold_bus_erasure failed on audio bus: {res_aud}")
    else:
        vr1 = res_aud[0].double()
        gerr = float((vr1 @ vr1.T - torch.eye(vr1.shape[0], dtype=torch.float64)).abs().max().item())
        herr = float((hold_basis.double() @ vr1.T).abs().max().item())
        if gerr > 1e-5:
            errs.append(f"descaffold_bus_erasure broke V_r orthonormality: gram_err={gerr:.2e}")
        if herr > 1e-5:
            errs.append(f"descaffold_bus_erasure broke V_r ⊥ holds.post_refiner: hold_err={herr:.2e}")

    # 4. L49 cache round-trip preserves enc_a/enc_b and _h3_token_ids
    ps = cv.PairSet(
        path=Path("<cache_test>"),
        sha256="a" * 64,
        name="cache_test",
        quality="q",
        mode="t2va",
        frame="scene",
        a_side="a",
        b_side="b",
        pairs=(cv.PairItem(index=0, a="a text", b="b text", weight=1.5, a_span="a", b_span="b"),),
        holds=(),
        exclude_shots=(),
    )
    sp_a = {"scene": torch.ones(4, dtype=torch.bool), "vision": torch.zeros(4, dtype=torch.bool)}
    setattr(sp_a["scene"], "_h3_token_ids", (10, 11, 12, 13))
    sp_b = {"scene": torch.ones(5, dtype=torch.bool), "vision": torch.zeros(5, dtype=torch.bool)}
    setattr(sp_b["scene"], "_h3_token_ids", (10, 21, 22, 23, 13))
    cp = [
        {
            "idx": 0,
            "item": ps.pairs[0],
            "enc_a": torch.randn((4, 16), generator=gen, dtype=torch.bfloat16),
            "enc_b": torch.randn((5, 16), generator=gen, dtype=torch.bfloat16),
            "tags_a": torch.ones(4, dtype=torch.long),
            "tags_b": torch.ones(5, dtype=torch.long),
            "ids_a": [10, 11, 12, 13],
            "ids_b": [10, 21, 22, 23, 13],
            "spans_a": sp_a,
            "spans_b": sp_b,
            "first_diff": 1,
            "end_a": 3,
            "end_b": 4,
        }
    ]
    with tempfile.TemporaryDirectory() as td:
        cpath = Path(td) / "test.pt"
        build_cmd._save_l49_cache(cpath, cp, [], [{"median_row_norm_ex_row0": 1.0}])
        loaded = build_cmd._load_l49_cache(cpath, ps, no_holds=False)
        if loaded is None:
            errs.append("L49 cache load returned None")
        else:
            lp, lh, lc, lw = loaded
            if (
                not torch.equal(lp[0]["enc_a"], cp[0]["enc_a"])
                or getattr(lp[0]["spans_a"]["scene"], "_h3_token_ids", None) != (10, 11, 12, 13)
                or lw != [1.5]
            ):
                errs.append("L49 cache round-trip mismatched tensors, token_ids, or weights")
    return errs


def test_stage5_steer_and_clause_volume_composition() -> list[str]:
    """Verify Steer(video_only & block_band) + ClauseVolume compose identically in BOTH wiring orders."""
    from steering import hooks as st_hooks
    from steering import lse_surgery as st_lse

    errs: list[str] = []
    gen = torch.Generator().manual_seed(202612061)
    B, H, HD = 1, 2, 16
    D = H * HD
    l_txt, l_aud, l_vid = 6, 4, 8
    S = l_txt + l_aud + l_vid
    tx_seg = (0, l_txt)
    au_seg = (l_txt, l_txt + l_aud)
    vi_seg = (l_txt + l_aud, S)
    layout = SimpleNamespace(
        seq_len=S,
        segments=[(0, l_txt, "text"), (l_txt, l_txt + l_aud, "audio"), (l_txt + l_aud, S, "video")],
        video_thw=(2, 2, 2),
    )
    clause_rel = [2, 3]  # keys 2, 3 inside text segment

    class _MiniBlock:
        def __init__(self) -> None:
            self.norm1 = torch.nn.Identity()
            self.norm2 = torch.nn.Identity()
            self.mlp = torch.nn.Identity()
            w = torch.randn((3 * D, D), generator=gen, dtype=torch.float32) * 0.25
            self.attn = SimpleNamespace(
                heads=H,
                head_dim=HD,
                qkv_proj=lambda x, _w=w: x @ _w.T,
                q_norm=torch.nn.Identity(),
                k_norm=torch.nn.Identity(),
                out_proj=torch.nn.Identity(),
            )
            self.adaln_proj = lambda t: (
                torch.zeros((3, D)),
                torch.zeros((3, D)),
                torch.zeros((3, D)),
                torch.zeros((3, D)),
                torch.zeros((3, D)),
                torch.zeros((3, D)),
            )

    dm = SimpleNamespace(blocks=[_MiniBlock(), _MiniBlock()])
    q_base = torch.randn((B, H, S, HD), generator=gen, dtype=torch.float32)
    k_base = torch.randn((B, H, S, HD), generator=gen, dtype=torch.float32)
    v_base = torch.randn((B, H, S, HD), generator=gen, dtype=torch.float32)
    main_txt = torch.randn((1, l_txt, D), generator=gen, dtype=torch.float32)
    shadow_txt = torch.randn((1, l_txt, D), generator=gen, dtype=torch.float32)
    x_full = torch.randn((S, D), generator=gen, dtype=torch.float32)
    t_emb = torch.zeros((3, D), dtype=torch.float32)
    mod_segs = [(0, l_txt, 1), (l_txt, l_txt + l_aud, 2), (l_txt + l_aud, S, 0)]

    def _run_combo(order: str, *, mode_kind: str) -> torch.Tensor:
        # order: "steer_outer" (ClauseVolume inner, Steer outer) or "cv_outer" (Steer inner, ClauseVolume outer)
        ws = st_hooks.H3SteerStepWorkspace()
        swap_b = frozenset({0}) if mode_kind == "block_band" else frozenset()
        aud_b = frozenset({0}) if mode_kind == "video_only" else frozenset()
        rt = st_hooks.H3SteerRuntime(
            dm=dm,
            workspace=ws,
            mode=1,
            main_ctx=main_txt,
            shadow_a_init=shadow_txt,
            shadow_b_init=None,
            swap_blocks=swap_b,
            aud_split_blocks=aud_b,
            dual_shadow=False,
            fork_b_at_block=None,
            aud_uses_shadow_b=False,
        )
        rt.prepare_block(0, {"layout": layout, "img": x_full, "mod_segments": mod_segs, "t_emb": t_emb, "rope_freqs": None})

        class _DummyModel:
            def __init__(self) -> None:
                self.wrappers: list[Any] = []

            def clone(self):
                m = _DummyModel()
                m.wrappers = list(self.wrappers)
                return m

            def add_wrapper_with_key(self, _slot, _key, fn):
                self.wrappers.append(fn)

        def _base_exec(_x, _t, _ctx, to, **_kw):
            ov = to["optimized_attention_override"]
            call_to = dict(to)
            call_to["block_index"] = 0
            call_to["minimax_h3_layout"] = layout
            return ov(
                lambda q, k, v, h, **kwa: st_lse.lse_attention_bhnd(q, k, v, backend="exact")[0],
                q_base.clone(),
                k_base.clone(),
                v_base.clone(),
                H,
                skip_reshape=True,
                skip_output_reshape=True,
                transformer_options=call_to,
            )

        def _steer_wrap(executor, x, t, ctx, to, **kw):
            to2 = dict(to or {})
            to2["_h3_steer_runtime"] = rt
            to2["optimized_attention_override"] = st_hooks.make_steer_attention_override(
                to2.get("optimized_attention_override")
            )
            return executor(x, t, ctx, to2, **kw)

        m = _DummyModel()
        vid_g, aud_g = (0.0, 0.0) if mode_kind == "video_only" else (4.0, 0.25)
        if order == "steer_outer":
            m = st_lse.attach_clause_volume_knob(
                m, clause_indices=clause_rel, vid_gain=vid_g, aud_gain=aud_g, backend="exact"
            )
            m.wrappers.append(_steer_wrap)
        else:
            m.wrappers.append(_steer_wrap)
            m = st_lse.attach_clause_volume_knob(
                m, clause_indices=clause_rel, vid_gain=vid_g, aud_gain=aud_g, backend="exact"
            )

        # ComfyUI runs later-added wrappers outermost (wrappers[-1] wraps wrappers[-2] wraps _base_exec)
        fn = _base_exec
        for w in m.wrappers:
            prev = fn
            fn = lambda x, t, c, to, _w=w, _p=prev, **kw: _w(_p, x, t, c, to, **kw)
        return fn(None, None, main_txt, {})

    for mk in ("video_only", "block_band"):
        out_so = _run_combo("steer_outer", mode_kind=mk)
        out_co = _run_combo("cv_outer", mode_kind=mk)
        diff = float((out_so - out_co).abs().max().item())
        if diff > 1e-5:
            errs.append(f"Steer({mk}) + ClauseVolume order mismatch: max_diff={diff:.2e}")

        # Verify against independent ground-truth exact attention:
        # Compute shadow k_a, v_a directly
        qkv_s = dm.blocks[0].attn.qkv_proj(shadow_txt[0]).split(D, dim=-1)
        k_s = qkv_s[1].view(l_txt, H, HD).transpose(0, 1).unsqueeze(0)
        v_s = qkv_s[2].view(l_txt, H, HD).transpose(0, 1).unsqueeze(0)
        if mk == "video_only":
            # Video reads main K/V with vid_gain=0.0 on clause_rel; Audio reads shadow K/V with aud_gain=0.0 on clause_rel!
            ref_vid = st_lse.apply_subset_gain_bhnd(q_base[:, :, vi_seg[0]:vi_seg[1], :], k_base, v_base, clause_rel, float("-inf"), backend="exact")
            k_sh = k_base.clone(); k_sh[:, :, :l_txt, :] = k_s
            v_sh = v_base.clone(); v_sh[:, :, :l_txt, :] = v_s
            ref_aud = st_lse.apply_subset_gain_bhnd(q_base[:, :, au_seg[0]:au_seg[1], :], k_sh, v_sh, clause_rel, float("-inf"), backend="exact")
            ev = float((out_so[:, :, vi_seg[0]:vi_seg[1], :] - ref_vid).abs().max().item())
            ea = float((out_so[:, :, au_seg[0]:au_seg[1], :] - ref_aud).abs().max().item())
            if ev > 1e-5 or ea > 1e-5:
                errs.append(f"Steer(video_only) + ClauseVolume(0x) diverged from exact ref: vid={ev:.2e}, aud={ea:.2e}")
        else:
            # Block 0 swapped K/V to shadow for BOTH vid (gain=4.0) and aud (gain=0.25)
            k_sh = k_base.clone(); k_sh[:, :, :l_txt, :] = k_s
            v_sh = v_base.clone(); v_sh[:, :, :l_txt, :] = v_s
            ref_vid = st_lse.apply_subset_gain_bhnd(q_base[:, :, vi_seg[0]:vi_seg[1], :], k_sh, v_sh, clause_rel, math.log(4.0), backend="exact")
            ref_aud = st_lse.apply_subset_gain_bhnd(q_base[:, :, au_seg[0]:au_seg[1], :], k_sh, v_sh, clause_rel, math.log(0.25), backend="exact")
            ev = float((out_so[:, :, vi_seg[0]:vi_seg[1], :] - ref_vid).abs().max().item())
            ea = float((out_so[:, :, au_seg[0]:au_seg[1], :] - ref_aud).abs().max().item())
            if ev > 1e-5 or ea > 1e-5:
                errs.append(f"Steer(block_band) + ClauseVolume(4x/0.25x) diverged from exact ref: vid={ev:.2e}, aud={ea:.2e}")

    # Also verify sparse ArticulationRouter (boost_articulation) + Steer(block_band) composition in BOTH orders
    def _run_artic_combo(order: str) -> torch.Tensor:
        rt = st_hooks.H3SteerRuntime(
            dm=dm,
            workspace=st_hooks.H3SteerStepWorkspace(),
            mode=1,
            main_ctx=main_txt,
            shadow_a_init=shadow_txt,
            shadow_b_init=None,
            swap_blocks=frozenset({0}),
            aud_split_blocks=frozenset(),
            dual_shadow=False,
            fork_b_at_block=None,
            aud_uses_shadow_b=False,
        )
        rt.prepare_block(
            0,
            {
                "layout": layout,
                "img": x_full,
                "mod_segments": mod_segs,
                "t_emb": t_emb,
                "rope_freqs": None,
            },
        )

        class _DummyModelA:
            def __init__(self) -> None:
                self.wrappers: list[Any] = []
                self.model = SimpleNamespace(diffusion_model=dm)

            def clone(self):
                m = _DummyModelA()
                m.wrappers = list(self.wrappers)
                return m

            def add_wrapper_with_key(self, _slot, _key, fn):
                self.wrappers.append(fn)

        def _base_exec_a(_x, _t, _ctx, to, **_kw):
            ov = to["optimized_attention_override"]
            call_to = dict(to)
            call_to["block_index"] = 0
            call_to["minimax_h3_layout"] = layout
            return ov(
                lambda q, k, v, h, **kwa: st_lse.lse_attention_bhnd(q, k, v, backend="exact")[0],
                q_base.clone(),
                k_base.clone(),
                v_base.clone(),
                H,
                skip_reshape=True,
                skip_output_reshape=True,
                transformer_options=call_to,
            )

        def _steer_wrap_a(executor, x, t, ctx, to, **kw):
            to2 = dict(to or {})
            to2["_h3_steer_runtime"] = rt
            to2["optimized_attention_override"] = st_hooks.make_steer_attention_override(
                to2.get("optimized_attention_override")
            )
            return executor(x, t, ctx, to2, **kw)

        m = _DummyModelA()
        if order == "steer_outer":
            m = st_lse.attach_vid_to_aud_artic_surgery(
                m, mode="boost_articulation", artic_gain=2.5, heads=[(0, 1)], backend="exact"
            )
            m.wrappers.append(_steer_wrap_a)
        else:
            m.wrappers.append(_steer_wrap_a)
            m = st_lse.attach_vid_to_aud_artic_surgery(
                m, mode="boost_articulation", artic_gain=2.5, heads=[(0, 1)], backend="exact"
            )
        fn = _base_exec_a
        for w in m.wrappers:
            prev = fn
            fn = lambda x, t, c, to, _w=w, _p=prev, **kw: _w(_p, x, t, c, to, **kw)
        return fn(None, None, main_txt, {})

    art_so = _run_artic_combo("steer_outer")
    art_ao = _run_artic_combo("artic_outer")
    art_diff = float((art_so - art_ao).abs().max().item())
    if art_diff > 1e-5:
        errs.append(f"Steer(block_band) + ArticulationRouter(boost_articulation) order mismatch: max_diff={art_diff:.2e}")
    return errs


def test_stacked_rms_cap_and_per_spec_holds() -> list[str]:
    """Verify max_stacked_rms ('smooth' knee + explicit cap) on 1D-only AND mixed stacks + per_spec_holds on 1D."""
    errs: list[str] = []
    gen = torch.Generator().manual_seed(202612069)
    D = cv.POST_REFINER_DIM
    L = 8
    ctx = torch.randn((1, L, D), generator=gen, dtype=torch.float32) * 15.0
    tags = torch.ones((1, L), dtype=torch.long)
    q_mat, _ = torch.linalg.qr(torch.randn((D, 6), generator=gen, dtype=torch.float64))
    v1 = (q_mat[:, 0] * 50.0).to(torch.float32)
    v2 = (q_mat[:, 1] * 50.0).to(torch.float32)
    v3 = (q_mat[:, 2] * 50.0).to(torch.float32)
    h_hold = q_mat[:, 0].to(torch.float32)  # collinear with v1!
    vr = q_mat[:, 3:5].T.to(torch.float32).contiguous()
    diag = torch.tensor([0.9, 0.8], dtype=torch.float32)

    def _shift_rms(out: torch.Tensor) -> float:
        delta = (out[0] - ctx[0]).to(torch.float64)
        return float(torch.linalg.vector_norm(delta, dim=-1).pow(2).mean().sqrt().item())

    # 1. 3x 1D add_norm_matched with max_stacked_rms='smooth' (3 * 67.5 / sqrt(3) = 116.9 > 98.5 -> capped <= 98.5!)
    out_3x1d_smooth = cv.apply_post_refiner(
        ctx,
        tags,
        [(v1, 1.0, "add_norm_matched"), (v2, 1.0, "add_norm_matched"), (v3, 1.0, "add_norm_matched")],
        max_stacked_rms="smooth",
    )
    rms_3x1d_smooth = _shift_rms(out_3x1d_smooth)
    if rms_3x1d_smooth > 98.55 or rms_3x1d_smooth < 95.0:
        errs.append(f"3x 1D smooth knee RMS out of [95.0, 98.55]: {rms_3x1d_smooth:.3f}")

    # 2. 3x 1D add_norm_matched with explicit numeric cap 80.0
    out_3x1d_cap = cv.apply_post_refiner(
        ctx,
        tags,
        [(v1, 1.0, "add_norm_matched"), (v2, 1.0, "add_norm_matched"), (v3, 1.0, "add_norm_matched")],
        max_stacked_rms=80.0,
    )
    rms_3x1d_cap = _shift_rms(out_3x1d_cap)
    if rms_3x1d_cap > 80.05:
        errs.append(f"3x 1D explicit max_stacked_rms=80.0 exceeded: {rms_3x1d_cap:.3f}")

    # 3. Mixed 1 erasure + 1 1D add_norm_matched with explicit cap 80.0 AND 'smooth'
    out_mix_1e_1d = cv.apply_post_refiner(
        ctx,
        tags,
        [(v1, 1.0, "add_norm_matched_erasure"), (v2, 1.0, "add_norm_matched")],
        erasure_specs=[(vr, diag, v1, (), None), None],
        max_stacked_rms=80.0,
    )
    rms_mix_1e = _shift_rms(out_mix_1e_1d)
    if rms_mix_1e > 80.05:
        errs.append(f"1 erasure + 1 1D explicit max_stacked_rms=80.0 exceeded: {rms_mix_1e:.3f}")

    # 4. Mixed 2 erasure (s=1.5 each) + 1 1D add_norm_matched (s=1.0): single-pass compression preserves 1.5:1 ratio!
    out_mix_2e_1d = cv.apply_post_refiner(
        ctx,
        tags,
        [
            (v1, 1.5, "add_norm_matched_erasure"),
            (v2, 1.5, "add_norm_matched_erasure"),
            (v3, 1.0, "add_norm_matched"),
        ],
        erasure_specs=[(vr, diag, v1, (), None), (vr, diag, v2, (), None), None],
        max_stacked_rms=80.0,
    )
    rms_mix_2e = _shift_rms(out_mix_2e_1d)
    if rms_mix_2e > 80.05 or rms_mix_2e < 79.5:
        errs.append(f"2 erasure + 1 1D cap=80.0 RMS out of range: {rms_mix_2e:.3f}")
    d_mix = (out_mix_2e_1d[0] - ctx[0]).to(torch.float64)
    p_v1 = float((d_mix @ q_mat[:, 0]).mean().item())
    p_v3 = float((d_mix @ q_mat[:, 2]).mean().item())
    ratio_13 = p_v1 / max(p_v3, 1e-9)
    if abs(ratio_13 - 1.5) > 0.05:
        errs.append(f"2 erasure (s=1.5) + 1 1D (s=1.0) double-compressed ratio distorted: {ratio_13:.3f} != 1.500")

    # 4b. Negative-strength erasure (s < 0) with mu_d != vec must NOT alias positive peer in smooth knee!
    out_neg_alias = cv.apply_post_refiner(
        ctx,
        tags,
        [
            (v1, -1.5, "add_norm_matched_erasure"),
            (v2, 1.5, "add_norm_matched_erasure"),
        ],
        erasure_specs=[(vr, diag, v2, (), None), (vr, diag, v2, (), None)],
        max_stacked_rms="smooth",
    )
    rms_neg_alias = _shift_rms(out_neg_alias)
    if rms_neg_alias > 98.55:
        errs.append(f"negative-strength erasure aliased peer mu_d and bypassed smooth knee: {rms_neg_alias:.3f}")

    # 4c. max_stacked_rms=True (bool) must raise ValueError instead of silently capping to 1.0!
    try:
        cv.apply_post_refiner(
            ctx,
            tags,
            [(v1, 1.0, "add_norm_matched"), (v2, 1.0, "add_norm_matched")],
            max_stacked_rms=True,
        )
    except ValueError:
        pass
    else:
        errs.append("max_stacked_rms=True (bool) did not raise ValueError")

    # 5. per_spec_holds honored on 1D add_norm_matched entry (both shift AND token_focus < 1.0 aim)
    v_mix = (0.6 * q_mat[:, 0] + 0.8 * q_mat[:, 1]).to(torch.float32) * 50.0
    out_held = cv.apply_post_refiner(
        ctx,
        tags,
        [(v_mix, 1.0, "add_norm_matched")],
        erasure_specs=[(None, None, None, ((h_hold, 1.0),), None)],
    )
    delta_held = (out_held[0] - ctx[0]).to(torch.float64)
    leak = float((delta_held @ q_mat[:, 0]).abs().max().item())
    if leak > 1e-3:
        errs.append(f"per_spec_holds on 1D add_norm_matched leaked held direction: max_dot={leak:.4f}")
    # Mixed block token_focus < 1.0 aim must honor 1D per_spec_holds
    v_pure_orth = (0.8 * q_mat[:, 1]).to(torch.float32) * 50.0
    out_tf_held = cv.apply_post_refiner(
        ctx,
        tags,
        [(v_mix, 1.0, "add_norm_matched"), (v3, 0.01, "add_norm_matched_erasure")],
        erasure_specs=[(None, None, None, ((h_hold, 1.0),), None), (vr, diag, v3, (), None)],
        token_focus=0.5,
    )
    out_tf_pure = cv.apply_post_refiner(
        ctx,
        tags,
        [(v_pure_orth, 1.0, "add_norm_matched"), (v3, 0.01, "add_norm_matched_erasure")],
        erasure_specs=[None, (vr, diag, v3, (), None)],
        token_focus=0.5,
    )
    rows_tf_held = ((out_tf_held[0] - ctx[0]).abs().sum(dim=-1) > 1e-6)
    rows_tf_pure = ((out_tf_pure[0] - ctx[0]).abs().sum(dim=-1) > 1e-6)
    if not torch.equal(rows_tf_held, rows_tf_pure):
        errs.append("mixed-block token_focus < 1.0 aim ignored 1D per_spec_holds")
    return errs


def test_stage5_hook_matrix_and_conflict_guards() -> list[str]:
    """Verify full Stage-5 hook composition matrix (both wiring orders + container mode + positive controls) and explicit ValueError conflict guards."""
    import audio_ref_router as arr
    from steering import hooks as st_hooks
    from steering import live_policy as st_lp
    from steering import lse_surgery as st_lse
    from steering import spatial_query_router as st_sqr

    errs: list[str] = []
    gen = torch.Generator().manual_seed(202612062)
    B, H, HD = 1, 2, 16
    D = H * HD
    l_txt, l_ra1, l_ra2, l_aud, l_vid = 6, 2, 2, 4, 8
    tx_seg = (0, l_txt)
    ra1_seg = (l_txt, l_txt + l_ra1)
    ra2_seg = (l_txt + l_ra1, l_txt + l_ra1 + l_ra2)
    au_seg = (ra2_seg[1], ra2_seg[1] + l_aud)
    vi_seg = (au_seg[1], au_seg[1] + l_vid)
    S = vi_seg[1]
    layout = SimpleNamespace(
        seq_len=S,
        segments=[
            (tx_seg[0], tx_seg[1], "text"),
            (ra1_seg[0], ra1_seg[1], "ref_audio"),
            (ra2_seg[0], ra2_seg[1], "ref_audio"),
            (au_seg[0], au_seg[1], "audio"),
            (vi_seg[0], vi_seg[1], "video"),
        ],
        signature=(l_txt, 2, 4, 4, l_aud // 2),
        video_thw=(2, 2, 2),
    )
    clause_rel = [2, 3]

    class _MiniBlock:
        def __init__(self) -> None:
            self.norm1 = torch.nn.Identity()
            self.norm2 = torch.nn.Identity()
            self.mlp = torch.nn.Identity()
            w = torch.randn((3 * D, D), generator=gen, dtype=torch.float32) * 0.25
            self.attn = SimpleNamespace(
                heads=H,
                head_dim=HD,
                qkv_proj=lambda x, _w=w: x @ _w.T,
                q_norm=torch.nn.Identity(),
                k_norm=torch.nn.Identity(),
                out_proj=torch.nn.Identity(),
            )
            self.adaln_proj = lambda t: tuple(torch.zeros((3, D)) for _ in range(6))

    dm = SimpleNamespace(blocks=[_MiniBlock(), _MiniBlock()])
    q_base = torch.randn((B, H, S, HD), generator=gen, dtype=torch.float32)
    k_base = torch.randn((B, H, S, HD), generator=gen, dtype=torch.float32)
    v_base = torch.randn((B, H, S, HD), generator=gen, dtype=torch.float32)
    main_txt = torch.randn((1, l_txt, D), generator=gen, dtype=torch.float32)
    shadow_txt = torch.randn((1, l_txt, D), generator=gen, dtype=torch.float32)
    x_full = torch.randn((S, D), generator=gen, dtype=torch.float32)
    t_emb = torch.zeros((3, D), dtype=torch.float32)
    mod_segs = [
        (tx_seg[0], tx_seg[1], 1),
        (ra1_seg[0], au_seg[1], 2),
        (vi_seg[0], vi_seg[1], 0),
    ]

    class _Container:
        def __init__(self, t: torch.Tensor) -> None:
            self._t: torch.Tensor | None = t

        def peek(self) -> torch.Tensor:
            assert self._t is not None, "peek after take"
            return self._t

        def take(self) -> torch.Tensor:
            assert self._t is not None, "double take on single-owner container"
            out = self._t
            self._t = None
            return out

    class _DummyModel:
        def __init__(self) -> None:
            self.wrappers: list = []
            self.model = SimpleNamespace(diffusion_model=dm)
            self.model_options: dict = {}

        def clone(self):
            m = _DummyModel()
            m.wrappers = list(self.wrappers)
            m.model_options = dict(self.model_options)
            return m

        def add_wrapper_with_key(self, _slot, _key, fn):
            self.wrappers.append(fn)

    def _make_base_exec(use_container: bool = False):
        def _base_exec(_x, _t, _ctx, to, **_kw):
            ov = to.get("optimized_attention_override")
            call_to = dict(to)
            call_to["block_index"] = 0
            call_to["minimax_h3_layout"] = layout
            q_in = _Container(q_base.clone()) if use_container else q_base.clone()
            k_in = _Container(k_base.clone()) if use_container else k_base.clone()
            v_in = _Container(v_base.clone()) if use_container else v_base.clone()

            def _raw_fn(q, k, v, h, **kwa):
                if not torch.is_tensor(q):
                    q, k, v = q.take(), k.take(), v.take()
                return st_lse.lse_attention_bhnd(q, k, v, backend="exact")[0]

            if ov is None:
                return _raw_fn(q_in, k_in, v_in, H, skip_reshape=True, skip_output_reshape=True, transformer_options=call_to)
            if use_container and getattr(ov, "container_function", None) is not None:
                return ov.container_function(
                    q_in, k_in, v_in, H, skip_reshape=True, skip_output_reshape=True, transformer_options=call_to
                )
            return ov(
                _raw_fn, q_in, k_in, v_in, H, skip_reshape=True, skip_output_reshape=True, transformer_options=call_to
            )

        return _base_exec

    def _run_model(m: _DummyModel, *, init_to: dict | None = None, use_container: bool = False):
        base_fn = _make_base_exec(use_container=use_container)
        to0 = dict(init_to or {})
        if use_container:
            def _base_ov(fn, q, k, v, h, **kwa):
                if not torch.is_tensor(q):
                    q, k, v = q.take(), k.take(), v.take()
                return st_lse.lse_attention_bhnd(q, k, v, backend="exact")[0]
            _base_ov.container_function = lambda q, k, v, h, **kwa: _base_ov(None, q, k, v, h, **kwa)
            to0["optimized_attention_override"] = _base_ov
        fn = base_fn
        for w in m.wrappers:
            prev = fn
            fn = lambda x, t, c, to, _w=w, _p=prev, **kw: _w(_p, x, t, c, to, **kw)
        return fn(None, None, main_txt, to0)

    def _add_arr(m: _DummyModel, mel_g: float = 0.2, tim_g: float = 2.0):
        def _w(executor, x, t, ctx, to, **kw):
            to2 = dict(to or {})
            if to2.get("_h3_spatial_qr_rt") is not None:
                raise ValueError("MiniMaxH3AudioRefRouter cannot share the same sampler step with MiniMaxH3SpatialQueryRouter")
            rt_a = arr.H3AudioRefRouterRuntime(
                melody_source="ref_audio_2",
                split_block=25,
                melody_gain_early=mel_g,
                melody_gain_late=mel_g,
                timbre_gain_early=tim_g,
                timbre_gain_late=tim_g,
            )
            to2["_h3_audio_ref_router_rt"] = rt_a
            to2["optimized_attention_override"] = arr.make_audio_ref_router_override(
                to2.get("optimized_attention_override")
            )
            return executor(x, t, ctx, to2, **kw)

        m.wrappers.append(_w)
        return m

    def _add_steer(
        m: _DummyModel,
        *,
        mode_kind: str = "video_only",
        aud_to_vid_gain: float = 1.0,
        audio_channel: str = "both",
    ):
        def _w(executor, x, t, ctx, to, **kw):
            to2 = dict(to or {})
            swap_b = frozenset({0}) if mode_kind == "block_band" else frozenset()
            aud_b = frozenset({0}) if (mode_kind == "video_only" or aud_to_vid_gain < 1.0) else frozenset()
            rt_s = st_hooks.H3SteerRuntime(
                dm=dm,
                workspace=st_hooks.H3SteerStepWorkspace(),
                mode=1,
                main_ctx=main_txt,
                shadow_a_init=main_txt if mode_kind == "none" else shadow_txt,
                shadow_b_init=None,
                swap_blocks=swap_b,
                aud_split_blocks=aud_b,
                dual_shadow=False,
                fork_b_at_block=None,
                aud_uses_shadow_b=False,
                aud_to_vid_gain=aud_to_vid_gain,
                audio_channel=audio_channel,
            )
            rt_s.prepare_block(0, {"layout": layout, "img": x_full, "mod_segments": mod_segs, "t_emb": t_emb, "rope_freqs": None})
            to2["_h3_steer_runtime"] = rt_s
            to2["optimized_attention_override"] = st_hooks.make_steer_attention_override(
                to2.get("optimized_attention_override")
            )
            return executor(x, t, ctx, to2, **kw)

        m.wrappers.append(_w)
        return m

    # 1. ClauseVolume <-> AudioRefRouter (both orders + container + positive controls!)
    out_cv_only = _run_model(st_lse.attach_clause_volume_knob(_DummyModel(), clause_indices=clause_rel, vid_gain=3.0, aud_gain=0.25, backend="exact"))
    out_arr_only = _run_model(_add_arr(_DummyModel()))
    m_ca = _add_arr(st_lse.attach_clause_volume_knob(_DummyModel(), clause_indices=clause_rel, vid_gain=3.0, aud_gain=0.25, backend="exact"))
    m_ac = st_lse.attach_clause_volume_knob(_add_arr(_DummyModel()), clause_indices=clause_rel, vid_gain=3.0, aud_gain=0.25, backend="exact")
    out_ca = _run_model(m_ca)
    out_ac = _run_model(m_ac)
    out_ca_c = _run_model(m_ca, use_container=True)
    if float((out_ca - out_ac).abs().max().item()) > 1e-5:
        errs.append(f"ClauseVolume <-> AudioRefRouter order mismatch: {float((out_ca - out_ac).abs().max().item()):.2e}")
    if float((out_ca - out_ca_c).abs().max().item()) > 1e-5:
        errs.append(f"ClauseVolume <-> AudioRefRouter container mismatch: {float((out_ca - out_ca_c).abs().max().item()):.2e}")
    # Positive controls: audio must differ from CV-only AND from ARR-only; video must match CV-only!
    if float((out_ca[:, :, au_seg[0]:au_seg[1], :] - out_cv_only[:, :, au_seg[0]:au_seg[1], :]).abs().max().item()) < 1e-3:
        errs.append("ClauseVolume <-> AudioRefRouter silently dropped AudioRefRouter on Q_aud")
    if float((out_ca[:, :, au_seg[0]:au_seg[1], :] - out_arr_only[:, :, au_seg[0]:au_seg[1], :]).abs().max().item()) < 1e-3:
        errs.append("ClauseVolume <-> AudioRefRouter silently dropped ClauseVolume on Q_aud")
    if float((out_ca[:, :, vi_seg[0]:vi_seg[1], :] - out_cv_only[:, :, vi_seg[0]:vi_seg[1], :]).abs().max().item()) > 1e-5:
        errs.append("ClauseVolume <-> AudioRefRouter mutated Q_vid away from ClauseVolume")

    # 2. Steer(video_only & block_band) <-> AudioRefRouter (both orders + container + positive controls!)
    for mk in ("video_only", "block_band"):
        out_s_only = _run_model(_add_steer(_DummyModel(), mode_kind=mk))
        m_sa = _add_arr(_add_steer(_DummyModel(), mode_kind=mk))
        m_as = _add_steer(_add_arr(_DummyModel()), mode_kind=mk)
        out_sa = _run_model(m_sa)
        out_as = _run_model(m_as)
        out_sa_c = _run_model(m_sa, use_container=True)
        out_as_c = _run_model(m_as, use_container=True)
        if float((out_sa - out_as).abs().max().item()) > 1e-5:
            errs.append(f"Steer({mk}) <-> AudioRefRouter order mismatch: {float((out_sa - out_as).abs().max().item()):.2e}")
        if float((out_sa - out_sa_c).abs().max().item()) > 1e-5 or float((out_as - out_as_c).abs().max().item()) > 1e-5:
            errs.append(f"Steer({mk}) <-> AudioRefRouter container mismatch")
        if float((out_sa[:, :, au_seg[0]:au_seg[1], :] - out_s_only[:, :, au_seg[0]:au_seg[1], :]).abs().max().item()) < 1e-3:
            errs.append(f"Steer({mk}) <-> AudioRefRouter silently dropped AudioRefRouter")
        if float((out_sa[:, :, au_seg[0]:au_seg[1], :] - out_arr_only[:, :, au_seg[0]:au_seg[1], :]).abs().max().item()) < 1e-3:
            errs.append(f"Steer({mk}) <-> AudioRefRouter silently dropped Steer({mk}) on Q_aud")

    # 3. QueryRouter(a2v=0.0, audio_channel='left') <-> ClauseVolume AND QueryRouter(a2v=0.0) <-> AudioRefRouter (both orders!)
    out_qr_ch = _run_model(_add_steer(_DummyModel(), mode_kind="none", aud_to_vid_gain=0.0, audio_channel="left"))
    m_qc = st_lse.attach_clause_volume_knob(
        _add_steer(_DummyModel(), mode_kind="none", aud_to_vid_gain=0.0, audio_channel="left"),
        clause_indices=clause_rel, vid_gain=2.0, aud_gain=0.25, backend="exact",
    )
    m_cq = _add_steer(
        st_lse.attach_clause_volume_knob(_DummyModel(), clause_indices=clause_rel, vid_gain=2.0, aud_gain=0.25, backend="exact"),
        mode_kind="none", aud_to_vid_gain=0.0, audio_channel="left",
    )
    out_qc, out_cq = _run_model(m_qc), _run_model(m_cq)
    if float((out_qc - out_cq).abs().max().item()) > 1e-5:
        errs.append(f"QueryRouter(left) <-> ClauseVolume order mismatch: {float((out_qc - out_cq).abs().max().item()):.2e}")
    # Right channel (second half of au_seg = au_comp_spans) MUST still get ClauseVolume aud_gain=0.25!
    au_mid = (au_seg[0] + au_seg[1]) // 2
    if float((out_qc[:, :, au_mid:au_seg[1], :] - out_qr_ch[:, :, au_mid:au_seg[1], :]).abs().max().item()) < 1e-3:
        errs.append("QueryRouter(left) <-> ClauseVolume silently dropped ClauseVolume on complementary right audio channel")

    out_qr_a2v = _run_model(_add_steer(_DummyModel(), mode_kind="none", aud_to_vid_gain=0.0))
    m_qa = _add_arr(_add_steer(_DummyModel(), mode_kind="none", aud_to_vid_gain=0.0))
    m_aq = _add_steer(_add_arr(_DummyModel()), mode_kind="none", aud_to_vid_gain=0.0)
    out_qa, out_aq = _run_model(m_qa), _run_model(m_aq)
    if float((out_qa - out_aq).abs().max().item()) > 1e-5:
        errs.append(f"QueryRouter(a2v=0) <-> AudioRefRouter order mismatch: {float((out_qa - out_aq).abs().max().item()):.2e}")
    if float((out_qa[:, :, au_seg[0]:au_seg[1], :] - out_qr_a2v[:, :, au_seg[0]:au_seg[1], :]).abs().max().item()) < 1e-3:
        errs.append("QueryRouter(a2v=0) <-> AudioRefRouter silently dropped AudioRefRouter")
    if float((out_qa[:, :, au_seg[0]:au_seg[1], :] - out_arr_only[:, :, au_seg[0]:au_seg[1], :]).abs().max().item()) < 1e-3:
        errs.append("QueryRouter(a2v=0) <-> AudioRefRouter silently dropped QueryRouter a2v=0 firewall")

    # 3b. 3-way 2-block (block 0 & block 1) {Steer(video_only on blk 0), ClauseVolume, AudioRefRouter} across ALL 6 permutations:
    # zero order diff AND zero duplicate ARR Q_aud SDPAs (arr_rt.stats['blocks_routed'] == 1, only block 1!).
    import itertools

    outs_3way: list[torch.Tensor] = []
    for perm in itertools.permutations(("S", "C", "A")):
        arr_rt_box: list = []

        def _base_exec_2blk(_x, _t, _ctx, to, **_kw):
            ov = to.get("optimized_attention_override")
            outs_b = []
            for blk_i in (0, 1):
                call_to = dict(to)
                call_to["block_index"] = blk_i
                call_to["minimax_h3_layout"] = layout
                rt_s = call_to.get("_h3_steer_runtime")
                if rt_s is not None:
                    rt_s.prepare_block(
                        blk_i,
                        {"layout": layout, "img": x_full, "mod_segments": mod_segs, "t_emb": t_emb, "rope_freqs": None},
                    )
                res_b = ov(
                    lambda q, k, v, h, **kwa: st_lse.lse_attention_bhnd(q, k, v, backend="exact")[0],
                    q_base.clone(),
                    k_base.clone(),
                    v_base.clone(),
                    H,
                    skip_reshape=True,
                    skip_output_reshape=True,
                    transformer_options=call_to,
                )
                outs_b.append(res_b)
            return torch.cat(outs_b, dim=2)

        m3 = _DummyModel()
        for tag in perm:
            if tag == "C":
                m3 = st_lse.attach_clause_volume_knob(m3, clause_indices=clause_rel, vid_gain=2.5, aud_gain=0.25, backend="exact")
            elif tag == "A":
                def _w_a3(executor, x, t, ctx, to, _box=arr_rt_box, **kw):
                    to2 = dict(to or {})
                    rt_a = arr.H3AudioRefRouterRuntime(
                        melody_source="ref_audio_2",
                        split_block=1,
                        melody_gain_early=0.2,
                        melody_gain_late=0.0,
                        timbre_gain_early=2.0,
                        timbre_gain_late=1.5,
                    )
                    _box.append(rt_a)
                    to2["_h3_audio_ref_router_rt"] = rt_a
                    to2["optimized_attention_override"] = arr.make_audio_ref_router_override(
                        to2.get("optimized_attention_override")
                    )
                    return executor(x, t, ctx, to2, **kw)
                m3.wrappers.append(_w_a3)
            else:
                def _w_s3(executor, x, t, ctx, to, **kw):
                    to2 = dict(to or {})
                    rt_s = st_hooks.H3SteerRuntime(
                        dm=dm,
                        workspace=st_hooks.H3SteerStepWorkspace(),
                        mode=1,
                        main_ctx=main_txt,
                        shadow_a_init=shadow_txt,
                        shadow_b_init=None,
                        swap_blocks=frozenset(),
                        aud_split_blocks=frozenset({0}),
                        dual_shadow=False,
                        fork_b_at_block=None,
                        aud_uses_shadow_b=False,
                    )
                    to2["_h3_steer_runtime"] = rt_s
                    to2["optimized_attention_override"] = st_hooks.make_steer_attention_override(
                        to2.get("optimized_attention_override")
                    )
                    return executor(x, t, ctx, to2, **kw)
                m3.wrappers.append(_w_s3)

        fn3 = _base_exec_2blk
        for w in m3.wrappers:
            prev = fn3
            fn3 = lambda x, t, c, to, _w=w, _p=prev, **kw: _w(_p, x, t, c, to, **kw)
        out3 = fn3(None, None, main_txt, {})
        outs_3way.append(out3)
        if not arr_rt_box or arr_rt_box[0].stats["blocks_routed"] != 1:
            errs.append(
                f"3-way perm={''.join(perm)} wasted duplicate ARR Q_aud SDPA: blocks_routed={arr_rt_box[0].stats['blocks_routed'] if arr_rt_box else None} != 1"
            )
    for idx_p, out_p in enumerate(outs_3way[1:], start=1):
        d3 = float((out_p - outs_3way[0]).abs().max().item())
        if d3 > 1e-5:
            errs.append(f"3-way permutation {idx_p} diverged from perm 0: max_diff={d3:.2e}")

    # 4. SelfMaskRouter Step-0 harvest <-> ClauseVolume & ArticulationRouter (dense + sparse) in BOTH orders (idempotent!)
    for label, attach_fn in (
        ("ClauseVolume", lambda m: st_lse.attach_clause_volume_knob(m, clause_indices=clause_rel, vid_gain=2.0, aud_gain=0.5, backend="exact")),
        ("ArticDense", lambda m: st_lse.attach_vid_to_aud_artic_surgery(m, mode="preserve_articulation", heads=[(0, 1)], backend="exact")),
        ("ArticSparse", lambda m: st_lse.attach_vid_to_aud_artic_surgery(m, mode="boost_articulation", artic_gain=2.0, heads=[(0, 1)], backend="exact")),
    ):
        for order in ("harvest_outer", "lse_outer"):
            hv = st_lp._Step0HarvestState(mask_source="text_phrase", noun_indices=[2, 3], harvest_blocks=frozenset({0}))
            hv.register_layout(layout)

            def _hv_wrap(executor, x, t, ctx, to, _hv=hv, **kw):
                to2 = dict(to or {})
                to2["_h3_self_mask_harvest"] = _hv
                to2["optimized_attention_override"] = st_lp._make_harvest_attn_override(
                    to2.get("optimized_attention_override")
                )
                return executor(x, t, ctx, to2, **kw)

            m = _DummyModel()
            if order == "harvest_outer":
                m = attach_fn(m)
                m.wrappers.append(_hv_wrap)
            else:
                m.wrappers.append(_hv_wrap)
                m = attach_fn(m)
            _run_model(m)
            if len(hv.maps_thw) != 1 or 0 not in hv._probed_blocks:
                errs.append(f"SelfMask Step-0 harvest + {label} ({order}): expected 1 harvested map, got {len(hv.maps_thw)}")

    # 5. Explicit ValueError conflict guards in BOTH wiring orders!
    def _expect_conflict(label: str, m: _DummyModel, init_to: dict | None = None) -> None:
        try:
            _run_model(m, init_to=init_to)
        except ValueError:
            return
        errs.append(f"conflict guard failed to raise ValueError for {label}")

    # ClauseVolume <-> ArticulationRouter (both orders)
    _expect_conflict(
        "ClauseVolume outer + ArticulationRouter inner",
        st_lse.attach_clause_volume_knob(
            st_lse.attach_vid_to_aud_artic_surgery(_DummyModel(), mode="boost_articulation", artic_gain=2.0, heads=[(0, 1)], backend="exact"),
            clause_indices=clause_rel, vid_gain=2.0, aud_gain=0.5, backend="exact",
        ),
    )
    _expect_conflict(
        "ArticulationRouter outer + ClauseVolume inner",
        st_lse.attach_vid_to_aud_artic_surgery(
            st_lse.attach_clause_volume_knob(_DummyModel(), clause_indices=clause_rel, vid_gain=2.0, aud_gain=0.5, backend="exact"),
            mode="boost_articulation", artic_gain=2.0, heads=[(0, 1)], backend="exact",
        ),
    )
    # SpatialQR <-> {ClauseVolume, ArticulationRouter, AudioRefRouter} (both directions via _h3_spatial_qr_rt and attach_spatial_query_router)
    _expect_conflict(
        "ClauseVolume with active _h3_spatial_qr_rt",
        st_lse.attach_clause_volume_knob(_DummyModel(), clause_indices=clause_rel, vid_gain=2.0, aud_gain=0.5, backend="exact"),
        init_to={"_h3_spatial_qr_rt": object()},
    )
    _expect_conflict(
        "ArticulationRouter with active _h3_spatial_qr_rt",
        st_lse.attach_vid_to_aud_artic_surgery(_DummyModel(), mode="boost_articulation", artic_gain=2.0, heads=[(0, 1)], backend="exact"),
        init_to={"_h3_spatial_qr_rt": object()},
    )
    _expect_conflict(
        "AudioRefRouter with active _h3_spatial_qr_rt",
        _add_arr(_DummyModel()),
        init_to={"_h3_spatial_qr_rt": object()},
    )
    # Verify real attach_spatial_query_router wrapper refuses when ClauseVolume/Artic/ARR already set in transformer_options
    dm_sqr = SimpleNamespace(
        blocks=[_MiniBlock(), _MiniBlock()],
        condition_proj=torch.nn.Identity(),
        token_refiner=torch.nn.Identity(),
    )

    class _SqrDummyModel:
        def __init__(self) -> None:
            self.wrappers: dict = {}
            self.callbacks: dict = {}
            self.model = SimpleNamespace(diffusion_model=dm_sqr)
            self.model_options: dict = {"transformer_options": {}}

        def clone(self):
            c = _SqrDummyModel()
            c.wrappers = {k: dict(v) for k, v in self.wrappers.items()}
            c.model_options = {"transformer_options": dict(self.model_options.get("transformer_options", {}))}
            return c

        def add_wrapper_with_key(self, slot, key, fn):
            self.wrappers.setdefault(slot, {})[key] = fn

        def add_callback_with_key(self, slot, key, fn):
            self.callbacks.setdefault(slot, {})[key] = fn

        def set_model_patch_replace(self, patch, key, name, block_id):
            self.model_options.setdefault("transformer_options", {}).setdefault("patches_replace", {}).setdefault(key, {})[(name, block_id)] = patch

    from comfy.patcher_extension import WrappersMP

    sqr_m = st_sqr.attach_spatial_query_router(
        _SqrDummyModel(),
        region_conditioning=[[torch.zeros((1, 4, D)), {"minimax_token_tags": torch.ones(4, dtype=torch.long)}]],
    )
    sqr_wrap = sqr_m.wrappers[WrappersMP.DIFFUSION_MODEL][st_sqr.SPATIAL_ROUTER_WRAPPER_KEY][0]
    for conflict_key, conflict_val in (
        ("_h3_clause_volume_cfg", {"aud_gain": 0.5}),
        ("_h3_artic_router_active", True),
        ("_h3_audio_ref_router_rt", object()),
    ):
        try:
            sqr_wrap(lambda *a, **k: None, None, torch.tensor([0.5]), main_txt, {conflict_key: conflict_val})
        except ValueError:
            pass
        else:
            errs.append(f"SpatialQueryRouter wrapper failed to raise ValueError on {conflict_key}")

    # Also verify real attach_self_mask_router Phase-2 (region_conditioning wired) refuses ClauseVolume/Artic/ARR!
    smr_m, _smr_pol = st_lp.attach_self_mask_router(
        _SqrDummyModel(),
        region_conditioning=[[torch.zeros((1, 4, D)), {"minimax_token_tags": torch.ones(4, dtype=torch.long)}]],
        noun_indices=[2],
        harvest_blocks=(0,),
    )
    smr_wrap = smr_m.wrappers[WrappersMP.DIFFUSION_MODEL][st_lp.SELF_MASK_WRAPPER_KEY][0]
    for conflict_key, conflict_val in (
        ("_h3_clause_volume_cfg", {"aud_gain": 0.5}),
        ("_h3_artic_router_active", True),
        ("_h3_audio_ref_router_rt", object()),
    ):
        try:
            smr_wrap(lambda *a, **k: None, None, torch.tensor([0.5]), main_txt, {conflict_key: conflict_val})
        except ValueError:
            pass
        else:
            errs.append(f"SelfMaskRouter Phase-2 wrapper failed to raise ValueError on {conflict_key}")
    return errs


def test_drop_row0_no_double_exclusion() -> list[str]:
    """Verify sectionless span_masks excludes row 0 when NOT dropped, and preserves row 0 after drop_row0 (including target_phrases & h_bar_mask)."""
    import h3_lens

    errs: list[str] = []
    tok = h3_spans._get_cpu_tokenizer()
    prompt = "A brass clockmaker works beside a sunlit oak workbench."
    ids = h3_spans.unwrap_hf_tokenizer(tok).encode(prompt, add_special_tokens=False)
    sm = h3_spans.span_masks_from_prompt(prompt, len(ids), tokenizer=tok)
    sliced = h3_lens._slice_span_masks_drop_row0(sm)
    if not getattr(sliced["scene"], "_h3_row0_dropped", False):
        errs.append("_slice_span_masks_drop_row0 did not stamp _h3_row0_dropped=True")

    spec = cv_nodes._AppliedVectorSpec(
        vector_name="v",
        vector=torch.ones((cv.POST_REFINER_DIM,), dtype=torch.float32),
        strength=1.0,
        mode="add_norm_matched_erasure",
        mask="scene_only",
        start_percent=0.0,
        end_percent=1.0,
        metadata={},
        advisories=(),
    )
    # 1. Undropped sectionless span_masks: row 0 MUST be excluded (False)!
    row_mask_raw, _ = cv_nodes._resolve_inference_and_hbar_masks(
        spec,
        tags_raw=None,
        tags_2d=torch.ones((1, len(ids)), dtype=torch.long),
        payload={"h3_span_masks": sm},
        L=len(ids),
        device=torch.device("cpu"),
    )
    if bool(row_mask_raw[0].item()):
        errs.append("MiniMaxH3Steer failed to exclude row 0 on undropped sectionless span_masks")
    if not bool(row_mask_raw[1:].all().item()):
        errs.append("MiniMaxH3Steer dropped prose rows beyond row 0 on undropped sectionless span_masks")

    # 2. After h3_lens.drop_row0: new row 0 (original token 1 = 'brass') MUST remain True!
    L_drop = len(ids) - 1
    row_mask, _ = cv_nodes._resolve_inference_and_hbar_masks(
        spec,
        tags_raw=None,
        tags_2d=torch.ones((1, L_drop), dtype=torch.long),
        payload={"h3_span_masks": sliced},
        L=L_drop,
        device=torch.device("cpu"),
    )
    if not bool(row_mask[0].item()):
        errs.append("MiniMaxH3Steer double-dropped new row 0 after h3_lens.drop_row0 already dropped it")

    # 3. After h3_lens.drop_row0 + target_phrases starting at new row 0 ('brass clockmaker'): both steered & h_bar keep row 0!
    spec_ph = cv_nodes._AppliedVectorSpec(
        vector_name="v",
        vector=torch.ones((cv.POST_REFINER_DIM,), dtype=torch.float32),
        strength=1.0,
        mode="add_norm_matched_erasure",
        mask="scene_only",
        start_percent=0.0,
        end_percent=1.0,
        metadata={},
        advisories=(),
        target_phrases="brass clockmaker",
    )
    rm_ph, hb_ph = cv_nodes._resolve_inference_and_hbar_masks(
        spec_ph,
        tags_raw=None,
        tags_2d=torch.ones((1, L_drop), dtype=torch.long),
        payload={"h3_span_masks": sliced},
        L=L_drop,
        device=torch.device("cpu"),
    )
    if not bool(rm_ph[0].item()):
        errs.append("target_phrases double-dropped new row 0 after h3_lens.drop_row0")
    if hb_ph is None or not bool(hb_ph[0].item()):
        errs.append("h_bar_mask double-dropped new row 0 after h3_lens.drop_row0")
    return errs


def test_auto_routing_steer_and_self_mask() -> list[str]:
    """Verify `'auto'` routing on MiniMaxH3Steer, MixerCompiler, and MiniMaxH3SelfMaskRouter."""
    from steering import hooks as _hooks
    from steering import live_policy as _lp
    from steering import mixer as _mixer

    errs: list[str] = []

    # 1. MiniMaxH3Steer._resolve_auto_steer_routing across video, h3_image, and non-hookable mocks
    orig_is_img = cv_nodes._is_minimax_h3_image
    orig_is_hook = _hooks.is_hookable_dit
    try:
        # Hookable video DiT
        cv_nodes._is_minimax_h3_image = lambda _dm: False
        _hooks.is_hookable_dit = lambda _dm: True
        cases = [
            ("film_16mm_1974", ("scene_only", "video_only", "mid_late_20_49")),
            ("reverb_cathedral", ("soundscape_only", "audio_only", "all")),
            ("chaos_panic", ("description_only", "both", "all")),
        ]
        for stem, expected in cases:
            got = cv_nodes._resolve_auto_steer_routing(
                cv_nodes.H3VectorSpec(kind="file", vector_name=stem),
                object(),
                target="auto",
                streams="auto",
                block_band="auto",
            )
            if got != expected:
                errs.append(f"video auto-routing for {stem!r}: got {got}, expected {expected}")

        # Explicit overrides win over 'auto'
        got_ovr = cv_nodes._resolve_auto_steer_routing(
            cv_nodes.H3VectorSpec(kind="file", vector_name="film_16mm_1974"),
            object(),
            target="description_only",
            streams="both",
            block_band="all",
        )
        if got_ovr != ("description_only", "both", "all"):
            errs.append(f"explicit overrides lost: got {got_ovr}")

        # Hookable h3_image DiT: clamps streams -> 'both', keeps block_band ('mid_late_20_49')
        cv_nodes._is_minimax_h3_image = lambda _dm: True
        _hooks.is_hookable_dit = lambda _dm: True
        got_img = cv_nodes._resolve_auto_steer_routing(
            cv_nodes.H3VectorSpec(kind="file", vector_name="film_16mm_1974"),
            object(),
            target="auto",
            streams="auto",
            block_band="auto",
        )
        if got_img != ("scene_only", "both", "mid_late_20_49"):
            errs.append(f"h3_image auto-routing mismatch: got {got_img}")

        # Non-hookable mock DiT: clamps both streams -> 'both' and block_band -> 'all'
        cv_nodes._is_minimax_h3_image = lambda _dm: False
        _hooks.is_hookable_dit = lambda _dm: False
        got_mock = cv_nodes._resolve_auto_steer_routing(
            cv_nodes.H3VectorSpec(kind="file", vector_name="film_16mm_1974"),
            object(),
            target="auto",
            streams="auto",
            block_band="auto",
        )
        if got_mock != ("scene_only", "both", "all"):
            errs.append(f"non-hookable auto-routing mismatch: got {got_mock}")
    finally:
        cv_nodes._is_minimax_h3_image = orig_is_img
        _hooks.is_hookable_dit = orig_is_hook

    # 2. MixerCompiler treats 'auto' identically to None
    mc = _mixer.MixerCompiler()
    plan_auto = mc.compile(
        [{"vector": "film_16mm_1974", "strength": 1.0, "target": "auto", "streams": "auto", "block_band": "auto"}],
        family="fl2va",
    )
    if len(plan_auto.steer_nodes) != 1:
        errs.append(f"MixerCompiler 'auto' returned {len(plan_auto.steer_nodes)} nodes")
    else:
        n0 = plan_auto.steer_nodes[0]
        if (n0.target, n0.streams, n0.block_band) != ("scene_only", "video_only", "mid_late_20_49"):
            errs.append(f"MixerCompiler 'auto' resolved to {(n0.target, n0.streams, n0.block_band)}")

    # 3. SelfMaskRouter head_preset='auto' layout switching
    vid_layout = SimpleNamespace(
        segments=[(0, 12, "text"), (12, 52, "video"), (52, 72, "audio")],
        signature=(12, 10, 4, 4, 10),
    )
    img_layout = SimpleNamespace(
        segments=[(0, 12, "text"), (12, 16, "video")],
        signature=(12, 1, 4, 4, 0),
    )
    h_vid = _lp._Step0HarvestState(
        mask_source="text_phrase",
        noun_indices=[2],
        harvest_blocks=frozenset({35, 40}),
        harvest_heads=None,
        auto_movers_capable=True,
    )
    h_vid.register_layout(vid_layout)
    if h_vid.harvest_blocks != frozenset({45}) or h_vid.harvest_heads != [43]:
        errs.append(f"SelfMask auto on video lt=10: got blocks={h_vid.harvest_blocks}, heads={h_vid.harvest_heads}")

    h_img = _lp._Step0HarvestState(
        mask_source="text_phrase",
        noun_indices=[2],
        harvest_blocks=frozenset({35, 40}),
        harvest_heads=None,
        auto_movers_capable=True,
    )
    h_img.register_layout(img_layout)
    if h_img.harvest_blocks != frozenset({35, 40}) or h_img.harvest_heads is not None:
        errs.append(f"SelfMask auto on image lt=1: got blocks={h_img.harvest_blocks}, heads={h_img.harvest_heads}")

    h_spk = _lp._Step0HarvestState(
        mask_source="active_speaker",
        noun_indices=[],
        harvest_blocks=frozenset({35, 40}),
        harvest_heads=None,
        auto_movers_capable=True,
    )
    h_spk.register_layout(vid_layout)
    if h_spk.harvest_blocks != frozenset({35, 40}) or h_spk.harvest_heads is not None:
        errs.append(f"SelfMask auto on active_speaker: got blocks={h_spk.harvest_blocks}, heads={h_spk.harvest_heads}")

    return errs


def main() -> int:
    suites = [
        ("row0_exclusion_sectionless", test_row0_exclusion_sectionless),
        ("phrase_targeting_and_hbar_centering", test_phrase_targeting_and_hbar_centering),
        ("contrastive_pca_vr", test_contrastive_pca_vr),
        ("regime_b_halfwave_gating", test_regime_b_halfwave_gating),
        ("batched_causal_encode_parity", test_batched_causal_encode_parity),
        ("refiner_auto_batch_runner", test_refiner_auto_batch_runner),
        ("build_hygiene_gates_and_l49_cache", test_build_hygiene_gates_and_l49_cache),
        ("stage5_steer_and_clause_volume_composition", test_stage5_steer_and_clause_volume_composition),
        ("stacked_rms_cap_and_per_spec_holds", test_stacked_rms_cap_and_per_spec_holds),
        ("stage5_hook_matrix_and_conflict_guards", test_stage5_hook_matrix_and_conflict_guards),
        ("drop_row0_no_double_exclusion", test_drop_row0_no_double_exclusion),
        ("auto_routing_steer_and_self_mask", test_auto_routing_steer_and_self_mask),
    ]
    total_errs = 0
    for name, fn in suites:
        errs = fn()
        if errs:
            total_errs += len(errs)
            print(f"  FAIL  {name}:")
            for e in errs:
                print(f"        - {e}")
        else:
            print(f"  ok    {name}")
    return 1 if total_errs else 0


if __name__ == "__main__":
    raise SystemExit(main())

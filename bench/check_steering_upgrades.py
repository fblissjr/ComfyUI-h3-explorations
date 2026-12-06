"""CPU unit & contract tests for 2026-12-06 steering upgrades:
  1. Row-0 attention-sink exclusion on sectionless prompts (`h3_spans` + `MiniMaxH3Steer`).
  2. Phrase-level targeting (`target_phrases`, `exclude_phrases`) + full-prose `h_bar_mask` centering.
  3. Contrastive PCA `erasure.vr` (`contrastive_alpha > 0.0`) shared-noise suppression & exact orthonormality.
  4. Regime-B smooth half-wave anti-target gating (`erasure_regime == 'b'`) on single & stacked sliders.
"""

from __future__ import annotations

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


def main() -> int:
    suites = [
        ("row0_exclusion_sectionless", test_row0_exclusion_sectionless),
        ("phrase_targeting_and_hbar_centering", test_phrase_targeting_and_hbar_centering),
        ("contrastive_pca_vr", test_contrastive_pca_vr),
        ("regime_b_halfwave_gating", test_regime_b_halfwave_gating),
        ("batched_causal_encode_parity", test_batched_causal_encode_parity),
        ("refiner_auto_batch_runner", test_refiner_auto_batch_runner),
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

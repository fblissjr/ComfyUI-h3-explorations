#!/usr/bin/env python3
"""Offline CPU verification for mid-layer Qwen3-VL (`L15..L36`) steering (`steering/midlayer.py`).

Checks:
  1. `.safetensors` save/load/metadata round-trip and layer windowing (`layer_deltas`).
  2. `resolve_midlayer_row_mask`: Row 0 bitwise 0.0x, vision tokens (`tags == 0`) untouched,
     `retention_analysis:` excluded under `scene_only`, `<d>...</d>` and `(S1)` protected
     when `protect_dialogue=True`, and `soundscape_only` isolation.
  3. `apply_midlayer_to_clip`: non-destructive clone, `clone()` preservation, multi-vector
     chaining on a mock 50-layer encoder, bitwise Row-0 & `<d>` invariance, dim-mismatch guard.
  4. `condition_prompt_midlayer_context`: split-cached `ref2va` suffix mask slicing.
  5. `MiniMaxH3SteerEncoder`: schema transparency (zero `advanced=True`) and bypass path.
"""

from __future__ import annotations

import sys
import tempfile
import types
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO / "bench") not in sys.path:
    sys.path.insert(0, str(REPO / "bench"))

from _lib import bootstrap

bootstrap(cpu=True)

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import torch
import torch.nn as nn

import h3_spans
from steering import midlayer as ml


class _IdentityLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor):
        return (x.clone(), None)


class _FakeTransformer(nn.Module):
    def __init__(self, depth: int = 50) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_IdentityLayer() for _ in range(depth)])
        self.last_token_tags: torch.Tensor | None = None


class _FakeClip:
    def __init__(self, tokenizer, hidden_dim: int = 16, depth: int = 50) -> None:
        self.tokenizer = tokenizer
        self.hidden_dim = hidden_dim
        self.transformer = _FakeTransformer(depth=depth)
        self.cond_stage_model = types.SimpleNamespace(
            qwen3vl_32b=types.SimpleNamespace(transformer=self.transformer)
        )
        self.last_layer_outputs: dict[int, torch.Tensor] = {}

    def clone(self):
        c = _FakeClip(self.tokenizer, hidden_dim=self.hidden_dim, depth=len(self.transformer.model.layers))
        c.transformer = self.transformer
        c.cond_stage_model = self.cond_stage_model
        return c

    def encode_from_tokens(self, tokens, return_pooled=False, return_dict=False):
        entries = tokens["qwen3vl_32b"][0]
        seq_len = len(entries)
        self.transformer.last_token_tags = torch.ones((seq_len,), dtype=torch.long)
        x = torch.arange(seq_len * self.hidden_dim, dtype=torch.float32).reshape(1, seq_len, self.hidden_dim) / 100.0
        for idx, layer in enumerate(self.transformer.model.layers):
            out = layer(x)
            x = out[0] if isinstance(out, tuple) else out
            self.last_layer_outputs[idx + 1] = x.detach().clone()
        if return_dict:
            return {"cond": x, "pooled_output": None}
        if return_pooled:
            return x, None
        return x


def _make_dummy_vec(name: str, hidden_dim: int = 16, fill_idx: int = 0, target: str = "scene_only") -> ml.MidLayerVector:
    layers = ml.MIDLAYER_DEFAULT_LAYERS
    u_hat = torch.zeros((len(layers), hidden_dim), dtype=torch.float32)
    u_hat[:, fill_idx] = 1.0
    body_norm = torch.full((len(layers),), 10.0, dtype=torch.float32)
    raw_norm = torch.full((len(layers),), 2.5, dtype=torch.float32)
    mu50 = torch.zeros((hidden_dim,), dtype=torch.float32)
    mu50[fill_idx] = 1.0
    return ml.MidLayerVector(
        name=name,
        layers=layers,
        u_hat=u_hat,
        body_norm=body_norm,
        raw_norm=raw_norm,
        mu50=mu50,
        body_frac_per_layer=0.039,
        metadata={
            "name": name,
            "quality": f"test {name}",
            "routing": {
                "bus": "audio" if target == "soundscape_only" else "look",
                "target": target,
                "families": ["fl2va", "ref2va", "h3_image", "qwen3vl"],
                "default_strength": 1.0,
            },
        },
    )


def main() -> int:
    import comfy.text_encoders.minimax as mm

    tok = mm.MiniMaxH3Tokenizer()

    # 1. Round-trip save/load + metadata + layer windowing
    with tempfile.TemporaryDirectory(prefix="h3_midlayer_test_") as td:
        td_path = Path(td)
        p1 = td_path / f"test_clay{ml.MIDLAYER_SUFFIX}"
        p2 = td_path / f"test_rain{ml.MIDLAYER_SUFFIX}"
        v1 = _make_dummy_vec("test_clay", hidden_dim=16, fill_idx=0, target="scene_only")
        v2 = _make_dummy_vec("test_rain", hidden_dim=16, fill_idx=1, target="soundscape_only")
        ml.save_midlayer_vector(p1, v1)
        ml.save_midlayer_vector(p2, v2)

        loaded = ml.load_midlayer_vector(p1)
        assert loaded.name == "test_clay", loaded.name
        assert loaded.layers == ml.MIDLAYER_DEFAULT_LAYERS
        assert torch.allclose(loaded.u_hat, v1.u_hat)
        assert torch.allclose(loaded.body_norm, v1.body_norm)
        assert loaded.default_target() == "scene_only"
        meta_hdr = ml.read_midlayer_metadata(p2)
        assert meta_hdr["routing"]["target"] == "soundscape_only"
        assert ml.midlayer_stem_from_path(f"midlayer/test_clay{ml.MIDLAYER_SUFFIX}") == "test_clay"
        assert ml.is_midlayer_vector_ref(f"midlayer/test_clay{ml.MIDLAYER_SUFFIX}")
        assert not ml.is_midlayer_vector_ref("bank/claymation_stopmotion__fl2va__pika.safetensors")

        deltas_sub = loaded.layer_deltas(1.0, start_layer=20, end_layer=22)
        assert sorted(deltas_sub.keys()) == [20, 21, 22]
        expected_val = 1.0 * 0.039 * 10.0
        assert abs(float(deltas_sub[20][0].item()) - expected_val) < 1e-6

        # 2. Row mask invariants on T2VA with <d> dialogue + overall_soundscape
        t2va_prompt = (
            "integrated_multimodal_description: [Shot 1] A clerk stands behind a stone pier kiosk. "
            "She (S1) says clearly: <d>[English] Leave the second crate beside the pier.</d> "
            "Her lips close.\n\n"
            "overall_soundscape: Harbour waves lap gently against wooden pilings.\n\n"
            "non_diegetic_music: N/A"
        )
        t2va_tokens = tok.tokenize_with_weights(t2va_prompt)
        entries = t2va_tokens["qwen3vl_32b"][0]
        tags = torch.ones((len(entries),), dtype=torch.long)

        hf_tok = h3_spans.unwrap_hf_tokenizer(tok)
        sm = h3_spans.spans([e[0] for e in entries], tags, decode=lambda ids: hf_tok.decode(ids, skip_special_tokens=False))
        assert int(sm["dialogue"].sum().item()) > 0, "expected dialogue tokens"

        m_scene = ml.resolve_midlayer_row_mask(entries, tags, tok, target="scene_only", protect_dialogue=True)
        m_snd = ml.resolve_midlayer_row_mask(entries, tags, tok, target="soundscape_only", protect_dialogue=True)
        m_all_prot = ml.resolve_midlayer_row_mask(entries, tags, tok, target="all_text", protect_dialogue=True)
        m_all_unprot = ml.resolve_midlayer_row_mask(entries, tags, tok, target="all_text", protect_dialogue=False)

        assert not bool(m_scene[0].item()), "Row 0 must be False"
        assert not bool(m_all_unprot[0].item()), "Row 0 must be False even on all_text unprotected"
        assert int((m_scene & sm["dialogue"]).sum().item()) == 0, "scene_only must protect <d>"
        assert int((m_all_prot & sm["dialogue"]).sum().item()) == 0, "all_text + protect_dialogue must protect <d>"
        assert int((m_all_unprot & sm["dialogue"]).sum().item()) > 0, "all_text + protect_dialogue=False should include <d>"
        assert int(m_snd.sum().item()) > 0, "soundscape_only must select overall_soundscape tokens"
        assert int((m_snd & m_scene).sum().item()) == 0, "soundscape_only and scene_only should be disjoint on sectioned T2VA"

        # 3. Mock 50-layer CLIP chaining + clone preservation + bitwise Row-0 & <d> invariance
        base_clip = _FakeClip(tok, hidden_dim=16, depth=50)
        base_out = base_clip.encode_from_tokens(t2va_tokens)

        steered_1 = ml.apply_midlayer_to_clip(
            base_clip,
            ml.MidLayerSteerSpec(vector=str(p1), strength=1.0, target="auto", start_layer=15, end_layer=36, protect_dialogue=True),
        )
        steered_2 = ml.apply_midlayer_to_clip(
            steered_1,
            ml.MidLayerSteerSpec(vector=str(p2), strength=0.5, target="auto", start_layer=15, end_layer=36, protect_dialogue=True),
        )
        steered_2_clone = steered_2.clone()
        assert len(ml.get_clip_midlayer_specs(base_clip)) == 0, "base_clip must remain untouched"
        assert len(ml.get_clip_midlayer_specs(steered_2_clone)) == 2, "clone() must preserve stacked specs"

        out_base_again = base_clip.encode_from_tokens(t2va_tokens)
        assert torch.equal(base_out, out_base_again), "base_clip encode must stay bitwise identical"

        out_steered = steered_2_clone.encode_from_tokens(t2va_tokens)
        # Row 0 bitwise unchanged
        assert torch.equal(out_steered[:, 0, :], base_out[:, 0, :]), "Row 0 drifted!"
        # Dialogue rows bitwise unchanged
        assert torch.equal(out_steered[:, sm["dialogue"], :], base_out[:, sm["dialogue"], :]), "<d> rows drifted!"
        # Scene rows shifted on channel 0 by 22 layers * 0.39 = 8.58, channel 1 untouched
        scene_diff = (out_steered[0, m_scene, :] - base_out[0, m_scene, :])
        assert torch.allclose(scene_diff[:, 0], torch.full_like(scene_diff[:, 0], 22 * 0.39), atol=1e-4)
        assert torch.allclose(scene_diff[:, 1], torch.zeros_like(scene_diff[:, 1]), atol=1e-6)
        # Soundscape rows shifted on channel 1 by 22 layers * 0.5 * 0.39 = 4.29, channel 0 untouched
        snd_diff = (out_steered[0, m_snd, :] - base_out[0, m_snd, :])
        assert torch.allclose(snd_diff[:, 1], torch.full_like(snd_diff[:, 1], 22 * 0.5 * 0.39), atol=1e-4)
        assert torch.allclose(snd_diff[:, 0], torch.zeros_like(snd_diff[:, 0]), atol=1e-6)

        # Dim mismatch guard
        bad_clip = _FakeClip(tok, hidden_dim=8, depth=50)
        bad_steered = ml.apply_midlayer_to_clip(
            bad_clip,
            ml.MidLayerSteerSpec(vector=str(p1), strength=1.0),
        )
        try:
            bad_steered.encode_from_tokens(t2va_tokens)
            raise AssertionError("expected ValueError on hidden_dim mismatch")
        except ValueError as exc:
            assert "hidden_dim" in str(exc)

        # 4. Split-cached condition_prompt suffix masking
        prefix_len = 5
        full_tags = torch.cat([torch.zeros((prefix_len,), dtype=torch.long), tags], dim=0)
        fake_prefix_entries = [
            (h3_spans.VISION_START, 1.0),
            ({"type": "image"}, 1.0),
            (h3_spans.VISION_END, 1.0),
        ]
        full_tokens = {"qwen3vl_32b": [fake_prefix_entries + list(entries)]}
        with ml.condition_prompt_midlayer_context(steered_1, full_tokens, full_tags, prefix_len, len(entries)):
            x_suf = torch.zeros((1, len(entries), 16), dtype=torch.float32)
            for layer in steered_1.transformer.model.layers:
                x_suf = layer(x_suf)[0]
        # Dialogue rows in suffix must stay 0.0
        assert float(x_suf[0, sm["dialogue"], :].abs().max().item()) == 0.0
        # Visual prose rows in suffix (excluding Row 0 of prompt if it was a section header anyway) must be shifted
        assert float(x_suf[0, m_scene, 0].abs().min().item()) > 8.0

        # 5. Schema transparency + bypass + _diff_span_no_row0 check
        ma, mb = ml._diff_span_no_row0([10, 20, 30, 40], [10, 20, 99, 40])
        assert ma.tolist() == [False, False, True, False], ma.tolist()
        assert mb.tolist() == [False, False, True, False], mb.tolist()
        ma0, mb0 = ml._diff_span_no_row0([10, 20, 30], [99, 88, 30])
        assert not bool(ma0[0].item()) and not bool(mb0[0].item()), "Row 0 must be excluded when body diffs exist"

        schema = ml.MiniMaxH3SteerEncoder.define_schema()
        assert schema.node_id == "MiniMaxH3SteerEncoder"
        for inp in schema.inputs:
            assert not getattr(inp, "advanced", False), f"input {inp.id} must not set advanced=True"
        assert [inp.id for inp in schema.inputs][-2:] == ["layer_weighting", "erasure_strength"]
        bypass_clip, bypass_info = ml.MiniMaxH3SteerEncoder.execute(base_clip, vector="none", strength=1.0).args
        assert bypass_clip is base_clip
        assert "bypassed" in bypass_info

        # 6. Steering v3: SNR water-filling, v2 save/load round-trip, stratified Pole-A erasure contraction,
        #    erasure_strength=0.0 & negative-strength bypass, Peer-ROS protection, smooth stacking knee,
        #    and Row-0 / <d> bitwise invariance under erasure.
        cos_skew = [0.05] * 6 + [0.95] * 6 + [0.35] * 10
        w_snr = ml._compute_snr_layer_weights(cos_skew, gamma=1.5, max_weight=2.0)
        assert w_snr.shape == (22,), w_snr.shape
        assert abs(float(w_snr.mean().item()) - 1.0) < 1e-4, float(w_snr.mean().item())
        assert float(w_snr.max().item()) <= 2.0 + 1e-4, float(w_snr.max().item())
        assert float(w_snr.min().item()) >= 0.0

        anchors = ml._select_stratified_anchor_layers(ml.MIDLAYER_DEFAULT_LAYERS, cos_skew, k=6)
        assert len(anchors) == 6 and anchors[0] >= 15 and anchors[-1] <= 36

        # Build Contrastive-PCA erasure on synthetic centered spans
        gen = torch.Generator(device="cpu").manual_seed(20261217)
        a_c = torch.zeros((16, 16), dtype=torch.float64)
        b_c = torch.zeros((16, 16), dtype=torch.float64)
        a_c[:, 2] = torch.linspace(-3.0, 3.0, 16)
        a_c[:, 3] = torch.randn((16,), generator=gen, dtype=torch.float64) * 0.5
        b_c[:, 3] = torch.randn((16,), generator=gen, dtype=torch.float64) * 0.5
        hold_b = torch.zeros((1, 16), dtype=torch.float64)
        hold_b[0, 3] = 1.0
        er_out = ml._build_midlayer_layer_erasure(a_c, b_c, hold_basis_l=hold_b, max_rank=4, ridge_rel=0.15, contrastive_alpha=0.5)
        assert er_out is not None
        vr_syn, diag_syn = er_out
        assert abs(float(vr_syn[0, 3].item())) < 1e-4, "Hold basis dim 3 must stay projected out of vr"
        assert float(vr_syn[0, 2].abs().item()) > 0.9, f"Expected Pole-A dim 2 to dominate, got {vr_syn[0]}"
        assert 0.0 < float(diag_syn[0].item()) <= 1.0

        # Build v3 MidLayerVector and save/load round-trip
        vr_stack = torch.zeros((6, 4, 16), dtype=torch.float32)
        diag_stack = torch.zeros((6, 4), dtype=torch.float32)
        for k_i in range(6):
            vr_stack[k_i, 0, 2] = 1.0  # erases Pole-A dim 2
            diag_stack[k_i, 0] = 0.85
        u_hat_v3 = torch.zeros((22, 16), dtype=torch.float32)
        u_hat_v3[:, 0] = 1.0
        v3_look = ml.MidLayerVector(
            name="test_v3_look",
            layers=ml.MIDLAYER_DEFAULT_LAYERS,
            u_hat=u_hat_v3,
            body_norm=torch.full((22,), 10.0, dtype=torch.float32),
            raw_norm=torch.full((22,), 2.0, dtype=torch.float32),
            mu50=torch.zeros((16,), dtype=torch.float32),
            body_frac_per_layer=0.039,
            metadata={"name": "test_v3_look", "routing": {"bus": "look", "target": "scene_only", "families": ["fl2va", "ref2va", "h3_image", "qwen3vl"]}},
            layer_weight=w_snr,
            layer_pair_cos=torch.tensor(cos_skew, dtype=torch.float32),
            erasure_layers=anchors,
            erasure_vr=vr_stack,
            erasure_diag=diag_stack,
        )
        p3 = td_path / f"test_v3_look{ml.MIDLAYER_SUFFIX}"
        ml.save_midlayer_vector(p3, v3_look)
        v3_loaded = ml.load_midlayer_vector(p3)
        assert v3_loaded.metadata.get("format") == ml.MIDLAYER_FORMAT_VERSION
        assert v3_loaded.layer_weight is not None and torch.allclose(v3_loaded.layer_weight, w_snr)
        assert v3_loaded.erasure_layers == anchors and v3_loaded.erasure_vr is not None
        deltas_snr = v3_loaded.layer_deltas(1.0, layer_weighting="snr")
        deltas_flat = v3_loaded.layer_deltas(1.0, layer_weighting="flat")
        assert abs(float(deltas_snr[22][0].item()) - float(w_snr[7].item()) * 0.39) < 1e-5
        assert abs(float(deltas_flat[22][0].item()) - 0.39) < 1e-5

        # Erasure contraction + erasure_strength=0.0 equivalence + Row-0 / <d> invariance
        c_v3_add = ml.apply_midlayer_to_clip(
            base_clip,
            ml.MidLayerSteerSpec(vector=str(p3), strength=1.0, target="scene_only", layer_weighting="snr", erasure_strength=0.0),
        )
        c_v3_erase = ml.apply_midlayer_to_clip(
            base_clip,
            ml.MidLayerSteerSpec(vector=str(p3), strength=1.0, target="scene_only", layer_weighting="snr", erasure_strength=0.5),
        )
        c_v3_neg = ml.apply_midlayer_to_clip(
            base_clip,
            ml.MidLayerSteerSpec(vector=str(p3), strength=-1.0, target="scene_only", layer_weighting="snr", erasure_strength=0.5),
        )
        c_v3_neg_noer = ml.apply_midlayer_to_clip(
            base_clip,
            ml.MidLayerSteerSpec(vector=str(p3), strength=-1.0, target="scene_only", layer_weighting="snr", erasure_strength=0.0),
        )
        out_add = c_v3_add.encode_from_tokens(t2va_tokens)
        out_erase = c_v3_erase.encode_from_tokens(t2va_tokens)
        out_neg = c_v3_neg.encode_from_tokens(t2va_tokens)
        out_neg_noer = c_v3_neg_noer.encode_from_tokens(t2va_tokens)
        assert torch.equal(out_neg, out_neg_noer), "Negative strength must switch Pole-A erasure cleanly off"
        assert torch.equal(out_erase[:, 0, :], base_out[:, 0, :]), "Row 0 must remain bitwise unchanged with v3 erasure"
        assert torch.equal(out_erase[:, sm["dialogue"], :], base_out[:, sm["dialogue"], :]), "<d> rows must remain bitwise unchanged with v3 erasure"
        # Centered variance along Pole-A dim 2 shrinks strictly under erasure vs add-only
        c_add_2 = out_add[0, m_scene, 2] - out_add[0, m_scene, 2].mean()
        c_er_2 = out_erase[0, m_scene, 2] - out_erase[0, m_scene, 2].mean()
        assert float(c_er_2.norm().item()) < float(c_add_2.norm().item()), "Pole-A dim 2 variance must contract under erasure"

        # Peer-ROS + smooth stacking knee when two distinct vectors hit the SAME scene_only tokens:
        # Vector B steers along dim 2 (`u_hat[:, 2] = 1`), Vector A's eraser lies on dim 2!
        # Under Peer-ROS, Vector A must NOT erase Vector B's target direction (dim 2 contraction disappears or attenuates).
        u_hat_peer = torch.zeros((22, 16), dtype=torch.float32)
        u_hat_peer[:, 2] = 1.0
        v3_peer = ml.MidLayerVector(
            name="test_v3_peer",
            layers=ml.MIDLAYER_DEFAULT_LAYERS,
            u_hat=u_hat_peer,
            body_norm=torch.full((22,), 10.0, dtype=torch.float32),
            raw_norm=torch.full((22,), 2.0, dtype=torch.float32),
            mu50=None,
            body_frac_per_layer=0.039,
            metadata={"name": "test_v3_peer", "routing": {"bus": "look", "target": "scene_only", "families": ["fl2va", "ref2va", "h3_image", "qwen3vl"]}},
        )
        p_peer = td_path / f"test_v3_peer{ml.MIDLAYER_SUFFIX}"
        ml.save_midlayer_vector(p_peer, v3_peer)
        c_stack = ml.apply_midlayer_to_clip(
            c_v3_erase,
            ml.MidLayerSteerSpec(vector=str(p_peer), strength=1.5, target="scene_only", layer_weighting="flat", erasure_strength=0.0),
        )
        out_stack = c_stack.encode_from_tokens(t2va_tokens)
        c_st_2 = out_stack[0, m_scene, 2] - out_stack[0, m_scene, 2].mean()
        # With Peer-ROS protecting dim 2, variance on dim 2 matches un-erased baseline
        c_base_2 = base_out[0, m_scene, 2] - base_out[0, m_scene, 2].mean()
        assert torch.allclose(c_st_2, c_base_2, atol=1e-4), "Peer-ROS must protect peer direction dim 2 from erasure"

        # 7. Pure Pole-A erasure (strength=0.0, erasure_strength=0.6) & automatic push-to-push Peer-ROS
        c_pure_eraser = ml.apply_midlayer_to_clip(
            base_clip,
            ml.MidLayerSteerSpec(
                vector=str(p3), strength=0.0, target="scene_only",
                layer_weighting="snr", erasure_strength=0.6,
            ),
        )
        out_pure_er = c_pure_eraser.encode_from_tokens(t2va_tokens)
        assert torch.allclose(out_pure_er[0, m_scene, 0], base_out[0, m_scene, 0], atol=1e-5), (
            "Pure Pole-A erasure (strength=0.0) must apply zero additive push on channel 0"
        )
        c_re_2 = out_pure_er[0, m_scene, 2] - out_pure_er[0, m_scene, 2].mean()
        assert float(c_re_2.norm().item()) < float(c_base_2.norm().item()), (
            "Pure Pole-A erasure must contract Pole-A dim 2 even at strength=0.0"
        )

        # Active push peer (p_peer, strength=1.0) protects dim 2 from pure eraser via automatic Peer-ROS
        c_peer_ros = ml.apply_midlayer_to_clip(
            c_pure_eraser,
            ml.MidLayerSteerSpec(
                vector=str(p_peer), strength=1.0, target="scene_only",
                layer_weighting="flat", erasure_strength=0.0,
            ),
        )
        out_peer_ros = c_peer_ros.encode_from_tokens(t2va_tokens)
        c_rh_2 = out_peer_ros[0, m_scene, 2] - out_peer_ros[0, m_scene, 2].mean()
        assert torch.allclose(c_rh_2, c_base_2, atol=1e-4), (
            "Active push peer must protect its direction from pure erasers via automatic Peer-ROS"
        )

        # 8. Overlapping non-identical masks (`scene_only` + `description_only`) unify cleanly via equivalence classes
        u_hat_desc = torch.zeros((22, 16), dtype=torch.float32)
        u_hat_desc[:, 4] = 1.0
        v3_desc = ml.MidLayerVector(
            name="test_v3_desc_overlap",
            layers=ml.MIDLAYER_DEFAULT_LAYERS,
            u_hat=u_hat_desc,
            body_norm=torch.full((22,), 10.0, dtype=torch.float32),
            raw_norm=torch.full((22,), 2.0, dtype=torch.float32),
            mu50=None,
            body_frac_per_layer=0.039,
            metadata={"name": "test_v3_desc_overlap", "routing": {"bus": "motion", "target": "description_only", "families": ["video"]}},
            erasure_layers=anchors,
            erasure_vr=vr_stack,
            erasure_diag=diag_stack,
        )
        p_desc = td_path / f"test_v3_desc_overlap{ml.MIDLAYER_SUFFIX}"
        ml.save_midlayer_vector(p_desc, v3_desc)
        ref_sec_prompt = (
            "subject_definitions: Bright brass lantern beside oak door.\n\n"
            "detailed_description: [Shot 1] The brass lantern sways gently above dark cobbles.\n\n"
            "overall_soundscape: Distant harbor foghorn echoes."
        )
        ref_toks = tok.tokenize_with_weights(ref_sec_prompt)
        ref_entries = ref_toks["qwen3vl_32b"][0]
        ref_tags = torch.ones((len(ref_entries),), dtype=torch.long)
        m_sc_r = ml.resolve_midlayer_row_mask(ref_entries, ref_tags, tok, target="scene_only")
        m_ds_r = ml.resolve_midlayer_row_mask(ref_entries, ref_tags, tok, target="description_only")
        assert bool((m_sc_r & ~m_ds_r).any()) and bool((m_sc_r & m_ds_r).any()), "expected partial overlap"
        c_overlap = ml.apply_midlayer_to_clip(
            ml.apply_midlayer_to_clip(
                base_clip,
                ml.MidLayerSteerSpec(vector=str(p3), strength=1.0, target="scene_only", erasure_strength=0.6),
            ),
            ml.MidLayerSteerSpec(vector=str(p_desc), strength=1.0, target="description_only", erasure_strength=0.6),
        )
        out_ov = c_overlap.encode_from_tokens(ref_toks)
        assert out_ov.shape[1] == len(ref_entries) and bool(torch.isfinite(out_ov).all())

        # 9. SNR stacking knee must not crush a peak-SNR (2.0x) layer below solo push
        w_peak = torch.ones((22,), dtype=torch.float32)
        w_peak[0] = 2.0  # L15 peak
        v_peak_a = ml.MidLayerVector(
            name="peak_a", layers=ml.MIDLAYER_DEFAULT_LAYERS, u_hat=u_hat_v3,
            body_norm=torch.full((22,), 10.0, dtype=torch.float32),
            raw_norm=torch.full((22,), 2.0, dtype=torch.float32),
            mu50=None, body_frac_per_layer=0.039, metadata={}, layer_weight=w_peak,
        )
        v_peak_b = ml.MidLayerVector(
            name="peak_b", layers=ml.MIDLAYER_DEFAULT_LAYERS, u_hat=u_hat_desc,
            body_norm=torch.full((22,), 10.0, dtype=torch.float32),
            raw_norm=torch.full((22,), 2.0, dtype=torch.float32),
            mu50=None, body_frac_per_layer=0.039, metadata={}, layer_weight=w_peak,
        )
        p_pa = td_path / f"peak_a{ml.MIDLAYER_SUFFIX}"
        p_pb = td_path / f"peak_b{ml.MIDLAYER_SUFFIX}"
        ml.save_midlayer_vector(p_pa, v_peak_a)
        ml.save_midlayer_vector(p_pb, v_peak_b)
        solo_pa = ml.apply_midlayer_to_clip(
            base_clip,
            ml.MidLayerSteerSpec(vector=str(p_pa), strength=1.0, start_layer=15, end_layer=15, layer_weighting="snr", erasure_strength=0.0),
        ).encode_from_tokens(t2va_tokens)
        pair_pab = ml.apply_midlayer_to_clip(
            ml.apply_midlayer_to_clip(
                base_clip,
                ml.MidLayerSteerSpec(vector=str(p_pa), strength=1.0, start_layer=15, end_layer=15, layer_weighting="snr", erasure_strength=0.0),
            ),
            ml.MidLayerSteerSpec(vector=str(p_pb), strength=1.0, start_layer=15, end_layer=15, layer_weighting="snr", erasure_strength=0.0),
        ).encode_from_tokens(t2va_tokens)
        solo_push_0 = float((solo_pa[0, m_scene, 0] - base_out[0, m_scene, 0]).mean().item())
        pair_push_0 = float((pair_pab[0, m_scene, 0] - base_out[0, m_scene, 0]).mean().item())
        assert pair_push_0 >= solo_push_0 - 1e-4, f"SNR peak layer crushed on stack: {pair_push_0} < {solo_push_0}"

        # 10. Canonical family normalization & multi-root discovery
        from steering import constants as _sc
        assert _sc.normalize_families(["t2va", "fl2va", "ref2va", "h3_image"]) == ("video", "h3_image")
        assert _sc.normalize_families(["video"]) == ("video",)
        assert _sc.family_matches(["fl2va"], "t2va") is True

        # 11. look_only / after_dialogue targets
        m_look = ml.resolve_midlayer_row_mask(ref_entries, ref_tags, tok, target="look_only")
        m_after = ml.resolve_midlayer_row_mask(entries, tags, tok, target="after_dialogue")
        assert bool(m_look.any()) and bool(m_after.any())
        assert int((m_after & sm["dialogue"]).sum().item()) == 0

        # 12. Tracked TOML bank integrity, 3-bus/canonical-families contract, zero _retired overlap
        from steering import data as _sd

        toml_dir = REPO / "prompt_bank" / "control_vectors"
        retired_dir = toml_dir / "_retired"
        bank_dir = REPO / "prompt_bank"
        active_tomls = sorted(p for p in toml_dir.glob("*.toml") if not p.name.startswith((".", "_")))
        assert len(active_tomls) >= 200, f"expected >= 200 tracked TOMLs, found {len(active_tomls)}"
        if retired_dir.is_dir():
            overlap = sorted({p.stem for p in active_tomls} & {p.stem for p in retired_dir.glob("*.toml")})
            assert not overlap, f"overlap between active TOMLs and _retired/: {overlap}"
        for tp in active_tomls:
            ps = _sd.load_pairs(tp, bank_dir=bank_dir)
            warns = _sd.lint_pair_set(ps)
            assert not warns, f"{tp.name} lint warnings: {warns}"
            assert ps.routing is not None, f"{tp.name}: missing [routing]"
            assert ps.routing.bus in _sc.STEER_BUSES, f"{tp.name}: bad bus {ps.routing.bus!r}"
            assert set(ps.routing.families) <= set(_sc.CANONICAL_FAMILIES), f"{tp.name}: bad families {ps.routing.families!r}"
            rt_resolved = _sd.resolve_vector_routing(ps.name, toml_dirs=(toml_dir,))
            assert rt_resolved.bus == ps.routing.bus and rt_resolved.target == ps.routing.target

    print(f"PASS: check_midlayer_steering (all 12 checks passed; {len(active_tomls)} tracked TOMLs verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

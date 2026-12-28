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

import argparse
import json
import os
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
    sys.path.append(str(REPO))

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


def _extra_dirs_from_env(key: str) -> list[Path]:
    """Existing dirs named in `key` (`os.pathsep`/comma-separated, repo-relative allowed) after `h3.env` loads."""
    from workflows import h3_env

    h3_env.load()
    out: list[Path] = []
    for chunk in str(os.environ.get(key) or "").split(os.pathsep):
        for part in chunk.split(","):
            s = part.strip()
            if not s:
                continue
            p = Path(s).expanduser()
            p = (p if p.is_absolute() else REPO / p).resolve()
            if p.is_dir() and p not in out:
                out.append(p)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline CPU verification for mid-layer Qwen3-VL steering & vector bank lint.")
    parser.add_argument(
        "--include-extra",
        action="store_true",
        help="Also lint the control-vector TOMLs in the dirs named by H3_EXTRA_CV_DIRS (h3.env or environment).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="No-op alias (strict hard-fail on bank-wide TOML/safetensors debt checks is now the default).",
    )
    parser.add_argument(
        "--warn-only",
        action="store_true",
        help="Report bank-wide TOML/safetensors debt checks (TQ-1, TQ-7, TQ-8, TQ-9, TQ-10, TQ-12) as warnings instead of hard-failing.",
    )
    parser.add_argument(
        "--strict-warnings",
        action="store_true",
        help="Also hard-fail on TQ-15 50%%-59%% Pole-A soft warnings (unless --warn-only is set).",
    )
    cli_args = parser.parse_args(argv)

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
        assert [inp.id for inp in schema.inputs][-3:] == ["layer_weighting", "erasure_strength", "span_text"]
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
        active_pair_sets: list[_sd.PairSet] = []
        for tp in active_tomls:
            ps = _sd.load_pairs(tp, bank_dir=bank_dir)
            warns = _sd.lint_pair_set(ps)
            assert not warns, f"{tp.name} lint warnings: {warns}"
            assert ps.routing is not None, f"{tp.name}: missing [routing]"
            assert ps.routing.bus in _sc.STEER_BUSES, f"{tp.name}: bad bus {ps.routing.bus!r}"
            assert set(ps.routing.families) <= set(_sc.CANONICAL_FAMILIES), f"{tp.name}: bad families {ps.routing.families!r}"
            rt_resolved = _sd.resolve_vector_routing(ps.name, toml_dirs=(toml_dir,))
            assert rt_resolved.bus == ps.routing.bus and rt_resolved.target == ps.routing.target
            active_pair_sets.append(ps)

        extra_toml_count = 0
        if cli_args.include_extra:
            seen_stems = {ps.name for ps in active_pair_sets}
            for extra_cv_root in _extra_dirs_from_env("H3_EXTRA_CV_DIRS"):
                extra_tomls = sorted(p for p in extra_cv_root.glob("*.toml") if not p.name.startswith((".", "_")))
                for tp in extra_tomls:
                    ps = _sd.load_pairs(tp, bank_dir=bank_dir)
                    assert ps.name not in seen_stems, f"duplicate stem across tracked/extra banks: {ps.name!r}"
                    seen_stems.add(ps.name)
                    warns = _sd.lint_pair_set(ps)
                    assert not warns, f"{tp.name} lint warnings: {warns}"
                    assert ps.routing is not None, f"{tp.name}: missing [routing]"
                    assert ps.routing.bus in _sc.STEER_BUSES, f"{tp.name}: bad bus {ps.routing.bus!r}"
                    active_pair_sets.append(ps)
                    extra_toml_count += 1

        # 13. Regression checks for Steering v3 engine, data, CLI, X-Ray, workflow builder, and edit_guidance_arms
        import contextlib
        import io
        import os

        # 13a. _read_routing_from_safetensors unwraps h3_midlayer_json + H3_EXTRA_CV_DIRS + canonical infer_routing_from_pairs
        st_rt = _sd._read_routing_from_safetensors(p2)
        assert st_rt is not None and st_rt.bus == "audio" and st_rt.target == "soundscape_only", st_rt
        st_rt_resolved = _sd.resolve_vector_routing(p2, toml_dirs=())
        assert st_rt_resolved.bus == "audio" and st_rt_resolved.target == "soundscape_only", st_rt_resolved

        extra_cv_dir = td_path / "extra_cv_tomls"
        extra_cv_dir.mkdir(parents=True, exist_ok=True)
        (extra_cv_dir / "custom_env_audio.toml").write_text(
            """[vector]
name = "custom_env_audio"
quality = "test env discovery"
a_side = "dry silence"
b_side = "metallic resonant echo"
mode = "t2va"
frame = "scene"

[routing]
bus = "audio"
regime = "a"
target = "soundscape_only"
streams = "audio_only"
block_band = "all"
needs_ref_release = false
families = ["video"]
default_strength = 1.25

[[pair]]
a = "integrated_multimodal_description: [Shot 1] Static shot of a hall.\\n\\noverall_soundscape: Quiet room.\\n\\nnon_diegetic_music: N/A"
b = "integrated_multimodal_description: [Shot 1] Static shot of a hall.\\n\\noverall_soundscape: Metallic resonant echo.\\n\\nnon_diegetic_music: N/A"
""",
            encoding="utf-8",
        )
        prev_extra_cv = os.environ.get("H3_EXTRA_CV_DIRS")
        try:
            os.environ["H3_EXTRA_CV_DIRS"] = f"{td_path / 'nonexistent'},{extra_cv_dir}"
            env_rt = _sd.resolve_vector_routing("custom_env_audio")
            assert env_rt.bus == "audio" and env_rt.target == "soundscape_only" and env_rt.default_strength == 1.25, env_rt
        finally:
            if prev_extra_cv is None:
                os.environ.pop("H3_EXTRA_CV_DIRS", None)
            else:
                os.environ["H3_EXTRA_CV_DIRS"] = prev_extra_cv

        inferred_vis = _sd.infer_routing_from_pairs(
            [{"a": "integrated_multimodal_description: [Shot 1] Bright sunny park.", "b": "integrated_multimodal_description: [Shot 1] Dark rainy alley."}],
            name="test_visual_concept",
        )
        assert inferred_vis.families == _sc.CANONICAL_FAMILIES, inferred_vis.families
        inferred_aud = _sd.infer_routing_from_pairs(
            [
                {
                    "a": "integrated_multimodal_description: [Shot 1] Static room.\n\noverall_soundscape: Quiet room.",
                    "b": "integrated_multimodal_description: [Shot 1] Static room.\n\noverall_soundscape: Heavy thunder.",
                }
            ],
            name="test_audio_concept",
        )
        assert inferred_aud.families == ("video",), inferred_aud.families

        # 13b. MidLayerVector.default_target preserves look_only & after_dialogue; execute guards erasure_strength=None & negative strength telemetry
        v_look_only = _make_dummy_vec("test_look_only", hidden_dim=16, fill_idx=0, target="look_only")
        v_after_dlg = _make_dummy_vec("test_after_dlg", hidden_dim=16, fill_idx=0, target="after_dialogue")
        assert v_look_only.default_target() == "look_only"
        assert v_after_dlg.default_target() == "after_dialogue"

        _c_none_er, info_none_er = ml.MiniMaxH3SteerEncoder.execute(
            base_clip, vector=str(p3), strength=1.0, erasure_strength=None
        ).args
        assert f"erasure={ml.MIDLAYER_ERASURE_DEFAULT_STRENGTH:.2f}" in info_none_er, info_none_er
        _c_neg_er, info_neg_er = ml.MiniMaxH3SteerEncoder.execute(
            base_clip, vector=str(p3), strength=-1.0, erasure_strength=0.4
        ).args
        assert "erasure=0.00(disabled:neg_strength,req=0.40)" in info_neg_er, info_neg_er

        # 13b2. Append-only span_text input & zero-bleed disjoint multi-subject 1x span steering
        schema = ml.MiniMaxH3SteerEncoder.define_schema()
        input_names = [inp.id for inp in schema.inputs]
        assert input_names[-1] == "span_text", f"span_text must be appended last (Rule 5): {input_names}"
        assert ml.parse_span_phrases("crimson coat | yellow raincoat\ncrimson coat") == (
            "crimson coat",
            "yellow raincoat",
        )

        dual_prompt = (
            "integrated_multimodal_description: [Shot 1] Wide shot in a quiet courtyard. "
            "A woman in a long crimson wool coat walks past a man in a bright yellow raincoat. "
            '(S1) says <d>[English] Keep walking.</d>\n\n'
            "overall_soundscape: Crisp footsteps on cobblestone.\n\n"
            "non_diegetic_music: N/A"
        )
        dual_tokens = tok.tokenize_with_weights(dual_prompt)
        dual_entries = dual_tokens["qwen3vl_32b"][0]
        dual_tags = torch.ones((len(dual_entries),), dtype=torch.long)
        m_woman = ml.resolve_midlayer_row_mask(
            dual_entries, dual_tags, tok, target="scene_only", protect_dialogue=True,
            span_text="A woman in a long crimson wool coat",
        )
        m_man = ml.resolve_midlayer_row_mask(
            dual_entries, dual_tags, tok, target="scene_only", protect_dialogue=True,
            span_text="a man in a bright yellow raincoat",
        )
        m_both_pipe = ml.resolve_midlayer_row_mask(
            dual_entries, dual_tags, tok, target="scene_only", protect_dialogue=True,
            span_text="crimson wool coat | yellow raincoat",
        )
        m_miss = ml.resolve_midlayer_row_mask(
            dual_entries, dual_tags, tok, target="scene_only", protect_dialogue=True,
            span_text="nonexistent submarine phrase",
        )
        assert int(m_woman.sum().item()) > 0 and int(m_man.sum().item()) > 0
        assert not bool((m_woman & m_man).any().item()), "Woman and Man spans must be strictly disjoint"
        assert not bool(m_woman[0].item()) and not bool(m_man[0].item()), "Row 0 must remain False"
        assert int(m_both_pipe.sum().item()) > 0 and int(m_miss.sum().item()) == 0, (
            "Unmatched span_text must fail safe to 0 tokens rather than global steering"
        )
        # Disjoint dual-subject chaining steers Woman with p1 (dim 0) and Man with p_desc (dim 4) with zero cross-bleed
        dual_clip_w, info_w = ml.MiniMaxH3SteerEncoder.execute(
            base_clip, vector=str(p1), strength=1.5, target="scene_only",
            start_layer=15, end_layer=15, erasure_strength=0.0,
            span_text="A woman in a long crimson wool coat",
        ).args
        assert "span='A woman in a long crimson wool coat'" in info_w, info_w
        dual_clip_wm, info_wm = ml.MiniMaxH3SteerEncoder.execute(
            dual_clip_w, vector=str(p_desc), strength=1.5, target="scene_only",
            start_layer=15, end_layer=15, erasure_strength=0.0,
            span_text="a man in a bright yellow raincoat",
        ).args
        assert "stack=2" in info_wm and "span='a man in a bright yellow raincoat'" in info_wm, info_wm
        dual_base_out = base_clip.encode_from_tokens(dual_tokens)
        dual_out = dual_clip_wm.encode_from_tokens(dual_tokens)
        dual_diff = dual_out - dual_base_out
        dual_bg = ~(m_woman | m_man)
        assert float(dual_diff[0, m_woman, 0].abs().min().item()) > 0.5, "Woman span must receive vector A (dim 0)"
        assert float(dual_diff[0, m_woman, 4].abs().max().item()) == 0.0, "Woman span must have 0 bleed from vector B (dim 4)"
        assert float(dual_diff[0, m_man, 4].abs().min().item()) > 0.5, "Man span must receive vector B (dim 4)"
        assert float(dual_diff[0, m_man, 0].abs().max().item()) == 0.0, "Man span must have 0 bleed from vector A (dim 0)"
        assert float(dual_diff[0, dual_bg, :].abs().max().item()) == 0.0, "Background and dialogue tokens must remain untouched"

        # Split-cache condition_prompt_midlayer_context propagates span_text cleanly across vision prefix
        vis_pref_s = [(h3_spans.VISION_START, 1.0), ({"type": "image"}, 1.0), (h3_spans.VISION_END, 1.0)]
        ref_dual_tokens = {"qwen3vl_32b": [vis_pref_s + list(dual_entries)]}
        ref_dual_tags = torch.cat([torch.zeros((5,), dtype=torch.long), dual_tags], dim=0)
        with ml.condition_prompt_midlayer_context(
            dual_clip_wm, ref_dual_tokens, ref_dual_tags, start_offset=5, suffix_len=len(dual_entries)
        ):
            x_suf = torch.zeros((1, len(dual_entries), 16), dtype=torch.float32)
            for layer in dual_clip_wm.transformer.model.layers:
                o = layer(x_suf)
                x_suf = o[0] if isinstance(o, tuple) else o
        assert torch.allclose(x_suf, dual_diff, atol=1e-5), "Split-cache Ref2VA span_text must match direct encode"

        # 13c. Batch size > 1 with vision dicts preserves vision & <d> dialogue protection
        class _BatchFakeClip(_FakeClip):
            def clone(self):
                c = _BatchFakeClip(self.tokenizer, hidden_dim=self.hidden_dim, depth=len(self.transformer.model.layers))
                c.transformer = self.transformer
                c.cond_stage_model = self.cond_stage_model
                return c

            def encode_from_tokens(self, tokens, return_pooled=False, return_dict=False):
                secs = tokens["qwen3vl_32b"]
                bsz = len(secs)
                # Expand each vision dict to 3 tokens (so 1 vision block = 5 rows: START + 3 + END)
                expanded_lens = []
                for sec in secs:
                    n_dicts = sum(1 for e in sec if isinstance(e[0], dict))
                    expanded_lens.append(len(sec) - n_dicts + n_dicts * 3)
                assert len(set(expanded_lens)) == 1, expanded_lens
                seq_l = expanded_lens[0]
                self.transformer.last_token_tags = None  # Force batch fallback without last_tags!
                x = torch.zeros((bsz, seq_l, self.hidden_dim), dtype=torch.float32)
                for layer in self.transformer.model.layers:
                    out = layer(x)
                    x = out[0] if isinstance(out, tuple) else out
                return x

        b_clip = _BatchFakeClip(tok, hidden_dim=16, depth=50)
        b_steered = ml.apply_midlayer_to_clip(
            b_clip,
            ml.MidLayerSteerSpec(vector=str(p1), strength=1.0, target="scene_only", protect_dialogue=True),
        )
        one_vis_prefix = [(h3_spans.VISION_START, 1.0), ({"type": "image"}, 1.0), (h3_spans.VISION_END, 1.0)]
        two_vis_prefix = one_vis_prefix + one_vis_prefix
        for vis_pref, vis_rows in ((one_vis_prefix, 5), (two_vis_prefix, 10)):
            b_tokens = {"qwen3vl_32b": [vis_pref + list(entries), vis_pref + list(entries)]}
            out_b = b_steered.encode_from_tokens(b_tokens)
            assert float(out_b[:, :vis_rows, :].abs().max().item()) == 0.0, f"Vision prefix ({vis_rows}) must stay 0.0 in batch>1"
            dlg_shifted = sm["dialogue"].nonzero(as_tuple=False).flatten() + vis_rows
            assert float(out_b[:, dlg_shifted, :].abs().max().item()) == 0.0, "<d> dialogue rows must stay 0.0 in batch>1"
            scene_shifted = m_scene.nonzero(as_tuple=False).flatten() + vis_rows
            assert float(out_b[:, scene_shifted, 0].abs().min().item()) > 8.0, "Scene rows must still be steered in batch>1"

        # 13d. build_cmd --no-erasure & ps.routing is None freshness parity
        from bench.control_vector import build_cmd, talisman

        no_rt_dir = td_path / "no_rt_tomls"
        no_rt_out = td_path / "no_rt_out"
        no_rt_dir.mkdir(parents=True, exist_ok=True)
        no_rt_out.mkdir(parents=True, exist_ok=True)
        no_rt_toml = no_rt_dir / "plain_no_routing.toml"
        no_rt_toml.write_text(
            """[vector]
name = "plain_no_routing"
quality = "test missing routing and no_erasure parity"
a_side = "plain daylight"
b_side = "heavy amber fog"
mode = "t2va"
frame = "scene"

[[pair]]
a = "integrated_multimodal_description: [Shot 1] A wooden boat floats on plain daylight water.\\n\\noverall_soundscape: Gentle ripples.\\n\\nnon_diegetic_music: N/A"
b = "integrated_multimodal_description: [Shot 1] A wooden boat floats on heavy amber fog water.\\n\\noverall_soundscape: Gentle ripples.\\n\\nnon_diegetic_music: N/A"
""",
            encoding="utf-8",
        )
        ps_no_rt = _sd.load_pairs(no_rt_toml, bank_dir=bank_dir)
        assert ps_no_rt.routing is None

        class _ExtractFakeClip(_FakeClip):
            def tokenize(self, text: str):
                return self.tokenizer.tokenize_with_weights(text)

            def encode_from_tokens_scheduled(self, tokens):
                secs = tokens["qwen3vl_32b"]
                bsz = len(secs)
                seq_l = len(secs[0])
                x = torch.zeros((bsz, seq_l, self.hidden_dim), dtype=torch.float32)
                for bi, sec in enumerate(secs):
                    for ti, entry in enumerate(sec):
                        tid = int(entry[0])
                        g_t = torch.Generator(device="cpu").manual_seed(tid + 1)
                        x[bi, ti] = torch.randn((self.hidden_dim,), generator=g_t, dtype=torch.float32)
                for layer in self.transformer.model.layers:
                    out = layer(x)
                    x = out[0] if isinstance(out, tuple) else out
                return [[x, {"pooled_output": None}]]

        built_no_er = ml.extract_midlayer_vectors_batch(
            _ExtractFakeClip(tok, hidden_dim=16, depth=50),
            [(ps_no_rt, str(no_rt_toml))],
            build_erasure=False,
        )[0]
        assert built_no_er.metadata["erasure_config"] == {"anchors": 0, "max_rank": 0, "contrastive_alpha": 0.0}
        ml.save_midlayer_vector(no_rt_out / f"plain_no_routing{ml.MIDLAYER_SUFFIX}", built_no_er)
        buf_st = io.StringIO()
        with contextlib.redirect_stdout(buf_st):
            build_cmd.cmd_status(
                argparse.Namespace(
                    toml_dir=str(no_rt_dir),
                    out_dir=str(no_rt_out),
                    layers="15..36",
                    body_frac=ml.MIDLAYER_BODY_FRAC_PER_LAYER,
                    no_erasure=True,
                    erasure_anchors=ml.MIDLAYER_ERASURE_ANCHOR_COUNT,
                    erasure_rank=ml.MIDLAYER_ERASURE_MAX_RANK,
                    rebuild_stale=False,
                )
            )
        st_txt = buf_st.getvalue()
        assert "Stale / missing  : 0" in st_txt, f"Expected 0 stale for --no-erasure + ps.routing=None, got:\n{st_txt}"

        # 13e. talisman._default_out_dir works cleanly without _h.folder_paths AttributeError
        prev_out_env = os.environ.get("H3_OUTPUT_DIR")
        prev_env_file = os.environ.get("H3_ENV_FILE")
        try:
            os.environ["H3_OUTPUT_DIR"] = ""
            os.environ["H3_ENV_FILE"] = os.devnull
            t_out = talisman._default_out_dir()
            assert t_out.name == "talismans", t_out
        finally:
            if prev_out_env is None:
                os.environ.pop("H3_OUTPUT_DIR", None)
            else:
                os.environ["H3_OUTPUT_DIR"] = prev_out_env
            if prev_env_file is None:
                os.environ.pop("H3_ENV_FILE", None)
            else:
                os.environ["H3_ENV_FILE"] = prev_env_file

        # 13f. X-Ray: decode_midlayer_stack layer_filter on erasure_overlaps, decode_safetensors holds & vr_axes sign alignment,
        #      decode_recipe on v3 midlayer vectors, _resolve_vector_path H3_MODEL_STORE fallback, grading.cmd_inspect single EN print
        from steering import xray
        from bench.control_vector import grading

        stack_all = xray.decode_midlayer_stack([str(p3), str(p_peer)])
        assert len(stack_all["erasure_overlaps"]) == 1, stack_all
        # Filter strictly to a layer NOT in anchors -> erasure_overlaps must be empty!
        non_anchor_layers = [ln for ln in ml.MIDLAYER_DEFAULT_LAYERS if ln not in anchors]
        stack_filt = xray.decode_midlayer_stack([str(p3), str(p_peer)], layers=non_anchor_layers)
        assert stack_filt["erasure_overlaps"] == [], f"layer_filter missed erasure_overlaps: {stack_filt}"

        # Synthetic 5120-d J-Lens bundle for CPU-only X-Ray decode_safetensors / decode_recipe / grading tests
        dim_e = xray.ENCODER_DIM
        dim_pr = xray.POST_REFINER_DIM
        words_syn = ["claymation", "plasticine", "neon", "rain", "smooth", "glossy", "marble", "ceramic"]
        m_u = torch.zeros((len(words_syn), dim_e), dtype=torch.float32)
        for wi in range(len(words_syn)):
            m_u[wi, wi] = 1.0
        syn_bundle = {
            "words": words_syn,
            "word_to_idxs": {w: [i] for i, w in enumerate(words_syn)},
            "M_union": m_u,
            "M_centered": m_u - m_u.mean(dim=0, keepdim=True),
            "cloze_base_union": torch.zeros((1, len(words_syn)), dtype=torch.float32),
            "valid_pos_in_union": torch.arange(len(words_syn), dtype=torch.long),
            "J_ref_fl2va": torch.eye(dim_pr, dim_e, dtype=torch.float32),
            "J_wiener_fl2va": torch.eye(dim_e, dim_pr, dtype=torch.float32),
            "J_49_to_63": torch.eye(dim_e, dtype=torch.float32),
        }

        def _make_5120_ml(name: str, mu_vec: torch.Tensor, vr_sign: float = 1.0) -> Path:
            u5 = torch.zeros((22, dim_e), dtype=torch.float32)
            u5[:, 0] = 1.0
            vr5 = torch.zeros((2, 2, dim_e), dtype=torch.float32)
            dg5 = torch.zeros((2, 2), dtype=torch.float32)
            # Erasure axis aligns with +/- (dim 4 'smooth' minus dim 0 'claymation')
            ax = torch.zeros((dim_e,), dtype=torch.float32)
            ax[4] = 0.8
            ax[0] = -0.6
            vr5[:, 0, :] = vr_sign * ax
            dg5[:, 0] = 0.9
            v5 = ml.MidLayerVector(
                name=name,
                layers=ml.MIDLAYER_DEFAULT_LAYERS,
                u_hat=u5,
                body_norm=torch.full((22,), 10.0, dtype=torch.float32),
                raw_norm=torch.full((22,), 2.0, dtype=torch.float32),
                mu50=mu_vec.clone(),
                body_frac_per_layer=0.039,
                metadata={
                    "format": ml.MIDLAYER_FORMAT_VERSION,
                    "name": name,
                    "layers": list(ml.MIDLAYER_DEFAULT_LAYERS),
                    "routing": {"bus": "look", "target": "scene_only", "families": ["video", "h3_image"]},
                    "metrics": {"snr_peak_layer": 24, "mean_pair_cos_mid": 0.82, "erasure_rank": 1, "erasure_mean_diag": 0.9},
                },
                erasure_layers=(20, 30),
                erasure_vr=vr5,
                erasure_diag=dg5,
            )
            out_p = td_path / f"{name}{ml.MIDLAYER_SUFFIX}"
            ml.save_midlayer_vector(out_p, v5)
            return out_p

        mu_pos = torch.zeros((dim_e,), dtype=torch.float32)
        mu_pos[0] = 1.0  # claymation
        mu_pos[2] = 0.9  # neon
        mu_hold = torch.zeros((dim_e,), dtype=torch.float32)
        mu_hold[2] = 1.0  # hold out neon
        p_x_pos = _make_5120_ml("xray_pos_a", mu_pos, vr_sign=1.0)
        p_x_flip = _make_5120_ml("xray_pos_flip", mu_pos, vr_sign=-1.0)
        p_x_hold = _make_5120_ml("xray_hold_b", mu_hold, vr_sign=1.0)

        rep_no_hold = xray.decode_safetensors(p_x_pos, bundle=syn_bundle)
        rep_with_hold = xray.decode_safetensors(p_x_pos, holds=[p_x_hold], alpha=1.0, bundle=syn_bundle)
        assert rep_with_hold["holds"] == [p_x_hold.name], rep_with_hold["holds"]
        assert rep_with_hold["alpha"] == 1.0
        pos_words_no_hold = [w["word"] for w in rep_no_hold["encoder"]["positive_words"]]
        pos_words_held = [w["word"] for w in rep_with_hold["encoder"]["positive_words"]]
        assert "neon" in pos_words_no_hold and "neon" not in pos_words_held, (pos_words_no_hold, pos_words_held)

        rep_flip = xray.decode_safetensors(p_x_flip, bundle=syn_bundle)
        assert rep_no_hold["erasure_readout"]["vr_axes"][0]["summary"] == rep_flip["erasure_readout"]["vr_axes"][0]["summary"], (
            "vr_axes sign must align deterministically against -mu50"
        )

        rec_v3 = xray.decode_recipe(
            [
                {"vector": str(p_x_pos), "mode": "add_norm_matched", "strength": 1.0},
                {"vector": str(p_x_hold), "mode": "hold", "strength": 1.0},
            ],
            return_tensors=True,
            bundle=syn_bundle,
        )
        assert rec_v3["space"] == "encoder"
        assert "vector.encoder" in rec_v3 and rec_v3["vector.encoder"].numel() == dim_e
        rec_words = [w["word"] for w in rec_v3["readout"]["positive_words"]]
        assert "claymation" in rec_words and "neon" not in rec_words, rec_words

        # Mixed midlayer + post_refiner recipe must project midlayer into the same resolved_family regardless of order
        from safetensors.torch import save_file as _st_save_file

        j_ref_img = torch.roll(torch.eye(dim_pr, dim_e, dtype=torch.float32), shifts=1, dims=0)
        syn_bundle_mixed = {
            **syn_bundle,
            "J_ref_h3_image": j_ref_img,
            "J_wiener_h3_image": j_ref_img.T.contiguous(),
        }
        v_pr_img = torch.zeros((dim_pr,), dtype=torch.float32)
        v_pr_img[5] = 10.0
        p_pr_img = td_path / "post_refiner_h3_image.safetensors"
        _st_save_file(
            {"vector.post_refiner": v_pr_img},
            str(p_pr_img),
            metadata={"family": json.dumps("h3_image")},
        )
        for mix_mode in ("add", "add_norm_matched"):
            step_ml = {"vector": str(p_x_pos), "mode": mix_mode, "strength": 1.0}
            step_pr = {"vector": str(p_pr_img), "mode": mix_mode, "strength": 1.0}
            rec_ml_first = xray.decode_recipe([step_ml, step_pr], return_tensors=True, bundle=syn_bundle_mixed)
            rec_pr_first = xray.decode_recipe([step_pr, step_ml], return_tensors=True, bundle=syn_bundle_mixed)
            assert rec_ml_first["family"] == "h3_image" and rec_pr_first["family"] == "h3_image", (
                rec_ml_first["family"],
                rec_pr_first["family"],
            )
            assert torch.allclose(rec_ml_first["vector.post_refiner"], rec_pr_first["vector.post_refiner"], atol=1e-5), (
                f"mixed recipe order drift ({mix_mode}) in vector.post_refiner"
            )
            assert torch.allclose(rec_ml_first["vector.encoder"], rec_pr_first["vector.encoder"], atol=1e-5), (
                f"mixed recipe order drift ({mix_mode}) in vector.encoder"
            )
            assert float(rec_ml_first["vector.post_refiner"][1].item()) > 0.5 and abs(
                float(rec_ml_first["vector.post_refiner"][0].item())
            ) < 1e-6, "midlayer step must project via J_ref_h3_image rather than default J_ref_fl2va"

        # _resolve_vector_path H3_MODEL_STORE fallback
        fake_store = td_path / "fake_model_store"
        (fake_store / "control_vectors" / "midlayer").mkdir(parents=True, exist_ok=True)
        store_vec = fake_store / "control_vectors" / "midlayer" / f"store_only_vec{ml.MIDLAYER_SUFFIX}"
        ml.save_midlayer_vector(store_vec, v1)
        prev_store = os.environ.get("H3_MODEL_STORE")
        try:
            os.environ["H3_MODEL_STORE"] = str(fake_store)
            assert xray._resolve_vector_path("store_only_vec").resolve() == store_vec.resolve()
        finally:
            if prev_store is None:
                os.environ.pop("H3_MODEL_STORE", None)
            else:
                os.environ["H3_MODEL_STORE"] = prev_store

        # grading.cmd_inspect prints v3 midlayer readout once as (EN +)/(EN -), never duplicate (PR +)
        orig_avail = xray.bundle_available
        orig_load_b = xray.load_j_lens_bundle
        try:
            xray.bundle_available = lambda *a, **kw: True
            xray.load_j_lens_bundle = lambda *a, **kw: syn_bundle
            buf_gr = io.StringIO()
            with contextlib.redirect_stdout(buf_gr):
                grading.cmd_inspect(argparse.Namespace(vector=str(p_x_pos), hold=None, hold_words="", prompt="", hold_alpha=1.0))
            gr_txt = buf_gr.getvalue()
            assert "x-ray (EN +)" in gr_txt and "x-ray (PR +)" not in gr_txt, gr_txt
        finally:
            xray.bundle_available = orig_avail
            xray.load_j_lens_bundle = orig_load_b

        # 13g. build_workflows split-ref KV-cache-preserving midlayer steering + camera_trajectory render_mode
        wf_dir_str = str(REPO / "workflows")
        if wf_dir_str not in sys.path:
            sys.path.append(wf_dir_str)
        import build_workflows as bw  # noqa: E402

        comfy_root_str = str(REPO.parent.parent)
        sys.path[:] = [comfy_root_str] + [p for p in sys.path if p != comfy_root_str]

        g_split = {
            "2": {"class_type": "MiniMaxH3EncoderLoader", "inputs": {}},
            "132": {"class_type": "MiniMaxH3EncodeReferences", "inputs": {"clip": ["2", 0]}},
            "5": {"class_type": "MiniMaxH3PromptOnReferences", "inputs": {"encoded_references": ["132", 0], "prompt": "orig"}},
            "131": {"class_type": "MiniMaxH3PromptOnReferences", "inputs": {"encoded_references": ["132", 0], "prompt": "edit"}},
        }
        bw._wire_midlayer_encoder_steer(
            g_split,
            [
                {"vector": "noir", "strength": 1.0, "edit_pass": "both"},
                {"vector": "claymation_stopmotion", "strength": 1.2, "edit_pass": "edited_only"},
            ],
        )
        assert g_split["132"]["inputs"]["clip"] == ["2", 0], "132 EncodeReferences must keep raw clip to preserve KV cache"
        assert g_split["5"]["inputs"]["clip"] == ["220", 0], g_split["5"]
        assert g_split["221"]["inputs"]["clip"] == ["220", 0], "edited_only must chain on top of both_specs!"
        assert g_split["131"]["inputs"]["clip"] == ["221", 0], g_split["131"]

        g_cam = bw.build_api(
            "r2v",
            length=141,
            prompt="subject_definitions: <Picture 1> is a test.\n\ndetailed_description: [Shot 1] Camera orbits.\n\noverall_soundscape: Quiet room.\n\nnon_diegetic_music: N/A",
            ref_images=("a.png",),
            camera_trajectory={"preset": "orbit_right", "render_mode": "clay"},
        )
        cam_nodes = [n for n in g_cam.values() if isinstance(n, dict) and n.get("class_type") == bw.CAMERA_TRAJECTORY_NODE]
        assert len(cam_nodes) == 1 and cam_nodes[0]["inputs"].get("render_mode") == "clay", cam_nodes

        # 13h. edit_guidance_arms VECTOR_OPT_KEYS & _stem("midlayer/...") stripping
        import edit_guidance_arms as ega  # noqa: E402

        lbl, ch, vopts = ega._parse_vector_arm(
            "v3arm=midlayer/noir__qwen3vl_l15_36.safetensors:1.1:scene_only,start_layer=16,end_layer=34,protect_dialogue=false,layer_weighting=flat,erasure_strength=0.25"
        )
        assert lbl == "v3arm" and vopts["start_layer"] == "16" and vopts["erasure_strength"] == "0.25"
        base_g_path = td_path / "ega_base.json"
        base_g_path.write_text(
            json.dumps(
                {
                    "2": {"class_type": "MiniMaxH3EncoderLoader", "inputs": {}},
                    "5": {"class_type": "MiniMaxH3Conditioning", "inputs": {"clip": ["2", 0], "prompt": "orig", "length": 141}},
                    "9": {"class_type": "BasicGuider", "inputs": {"model": ["1", 0], "conditioning": ["5", 0]}},
                    "11": {"class_type": "RandomNoise", "inputs": {"noise_seed": 1}},
                    "13": {"class_type": "VHS_VideoCombine", "inputs": {"filename_prefix": "x"}},
                }
            ),
            encoding="utf-8",
        )
        ega_g = ega._base(
            base_g_path, "test prompt", 141, 42, "out/x", None, vector_chain=ch, vector_opts=vopts
        )
        assert ega_g["220"]["inputs"]["vector"] == "noir", ega_g["220"]["inputs"]
        assert ega_g["220"]["inputs"]["start_layer"] == 16 and ega_g["220"]["inputs"]["end_layer"] == 34
        assert ega_g["220"]["inputs"]["protect_dialogue"] is False
        assert ega_g["220"]["inputs"]["layer_weighting"] == "flat"
        assert ega_g["220"]["inputs"]["erasure_strength"] == 0.25

        # 14. Synthetic unit tests for `steering.data.lint_vector_bank()` (TQ-1/7/8/9/10/12/15)
        def _mk_ps(
            name: str,
            *,
            pairs_ab: list[tuple[str, str]],
            routing: _sd.RoutingSpec,
            quality: str = "synthetic concept test",
            a_side: str = "plain baseline",
            b_side: str = "target effect",
        ) -> _sd.PairSet:
            p_items = []
            for i_p, (pa, pb) in enumerate(pairs_ab):
                a_sp, b_sp = _sd.differing_span(pa, pb, frame="scene", label=f"{name}[{i_p}]")
                p_items.append(_sd.PairItem(index=i_p, weight=1.0, a=pa, b=pb, a_span=a_sp, b_span=b_sp))
            return _sd.PairSet(
                path=td_path / f"{name}.toml",
                sha256="0" * 64,
                name=name,
                quality=quality,
                a_side=a_side,
                b_side=b_side,
                mode="t2va",
                frame="scene",
                exclude_shots=(),
                pairs=tuple(p_items),
                holds=(),
                routing=routing,
                provenance=None,
            )

        def _sc_prompt(prefix: str, clause: str, snd: str = "Quiet dry room acoustics.") -> str:
            return (
                f"integrated_multimodal_description: [Shot 1] {prefix} {clause}\n\n"
                f"overall_soundscape: {snd}\n\n"
                "non_diegetic_music: N/A"
            )

        syn_cloned_a = _mk_ps(
            "look_clone_alpha",
            pairs_ab=[
                (
                    _sc_prompt("Inside a brick kiln studio beside wet clay jars,", "unstyled neutral daylight illuminates plain cotton fabric."),
                    _sc_prompt("Inside a brick kiln studio beside wet clay jars,", "vivid cobalt phosphor bathes metallic ceramic glaze."),
                ),
            ],
            routing=_sd.RoutingSpec(bus="look", target="scene_only", families=("video", "h3_image")),
        )
        syn_cloned_b = _mk_ps(
            "look_clone_beta",
            pairs_ab=[
                (
                    _sc_prompt("Beside a timber loom bench near woven flax spools,", "unstyled neutral daylight illuminates plain cotton fabric."),
                    _sc_prompt("Beside a timber loom bench near woven flax spools,", "heavy amber tungsten carves warm velvet shadows."),
                ),
            ],
            routing=_sd.RoutingSpec(bus="look", target="scene_only", families=("video", "h3_image")),
        )
        syn_multisec = _mk_ps(
            "motion_multisec_bad",
            pairs_ab=[
                (
                    _sc_prompt("At a stone harbour jetty beside coiled rope,", "calm steady walking posture.", snd="Quiet lapping harbour tide."),
                    _sc_prompt("At a stone harbour jetty beside coiled rope,", "sweeping sweeping spiral stride.", snd="Clanking iron winch chains."),
                ),
            ],
            routing=_sd.RoutingSpec(bus="motion", target="scene_only", families=("video", "h3_image")),
        )
        syn_wardrobe_bad = _mk_ps(
            "wardrobe_bad_bus",
            pairs_ab=[
                (
                    _sc_prompt("In a quiet glass conservatory beside fern pots,", "plain grey canvas coat."),
                    _sc_prompt("In a quiet glass conservatory beside fern pots,", "embroidered crimson brocade cloak."),
                ),
            ],
            routing=_sd.RoutingSpec(bus="motion", target="description_only", families=("video", "h3_image")),
        )
        syn_audio_bad = _mk_ps(
            "aud_bad_target",
            pairs_ab=[
                (
                    _sc_prompt("Near an oak stairwell beside copper handrails,", "flat matte plaster wall."),
                    _sc_prompt("Near an oak stairwell beside copper handrails,", "resonant cavernous brass chime."),
                ),
            ],
            routing=_sd.RoutingSpec(bus="audio", target="description_only", streams="both", families=("video", "h3_image")),
        )
        syn_intro_bad = _mk_ps(
            "intro_missing_release",
            pairs_ab=[
                (
                    _sc_prompt("Beside a pine study desk piled with maps,", "the empty wicker chair stands vacant."),
                    _sc_prompt("Beside a pine study desk piled with maps,", "a brass owl perches atop the backrest."),
                ),
            ],
            routing=_sd.RoutingSpec(bus="look", target="scene_only", needs_ref_release=False, families=("video", "h3_image")),
        )
        syn_hold_bad = _mk_ps(
            "hold_nonzero_strength",
            pairs_ab=[
                (
                    _sc_prompt("Inside a sunlit bakery beside proofing trays,", "warped bent distorted joints."),
                    _sc_prompt("Inside a sunlit bakery beside proofing trays,", "clean balanced natural posture."),
                ),
            ],
            routing=_sd.RoutingSpec(bus="look", target="scene_only", default_strength=0.4, families=("video", "h3_image")),
        )
        syn_soft_rep = _mk_ps(
            "look_soft_rep_band",
            pairs_ab=[
                (
                    _sc_prompt("Inside a tiled bathhouse beside cedar buckets,", "ordinary crisp ceramic wall."),
                    _sc_prompt("Inside a tiled bathhouse beside cedar buckets,", "molten obsidian mirror sheen."),
                ),
                (
                    _sc_prompt("Along a slate courtyard beside iron benches,", "ordinary matte granite plinth."),
                    _sc_prompt("Along a slate courtyard beside iron benches,", "frosted emerald crystal sheen."),
                ),
                (
                    _sc_prompt("Near a brick kiln bench beside glazed bowls,", "ordinary sanded plaster arch."),
                    _sc_prompt("Near a brick kiln bench beside glazed bowls,", "iridescent cobalt prism glaze."),
                ),
                (
                    _sc_prompt("At a quiet boatyard beside oak planks,", "plain weathered timber hull."),
                    _sc_prompt("At a quiet boatyard beside oak planks,", "gilded hammered bronze plates."),
                ),
                (
                    _sc_prompt("Inside an empty printshop beside zinc trays,", "dull smooth brushed aluminum."),
                    _sc_prompt("Inside an empty printshop beside zinc trays,", "rippled liquid mercury foil."),
                ),
                (
                    _sc_prompt("Beside a stone cellar arch near oak casks,", "neutral rough limestone ledge."),
                    _sc_prompt("Beside a stone cellar arch near oak casks,", "translucent amber quartz facets."),
                ),
            ],
            routing=_sd.RoutingSpec(bus="look", target="scene_only", families=("video", "h3_image")),
        )
        syn_expr_ok = _mk_ps(
            "expr_static_ok",
            pairs_ab=[
                (
                    _sc_prompt("Near a marble atrium column beside olive planters,", "relaxed neutral facial expression."),
                    _sc_prompt("Near a marble atrium column beside olive planters,", "wide astonished raised eyebrows."),
                ),
            ],
            routing=_sd.RoutingSpec(bus="motion", target="description_only", families=("video", "h3_image")),
        )
        syn_vocal_ok = _mk_ps(
            "whisper_asmr",
            pairs_ab=[
                (
                    _sc_prompt("Beside a wool tapestry in a quiet gallery,", "conversational medium projection."),
                    _sc_prompt("Beside a wool tapestry in a quiet gallery,", "breathy close-mic sibilant hush."),
                ),
            ],
            routing=_sd.RoutingSpec(bus="audio", target="description_only", streams="both", families=("video",)),
        )

        # Synthetic .safetensors for built-vector checks (TQ-1 mu50>=0.85, TQ-7 hold>5%, TQ-8 pair<0.28 & split<0.68)
        def _save_syn_st(vec_name: str, mu_vec: torch.Tensor, metrics: dict[str, float]) -> Path:
            v_syn = ml.MidLayerVector(
                name=vec_name,
                layers=ml.MIDLAYER_DEFAULT_LAYERS,
                u_hat=torch.ones((22, 16), dtype=torch.float32) / 4.0,
                body_norm=torch.full((22,), 10.0, dtype=torch.float32),
                raw_norm=torch.full((22,), 2.0, dtype=torch.float32),
                mu50=mu_vec.clone(),
                body_frac_per_layer=0.039,
                metadata={"name": vec_name, "metrics": metrics},
            )
            out_s = td_path / f"syn_{vec_name}{ml.MIDLAYER_SUFFIX}"
            ml.save_midlayer_vector(out_s, v_syn)
            return out_s

        mu_dup = torch.zeros((16,), dtype=torch.float32)
        mu_dup[0] = 1.0
        syn_st_paths = {
            "look_clone_alpha": _save_syn_st(
                "look_clone_alpha",
                mu_dup,
                {"hold_max_norm_loss_pct": 8.5, "mean_pair_cos_mid": 0.21, "split_half_cos_mid": 0.61},
            ),
            "look_clone_beta": _save_syn_st(
                "look_clone_beta",
                mu_dup,
                {"hold_max_norm_loss_pct": 1.2, "mean_pair_cos_mid": 0.55, "split_half_cos_mid": 0.84},
            ),
        }
        syn_report = _sd.lint_vector_bank(
            [
                syn_cloned_a,
                syn_cloned_b,
                syn_multisec,
                syn_wardrobe_bad,
                syn_audio_bad,
                syn_intro_bad,
                syn_hold_bad,
                syn_soft_rep,
                syn_expr_ok,
                syn_vocal_ok,
            ],
            check_safetensors=True,
            safetensors_paths=syn_st_paths,
        )
        syn_codes = set(syn_report["counts_by_code"].keys())
        for req_code in ("TQ-1", "TQ-7", "TQ-8", "TQ-9", "TQ-10", "TQ-12", "TQ-15"):
            assert req_code in syn_codes, f"lint_vector_bank missed {req_code}: {syn_report}"
        # expr_static_ok and vocal allowlist (whisper_asmr) must produce zero issues
        ok_vecs = {item["vector"] for item in syn_report["issues"]}
        assert "expr_static_ok" not in ok_vecs, f"expr_static_ok falsely flagged: {syn_report['issues']}"
        assert "whisper_asmr" not in ok_vecs, f"vocal allowlist falsely flagged: {syn_report['issues']}"
        assert syn_report["built_vectors_checked"] == 2, syn_report

    # 15. Bank-wide TOML + built .safetensors audit (strict hard-fail by default; pass --warn-only to downgrade)
    bank_report = _sd.lint_vector_bank(active_pair_sets, check_safetensors=True)
    n_err = len(bank_report["errors"])
    n_warn = len(bank_report["warnings"])
    scope_lbl = f"{len(active_tomls)} tracked" + (f" + {extra_toml_count} extra" if extra_toml_count else "")
    if n_err or n_warn:
        print(
            f"WARN [bank-lint] scope=({scope_lbl}) built={bank_report['built_vectors_checked']} "
            f"errors={n_err} soft_warnings={n_warn} by_code={bank_report['counts_by_code']}"
        )
        shown_per_code: dict[str, int] = {}
        for item in bank_report["issues"]:
            code = str(item["code"])
            cnt = shown_per_code.get(code, 0)
            if cnt < 3:
                print(f"  [{code}/{item['severity']}] {item['vector']}: {item['message']}")
                shown_per_code[code] = cnt + 1

    if not cli_args.warn_only and (n_err > 0 or (cli_args.strict_warnings and n_warn > 0)):
        print(
            f"FAIL: check_midlayer_steering failed with {n_err} bank-lint error(s) "
            f"and {n_warn} soft warning(s): {bank_report['counts_by_code']}"
        )
        return 1

    print(
        f"PASS: check_midlayer_steering (all 14 checks passed; {scope_lbl} TOMLs verified, "
        f"bank_lint_errors={n_err}, bank_lint_soft_warnings={n_warn})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

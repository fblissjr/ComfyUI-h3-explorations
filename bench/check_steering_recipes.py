#!/usr/bin/env python3
"""Offline CPU verification (`0 GB` VRAM) for `steering/recipes.py` ragged 4-channel resolver."""

from __future__ import annotations

import argparse
import dataclasses
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO = Path(__file__).resolve().parent.parent
if str(REPO / "bench") not in sys.path:
    sys.path.insert(0, str(REPO / "bench"))

from _lib import bootstrap

bootstrap(cpu=True)

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import torch  # noqa: E402

from steering import constants as sc  # noqa: E402
from steering import data as sd  # noqa: E402
from steering import midlayer as ml  # noqa: E402
from steering import feature_conflicts as fc  # noqa: E402
from steering import lse_surgery  # noqa: E402
from steering import recipes as sm  # noqa: E402
from steering import recipes as sr  # noqa: E402

RECIPE_MAX_KNEE_LAYERS: int = 10
RECIPE_SUBJ_ATTIRE_OVERLAP_LAYERS: int = 12
RECIPE_BUILTIN_TARGET_PEAK_MULT: float = 2.0


def _load_vec_cached(vref: str, cache: dict[str, ml.MidLayerVector | None]) -> ml.MidLayerVector | None:
    stem = sr._norm_vec_key(vref)
    if stem not in cache:
        try:
            p = ml.resolve_midlayer_vector_path(vref)
            cache[stem] = ml.load_midlayer_vector(p) if p.is_file() else None
        except Exception:
            cache[stem] = None
    return cache[stem]


def _eval_stack_budget(
    steers: Sequence[sr.EncoderSteerItem],
    vec_cache: dict[str, ml.MidLayerVector | None],
) -> dict[str, dict[str, float | int]]:
    """Evaluate exact per-layer `||sum_i delta_i[l]|| / (mean_w_frac * mean_bn)` across target buckets."""
    out: dict[str, dict[str, float | int]] = {}
    for bucket_name, pred in (
        ("visual", lambda tgt: tgt != "soundscape_only"),
        ("audio", lambda tgt: tgt in ("soundscape_only", "all_text")),
    ):
        bucket: list[tuple[sr.EncoderSteerItem, ml.MidLayerVector]] = []
        for st in steers:
            if abs(float(st.strength)) < 1e-6:
                continue
            v = _load_vec_cached(st.vector, vec_cache)
            if v is None:
                continue
            eff_tgt = v.default_target() if st.target in ("auto", "", None) else str(st.target).strip().lower()
            if pred(eff_tgt):
                bucket.append((st, v))
        if len(bucket) < 2:
            continue
        ratios: list[float] = []
        for lnum in ml.MIDLAYER_DEFAULT_LAYERS:
            deltas = []
            bns: list[float] = []
            wfracs: list[float] = []
            for st, v in bucket:
                lo, hi = st.layers if st.layers is not None else (min(v.layers), max(v.layers))
                if not (lo <= lnum <= hi) or lnum not in v.layers:
                    continue
                idx = v.layers.index(lnum)
                lw = (
                    float(v.layer_weight[idx].item())
                    if (st.layer_weighting == "snr" and v.layer_weight is not None)
                    else 1.0
                )
                bn = float(v.body_norm[idx].item())
                wf = float(v.body_frac_per_layer) * lw
                deltas.append(v.u_hat[idx].float() * (float(st.strength) * wf * bn))
                bns.append(bn)
                wfracs.append(wf)
            if len(deltas) >= 2:
                norm = float(torch.linalg.vector_norm(torch.stack(deltas, dim=0).sum(dim=0)).item())
                ref = max((sum(wfracs) / len(wfracs)) * (sum(bns) / len(bns)), 1e-9)
                ratios.append(norm / ref)
        if ratios:
            out[bucket_name] = {
                "peak": max(ratios),
                "over_knee": sum(1 for r in ratios if r > ml.MIDLAYER_STACK_KNEE_MULT),
                "over_ceil": sum(1 for r in ratios if r > ml.MIDLAYER_STACK_CEIL_MULT),
                "layers_checked": len(ratios),
            }
    return out


def lint_recipe_module(
    mod: sr.H3Module,
    *,
    registry: Mapping[str, sr.H3Module],
    vec_cache: dict[str, ml.MidLayerVector | None],
    max_stack_peak: float = ml.MIDLAYER_STACK_CEIL_MULT,
    max_knee_layers: int = RECIPE_MAX_KNEE_LAYERS,
    max_same_bus_cos: float = sc.BANK_ORTHO_WARN_COS,
    check_h3_image_drops: bool = True,
    check_preamble_rig: bool = True,
) -> list[dict[str, Any]]:
    """Audit one recipe module against `TQ-2, TQ-5, TQ-6, TQ-10, TQ-11, TQ-12, TQ-13`."""
    issues: list[dict[str, Any]] = []

    def _add(code: str, msg: str) -> None:
        issues.append({"code": code, "recipe": mod.id, "message": msg})

    # TQ-2: quadratic strength_scale misuse on composition steps
    for step in mod.composition:
        if not step.enabled:
            continue
        ref_mod = registry.get(step.ref)
        if ref_mod is None or ref_mod.kind != "concept" or not ref_mod.encoder_steers:
            continue
        ds = float(ref_mod.encoder_steers[0].strength)
        sc_val = float(step.strength_scale)
        vkey = sr._norm_vec_key(ref_mod.encoder_steers[0].vector)
        eff = ds * sc_val
        if sd._stem_has_prefix(vkey, ("clean",)) and 0.0 < eff < 0.25:
            _add(
                "TQ-2",
                f"quadratic crush on {step.ref}: default_strength={ds:g} * strength_scale={sc_val:g} = {eff:.4f} (< 0.25)",
            )
        if ds > 1.0 and sc_val > 1.0:
            _add(
                "TQ-2",
                f"strength inflation on {step.ref}: default_strength={ds:g} * strength_scale={sc_val:g} = {eff:.4f}",
            )

    res_vid = sr.resolve_modules([mod.id], family="video", registry=registry)

    # TQ-12: hold_* vector with non-zero effective strength
    for st in res_vid.encoder_steers:
        vkey = sr._norm_vec_key(st.vector)
        if sd._stem_has_prefix(vkey, ("hold",)) and abs(float(st.strength)) > 1e-6:
            _add(
                "TQ-12",
                f"hold_* vector {vkey!r} resolved to non-zero strength={float(st.strength):g} (expected 0.0)",
            )

    # TQ-6: un-sliced subj_* + attire_*/wardrobe_* overlapping >= 12 layers
    subjs: list[tuple[str, int, int]] = []
    clothes: list[tuple[str, int, int]] = []
    for st in res_vid.encoder_steers:
        vkey = sr._norm_vec_key(st.vector)
        lo, hi = st.layers if st.layers is not None else (ml.MIDLAYER_DEFAULT_START_LAYER, ml.MIDLAYER_DEFAULT_END_LAYER)
        if sd._stem_has_prefix(vkey, ("subj",)):
            subjs.append((vkey, lo, hi))
        if sd._stem_has_prefix(vkey, ("attire", "wardrobe")):
            clothes.append((vkey, lo, hi))
    for sk, slo, shi in subjs:
        for ck, clo, chi in clothes:
            ov = max(0, min(shi, chi) - max(slo, clo) + 1)
            if ov >= RECIPE_SUBJ_ATTIRE_OVERLAP_LAYERS:
                _add(
                    "TQ-6",
                    f"un-sliced {sk}[{slo}..{shi}] + {ck}[{clo}..{chi}] overlap {ov} layers (>= {RECIPE_SUBJ_ATTIRE_OVERLAP_LAYERS})",
                )

    # TQ-10: intro_* vector used without rig reference release
    has_intro = any(sd._stem_has_prefix(sr._norm_vec_key(st.vector), ("intro",)) for st in res_vid.encoder_steers)
    if has_intro and res_vid.rig.release_end_percent is None and res_vid.rig.release_video_end_percent is None:
        _add("TQ-10", "intro_* vector composed without [rig] release_end_percent / release_video_end_percent")

    # TQ-11: mutually exclusive hidden_preamble + [rig]
    if check_preamble_rig and any(n.get("code") == "preamble_rig_mutual_exclusion" for n in res_vid.notes):
        _add("TQ-11", "combines mutually exclusive language.hidden_preamble and [rig] channels")

    # TQ-13: h3_image-declared recipe dropping defining channels
    if check_h3_image_drops and "h3_image" in mod.families:
        res_img = sr.resolve_modules([mod.id], family="h3_image", registry=registry)
        if res_img.dropped:
            ch_list = [f"{d.get('channel')} ({d.get('reason')})" for d in res_img.dropped[:3]]
            _add("TQ-13", f"declares 'h3_image' family but drops {len(res_img.dropped)} channel(s): {'; '.join(ch_list)}")

    # TQ-5 & TQ-6 (built .safetensors): stack norm ceiling/knee + same-bus overlapping |mu50 cos|
    sb = _eval_stack_budget(res_vid.encoder_steers, vec_cache)
    for bucket_name, stats in sb.items():
        peak = float(stats["peak"])
        over_knee = int(stats["over_knee"])
        if peak > max_stack_peak or over_knee >= max_knee_layers:
            _add(
                "TQ-5",
                f"{bucket_name} stack over budget: peak={peak:.3f}x (limit {max_stack_peak:.2f}x), "
                f"layers>{ml.MIDLAYER_STACK_KNEE_MULT:.1f}x={over_knee}/22 (limit <{max_knee_layers})",
            )

    steers_list = list(res_vid.encoder_steers)
    for i in range(len(steers_list)):
        s1 = steers_list[i]
        if abs(float(s1.strength)) < 1e-6:
            continue
        v1 = _load_vec_cached(s1.vector, vec_cache)
        if v1 is None or v1.mu50 is None:
            continue
        b1 = str(v1.routing.get("bus") or "look").strip().lower()
        lo1, hi1 = s1.layers if s1.layers is not None else (min(v1.layers), max(v1.layers))
        m1 = v1.mu50.float()
        n1 = float(m1.norm().item())
        if n1 <= 1e-6:
            continue
        for j in range(i + 1, len(steers_list)):
            s2 = steers_list[j]
            if abs(float(s2.strength)) < 1e-6:
                continue
            v2 = _load_vec_cached(s2.vector, vec_cache)
            if v2 is None or v2.mu50 is None:
                continue
            b2 = str(v2.routing.get("bus") or "look").strip().lower()
            if b1 != b2:
                continue
            lo2, hi2 = s2.layers if s2.layers is not None else (min(v2.layers), max(v2.layers))
            if min(hi1, hi2) < max(lo1, lo2):
                continue
            m2 = v2.mu50.float()
            n2 = float(m2.norm().item())
            if n2 <= 1e-6:
                continue
            cos = float((torch.dot(m1, m2) / (n1 * n2)).item())
            if abs(cos) > max_same_bus_cos:
                _add(
                    "TQ-6",
                    f"same-bus ({b1}) overlapping steers {v1.name}[{lo1}..{hi1}] <-> {v2.name}[{lo2}..{hi2}] "
                    f"|mu50 cos|={cos:+.4f} > {max_same_bus_cos:.2f}",
                )

    return issues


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
    parser = argparse.ArgumentParser(description="Offline CPU verification for steering/recipes.py and recipe TOMLs.")
    parser.add_argument(
        "--include-extra",
        action="store_true",
        help="Also lint the steering-recipe TOMLs in the dirs named by H3_EXTRA_RECIPE_DIRS (h3.env or environment).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="No-op alias (strict hard-fail on recipe TOML debt checks is now the default).",
    )
    parser.add_argument(
        "--warn-only",
        action="store_true",
        help="Report recipe TOML debt checks (TQ-2, TQ-5, TQ-6, TQ-10, TQ-11, TQ-12, TQ-13) as warnings instead of hard-failing.",
    )
    cli_args = parser.parse_args(argv)

    reg = sr.load_module_registry()

    # 0. No recipe asks for an articulation mode that turns off fast attention (it would be dropped)
    assert fc.FAST_ARTICULATION_MODES == set(lse_surgery.FAST_ARTIC_MODES)
    slow = {k: m.route.articulation_mode for k, m in reg.items() if m.route and m.route.articulation_mode}
    slow = {k: v for k, v in slow.items() if v not in fc.FAST_ARTICULATION_MODES}
    assert not slow, f"recipes asking for a slow articulation mode: {slow}"

    # 1. Registry auto-populates midlayer/ concepts and all 24 BUILT_IN_MACRO_PRESETS
    concepts = [k for k, m in reg.items() if m.kind == "concept"]
    macros_wrapped = [k for k in reg if k.startswith("recipe/") and f"recipe/{k.split('/', 1)[1]}" in reg]
    assert len(concepts) >= 66, f"expected >= 66 auto-registered midlayer concepts, got {len(concepts)}"
    for slug in sm.BUILT_IN_MACRO_PRESETS:
        assert f"recipe/{slug}" in reg, f"Macro preset {slug!r} missing from registry"
    assert len(sm.BUILT_IN_MACRO_PRESETS) == 24, len(sm.BUILT_IN_MACRO_PRESETS)
    assert len(macros_wrapped) >= 24

    # A saved recipe may still carry a split that follows a subject. No built-in does: on a render the
    # split holds too loosely to keep what such a recipe's title says.
    assert not [m.id for m in reg.values() if m.route is not None and m.route.spatial_split], "a built-in follows a subject"
    reg["route/keep_subject_warp_world"] = sr.H3Module(
        id="route/keep_subject_warp_world", title="Split fixture", description="", kind="route",
        families=sr.VIDEO_RECIPE_FAMILIES, route=sr.RouteChannel(spatial_split="keep_subject_warp_world"),
    )
    reg["recipe/aspic_room_real_person"] = sr.H3Module(
        id="recipe/aspic_room_real_person", title="Two-step fixture", description="", kind="recipe", families=sr.VIDEO_RECIPE_FAMILIES,
        composition=(
            sr.CompositionStep(ref="concept/gelatin_aspic_world", strength_scale=1.0),
            sr.CompositionStep(ref="route/keep_subject_warp_world"),
        ),
    )

    # 2. Shallow 2-step recipe works without preambles or atoms
    shallow = sr.resolve_modules(["recipe/aspic_room_real_person"], family="fl2va", registry=reg)
    assert shallow.cost == "1x"
    assert len(shallow.encoder_steers) == 1
    assert shallow.encoder_steers[0].vector == "midlayer/gelatin_aspic_world__qwen3vl_l15_36.safetensors" or shallow.encoder_steers[0].vector == "gelatin_aspic_world"
    assert shallow.route.spatial_split == "keep_subject_warp_world"
    assert shallow.language.hidden_preamble is None
    assert not shallow.dropped

    # 3. Full 4-channel resolution on ref2va vs automatic dropping on h3_image.
    # Synthetic fixture (the pre-RT-2 Haunted Dental stack: lens + atom + 2 concepts + rig + route, declared for
    # every family) so the resolver contract stays tested after built-ins went video-only and TQ-11 clean.
    fx_4ch = sr.H3Module(
        id="recipe/_fx_4channel",
        title="Fixture 4-channel",
        description="",
        kind="recipe",
        families=sr.RECIPE_FAMILIES,
        composition=(
            sr.CompositionStep(ref="lens/deadpan_1989_educational"),
            sr.CompositionStep(ref="atom/vhs_sensor_grain_only"),
            sr.CompositionStep(ref="concept/marionette_string_twitch", strength_scale=1.0),
            sr.CompositionStep(ref="concept/shortwave_numbers_radio", strength_scale=1.1),
            sr.CompositionStep(ref="rig/dream_loosen"),
            sr.CompositionStep(ref="route/cursed_audio_deadpan_faces"),
        ),
    )
    fx_nested = sr.H3Module(
        id="recipe/_fx_nested_locked",
        title="Fixture nested locked",
        description="",
        kind="recipe",
        families=sr.RECIPE_FAMILIES,
        composition=(
            sr.CompositionStep(ref=fx_4ch.id),
            sr.CompositionStep(ref="concept/gelatin_aspic_world", strength_scale=0.75, layers=(25, 36)),
            sr.CompositionStep(ref="rig/portrait_lock"),
        ),
    )
    fx_reg = {**reg, fx_4ch.id: fx_4ch, fx_nested.id: fx_nested}
    deep_r2v = sr.resolve_modules([fx_4ch.id], family="ref2va", registry=fx_reg)
    assert deep_r2v.language.hidden_preamble is not None and "1989" in deep_r2v.language.hidden_preamble
    assert len(deep_r2v.encoder_steers) == 3  # atom vhs + marionette + shortwave
    assert deep_r2v.encoder_steers[0].layers == (15, 24)
    assert deep_r2v.rig.release_end_percent == 0.33
    assert deep_r2v.rig.visual_cond_noise_aug == 0.85
    assert deep_r2v.route.query_router_mode == "sections_by_modality"
    assert deep_r2v.route.aud_to_vid_gain == 0.0
    assert not deep_r2v.dropped

    deep_img = sr.resolve_modules([fx_4ch.id], family="h3_image", registry=fx_reg)
    assert deep_img.language.hidden_preamble is not None
    # Audio-only concept, rig/*, and route/* dropped cleanly on h3_image
    dropped_channels = {(d["id"], d["channel"]) for d in deep_img.dropped}
    assert ("concept/shortwave_numbers_radio", "module") in dropped_channels, deep_img.dropped
    assert ("rig/dream_loosen", "module") in dropped_channels, deep_img.dropped
    assert ("route/cursed_audio_deadpan_faces", "module") in dropped_channels, deep_img.dropped
    assert len(deep_img.encoder_steers) == 2

    # 4. Ragged nested recipe extension + override-box shadowing
    nested = sr.resolve_modules([fx_nested.id], family="ref2va", registry=fx_reg)
    assert nested.rig.release_end_percent == 1.0
    assert nested.rig.visual_cond_noise_aug == 0.85  # preserved via override-box!
    assert nested.sources["rig.release_end_percent"] == "rig/portrait_lock"
    shadow_fields = [s["field"] for s in nested.shadowed]
    assert "rig.release_end_percent" in shadow_fields, nested.shadowed
    assert len(nested.encoder_steers) == 4

    # 4b. RT-2: built-ins are video-only and keep exactly one of lens (t2v) / rig (refs), per their signature
    for bid in sr.BUILT_IN_RECIPES:
        assert reg[bid].families == sr.VIDEO_RECIPE_FAMILIES, (bid, reg[bid].families)
    assert reg["recipe/uv_club_rave"].families == sr.VIDEO_RECIPE_FAMILIES, reg["recipe/uv_club_rave"].families
    hd = sr.resolve_modules(["recipe/haunted_dental_broadcast"], family="video", registry=reg)
    assert hd.language.hidden_preamble and "1989" in hd.language.hidden_preamble
    assert all(v is None for v in dataclasses.astuple(hd.rig)) and hd.route.aud_to_vid_gain == 0.0, hd
    locked = sr.resolve_modules(["recipe/haunted_dental_aspic_locked"], family="ref2va", registry=reg, has_picture_ref=True)
    assert locked.language.hidden_preamble is None and locked.rig.release_end_percent == 1.0, locked
    assert len(locked.encoder_steers) == 4 and not locked.dropped, locked.dropped
    ps1 = sr.resolve_modules(["recipe/ps1_cursed_training_tape"], family="ref2va", registry=reg)
    assert ps1.language.hidden_preamble is None and ps1.rig.release_end_percent == 0.33, ps1

    # 5. Direct leaf chaining + strength_scale + erasure override + runtime overrides
    direct = sr.resolve_modules(
        [
            "atom/strip_studio_gloss",
            sr.CompositionStep(ref="concept/deli_meat_world", strength_scale=0.8, erasure_strength=0.6),
            "route/sound_drives_motion",
        ],
        family="fl2va",
        registry=reg,
        overrides={"route": {"guider_mode": "2x_edit"}},
    )
    assert direct.cost == "2x"
    assert len(direct.encoder_steers) == 2
    assert abs(direct.encoder_steers[1].strength - (1.55 * 0.8)) < 1e-6
    assert direct.encoder_steers[1].erasure_strength == 0.6
    assert direct.route.articulation_mode == "boost_articulation"

    # 6. Cycle detection & MAX_COMPOSITION_DEPTH guard
    cyclic_reg = dict(reg)
    cyclic_reg["recipe/cyc_a"] = sr.H3Module(
        id="recipe/cyc_a",
        title="Cycle A",
        description="",
        kind="recipe",
        composition=(sr.CompositionStep(ref="recipe/cyc_b"),),
    )
    cyclic_reg["recipe/cyc_b"] = sr.H3Module(
        id="recipe/cyc_b",
        title="Cycle B",
        description="",
        kind="recipe",
        composition=(sr.CompositionStep(ref="recipe/cyc_a"),),
    )
    try:
        sr.resolve_modules(["recipe/cyc_a"], registry=cyclic_reg)
        raise AssertionError("expected ValueError on composition cycle")
    except ValueError as exc:
        assert "Cycle" in str(exc)

    depth_reg = dict(reg)
    for d_i in range(1, 7):
        child = f"recipe/d_{d_i + 1}" if d_i < 6 else "atom/vhs_sensor_grain_only"
        depth_reg[f"recipe/d_{d_i}"] = sr.H3Module(
            id=f"recipe/d_{d_i}",
            title=f"Depth {d_i}",
            description="",
            kind="recipe",
            composition=(sr.CompositionStep(ref=child),),
        )
    try:
        sr.resolve_modules(["recipe/d_1"], registry=depth_reg)
        raise AssertionError("expected ValueError exceeding MAX_COMPOSITION_DEPTH")
    except ValueError as exc:
        assert "MAX_COMPOSITION_DEPTH" in str(exc)

    # 7. External TOML module loading
    with tempfile.TemporaryDirectory(prefix="h3_recipes_test_") as td:
        tp = Path(td) / "custom_recipe.toml"
        tp.write_text(
            """[module]
id = "recipe/custom_test_mix"
title = "Custom Test Mix"
description = "TOML loaded recipe"
kind = "recipe"
tags = ["test"]

[language]
hidden_preamble = "Shot on dusty 16mm educational reel."
prompt_addon = "Muffled magnetic projector hum."
prompt_addon_target = "soundscape"

[[composition]]
ref = "concept/ps1_lowpoly_vertex_jitter"
strength_scale = 0.9

[[composition]]
ref = "rig/dream_loosen"
""",
            encoding="utf-8",
        )
        ext_reg = sr.load_module_registry(extra_dirs=[td])
        ext_res = sr.resolve_modules(["recipe/custom_test_mix"], family="fl2va", registry=ext_reg)
        assert ext_res.language.hidden_preamble == "Shot on dusty 16mm educational reel."
        assert ext_res.language.prompt_addon == "Muffled magnetic projector hum."
        assert ext_res.rig.release_end_percent == 0.33
        assert len(ext_res.encoder_steers) == 1

    # 8. Built-in recipe/velvet_eyes_split_audio resolves intact; explicit conflicting combo triggers guards
    velvet_ok = sr.resolve_modules(["recipe/velvet_eyes_split_audio"], family="fl2va", registry=reg)
    assert not velvet_ok.dropped, f"Built-in velvet_eyes_split_audio must not self-destruct: {velvet_ok.dropped}"
    assert velvet_ok.language.hidden_preamble is not None
    assert velvet_ok.route.query_router_mode == "sections_by_modality"
    assert velvet_ok.route.aud_to_vid_gain == 0.0
    assert len(velvet_ok.encoder_steers) == 2

    split_guard = sr.resolve_modules(
        [
            "lens/found_footage_unflinching",
            "route/keep_subject_warp_world",
            "route/cursed_audio_deadpan_faces",
        ],
        family="fl2va",
        registry=reg,
    )
    assert split_guard.language.hidden_preamble is None
    assert split_guard.route.spatial_split == "keep_subject_warp_world"
    assert split_guard.route.query_router_mode is None
    assert split_guard.route.aud_to_vid_gain is None
    assert any(d.get("channel") == "language.hidden_preamble" for d in split_guard.dropped), split_guard.dropped
    assert any(d.get("channel") == "route.query_router" for d in split_guard.dropped), split_guard.dropped

    # 8b. prompt_addon_target == "music" dropped on h3_image + deadpan_nordic_absurdism hold_panicked_vocal_distortion strength=0.0
    music_mod = sr.H3Module(
        id="lens/test_music_addon",
        title="Test Music Addon",
        description="Test music prompt addon",
        kind="lens",
        families=sr.RECIPE_FAMILIES,
        language=sr.LanguageChannel(prompt_addon="Slow cello drone.", prompt_addon_target="music"),
    )
    music_reg = {**reg, music_mod.id: music_mod}
    music_img = sr.resolve_modules([music_mod.id], family="h3_image", registry=music_reg)
    assert music_img.language.prompt_addon is None
    assert any(d.get("channel") == "language.prompt_addon" for d in music_img.dropped), music_img.dropped

    nordic_res = sr.resolve_modules(["recipe/deadpan_nordic_absurdism"], family="video", registry=reg)
    hold_st = [s for s in nordic_res.encoder_steers if "hold_panicked_vocal_distortion" in s.vector]
    assert len(hold_st) == 1 and hold_st[0].strength == 0.0, hold_st

    pic_guard = sr.resolve_modules(["recipe/deli_fever_broadcast"], family="ref2va", registry=reg, has_picture_ref=True)
    assert pic_guard.language.hidden_preamble is None
    assert any(d.get("channel") == "language.hidden_preamble" for d in pic_guard.dropped), pic_guard.dropped

    with tempfile.TemporaryDirectory(prefix="h3_user_recipes_") as ud:
        upath, umod = sr.save_user_recipe_toml(
            {
                "title": "Smoke User Deli",
                "tags": ["test", "look"],
                "encoder_steers": [
                    {
                        "vector": "midlayer/deli_meat_world__qwen3vl_l15_36.safetensors",
                        "strength": 1.55,
                        "layer_weighting": "snr",
                        "erasure_strength": 0.45,
                        "start_layer": 15,
                        "end_layer": 30,
                    }
                ],
                "rig": {"release_end_percent": 0.33},
            },
            user_dir=Path(ud),
        )
        assert upath.is_file() and umod.id == "recipe/smoke_user_deli"
        u_reg = sr.load_module_registry(extra_dirs=[ud])
        assert "recipe/smoke_user_deli" in u_reg
        u_res = sr.resolve_modules(["recipe/smoke_user_deli"], family="fl2va", registry=u_reg)
        assert len(u_res.encoder_steers) == 1
        assert u_res.encoder_steers[0].erasure_strength == 0.45
        assert u_res.encoder_steers[0].layers == (15, 30)
        assert sr.delete_user_recipe_toml("smoke_user_deli", user_dir=Path(ud)) is True
        assert not upath.exists()

        # 9. Composition + inline override precedence + rig-only save round-trip
        rig_only_path, _ = sr.save_user_recipe_toml(
            {
                "title": "Rig Only Lock",
                "rig": {"release_end_percent": 0.42},
            },
            user_dir=Path(ud),
        )
        assert rig_only_path.is_file()
        comp_path, _ = sr.save_user_recipe_toml(
            {
                "title": "Composed Override Mix",
                "composition": [{"ref": "concept/gelatin_aspic_world"}],
                "encoder_steers": [
                    {
                        "vector": "midlayer/gelatin_aspic_world__qwen3vl_l15_36.safetensors",
                        "strength": 1.11,
                        "erasure_strength": 0.55,
                    }
                ],
                "rig": {"release_end_percent": 0.25},
                "route": {"spatial_split": "warp_subject_keep_world"},
            },
            user_dir=Path(ud),
        )
        comp_reg = sr.load_module_registry(extra_dirs=[ud])
        comp_res = sr.resolve_modules(["recipe/composed_override_mix"], family="fl2va", registry=comp_reg)
        assert comp_res.encoder_steers[0].strength == 1.11, comp_res.encoder_steers
        assert comp_res.encoder_steers[0].erasure_strength == 0.55, comp_res.encoder_steers
        assert comp_res.rig.release_end_percent == 0.25, comp_res.rig
        assert comp_res.route.spatial_split == "warp_subject_keep_world", comp_res.route
        assert sr.delete_user_recipe_toml("rig_only_lock", user_dir=Path(ud)) is True
        assert sr.delete_user_recipe_toml("composed_override_mix", user_dir=Path(ud)) is True

        # 9b. save_user_recipe_toml accepts `layers` tuple/list and guards None/empty optional numerics
        ly_path, ly_mod = sr.save_user_recipe_toml(
            {
                "title": "Layers Array And Empty Numerics",
                "encoder_steers": [
                    {
                        "vector": "noir",
                        "strength": "",
                        "erasure_strength": None,
                        "protect_dialogue": None,
                        "layers": [18, 32],
                        "start_layer": "",
                        "end_layer": "",
                    }
                ],
                "composition": [
                    {
                        "ref": "rig/dream_loosen",
                        "strength_scale": "",
                        "erasure_strength": None,
                        "layers": None,
                    }
                ],
                "rig": {"release_end_percent": ""},
            },
            user_dir=Path(ud),
        )
        assert ly_path.is_file()
        assert ly_mod.encoder_steers[0].layers == (18, 32)
        assert ly_mod.encoder_steers[0].strength == 1.0
        assert ly_mod.encoder_steers[0].protect_dialogue is True
        assert sr.delete_user_recipe_toml("layers_array_and_empty_numerics", user_dir=Path(ud)) is True

        # 9c. save_user_recipe_toml refuses zero-directive payloads (bool numerics, empty/'none' steers, empty comp refs)
        for bad_payload in (
            {"title": "Bool Route Only", "route": {"aud_to_vid_gain": False, "articulation_gain": True}},
            {"title": "Empty Steer Vectors", "encoder_steers": [{"vector": ""}, {"vector": "none"}, {"vector": "   "}]},
            {"title": "Empty Comp Refs", "composition": [{"ref": ""}, "", "   "]},
            {
                "title": "Combined Noop Directives",
                "encoder_steers": [{"vector": "none"}],
                "composition": [{"ref": "  "}],
                "rig": {"release_end_percent": True},
                "route": {"aud_to_vid_gain": False, "query_router_mode": "   "},
            },
        ):
            try:
                sr.save_user_recipe_toml(bad_payload, user_dir=Path(ud))
                raise AssertionError(f"expected ValueError for zero-directive payload: {bad_payload!r}")
            except ValueError as exc:
                assert "at least one" in str(exc), str(exc)
        assert list(Path(ud).glob("*.toml")) == [], f"refused payloads must not write files: {list(Path(ud).glob('*.toml'))}"

        zero_gain_path, zero_gain_mod = sr.save_user_recipe_toml(
            {"title": "Zero Gain Route", "route": {"aud_to_vid_gain": 0.0}},
            user_dir=Path(ud),
        )
        assert zero_gain_path.is_file()
        assert zero_gain_mod.route is not None and zero_gain_mod.route.aud_to_vid_gain == 0.0
        assert sr.delete_user_recipe_toml("zero_gain_route", user_dir=Path(ud)) is True

    # 10. RoutingSpec optional default_erasure_strength validation & serialization
    rt_spec = sd.parse_routing_table(
        {
            "bus": "look",
            "regime": "a",
            "target": "scene_only",
            "streams": "both",
            "block_band": "all",
            "needs_ref_release": False,
            "families": ["fl2va", "ref2va", "h3_image"],
            "default_strength": 1.35,
            "default_erasure_strength": 0.45,
        },
        source="<test>",
    )
    assert rt_spec.default_erasure_strength == 0.45
    assert rt_spec.to_dict()["default_erasure_strength"] == 0.45
    assert any("default_erasure_strength = 0.45" in ln for ln in sd.format_routing_toml_lines(rt_spec))
    try:
        sd.parse_routing_table({"default_erasure_strength": 1.25}, source="<test>")
        raise AssertionError("expected ValueError for default_erasure_strength > 1.0")
    except ValueError:
        pass

    # 11. Unified video family resolution + H3_EXTRA_RECIPE_DIRS + 2-slider composition round-trip + standalone ReleaseReferences
    import release_references as rr

    assert sr.resolve_modules(["recipe/aspic_room_real_person"], family="t2va", registry=reg).family == "video"
    assert sr.resolve_modules(["recipe/aspic_room_real_person"], family="video", registry=reg).family == "video"
    with tempfile.TemporaryDirectory(prefix="h3_extra_rec_") as ex_d:
        prev_ex = os.environ.get("H3_EXTRA_RECIPE_DIRS")
        try:
            _, ex_mod = sr.save_user_recipe_toml(
                {
                    "title": "Env Discovered Pure Eraser",
                    "families": ["video"],
                    "encoder_steers": [
                        {
                            "vector": "midlayer/deli_meat_world__qwen3vl_l15_36.safetensors",
                            "strength": 0.0,
                            "erasure_strength": 0.55,
                        },
                        {
                            "vector": "midlayer/claymation_stopmotion__qwen3vl_l15_36.safetensors",
                            "strength": 0.8,
                            "erasure_strength": 0.2,
                        },
                    ],
                    "composition": [{"ref": "rig/dream_loosen", "enabled": False}],
                },
                user_dir=Path(ex_d),
            )
            os.environ["H3_EXTRA_RECIPE_DIRS"] = ex_d
            env_reg = sr.load_module_registry(include_midlayer=False, include_macros=False)
            assert ex_mod.id in env_reg, "H3_EXTRA_RECIPE_DIRS failed to discover TOML"
            loaded_ex = env_reg[ex_mod.id]
            assert [(s.strength, s.erasure_strength) for s in loaded_ex.encoder_steers] == [(0.0, 0.55), (0.8, 0.2)]
            assert loaded_ex.composition[0].enabled is False
            env_res = sr.resolve_modules([ex_mod.id], family="t2v", registry=env_reg, has_picture_ref=False)
            assert env_res.family == "video"
            assert [(s.strength, s.erasure_strength) for s in env_res.encoder_steers] == [(0.0, 0.55), (0.8, 0.2)]
        finally:
            if prev_ex is None:
                os.environ.pop("H3_EXTRA_RECIPE_DIRS", None)
            else:
                os.environ["H3_EXTRA_RECIPE_DIRS"] = prev_ex

    assert rr.MiniMaxH3ReleaseReferences.define_schema().node_id == "MiniMaxH3ReleaseReferences"

    # 12. TQ-13: split drop reasons on h3_image (audio vs video-only motion/camera vectors)
    mot_mod = sr.H3Module(
        id="recipe/_test_motion_drop",
        title="Test Motion Drop",
        description="Inline video-only motion vector on h3_image",
        kind="recipe",
        families=sr.RECIPE_FAMILIES,
        encoder_steers=(
            sr.EncoderSteerItem(vector="handheld_documentary_zoom", strength=0.9),
            sr.EncoderSteerItem(vector="shortwave_numbers_radio", strength=1.0),
        ),
    )
    mot_reg = {**reg, mot_mod.id: mot_mod}
    mot_img = sr.resolve_modules([mot_mod.id], family="h3_image", registry=mot_reg)
    drop_by_ch = {d["channel"]: d["reason"] for d in mot_img.dropped}
    assert drop_by_ch.get("encoder_steers[handheld_documentary_zoom]") == "video-only motion/camera vector incompatible with h3_image", drop_by_ch
    assert drop_by_ch.get("encoder_steers[shortwave_numbers_radio]") == "audio/soundscape vector incompatible with h3_image", drop_by_ch

    # 13. TQ-11: structured warning/note when hidden_preamble + [rig] combine on video (synthetic fixture)
    pre_rig_t2v = sr.resolve_modules([fx_4ch.id], family="video", registry=fx_reg, has_picture_ref=False)
    assert any(
        n.get("code") == "preamble_rig_mutual_exclusion" and n.get("severity") == "warning"
        for n in pre_rig_t2v.notes
    ), pre_rig_t2v.notes
    pre_rig_r2v = sr.resolve_modules([fx_4ch.id], family="ref2va", registry=fx_reg, has_picture_ref=True)
    assert any(
        n.get("code") == "preamble_rig_mutual_exclusion" and n.get("severity") == "warning"
        for n in pre_rig_r2v.notes
    ), pre_rig_r2v.notes

    # 14. Synthetic unit tests for offline recipe linter (TQ-2, TQ-5, TQ-6, TQ-10, TQ-11, TQ-12, TQ-13)
    syn_vec_u = torch.zeros((22, 16), dtype=torch.float32)
    syn_vec_u[:, 0] = 1.0
    syn_mu = torch.zeros((16,), dtype=torch.float32)
    syn_mu[0] = 1.0

    def _syn_v(name: str, bus: str = "look") -> ml.MidLayerVector:
        return ml.MidLayerVector(
            name=name,
            layers=ml.MIDLAYER_DEFAULT_LAYERS,
            u_hat=syn_vec_u.clone(),
            body_norm=torch.full((22,), 10.0, dtype=torch.float32),
            raw_norm=torch.full((22,), 2.0, dtype=torch.float32),
            mu50=syn_mu.clone(),
            body_frac_per_layer=0.039,
            metadata={"name": name, "routing": {"bus": bus, "target": "scene_only", "families": ["video", "h3_image"]}},
        )

    syn_cache: dict[str, ml.MidLayerVector | None] = {
        "clean_syn_test": _syn_v("clean_syn_test", bus="look"),
        "look_syn_high": _syn_v("look_syn_high", bus="look"),
        "subj_syn_person": _syn_v("subj_syn_person", bus="look"),
        "attire_syn_coat": _syn_v("attire_syn_coat", bus="look"),
        "hold_syn_guard": _syn_v("hold_syn_guard", bus="look"),
        "intro_syn_guest": _syn_v("intro_syn_guest", bus="look"),
    }
    syn_reg = dict(reg)
    for cname, ds_v in (
        ("clean_syn_test", 0.4),
        ("look_syn_high", 1.3),
        ("subj_syn_person", 1.0),
        ("attire_syn_coat", 1.0),
        ("hold_syn_guard", 0.4),
        ("intro_syn_guest", 1.0),
    ):
        syn_reg[f"concept/{cname}"] = sr.H3Module(
            id=f"concept/{cname}",
            title=cname,
            description="",
            kind="concept",
            tags=("look", "midlayer"),
            families=sr.RECIPE_FAMILIES,
            encoder_steers=(sr.EncoderSteerItem(vector=cname, strength=ds_v),),
        )
    syn_bad_rec = sr.H3Module(
        id="recipe/_syn_all_bad",
        title="Syn All Bad",
        description="",
        kind="recipe",
        families=sr.RECIPE_FAMILIES,
        language=sr.LanguageChannel(hidden_preamble="Deadpan test preamble."),
        rig=sr.RigChannel(release_end_percent=0.33),
        composition=(
            sr.CompositionStep(ref="concept/clean_syn_test", strength_scale=0.4),  # TQ-2 crush (0.16)
            sr.CompositionStep(ref="concept/look_syn_high", strength_scale=1.2),   # TQ-2 inflate (1.56)
            sr.CompositionStep(ref="concept/subj_syn_person", strength_scale=1.0), # TQ-6 + TQ-5
            sr.CompositionStep(ref="concept/attire_syn_coat", strength_scale=1.0), # TQ-6 + TQ-5
            sr.CompositionStep(ref="concept/hold_syn_guard", strength_scale=1.0),  # TQ-12 nonzero
        ),
    )
    syn_intro_rec = sr.H3Module(
        id="recipe/_syn_intro_no_rig",
        title="Syn Intro No Rig",
        description="",
        kind="recipe",
        families=sr.RECIPE_FAMILIES,
        composition=(sr.CompositionStep(ref="concept/intro_syn_guest", strength_scale=1.0),),
    )
    syn_reg[syn_bad_rec.id] = syn_bad_rec
    syn_reg[syn_intro_rec.id] = syn_intro_rec
    syn_issues = lint_recipe_module(syn_bad_rec, registry=syn_reg, vec_cache=syn_cache) + lint_recipe_module(
        syn_intro_rec, registry=syn_reg, vec_cache=syn_cache
    )
    syn_codes = {i["code"] for i in syn_issues}
    for req_code in ("TQ-2", "TQ-5", "TQ-6", "TQ-10", "TQ-11", "TQ-12", "TQ-13"):
        assert req_code in syn_codes, f"lint_recipe_module missed {req_code}: {syn_issues}"

    # 15. Built-in recipes & macro presets MUST pass every lint check, TQ-11 and TQ-13 included (hard-fail!)
    vec_cache: dict[str, ml.MidLayerVector | None] = {}
    builtin_ids = list(sr.BUILT_IN_RECIPES.keys()) + [f"recipe/{slug}" for slug in sr.BUILT_IN_MACRO_PRESETS]
    builtin_failures: list[dict[str, Any]] = []
    for bid in builtin_ids:
        bmod = reg[bid]
        b_issues = lint_recipe_module(
            bmod,
            registry=reg,
            vec_cache=vec_cache,
            max_stack_peak=RECIPE_BUILTIN_TARGET_PEAK_MULT,
            max_knee_layers=RECIPE_MAX_KNEE_LAYERS,
            check_h3_image_drops=True,
            check_preamble_rig=True,
        )
        builtin_failures.extend(b_issues)
    assert not builtin_failures, f"Built-in recipes failed budget/collision checks: {builtin_failures}"

    # 15b. EncoderSteerItem.span_text TOML round-trip & disjoint-span resolution
    with tempfile.TemporaryDirectory() as td_span:
        td_p = Path(td_span)
        saved_p, saved_mod = sr.save_user_recipe_toml(
            {
                "id": "recipe/test_dual_span_roundtrip",
                "title": "Dual Span Test",
                "description": "Two disjoint spans on one pass",
                "kind": "recipe",
                "families": ["video", "h3_image"],
                "encoder_steers": [
                    {
                        "vector": "felt_muppet",
                        "strength": 2.0,
                        "erasure_strength": 0.5,
                        "target": "scene_only",
                        "span_text": "A woman in a crimson coat",
                    },
                    {
                        "vector": "mercury_liquid_chrome",
                        "strength": 2.0,
                        "erasure_strength": 0.55,
                        "target": "scene_only",
                        "span_text": "a man in a yellow raincoat",
                    },
                ],
            },
            user_dir=td_p,
        )
        assert saved_p.is_file()
        assert [s.span_text for s in saved_mod.encoder_steers] == [
            "A woman in a crimson coat",
            "a man in a yellow raincoat",
        ]
        reparsed = sr._parse_module_toml(saved_p)
        assert [s.span_text for s in reparsed.encoder_steers] == [
            "A woman in a crimson coat",
            "a man in a yellow raincoat",
        ]
        span_reg = dict(reg)
        span_reg[reparsed.id] = reparsed
        patch_span = sr.resolve_modules([reparsed.id], family="video", registry=span_reg)
        assert len(patch_span.encoder_steers) == 2
        assert patch_span.encoder_steers[0].span_text == "A woman in a crimson coat"
        assert patch_span.encoder_steers[1].span_text == "a man in a yellow raincoat"

    # 16. Recipe TOML bank audit (strict hard-fail by default; pass --warn-only to downgrade TQ-2/5/6/10/11/12/13)
    toml_dirs: list[tuple[str, Path]] = [("tracked", sr.PROMPT_RECIPE_DIR)]
    if cli_args.include_extra:
        toml_dirs.extend(("extra", d) for d in _extra_dirs_from_env("H3_EXTRA_RECIPE_DIRS"))

    audit_reg = (
        sr.load_module_registry(extra_dirs=[d for _, d in toml_dirs[1:]])
        if len(toml_dirs) > 1
        else reg
    )
    toml_checked = 0
    priv_toml_checked = 0
    toml_issues: list[dict[str, Any]] = []
    for tag, rdir in toml_dirs:
        if not rdir.is_dir():
            continue
        for tp in sorted(rdir.glob("*.toml")):
            if tp.name.startswith((".", "_")):
                continue
            mod = sr._parse_module_toml(tp)
            # Schema + video resolution integrity always hard-fails
            sr.resolve_modules([mod.id], family="video", registry=audit_reg)
            toml_checked += 1
            if tag == "extra":
                priv_toml_checked += 1
            toml_issues.extend(
                lint_recipe_module(
                    mod,
                    registry=audit_reg,
                    vec_cache=vec_cache,
                    max_stack_peak=ml.MIDLAYER_STACK_CEIL_MULT,
                    max_knee_layers=RECIPE_MAX_KNEE_LAYERS,
                )
            )

    counts_by_code: dict[str, int] = {}
    for item in toml_issues:
        code = str(item["code"])
        counts_by_code[code] = counts_by_code.get(code, 0) + 1
    counts_by_code = dict(sorted(counts_by_code.items()))

    tracked_cnt = toml_checked - priv_toml_checked
    scope_lbl = f"{tracked_cnt} tracked" + (f" + {priv_toml_checked} extra" if priv_toml_checked else "")
    if toml_issues:
        print(
            f"WARN [recipe-lint] scope=({scope_lbl}) issues={len(toml_issues)} by_code={counts_by_code}"
        )
        shown_per_code: dict[str, int] = {}
        for item in toml_issues:
            code = str(item["code"])
            cnt = shown_per_code.get(code, 0)
            if cnt < 3:
                print(f"  [{code}] {item['recipe']}: {item['message']}")
                shown_per_code[code] = cnt + 1

    if not cli_args.warn_only and toml_issues:
        print(
            f"FAIL: check_steering_recipes failed with {len(toml_issues)} recipe-lint issue(s): "
            f"{counts_by_code}"
        )
        return 1

    print(
        f"PASS: check_steering_recipes (concepts={len(concepts)}, macros={len(sm.BUILT_IN_MACRO_PRESETS)}, "
        f"builtins={len(builtin_ids)} rebalanced/verified, tomls=({scope_lbl}), "
        f"recipe_lint_issues={len(toml_issues)})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

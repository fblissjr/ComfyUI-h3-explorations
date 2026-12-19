#!/usr/bin/env python3
"""Offline CPU verification (`0 GB` VRAM) for `steering/recipes.py` ragged 4-channel resolver."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO / "bench") not in sys.path:
    sys.path.insert(0, str(REPO / "bench"))

from _lib import bootstrap

bootstrap(cpu=True)

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from steering import data as sd  # noqa: E402
from steering import midlayer as ml  # noqa: E402
from steering import recipes as sm  # noqa: E402
from steering import recipes as sr  # noqa: E402


def main() -> int:
    reg = sr.load_module_registry()

    # 1. Registry auto-populates midlayer/ concepts and all 24 BUILT_IN_MACRO_PRESETS
    concepts = [k for k, m in reg.items() if m.kind == "concept"]
    macros_wrapped = [k for k in reg if k.startswith("recipe/") and f"recipe/{k.split('/', 1)[1]}" in reg]
    assert len(concepts) >= 66, f"expected >= 66 auto-registered midlayer concepts, got {len(concepts)}"
    for slug in sm.BUILT_IN_MACRO_PRESETS:
        assert f"recipe/{slug}" in reg, f"Macro preset {slug!r} missing from registry"
    assert len(sm.BUILT_IN_MACRO_PRESETS) == 24, len(sm.BUILT_IN_MACRO_PRESETS)
    assert len(macros_wrapped) >= 24

    # 2. Shallow 2-step recipe works without preambles or atoms
    shallow = sr.resolve_modules(["recipe/aspic_room_real_person"], family="fl2va", registry=reg)
    assert shallow.cost == "1x"
    assert len(shallow.encoder_steers) == 1
    assert shallow.encoder_steers[0].vector == "midlayer/gelatin_aspic_world__qwen3vl_l15_36.safetensors" or shallow.encoder_steers[0].vector == "gelatin_aspic_world"
    assert shallow.route.spatial_split == "keep_subject_warp_world"
    assert shallow.language.hidden_preamble is None
    assert not shallow.dropped

    # 3. Full 4-channel resolution on ref2va vs automatic dropping on h3_image
    deep_r2v = sr.resolve_modules(["recipe/haunted_dental_broadcast"], family="ref2va", registry=reg)
    assert deep_r2v.language.hidden_preamble is not None and "1989" in deep_r2v.language.hidden_preamble
    assert len(deep_r2v.encoder_steers) == 3  # atom vhs + marionette + shortwave
    assert deep_r2v.encoder_steers[0].layers == (15, 24)
    assert deep_r2v.rig.release_end_percent == 0.33
    assert deep_r2v.rig.visual_cond_noise_aug == 0.85
    assert deep_r2v.route.query_router_mode == "sections_by_modality"
    assert deep_r2v.route.aud_to_vid_gain == 0.0
    assert not deep_r2v.dropped

    deep_img = sr.resolve_modules(["recipe/haunted_dental_broadcast"], family="h3_image", registry=reg)
    assert deep_img.language.hidden_preamble is not None
    # Audio-only concept, rig/*, and route/* dropped cleanly on h3_image
    dropped_channels = {(d["id"], d["channel"]) for d in deep_img.dropped}
    assert ("concept/shortwave_numbers_radio", "module") in dropped_channels, deep_img.dropped
    assert ("rig/dream_loosen", "module") in dropped_channels, deep_img.dropped
    assert ("route/cursed_audio_deadpan_faces", "module") in dropped_channels, deep_img.dropped
    assert len(deep_img.encoder_steers) == 2

    # 4. Ragged nested recipe extension + override-box shadowing
    nested = sr.resolve_modules(["recipe/haunted_dental_aspic_locked"], family="ref2va", registry=reg)
    assert nested.rig.release_end_percent == 1.0
    assert nested.rig.visual_cond_noise_aug == 0.85  # preserved via override-box!
    assert nested.sources["rig.release_end_percent"] == "recipe/haunted_dental_aspic_locked" or nested.sources["rig.release_end_percent"] == "rig/portrait_lock"
    shadow_fields = [s["field"] for s in nested.shadowed]
    assert "rig.release_end_percent" in shadow_fields, nested.shadowed
    assert len(nested.encoder_steers) == 4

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
                "composition": [{"ref": "recipe/aspic_room_real_person"}],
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
    import os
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

    print(
        f"PASS: check_steering_recipes (concepts={len(concepts)}, macros={len(sm.BUILT_IN_MACRO_PRESETS)}, "
        "unified video/h3_image resolution, H3_EXTRA_RECIPE_DIRS, 2-slider round-trip, and TOML save/delete verified)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

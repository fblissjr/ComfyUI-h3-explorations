#!/usr/bin/env python3
"""Offline CPU checks for `bench/h3_cover.py`."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

BENCH_DIR = Path(__file__).resolve().parent
REPO = BENCH_DIR.parent
for p in (str(REPO), str(BENCH_DIR), str(REPO / "workflows")):
    if p not in sys.path:
        sys.path.insert(0, p)

from _lib import case, finish  # noqa: E402
import h3_cover as cov  # noqa: E402
import preflight_graph as pg  # noqa: E402


def _assert_raises(fn, *args, **kwargs) -> None:
    try:
        fn(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError(f"expected ValueError from {fn.__name__}")


def check_timing_and_budget() -> None:
    dur = cov.validate_cover_timing(
        length=243, source_start_s=24.750, ref_audio_start_s=39.000, ref_audio_dur_s=4.750
    )
    assert abs(dur - 10.125) < 1e-9
    # Non-grid length
    _assert_raises(
        cov.validate_cover_timing,
        length=240, source_start_s=24.750, ref_audio_start_s=39.0, ref_audio_dur_s=4.75,
    )
    # Non-0.250s source start (rejects 24.75 + 1/24 where Pass-1 FreezeAudio 40 Hz snap drifts +-8.33 ms)
    _assert_raises(
        cov.validate_cover_timing,
        length=243, source_start_s=24.75 + 1.0 / 24.0, ref_audio_start_s=39.0, ref_audio_dur_s=4.75,
    )
    # Non-24-fps ref start
    _assert_raises(
        cov.validate_cover_timing,
        length=243, source_start_s=24.750, ref_audio_start_s=39.1, ref_audio_dur_s=4.75,
    )
    # Non-0.250 s ref_audio duration (must stay integer across 24 fps, 40 Hz, 32k, 44.1k, 48k)
    _assert_raises(
        cov.validate_cover_timing,
        length=243, source_start_s=24.750, ref_audio_start_s=39.0, ref_audio_dur_s=4.80,
    )
    # Over 15.0 s Ref2VA ceiling (5.0 + 10.125 = 15.125 s)
    _assert_raises(
        cov.validate_cover_timing,
        length=243, source_start_s=24.750, ref_audio_start_s=39.0, ref_audio_dur_s=5.00,
    )
    # Pass 1 does not wire <Audio> refs, so length=294 is allowed when check_audio_budget=False
    dur294 = cov.validate_cover_timing(
        length=294, source_start_s=0.0, ref_audio_start_s=0.0, ref_audio_dur_s=4.75, check_audio_budget=False
    )
    assert abs(dur294 - 12.25) < 1e-9


def check_fun_minimal_prompts() -> None:
    # Refusing lyrics_shot2 without shot2_visual prevents Pass-1 vs Pass-2 shot desync
    _assert_raises(
        cov.build_cover_prompt,
        pass_kind="pass2",
        n_pictures=2,
        subject_desc="a female singer",
        scene_desc="an amber-lit lounge",
        shot1_visual="sings cleanly at the mic",
        lyrics_shot1="Line one goes here,",
        lyrics_shot2="line two closes out.",
        length=243,
    )
    for pk in ("pass1", "pass2", "1pass"):
        p = cov.build_cover_prompt(
            pass_kind=pk,
            n_pictures=2,
            subject_desc="a female singer",
            scene_desc="an amber-lit lounge",
            shot1_visual="sings cleanly at the mic",
            shot2_visual="sways gently under the spotlight",
            lyrics_shot1="Line one goes here,",
            lyrics_shot2="line two closes out",
            length=243,
        )
        assert "overall_soundscape:\nNatural ambient atmosphere continues throughout the video." in p
        assert "non_diegetic_music:\nN/A" in p
        assert "The target video is in a cinematic live performance style.\n[Shot 1]" in p
        assert "<|lyrics_start|>" not in p and "<|lyrics_end|>" not in p
        ret = p.split("retention_analysis:", 1)[1].split("detailed_description:", 1)[0]
        assert "(S1)" not in ret
        assert "Line one goes here." in p and "line two closes out." in p
        assert "<d>[English]" in p
        assert p.count("(S1)") == (2 if pk == "pass1" else 4)
        if pk == "pass1":
            assert "<Audio " not in p
        else:
            assert "<Audio 1>" in p and "<Audio 2>" in p
            assert "sung by <Subject 1> (S1)" in p

    for pk in ("pass1", "pass2", "1pass"):
        p_nl = cov.build_cover_prompt(
            pass_kind=pk,
            n_pictures=2,
            subject_desc="a female singer",
            scene_desc="an amber-lit lounge",
            shot1_visual="sings cleanly at the mic",
            closing_action="Her lips close softly.",
            no_lyrics=True,
            length=243,
        )
        assert "<d>" not in p_nl and "(S1)" in p_nl and "Her lips close softly." in p_nl
        if pk != "pass1":
            assert "sung by <Subject 1> (S1)" in p_nl
        st = {"class_type": "MiniMaxH3PromptOnReferences", "inputs": {"prompt": p_nl, "length": 243}}
        # grade via full synthetic graph check below; verify no <d> markers here
        assert "<|lyrics_start|>" not in p_nl

    p_no_a2 = cov.build_cover_prompt(
        pass_kind="pass2",
        n_pictures=2,
        subject_desc="a female singer",
        scene_desc="an amber-lit lounge",
        shot1_visual="sings cleanly at the mic",
        shot2_visual="holds the final note",
        lyrics_shot1="Line one goes here.",
        lyrics_shot2="Line two closes out.",
        include_audio2=False,
        length=243,
    )
    assert "<Audio 1>" in p_no_a2 and "<Audio 2>" not in p_no_a2


def check_graphs_and_preflight() -> None:
    p1_txt = cov.build_cover_prompt(
        pass_kind="pass1",
        n_pictures=2,
        subject_desc="a female singer",
        scene_desc="an amber-lit lounge",
        shot1_visual="sings at the mic",
        shot2_visual="holds the final note",
    )
    p1_294_txt = cov.build_cover_prompt(
        pass_kind="pass1",
        n_pictures=2,
        subject_desc="a female singer",
        scene_desc="an amber-lit lounge",
        shot1_visual="sings at the mic",
        shot2_visual="holds the final note",
        length=294,
    )
    p2_txt = cov.build_cover_prompt(
        pass_kind="pass2",
        n_pictures=2,
        subject_desc="a female singer",
        scene_desc="an amber-lit lounge",
        shot1_visual="sings at the mic",
        shot2_visual="holds the final note",
        lyrics_shot1="Whoa, let the river bend,",
        lyrics_shot2="call out my name.",
    )
    p2_no_a2_txt = cov.build_cover_prompt(
        pass_kind="pass2",
        n_pictures=2,
        subject_desc="a female singer",
        scene_desc="an amber-lit lounge",
        shot1_visual="sings at the mic",
        shot2_visual="holds the final note",
        lyrics_shot1="Whoa, let the river bend.",
        lyrics_shot2="Call out my name.",
        include_audio2=False,
    )
    p1p_txt = cov.build_cover_prompt(
        pass_kind="1pass",
        n_pictures=2,
        subject_desc="a female singer",
        scene_desc="an amber-lit lounge",
        shot1_visual="sings at the mic",
        shot2_visual="holds the final note",
        lyrics_shot1="Whoa, let the river bend.",
        lyrics_shot2="Call out my name.",
    )

    g1 = cov.build_pass1_graph(
        ref_images=["a.jpg", "b.jpg"],
        source_audio="src.mp3",
        source_start_s=24.750,
        prompt=p1_txt,
        prefix="Video/test_cov",
    )
    g1_pika = cov.build_pass1_graph(
        ref_images=["a.jpg", "b.jpg"],
        source_audio="src.mp3",
        source_start_s=24.750,
        prompt=p1_txt,
        prefix="Video/test_cov_pika",
        use_pika=True,
    )
    g1_294 = cov.build_pass1_graph(
        ref_images=["a.jpg", "b.jpg"],
        source_audio="src.mp3",
        source_start_s=0.0,
        prompt=p1_294_txt,
        prefix="Video/test_cov294",
        length=294,
    )
    assert g1["82_frz"]["class_type"] == "MiniMaxH3FreezeAudio"
    assert g1["82_frz"]["inputs"]["audio_mask"] == 0.0
    assert "18" not in g1
    assert g1["87_sig"]["class_type"] == "BasicScheduler"
    assert g1["50_p1"]["inputs"]["size_policy"] == "max"
    assert g1["121"]["inputs"]["verbose"] is True
    assert g1_pika["18"]["class_type"] == "MiniMaxH3LoRABranch"
    assert g1_pika["50_p1"]["inputs"]["size_policy"] == "tiered"
    assert "size_policy.dit_short_edge" not in g1_pika["50_p1"]["inputs"]
    assert g1_294["132"]["inputs"]["length"] == 294

    # Default Pass 2: release-only (all gains == 1.0, end_percent == 0.40)
    g2_rel = cov.build_pass2_graph(
        ref_images=["a.jpg", "b.jpg"],
        ref_audio="ref.mp3",
        ref_audio_start_s=39.000,
        ref_audio_dur_s=4.750,
        source_audio="src.mp3",
        source_start_s=24.750,
        pass1_video_latent="Video/test_cov/pass1_video_00001_.latent [output]",
        prompt=p2_txt,
        prefix="Video/test_cov",
    )
    assert all(n["class_type"] != "MiniMaxH3QueryRouter" for n in g2_rel.values())
    assert "18" not in g2_rel
    assert g2_rel["50_p1"]["inputs"]["size_policy"] == "max"
    assert g2_rel["43_trim1"]["class_type"] == "TrimAudioDuration"
    assert abs(g2_rel["43_trim1"]["inputs"]["duration"] - 4.750) < 1e-6
    assert abs(g2_rel["43_trim2"]["inputs"]["duration"] - 10.175) < 1e-4
    ar = g2_rel["123_ar"]["inputs"]
    assert ar["melody_source"] == "ref_audio_2"
    assert ar["melody_gain_early"] == 1.0 and ar["melody_gain_late"] == 1.0
    assert ar["timbre_gain_early"] == 1.0 and ar["timbre_gain_late"] == 1.0
    assert ar["melody_end_percent"] == 0.40 and ar["end_percent"] == 0.40
    assert ar["melody_clean_level"] == 1.0
    assert ar["split_block"] == 38

    # Pass 2 --no-router
    g2_nor = cov.build_pass2_graph(
        ref_images=["a.jpg", "b.jpg"],
        ref_audio="ref.mp3",
        ref_audio_start_s=39.000,
        ref_audio_dur_s=4.750,
        source_audio="src.mp3",
        source_start_s=24.750,
        pass1_video_latent="Video/test_cov/pass1_video_00001_.latent [output]",
        prompt=p2_txt,
        prefix="Video/test_cov",
        use_router=False,
    )
    assert "123_ar" not in g2_nor
    assert g2_nor["87_sig"]["inputs"]["model"] == ["121", 0]
    assert g2_nor["88_guid"]["inputs"]["model"] == ["121", 0]

    # Pass 2 --no-router --no-sol --attention-backend "pytorch attention" (dense PyTorch control)
    g2_dense = cov.build_pass2_graph(
        ref_images=["a.jpg", "b.jpg"],
        ref_audio="ref.mp3",
        ref_audio_start_s=39.000,
        ref_audio_dur_s=4.750,
        source_audio="src.mp3",
        source_start_s=24.750,
        pass1_video_latent="Video/test_cov/pass1_video_00001_.latent [output]",
        prompt=p2_txt,
        prefix="Video/test_cov_dense",
        use_router=False,
        use_sol=False,
        attention_backend="pytorch attention",
    )
    assert "121" not in g2_dense and "123_ar" not in g2_dense
    assert g2_dense["158"]["inputs"]["attention"] == "pytorch attention"
    assert g2_dense["87_sig"]["inputs"]["model"] == ["158", 0]
    assert g2_dense["88_guid"]["inputs"]["model"] == ["158", 0]

    # Pass 2 --no-audio2 (ceiling control)
    g2_ceil = cov.build_pass2_graph(
        ref_images=["a.jpg", "b.jpg"],
        ref_audio="ref.mp3",
        ref_audio_start_s=39.000,
        ref_audio_dur_s=4.750,
        source_audio="src.mp3",
        source_start_s=24.750,
        pass1_video_latent="Video/test_cov/pass1_video_00001_.latent [output]",
        prompt=p2_no_a2_txt,
        prefix="Video/test_cov",
        include_audio2=False,
    )
    assert "33_ref2" not in g2_ceil and "123_ar" not in g2_ceil
    assert g2_ceil["132"]["inputs"]["references"] == ["52_ref1", 0]

    # 1pass joint AV graph (no LoadLatent, no AudioRefineMask)
    g1p = cov.build_1pass_graph(
        ref_images=["a.jpg", "b.jpg"],
        ref_audio="ref.mp3",
        ref_audio_start_s=39.000,
        ref_audio_dur_s=4.750,
        source_audio="src.mp3",
        source_start_s=24.750,
        prompt=p1p_txt,
        prefix="Video/test_cov_1p",
    )
    assert all(n["class_type"] not in ("LoadLatent", "MiniMaxH3AudioRefineMask", "MiniMaxH3QueryRouter") for n in g1p.values())
    assert g1p["89_run"]["inputs"]["latent_image"] == ["26_w1", 1]
    assert g1p["97_vhs"]["class_type"] == "VHS_VideoCombine"

    # Optional in-graph AudioAdjustVolume wiring (Pass 1 & Pass 2)
    g1_vol = cov.build_pass1_graph(
        ref_images=["a.jpg"],
        source_audio="src.mp3",
        source_start_s=24.0,
        prompt=p1_txt,
        prefix="Video/test_cov_vol",
        source_volume_db=-8,
    )
    assert g1_vol["81_vol"]["class_type"] == "AudioAdjustVolume"
    assert g1_vol["81_vol"]["inputs"]["volume"] == -8
    assert g1_vol["82_frz"]["inputs"]["audio"] == ["81_vol", 0]

    g2_vol = cov.build_pass2_graph(
        ref_images=["a.jpg"],
        ref_audio="ref.mp3",
        ref_audio_start_s=39.0,
        ref_audio_dur_s=4.75,
        source_audio="src.mp3",
        source_start_s=24.0,
        pass1_video_latent="Video/test_cov/pass1_video_00001_.latent [output]",
        prompt=p2_txt,
        prefix="Video/test_cov_vol",
        ref1_volume_db=-3,
        ref2_volume_db=-9,
    )
    assert g2_vol["44_vol1"]["class_type"] == "AudioAdjustVolume" and g2_vol["44_vol1"]["inputs"]["volume"] == -3
    assert g2_vol["52_ref1"]["inputs"]["audio"] == ["44_vol1", 0]
    assert g2_vol["44_vol2"]["class_type"] == "AudioAdjustVolume" and g2_vol["44_vol2"]["inputs"]["volume"] == -9
    assert g2_vol["52_ref2"]["inputs"]["audio"] == ["44_vol2", 0]

    manifest = cov.build_audio_chain_manifest(
        mode="2pass",
        ref_audio="ref.mp3",
        ref_audio_start_s=39.0,
        ref_audio_dur_s=4.75,
        source_audio="src.mp3",
        source_start_s=24.75,
        length=243,
        steps=28,
        include_audio2=True,
        use_router=True,
        split_block=38,
        melody_gain_early=1.0,
        melody_gain_late=1.0,
        timbre_gain_early=1.0,
        timbre_gain_late=1.0,
        melody_end_percent=0.40,
        end_percent=None,
        melody_clean_level=1.0,
    )
    assert manifest["audio_ref_router"]["any_logit_bias_active"] is False
    assert manifest["audio_ref_router"]["post_release_routing_active"] is False
    assert manifest["pass1_freeze_audio"]["backbone"] == "Base-28"
    assert manifest["attention_backend"] == "comfy kitchen attention"
    assert manifest["sol_attention"]["node"] == "MiniMaxH3Sol"

    manifest_dense = cov.build_audio_chain_manifest(
        mode="2pass",
        ref_audio="ref.mp3",
        ref_audio_start_s=39.0,
        ref_audio_dur_s=4.75,
        source_audio="src.mp3",
        source_start_s=24.75,
        length=243,
        steps=50,
        include_audio2=True,
        use_router=False,
        split_block=38,
        melody_gain_early=1.0,
        melody_gain_late=1.0,
        timbre_gain_early=1.0,
        timbre_gain_late=1.0,
        melody_end_percent=0.40,
        end_percent=None,
        melody_clean_level=1.0,
        use_pika_pass1=True,
        use_sol=False,
        attention_backend="pytorch attention",
    )
    assert manifest_dense["pass1_freeze_audio"]["backbone"] == "Pika-6"
    assert manifest_dense["attention_backend"] == "pytorch attention"
    assert manifest_dense["sol_attention"] is None

    # Pass 1 query router + AudioAttentionGain wiring & Pass 2 preserve_lip_sync + collision guard
    p1_nl = cov.build_cover_prompt(
        pass_kind="pass1",
        n_pictures=2,
        subject_desc="a female singer",
        scene_desc="an amber-lit lounge",
        shot1_visual="sings at the mic",
        no_lyrics=True,
    )
    p2_nl = cov.build_cover_prompt(
        pass_kind="pass2",
        n_pictures=2,
        subject_desc="a female singer",
        scene_desc="an amber-lit lounge",
        shot1_visual="sings at the mic",
        no_lyrics=True,
    )
    g1_qr_ag = cov.build_pass1_graph(
        ref_images=["a.jpg", "b.jpg"],
        source_audio="src.mp3",
        source_start_s=24.750,
        prompt=p1_nl,
        prefix="Video/test_cov_qr_ag",
        pass1_query_router=True,
        pass1_audio_key_gain=2.0,
        pass1_audio_value_gain=1.5,
    )
    assert g1_qr_ag["122_qr"]["class_type"] == "MiniMaxH3QueryRouter"
    assert g1_qr_ag["122_qr"]["inputs"]["section_split"] == "soundscape_to_audio"
    assert g1_qr_ag["124_ag"]["class_type"] == "MiniMaxH3AudioAttentionGain"
    assert g1_qr_ag["124_ag"]["inputs"]["key_gain"] == 2.0
    assert g1_qr_ag["87_sig"]["inputs"]["model"] == ["124_ag", 0]

    _assert_raises(
        cov.build_pass1_graph,
        ref_images=["a.jpg", "b.jpg"],
        source_audio="src.mp3",
        source_start_s=24.750,
        prompt=p1_nl,
        prefix="Video/test_cov_ag_bad",
        pass1_query_router=False,
        pass1_audio_key_gain=2.0,
        attention_backend="comfy kitchen attention",
    )

    g2_pls = cov.build_pass2_graph(
        ref_images=["a.jpg", "b.jpg"],
        ref_audio="ref.mp3",
        ref_audio_start_s=39.000,
        ref_audio_dur_s=4.750,
        source_audio="src.mp3",
        source_start_s=24.750,
        pass1_video_latent="Video/test_cov/pass1_video_00001_.latent [output]",
        prompt=p2_nl,
        prefix="Video/test_cov_pls",
        preserve_lip_sync=True,
    )
    assert g2_pls["125_pls"]["class_type"] == "MiniMaxH3QueryRouter"
    assert g2_pls["125_pls"]["inputs"]["aud_to_vid_gain"] == 0.0
    assert g2_pls["125_pls"]["inputs"]["aud_to_vid_mode"] == "preserve_lip_sync"
    assert g2_pls["87_sig"]["inputs"]["model"] == ["125_pls", 0]

    _assert_raises(
        cov.build_pass2_graph,
        ref_images=["a.jpg", "b.jpg"],
        ref_audio="ref.mp3",
        ref_audio_start_s=39.000,
        ref_audio_dur_s=4.750,
        source_audio="src.mp3",
        source_start_s=24.750,
        pass1_video_latent="Video/test_cov/pass1_video_00001_.latent [output]",
        prompt=p2_nl,
        prefix="Video/test_cov_bad",
        melody_gain_late=0.0,
        preserve_lip_sync=True,
    )

    for name, g in (
        ("pass1_base", g1),
        ("pass1_pika", g1_pika),
        ("pass1_294", g1_294),
        ("pass1_qr_ag", g1_qr_ag),
        ("pass2_release_only", g2_rel),
        ("pass2_pls", g2_pls),
        ("pass2_no_router", g2_nor),
        ("pass2_dense", g2_dense),
        ("pass2_ceiling", g2_ceil),
        ("1pass", g1p),
    ):
        carriers = [n for n in g.values() if n["class_type"] == "MiniMaxH3PromptOnReferences"]
        assert len(carriers) == 1, f"{name}: expected 1 prompt carrier"
        results = pg.grade(carriers[0], g, name)
        fails = [msg for lvl, msg in results if lvl == "FAIL"]
        assert not fails, f"{name} preflight FAILs: {fails}"
        price_lines = pg.price(carriers[0], g)
        assert price_lines, f"{name} preflight price returned empty"

    p_dc = cov.build_dual_channel_prompt(
        n_pictures=2,
        lyrics_shot1="Whoa, let the river bend.",
        length=243,
    )
    assert "<Audio 1>" in p_dc and "<Audio 2>" not in p_dc and "<d>[English]" in p_dc
    g_dc = cov.build_dual_channel_cover_graph(
        ref_images=["a.jpg", "b.jpg"],
        ref_audio="ref.mp3",
        ref_audio_start_s=44.50,
        ref_audio_dur_s=10.25,
        source_audio="src.mp3",
        source_start_s=22.750,
        prompt=p_dc,
        prefix="Video/test_cov_dc",
        unfreeze_step=17,
    )
    assert g_dc["82_frz"]["class_type"] == "MiniMaxH3FreezeAudioChannel"
    assert g_dc["84_spl"]["class_type"] == "SplitSigmas" and g_dc["84_spl"]["inputs"]["step"] == 17
    assert g_dc["90_ufrz"]["class_type"] == "MiniMaxH3UnfreezeAudioChannel"
    assert "43_trim2" not in g_dc
    dc_carriers = [n for n in g_dc.values() if n["class_type"] == "MiniMaxH3PromptOnReferences"]
    assert len(dc_carriers) == 1
    dc_fails = [msg for lvl, msg in pg.grade(dc_carriers[0], g_dc, "dual_channel") if lvl == "FAIL"]
    assert not dc_fails, f"dual_channel preflight FAILs: {dc_fails}"

    m_dc = cov.build_audio_chain_manifest(
        mode="dual_channel",
        ref_audio="ref.mp3",
        ref_audio_start_s=44.5,
        ref_audio_dur_s=10.25,
        source_audio="src.mp3",
        source_start_s=22.75,
        length=243,
        steps=28,
        include_audio2=True,
        use_router=True,
        split_block=38,
        melody_gain_early=2.5,
        melody_gain_late=0.0,
        timbre_gain_early=0.35,
        timbre_gain_late=2.5,
        melody_end_percent=0.48,
        end_percent=1.0,
        melody_clean_level=1.0,
        preserve_lip_sync=True,
        unfreeze_step=17,
        frozen_channel="left",
        source_gain_db=-10.0,
        seed=420242,
    )
    assert m_dc["audio_ref_router"]["wired"] is False
    assert m_dc["audio_ref_router"]["query_router_wired"] is False
    assert all("<Audio 2>" not in item["role"] for item in m_dc["native_audio_inputs"])
    assert m_dc["dual_channel_unfreeze"]["unfreeze_step"] == 17
    assert m_dc["dual_channel_unfreeze"]["unfreeze_noise_seed"] == 421251


def main() -> int:
    for fn in (check_timing_and_budget, check_fun_minimal_prompts, check_graphs_and_preflight):
        case(fn.__name__, fn)
    return finish()


if __name__ == "__main__":
    raise SystemExit(main())

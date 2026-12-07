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
    # Over target_dur (upstream SGLang & MiniMaxH3EncodeReferences cap every <Audio> ref to length / 24 fps)
    _assert_raises(
        cov.validate_cover_timing,
        length=192, source_start_s=0.0, ref_audio_start_s=0.0, ref_audio_dur_s=9.25, check_audio_budget=False,
    )
    # Pass 1 does not wire <Audio> refs, so length=294 is allowed when check_audio_budget=False
    dur294 = cov.validate_cover_timing(
        length=294, source_start_s=0.0, ref_audio_start_s=0.0, ref_audio_dur_s=4.75, check_audio_budget=False
    )
    assert abs(dur294 - 12.25) < 1e-9


_SAMPLE_PASS1_PROMPT = """subject_definitions:
<Subject 1> is the woman with shoulder-length auburn hair in a cream knit sweater from <Picture 1> and <Picture 2>.

summary:
[reference generation] <Subject 1> sings in a small wood-paneled studio lit by warm amber floor lamps.

retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - <Subject 1>'s face, hair, and sweater from <Picture 1> and <Picture 2> are retained.

detailed_description:
The target video is shot on warm 35mm film in a dim amber-lit recording room.
[Shot 1] A steady medium shot frames <Subject 1> standing at a condenser microphone in the wood-paneled studio. <Subject 1> (S1) sings in a clear breathy voice: <d>[English] Whoa, let the river bend and call out my name.</d> Her lips close softly after the final word.

overall_soundscape:
Quiet wooden studio room tone with soft vocal presence continues throughout the shot.

non_diegetic_music:
N/A
"""

_SAMPLE_PASS2_TWO_AUDIO_PROMPT = """subject_definitions:
<Subject 1> is the woman with shoulder-length auburn hair in a cream knit sweater from <Picture 1> and <Picture 2>.
<Audio 1> is the target vocal timbre reference for <Subject 1> (S1).
<Audio 2> is the melodic contour and rhythmic phrasing guide for the song.

summary:
[reference generation + audio reference] <Subject 1> sings in a small wood-paneled studio lit by warm amber floor lamps, using <Audio 1>'s vocal timbre while following the melodic phrasing of <Audio 2>.

retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - <Subject 1>'s face, hair, and sweater from <Picture 1> and <Picture 2> are retained.
<Audio 1>: reference - <Subject 1> adopts <Audio 1>'s vocal timbre.
<Audio 2>: reference - the sung line follows <Audio 2>'s melodic contour and phrasing.

detailed_description:
The target video is shot on warm 35mm film in a dim amber-lit recording room.
[Shot 1] A steady medium shot frames <Subject 1> standing at a condenser microphone in the wood-paneled studio. <Subject 1> (S1) sings in the vocal timbre referenced from <Audio 1> along the melodic contour of <Audio 2>: <d>[English] Whoa, let the river bend and call out my name.</d> Her lips close softly after the final word.

overall_soundscape:
Quiet wooden studio room tone with warm close-mic vocal acoustics continues throughout the shot.

non_diegetic_music:
N/A
"""

_SAMPLE_SINGLE_AUDIO_PROMPT = """subject_definitions:
<Subject 1> is the woman with shoulder-length auburn hair in a cream knit sweater from <Picture 1> and <Picture 2>.
<Audio 1> is the target vocal timbre and musical world reference for <Subject 1> (S1).

summary:
[reference generation + audio reference] <Subject 1> sings in a small wood-paneled studio lit by warm amber floor lamps, using <Audio 1>'s voice and musical feel.

retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - <Subject 1>'s face, hair, and sweater from <Picture 1> and <Picture 2> are retained.
<Audio 1>: reference - <Subject 1> adopts <Audio 1>'s vocal timbre and musical feel.

detailed_description:
The target video is shot on warm 35mm film in a dim amber-lit recording room.
[Shot 1] A steady medium shot frames <Subject 1> standing at a condenser microphone in the wood-paneled studio. <Subject 1> (S1) sings in the voice referenced from <Audio 1>: <d>[English] Whoa, let the river bend and call out my name.</d> Her lips close softly after the final word.

overall_soundscape:
Quiet wooden studio room tone with warm close-mic vocal acoustics continues throughout the shot.

non_diegetic_music:
N/A
"""


def check_prompt_file_validation_and_no_boilerplate() -> None:
    import contextlib
    import io
    import tempfile

    # Hardcoded boilerplate prompt builders must stay deleted so cover runs always use real authored prompts.
    assert not hasattr(cov, "build_cover_prompt")
    assert not hasattr(cov, "build_dual_channel_prompt")

    with tempfile.TemporaryDirectory() as td:
        p1 = Path(td) / "p1.txt"
        p2 = Path(td) / "p2.txt"
        p_dc = Path(td) / "p_dc.txt"
        p_bad = Path(td) / "p_bad.txt"
        p1.write_text(_SAMPLE_PASS1_PROMPT, encoding="utf-8")
        p2.write_text(_SAMPLE_PASS2_TWO_AUDIO_PROMPT, encoding="utf-8")
        p_dc.write_text(_SAMPLE_SINGLE_AUDIO_PROMPT, encoding="utf-8")
        p_bad.write_text("just a loose unformatted prompt with no sections", encoding="utf-8")

        err_buf = io.StringIO()
        with contextlib.redirect_stderr(err_buf):
            txt1 = cov.load_and_validate_prompt(p1, n_pictures=2, n_audios=0, length=243, label="pass1")
            assert "<d>[English]" in txt1 and "<Audio " not in txt1
            txt2 = cov.load_and_validate_prompt(p2, n_pictures=2, n_audios=2, length=243, label="pass2")
            assert "<Audio 1>" in txt2 and "<Audio 2>" in txt2
            txtdc = cov.load_and_validate_prompt(p_dc, n_pictures=2, n_audios=1, length=243, label="dc")
            assert "<Audio 1>" in txtdc and "<Audio 2>" not in txtdc
        assert err_buf.getvalue() == "", f"concise <d> cover prompts should emit 0 warnings, got: {err_buf.getvalue()!r}"

        # Unformatted prompt or ref-count mismatch must fail contract validation.
        _assert_raises(cov.load_and_validate_prompt, p_bad, n_pictures=2, n_audios=1, length=243)
        _assert_raises(cov.load_and_validate_prompt, p1, n_pictures=2, n_audios=1, length=243)
        _assert_raises(cov.load_and_validate_prompt, p_dc, n_pictures=2, n_audios=2, length=243)


def check_graphs_and_preflight() -> None:
    p1_txt = _SAMPLE_PASS1_PROMPT
    p1_294_txt = _SAMPLE_PASS1_PROMPT
    p2_txt = _SAMPLE_PASS2_TWO_AUDIO_PROMPT
    p2_no_a2_txt = _SAMPLE_SINGLE_AUDIO_PROMPT
    p1p_txt = _SAMPLE_PASS2_TWO_AUDIO_PROMPT

    g1 = cov.build_pass1_graph(
        ref_images=["a.jpg", "b.jpg"],
        source_audio="src.mp3",
        source_start_s=24.750,
        prompt=p1_txt,
        prefix="Video/test_cov",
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
    assert g1["86_samp"]["inputs"]["sampler_name"] == "euler"
    assert g1["87_sig"]["class_type"] == "BasicScheduler"
    assert g1["87_sig"]["inputs"]["steps"] == cov.DEFAULT_STEPS == 16
    assert g1["50_p1"]["inputs"]["size_policy"] == "max"
    assert g1["121"]["inputs"]["verbose"] is True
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
        source_audio="src_0st.wav",
        source_start_s=0.0,
        pass2_source_audio="src_m3st.wav",
        pass2_source_start_s=0.0,
        length=243,
        steps=16,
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
    assert manifest["pass1_freeze_audio"]["backbone"] == "Base-16"
    assert manifest["pass1_freeze_audio"]["file"] == "src_0st.wav"
    assert manifest["native_audio_inputs"][1]["file"] == "src_m3st.wav"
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
        steps=28,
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
        use_sol=False,
        attention_backend="pytorch attention",
    )
    assert manifest_dense["pass1_freeze_audio"]["backbone"] == "Base-28"
    assert manifest_dense["attention_backend"] == "pytorch attention"
    assert manifest_dense["sol_attention"] is None

    # Pass 1 query router + AudioAttentionGain wiring & Pass 2 preserve_lip_sync + collision guard
    p1_nl = _SAMPLE_PASS1_PROMPT
    p2_nl = _SAMPLE_PASS2_TWO_AUDIO_PROMPT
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
        ("pass1_294", g1_294),
        ("pass1_qr_ag", g1_qr_ag),
        ("pass2_release_only", g2_rel),
        ("pass2_pls", g2_pls),
        ("pass2_no_router", g2_nor),
        ("pass2_dense", g2_dense),
        ("pass2_ceiling", g2_ceil),
        ("1pass", g1p),
    ):
        assert all(n["class_type"] not in ("MiniMaxH3LoRABranch", "ManualSigmas") for n in g.values()), (
            f"{name}: cover graph must never emit Pika/distill LoRA or ManualSigmas"
        )
        carriers = [n for n in g.values() if n["class_type"] == "MiniMaxH3PromptOnReferences"]
        assert len(carriers) == 1, f"{name}: expected 1 prompt carrier"
        results = pg.grade(carriers[0], g, name)
        fails = [msg for lvl, msg in results if lvl == "FAIL"]
        warns = [msg for lvl, msg in results if lvl == "WARN"]
        assert not fails, f"{name} preflight FAILs: {fails}"
        assert not warns, f"{name} preflight WARNs on concise <d> cover prompt: {warns}"
        price_lines = pg.price(carriers[0], g)
        assert price_lines, f"{name} preflight price returned empty"

    p_dc = _SAMPLE_SINGLE_AUDIO_PROMPT
    assert "<Audio 1>" in p_dc and "<Audio 2>" not in p_dc and "<d>[English]" in p_dc
    assert cov.default_unfreeze_step(16) == 10
    assert cov.default_unfreeze_step(28) == 17
    g_dc_16 = cov.build_dual_channel_cover_graph(
        ref_images=["a.jpg", "b.jpg"],
        ref_audio="ref.mp3",
        ref_audio_start_s=44.50,
        ref_audio_dur_s=10.00,
        source_audio="src.mp3",
        source_start_s=22.750,
        prompt=p_dc,
        prefix="Video/test_cov_dc16",
    )
    assert g_dc_16["87_sig"]["inputs"]["steps"] == 16
    assert g_dc_16["84_spl"]["inputs"]["step"] == 10
    g_dc = cov.build_dual_channel_cover_graph(
        ref_images=["a.jpg", "b.jpg"],
        ref_audio="ref.mp3",
        ref_audio_start_s=44.50,
        ref_audio_dur_s=10.00,
        source_audio="src.mp3",
        source_start_s=22.750,
        prompt=p_dc,
        prefix="Video/test_cov_dc",
        steps=28,
        unfreeze_step=17,
    )
    assert g_dc["82_frz"]["class_type"] == "MiniMaxH3FreezeAudioChannel"
    assert g_dc["84_spl"]["class_type"] == "SplitSigmas" and g_dc["84_spl"]["inputs"]["step"] == 17
    assert g_dc["90_ufrz"]["class_type"] == "MiniMaxH3UnfreezeAudioChannel"
    assert "43_trim2" not in g_dc
    dc_carriers = [n for n in g_dc.values() if n["class_type"] == "MiniMaxH3PromptOnReferences"]
    assert len(dc_carriers) == 1
    dc_results = pg.grade(dc_carriers[0], g_dc, "dual_channel")
    dc_fails = [msg for lvl, msg in dc_results if lvl == "FAIL"]
    dc_warns = [msg for lvl, msg in dc_results if lvl == "WARN"]
    assert not dc_fails, f"dual_channel preflight FAILs: {dc_fails}"
    assert not dc_warns, f"dual_channel preflight WARNs on concise <d> cover prompt: {dc_warns}"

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
        source_gain_db=0.0,
        seed=420242,
    )
    assert m_dc["audio_ref_router"]["wired"] is False
    assert m_dc["audio_ref_router"]["query_router_wired"] is False
    assert all("<Audio 2>" not in item["role"] for item in m_dc["native_audio_inputs"])
    assert m_dc["dual_channel_unfreeze"]["unfreeze_step"] == 17
    assert m_dc["dual_channel_unfreeze"]["unfreeze_noise_seed"] == 421251


def check_cover_pack_and_cli_parse() -> None:
    import contextlib
    import io
    import json
    import tempfile

    # 1. Help formatting must not crash under Python 3.14 argparse %-interpolation (`0.88%%`).
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            cov._parse_args(["--help"])
        except SystemExit as exc:
            assert exc.code == 0, f"unexpected --help exit code: {exc.code}"
    help_txt = buf.getvalue()
    assert "--cover-pack" in help_txt and "--pass2-source-audio" in help_txt
    assert "--prompt-file" in help_txt and "--pass1-prompt-file" in help_txt and "--pass2-prompt-file" in help_txt
    assert "--pass1-pika" not in help_txt
    assert "--subject-desc" not in help_txt and "--lyrics-shot1" not in help_txt

    # 2. Removed flags (--pass1-pika, --subject-desc) must be rejected by CLI parser.
    for bad_flag in (["--pass1-pika"], ["--subject-desc", "x"]):
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                cov._parse_args(["--job-subdir", "x", "--ref-images", "a.png", *bad_flag])
            raise AssertionError(f"{bad_flag} unexpectedly accepted")
        except SystemExit as exc:
            assert exc.code != 0

    # 3. --cover-pack auto-wiring across 2pass, dual_channel, --use-melody-shelf, prompt files, and explicit CLI overrides.
    with tempfile.TemporaryDirectory() as td:
        pack_dir = Path(td) / "bjork_pack_192f"
        pack_dir.mkdir(parents=True)
        manifest_path = pack_dir / "manifest.json"
        p1_file = pack_dir / "p1.txt"
        p2_file = pack_dir / "p2.txt"
        dc_file = pack_dir / "dc.txt"
        p1_file.write_text(_SAMPLE_PASS1_PROMPT, encoding="utf-8")
        p2_file.write_text(_SAMPLE_PASS2_TWO_AUDIO_PROMPT, encoding="utf-8")
        dc_file.write_text(_SAMPLE_SINGLE_AUDIO_PROMPT, encoding="utf-8")
        manifest_data = {
            "job": "bjork_pack_192f",
            "window": {
                "length_frames": 192,
                "ref1_short_dur_s": 4.5,
                "ref1_long_dur_s": 8.0,
            },
            "lyrics_d": "<d>[English] And now that I am leaving.</d>",
            "recommended_source_gain_db": 0.0,
            "slices": {
                "ref1_short_mix": {"name": "ref1_4.50s.wav", "duration_s": 4.5},
                "ref1_long_mix": {"name": "ref1_8.00s.wav", "duration_s": 8.0},
                "src_vocals_0st": {"name": "src_voc_0st.wav", "duration_s": 8.0},
                "src_vocals_key_matched": {"name": "src_voc_m3st.wav", "duration_s": 8.0},
                "src_melody_guide": {"name": "src_voc_m3st.wav", "duration_s": 8.0},
                "src_vocals_melody_shelf": {"name": "src_voc_m3st_shelf2000hz.wav", "duration_s": 8.0},
            },
        }
        manifest_path.write_text(json.dumps(manifest_data), encoding="utf-8")

        # Missing prompt files must be rejected cleanly.
        _assert_raises(
            cov.resolve_cli_cover_args,
            cov._parse_args([
                "--job-subdir", "no_prompt", "--mode", "2pass",
                "--cover-pack", str(manifest_path),
                "--ref-images", "bjork.png",
            ]),
        )
        _assert_raises(
            cov.resolve_cli_cover_args,
            cov._parse_args([
                "--job-subdir", "no_dc_prompt", "--mode", "dual_channel",
                "--cover-pack", str(manifest_path),
                "--ref-images", "bjork.png",
            ]),
        )

        # 2pass inherits ref1_short_mix, Pass-1 unshifted 0st, Pass-2 key-matched guide, 16 steps, 0 dB gain
        a_2p = cov.resolve_cli_cover_args(
            cov._parse_args([
                "--job-subdir", "t2p", "--mode", "2pass",
                "--cover-pack", str(manifest_path),
                "--ref-images", "bjork.png",
                "--pass1-prompt-file", str(p1_file),
                "--pass2-prompt-file", str(p2_file),
            ])
        )
        assert a_2p.length == 192 and a_2p.steps == 16
        assert a_2p.ref_audio == "bjork_pack_192f/ref1_4.50s.wav" and a_2p.ref_audio_dur_s == 4.5
        assert a_2p.source_audio == "bjork_pack_192f/src_voc_0st.wav"
        assert a_2p.pass2_source_audio == "bjork_pack_192f/src_voc_m3st.wav"
        assert a_2p.source_gain_db == 0.0

        # 2pass with --pass1-latent may omit --pass1-prompt-file and use --prompt-file for Pass 2
        a_p2only = cov.resolve_cli_cover_args(
            cov._parse_args([
                "--job-subdir", "tp2", "--mode", "2pass",
                "--cover-pack", str(manifest_path),
                "--ref-images", "bjork.png",
                "--pass1-latent", "Video/x/pass1_video_00001_.latent [output]",
                "--prompt-file", str(p2_file),
            ])
        )
        assert a_p2only.pass1_prompt_file is None and a_p2only.pass2_prompt_file == str(p2_file)

        # dual_channel inherits ref1_long_mix, melody guide, 0 dB gain, and proportional unfreeze_step=10 at 16 steps
        a_dc = cov.resolve_cli_cover_args(
            cov._parse_args([
                "--job-subdir", "tdc", "--mode", "dual_channel",
                "--cover-pack", str(manifest_path),
                "--ref-images", "bjork.png",
                "--prompt-file", str(dc_file),
                "--use-melody-shelf",
            ])
        )
        assert a_dc.ref_audio == "bjork_pack_192f/ref1_8.00s.wav" and a_dc.ref_audio_dur_s == 8.0
        assert a_dc.source_audio == "bjork_pack_192f/src_voc_m3st_shelf2000hz.wav"
        assert a_dc.source_gain_db == 0.0 and a_dc.steps == 16 and a_dc.unfreeze_step == 10

        # Explicit CLI overrides win over --cover-pack
        a_ovr = cov.resolve_cli_cover_args(
            cov._parse_args([
                "--job-subdir", "tovr", "--mode", "dual_channel",
                "--cover-pack", str(manifest_path),
                "--ref-images", "bjork.png",
                "--prompt-file", str(dc_file),
                "--steps", "28",
                "--source-gain-db", "-4.0",
                "--ref-audio", "custom_ref.wav",
            ])
        )
        assert a_ovr.steps == 28 and a_ovr.unfreeze_step == 17
        assert a_ovr.source_gain_db == -4.0 and a_ovr.ref_audio == "custom_ref.wav"

        # 4. Bare CLI without --cover-pack refuses missing audio flags and defaults source_gain_db to -10.0 when provided
        _assert_raises(
            cov.resolve_cli_cover_args,
            cov._parse_args(["--job-subdir", "bare_bad", "--ref-images", "a.png", "--prompt-file", str(p2_file)]),
        )
        a_bare = cov.resolve_cli_cover_args(
            cov._parse_args([
                "--job-subdir", "bare_ok", "--mode", "2pass", "--ref-images", "a.png",
                "--ref-audio", "ref.wav", "--ref-audio-start-s", "0.0",
                "--source-audio", "p1.wav", "--source-start-s", "0.0",
                "--pass2-source-audio", "p2.wav", "--pass2-source-start-s", "2.0",
                "--pass1-prompt-file", str(p1_file),
                "--pass2-prompt-file", str(p2_file),
            ])
        )
        assert a_bare.source_audio == "p1.wav" and a_bare.pass2_source_audio == "p2.wav"
        assert a_bare.source_start_s == 0.0 and a_bare.pass2_source_start_s == 2.0
        assert a_bare.source_gain_db == -10.0 and a_bare.steps == 16

        # 5. --ref1-stem auto/mix/vocals selection + over-target ref1_long fallback to ref1_short
        manifest_voc = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_voc["ref1_stem"] = "vocals"
        manifest_voc["slices"]["ref1_short_vocals"] = {
            "name": "ref1_voc_4.50s.wav", "duration_s": 4.5, "comfy_rel": "bjork_pack_192f/ref1_voc_4.50s.wav",
        }
        manifest_voc["slices"]["ref1_long_vocals"] = {
            "name": "ref1_voc_9.25s.wav", "duration_s": 9.25, "comfy_rel": "bjork_pack_192f/ref1_voc_9.25s.wav",
        }
        manifest_voc_path = pack_dir / "manifest_voc.json"
        manifest_voc_path.write_text(json.dumps(manifest_voc), encoding="utf-8")
        # auto honors manifest ref1_stem='vocals' and falls back from 9.25s (>8.0s target) to 4.50s in dual_channel
        a_voc_auto = cov.resolve_cli_cover_args(
            cov._parse_args([
                "--job-subdir", "tvoc", "--mode", "dual_channel",
                "--cover-pack", str(manifest_voc_path),
                "--ref-images", "bjork.png", "--prompt-file", str(dc_file),
            ])
        )
        assert a_voc_auto.ref_audio == "bjork_pack_192f/ref1_voc_4.50s.wav" and a_voc_auto.ref_audio_dur_s == 4.5
        # explicit --ref1-stem mix overrides manifest ref1_stem='vocals'
        a_mix_ovr = cov.resolve_cli_cover_args(
            cov._parse_args([
                "--job-subdir", "tmix", "--mode", "2pass",
                "--cover-pack", str(manifest_voc_path), "--ref1-stem", "mix",
                "--ref-images", "bjork.png",
                "--pass1-prompt-file", str(p1_file), "--pass2-prompt-file", str(p2_file),
            ])
        )
        assert a_mix_ovr.ref_audio == "bjork_pack_192f/ref1_4.50s.wav" and a_mix_ovr.ref_audio_dur_s == 4.5

        # 6. 3-ref split: --use-inst-ref3 auto-wires src_inst_ref3 as <Audio 3> and validates <= 15.0 s total
        manifest_3ref = json.loads(manifest_voc_path.read_text(encoding="utf-8"))
        manifest_3ref["slices"]["src_inst_ref3"] = {
            "name": "src_inst_2.50s.wav", "duration_s": 2.5, "comfy_rel": "bjork_pack_192f/src_inst_2.50s.wav",
        }
        manifest_3ref_path = pack_dir / "manifest_3ref.json"
        manifest_3ref_path.write_text(json.dumps(manifest_3ref), encoding="utf-8")
        a_3ref = cov.resolve_cli_cover_args(
            cov._parse_args([
                "--job-subdir", "t3ref", "--mode", "2pass",
                "--cover-pack", str(manifest_3ref_path), "--use-inst-ref3",
                "--ref-images", "bjork.png",
                "--pass1-prompt-file", str(p1_file), "--pass2-prompt-file", str(p2_file),
            ])
        )
        assert a_3ref.ref_audio_3 == "bjork_pack_192f/src_inst_2.50s.wav" and a_3ref.ref_audio_3_dur_s == 2.5
        g_3ref = cov.build_pass2_graph(
            ref_images=["a.jpg"],
            ref_audio=a_3ref.ref_audio,
            ref_audio_start_s=0.0,
            ref_audio_dur_s=4.5,
            source_audio="bjork_pack_192f/src_voc_0st.wav",
            source_start_s=0.0,
            pass1_video_latent="Video/x/pass1_video_00001_.latent [output]",
            prompt=_SAMPLE_PASS2_TWO_AUDIO_PROMPT,
            prefix="Video/t3ref",
            length=192,
            ref_audio_3=a_3ref.ref_audio_3,
            ref_audio_3_start_s=0.0,
            ref_audio_3_dur_s=2.5,
        )
        assert g_3ref["33_ref3"]["inputs"]["audio"] == "bjork_pack_192f/src_inst_2.50s.wav"
        assert g_3ref["52_ref3"]["inputs"]["references"] == ["52_ref2", 0]
        assert g_3ref["132"]["inputs"]["references"] == ["52_ref3", 0]
        # Over 15.0 s with 3rd ref (4.5 + 8.0 + 2.75 = 15.25 s) or < 2.0 s per-clip min must fail
        _assert_raises(
            cov.validate_cover_timing,
            length=192, source_start_s=0.0, ref_audio_start_s=0.0, ref_audio_dur_s=4.5,
            ref_audio_3_start_s=0.0, ref_audio_3_dur_s=2.75,
        )
        _assert_raises(
            cov.validate_cover_timing,
            length=192, source_start_s=0.0, ref_audio_start_s=0.0, ref_audio_dur_s=4.5,
            ref_audio_3_start_s=0.0, ref_audio_3_dur_s=1.75,
        )


def main() -> int:
    for fn in (
        check_timing_and_budget,
        check_prompt_file_validation_and_no_boilerplate,
        check_graphs_and_preflight,
        check_cover_pack_and_cli_parse,
    ):
        case(fn.__name__, fn)
    return finish()


if __name__ == "__main__":
    raise SystemExit(main())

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
    # Non-24-fps start
    _assert_raises(
        cov.validate_cover_timing,
        length=243, source_start_s=24.800, ref_audio_start_s=39.0, ref_audio_dur_s=4.75,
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


def check_fun_minimal_prompts() -> None:
    for pk in ("pass1", "pass2"):
        p = cov.build_cover_prompt(
            pass_kind=pk,
            n_pictures=2,
            subject_desc="a female singer",
            scene_desc="an amber-lit lounge",
            shot1_visual="sings cleanly at the mic",
            shot2_visual="sways gently under the spotlight",
            lyrics_shot1="Line one goes here,",
            lyrics_shot2="line two closes out.",
            length=243,
        )
        assert "overall_soundscape:\nNatural ambient atmosphere continues throughout the shot." in p
        assert "non_diegetic_music:\nN/A" in p
        ret = p.split("retention_analysis:", 1)[1].split("detailed_description:", 1)[0]
        assert "(S1)" not in ret
        if pk == "pass1":
            assert "<Audio " not in p
            assert "<d>" not in p
        else:
            assert "<Audio 1>" in p and "<Audio 2>" in p
            assert p.count("(S1)") >= 3  # subject_defs + Shot 1 + Shot 2


def check_graphs_and_preflight() -> None:
    p1_txt = cov.build_cover_prompt(
        pass_kind="pass1",
        n_pictures=2,
        subject_desc="a female singer",
        scene_desc="an amber-lit lounge",
        shot1_visual="sings at the mic",
        shot2_visual="holds the final note",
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
    g1 = cov.build_pass1_graph(
        ref_images=["a.jpg", "b.jpg"],
        source_audio="src.mp3",
        source_start_s=24.750,
        prompt=p1_txt,
        prefix="Video/test_cov",
    )
    g2 = cov.build_pass2_graph(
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

    assert g1["82_frz"]["class_type"] == "MiniMaxH3FreezeAudio"
    assert g1["82_frz"]["inputs"]["audio_mask"] == 0.0
    assert g1["18"]["class_type"] == "MiniMaxH3LoRABranch"
    assert all(n["class_type"] != "MiniMaxH3QueryRouter" for n in g2.values())
    assert "18" not in g2  # Pure Base-28 on Pass 2
    assert g2["43_trim1"]["class_type"] == "TrimAudioDuration"
    assert abs(g2["43_trim1"]["inputs"]["duration"] - 4.750) < 1e-6
    assert abs(g2["43_trim2"]["inputs"]["duration"] - 10.175) < 1e-4
    ar = g2["123_ar"]["inputs"]
    assert ar["melody_source"] == "ref_audio_2"
    assert ar["melody_clean_level"] == 1.0
    assert ar["timbre_gain_early"] == 0.25
    assert ar["timbre_gain_late"] == 2.5
    assert ar["split_block"] == 38

    for name, g in (("pass1", g1), ("pass2", g2)):
        carriers = [n for n in g.values() if n["class_type"] == "MiniMaxH3PromptOnReferences"]
        assert len(carriers) == 1, f"{name}: expected 1 prompt carrier"
        results = pg.grade(carriers[0], g, name)
        fails = [msg for lvl, msg in results if lvl == "FAIL"]
        assert not fails, f"{name} preflight FAILs: {fails}"
        price_lines = pg.price(carriers[0], g)
        assert price_lines, f"{name} preflight price returned empty"


def main() -> int:
    for fn in (check_timing_and_budget, check_fun_minimal_prompts, check_graphs_and_preflight):
        case(fn.__name__, fn)
    return finish()


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Offline CPU checks for `bench/h3_kinematic_cover.py` (3-pass Pure-Base H3 cover builder)."""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import h3_kinematic_cover as kc  # noqa: E402


def check_dual_clock_validation() -> None:
    for ok_len in (39, 90, 141, 192, 243, 294, 345):
        assert kc.validate_dual_clock_length(ok_len) == ok_len
    for bad_len in (124, 150, 200, 362):
        try:
            kc.validate_dual_clock_length(bad_len)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for off-grid length {bad_len}")


def check_pass1_graph() -> None:
    g = kc.build_pass1_kinematic_video_graph(
        ref_images=["job/ref_01.png", "job/ref_02.png"],
        freeze_audio_rel="job/target_voc_32k.wav",
        prompt="subject_definitions:\n<Subject 1> performer\n",
        filename_prefix="Video/job/raw/pass1",
        length=192,
    )
    class_types = {v["class_type"] for v in g.values()}
    assert "MiniMaxH3FreezeAudio" in class_types
    assert "MiniMaxH3QueryRouter" in class_types
    assert "MiniMaxH3AppendRefAudio" not in class_types, "Pass 1 must not attach <Audio 1>"
    assert not any("lora" in c.lower() for c in class_types), "Pass 1 must be Pure Base H3 (no LoRA)"
    for pid in ("50_p1", "50_p2"):
        assert g[pid]["inputs"]["size_policy"] == "max"
        assert g[pid]["inputs"]["size_policy.allow_upscale"] is False
    assert g["82_frz"]["inputs"]["level"] == "clip_guard"
    assert g["82_frz"]["inputs"]["audio_mask"] == 0.0
    assert g["122_qr"]["inputs"]["section_split"] == "soundscape_to_audio"


def check_pass2_graph() -> None:
    g = kc.build_pass2_ref_audio_2_cover_graph(
        ref_images=["job/ref_01.png", "job/ref_02.png"],
        ref_audio_1="job/performer_ref.wav",
        ref_audio_2="job/target_voc_32k.wav",
        frozen_video_rel="job/pass1_kinematic.mp4",
        prompt="subject_definitions:\n<Subject 1> performer\n",
        filename_prefix="Video/job/raw/pass2",
        length=243,
    )
    assert g["73_sep"]["class_type"] == "LTXVSeparateAVLatent"
    assert g["74_cat"]["class_type"] == "LTXVConcatAVLatent"
    assert g["75_refmask"]["class_type"] == "MiniMaxH3AudioRefineMask"
    assert g["75_refmask"]["inputs"]["video_mask"] == 0.0
    assert g["75_refmask"]["inputs"]["audio_mask"] == 1.0
    assert g["52_ref1"]["class_type"] == "MiniMaxH3AppendRefAudio"
    assert g["53_ref2"]["class_type"] == "MiniMaxH3AppendRefAudio"
    arr = g["123_arr"]["inputs"]
    assert g["123_arr"]["class_type"] == "MiniMaxH3AudioRefRouter"
    assert arr["melody_source"] == "ref_audio_2"
    assert arr["split_block"] == 38
    assert arr["melody_gain_late"] == 0.0
    assert arr["melody_end_percent"] == 0.48
    assert g["95_dec"]["class_type"] == "MiniMaxH3DecodeAudio"
    assert g["95_dec"]["inputs"]["level"] == "clip_guard"

    # Unguided kinematic control (use_router=False)
    g0 = kc.build_pass2_ref_audio_2_cover_graph(
        ref_images=["job/ref_01.png"],
        ref_audio_1="job/performer_ref.wav",
        ref_audio_2=None,
        frozen_video_rel="job/pass1_kinematic.mp4",
        prompt="subject_definitions:\n<Subject 1> performer\n",
        filename_prefix="Video/job/raw/pass2_arm0",
        length=192,
        use_router=False,
        observe_x0_prefix="Video/job/tweedie_raw/x0",
    )
    assert "123_arr" not in g0 and "53_ref2" not in g0
    assert g0["124_obs"]["class_type"] == "MiniMaxH3StepX0Observer"
    assert g0["124_obs"]["inputs"]["save_audio"] is True


def check_pass3_graph() -> None:
    g = kc.build_pass3_final_video_graph(
        ref_images=["job/ref_01.png", "job/ref_02.png"],
        pass2_audio_rel="job/pass2_cover_audio.flac",
        prompt="subject_definitions:\n<Subject 1> performer\n",
        filename_prefix="Video/job/raw/pass3",
        length=243,
    )
    assert g["80_aud"]["inputs"]["audio"] == "job/pass2_cover_audio.flac"
    assert g["82_frz"]["class_type"] == "MiniMaxH3FreezeAudio"
    assert g["92_vhs"]["class_type"] == "VHS_VideoCombine"
    assert g["132"]["inputs"]["length"] == 243


def main() -> int:
    for name, fn in (
        ("dual_clock_validation", check_dual_clock_validation),
        ("pass1_kinematic_video_graph", check_pass1_graph),
        ("pass2_ref_audio_2_cover_graph", check_pass2_graph),
        ("pass3_final_video_graph", check_pass3_graph),
    ):
        fn()
        print(f"  ok    {name}")
    print("\nall 4 kinematic cover checks ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

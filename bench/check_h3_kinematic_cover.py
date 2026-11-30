#!/usr/bin/env python3
"""Offline CPU checks for `bench/h3_kinematic_cover.py` (single & chained full-song Pure-Base H3 cover builder)."""

from __future__ import annotations

import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.io import wavfile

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
    assert kc.validate_context_frames(243, 39) == 39
    assert kc.context_frames_to_audio_steps(39) == 65
    assert kc.context_frames_to_audio_steps(90) == 150


def check_scalar_rms_norm_gain_cap() -> None:
    # Quiet -60 dBFS bleed must be capped at +12 dB (never boosted to -17 dBFS / 0.95 peak!)
    quiet = np.full((32000, 2), 1e-3, dtype=np.float32)
    out = kc._scalar_rms_norm(quiet, target_rms_db=-17.0, peak_cap=0.95, max_gain_db=12.0)
    expected = 1e-3 * (10.0 ** (12.0 / 20.0))
    assert abs(float(np.max(np.abs(out))) - expected) < 1e-5, (float(np.max(np.abs(out))), expected)


def check_parse_segment_spec() -> None:
    segs = kc.parse_segment_spec("8.50:74.00,gap=2.50,99.25:126.10,tail=1.65")
    assert len(segs) == 4
    assert segs[0]["kind"] == "slice" and math.isclose(segs[0]["duration_s"], 65.5)
    assert segs[1]["kind"] == "gap" and math.isclose(segs[1]["duration_s"], 2.5)
    assert segs[2]["kind"] == "slice" and math.isclose(segs[2]["duration_s"], 26.85)
    assert segs[3]["kind"] == "tail" and math.isclose(segs[3]["duration_s"], 1.65)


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


def check_chained_pass1_and_pass3_graphs() -> None:
    g = kc.build_pass1_kinematic_video_graph(
        ref_images=["job/ref_01.png", "job/ref_02.png"],
        freeze_audio_rel="job/full_voc_32k.wav",
        prompt="subject_definitions:\n<Subject 1> performer\n",
        filename_prefix="Video/job/raw/w01_pass1",
        length=243,
        start_seconds=8.5,
        context_frames=39,
        previous_video_latent_rel="job/windows/w00/pass1_video.latent",
        save_video_latent_prefix="Video/job/raw/w01_pass1_video",
        encode_full_track=True,
    )
    assert g["81_trk"]["class_type"] == "MiniMaxH3EncodeTrack"
    assert g["82_frz"]["class_type"] == "MiniMaxH3FreezeAudioWindow"
    assert g["82_frz"]["inputs"]["context_frames"] == 39
    assert g["82_frz"]["inputs"]["start_seconds"] == 8.5
    assert g["82_frz"]["inputs"]["previous"] == ["72_prevav", 0]
    assert g["70_prevv"]["class_type"] == "LoadLatent"
    assert g["93_savev"]["class_type"] == "SaveLatent"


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
    assert g["70_vid"]["class_type"] == "VHS_LoadVideoFFmpeg"
    assert g["70_vid"]["inputs"]["force_rate"] == 24
    assert g["70_vid"]["inputs"]["format"] == "None"
    assert g["70_vid"]["inputs"]["frame_load_cap"] == 243
    assert g["71_scale"]["class_type"] == "ImageScale"
    assert g["71_scale"]["inputs"]["crop"] == "center"
    assert g["72_venc"]["inputs"]["pixels"] == ["71_scale", 0]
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
    assert arr["melody_gain_early"] == 1.6
    assert arr["melody_gain_late"] == 0.0
    assert arr["melody_end_percent"] == 0.40
    assert g["95_dec"]["class_type"] == "MiniMaxH3DecodeAudio"
    assert g["95_dec"]["inputs"]["level"] == "clip_guard"

    # Chained Pass 2 with lossless video latent + previous audio tail lock + SaveLatent
    gc = kc.build_pass2_ref_audio_2_cover_graph(
        ref_images=["job/ref_01.png", "job/ref_02.png"],
        ref_audio_1="job/performer_ref.wav",
        ref_audio_2="job/windows/w01/target_voc_32k.wav",
        frozen_video_rel=None,
        frozen_video_latent_rel="job/windows/w01/pass1_video.latent",
        previous_audio_latent_rel="job/windows/w00/pass2_audio.latent",
        context_audio_steps=65,
        save_audio_latent_prefix="Video/job/raw/w01_pass2_audio",
        prompt="subject_definitions:\n<Subject 1> performer\n",
        filename_prefix="Video/job/raw/w01_pass2",
        length=243,
    )
    assert "70_vid" not in gc and gc["72_vlat"]["class_type"] == "LoadLatent"
    assert gc["76_preva"]["class_type"] == "LoadLatent"
    assert gc["75_refmask"]["inputs"]["previous_audio"] == ["76_preva", 0]
    assert gc["75_refmask"]["inputs"]["context_audio_steps"] == 65
    assert gc["97_savea"]["class_type"] == "SaveLatent"

    # Unguided / instrumental-only window (use_router=False)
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


def check_stitch_pass2_audio_unity() -> None:
    # Equal-amplitude Hann crossfade on two overlapping slices of a pure sine must reproduce the sine to <1e-4
    sr = kc.AUDIO_SR
    win_samps = int(round((243 / 24.0) * sr))
    stride_samps = int(round((204 / 24.0) * sr))
    total = win_samps + stride_samps
    t = np.arange(total, dtype=np.float64) / sr
    sine = np.stack([0.5 * np.sin(2.0 * math.pi * 220.0 * t), 0.4 * np.cos(2.0 * math.pi * 330.0 * t)], axis=1).astype(np.float32)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        p0, p1, pout = td_p / "w0.wav", td_p / "w1.wav", td_p / "out.flac"
        wavfile.write(str(p0), sr, sine[:win_samps])
        wavfile.write(str(p1), sr, sine[stride_samps : stride_samps + win_samps])
        meta = kc.stitch_pass2_audio([p0, p1], pout, context_frames=39, xfade_ms=200.0)
        assert meta["samples_32k"] == total
        assert meta["rem800"] == 0
        assert meta["seams"][0]["overlap_corr"] > 0.9999
        got = kc._read_audio_32k_f32(pout)
        err = float(np.max(np.abs(got - sine)))
        assert err < 1e-4, f"Hann crossfade unity error too large: {err}"


def check_pika_and_frozen_cache_options() -> None:
    import h3_config

    g1p = kc.build_pass1_kinematic_video_graph(
        ref_images=["job/ref_01.png"],
        freeze_audio_rel="job/full_voc_32k.wav",
        prompt="subject_definitions:\n<Subject 1> performer\n",
        filename_prefix="Video/job/raw/w06_pass1",
        length=243,
        use_pika=True,
    )
    assert g1p["18"]["class_type"] == "MiniMaxH3LoRABranch"
    assert g1p["18"]["inputs"]["lora_name"] == h3_config.PIKA_REF2VA_SVD995_LORA
    assert g1p["119"]["inputs"]["model"] == ["18", 0]
    assert g1p["86_samp"]["inputs"]["sampler_name"] == h3_config.PIKA_SAMPLER
    assert g1p["87_sig"]["class_type"] == "ManualSigmas"
    assert g1p["87_sig"]["inputs"]["sigmas"] == h3_config.PIKA_MANUAL_SIGMAS

    g3p = kc.build_pass3_final_video_graph(
        ref_images=["job/ref_01.png"],
        pass2_audio_rel="job/pass2_cover_full.flac",
        prompt="subject_definitions:\n<Subject 1> performer\n",
        filename_prefix="Video/job/raw/w02_pass3",
        length=243,
        use_pika=True,
    )
    assert g3p["18"]["class_type"] == "MiniMaxH3LoRABranch"
    assert g3p["87_sig"]["class_type"] == "ManualSigmas"

    g2c = kc.build_pass2_ref_audio_2_cover_graph(
        ref_images=["job/ref_01.png"],
        ref_audio_1="job/performer_ref.wav",
        ref_audio_2="job/windows/w00/target_voc_32k.wav",
        frozen_video_rel=None,
        frozen_video_latent_rel="job/windows/w00/pass1_video.latent",
        prompt="subject_definitions:\n<Subject 1> performer\n",
        filename_prefix="Video/job/raw/w00_pass2",
        length=243,
        use_frozen_video_cache=True,
        cache_precision="fp8",
        cache_refresh_every=7,
    )
    assert g2c["125_fvc"]["class_type"] == "MiniMaxH3FrozenVideoCache"
    assert g2c["125_fvc"]["inputs"]["model"] == ["123_arr", 0]
    assert g2c["125_fvc"]["inputs"]["precision"] == "fp8"
    assert g2c["125_fvc"]["inputs"]["refresh"] is True
    assert g2c["125_fvc"]["inputs"]["refresh_every"] == 7
    assert g2c["88_guid"]["inputs"]["model"] == ["125_fvc", 0]


def check_phrase_window_for_and_trim() -> None:
    assert kc.window_for_frames(39) == 39
    assert kc.window_for_frames(180) == 192
    assert kc.window_for_frames(243) == 243
    assert kc.window_for_frames(246) == 294
    try:
        kc.window_for_frames(181)  # not divisible by 3 -> violates rem800 == 0
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for off-3k phrase frame count")

    kc.check_ref2va_audio_budget(4.875, 10.125)
    try:
        kc.check_ref2va_audio_budget(5.5, 10.125)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError when <Audio 1> + <Audio 2> > 15.0 s")

    # Unchained phrase windows (context_frames=0) with 3k post-decode trim (keep_frames < render_frames)
    sr = kc.AUDIO_SR
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        src = td_p / "src.wav"
        t = np.arange(int(round((240 / 24.0) * sr)), dtype=np.float64) / sr
        sig = np.stack([0.3 * np.sin(2.0 * math.pi * 220.0 * t), 0.25 * np.cos(2.0 * math.pi * 330.0 * t)], axis=1)
        wavfile.write(str(src), sr, (sig * 32767.0).astype(np.int16))
        job = td_p / "job"
        plan = kc.prepare_song_track(
            src, job, None,
            context_frames=0,
            window_spans=[(0.0, 3.0), (3.0, 9.0)],  # 72f (->90f render) + 144f (->192f render)
            prep_mode="passthrough",
        )
        assert plan["n_windows"] == 2 and plan["rem800"] == 0
        assert plan["windows"][0]["length"] == 90 and plan["windows"][0]["keep_frames"] == 72
        assert plan["windows"][1]["length"] == 192 and plan["windows"][1]["keep_frames"] == 144
        assert plan["windows"][1]["context_frames"] == 0
        assert plan["windows"][1]["new_start_frame"] == plan["windows"][1]["start_frame"]
        assert not (job / "windows/w01/target_voc_open_32k.wav").exists()

        # Trim & concat exact keep_frames cleanly -> exact 72 + 144 = 216f = 9.000 s
        p0 = job / "windows/w00/target_mix_32k.wav"
        p1 = job / "windows/w01/target_mix_32k.wav"
        st = kc.stitch_pass2_audio([p0, p1], job / "stitched.flac", context_frames=0, keep_frames_list=[72, 144])
        assert st["samples_32k"] == (216 * 4000) // 3
        assert st["rem800"] == 0


def check_open_span_voc_and_qa_gate() -> None:
    sr = kc.AUDIO_SR
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        src = td_p / "src.wav"
        t = np.arange(sr * 12, dtype=np.float64) / sr
        sig = np.stack([0.3 * np.sin(2.0 * math.pi * 240.0 * t), 0.3 * np.sin(2.0 * math.pi * 240.0 * t + 0.3)], axis=1)
        wavfile.write(str(src), sr, (sig * 32767.0).astype(np.int16))
        # Default prep_mode is passthrough for both single slice and song prep
        slice_in = td_p / "slice_in"
        slice_out = td_p / "slice_out"
        smeta = kc.prepare_unshifted_slice(src, slice_out, slice_in, start_s=0.0, length=90)
        assert smeta["prep_mode"] == "passthrough" and smeta["rem800"] == 0
        _, smix = wavfile.read(str(slice_out / "target_mix_32k.wav"))
        _, svoc = wavfile.read(str(slice_out / "target_voc_32k.wav"))
        assert np.array_equal(smix, svoc)

        job = td_p / "job_chained"
        plan_def = kc.prepare_song_track(src, job, None, window_frames=243, context_frames=39)
        assert plan_def["prep_mode"] == "passthrough"
        open_wav = job / "windows/w01/target_voc_open_32k.wav"
        assert open_wav.is_file()
        got = kc._read_audio_32k_f32(open_wav)
        # 243f - 39f = 204f = 8.500 s = 272,000 samples
        assert len(got) == 272000 and len(got) % kc.AUDIO_HOP == 0

        # QA passes clean balanced windows, catches -7 dB RMS collapse, catches +8 dB 2 kHz resonance spike
        ref1 = td_p / "ref1.wav"
        t_ref = np.arange(sr * 4, dtype=np.float64) / sr
        ref_sig = np.stack([0.25 * np.sin(2.0 * math.pi * 240.0 * t_ref), 0.25 * np.sin(2.0 * math.pi * 240.0 * t_ref)], axis=1)
        wavfile.write(str(ref1), sr, (ref_sig * 32767.0).astype(np.int16))
        w0 = td_p / "w0.flac"
        w1 = td_p / "w1.flac"
        w1_quiet = td_p / "w1_quiet.flac"
        w1_spike = td_p / "w1_spike.flac"
        master = td_p / "m.flac"
        for p, arr in ((w0, ref_sig), (w1, ref_sig), (w1_quiet, ref_sig * 0.4), (master, ref_sig)):
            wavfile.write(str(p.with_suffix(".wav")), sr, (arr * 32767.0).astype(np.int16))
            subprocess.check_call(["ffmpeg", "-y", "-v", "error", "-i", str(p.with_suffix(".wav")), str(p)])
        spike_sig = np.stack([0.25 * np.sin(2.0 * math.pi * 2000.0 * t_ref), 0.25 * np.sin(2.0 * math.pi * 2000.0 * t_ref)], axis=1)
        wavfile.write(str(w1_spike.with_suffix(".wav")), sr, (spike_sig * 32767.0).astype(np.int16))
        subprocess.check_call(["ffmpeg", "-y", "-v", "error", "-i", str(w1_spike.with_suffix(".wav")), str(w1_spike)])

        ok_clean, _, probs_clean = kc.evaluate_cover_audio_qa([w0, w1], master, ref_audio_1_wav=ref1)
        assert ok_clean and not probs_clean, probs_clean

        ok_drift, _, probs_drift = kc.evaluate_cover_audio_qa([w0, w1_quiet], master, ref_audio_1_wav=ref1)
        assert not ok_drift and any("RMS drift" in p for p in probs_drift), probs_drift

        ok_spike, _, probs_spike = kc.evaluate_cover_audio_qa([w0, w1_spike], master, ref_audio_1_wav=ref1)
        assert not ok_spike and any("1-3kHz" in p for p in probs_spike), probs_spike

        # clip_guard QA catches digital clipping on >= 0.9999 samples
        master_clip = td_p / "m_clip.flac"
        clip_sig = ref_sig.copy()
        clip_sig[:100, :] = 1.0
        wavfile.write(str(master_clip.with_suffix(".wav")), sr, np.clip(clip_sig * 32767.0, -32768.0, 32767.0).astype(np.int16))
        subprocess.check_call(["ffmpeg", "-y", "-v", "error", "-i", str(master_clip.with_suffix(".wav")), str(master_clip)])
        ok_clip, m_clip, probs_clip = kc.evaluate_cover_audio_qa([w0, w1], master_clip, ref_audio_1_wav=ref1)
        assert not ok_clip and m_clip["clipped_samples"] > 8 and any("clipped_samples" in p for p in probs_clip), probs_clip


def main() -> int:
    for name, fn in (
        ("dual_clock_validation", check_dual_clock_validation),
        ("scalar_rms_norm_gain_cap", check_scalar_rms_norm_gain_cap),
        ("parse_segment_spec", check_parse_segment_spec),
        ("pass1_kinematic_video_graph", check_pass1_graph),
        ("chained_pass1_and_pass3_graphs", check_chained_pass1_and_pass3_graphs),
        ("pass2_ref_audio_2_cover_graph", check_pass2_graph),
        ("pass3_final_video_graph", check_pass3_graph),
        ("stitch_pass2_audio_unity", check_stitch_pass2_audio_unity),
        ("pika_and_frozen_cache_options", check_pika_and_frozen_cache_options),
        ("phrase_window_for_and_trim", check_phrase_window_for_and_trim),
        ("open_span_voc_and_qa_gate", check_open_span_voc_and_qa_gate),
    ):
        fn()
        print(f"  ok    {name}")
    print("\nall 11 kinematic cover checks ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

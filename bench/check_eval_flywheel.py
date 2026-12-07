#!/usr/bin/env python3
"""Offline CPU tests and security/privacy guards for `bench/eval_rubrics.py` and `bench/eval_flywheel.py`."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from scipy.io import wavfile

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

BENCH_DIR = Path(__file__).resolve().parent
REPO = BENCH_DIR.parent
for _p in (str(REPO), str(BENCH_DIR), str(REPO / "workflows")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _lib import case, finish  # noqa: E402
import eval_flywheel as ef  # noqa: E402
import eval_rubrics as er  # noqa: E402


def check_rubric_selection_and_schemas() -> None:
    # Audio-only song skips video & cover-only factors
    song_f = er.select_active_factors(
        "auto",
        has_video=False,
        has_audio=True,
        has_ref_image=False,
        has_ref_audio=False,
        has_source_audio=False,
    )
    assert "compression_tin_can" in song_f
    assert "pitch_key_drift" in song_f
    assert "lip_sync_mismatch" not in song_f
    assert "ref_backing_bleed" not in song_f

    # Full cover with ref image + ref audio + source audio enables all relevant axes
    cover_f = er.select_active_factors(
        "auto",
        has_video=True,
        has_audio=True,
        has_ref_image=True,
        has_ref_audio=True,
        has_source_audio=True,
    )
    for req in (
        "compression_tin_can",
        "pitch_key_drift",
        "ref_backing_bleed",
        "source_voice_leak",
        "artist_voice_mismatch",
        "identity_drift",
        "lip_sync_mismatch",
        "av_world_mismatch",
    ):
        assert req in cover_f, f"missing expected cover factor {req}"

    schema = er.build_response_schema(cover_f)
    assert schema["mime_type"] == "application/json"
    assert schema["schema"]["required"] == ["summary", "moments", "primary_defects", "factors"]
    assert set(schema["schema"]["properties"]["factors"]["required"]) == set(cover_f.keys())
    assert schema["schema"]["properties"]["factors"]["properties"]["compression_tin_can"]["enum"] == [
        "pass", "minor_flaw", "major_flaw", "fail"
    ]

    pw = er.build_pairwise_schema(song_f)
    assert pw["schema"]["properties"]["overall_winner"]["enum"] == ["A", "B", "tie"]


def check_transparent_rollup_rules() -> None:
    clean = {k: "pass" for k in er.AUDIO_FACTORS}
    assert er.rollup_tier(clean)["tier"] == "good"

    # Single minor flaw stays good; two minor flaws -> promising
    one_minor = dict(clean, compression_tin_can="minor_flaw")
    assert er.rollup_tier(one_minor)["tier"] == "good"
    two_minor = dict(clean, compression_tin_can="minor_flaw", mix_separation_clarity="minor_flaw")
    r_prom = er.rollup_tier(two_minor)
    assert r_prom["tier"] == "promising"
    assert "compression_tin_can" in r_prom["bottlenecks_blocking_good"]

    # Non-broken major_flaw alone -> promising; two core major_flaws or BAD fail -> bad
    one_maj = dict(clean, compression_tin_can="major_flaw")
    assert er.rollup_tier(one_maj)["tier"] == "promising"
    two_maj = dict(clean, compression_tin_can="major_flaw", mix_separation_clarity="major_flaw")
    assert er.rollup_tier(two_maj)["tier"] == "bad"

    bad = dict(clean, ref_backing_bleed="fail")
    r_bad = er.rollup_tier(bad)
    assert r_bad["tier"] == "bad"
    assert r_bad["bad_triggers"] == ["ref_backing_bleed"]

    broken = dict(clean, pitch_key_drift="fail")
    r_brk = er.rollup_tier(broken)
    assert r_brk["tier"] == "broken"
    assert r_brk["broken_triggers"] == ["pitch_key_drift"]

    # DSP clipping and mono_collapse trigger broken deterministically
    r_clip = er.rollup_tier(clean, {"audio_health": {"clipped": 250}})
    assert r_clip["tier"] == "broken"
    assert "dsp_clipped" in r_clip["broken_triggers"]

    r_mono = er.rollup_tier(clean, {"audio_health": {"side_mid_full_db": -29.5, "mono_collapse": True}})
    assert r_mono["tier"] == "broken"
    assert "dsp_mono_collapse" in r_mono["broken_triggers"]


def check_security_and_privacy_invariants() -> None:
    # 1. Static source audit: zero credential reads, zero shell=True, zero hardcoded API keys
    forbidden = (
        "GEMINI_API_KEY",
        "config.yaml",
        "x-goog-api-key",
        "--api-key",
        "shell=True",
    )
    for mod_path in (BENCH_DIR / "eval_rubrics.py", BENCH_DIR / "eval_flywheel.py"):
        src = mod_path.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in src, f"Forbidden security token {token!r} found in {mod_path.name}"

    # 2. Ledger path guard refuses tracked repo folders and allows data/ and tmp
    for bad_path in (
        REPO / "bench" / "leaked.jsonl",
        REPO / "docs" / "leaked.jsonl",
        REPO / "leaked.jsonl",
        REPO / "data" / "AGENTS.md",
    ):
        try:
            ef.validate_ledger_path(bad_path)
        except ValueError:
            pass
        else:
            raise AssertionError(f"validate_ledger_path failed to refuse tracked path {bad_path}")

    ok_data = ef.validate_ledger_path(REPO / "data" / "results" / "test_flywheel.jsonl")
    assert ok_data.name == "test_flywheel.jsonl"
    ok_tmp = ef.validate_ledger_path(Path(tempfile.gettempdir()) / "test_flywheel.jsonl")
    assert ok_tmp.name == "test_flywheel.jsonl"

    # 3. Default ledger sits under data/results/ and is gitignored
    assert ef.DEFAULT_LEDGER.resolve().is_relative_to((REPO / "data" / "results").resolve())
    if (REPO / ".git").exists() and shutil.which("git"):
        gi = subprocess.run(
            ["git", "-C", str(REPO), "check-ignore", "-q", str(ef.DEFAULT_LEDGER)],
            capture_output=True,
            shell=False,
            check=False,
        )
        assert gi.returncode == 0, f"DEFAULT_LEDGER is NOT gitignored: {ef.DEFAULT_LEDGER}"


def check_synthetic_flywheel_end_to_end() -> None:
    with tempfile.TemporaryDirectory(prefix="eval_flywheel_test_") as td:
        tmp = Path(td)
        ledger = tmp / "flywheel.jsonl"

        # Generate 3 synthetic 2-second 32 kHz stereo WAVs
        sr = 32000
        t = np.arange(sr * 2, dtype=np.float32) / sr
        for idx, freq in enumerate((220.0, 330.0, 440.0)):
            sig = 0.25 * np.sin(2.0 * np.pi * freq * t)
            wav = np.stack([sig, sig], axis=1).astype(np.float32)
            wavfile.write(tmp / f"clip_{idx}.wav", sr, wav)

        # Ingest clip_0 locally ($0, zero network) with self as source to verify comparative DSP
        rc = ef.main([
            "ingest", str(tmp / "clip_0.wav"),
            "--source-audio", str(tmp / "clip_0.wav"),
            "--ledger", str(ledger),
            "--clip-id", "syn_0",
        ])
        assert rc == 0
        ing_row = ef.load_ledger(ledger)[0]
        assert ing_row["dsp_cv"].get("chroma_sim_vs_source", 0.0) > 0.95, (
            f"expected chroma_sim_vs_source > 0.95 on identical clip, got {ing_row['dsp_cv']}"
        )

        # Append synthetic perceptual + owner rows across 4 clips to test report correlations & calibration
        synth_rows = [
            {
                "record_type": "clip_eval",
                "clip_id": "syn_0",
                "task": "music_cover",
                "recipe": {"pipeline": "dual_channel", "ref1_kind": "vocals_only"},
                "dsp_cv": {"audio_health": {"crest_db": 18.0, "flatness_1k_4k": 0.48, "side_mid_full_db": -8.0, "mono_collapse": False}},
                "perceptual": {"factors": {"pitch_key_drift": "pass", "ref_backing_bleed": "pass", "compression_tin_can": "pass"}, "moments": []},
                "rollup": er.rollup_tier({"pitch_key_drift": "pass", "ref_backing_bleed": "pass", "compression_tin_can": "pass"}),
            },
            {
                "record_type": "clip_eval",
                "clip_id": "syn_1",
                "task": "music_cover",
                "recipe": {"pipeline": "2pass", "ref1_kind": "vocals_only"},
                "dsp_cv": {"audio_health": {"crest_db": 15.0, "flatness_1k_4k": 0.31, "side_mid_full_db": -8.5, "mono_collapse": False}},
                "perceptual": {"factors": {"pitch_key_drift": "pass", "ref_backing_bleed": "pass", "compression_tin_can": "major_flaw"}, "moments": []},
                "rollup": er.rollup_tier({"pitch_key_drift": "pass", "ref_backing_bleed": "pass", "compression_tin_can": "major_flaw"}),
            },
            {
                "record_type": "clip_eval",
                "clip_id": "syn_2",
                "task": "music_cover",
                "recipe": {"pipeline": "2pass", "ref1_kind": "full_mix"},
                "dsp_cv": {"audio_health": {"crest_db": 14.0, "flatness_1k_4k": 0.40, "side_mid_full_db": -9.0, "mono_collapse": False}},
                "perceptual": {"factors": {"pitch_key_drift": "pass", "ref_backing_bleed": "fail", "compression_tin_can": "pass"}, "moments": []},
                "rollup": er.rollup_tier({"pitch_key_drift": "pass", "ref_backing_bleed": "fail", "compression_tin_can": "pass"}),
            },
            {
                "record_type": "clip_eval",
                "clip_id": "syn_3",
                "task": "music_cover",
                "recipe": {"pipeline": "2pass", "ref1_kind": "vocals_only"},
                "dsp_cv": {"audio_health": {"crest_db": 11.0, "flatness_1k_4k": 0.21, "side_mid_full_db": -28.0, "mono_collapse": True}},
                "perceptual": {"factors": {"pitch_key_drift": "fail", "ref_backing_bleed": "pass", "compression_tin_can": "fail"}, "moments": []},
                "rollup": er.rollup_tier({"pitch_key_drift": "fail", "ref_backing_bleed": "pass", "compression_tin_can": "fail"}),
            },
        ]
        for r in synth_rows:
            ef.append_ledger_row(ledger, r)

        assert ef.main(["rate", "syn_0", "--tier", "good", "--ledger", str(ledger)]) == 0
        assert ef.main(["rate", "syn_1", "--tier", "promising", "--tags", "tin_can_boxy", "--ledger", str(ledger)]) == 0
        assert ef.main(["rate", "syn_2", "--tier", "bad", "--tags", "ref_song_bleed", "--ledger", str(ledger)]) == 0
        assert ef.main(["rate", "syn_3", "--tier", "broken", "--tags", "off_key,tin_can_boxy", "--ledger", str(ledger)]) == 0

        # Also test generic import-ratings from a suite JSON
        suite_json = tmp / "suite.json"
        suite_json.write_text(
            json.dumps({
                "steps": 16,
                "runs": {
                    "syn_imported": {
                        "job_subdir": "syn_imported",
                        "owner_verdict": "Promising",
                        "owner_tags": ["Off-key / pitch"],
                        "owner_note": "synthetic import test",
                    }
                },
            }),
            encoding="utf-8",
        )
        assert ef.main(["import-ratings", str(suite_json), "--ledger", str(ledger)]) == 0

        rep = ef.build_report(ef.load_ledger(ledger))
        assert rep["total_clips"] == 5
        assert rep["rated_clips"] == 5
        assert rep["rollup_calibration"]["compared"] == 4
        assert rep["rollup_calibration"]["exact_agreement"] == 1.0
        assert rep["rollup_calibration"]["false_kills"] == 0
        assert rep["factor_tag_calibration"]["pitch_key_drift"]["recall"] == 1.0
        assert rep["factor_tag_calibration"]["ref_backing_bleed"]["precision"] == 1.0
        assert "ref1_kind" in rep["recipe_attribution"]


def check_gemini_dry_run_payload() -> None:
    if not shutil.which("gemini-api"):
        return
    with tempfile.TemporaryDirectory(prefix="eval_flywheel_dry_") as td:
        tmp = Path(td)
        sr = 32000
        t = np.arange(sr, dtype=np.float32) / sr
        wav = np.stack([0.1 * np.sin(2.0 * np.pi * 440.0 * t)] * 2, axis=1).astype(np.float32)
        clip = tmp / "secret_personal_filename_do_not_leak.wav"
        wavfile.write(clip, sr, wav)

        active = er.select_active_factors(
            "song_audio",
            has_video=False,
            has_audio=True,
            has_ref_image=False,
            has_ref_audio=False,
            has_source_audio=False,
        )
        prompt = er.build_eval_prompt(["Candidate lossless audio track"], active)
        assert clip.name not in prompt, "raw filename must never enter the prompt text"
        cmd, total_bytes = ef.build_gemini_command(
            attachments=[("Candidate lossless audio track", clip)],
            response_format=er.build_response_schema(active),
            prompt=prompt,
            model=ef.DEFAULT_GEMINI_MODEL,
            dry_run=True,
        )
        assert total_bytes > 0
        proc = subprocess.run(cmd, capture_output=True, text=True, shell=False, check=False)
        assert proc.returncode == 0, f"gemini-api --dry-run failed: {proc.stderr}"
        combined = proc.stdout + proc.stderr
        assert "[REDACTED]" in combined
        assert '"store": false' in combined or '"store":false' in combined


def check_inline_packing_and_graph_trim_discovery() -> None:
    with tempfile.TemporaryDirectory(prefix="eval_flywheel_pack_") as td:
        tmp = Path(td)
        sr = 32000

        # 1. Oversized WAV (> 1.5 MB) packs losslessly to smaller FLAC
        t_long = np.arange(sr * 10, dtype=np.float32) / sr
        sig = 0.2 * np.sin(2.0 * np.pi * 330.0 * t_long)
        big_wav = tmp / "long_ref.wav"
        wavfile.write(big_wav, sr, np.stack([sig, sig], axis=1).astype(np.float32))
        assert big_wav.stat().st_size > 1500 * 1024

        packed_wav = ef._prepare_inline_audio_attachment(
            big_wav, window=(1.0, 3.0), tmp_dir=tmp, tag="wav_trim"
        )
        if shutil.which("ffmpeg"):
            assert packed_wav.suffix == ".flac", f"expected .flac pack, got {packed_wav}"
            assert packed_wav.stat().st_size < big_wav.stat().st_size

        # 2. Non-WAV video container (.mp4) used as audio attachment strips video & slices/caps cleanly
        if shutil.which("ffmpeg"):
            syn_mp4 = tmp / "source_video_container.mp4"
            mk = subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "color=c=black:s=64x64:r=24:d=6",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=32000:duration=6",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
                    str(syn_mp4),
                ],
                capture_output=True, text=True, shell=False, check=False,
            )
            assert mk.returncode == 0 and syn_mp4.is_file(), f"ffmpeg synth mp4 failed: {mk.stderr}"

            packed_mp4_win = ef._prepare_inline_audio_attachment(
                syn_mp4, window=(1.5, 2.0), tmp_dir=tmp, tag="mp4_win"
            )
            assert packed_mp4_win.suffix == ".flac"
            packed_mp4_cap = ef._prepare_inline_audio_attachment(
                syn_mp4, window=None, tmp_dir=tmp, tag="mp4_cap", max_untrimmed_s=3.0
            )
            assert packed_mp4_cap.suffix == ".flac"

        # 3. discover_target reads TrimAudioDuration + AudioRefRouter without audio_chain_manifest.json
        job_dir = tmp / "job_no_manifest"
        job_dir.mkdir()
        cand_wav = job_dir / "pass2_audio_00001.wav"
        wavfile.write(cand_wav, sr, np.stack([sig[:sr], sig[:sr]], axis=1).astype(np.float32))
        ref_a = tmp / "ref_a.wav"
        src_a = tmp / "src_a.wav"
        wavfile.write(ref_a, sr, np.stack([sig[: sr * 4], sig[: sr * 4]], axis=1).astype(np.float32))
        wavfile.write(src_a, sr, np.stack([sig[: sr * 5], sig[: sr * 5]], axis=1).astype(np.float32))
        graph = {
            "10": {"class_type": "LoadAudio", "inputs": {"audio": str(ref_a)}},
            "11": {"class_type": "TrimAudioDuration", "inputs": {"audio": ["10", 0], "start_index": 1.25, "duration": 2.5}},
            "20": {"class_type": "LoadAudio", "inputs": {"audio": str(src_a)}},
            "21": {"class_type": "TrimAudioDuration", "inputs": {"audio": ["20", 0], "start_index": 0.5, "duration": 4.0}},
            "30": {"class_type": "BasicScheduler", "inputs": {"steps": 28}},
            "40": {
                "class_type": "MiniMaxH3AudioRefRouter",
                "inputs": {"melody_end_percent": 0.4, "split_block": 38, "timbre_gain_late": 1.0},
            },
        }
        (job_dir / "pass2_graph.json").write_text(json.dumps(graph), encoding="utf-8")
        info = ef.discover_target(job_dir)
        assert info["ref_audio"] == ref_a
        assert info["ref_audio_window"] == (1.25, 2.5), f"got {info['ref_audio_window']}"
        assert info["source_audio"] == src_a
        assert info["source_audio_window"] == (0.5, 4.0), f"got {info['source_audio_window']}"
        assert info["recipe"].get("steps") == 28
        assert info["recipe"].get("router_wired") is True
        assert info["recipe"].get("melody_end_percent") == 0.4


def main() -> int:
    for fn in (
        check_rubric_selection_and_schemas,
        check_transparent_rollup_rules,
        check_security_and_privacy_invariants,
        check_synthetic_flywheel_end_to_end,
        check_inline_packing_and_graph_trim_discovery,
        check_gemini_dry_run_payload,
    ):
        case(fn.__name__, fn)
    return finish()


if __name__ == "__main__":
    raise SystemExit(main())

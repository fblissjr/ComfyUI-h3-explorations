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

    # Full cover enables all relevant axes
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

    # Compact Neon schema strips duplicated factor descriptions
    schema = er.build_response_schema(cover_f)
    assert schema["mime_type"] == "application/json"
    assert schema["schema"]["required"] == ["summary", "moments", "primary_defects", "factors"]
    assert set(schema["schema"]["properties"]["factors"]["required"]) == set(cover_f.keys())
    comp_prop = schema["schema"]["properties"]["factors"]["properties"]["compression_tin_can"]
    assert comp_prop["enum"] == ["pass", "minor_flaw", "major_flaw", "fail"]
    assert "description" not in comp_prop, "schema should not duplicate verbose prompt descriptions"

    pw = er.build_pairwise_schema(song_f)
    assert pw["schema"]["properties"]["overall_winner"]["enum"] == ["A", "B", "tie"]

    # Silent video (has_video=True, has_audio=False) enables ONLY VIDEO_FACTORS (Fix #15)
    silent_f = er.select_active_factors(
        "av_scene",
        has_video=True,
        has_audio=False,
        has_ref_image=False,
        has_ref_audio=False,
        has_source_audio=False,
    )
    assert set(silent_f.keys()) == {"visual_dit_artifacts", "temporal_video_instability"}


def check_decisions_questions_and_parsers() -> None:
    cover_f = er.select_active_factors(
        "auto",
        has_video=True,
        has_audio=True,
        has_ref_image=True,
        has_ref_audio=True,
        has_source_audio=True,
    )
    qs = er.build_decision_questions(cover_f, expected_lyrics="test phrase here", include_overall=True)
    assert "overall_quality" in qs
    assert len(qs) == len(cover_f) + 1
    key_re = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
    for qk, qv in qs.items():
        assert key_re.match(qk), f"invalid Decisions question key: {qk}"
        assert qv["type"] == "score"
        assert isinstance(qv["instructions"], str) and len(qv["instructions"]) > 20
        assert isinstance(qv["criteria"], list) and len(qv["criteria"]) == 4
        assert all(isinstance(c, str) and c.strip() for c in qv["criteria"])
    assert "test phrase here" in qs["lyric_drift_or_bleed"]["instructions"]
    assert "test phrase here" not in qs["compression_tin_can"]["instructions"]

    # Synthetic Decisions ScoreAnswer response parsing
    raw_answers = {
        k: {"type": "score", "score": 0.15, "confidence": 0.88, "probabilities": {"0": 0.88, "1": 0.10, "2": 0.02, "3": 0.0}}
        for k in cover_f
    }
    raw_answers["compression_tin_can"] = {
        "type": "score", "score": 2.45, "confidence": 0.65,
        "probabilities": {"0": 0.0, "1": 0.05, "2": 0.45, "3": 0.50},
    }
    raw_answers["overall_quality"] = {
        "type": "score", "score": 1.12, "confidence": 0.72,
        "probabilities": {"0": 0.08, "1": 0.72, "2": 0.20, "3": 0.0},
    }
    parsed = er.parse_decision_answers(raw_answers, cover_f)
    assert parsed["factors"]["compression_tin_can"] == "fail"
    assert parsed["factors"]["pitch_key_drift"] == "pass"
    assert parsed["factor_scores"]["compression_tin_can"] == 2.45
    assert parsed["primary_defects"][0] == "compression_tin_can"
    assert parsed["overall_quality"]["tier"] == "bad"
    assert parsed["overall_quality"]["score"] == 1.12

    # Continuous rollup uses factor_scores cleanly
    roll = er.rollup_tier(parsed["factors"], factor_scores=parsed["factor_scores"])
    assert roll["tier"] == "bad"
    assert "compression_tin_can" in roll["bad_triggers"]

    # Pairwise choice builder & parser
    pw_qs = er.build_decision_pairwise_questions(cover_f)
    assert "overall_winner" in pw_qs
    assert set(pw_qs["compression_tin_can"]["criteria"].keys()) == {"A", "B", "tie"}
    pw_ans = {
        k: {"type": "choice", "choice": "tie", "confidence": 0.6, "probabilities": {"A": 0.2, "B": 0.2, "tie": 0.6}}
        for k in cover_f
    }
    pw_ans["compression_tin_can"] = {
        "type": "choice", "choice": "A", "confidence": 0.91, "probabilities": {"A": 0.91, "B": 0.04, "tie": 0.05}
    }
    pw_ans["overall_winner"] = {
        "type": "choice", "choice": "A", "confidence": 0.87, "probabilities": {"A": 0.87, "B": 0.08, "tie": 0.05}
    }
    pw_parsed = er.parse_decision_pairwise_answers(pw_ans, cover_f)
    assert pw_parsed["overall_winner"] == "A"
    assert pw_parsed["overall_confidence"] == 0.87
    assert any("compression_tin_can: A" in d for d in pw_parsed["key_differences"])

    # CRITICAL Fix #1: empty/blocked answers or empty rollup must raise, never silently return "good"/"tie"
    for bad_fn in (
        lambda: er.parse_decision_answers({}, cover_f),
        lambda: er.parse_decision_pairwise_answers({}, cover_f),
        lambda: er.rollup_tier({}, {}),
    ):
        try:
            bad_fn()
        except (RuntimeError, ValueError):
            pass
        else:
            raise AssertionError("Empty Decisions answers or empty rollup must raise, not silently pass")


def check_transparent_rollup_and_tier_normalization() -> None:
    clean = {k: "pass" for k in er.AUDIO_FACTORS}
    assert er.rollup_tier(clean)["tier"] == "good"

    one_minor = dict(clean, compression_tin_can="minor_flaw")
    assert er.rollup_tier(one_minor)["tier"] == "good"
    two_minor = dict(clean, compression_tin_can="minor_flaw", mix_separation_clarity="minor_flaw")
    r_prom = er.rollup_tier(two_minor)
    assert r_prom["tier"] == "promising"
    assert "compression_tin_can" in r_prom["bottlenecks_blocking_good"]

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

    r_clip = er.rollup_tier(clean, {"audio_health": {"clipped": 250}})
    assert r_clip["tier"] == "broken"
    assert "dsp_clipped" in r_clip["broken_triggers"]

    r_mono = er.rollup_tier(clean, {"audio_health": {"side_mid_full_db": -29.5, "mono_collapse": True}})
    assert r_mono["tier"] == "broken"
    assert "dsp_mono_collapse" in r_mono["broken_triggers"]

    # Fix #2: native 1-channel mono audio with side_mid_full_db=-120 must NOT trigger dsp_mono_collapse
    assert er.dsp_broken_triggers({"audio_health": {"channels": 1, "side_mid_full_db": -120.0, "mono_collapse": False}}) == []
    assert er.dsp_broken_triggers({"audio_health": {"channels": 1, "side_mid_full_db": -120.0}}) == []
    assert er.dsp_broken_triggers({"audio_health": {"channels": 2, "side_mid_full_db": -29.0}}) == ["dsp_mono_collapse"]

    # Fix #11 regression checks for normalize_owner_tier
    assert er.normalize_owner_tier("pass") is None, "bare `pass` must not map to `bad`"
    assert er.normalize_owner_tier("clean mix") is None, "bare `mix` must not map to `bad`"
    assert er.normalize_owner_tier("audio compromised") is None, "`compromised` must not map to `promising`"
    assert er.normalize_owner_tier("unpromising") == "bad"
    assert er.normalize_owner_tier("not bad") is None
    assert er.normalize_owner_tier("not broken") is None
    assert er.normalize_owner_tier("broken, not good") == "broken"
    assert er.normalize_owner_tier("don't keep") == "bad"
    assert er.normalize_owner_tier("not good") == "bad"
    assert er.normalize_owner_tier("not a keeper") == "bad"
    assert er.normalize_owner_tier("Mixed / pass") == "bad"
    assert er.normalize_owner_tier("Hard pass") == "bad"
    assert er.normalize_owner_tier("Promising") == "promising"
    assert er.normalize_owner_tier("Broken / kill") == "broken"
    assert er.normalize_owner_tier("Best yet") == "good"


def check_security_and_privacy_invariants() -> None:
    # 1. Static source audit: zero hardcoded API key literals, zero shell=True, HTTPS-only Decisions URL
    forbidden_literals = ("shell=True", "--api-key")
    hardcoded_key_re = re.compile(r"(?:AIza[0-9A-Za-z_-]{20,}|AQ\.[0-9A-Za-z._-]{16,})")
    for mod_path in (BENCH_DIR / "eval_rubrics.py", BENCH_DIR / "eval_flywheel.py"):
        src = mod_path.read_text(encoding="utf-8")
        for token in forbidden_literals:
            assert token not in src, f"Forbidden security token {token!r} found in {mod_path.name}"
        assert not hardcoded_key_re.search(src), f"Possible hardcoded API key found in {mod_path.name}"
    assert ef.DECISIONS_API_URL.startswith("https://")

    # 2. Error sanitizer strips explicit secrets and key patterns; YAML parser handles inline comments
    san = ef._sanitize_error_text("failed with secret_tok_999999 and AIzaSyD1234567890abcdefghij123456", "secret_tok_999999")
    assert "secret_tok_999999" not in san and "AIzaSyD" not in san
    assert "[REDACTED]" in san
    assert ef._parse_yaml_api_key("security:\n  api_key: my_tok_123 # inline comment\n") == "my_tok_123"
    assert ef._parse_yaml_api_key('security:\n  api_key: "quoted#val" # note\n') == "quoted#val"

    # 3. Ledger path guard refuses tracked repo folders + data/AGENTS.md even if H3_OUTPUT_DIR=/ (Fix #13)
    old_out = os.environ.get("H3_OUTPUT_DIR")
    os.environ["H3_OUTPUT_DIR"] = "/"
    try:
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
    finally:
        if old_out is not None:
            os.environ["H3_OUTPUT_DIR"] = old_out
        else:
            os.environ.pop("H3_OUTPUT_DIR", None)

    ok_data = ef.validate_ledger_path(REPO / "data" / "results" / "test_flywheel.jsonl")
    assert ok_data.name == "test_flywheel.jsonl"
    ok_tmp = ef.validate_ledger_path(Path(tempfile.gettempdir()) / "test_flywheel.jsonl")
    assert ok_tmp.name == "test_flywheel.jsonl"

    # 4. Default ledger sits under data/results/ and is gitignored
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

        sr = 32000
        t = np.arange(sr * 2, dtype=np.float32) / sr
        # Stereo with real L/R separation (so mono_collapse is False)
        sig_l = 0.25 * np.sin(2.0 * np.pi * 220.0 * t)
        sig_r = 0.25 * np.sin(2.0 * np.pi * 220.0 * t + 0.9)
        stereo_wav = tmp / "clip_stereo.wav"
        wavfile.write(stereo_wav, sr, np.stack([sig_l, sig_r], axis=1).astype(np.float32))

        # Dual-mono collapsed stereo (L == R -> mono_collapse=True -> $0 DSP broken!)
        mono_wav = tmp / "clip_mono_collapsed.wav"
        wavfile.write(mono_wav, sr, np.stack([sig_l, sig_l], axis=1).astype(np.float32))

        # Native 1-channel mono audio (Fix #2: must NOT be flagged mono_collapse!)
        native_mono_wav = tmp / "clip_native_1ch.wav"
        wavfile.write(native_mono_wav, sr, sig_l.astype(np.float32))

        # 1. Batch ingest all 3 clips in one call ($0, zero network)
        rc = ef.main([
            "ingest", str(stereo_wav), str(mono_wav), str(native_mono_wav),
            "--source-audio", str(stereo_wav),
            "--ledger", str(ledger),
        ])
        assert rc == 0
        merged_0 = ef.latest_by_clip_id(ef.load_ledger(ledger))
        assert merged_0["clip_stereo"]["dsp_cv"].get("chroma_sim_vs_source", 0.0) > 0.95
        assert merged_0["clip_stereo"]["dsp_cv"]["audio_health"]["preflight_verdict"] in ("PASS", "WARN", "FAIL")
        assert merged_0["clip_mono_collapsed"]["dsp_cv"]["audio_health"]["mono_collapse"] is True
        assert merged_0["clip_mono_collapsed"]["rollup"]["tier"] == "broken"
        assert merged_0["clip_native_1ch"]["dsp_cv"]["audio_health"]["channels"] == 1
        assert merged_0["clip_native_1ch"]["dsp_cv"]["audio_health"]["mono_collapse"] is False
        assert merged_0["clip_native_1ch"].get("rollup") is None, "native 1-ch mono must not trigger dsp_mono_collapse"

        # 2. DSP-broken short-circuit skips remote call even with --with-gemini (no API key needed!)
        old_key = os.environ.pop("GEMINI_API_KEY", None)
        old_cfg = os.environ.get("GEMINI_CONFIG_FILE")
        os.environ["GEMINI_CONFIG_FILE"] = str(tmp / "nonexistent_config.yaml")
        try:
            rc_skip = ef.main([
                "ingest", str(mono_wav),
                "--with-gemini",
                "--ledger", str(ledger),
            ])
            assert rc_skip == 0, "DSP-broken clip should skip remote API cleanly at $0"
        finally:
            if old_key is not None:
                os.environ["GEMINI_API_KEY"] = old_key
            if old_cfg is not None:
                os.environ["GEMINI_CONFIG_FILE"] = old_cfg
            else:
                os.environ.pop("GEMINI_CONFIG_FILE", None)

        # 3. Verify latest_by_clip_id clears stale perceptual/rollup on changed media_fingerprint & clears stale keys (Fix #5)
        ef.append_ledger_row(ledger, {
            "record_type": "clip_eval",
            "clip_id": "stale_check",
            "media_fingerprint": "fp_old",
            "dsp_cv": {"audio_health": {"crest_db": 15.0}, "video_stability": {"video_frames": 240}},
            "perceptual": {"backend": "decisions", "factors": {"compression_tin_can": "pass"}},
            "rollup": {"tier": "good"},
            "owner": {"tier": "bad", "tags": ["tin_can"], "raw_verdict": "Old"},
        })
        ef.append_ledger_row(ledger, {
            "record_type": "clip_eval",
            "clip_id": "stale_check",
            "media_fingerprint": "fp_new",
            "dsp_cv": {"audio_health": {"crest_db": 16.0}},
            "perceptual": None,
            "rollup": None,
        })
        ef.append_ledger_row(ledger, {
            "record_type": "owner_rating",
            "clip_id": "stale_check",
            "owner": {"tier": "good", "tags": [], "note": "updated"},
        })
        m_stale = ef.latest_by_clip_id(ef.load_ledger(ledger))["stale_check"]
        assert "video_stability" not in m_stale["dsp_cv"], "stale video_stability must not linger"
        assert "raw_verdict" not in m_stale["owner"], "stale raw_verdict must not linger"
        assert m_stale.get("perceptual") is None, "changed fingerprint must invalidate stale perceptual"
        assert m_stale.get("rollup") is None, "changed fingerprint must invalidate stale rollup"

        # 4. Synthetic Decisions-format rows + untagged bad clip FP guard + continuous correlations
        ledger2 = tmp / "flywheel_report.jsonl"
        synth_rows = [
            {
                "record_type": "clip_eval",
                "clip_id": "syn_0",
                "task": "music_cover",
                "media_fingerprint": "fp_0",
                "recipe": {"pipeline": "dual_channel", "ref1_kind": "vocals_only"},
                "dsp_cv": {"audio_health": {"crest_db": 18.0, "flatness_1k_4k": 0.48, "side_mid_full_db": -8.0, "mono_collapse": False}},
                "perceptual": {
                    "backend": "decisions",
                    "model": "gemini-decision-1",
                    "audio_only": False,
                    "cache_key": "ck_syn_0",
                    "factors": {"pitch_key_drift": "pass", "ref_backing_bleed": "pass", "compression_tin_can": "pass"},
                    "factor_scores": {"pitch_key_drift": 0.1, "ref_backing_bleed": 0.05, "compression_tin_can": 0.2},
                    "overall_quality": {"score": 2.85, "tier": "good", "confidence": 0.88},
                    "usage": {"total_input_tokens": 3000, "total_output_tokens": 0},
                },
                "rollup": er.rollup_tier({}, factor_scores={"pitch_key_drift": 0.1, "ref_backing_bleed": 0.05, "compression_tin_can": 0.2}),
            },
            {
                "record_type": "clip_eval",
                "clip_id": "syn_1",
                "task": "music_cover",
                "recipe": {"pipeline": "2pass", "ref1_kind": "vocals_only"},
                "dsp_cv": {"audio_health": {"crest_db": 15.0, "flatness_1k_4k": 0.31, "side_mid_full_db": -8.5, "mono_collapse": False}},
                "perceptual": {
                    "backend": "decisions",
                    "model": "gemini-decision-1",
                    "factors": {"pitch_key_drift": "pass", "ref_backing_bleed": "pass", "compression_tin_can": "major_flaw"},
                    "factor_scores": {"pitch_key_drift": 0.2, "ref_backing_bleed": 0.1, "compression_tin_can": 1.8},
                    "overall_quality": {"score": 1.9, "tier": "promising", "confidence": 0.72},
                },
                "rollup": er.rollup_tier({}, factor_scores={"pitch_key_drift": 0.2, "ref_backing_bleed": 0.1, "compression_tin_can": 1.8}),
            },
            {
                "record_type": "clip_eval",
                "clip_id": "syn_2",
                "task": "music_cover",
                "recipe": {"pipeline": "2pass", "ref1_kind": "full_mix"},
                "dsp_cv": {"audio_health": {"crest_db": 14.0, "flatness_1k_4k": 0.40, "side_mid_full_db": -9.0, "mono_collapse": False}},
                "perceptual": {
                    "backend": "decisions",
                    "model": "gemini-decision-1",
                    "factors": {"pitch_key_drift": "pass", "ref_backing_bleed": "fail", "compression_tin_can": "pass"},
                    "factor_scores": {"pitch_key_drift": 0.3, "ref_backing_bleed": 2.8, "compression_tin_can": 0.4},
                    "overall_quality": {"score": 1.0, "tier": "bad", "confidence": 0.81},
                },
                "rollup": er.rollup_tier({}, factor_scores={"pitch_key_drift": 0.3, "ref_backing_bleed": 2.8, "compression_tin_can": 0.4}),
            },
            {
                "record_type": "clip_eval",
                "clip_id": "syn_3_untagged_bad",
                "task": "music_cover",
                "recipe": {"pipeline": "2pass", "ref1_kind": "vocals_only"},
                "dsp_cv": {"audio_health": {"crest_db": 11.0, "flatness_1k_4k": 0.21, "side_mid_full_db": -28.0, "mono_collapse": True}},
                "perceptual": {
                    "backend": "decisions",
                    "model": "gemini-decision-1",
                    "factors": {"pitch_key_drift": "fail", "ref_backing_bleed": "pass", "compression_tin_can": "fail"},
                    "factor_scores": {"pitch_key_drift": 2.9, "ref_backing_bleed": 0.2, "compression_tin_can": 2.7},
                    "overall_quality": {"score": 0.2, "tier": "broken", "confidence": 0.94},
                },
                "rollup": er.rollup_tier({}, factor_scores={"pitch_key_drift": 2.9, "ref_backing_bleed": 0.2, "compression_tin_can": 2.7}),
            },
        ]
        for r in synth_rows:
            ef.append_ledger_row(ledger2, r)

        assert ef.main(["rate", "syn_0", "--tier", "good", "--ledger", str(ledger2)]) == 0
        assert ef.main(["rate", "syn_1", "--tier", "promising", "--tags", "tin_can_boxy", "--ledger", str(ledger2)]) == 0
        assert ef.main(["rate", "syn_2", "--tier", "bad", "--tags", "ref_song_bleed", "--ledger", str(ledger2)]) == 0
        # Rate syn_3_untagged_bad with an UNMAPPED tag only — must NOT inflate FP (Fix #12)
        assert ef.main(["rate", "syn_3_untagged_bad", "--tier", "broken", "--tags", "random_unmapped_note", "--ledger", str(ledger2)]) == 0

        rep = ef.build_report(ef.load_ledger(ledger2))
        assert rep["rollup_calibration"]["exact_agreement"] == 1.0
        assert rep["rollup_calibration"]["false_kills"] == 0
        assert rep["factor_tag_calibration"]["compression_tin_can"]["fp"] == 0, "unmapped-tag bad clip must not inflate FP"
        assert rep["factor_tag_calibration"]["ref_backing_bleed"]["precision"] == 1.0
        assert any(c["feature"] == "decision.overall_quality" for c in rep["feature_correlations"])
        assert any(c["feature"].startswith("decision_factor.") for c in rep["feature_correlations"])
        assert rep["token_usage"]["by_model"]["gemini-decision-1"]["input"] == 3000

        # 5. Cache deduplication check (parameter-sensitive cache key, Fix #7)
        c_row = ef._find_cached_perceptual(ledger2, clip_id="syn_0", cache_key="ck_syn_0")
        assert c_row is not None and c_row.get("rollup") is not None
        ck_low = ef._eval_cache_key(
            backend="decisions", model="gemini-decision-1", task="music_cover", audio_only=False,
            resolution_or_thinking="low", pass_dsp_context=False, expected_lyrics="a", fingerprint="fp1",
        )
        ck_high = ef._eval_cache_key(
            backend="decisions", model="gemini-decision-1", task="music_cover", audio_only=False,
            resolution_or_thinking="high", pass_dsp_context=False, expected_lyrics="a", fingerprint="fp1",
        )
        assert ck_low != ck_high, "changing media_resolution must invalidate cache key"


def check_inline_packing_single_pass_av_and_graph_discovery() -> None:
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

        # 2. Non-WAV video container (.mp4) packs audio-only & single-pass video+AV computes mouth_loud_quiet_ratio!
        if shutil.which("ffmpeg"):
            syn_mp4 = tmp / "source_video_container.mp4"
            # Generate 2.5s modulated audio (loud first half, silent second half) + moving video so loud & quiet both exist
            t_mod = np.arange(int(sr * 2.5), dtype=np.float32) / sr
            env = np.where(t_mod < 1.25, 0.35, 0.0)
            mod_wav = tmp / "mod.wav"
            wavfile.write(
                mod_wav,
                sr,
                np.stack([env * np.sin(2 * np.pi * 440 * t_mod), env * np.sin(2 * np.pi * 440 * t_mod + 0.6)], axis=1).astype(np.float32),
            )
            mk = subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "testsrc=size=160x120:rate=24:duration=2.5",
                    "-i", str(mod_wav),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
                    str(syn_mp4),
                ],
                capture_output=True, text=True, shell=False, check=False,
            )
            assert mk.returncode == 0 and syn_mp4.is_file(), f"ffmpeg synth mp4 failed: {mk.stderr}"

            packed_mp4_win = ef._prepare_inline_audio_attachment(
                syn_mp4, window=(0.5, 1.5), tmp_dir=tmp, tag="mp4_win"
            )
            assert packed_mp4_win.suffix == ".flac"
            packed_mp4_cap = ef._prepare_inline_audio_attachment(
                syn_mp4, window=None, tmp_dir=tmp, tag="mp4_cap", max_untrimmed_s=2.0
            )
            assert packed_mp4_cap.suffix == ".flac"

            # Single-pass video stability + AV coupling must populate mouth_loud_quiet_ratio (Bug #1 fix!)
            dsp = ef.collect_local_dsp_cv(mp4=syn_mp4, audio=mod_wav, ref_audio=None, source_audio=None)
            assert dsp.get("video_stability", {}).get("video_frames", 0) >= 48
            assert dsp.get("av_coupling", {}).get("mouth_loud_quiet_ratio") is not None, (
                f"expected non-None mouth_loud_quiet_ratio, got {dsp.get('av_coupling')}"
            )

            # Fix #6: silent video (no audio stream) degrades cleanly without crashing inspect_slice
            silent_mp4 = tmp / "silent_32f.mp4"
            mk_s = subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "testsrc=size=128x96:rate=24:duration=1.3334",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an",
                    str(silent_mp4),
                ],
                capture_output=True, text=True, shell=False, check=False,
            )
            assert mk_s.returncode == 0 and silent_mp4.is_file()
            dsp_silent = ef.collect_local_dsp_cv(mp4=silent_mp4, audio=silent_mp4, ref_audio=None, source_audio=None)
            assert dsp_silent.get("video_stability", {}).get("video_frames", 0) >= 30
            assert "audio_health" not in dsp_silent

            # Fix #3: asymmetric pairwise compare (.mp4 vs .wav) attaches BOTH Candidate A & B cleanly
            assert ef.main(["compare", str(syn_mp4), str(mod_wav), "--dry-run", "--ledger", str(tmp / "cmp.jsonl")]) == 0

            # Fix #4: invalid video container fails audio extraction loudly (never returns raw video under --audio-only)
            bad_mp4 = tmp / "corrupt.mp4"
            bad_mp4.write_bytes(b"not a real mp4")
            try:
                ef._prepare_inline_audio_attachment(bad_mp4, window=None, tmp_dir=tmp, tag="bad")
            except RuntimeError:
                pass
            else:
                raise AssertionError("corrupt video container must raise on audio extraction failure")

        # 3. discover_target finds ref_images in pass1_graph.json even when manifest already set ref_audio (Bug #3 fix!)
        job_dir = tmp / "job_manifest_plus_pass1"
        job_dir.mkdir()
        cand_wav = job_dir / "pass2_audio_00001.wav"
        wavfile.write(cand_wav, sr, np.stack([sig[:sr], sig[:sr]], axis=1).astype(np.float32))
        ref_a = tmp / "ref_a.wav"
        src_a = tmp / "src_a.wav"
        wavfile.write(ref_a, sr, np.stack([sig[: sr * 4], sig[: sr * 4]], axis=1).astype(np.float32))
        wavfile.write(src_a, sr, np.stack([sig[: sr * 5], sig[: sr * 5]], axis=1).astype(np.float32))
        ref_img = tmp / "ref_still.png"
        from PIL import Image
        Image.new("RGB", (64, 64), (120, 80, 40)).save(ref_img)

        manifest = {
            "mode": "2pass",
            "native_audio_inputs": [
                {"role": "<Audio 1> timbre", "file": str(ref_a), "trim": "start=1.0 dur=2.0"},
                {"role": "<Audio 2> melody", "file": str(src_a), "trim": "start=0.5 dur=3.0"},
                {"role": "<Audio 3> bed", "file": "some_inst_bed.wav"},
            ],
        }
        (job_dir / "audio_chain_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        # pass2_graph has NO LoadImage; pass1_graph DOES have LoadImage
        (job_dir / "pass2_graph.json").write_text(
            json.dumps({"30": {"class_type": "BasicScheduler", "inputs": {"steps": 28}}}),
            encoding="utf-8",
        )
        (job_dir / "pass1_graph.json").write_text(
            json.dumps({"1": {"class_type": "LoadImage", "inputs": {"image": str(ref_img)}}}),
            encoding="utf-8",
        )
        info = ef.discover_target(job_dir)
        assert info["ref_images"] == [ref_img], f"failed to find LoadImage in pass1_graph: {info['ref_images']}"
        assert info["recipe"].get("ref3_kind") == "instrumental"
        assert info["recipe"].get("steps") == 28


def check_decisions_and_neon_dry_run_payloads() -> None:
    with tempfile.TemporaryDirectory(prefix="eval_flywheel_dry_") as td:
        tmp = Path(td)
        sr = 32000
        t = np.arange(sr, dtype=np.float32) / sr
        wav = np.stack([0.1 * np.sin(2.0 * np.pi * 440.0 * t), 0.1 * np.sin(2.0 * np.pi * 440.0 * t + 0.5)], axis=1).astype(np.float32)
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

        # 1. Decisions API dry-run works with ZERO credentials set and redacts media & headers
        old_key = os.environ.pop("GEMINI_API_KEY", None)
        old_cfg = os.environ.get("GEMINI_CONFIG_FILE")
        os.environ["GEMINI_CONFIG_FILE"] = str(tmp / "nonexistent_config.yaml")
        try:
            qs = er.build_decision_questions(active, include_overall=True)
            payload, total_bytes = ef.build_decisions_payload(
                attachments=[("Candidate lossless audio track", clip)],
                questions=qs,
                model=ef.DEFAULT_DECISIONS_MODEL,
                redact_media=True,
            )
            assert total_bytes > 0
            assert payload["model"] == "gemini-decision-1"
            assert clip.name not in json.dumps(payload), "raw filename must never enter Decisions payload"
            assert any(blk.get("type") == "audio" and blk.get("mime_type") == "audio/wav" for blk in payload["input"])

            ans, usage = ef.run_decisions_eval(
                attachments=[("Candidate lossless audio track", clip)],
                questions=qs,
                dry_run=True,
            )
            assert ans is None and usage == {}
        finally:
            if old_key is not None:
                os.environ["GEMINI_API_KEY"] = old_key
            if old_cfg is not None:
                os.environ["GEMINI_CONFIG_FILE"] = old_cfg
            else:
                os.environ.pop("GEMINI_CONFIG_FILE", None)

        # 2. Optional Neon CLI dry-run enforces --auto-continue=false, thinking_level, store=false, [REDACTED]
        if shutil.which("gemini-api"):
            prompt = er.build_eval_prompt(["Candidate lossless audio track"], active)
            assert clip.name not in prompt, "raw filename must never enter prompt text"
            cmd, total_bytes = ef.build_gemini_command(
                attachments=[("Candidate lossless audio track", clip)],
                response_format=er.build_response_schema(active),
                prompt=prompt,
                model=ef.DEFAULT_NEON_MODEL,
                thinking_level="low",
                dry_run=True,
            )
            assert "--auto-continue=false" in cmd
            assert total_bytes > 0
            proc = subprocess.run(cmd, capture_output=True, text=True, shell=False, check=False, timeout=30)
            assert proc.returncode == 0, f"gemini-api --dry-run failed: {proc.stderr}"
            combined = proc.stdout + proc.stderr
            assert "[REDACTED]" in combined
            assert '"store": false' in combined or '"store":false' in combined
            assert '"thinking_level": "low"' in combined or '"thinking_level":"low"' in combined


def main() -> int:
    for fn in (
        check_rubric_selection_and_schemas,
        check_decisions_questions_and_parsers,
        check_transparent_rollup_and_tier_normalization,
        check_security_and_privacy_invariants,
        check_synthetic_flywheel_end_to_end,
        check_inline_packing_single_pass_av_and_graph_discovery,
        check_decisions_and_neon_dry_run_payloads,
    ):
        case(fn.__name__, fn)
    return finish()


if __name__ == "__main__":
    raise SystemExit(main())

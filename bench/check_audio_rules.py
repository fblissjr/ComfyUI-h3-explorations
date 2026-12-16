#!/usr/bin/env python3
"""Offline checks & deterministic wiki generator for `h3_audio_rules.py` and `bench/preflight_audio.py`.

Usage:
  CUDA_VISIBLE_DEVICES= <comfy venv python> bench/check_audio_rules.py          # verify (--check)
  CUDA_VISIBLE_DEVICES= <comfy venv python> bench/check_audio_rules.py --write  # regenerate docs/core/h3_audio_rules.md
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
REPO = BENCH_DIR.parent
for p in (str(REPO), str(BENCH_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from _lib import bootstrap, case, finish  # noqa: E402
import h3_audio_rules as ar  # noqa: E402
import h3_rules  # noqa: E402

DOC_PATH = REPO / "docs" / "core" / "h3_audio_rules.md"
PREFLIGHT_SCRIPT = BENCH_DIR / "preflight_audio.py"
TRANSFORM_SCRIPT = BENCH_DIR / "preflight_transform.py"


def _write_wav(path: Path, stereo: np.ndarray, sr: int = 32000, *, channels: int = 2) -> None:
    arr = np.asarray(stereo, dtype=np.float32)
    if channels == 1:
        data = arr[0:1].T
    elif channels == 2:
        data = arr[:2].T
    else:
        reps = [arr[i % arr.shape[0]] for i in range(channels)]
        data = np.stack(reps, axis=1)
    pcm = np.clip(np.round(data * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _noise_signal(dur_s: float = 2.0, sr: int = 32000, *, rms_db: float = -17.5, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    # Pink/bright musical surrogate with broadband transients for crest >= 14 dB and healthy flatness/air
    env = 0.25 + 0.75 * np.power(np.maximum(0.0, np.sin(2.0 * math.pi * 2.0 * t)), 8)
    base_l = rng.standard_normal(n) * env
    base_r = 0.75 * base_l + 0.25 * rng.standard_normal(n) * env
    stereo = np.stack([base_l, base_r], axis=0)
    # Soft-cap rare Gaussian >0.92 outliers so synthetic healthy fixture has peak ~ -1.0 dBFS and crest ~ 16.5 dB
    stereo = np.clip(stereo * (10.0 ** (rms_db / 20.0) / math.sqrt(float(np.mean(stereo ** 2)) + 1e-12)), -0.89, 0.89)
    cur_rms = math.sqrt(float(np.mean(stereo ** 2)) + 1e-12)
    want_rms = 10.0 ** (rms_db / 20.0)
    out = stereo * (want_rms / cur_rms)
    pk = float(np.max(np.abs(out)))
    if pk > 0.90:
        out = out * (0.89 / pk)
    return out.astype(np.float32)


def check_constants_and_bindings() -> None:
    assert ar.VIDEO_FPS == h3_rules.FPS == 24
    assert ar.AUDIO_LATENT_FPS == h3_rules.AUDIO_LATENT_RATE == 40
    assert ar.REF2VA_MAX_AUDIO_SECONDS == h3_rules.REFERENCE_MAX_DURATION == 15.0
    assert ar.DUAL_CLOCK_FRAMES == (39, 90, 141, 192, 243, 294, 345)
    assert ar.CHAIN_FRAMES == (141, 192, 243, 294, 345)
    for n in ar.DUAL_CLOCK_FRAMES:
        assert ar.is_dual_clock(n)
    # Negative controls: 17n+5 off-dual-clock counts must fail on_both_clocks
    for n in (5, 22, 56, 73, 107, 124, 328, 362):
        assert not ar.is_dual_clock(n), f"{n} unexpectedly passed is_dual_clock"

    for rate in ar.FIVE_CLOCK_RATES_HZ:
        val = ar.FIVE_CLOCK_STEP_SECONDS * rate
        assert abs(val - round(val)) < 1e-9, f"0.250s * {rate} not integer: {val}"
    assert ar.is_five_clock_aligned(0.250) and ar.is_five_clock_aligned(4.750) and ar.is_five_clock_aligned(24.000)
    assert not ar.is_five_clock_aligned(0.100)
    assert not ar.is_five_clock_aligned(-0.250)

    # Verify single-source bindings across pack modules
    bound_files = (
        REPO / "reference_conditioning.py",
        REPO / "audio_freeze.py",
        REPO / "h3_audio_vae.py",
        REPO / "sound_cues.py",
        BENCH_DIR / "h3_cover.py",
        BENCH_DIR / "preflight_graph.py",
    )
    def _imported_modules(fp: Path) -> set[str]:
        tree = ast.parse(fp.read_text(), filename=str(fp.relative_to(REPO)))
        mods: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods.add(node.module)
                if node.module in ("", "."):
                    mods.update(alias.name for alias in node.names)
        return mods

    for fp in bound_files:
        mods = _imported_modules(fp)
        assert any("h3_audio_rules" in m for m in mods), f"{fp.relative_to(REPO)} does not import h3_audio_rules: {mods}"

    # guide_latent.py delegates audio conditioning/padding to h3_audio_vae.py (which enforces h3_audio_rules)
    guide_mods = _imported_modules(REPO / "guide_latent.py")
    assert any("h3_audio_vae" in m for m in guide_mods), f"guide_latent.py does not import h3_audio_vae: {guide_mods}"


def check_doc_in_sync() -> None:
    expected = ar.render_rules_markdown()
    assert DOC_PATH.is_file(), f"missing {DOC_PATH.relative_to(REPO)} (run --write)"
    actual = DOC_PATH.read_text()
    assert actual == expected, f"{DOC_PATH.relative_to(REPO)} drifted from h3_audio_rules.py (run --write)"
    # Negative control: mutated markdown fails equality
    mutated = expected.replace("32,000 Hz", "44,100 Hz", 1)
    assert mutated != expected


def check_health_bands_on_synthetic() -> None:
    # 1. Healthy bright stereo signal
    healthy = _noise_signal(dur_s=2.0, rms_db=-17.5, seed=11)
    m_ok = ar.analyze_pcm_32k(healthy, role="ref_audio_1")
    codes_ok = {f.code for f in ar.evaluate_health(m_ok)}
    assert "health_ok" in codes_ok, f"expected health_ok, got {codes_ok}"

    # 2. Hot brickwalled master (soft-clipped tanh wave, > -13.5 dBFS and crest < 13 dB)
    t = np.arange(32000 * 2, dtype=np.float64) / 32000.0
    sq_l = np.tanh(3.5 * np.sin(2.0 * math.pi * 220.0 * t)) * 0.65
    sq_r = np.tanh(3.5 * np.sin(2.0 * math.pi * 220.0 * t + 0.2)) * 0.65
    m_hot = ar.analyze_pcm_32k(np.stack([sq_l, sq_r]), role="ref_audio_2")
    codes_hot = {f.code for f in ar.evaluate_health(m_hot)}
    assert "hot_master" in codes_hot and "brickwall_crest" in codes_hot, codes_hot
    assert ar.recommended_volume_trim_db(m_hot.rms_dbfs, m_hot.peak_dbfs) < 0

    # 3. Dark muffled audio (pure <1 kHz signal -> 3-8 kHz < -19 dB)
    dark_l = 0.16 * np.sin(2.0 * math.pi * 240.0 * t) + 0.08 * np.sin(2.0 * math.pi * 520.0 * t)
    dark_r = 0.16 * np.sin(2.0 * math.pi * 240.0 * t + 0.3) + 0.08 * np.sin(2.0 * math.pi * 520.0 * t + 0.4)
    # Add short transient pulse for crest >= 13 dB so only dark/boxy fires cleanly
    dark_l[1000] = 0.70
    dark_r[1000] = 0.70
    m_dark = ar.analyze_pcm_32k(np.stack([dark_l, dark_r]), role="ref_audio_1")
    codes_dark = {f.code for f in ar.evaluate_health(m_dark)}
    assert "dark_air" in codes_dark, codes_dark

    # 4. DC-shifted signal
    dc_sig = healthy + 0.05
    m_dc = ar.analyze_pcm_32k(dc_sig, role="freeze_audio")
    assert any(f.code == "dc_offset" for f in ar.evaluate_health(m_dc))

    # 5. Hard-clipped flat-top signal (peak <= 1.0, >= 100 samples >= 0.9999)
    clipped = healthy.copy()
    clipped[0, :200] = 1.0
    m_clp = ar.analyze_pcm_32k(clipped, role="ref_audio_2")
    assert any(f.code == "clipped_samples" and f.level == "FAIL" for f in ar.evaluate_health(m_clp))

    # 6. Anti-phase L/R
    anti = np.stack([healthy[0], -healthy[0]], axis=0)
    m_anti = ar.analyze_pcm_32k(anti, role="output")
    assert any(f.code == "phase_inverted" for f in ar.evaluate_health(m_anti))

    # 7. Near-silent signal
    quiet = healthy * 1e-3
    m_sil = ar.analyze_pcm_32k(quiet, role="ref_audio_1")
    assert any(f.code == "silent_audio" and f.level == "FAIL" for f in ar.evaluate_health(m_sil))


def check_preflight_cli_raw_and_graph() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        wav_ok = tmp / "clean_stereo.wav"
        wav_4ch = tmp / "four_chan.wav"
        _write_wav(wav_ok, _noise_signal(dur_s=12.0, rms_db=-17.5, seed=19), sr=32000, channels=2)
        _write_wav(wav_4ch, _noise_signal(dur_s=6.0, rms_db=-17.5, seed=23), sr=32000, channels=4)

        # Clean raw slice
        r_raw = subprocess.run(
            [
                sys.executable,
                str(PREFLIGHT_SCRIPT),
                str(wav_ok),
                "--role",
                "ref_audio_1",
                "--start",
                "0.0",
                "--duration",
                "4.750",
                "--length",
                "243",
                "--other-ref-dur",
                "10.125",
            ],
            capture_output=True,
            text=True,
        )
        assert r_raw.returncode == 0, r_raw.stdout + "\n" + r_raw.stderr
        assert "39+51m OK" in r_raw.stdout and "budget_ok" in r_raw.stdout

        # Clean graph with typed ref chain, AudioRefRouter, FreezeAudio, MiniMaxH3DecodeAudio
        graph_ok = tmp / "clean_cover.json"
        graph_ok.write_text(
            json.dumps(
                {
                    "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "x", "weight_dtype": "default"}},
                    "2": {"class_type": "MiniMaxH3EncoderLoader", "inputs": {"encoder_name": "q", "device": "default"}},
                    "3": {"class_type": "VAELoader", "inputs": {"vae_name": "v"}},
                    "4": {"class_type": "VAELoader", "inputs": {"vae_name": "a"}},
                    "10": {"class_type": "LoadImage", "inputs": {"image": "p.png"}},
                    "11": {"class_type": "MiniMaxH3AppendRefImage", "inputs": {"image": ["10", 0]}},
                    "20": {"class_type": "LoadAudio", "inputs": {"audio": str(wav_ok)}},
                    "21": {"class_type": "TrimAudioDuration", "inputs": {"audio": ["20", 0], "start_index": 0.0, "duration": 4.75}},
                    "22": {"class_type": "MiniMaxH3AppendRefAudio", "inputs": {"audio": ["21", 0], "references": ["11", 0]}},
                    "23": {"class_type": "TrimAudioDuration", "inputs": {"audio": ["20", 0], "start_index": 1.0, "duration": 10.125}},
                    "24": {"class_type": "MiniMaxH3AppendRefAudio", "inputs": {"audio": ["23", 0], "references": ["22", 0]}},
                    "30": {
                        "class_type": "MiniMaxH3EncodeReferences",
                        "inputs": {"clip": ["2", 0], "vae": ["3", 0], "audio_vae": ["4", 0], "references": ["24", 0], "length": 243},
                    },
                    "31": {"class_type": "MiniMaxH3PromptOnReferences", "inputs": {"encoded_references": ["30", 0], "prompt": "hi"}},
                    "40": {
                        "class_type": "MiniMaxH3FreezeAudio",
                        "inputs": {"latent": ["30", 1], "audio_vae": ["4", 0], "audio": ["20", 0], "start_seconds": 1.0, "audio_mask": 0.0},
                    },
                    "50": {"class_type": "MiniMaxH3AudioRefRouter", "inputs": {"model": ["1", 0], "melody_source": "ref_audio_2", "melody_clean_level": 1.0}},
                    "60": {"class_type": "MiniMaxH3DecodeAudio", "inputs": {"audio_vae": ["4", 0], "samples": ["40", 0], "level": "clip_guard"}},
                }
            )
        )
        rep_json = tmp / "report.json"
        r_g = subprocess.run(
            [sys.executable, str(PREFLIGHT_SCRIPT), "--graph", str(graph_ok), "--json", str(rep_json)],
            capture_output=True,
            text=True,
        )
        assert r_g.returncode == 0, r_g.stdout + "\n" + r_g.stderr
        assert rep_json.is_file() and json.loads(rep_json.read_text())["reports"][0]["length"] == 243

        # Negative control 1: Over-budget Ref2VA (> 15.0 s) & 4ch typed audio & off-39+51m freeze -> non-blocking exit 0 by default, exit 1 under --fail-on-error
        bad_graph = json.loads(graph_ok.read_text())
        bad_graph["20_4ch"] = {"class_type": "LoadAudio", "inputs": {"audio": str(wav_4ch)}}
        bad_graph["21"]["inputs"]["audio"] = ["20_4ch", 0]
        bad_graph["21"]["inputs"]["duration"] = 6.0  # 6.0 + 10.125 > 15.0
        bad_graph["30"]["inputs"]["length"] = 124  # off 39+51m dual clock!
        graph_bad = tmp / "bad_cover.json"
        graph_bad.write_text(json.dumps(bad_graph))
        r_bad = subprocess.run(
            [sys.executable, str(PREFLIGHT_SCRIPT), "--graph", str(graph_bad)],
            capture_output=True,
            text=True,
        )
        assert r_bad.returncode == 0, r_bad.stdout + "\n" + r_bad.stderr
        assert "unsupported_channels" in r_bad.stdout
        assert "off_dual_clock" in r_bad.stdout

        r_bad_strict = subprocess.run(
            [sys.executable, str(PREFLIGHT_SCRIPT), "--graph", str(graph_bad), "--fail-on-error"],
            capture_output=True,
            text=True,
        )
        assert r_bad_strict.returncode == 1, r_bad_strict.stdout + "\n" + r_bad_strict.stderr

        # Negative control 2: EOF overrun -> non-blocking exit 0 by default, exit 1 under --fail-on-error
        r_eof = subprocess.run(
            [sys.executable, str(PREFLIGHT_SCRIPT), str(wav_ok), "--start", "10.0", "--duration", "4.0"],
            capture_output=True,
            text=True,
        )
        assert r_eof.returncode == 0 and "slice_past_eof" in r_eof.stdout
        r_eof_strict = subprocess.run(
            [sys.executable, str(PREFLIGHT_SCRIPT), str(wav_ok), "--start", "10.0", "--duration", "4.0", "--fail-on-error"],
            capture_output=True,
            text=True,
        )
        assert r_eof_strict.returncode == 1 and "slice_past_eof" in r_eof_strict.stdout

        # Negative control 3: Missing file -> exit 2
        r_miss = subprocess.run(
            [sys.executable, str(PREFLIGHT_SCRIPT), str(tmp / "does_not_exist.wav")],
            capture_output=True,
            text=True,
        )
        assert r_miss.returncode == 2

        # Negative control 4: SGLang target-duration cap on standalone <Audio N>
        # 4a) Explicit TrimAudioDuration(9.25s) on 192f (8.000s) -> FAIL ref_audio_exceeds_target_duration
        wav_long = tmp / "ref_10p5s.wav"
        _write_wav(wav_long, _noise_signal(dur_s=10.5, sr=32000, rms_db=-17.5, seed=19), sr=32000)
        g_trunc_fail = {
            "20": {"class_type": "LoadAudio", "inputs": {"audio": str(wav_long)}},
            "21": {"class_type": "TrimAudioDuration", "inputs": {"audio": ["20", 0], "start_index": 0.0, "duration": 9.25}},
            "22": {"class_type": "MiniMaxH3AppendRefAudio", "inputs": {"audio": ["21", 0]}},
            "30": {"class_type": "MiniMaxH3EncodeReferences", "inputs": {"references": ["22", 0], "width": 1024, "height": 768, "length": 192}},
            "60": {"class_type": "MiniMaxH3DecodeAudio", "inputs": {"audio_vae": ["4", 0], "samples": ["40", 0], "level": "clip_guard"}},
        }
        p_trunc_fail = tmp / "trunc_fail.json"
        p_trunc_fail.write_text(json.dumps(g_trunc_fail))
        r_tf = subprocess.run(
            [sys.executable, str(PREFLIGHT_SCRIPT), "--graph", str(p_trunc_fail), "--fail-on-error"],
            capture_output=True,
            text=True,
        )
        assert r_tf.returncode == 1 and "ref_audio_exceeds_target_duration" in r_tf.stdout, r_tf.stdout

        # 4b) Explicit 8.05s (target + 0.05 resample margin) on 192f -> clean (no truncation error)
        g_trunc_margin = json.loads(json.dumps(g_trunc_fail))
        g_trunc_margin["21"]["inputs"]["duration"] = 8.05
        p_trunc_margin = tmp / "trunc_margin.json"
        p_trunc_margin.write_text(json.dumps(g_trunc_margin))
        r_tm = subprocess.run(
            [sys.executable, str(PREFLIGHT_SCRIPT), "--graph", str(p_trunc_margin), "--fail-on-error"],
            capture_output=True,
            text=True,
        )
        assert r_tm.returncode == 0 and "ref_audio_exceeds_target_duration" not in r_tm.stdout, r_tm.stdout

        # 4c) Untrimmed LoadAudio(10.5s) on 192f -> WARN ref_audio_exceeds_target_duration (exit 0 under --fail-on-error)
        g_trunc_warn = {
            "20": {"class_type": "LoadAudio", "inputs": {"audio": str(wav_long)}},
            "22": {"class_type": "MiniMaxH3AppendRefAudio", "inputs": {"audio": ["20", 0]}},
            "30": {"class_type": "MiniMaxH3EncodeReferences", "inputs": {"references": ["22", 0], "width": 1024, "height": 768, "length": 192}},
            "60": {"class_type": "MiniMaxH3DecodeAudio", "inputs": {"audio_vae": ["4", 0], "samples": ["40", 0], "level": "clip_guard"}},
        }
        p_trunc_warn = tmp / "trunc_warn.json"
        p_trunc_warn.write_text(json.dumps(g_trunc_warn))
        r_tw = subprocess.run(
            [sys.executable, str(PREFLIGHT_SCRIPT), "--graph", str(p_trunc_warn), "--fail-on-error"],
            capture_output=True,
            text=True,
        )
        assert r_tw.returncode == 0 and "ref_audio_exceeds_target_duration" in r_tw.stdout, r_tw.stdout

        # 4d) Direct audit_timing check: core MiniMaxH3ReferenceToVideo (cap_to_target_duration=False) skips target cap
        f_nocap = ar.audit_timing(
            role="ref_audio_1",
            length=192,
            start_s=0.0,
            duration_s=9.25,
            source_duration_s=10.5,
            explicit_duration=True,
            cap_to_target_duration=False,
        )
        assert all(f.code != "ref_audio_exceeds_target_duration" for f in f_nocap), f_nocap

        # 4e) 3-ref budget & <= 3 clip-count guard (coderef/MiniMax-H3/README.md)
        f_3ok = ar.audit_timing(
            role="ref_audio_3",
            length=192,
            start_s=0.0,
            duration_s=2.50,
            source_duration_s=10.5,
            other_ref_durations_s=(4.50, 8.00),
            require_five_clock=True,
        )
        assert any(f.code == "budget_ok" and f.level == "PASS" for f in f_3ok), f_3ok
        assert all(f.level != "FAIL" for f in f_3ok), f_3ok

        f_3over = ar.audit_timing(
            role="ref_audio_3",
            length=192,
            start_s=0.0,
            duration_s=3.00,
            source_duration_s=10.5,
            other_ref_durations_s=(4.50, 8.00),
        )
        assert any(f.code == "budget_exceeded" and f.level == "FAIL" for f in f_3over), f_3over

        f_4clips = ar.audit_timing(
            role="ref_audio_4",
            length=192,
            start_s=0.0,
            duration_s=2.00,
            source_duration_s=10.5,
            other_ref_durations_s=(2.50, 2.50, 8.00),
        )
        assert any(f.code == "ref_audio_clip_count_exceeded" and f.level == "FAIL" for f in f_4clips), f_4clips


def check_video_and_canvas_rules() -> None:
    bootstrap(cpu=True)
    from comfy_extras.nodes_minimax_h3 import adapt_canvas

    for w, h in (
        (1920, 1080),
        (1440, 1080),
        (1024, 1024),
        (768, 1344),
        (3840, 2160),
        (640, 480),
        (2560, 1080),
    ):
        assert h3_rules.trained_video_canvas(w, h) == adapt_canvas(w, h), (w, h)

    def _codes(w, h, n):
        return {f.code for f in h3_rules.audit_video_target(w, h, n)}

    assert {"off_video_vae_grid", "off_dual_clock_grid"}.issubset(_codes(1024, 768, 21))
    assert {"off_video_vae_grid", "off_dual_clock_grid"}.issubset(_codes(1024, 768, 65))
    assert "off_video_vae_grid" in _codes(1024, 768, 342) and "dual_clock_ok" in _codes(1024, 768, 342)
    assert "off_dual_clock_grid" in _codes(1024, 768, 124)
    assert "dual_clock_ok" in _codes(1024, 768, 243)
    assert "over_max_length" in _codes(1024, 768, 400)
    assert "single_frame_mode" in _codes(1024, 768, 1)
    assert "off_canvas_multiple_32" in _codes(1000, 750, 243)
    assert "outside_trained_canvas" in _codes(1920, 1080, 243)
    assert "canvas_ok" in _codes(1024, 768, 243)


def check_transform_canvas_reads_resolution_slots() -> None:
    """Until 2026-12-12 a width or height wired from `MiniMaxH3Resolution` read that node's own
    `length` input (`_resolve_int` scanned it by key, not by output slot), so every graph sized by
    the node was audited at a length-by-length canvas; and `single_frame` counted only on
    `MiniMaxH3GuideLatent`, so the image graphs were audited as video."""
    import preflight_transform as pt

    def graph(res_inputs, **cond_extra):
        cond = {"width": ["27", 0], "height": ["27", 1], "length": ["27", 2], **cond_extra}
        return {"27": {"class_type": "MiniMaxH3Resolution", "inputs": res_inputs},
                "5": {"class_type": "MiniMaxH3ReferenceConditioning", "inputs": cond}}

    wide = {"shape": "wide", "shape.wide_resolution": "1344x768  7/4  1008 tok/frame  1.00x", "length": 141}
    assert pt._resolve_canvas_and_length(graph(wide)) == (1344, 768, 141)
    # custom canvas; the length output is snapped like the node's (resolution.py: snap_length)
    custom = {"shape": "custom", "shape.width": 1024, "shape.height": 576, "length": 140}
    assert pt._resolve_canvas_and_length(graph(custom)) == (1024, 576, h3_rules.snap_length(140))
    # the canvas follows a picture preflight cannot see: unknown, never the length
    picture = {"shape": "same as the picture", "length": 141}
    assert pt._resolve_canvas_and_length(graph(picture)) == (None, None, 141)
    assert pt._resolve_canvas_and_length(graph(wide, single_frame=True))[2] == h3_rules.SINGLE_FRAME


def check_transform_reads_image_graphs() -> None:
    """Until 2026-12-12 every MiniMax-H3-Image graph read `canvas=unknown | length=unknown |
    mode=T2VA`: `MiniMaxH3ImageSize` has no width input to scan, its conditioning nodes were not
    canvas sources, and nothing marked a still as one frame. The canvas is the node's own math
    (`h3_config.resolve_canvas_and_target_size`), by output slot."""
    import h3_config
    import preflight_transform as pt

    size = {"megapixels": 4.0, "shape": "4:3", "generate_megapixels": 16.0}
    canvas_w, canvas_h, target_w, target_h = h3_config.resolve_canvas_and_target_size(
        4.0, "4:3", None, generate_megapixels=16.0)
    t2i = {"4": {"class_type": "MiniMaxH3ImageSize", "inputs": size},
           "5": {"class_type": "MiniMaxH3ImageConditioning",
                 "inputs": {"width": ["4", 0], "height": ["4", 1], "prompt": "p"}},
           "12": {"class_type": "MiniMaxH3ImageDownscale",
                  "inputs": {"target_width": ["4", 2], "target_height": ["4", 3]}}}
    assert pt._resolve_canvas_and_length(t2i) == (canvas_w, canvas_h, h3_rules.SINGLE_FRAME)
    assert (pt._resolve_int(t2i, ["4", 2]), pt._resolve_int(t2i, ["4", 3])) == (target_w, target_h)
    assert canvas_w * canvas_h > target_w * target_h  # the 16 MP generate canvas, not the target
    assert pt._describe_mode_and_unet(t2i)[0] == "Image T2I"
    # an edit: the picture sets the shape, which preflight cannot see
    edit = {"4": {"class_type": "MiniMaxH3ImageSize",
                  "inputs": {**size, "shape": "same as the picture", "picture": ["15", 0]}},
            "132": {"class_type": "MiniMaxH3EncodeImageReferences",
                    "inputs": {"width": ["4", 0], "height": ["4", 1], "images.image_1": ["15", 0]}}}
    assert pt._resolve_canvas_and_length(edit) == (None, None, h3_rules.SINGLE_FRAME)
    assert pt._describe_mode_and_unet(edit)[0] == "Image edit"
    # the shape from an expander is unknown too
    t2i_exp = {**t2i, "4": {"class_type": "MiniMaxH3ImageSize",
                            "inputs": {**size, "shape_from_expander": ["30", 1]}}}
    assert pt._resolve_canvas_and_length(t2i_exp)[:2] == (None, None)
    # standalone MiniMaxH3ImageSize with omitted megapixels uses its schema default
    standalone_size = {"4": {"class_type": "MiniMaxH3ImageSize", "inputs": {"shape": "4:3"}}}
    def_w, def_h, _, _ = h3_config.resolve_canvas_and_target_size(
        h3_config.H3_IMAGE_DELIVER_MEGAPIXELS, "4:3", None, generate_megapixels=h3_config.H3_IMAGE_MEGAPIXELS
    )
    assert pt._resolve_canvas_and_length(standalone_size) == (def_w, def_h, h3_rules.SINGLE_FRAME)
    # RED CONTROL: the empty latent in video mode is still a video
    video = {"61": {"class_type": "MiniMaxH3EmptyLatent",
                    "inputs": {"mode": "video", "width": 1344, "height": 768, "length": 141}}}
    assert pt._resolve_canvas_and_length(video) == (1344, 768, 141)
    assert pt._describe_mode_and_unet(video)[0] == "T2VA"
    still = {"61": {"class_type": "MiniMaxH3EmptyLatent",
                    "inputs": {"mode": "image", "width": 2048, "height": 2048, "length": 1}}}
    assert pt._describe_mode_and_unet(still)[0] == "Image T2I"


def _write_mp4_ntsc(path: Path, frames: int = 8, width: int = 64, height: int = 64) -> None:
    from fractions import Fraction
    import av

    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=Fraction(30000, 1001))
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        for i in range(frames):
            arr = np.full((height, width, 3), (i * 20) % 255, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


def check_transform_preflight_and_runner_hook() -> None:
    import contextlib
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import io
    import threading
    from _lib import comfy_client

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        wav_4ch = tmp / "four_chan.wav"
        _write_wav(wav_4ch, _noise_signal(dur_s=4.0, rms_db=-17.5, seed=31), sr=32000, channels=4)
        mp4_ntsc = tmp / "ntsc_clip.mp4"
        _write_mp4_ntsc(mp4_ntsc, frames=10, width=64, height=64)

        no_path_env = {"PATH": "", "HOME": str(Path.home())}
        r_aud = subprocess.run(
            [sys.executable, str(PREFLIGHT_SCRIPT), str(wav_4ch), "--role", "ref_audio_1"],
            capture_output=True,
            text=True,
            env=no_path_env,
        )
        assert r_aud.returncode == 0 and "unsupported_channels" in r_aud.stdout, r_aud.stdout + r_aud.stderr

        # Graph with raw 29.97fps MaskedSource (force_rate=0) + multi-defect target + 4ch audio -> non-blocking exit 0
        g_warn = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "minimax_h3_ref2va_pruned_int8_convrot.safetensors", "weight_dtype": "default"}},
            "2": {"class_type": "VHS_LoadVideoFFmpegPath", "inputs": {"video": str(mp4_ntsc), "force_rate": 0}},
            "3": {"class_type": "MiniMaxH3MaskedSource", "inputs": {"frames": ["2", 0], "replace": "head"}},
            "4": {"class_type": "LoadAudio", "inputs": {"audio": str(wav_4ch)}},
            "5": {"class_type": "MiniMaxH3AppendRefAudio", "inputs": {"audio": ["4", 0]}},
            "6": {"class_type": "MiniMaxH3EncodeReferences", "inputs": {"references": ["5", 0], "width": 1000, "height": 750, "length": 65}},
        }
        g_warn_path = tmp / "multi_defect.json"
        g_warn_path.write_text(json.dumps(g_warn))
        r_tx = subprocess.run(
            [sys.executable, str(TRANSFORM_SCRIPT), str(g_warn_path)],
            capture_output=True,
            text=True,
            env=no_path_env,
        )
        assert r_tx.returncode == 0, r_tx.stdout + "\n" + r_tx.stderr
        assert "off_video_vae_grid" in r_tx.stdout
        assert "off_canvas_multiple_32" in r_tx.stdout
        assert "video_fps_mismatch" in r_tx.stdout
        assert "unsupported_channels" in r_tx.stdout

        # Resampled video ref (MiniMaxH3AppendRefVideo) or force_rate=24 -> video_fps_resampled (no WARN)
        g_ok_vid = {
            "1": {"class_type": "VHS_LoadVideoFFmpegPath", "inputs": {"video": str(mp4_ntsc), "force_rate": 0}},
            "2": {"class_type": "MiniMaxH3AppendRefVideo", "inputs": {"frames": ["1", 0], "video_info": ["1", 3]}},
            "3": {"class_type": "MiniMaxH3EncodeReferences", "inputs": {"references": ["2", 0], "width": 1024, "height": 768, "length": 243}},
        }

        # Verify MiniMaxH3FreezeAudioChannel.gain_db is accounted for by preflight_audio.audit_graph
        wav_hot = tmp / "hot_master.wav"
        _write_wav(wav_hot, _noise_signal(dur_s=9.0, rms_db=-10.0, seed=41), sr=32000, channels=2)
        g_dc_gain = {
            "1": {"class_type": "LoadAudio", "inputs": {"audio": str(wav_hot)}},
            "2": {
                "class_type": "MiniMaxH3FreezeAudioChannel",
                "inputs": {"audio": ["1", 0], "start_seconds": 0.0, "gain_db": -10.0, "frozen_channel": "left"},
            },
            "3": {"class_type": "MiniMaxH3ReferenceConditioning", "inputs": {"width": 1024, "height": 768, "length": 192}},
        }
        import preflight_audio as _pa
        import preflight_transform as _pt

        rep_dc = _pa.audit_graph_dict(g_dc_gain, target_label="dc_gain_test")
        assert rep_dc["rows"] and -21.0 <= rep_dc["rows"][0]["rms_dbfs"] <= -18.5, rep_dc["rows"]

        # Verify MiniMaxH3AppendRefImage DynamicCombo keys (size_policy.dit_short_edge & qwen_view.qwen_view='shared'|'separate')
        from PIL import Image

        img_p = tmp / "ref_pic.png"
        Image.fromarray(np.full((1280, 1280, 3), 120, dtype=np.uint8)).save(img_p)
        g_img_pol = {
            "1": {"class_type": "LoadImage", "inputs": {"image": str(img_p)}},
            "2": {
                "class_type": "MiniMaxH3AppendRefImage",
                "inputs": {
                    "image": ["1", 0],
                    "size_policy.size_policy": "max",
                    "size_policy.dit_short_edge": 1024,
                    "qwen_view.qwen_view": "shared",
                },
            },
            "3": {"class_type": "MiniMaxH3EncodeReferences", "inputs": {"references": ["2", 0], "width": 1024, "height": 768, "length": 192}},
        }
        tx_pol = _pt.inspect_graph(g_img_pol, label="img_pol_test")
        assert tx_pol["visual_inputs"] and "VAE+Qwen 1024x1024" in tx_pol["visual_inputs"][0]["h3_transform"], tx_pol["visual_inputs"]
        g_img_pol["2"]["inputs"]["qwen_view.qwen_view"] = "separate"
        g_img_pol["2"]["inputs"]["qwen_view.qwen_short_edge"] = 384
        tx_pol_sep = _pt.inspect_graph(g_img_pol, label="img_pol_sep")
        assert "384" in tx_pol_sep["visual_inputs"][0]["h3_transform"], tx_pol_sep["visual_inputs"]
        g_ok_vid_path = tmp / "ref_video_resampled.json"
        g_ok_vid_path.write_text(json.dumps(g_ok_vid))
        r_ok = subprocess.run([sys.executable, str(TRANSFORM_SCRIPT), str(g_ok_vid_path)], capture_output=True, text=True, env=no_path_env)
        assert r_ok.returncode == 0 and "video_fps_resampled" in r_ok.stdout and "video_fps_mismatch" not in r_ok.stdout, r_ok.stdout

        # Runner hook test: ephemeral HTTP server simulating /prompt
        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                ln = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(ln)
                body = json.dumps({"prompt_id": "test-123"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, fmt, *args):
                return

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            comfy_client._SEEN_PREFLIGHT_HASHES.clear()
            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                pid = comfy_client.submit_prompt(g_ok_vid, base_url=f"http://127.0.0.1:{srv.server_port}")
            assert pid == "test-123", pid
            assert "=== H3 Transformation Preflight:" in err_buf.getvalue(), err_buf.getvalue()
        finally:
            srv.shutdown()
            srv.server_close()


def check_cover_sdedit_and_sampler_guards() -> None:
    import h3_config
    import preflight_transform as pt

    # 1. Clean Base-28 2-pass cover (AudioRefineMask + <Audio 1..2> + denoise=1.0 + Regime B AudioRefRouter) -> 0 findings
    g_clean_b = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "minimax_h3_ref2va.safetensors"}},
        "10": {"class_type": "LoadAudio", "inputs": {"audio": "ref1.wav"}},
        "11": {"class_type": "MiniMaxH3AppendRefAudio", "inputs": {"audio": ["10", 0]}},
        "12": {"class_type": "MiniMaxH3EncodeReferences", "inputs": {"references": ["11", 0], "width": 1024, "height": 768, "length": 192}},
        "13": {"class_type": "MiniMaxH3PromptOnReferences", "inputs": {"encoded_references": ["12", 0], "prompt": "hi"}},
        "14": {"class_type": "MiniMaxH3AudioRefineMask", "inputs": {"latent": ["12", 1], "video_mask": 0.0, "audio_mask": 1.0}},
        "15": {
            "class_type": "MiniMaxH3AudioRefRouter",
            "inputs": {
                "model": ["1", 0],
                "melody_gain_early": 2.5,
                "melody_gain_late": 0.0,
                "timbre_gain_early": 0.3,
                "timbre_gain_late": 2.5,
            },
        },
        "16": {"class_type": "BasicScheduler", "inputs": {"model": ["15", 0], "scheduler": "simple", "steps": 28, "denoise": 1.0}},
        "17": {"class_type": "BasicGuider", "inputs": {"model": ["15", 0], "conditioning": ["13", 0]}},
        "18": {"class_type": "SamplerCustomAdvanced", "inputs": {"guider": ["17", 0], "sigmas": ["16", 0], "latent_image": ["14", 0]}},
    }
    assert pt._audit_samplers(g_clean_b) == [], pt._audit_samplers(g_clean_b)

    # 2. Clean 1-pass dual_channel_cover with SplitSigmas slot 1 continuation -> 0 findings
    g_dual = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "minimax_h3_ref2va.safetensors"}},
        "10": {"class_type": "LoadAudio", "inputs": {"audio": "ref1.wav"}},
        "11": {"class_type": "MiniMaxH3AppendRefAudio", "inputs": {"audio": ["10", 0]}},
        "12": {"class_type": "MiniMaxH3EncodeReferences", "inputs": {"references": ["11", 0], "width": 1024, "height": 768, "length": 243}},
        "13": {"class_type": "BasicScheduler", "inputs": {"model": ["1", 0], "scheduler": "simple", "steps": 28, "denoise": 1.0}},
        "14": {"class_type": "SplitSigmas", "inputs": {"sigmas": ["13", 0], "step": 17}},
        "15": {"class_type": "BasicGuider", "inputs": {"model": ["1", 0], "conditioning": ["12", 0]}},
        "16": {"class_type": "SamplerCustomAdvanced", "inputs": {"guider": ["15", 0], "sigmas": ["14", 0], "latent_image": ["12", 1]}},
        "17": {"class_type": "MiniMaxH3UnfreezeAudioChannel", "inputs": {"samples": ["16", 0], "denoised": ["16", 1]}},
        "18": {"class_type": "SamplerCustomAdvanced", "inputs": {"guider": ["15", 0], "sigmas": ["14", 1], "latent_image": ["17", 0]}},
    }
    assert pt._audit_samplers(g_dual) == [], pt._audit_samplers(g_dual)

    # 3. Clean Pika Pass 1 (sigma_0=1.0) + undistilled non-cover Pass 2 AUDIO_REFINE (denoise=0.5, no <Audio N>) -> 0 findings
    g_pika_refine = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "minimax_h3_fl2va.safetensors"}},
        "2": {"class_type": "MiniMaxH3LoRABranch", "inputs": {"model": ["1", 0], "lora_name": "pika_h3_fl2va.safetensors", "strength": 1.0}},
        "3": {"class_type": "MiniMaxH3Conditioning", "inputs": {"prompt": "hi", "width": 1024, "height": 768, "length": 192}},
        "4": {"class_type": "ManualSigmas", "inputs": {"sigmas": "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0"}},
        "5": {"class_type": "BasicGuider", "inputs": {"model": ["2", 0], "conditioning": ["3", 0]}},
        "10": {"class_type": "SamplerCustomAdvanced", "inputs": {"guider": ["5", 0], "sigmas": ["4", 0], "latent_image": ["3", 1]}},
        "83": {"class_type": "MiniMaxH3AudioRefineMask", "inputs": {"latent": ["10", 0], "video_mask": 0.0, "audio_mask": 1.0}},
        "84": {"class_type": "BasicScheduler", "inputs": {"model": ["1", 0], "scheduler": "simple", "steps": 6, "denoise": 0.5}},
        "86": {"class_type": "BasicGuider", "inputs": {"model": ["1", 0], "conditioning": ["3", 0]}},
        "87": {"class_type": "SamplerCustomAdvanced", "inputs": {"guider": ["86", 0], "sigmas": ["84", 0], "latent_image": ["83", 0]}},
    }
    assert pt._audit_samplers(g_pika_refine) == [], pt._audit_samplers(g_pika_refine)

    # 4. Negative control: Pika truncated ManualSigmas + AudioRefineMask + <Audio 1> + preserve_lip_sync -> 2 FAIL + 1 WARN
    g_bad_pika_sdedit = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "minimax_h3_ref2va.safetensors"}},
        "2": {"class_type": "MiniMaxH3LoRABranch", "inputs": {"model": ["1", 0], "lora_name": "pika_h3_ref2va.safetensors", "strength": 1.0}},
        "3": {"class_type": "MiniMaxH3QueryRouter", "inputs": {"model": ["2", 0], "aud_to_vid_gain": 0.0, "aud_to_vid_mode": "preserve_lip_sync"}},
        "10": {"class_type": "LoadAudio", "inputs": {"audio": "ref1.wav"}},
        "11": {"class_type": "MiniMaxH3AppendRefAudio", "inputs": {"audio": ["10", 0]}},
        "12": {"class_type": "MiniMaxH3ReferenceConditioning", "inputs": {"references": ["11", 0], "width": 1024, "height": 768, "length": 192}},
        "14": {"class_type": "MiniMaxH3AudioRefineMask", "inputs": {"latent": ["12", 1], "video_mask": 0.0, "audio_mask": 1.0}},
        "16": {"class_type": "ManualSigmas", "inputs": {"sigmas": "0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0"}},
        "17": {"class_type": "BasicGuider", "inputs": {"model": ["3", 0], "conditioning": ["12", 0]}},
        "18": {"class_type": "SamplerCustomAdvanced", "inputs": {"guider": ["17", 0], "sigmas": ["16", 0], "latent_image": ["14", 0]}},
    }
    bad_f = pt._audit_samplers(g_bad_pika_sdedit)
    bad_map = {f["code"]: f["level"] for f in bad_f}
    assert bad_map.get("pika_truncated_sigmas") == "FAIL", bad_f
    assert bad_map.get("pika_banned_on_covers") == "FAIL", bad_f
    assert bad_map.get("cover_audio_sdedit_banned") == "FAIL", bad_f
    assert bad_map.get("preserve_lip_sync_with_ref_audio") == "WARN", bad_f

    # 4b. Negative control: Pika at sigma_0=1.0 on cover (AudioRefRouter) -> pika_banned_on_covers FAIL even at sigma_0=1.0
    g_pika_cov_full = json.loads(json.dumps(g_clean_b))
    g_pika_cov_full["2"] = {"class_type": "MiniMaxH3LoRABranch", "inputs": {"model": ["1", 0], "lora_name": "pika_h3_ref2va.safetensors", "strength": 1.0}}
    g_pika_cov_full["15"]["inputs"]["model"] = ["2", 0]
    g_pika_cov_full["16"] = {"class_type": "ManualSigmas", "inputs": {"sigmas": "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0"}}
    f_pika_cov = {f["code"]: f["level"] for f in pt._audit_samplers(g_pika_cov_full)}
    assert f_pika_cov.get("pika_banned_on_covers") == "FAIL", f_pika_cov
    assert "pika_truncated_sigmas" not in f_pika_cov, f_pika_cov

    # 4c. Negative control: unbacked SplitSigmas[1] without upstream Stage-1 sampler -> cover_audio_sdedit_banned FAIL
    g_unbacked_split = json.loads(json.dumps(g_clean_b))
    g_unbacked_split["16b"] = {"class_type": "SplitSigmas", "inputs": {"sigmas": ["16", 0], "step": 14}}
    g_unbacked_split["18"]["inputs"]["sigmas"] = ["16b", 1]
    f_unbacked = {f["code"]: f["level"] for f in pt._audit_samplers(g_unbacked_split)}
    assert f_unbacked.get("cover_audio_sdedit_banned") == "FAIL", f_unbacked

    # 5. Negative control: Base-28 Audio SDEdit (denoise=0.5) on cover -> cover_audio_sdedit_banned FAIL (no pika_truncated_sigmas)
    g_base_sdedit = json.loads(json.dumps(g_clean_b))
    g_base_sdedit["16"]["inputs"]["denoise"] = 0.5
    f_base_sd = pt._audit_samplers(g_base_sdedit)
    assert {f["code"]: f["level"] for f in f_base_sd} == {"cover_audio_sdedit_banned": "FAIL"}, f_base_sd

    # 6. Negative control: QueryRouter(aud_to_vid_gain=0.0) + non-identity AudioRefRouter -> FAIL
    g_conflict = json.loads(json.dumps(g_clean_b))
    g_conflict["19"] = {"class_type": "MiniMaxH3QueryRouter", "inputs": {"model": ["15", 0], "aud_to_vid_gain": 0.0, "aud_to_vid_mode": "preserve_lip_sync"}}
    g_conflict["17"]["inputs"]["model"] = ["19", 0]
    f_conf = {f["code"]: f["level"] for f in pt._audit_samplers(g_conflict)}
    assert f_conf.get("query_router_audio_ref_router_conflict") == "FAIL", f_conf
    assert f_conf.get("preserve_lip_sync_with_ref_audio") == "WARN", f_conf

    # 6b. Negative control: QueryRouter(section_split='soundscape_to_audio') & ClauseVolume(audio_gain=0.5) + non-1.0 AudioRefRouter -> FAIL
    g_conf_sec = json.loads(json.dumps(g_clean_b))
    g_conf_sec["19"] = {"class_type": "MiniMaxH3QueryRouter", "inputs": {"model": ["15", 0], "section_split": "soundscape_to_audio"}}
    g_conf_sec["17"]["inputs"]["model"] = ["19", 0]
    assert {f["code"]: f["level"] for f in pt._audit_samplers(g_conf_sec)}.get("query_router_audio_ref_router_conflict") == "FAIL"

    g_conf_cv = json.loads(json.dumps(g_clean_b))
    g_conf_cv["19"] = {"class_type": "MiniMaxH3ClauseVolume", "inputs": {"model": ["15", 0], "audio_gain": 0.5}}
    g_conf_cv["17"]["inputs"]["model"] = ["19", 0]
    assert {f["code"]: f["level"] for f in pt._audit_samplers(g_conf_cv)}.get("query_router_audio_ref_router_conflict") == "FAIL"

    g_conf_cv_ramp = json.loads(json.dumps(g_clean_b))
    g_conf_cv_ramp["19"] = {
        "class_type": "MiniMaxH3ClauseVolume",
        "inputs": {"model": ["15", 0], "audio_gain": 1.0, "enable_temporal_ramp": True, "ramp_end_gain": 8.0},
    }
    g_conf_cv_ramp["17"]["inputs"]["model"] = ["19", 0]
    assert {f["code"]: f["level"] for f in pt._audit_samplers(g_conf_cv_ramp)}.get("query_router_audio_ref_router_conflict") == "FAIL"

    # 6c. Negative control: Pika on dual-channel cover Stage 1 (MiniMaxH3FreezeAudioChannel) -> pika_banned_on_covers FAIL
    g_pika_dc_s1 = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "minimax_h3_ref2va.safetensors"}},
        "2": {"class_type": "MiniMaxH3LoRABranch", "inputs": {"model": ["1", 0], "lora_name": "pika_h3_ref2va.safetensors", "strength": 1.0}},
        "12": {"class_type": "MiniMaxH3ReferenceConditioning", "inputs": {"width": 1024, "height": 768, "length": 192}},
        "13": {"class_type": "MiniMaxH3FreezeAudioChannel", "inputs": {"av_latent": ["12", 1], "frozen_channel": "left"}},
        "16": {"class_type": "ManualSigmas", "inputs": {"sigmas": "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0"}},
        "17": {"class_type": "BasicGuider", "inputs": {"model": ["2", 0], "conditioning": ["12", 0]}},
        "18": {"class_type": "SamplerCustomAdvanced", "inputs": {"guider": ["17", 0], "sigmas": ["16", 0], "latent_image": ["13", 0]}},
    }
    assert {f["code"]: f["level"] for f in pt._audit_samplers(g_pika_dc_s1)}.get("pika_banned_on_covers") == "FAIL"

    # 6d. Negative control: 1-pass unrouted dual-<Audio> Pika cover -> FAIL; single-<Audio 1> non-cover Pika preview -> clean!
    g_pika_dual_ref = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "minimax_h3_ref2va.safetensors"}},
        "2": {"class_type": "MiniMaxH3LoRABranch", "inputs": {"model": ["1", 0], "lora_name": "pika_h3_ref2va.safetensors", "strength": 1.0}},
        "10a": {"class_type": "LoadAudio", "inputs": {"audio": "ref1.wav"}},
        "10b": {"class_type": "LoadAudio", "inputs": {"audio": "src.wav"}},
        "11a": {"class_type": "MiniMaxH3AppendRefAudio", "inputs": {"audio": ["10a", 0]}},
        "11b": {"class_type": "MiniMaxH3AppendRefAudio", "inputs": {"references": ["11a", 0], "audio": ["10b", 0]}},
        "12": {"class_type": "MiniMaxH3ReferenceConditioning", "inputs": {"references": ["11b", 0], "width": 1024, "height": 768, "length": 192}},
        "16": {"class_type": "ManualSigmas", "inputs": {"sigmas": "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0"}},
        "17": {"class_type": "BasicGuider", "inputs": {"model": ["2", 0], "conditioning": ["12", 0]}},
        "18": {"class_type": "SamplerCustomAdvanced", "inputs": {"guider": ["17", 0], "sigmas": ["16", 0], "latent_image": ["12", 1]}},
    }
    assert {f["code"]: f["level"] for f in pt._audit_samplers(g_pika_dual_ref)}.get("pika_banned_on_covers") == "FAIL"

    g_pika_single_ref = json.loads(json.dumps(g_pika_dual_ref))
    g_pika_single_ref["12"]["inputs"]["references"] = ["11a", 0]
    assert pt._audit_samplers(g_pika_single_ref) == [], pt._audit_samplers(g_pika_single_ref)

    # 6e. Negative control: Pass-1 Pika feeding Pass-2 Base cover (AudioRefineMask + <Audio 1>) -> FAIL on Pass-1 sampler!
    g_pika_p1_to_p2_cov = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "minimax_h3_ref2va.safetensors"}},
        "2": {"class_type": "MiniMaxH3LoRABranch", "inputs": {"model": ["1", 0], "lora_name": "pika_h3_ref2va.safetensors", "strength": 1.0}},
        "3": {"class_type": "MiniMaxH3ReferenceConditioning", "inputs": {"width": 1024, "height": 768, "length": 192}},
        "4": {"class_type": "ManualSigmas", "inputs": {"sigmas": "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0"}},
        "5": {"class_type": "BasicGuider", "inputs": {"model": ["2", 0], "conditioning": ["3", 0]}},
        "10": {"class_type": "SamplerCustomAdvanced", "inputs": {"guider": ["5", 0], "sigmas": ["4", 0], "latent_image": ["3", 1]}},
        "20": {"class_type": "LoadAudio", "inputs": {"audio": "ref1.wav"}},
        "21": {"class_type": "MiniMaxH3AppendRefAudio", "inputs": {"audio": ["20", 0]}},
        "22": {"class_type": "MiniMaxH3ReferenceConditioning", "inputs": {"references": ["21", 0], "width": 1024, "height": 768, "length": 192}},
        "83": {"class_type": "MiniMaxH3AudioRefineMask", "inputs": {"latent": ["10", 0], "video_mask": 0.0, "audio_mask": 1.0}},
        "84": {"class_type": "BasicScheduler", "inputs": {"model": ["1", 0], "scheduler": "simple", "steps": 16, "denoise": 1.0}},
        "86": {"class_type": "BasicGuider", "inputs": {"model": ["1", 0], "conditioning": ["22", 0]}},
        "87": {"class_type": "SamplerCustomAdvanced", "inputs": {"guider": ["86", 0], "sigmas": ["84", 0], "latent_image": ["83", 0]}},
    }
    f_p1p2 = pt._audit_samplers(g_pika_p1_to_p2_cov)
    assert any(f["code"] == "pika_banned_on_covers" and f["level"] == "FAIL" and "#10" in f["actual"] for f in f_p1p2), f_p1p2

    # 7. Regime-A AudioRefRouter (all 4 gains == 1.0) + preserve_lip_sync -> WARN only, zero FAIL (matches check_h3_cover)
    g_reg_a = json.loads(json.dumps(g_conflict))
    for gk in ("melody_gain_early", "melody_gain_late", "timbre_gain_early", "timbre_gain_late"):
        g_reg_a["15"]["inputs"][gk] = 1.0
    f_rega = pt._audit_samplers(g_reg_a)
    assert all(f["level"] != "FAIL" for f in f_rega), f_rega
    assert any(f["code"] == "preserve_lip_sync_with_ref_audio" and f["level"] == "WARN" for f in f_rega), f_rega

    # 8. Sweep every shipped API workflow via h3_config.graph_paths(): zero false FAILs
    shipped_paths = list(h3_config.graph_paths(REPO / "workflows"))
    assert shipped_paths, "h3_config.graph_paths() returned no workflows"
    for gp in shipped_paths:
        raw = json.loads(gp.read_text())
        if isinstance(raw, dict) and not isinstance(raw.get("nodes"), list):
            fails = [f for f in pt._audit_samplers(raw) if f["level"] == "FAIL"]
            assert not fails, f"shipped graph {gp.relative_to(REPO)} hit unexpected sampler FAIL: {fails}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write", action="store_true", help="Regenerate docs/core/h3_audio_rules.md from h3_audio_rules.py.")
    ap.add_argument("--check", action="store_true", help="Verify docs & audio rules (default).")
    args = ap.parse_args(argv)

    if args.write:
        DOC_PATH.parent.mkdir(parents=True, exist_ok=True)
        DOC_PATH.write_text(ar.render_rules_markdown())
        print(f"wrote {DOC_PATH.relative_to(REPO)}")
        return 0

    for fn in (
        check_constants_and_bindings,
        check_doc_in_sync,
        check_health_bands_on_synthetic,
        check_preflight_cli_raw_and_graph,
        check_video_and_canvas_rules,
        check_transform_canvas_reads_resolution_slots,
        check_transform_reads_image_graphs,
        check_transform_preflight_and_runner_hook,
        check_cover_sdedit_and_sampler_guards,
    ):
        case(fn.__name__, fn)
    return finish()


if __name__ == "__main__":
    raise SystemExit(main())

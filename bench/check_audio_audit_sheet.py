#!/usr/bin/env python3
"""Offline CPU unit tests for `bench/audio_audit_sheet.py`."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "bench"))

import audio_audit_sheet  # noqa: E402
import cover_audio_audit  # noqa: E402

SR = audio_audit_sheet.SR


def _write_wav(path: Path, stereo: np.ndarray) -> Path:
    x = np.clip(stereo.T, -1.0, 1.0)
    pcm = (x * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    return path


def _synth_fullband(dur_s: float = 3.0) -> np.ndarray:
    t = np.arange(int(dur_s * SR), dtype=np.float64) / float(SR)
    # Bass (82 Hz E2) + vocal/chord (220 Hz A3 + 330 Hz E4 + 440 Hz A4) + air (10 kHz) + rhythmic bursts
    env = 0.4 + 0.6 * (0.5 + 0.5 * np.sin(2.0 * math.pi * 2.0 * t)) ** 4
    sig = (
        0.35 * np.sin(2.0 * math.pi * 82.41 * t)
        + 0.25 * np.sin(2.0 * math.pi * 220.0 * t)
        + 0.18 * np.sin(2.0 * math.pi * 329.63 * t)
        + 0.12 * np.sin(2.0 * math.pi * 440.0 * t)
        + 0.08 * np.sin(2.0 * math.pi * 10000.0 * t)
    ) * env
    rng = np.random.default_rng(7)
    side = 0.02 * rng.standard_normal(len(t))
    return np.stack([sig + side, sig - side], axis=0).astype(np.float32)


def _synth_tincan(dur_s: float = 3.0) -> np.ndarray:
    t = np.arange(int(dur_s * SR), dtype=np.float64) / float(SR)
    # Scooped bass, heavy 1.5 kHz tin-can resonance, decorrelated L/R, low-passed below 8 kHz
    rng = np.random.default_rng(11)
    l = 0.55 * np.sin(2.0 * math.pi * 1500.0 * t) + 0.15 * np.sin(2.0 * math.pi * 880.0 * t) + 0.05 * rng.standard_normal(len(t))
    r = 0.55 * np.sin(2.0 * math.pi * 1500.0 * t + 1.8) + 0.15 * np.sin(2.0 * math.pi * 880.0 * t + 1.4) + 0.05 * rng.standard_normal(len(t))
    # Hard lowpass via FFT < 6 kHz
    freqs = np.fft.rfftfreq(len(t), d=1.0 / SR)
    for ch in (l, r):
        sp = np.fft.rfft(ch)
        sp[freqs > 6000.0] = 0.0
        ch[:] = np.fft.irfft(sp, n=len(t))
    return np.stack([l, r], axis=0).astype(np.float32)


def test_parity_and_anomalies() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        tgt = _write_wav(root / "target.wav", _synth_fullband())
        ref_b = _write_wav(root / "ref_b.wav", _synth_fullband())
        clean = _write_wav(root / "clean.wav", _synth_fullband())
        tin = _write_wav(root / "tincan.wav", _synth_tincan())

        data = audio_audit_sheet.extract_audit_data(
            [("clean", clean), ("tincan", tin)],
            target_ref=tgt,
            target_vocal_ref=tgt,
            target_b_ref=ref_b,
            vocal_shift_semitones=-12,
            title="Synthetic Unit Test",
        )
        # Strict JSON serialization (no NaNs!)
        raw_json = json.dumps(data, allow_nan=False)
        reloaded = json.loads(raw_json)

        # Parity with cover_audio_audit.py
        ref_audit = cover_audio_audit.audit_audio(clean, target_ref=tgt, target_b_ref=ref_b)
        got = reloaded["arms"][0]["summary"]
        assert got["naturalness"] == ref_audit["naturalness"], "naturalness mismatch"
        assert got["melody_rhythm"] == ref_audit["melody_rhythm"], "melody_rhythm mismatch"
        assert got["timbre"] == ref_audit["timbre"], "timbre mismatch"

        # Tin-can detection & HF cliff detection
        tin_sum = reloaded["arms"][1]["summary"]
        assert tin_sum["band_delta_vs_ref_b_db"]["lt120"] < -3.0, tin_sum["band_delta_vs_ref_b_db"]
        assert tin_sum["band_delta_vs_ref_b_db"]["1k_3k"] > 2.0, tin_sum["band_delta_vs_ref_b_db"]
        assert tin_sum["hf_cliff_hz"] <= 6800.0, f"Expected HF cliff <= 6800 Hz, got {tin_sum['hf_cliff_hz']}"

        # Render Pareto mode strictly from reloaded JSON
        png_pareto = root / "pareto.png"
        audio_audit_sheet.render_audit_sheet(reloaded, png_pareto)
        with Image.open(png_pareto) as im:
            assert im.size[0] >= 1800 and im.size[1] >= 1200, im.size
            assert np.std(np.asarray(im)) > 15.0, "Blank Pareto PNG"
        print(
            f"PASS parity_and_anomalies: d<120={tin_sum['band_delta_vs_ref_b_db']['lt120']:+.1f}dB, "
            f"d1-3k={tin_sum['band_delta_vs_ref_b_db']['1k_3k']:+.1f}dB, hf_cliff={tin_sum['hf_cliff_hz']}Hz"
        )


def test_flowchef_parser_and_trace_render() -> None:
    sample_log = """
Nov 28 17:03:26 host comfyui[1]: [INFO] [FlowChef:flowdps] step 00/28 sig_a=1.000 phi=0.00 L_ch=nan L_mel=nan L_on=nan L_env=nan shift=0.000 grad=0ms
Nov 28 17:03:50 host comfyui[1]: [INFO] [FlowChef:flowdps] step 02/28 sig_a=0.975 phi=1.00 L_ch=0.454 L_mel=0.670 L_on=0.392 L_env=0.767 shift=0.341 grad=1455ms
Nov 28 17:04:40 host comfyui[1]: [INFO] [FlowChef:flowdps] step 06/28 sig_a=0.917 phi=1.00 L_ch=0.252 L_mel=0.436 L_on=0.221 L_env=0.237 shift=0.321 grad=1198ms
Nov 28 17:05:10 host comfyui[1]: [INFO] [FlowChef:flowdps] step 27/28 sig_a=0.100 phi=0.00 L_ch=nan L_mel=nan L_on=nan L_env=nan shift=0.000 grad=1ms
Nov 28 17:06:00 host comfyui[1]: [INFO] [FlowChef:flowchef] step 00/28 sig_a=1.000 phi=0.00 L_ch=nan L_mel=nan L_on=nan L_env=nan shift=0.000 grad=0ms
Nov 28 17:06:15 host comfyui[1]: [INFO] [FlowChef:flowchef] step 02/28 sig_a=0.975 phi=1.00 L_ch=0.410 L_mel=0.610 L_on=0.350 L_env=0.500 shift=0.120 grad=420ms
"""
    runs = audio_audit_sheet.parse_flowchef_log(sample_log, clamp_cap=0.35)
    assert len(runs) == 2, f"Expected 2 runs, got {len(runs)}"
    assert runs[0]["mode"] == "flowdps" and runs[0]["guided_steps"] == 2
    assert runs[0]["clamp_sat_frac"] == 1.0, runs[0]
    assert runs[0]["steps"][0]["L_ch"] is None
    assert runs[1]["mode"] == "flowchef" and runs[1]["clamp_sat_frac"] == 0.0

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        tgt = _write_wav(root / "t.wav", _synth_fullband(2.0))
        data = audio_audit_sheet.extract_audit_data(
            [("arm1", tgt)],
            target_ref=tgt,
            target_b_ref=tgt,
            step_traces=runs,
            title="Trace Render Test",
        )
        jpath = root / "audit_data.json"
        jpath.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
        reloaded = json.loads(jpath.read_text(encoding="utf-8"))
        png_tr = root / "trace.png"
        audio_audit_sheet.render_audit_sheet(reloaded, png_tr)
        with Image.open(png_tr) as im:
            assert im.size[0] >= 1800 and im.size[1] >= 1200, im.size
            assert np.std(np.asarray(im)) > 15.0, "Blank trace PNG"
    print(f"PASS flowchef_parser_and_trace_render: runs={len(runs)}, sat0={runs[0]['clamp_sat_frac']}, sat1={runs[1]['clamp_sat_frac']}")


def main() -> int:
    test_parity_and_anomalies()
    test_flowchef_parser_and_trace_render()
    print("ALL AUDIO_AUDIT_SHEET CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

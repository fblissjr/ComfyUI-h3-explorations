#!/usr/bin/env python3
"""Offline unit tests for M1 (`probe_dinov3_copy_freeze.py`) and M2 (`probe_yin_f0_drift.py`)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import wave

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _lib import case, finish  # noqa: E402
import probe_dinov3_copy_freeze as m1  # noqa: E402
import probe_yin_f0_drift as m2  # noqa: E402


def _harmonic_wave(freq_hz: float, duration_s: float = 1.0, sr: int = 24000, amp: float = 0.25) -> torch.Tensor:
    t = torch.arange(int(round(duration_s * sr)), dtype=torch.float32) / float(sr)
    sig = (
        0.65 * torch.sin(2.0 * math.pi * freq_hz * t)
        + 0.25 * torch.sin(2.0 * math.pi * 2.0 * freq_hz * t)
        + 0.10 * torch.sin(2.0 * math.pi * 3.0 * freq_hz * t)
    )
    return sig * amp


def check_m2_yin_sine_and_harmonic_shift() -> str:
    sr = 24000
    for target_hz in (110.0, 220.0, 330.0):
        t = torch.arange(sr, dtype=torch.float32) / float(sr)
        sine = 0.25 * torch.sin(2.0 * math.pi * target_hz * t)
        f0, _, _ = m2.yin_f0(sine, sr=sr)
        finite = f0[torch.isfinite(f0)]
        assert finite.numel() > 20, f"too few voiced frames for {target_hz} Hz"
        med = float(torch.median(finite).item())
        err_st = abs(12.0 * math.log2(med / target_hz))
        assert err_st < 0.15, (target_hz, med, err_st)

    # +3.0 semitone shift on harmonic wave (150 Hz -> 178.38 Hz)
    base = _harmonic_wave(150.0, duration_s=1.0, sr=sr)
    shift3 = _harmonic_wave(150.0 * (2.0 ** (3.0 / 12.0)), duration_s=1.0, sr=sr)
    b_f0, _, _ = m2.yin_f0(base, sr=sr)
    s_f0, _, _ = m2.yin_f0(shift3, sr=sr)
    diff = m2.compare_f0_drift(b_f0, s_f0)
    assert diff["median_shift_semitones"] is not None
    assert abs(diff["median_shift_semitones"] - 3.0) < 0.15, diff
    assert abs(diff["paired_frame_shift_median_st"] - 3.0) < 0.15, diff
    assert any("shifted" in n for n in diff["triage_notes"]), diff
    return f"110/220/330 Hz sines + 150Hz +3.0st harmonic shift accurately recovered ({diff['median_shift_semitones']:+.3f} st)"


def check_m2_silence_gate_and_voice_spans() -> str:
    sr = 24000
    # 0.5s silence + 0.5s 140 Hz (frames 12..23) + 0.5s 280 Hz (frames 24..35) @ 24fps
    silence = torch.zeros(sr // 2, dtype=torch.float32)
    low = _harmonic_wave(140.0, duration_s=0.5, sr=sr)
    high = _harmonic_wave(280.0, duration_s=0.5, sr=sr)
    wav = torch.cat([silence, low, high])
    f0, _, _ = m2.yin_f0(wav, sr=sr)

    with tempfile.TemporaryDirectory() as td:
        vs_path = Path(td) / "voice_spans.json"
        vs_path.write_text(
            json.dumps({"fps": 24.0, "voiced_spans_inclusive": [[13, 22]]}),
            encoding="utf-8",
        )
        mask = m2.load_voice_span_mask(vs_path, f0.numel(), sr=sr)
        summary = m2.summarize_f0_series(f0, span_mask=mask)
    assert summary["voiced_hops"] >= 5 and summary["median_f0_hz"] is not None, summary
    assert abs(12.0 * math.log2(summary["median_f0_hz"] / 140.0)) < 0.2, summary

    # Pure quiet signal stays unvoiced under -45 dBFS gate
    quiet = _harmonic_wave(180.0, duration_s=0.5, sr=sr, amp=1e-4)
    qf0, _, _ = m2.yin_f0(quiet, sr=sr)
    assert int(torch.isfinite(qf0).sum().item()) == 0
    return "silence gate rejects -80 dBFS & voice_spans.json isolates [13..22] 140 Hz band"


def check_m1_score_clip_embeddings() -> str:
    torch.manual_seed(0)
    ref = torch.randn(1024)
    ref_pat = torch.randn(196, 1024)

    # Identical copy / frozen frames trigger both copy and freeze advisory notes
    frozen_cls = ref.unsqueeze(0).repeat(6, 1)
    frozen_pat = ref_pat.unsqueeze(0).repeat(6, 1, 1)
    frozen_res = m1.score_clip_embeddings(frozen_cls, frame_patches=frozen_pat, ref_vec=ref, ref_patches=ref_pat)
    assert abs(frozen_res["ref_cos_mean"] - 1.0) < 1e-4, frozen_res
    assert abs(frozen_res["ref_patch_cos_mean"] - 1.0) < 1e-4, frozen_res
    assert abs(frozen_res["temporal_self_cos_mean"] - 1.0) < 1e-4, frozen_res
    assert len(frozen_res["triage_notes"]) >= 2, frozen_res

    # Uncorrelated moving frames produce ~0.0 cosine and 0 triage notes
    moving_cls = torch.randn(6, 1024)
    moving_pat = torch.randn(6, 196, 1024)
    moving_res = m1.score_clip_embeddings(moving_cls, frame_patches=moving_pat, ref_vec=ref, ref_patches=ref_pat)
    assert moving_res["ref_cos_mean"] < 0.25 and moving_res["temporal_self_cos_mean"] < 0.25, moving_res
    assert moving_res["triage_notes"] == [], moving_res
    return "DINOv3 copy & freeze scoring flags identical traces and stays silent on normal motion"


def check_m1_m2_edge_guards() -> str:
    import torch
    import probe_yin_f0_drift as yin
    import probe_dinov3_copy_freeze as dinov3

    # 1. Hop-count mismatch between base and synth with explicit span_mask must not fail on shape mismatch.
    b = torch.zeros(100, dtype=torch.float32)
    s = torch.zeros(101, dtype=torch.float32)
    b[10:60] = 220.0
    s[10:60] = 220.0
    mask = torch.zeros(101, dtype=torch.bool)
    mask[10:60] = True
    cmp_res = yin.compare_f0_drift(b, s, span_mask=mask)
    assert isinstance(cmp_res, dict), f"unexpected compare_f0_drift output: {cmp_res!r}"

    # 2. frame_len - tau_max < 256 must raise ValueError cleanly before negative window sizing.
    try:
        yin.yin_f0(torch.zeros(4000, dtype=torch.float32), sr=32000, frame_len=200)
        raise AssertionError("expected ValueError for short frame_len")
    except ValueError:
        pass

    # 3. Empty video embedding sequence must return zero sampled_frames without IndexError.
    ref = torch.ones(1024, dtype=torch.float32)
    res = dinov3.score_clip_embeddings(torch.empty((0, 1024), dtype=torch.float32), ref_vec=ref)
    assert res["sampled_frames"] == 0, f"expected 0 sampled_frames: {res!r}"

    return "YIN hop-mismatch span_mask, short frame_len guard, and 0-frame DINOv3 guard pass"


def check_m2_refuses_polyphonic_mix() -> str:
    sr = 24000
    t = torch.arange(sr * 2, dtype=torch.float32) / float(sr)
    gen = torch.Generator(device="cpu").manual_seed(7)
    # Polyphonic chord + broadband percussive brush noise -> median_cmndf > 0.38
    poly = (
        0.22 * torch.sin(2.0 * math.pi * 138.59 * t)
        + 0.22 * torch.sin(2.0 * math.pi * 207.65 * t)
        + 0.18 * torch.sin(2.0 * math.pi * 349.23 * t)
        + 0.15 * torch.randn(t.shape, generator=gen, dtype=torch.float32)
    )
    solo = _harmonic_wave(205.0, duration_s=2.0, sr=sr, amp=0.30)

    f0_p, c_p, r_p = m2.yin_f0(poly, sr=sr)
    chk_p = m2.check_monophonic_periodicity(f0_p, c_p, r_p)
    assert chk_p["polyphonic_or_aperiodic"] is True, chk_p

    f0_s, c_s, r_s = m2.yin_f0(solo, sr=sr)
    chk_s = m2.check_monophonic_periodicity(f0_s, c_s, r_s)
    assert chk_s["polyphonic_or_aperiodic"] is False, chk_s

    def _write_wav(path: Path, wav: torch.Tensor) -> None:
        pcm = (wav.clamp(-0.999, 0.999).numpy() * 32767.0).round().astype(np.int16)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())

    with tempfile.TemporaryDirectory() as td:
        poly_wav = Path(td) / "poly.wav"
        solo_wav = Path(td) / "solo.wav"
        _write_wav(poly_wav, poly)
        _write_wav(solo_wav, solo)
        try:
            m2.main(["--clip", str(poly_wav)])
            raise AssertionError("expected SystemExit(2) on polyphonic WAV")
        except SystemExit as exc:
            assert exc.code == 2, f"expected exit code 2, got {exc.code!r}"
        assert m2.main(["--clip", str(solo_wav)]) == 0
        try:
            m2.main(["--baseline", str(poly_wav), "--steered", str(solo_wav)])
            raise AssertionError("expected SystemExit(2) on polyphonic baseline WAV")
        except SystemExit as exc:
            assert exc.code == 2, f"expected exit code 2 on baseline, got {exc.code!r}"
        out_json = Path(td) / "cmp.json"
        assert m2.main(["--baseline", str(solo_wav), "--steered", str(poly_wav), "--json", str(out_json)]) == 0
        cmp_doc = json.loads(out_json.read_text(encoding="utf-8"))
        notes = cmp_doc["results"][0]["triage_notes"]
        assert any("voiced fraction dropped" in n for n in notes), notes
    return (
        f"refuses polyphonic mix (exit 2, cmndf={chk_p['median_audible_cmndf']:.3f}) "
        f"while accepting solo 205 Hz voice (cmndf={chk_s['median_audible_cmndf']:.3f})"
    )


def main() -> int:
    case("m2_yin_sine_and_harmonic_shift", check_m2_yin_sine_and_harmonic_shift)
    case("m2_silence_gate_and_voice_spans", check_m2_silence_gate_and_voice_spans)
    case("m2_refuses_polyphonic_mix", check_m2_refuses_polyphonic_mix)
    case("m1_score_clip_embeddings", check_m1_score_clip_embeddings)
    case("m1_m2_edge_guards", check_m1_m2_edge_guards)
    return finish()


if __name__ == "__main__":
    raise SystemExit(main())

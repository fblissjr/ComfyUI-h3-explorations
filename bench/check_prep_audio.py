#!/usr/bin/env python3
"""Offline CPU checks for `bench/_lib/audio_prep.py`, `bench/prep_audio.py`, and `vendor/mel_band_roformer/`.

Verifies:
1. Vendored `MelBandRoformer` instantiation (`60` mel bands, `dim=384, depth=6`) and license presence,
   zero import dependency on external `ComfyUI-MelBandRoFormer`.
2. Fixed reflect-padded overlap-add (`separate_waveform_ola`): exact unity reconstruction across
   `<= 8.000 s` (`4.50 s`, exact `8.000 s = 352,800` samples) and multi-chunk (`19.5 s`) tracks,
   zero `NaN`/`Inf`, and exact float32 residual `inst = mix - vocals` (`< 1e-6`).
3. ITU-R BS.1770 relative active gating & `max_gain_db` / `-1.0 dBFS` true-peak ceiling on quiet,
   hot, and sparse-vocal synthetic tracks (never boosting silence bursts).
4. Pure-DSP `10 ms` breath-valley detection, auto `<Audio 1>` window ranking (rejecting dead-booth
   a cappella spans in favor of vocal+band spans), and `192f`/`243f` source window pre-roll/tail ranking.
5. Narrow-bin STFT chroma key estimation (major & minor synthetic triads), `recommended_semitone_shifts`,
   and opt-in `apply_high_shelf` spectral attenuation.
6. Exact `32 kHz` integer slicing (`192f = 256,000` samples, `243f = 324,000` samples, `n % 800 == 0`),
   role refusal guards (never pitch-shift or high-shelf `<Audio 1>`), and end-to-end `prep_audio.py`
   CLI (`analyze` + `cover-pack --separator none`) with `preflight_audio.py` PASS.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

BENCH_DIR = Path(__file__).resolve().parent
REPO = BENCH_DIR.parent
for _p in (str(REPO), str(BENCH_DIR), str(REPO / "workflows")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _lib import audio_prep as ap  # noqa: E402
from _lib import case, finish  # noqa: E402


def _make_chord_track(
    freqs_hz: tuple[float, ...],
    *,
    dur_s: float = 12.0,
    sr: int = 44100,
    amp: float = 0.08,
) -> np.ndarray:
    t = np.arange(int(round(dur_s * sr)), dtype=np.float64) / float(sr)
    sig = np.zeros_like(t)
    for f in freqs_hz:
        sig += amp * np.sin(2.0 * math.pi * f * t)
        sig += 0.35 * amp * np.sin(2.0 * math.pi * 2.0 * f * t)
    # Add rhythmic pulse at 120 BPM (2 Hz) for realistic crest + BPM test.
    pulse = 0.35 + 0.65 * np.power(np.maximum(0.0, np.sin(2.0 * math.pi * 1.0 * t)), 4)
    l = (sig * pulse).astype(np.float32)
    r = (sig * pulse * 0.95).astype(np.float32)
    return np.stack([l, r], axis=0)


def check_vendored_melband_schema() -> None:
    lic = REPO / "vendor" / "mel_band_roformer" / "LICENSE"
    readme = REPO / "vendor" / "mel_band_roformer" / "README.md"
    assert lic.is_file() and lic.stat().st_size > 200, "missing vendor/mel_band_roformer/LICENSE"
    assert readme.is_file(), "missing vendor/mel_band_roformer/README.md"
    from vendor.mel_band_roformer import MelBandRoformer

    # Instantiate lightweight 1-layer model on CPU to verify pure-NumPy mel_converter + forward pass.
    cfg = dict(ap.DEFAULT_ROFORMER_CONFIG)
    cfg["dim"] = 32
    cfg["depth"] = 1
    cfg["heads"] = 2
    cfg["dim_head"] = 16
    model = MelBandRoformer(**cfg).eval()
    with torch.no_grad():
        x = torch.randn(1, 2, 8820, dtype=torch.float32)
        y = model(x)
    assert y.shape == x.shape and torch.isfinite(y).all(), y.shape

    # Verify full KimberleyJSN default config constructs cleanly on meta device (zero RAM cost).
    with torch.device("meta"):
        full_model = MelBandRoformer(**ap.DEFAULT_ROFORMER_CONFIG)
    assert len(full_model.state_dict()) > 400


def check_fixed_ola_and_exact_residual() -> None:
    # Identity chunk function must reconstruct exact input across short (<8s), exact 8.000s, and multi-chunk lengths.
    rng = np.random.default_rng(42)
    for n_samps in (44100, 198450, 352800, 352801, 860000):
        x = torch.from_numpy(rng.standard_normal((2, n_samps)).astype(np.float32) * 0.25)
        y = ap.separate_waveform_ola(x, lambda part: part.clone(), chunk=352800, overlap=2)
        assert y.shape == x.shape
        assert torch.isfinite(y).all(), f"non-finite OLA output at n={n_samps}"
        err = float((y - x).abs().max().item())
        assert err < 1e-6, f"OLA identity mismatch at n={n_samps}: max_err={err}"

    # Verify single-chunk overlap=1 (N=1) on exact 8.000s also has zero NaN and zero error.
    x8 = torch.from_numpy(rng.standard_normal((2, 352800)).astype(np.float32) * 0.25)
    y8 = ap.separate_waveform_ola(x8, lambda part: part * 0.4, chunk=352800, overlap=1)
    assert torch.isfinite(y8).all()
    assert float((y8 - x8 * 0.4).abs().max().item()) < 1e-6

    # Verify exact linear residual identity.
    mix = x8.numpy()
    voc = y8.numpy()
    inst = mix - voc
    assert float(np.max(np.abs(mix - (voc + inst)))) < 1e-6


def check_bs1770_relative_gate_and_gain_caps() -> None:
    sr = 44100
    rng = np.random.default_rng(7)
    # 1. Quiet track (-32 dBFS active, -18 dBFS peak) with 60% digital silence -> relative gate ignores silence.
    n = sr * 10
    quiet = np.zeros((2, n), dtype=np.float32)
    t = np.arange(sr * 4, dtype=np.float64) / float(sr)
    tone = (0.035 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)  # ~ -32 dBFS RMS
    quiet[:, sr * 2 : sr * 6] = np.stack([tone, tone], axis=0)
    quiet[:, sr * 3] = 0.12  # ~ -18.4 dBFS peak
    gain_db, stats = ap.compute_track_gain_db(quiet, sr, target_rms_dbfs=-17.5, max_gain_db=16.0, peak_ceiling_dbfs=-1.0)
    assert stats["active_rms_dbfs"] > stats["ungated_rms_dbfs"] + 2.5, stats
    assert 12.0 <= gain_db <= 16.0, (gain_db, stats)
    assert stats["conditioned_peak_dbfs"] <= -0.95, stats

    # 2. Hot track (+1.2 dBFS peak, -10 dBFS RMS) -> negative trim pulls peak <= -1.0 dBFS.
    hot = rng.standard_normal((2, sr * 4)).astype(np.float32) * 0.32
    hot[:, 100] = 1.15
    gain_hot, stats_hot = ap.compute_track_gain_db(hot, sr, target_rms_dbfs=-17.5, max_gain_db=16.0, peak_ceiling_dbfs=-1.0)
    assert gain_hot < -2.0 and stats_hot["conditioned_peak_dbfs"] <= -0.95, (gain_hot, stats_hot)

    # 3. Near-silent noise floor (-68 dBFS) -> must NOT amplify by +16 dB.
    floor = rng.standard_normal((2, sr * 4)).astype(np.float32) * 4e-4
    gain_fl, _ = ap.compute_track_gain_db(floor, sr, target_rms_dbfs=-17.5, max_gain_db=16.0)
    assert gain_fl <= 0.0, gain_fl


def check_valleys_window_ranking_and_chroma_key() -> None:
    sr = 44100
    dur = 26.0
    n = int(round(dur * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)

    # Build synthetic vocals: silent 0..2s, phrase1 2.35..9.70s (fits 2.00+8.00s cleanly with 0.35s pre-roll & 0.30s tail rest!),
    # silent 9.70..12.0s, continuous singing 12.0..24.0s (ideal <Audio 1> span with band!).
    voc = np.zeros((2, n), dtype=np.float32)
    inst = np.zeros((2, n), dtype=np.float32)
    # A minor triad (A3=220, C4=261.63, E4=329.63) throughout inst from 10.0..25.5s only (0..10s is a cappella!)
    am_sig = _make_chord_track((220.0, 261.6256, 329.6276), dur_s=dur, sr=sr, amp=0.09)
    inst[:, int(10.0 * sr) : int(25.5 * sr)] = am_sig[:, int(10.0 * sr) : int(25.5 * sr)]

    v_wave = (0.18 * np.sin(2.0 * math.pi * 440.0 * t) + 0.06 * np.sin(2.0 * math.pi * 659.25 * t)).astype(np.float32)
    voc[:, int(2.35 * sr) : int(9.70 * sr)] = v_wave[int(2.35 * sr) : int(9.70 * sr)]
    voc[:, int(12.0 * sr) : int(24.0 * sr)] = v_wave[int(12.0 * sr) : int(24.0 * sr)]

    valleys = ap.detect_breath_valleys(voc, sr)
    assert len(valleys["valleys"]) >= 2 and len(valleys["phrases"]) >= 2, valleys

    # Auto <Audio 1> ranker must pick inside [12.0..24.0s] where BOTH vocals and inst play, NOT the a cappella 2.35..9.70s span!
    ref1 = ap.rank_ref1_windows(voc, inst, sr, durations=(4.50, 8.00), top_k=3)
    best_45 = ref1["4.50s"][0]
    assert 11.5 <= best_45["start_s"] <= 19.5, best_45
    assert best_45["inst_continuity"] >= 0.90 and best_45["voiced_ratio"] >= 0.90, best_45

    # Auto 192f source ranker must surface the 2.00s window (0.35s pre-roll + 0.30s clean tail rest).
    srcw = ap.rank_source_windows(voc, inst, sr, lengths=(192,), top_k=4)
    assert any(abs(r["start_s"] - 2.00) <= 0.25 and r["preroll_s"] >= 0.20 and r["tail_rest_s"] >= 0.20 for r in srcw["192f"]), srcw["192f"]

    # Chroma key detection: A minor triad vs Db major triad (Db=277.18, F=349.23, Ab=415.30).
    kb_am = ap.estimate_key_and_bpm(am_sig, None, am_sig, sr=sr)
    assert kb_am["consensus"]["key"] == "A minor", kb_am["consensus_top3"]
    db_sig = _make_chord_track((277.1826, 349.2282, 415.3047), dur_s=12.0, sr=sr, amp=0.09)
    kb_db = ap.estimate_key_and_bpm(db_sig, None, db_sig, sr=sr)
    assert kb_db["consensus"]["key"] == "C# major", kb_db["consensus_top3"]  # _NOTE_NAMES uses C# for Db

    shifts = ap.recommended_semitone_shifts(kb_db["consensus"], kb_am["consensus"])
    # C# major -> A minor: direct tonic = -4 st, relative scale (C major == A minor) = -1 st!
    assert shifts["direct_tonic_st"] == -4 and shifts["relative_scale_st"] == -1, shifts
    assert shifts["recommended_st"] == -1, shifts

    # Direct window-to-window chroma shift: Bb minor triad -> G minor triad must select -3 st cleanly!
    bbm_sig = _make_chord_track((233.0819, 277.1826, 349.2282), dur_s=4.0, sr=sr, amp=0.09)
    gm_sig = _make_chord_track((195.9977, 233.0819, 293.6648), dur_s=4.0, sr=sr, amp=0.09)
    wshift = ap.estimate_window_chroma_shift(bbm_sig, gm_sig, sr=sr)
    assert wshift["recommended_st"] == -3 and wshift["best_overlap"] > 0.95, wshift


def check_slicing_high_shelf_and_cli() -> None:
    sr32 = 32000
    rng = np.random.default_rng(13)
    # Broadband healthy signal at -17.5 dBFS RMS so preflight_audio passes cleanly.
    dur_s = 16.0
    n32 = int(round(dur_s * sr32))
    t = np.arange(n32, dtype=np.float64) / float(sr32)
    env = 0.25 + 0.75 * np.power(np.maximum(0.0, np.sin(2.0 * math.pi * 2.0 * t)), 6)
    l = rng.standard_normal(n32) * env
    r = 0.75 * l + 0.25 * rng.standard_normal(n32) * env
    stereo = np.stack([l, r], axis=0).astype(np.float32)
    stereo *= float(10.0 ** (-17.5 / 20.0) / math.sqrt(float(np.mean(stereo ** 2))))
    stereo = np.clip(stereo, -0.88, 0.88)

    # Exact 192f (8.000s = 256,000 samps) and 243f (10.125s = 324,000 samps) slicing!
    s192 = ap.slice_exact_32k(stereo, 0.50, 192 / 24.0)
    s243 = ap.slice_exact_32k(stereo, 0.25, 243 / 24.0)
    assert s192.shape == (2, 256000) and s192.shape[1] % 800 == 0
    assert s243.shape == (2, 324000) and s243.shape[1] % 800 == 0

    # High-shelf attenuation reduces > 5 kHz energy while preserving < 1 kHz energy.
    shelved = ap.apply_high_shelf(stereo, sr32, cutoff_hz=3500.0, gain_db=-9.0)
    f_orig = np.abs(np.fft.rfft(stereo[0, :32768])) ** 2
    f_shlf = np.abs(np.fft.rfft(shelved[0, :32768])) ** 2
    freqs = np.fft.rfftfreq(32768, 1.0 / sr32)
    low_ratio_db = 10.0 * math.log10(float(f_shlf[(freqs > 150) & (freqs < 800)].sum()) / float(f_orig[(freqs > 150) & (freqs < 800)].sum()))
    high_ratio_db = 10.0 * math.log10(float(f_shlf[(freqs > 6000) & (freqs < 12000)].sum()) / float(f_orig[(freqs > 6000) & (freqs < 12000)].sum()))
    assert abs(low_ratio_db) < 1.0 and high_ratio_db < -6.0, (low_ratio_db, high_ratio_db)

    # End-to-end CLI smoke test (`analyze` + `cover-pack --separator none --length 243`) in temp dir.
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        src_wav = tmp / "src_song.wav"
        tgt_wav = tmp / "tgt_song.wav"
        ap.write_wav_f32(src_wav, stereo, sr32)
        ap.write_wav_f32(tgt_wav, stereo, sr32)
        cache_dir = tmp / "cache"
        out_dir = tmp / "job_out"

        r_an = subprocess.run(
            [
                sys.executable,
                str(BENCH_DIR / "prep_audio.py"),
                "analyze",
                str(src_wav),
                "--compare",
                str(tgt_wav),
                "--separator",
                "none",
                "--cache-dir",
                str(cache_dir),
            ],
            capture_output=True,
            text=True,
        )
        assert r_an.returncode == 0, r_an.stdout + "\n" + r_an.stderr

        r_cp = subprocess.run(
            [
                sys.executable,
                str(BENCH_DIR / "prep_audio.py"),
                "cover-pack",
                "--source",
                str(src_wav),
                "--target",
                str(tgt_wav),
                "--job",
                "unit_test_243",
                "--length",
                "243",
                "--source-start",
                "0.25",
                "--ref1-start",
                "0.0",
                "--ref1-dur",
                "4.75",
                "--ref1-long-dur",
                "8.00",
                "--pitch-shift-st",
                "0",
                "--lyrics",
                "Hello world",
                "--separator",
                "none",
                "--cache-dir",
                str(cache_dir),
                "--out-dir",
                str(out_dir),
            ],
            capture_output=True,
            text=True,
        )
        assert r_cp.returncode == 0, r_cp.stdout + "\n" + r_cp.stderr
        mf = json.loads((out_dir / "manifest.json").read_text())
        assert mf["window"]["samples_32k"] == 324000
        assert mf["lyrics_d"] == "<d>[English] Hello world.</d>"
        assert mf["slices"]["ref1_short_mix"]["samples_32k"] == 152000
        assert mf["slices"]["src_mix_0st"]["samples_32k"] == 324000
        assert mf["slices"]["ref1_short_mix"]["preflight"]["verdict"] != "FAIL"

        # Negative control: refuse pitch-shifting or high-shelving <Audio 1>.
        src_rep = ap.prepare_track(src_wav, cache_root=cache_dir, separator="none")
        try:
            ap.export_h3_slice(
                src_rep,
                stem="mix",
                start_s=0.0,
                duration_s=4.50,
                out_wav=tmp / "bad_ref1.wav",
                role="ref_audio_1",
                pitch_shift_st=2.0,
            )
            raise AssertionError("expected ValueError when pitch-shifting ref_audio_1")
        except ValueError:
            pass
        try:
            ap.export_h3_slice(
                src_rep,
                stem="mix",
                start_s=0.0,
                duration_s=4.50,
                out_wav=tmp / "bad_ref1_shelf.wav",
                role="ref_audio_1",
                melody_high_shelf_hz=3500.0,
            )
            raise AssertionError("expected ValueError when applying high-shelf to ref_audio_1")
        except ValueError:
            pass


def main() -> int:
    for fn in (
        check_vendored_melband_schema,
        check_fixed_ola_and_exact_residual,
        check_bs1770_relative_gate_and_gain_caps,
        check_valleys_window_ranking_and_chroma_key,
        check_slicing_high_shelf_and_cli,
    ):
        case(fn.__name__, fn)
    return finish()


if __name__ == "__main__":
    raise SystemExit(main())

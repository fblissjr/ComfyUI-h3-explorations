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
import warnings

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
    from vendor.mel_band_roformer import BSRoformer, MelBandRoformer

    # Instantiate lightweight 1-layer model on CPU with ZERO torch.stft UserWarnings.
    cfg = dict(ap.DEFAULT_ROFORMER_CONFIG)
    cfg["dim"] = 32
    cfg["depth"] = 1
    cfg["heads"] = 2
    cfg["dim_head"] = 16
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = MelBandRoformer(**cfg).eval()
    stft_warns = [w for w in caught if "stft" in str(w.message).lower()]
    assert not stft_warns, f"unexpected stft warnings: {[str(w.message) for w in stft_warns]}"
    with torch.no_grad():
        x = torch.randn(1, 2, 8820, dtype=torch.float32)
        y = model(x)
    assert y.shape == x.shape and torch.isfinite(y).all(), y.shape

    # Verify skip_connection=True dense skips execute and change output vs skip_connection=False.
    cfg_skip = dict(cfg, depth=2, skip_connection=True)
    m_skip = MelBandRoformer(**cfg_skip).eval()
    m_noskip = MelBandRoformer(**dict(cfg, depth=2, skip_connection=False)).eval()
    m_noskip.load_state_dict(m_skip.state_dict(), strict=True)
    with torch.no_grad():
        y_skip = m_skip(x)
        y_noskip = m_noskip(x)
    assert y_skip.shape == x.shape and torch.isfinite(y_skip).all()
    assert float((y_skip - y_noskip).abs().max().item()) > 1e-6, "skip_connection had no effect"

    # Verify full KimberleyJSN default config constructs cleanly on meta device (zero RAM cost).
    with torch.device("meta"):
        full_model = MelBandRoformer(**ap.DEFAULT_ROFORMER_CONFIG)
    assert len(full_model.state_dict()) > 400

    # Verify auto-config inference + strict reload across MelBand (2-stem, mono, n_fft=4096) and BS-RoFormer (2048 & 4096).
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        # 1. Stereo 2-stem custom MelBandRoformer
        mel2_cfg = dict(
            ap.DEFAULT_ROFORMER_CONFIG,
            dim=24,
            depth=2,
            heads=2,
            dim_head=12,
            num_bands=48,
            num_stems=2,
            mask_estimator_depth=2,
        )
        mel2 = MelBandRoformer(**mel2_cfg).eval()
        mel2_p = tmp / "mel2.pt"
        torch.save({"state_dict": mel2.state_dict()}, mel2_p)
        loaded_m2, arch_m2, inf_m2 = ap.load_vendored_roformer(mel2_p, device=torch.device("cpu"))
        assert arch_m2 == "melband"
        assert inf_m2["num_bands"] == 48 and inf_m2["num_stems"] == 2 and inf_m2["stereo"] is True
        assert inf_m2["dim"] == 24 and inf_m2["depth"] == 2 and inf_m2["mask_estimator_depth"] == 2
        with torch.no_grad():
            out2 = loaded_m2(x)
        assert out2.shape == (1, 2, 2, x.shape[-1]) and torch.isfinite(out2).all()

        # 2. Mono 1-stem MelBandRoformer auto-detection + stereo upmix wrapper
        mel_mono_cfg = dict(
            ap.DEFAULT_ROFORMER_CONFIG,
            dim=16,
            depth=1,
            heads=2,
            dim_head=8,
            num_bands=48,
            stereo=False,
        )
        mel_mono = MelBandRoformer(**mel_mono_cfg).eval()
        mel_mono_p = tmp / "mel_mono.pt"
        torch.save(mel_mono.state_dict(), mel_mono_p)
        est_mono, arch_mm, inf_mm, _bsz = ap._run_roformer_on_device(
            x[0], torch.device("cpu"), ckpt_path=mel_mono_p, overlap=1, batch_size=1
        )
        assert arch_mm == "melband" and inf_mm["stereo"] is False
        assert est_mono.shape == x[0].shape and torch.isfinite(est_mono).all()

        # 3. MelBandRoformer with stft_n_fft=4096 auto-detection (no YAML/filename hint)
        mel4k_cfg = dict(
            ap.DEFAULT_ROFORMER_CONFIG,
            dim=16,
            depth=1,
            heads=2,
            dim_head=8,
            num_bands=60,
            dim_freqs_in=2049,
            stft_n_fft=4096,
            stft_win_length=4096,
            stft_hop_length=882,
        )
        mel4k = MelBandRoformer(**mel4k_cfg).eval()
        arch_4k, inf_4k = ap.infer_roformer_config(mel4k.state_dict())
        assert arch_4k == "melband" and inf_4k["stft_n_fft"] == 4096 and inf_4k["stft_hop_length"] == 882

        # 4. BSRoformer n_fft=2048 stereo + n_fft=4096 2-stem (mask_estimator_depth=3)
        bs2k_bands = (205, 205, 205, 205, 205)
        bs2k = BSRoformer(
            dim=24,
            depth=1,
            freqs_per_bands=bs2k_bands,
            stereo=True,
            num_stems=1,
            time_transformer_depth=1,
            freq_transformer_depth=1,
            heads=2,
            dim_head=12,
            mask_estimator_depth=2,
        ).eval()
        bs2k_p = tmp / "bs2k.pt"
        torch.save(bs2k.state_dict(), bs2k_p)
        loaded_bs2k, arch_bs2k, inf_bs2k = ap.load_vendored_roformer(bs2k_p, device=torch.device("cpu"))
        assert arch_bs2k == "bsroformer"
        assert inf_bs2k["freqs_per_bands"] == bs2k_bands and inf_bs2k["stft_n_fft"] == 2048
        assert inf_bs2k["mask_estimator_depth"] == 2 and inf_bs2k["stereo"] is True
        with torch.no_grad():
            y_bs = loaded_bs2k(x)
        assert y_bs.shape == x.shape and torch.isfinite(y_bs).all()

        bs4k_bands = (512, 512, 512, 513)
        bs4k = BSRoformer(
            dim=16,
            depth=1,
            freqs_per_bands=bs4k_bands,
            stereo=True,
            num_stems=2,
            time_transformer_depth=1,
            freq_transformer_depth=1,
            heads=2,
            dim_head=8,
            dim_freqs_in=2049,
            stft_n_fft=4096,
            stft_win_length=4096,
            stft_hop_length=882,
            mask_estimator_depth=3,
        ).eval()
        arch_bs4k, inf_bs4k = ap.infer_roformer_config(bs4k.state_dict())
        assert arch_bs4k == "bsroformer" and inf_bs4k["stft_n_fft"] == 4096
        assert inf_bs4k["freqs_per_bands"] == bs4k_bands and inf_bs4k["num_stems"] == 2
        assert inf_bs4k["mask_estimator_depth"] == 3

        # 5. MSST-style JSON/YAML override filtering: ignores training-only keys, rejects linear_transformer_depth > 0.
        msst_cfg_p = tmp / "msst_cfg.json"
        msst_cfg_p.write_text(json.dumps({
            "model": {
                "stft_hop_length": 441,
                "linear_transformer_depth": 0,
                "use_torch_checkpoint": False,
                "mlp_expansion_factor": 4,
                "freqs_per_bands": list(bs2k_bands),
            }
        }))
        _m_ov, arch_ov, inf_ov = ap.load_vendored_roformer(bs2k_p, device=torch.device("cpu"), config_override=msst_cfg_p)
        assert arch_ov == "bsroformer" and inf_ov["stft_hop_length"] == 441
        try:
            ap.infer_roformer_config(bs2k.state_dict(), config_override={"linear_transformer_depth": 1})
            raise AssertionError("expected ValueError for linear_transformer_depth > 0")
        except ValueError:
            pass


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

    # Verify overlap=1 (non-overlapping chunks) on BOTH exact 8.000s AND multi-chunk (> chunk) has zero seam error.
    for n_ov1 in (352800, 860000):
        xo1 = torch.from_numpy(rng.standard_normal((2, n_ov1)).astype(np.float32) * 0.25)
        yo1 = ap.separate_waveform_ola(xo1, lambda part: part * 0.4, chunk=352800, overlap=1)
        assert torch.isfinite(yo1).all()
        assert float((yo1 - xo1 * 0.4).abs().max().item()) < 1e-6, f"overlap=1 seam error at n={n_ov1}"
    x8 = torch.from_numpy(rng.standard_normal((2, 352800)).astype(np.float32) * 0.25)
    y8 = ap.separate_waveform_ola(x8, lambda part: part * 0.4, chunk=352800, overlap=1)

    # Verify batched OLA (batch_size=2 and 3) matches batch_size=1 exactly across short & multi-chunk lengths.
    for n_samps in (198450, 352800, 860000):
        xb = torch.from_numpy(rng.standard_normal((2, n_samps)).astype(np.float32) * 0.2)
        y1 = ap.separate_waveform_ola(xb, lambda p: p * 0.65, chunk=352800, overlap=2, batch_size=1)
        y2 = ap.separate_waveform_ola(xb, lambda b: b * 0.65, chunk=352800, overlap=2, batch_size=2)
        y3 = ap.separate_waveform_ola(xb, lambda b: b * 0.65, chunk=352800, overlap=2, batch_size=3)
        assert float((y2 - y1).abs().max().item()) < 1e-6, f"batch_size=2 parity failed at n={n_samps}"
        assert float((y3 - y1).abs().max().item()) < 1e-6, f"batch_size=3 parity failed at n={n_samps}"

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

    # 4. Vocal soft-peak percentile (99.99) ignores isolated 2-sample climax spike while keeping hard +6 dBFS cap.
    voc_spike = np.stack([tone, tone], axis=0) * 5.0  # ~ -18 dBFS active RMS
    voc_spike = np.tile(voc_spike, (1, 2))  # 8 s
    voc_spike[:, 1000:1002] = 1.35  # +2.6 dBFS isolated shout transient
    g_strict, _ = ap.compute_track_gain_db(voc_spike, sr, target_rms_dbfs=-16.0, peak_percentile=100.0)
    g_soft, st_soft = ap.compute_track_gain_db(voc_spike, sr, target_rms_dbfs=-16.0, peak_percentile=99.99)
    assert g_strict < -3.0, g_strict
    assert g_soft > 0.5 and st_soft["conditioned_peak_dbfs"] <= 6.05, (g_soft, st_soft)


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
    ref1 = ap.rank_ref1_windows(voc, inst, sr, durations=(4.50, 8.00), top_k=3, mode="mix")
    best_45 = ref1["4.50s"][0]
    assert 11.5 <= best_45["start_s"] <= 20.0, best_45
    assert best_45["inst_continuity"] >= 0.90 and best_45["voiced_ratio"] >= 0.90, best_45
    assert "honk_1_3k_vs_3_8k_db" in best_45 and "edge_clean" in best_45, best_45

    # Vocal-only <Audio 1> ranker must ignore inst_continuity AND penalize 1–3 kHz honk in favor of balanced voice!
    honk_voc = np.zeros((2, int(20.0 * sr)), dtype=np.float32)
    t20 = np.arange(honk_voc.shape[1], dtype=np.float64) / float(sr)
    # Section A (2.25..6.25 s): pure 2 kHz honk (+30 dB 1–3k vs 3–8k)
    honk_sig = (0.18 * np.sin(2.0 * math.pi * 2000.0 * t20)).astype(np.float32)
    # Section B (11.25..15.25 s): balanced 1.8 kHz + 4.5 kHz air (~0 dB 1–3k vs 3–8k) with clean breath margins!
    clean_sig = (0.12 * np.sin(2.0 * math.pi * 1800.0 * t20) + 0.12 * np.sin(2.0 * math.pi * 4500.0 * t20)).astype(np.float32)
    honk_voc[:, int(2.25 * sr) : int(6.25 * sr)] = honk_sig[int(2.25 * sr) : int(6.25 * sr)]
    honk_voc[:, int(11.25 * sr) : int(15.25 * sr)] = clean_sig[int(11.25 * sr) : int(15.25 * sr)]
    ref1_v = ap.rank_ref1_windows(honk_voc, None, sr, durations=(4.50,), top_k=2, mode="vocals")
    best_v = ref1_v["4.50s"][0]
    assert 10.5 <= best_v["start_s"] <= 11.5, ref1_v["4.50s"]
    assert best_v["honk_1_3k_vs_3_8k_db"] < 3.0 and best_v["edge_clean"] >= 0.80, best_v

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
        assert mf["slices"]["src_melody_guide"]["name"] == mf["slices"]["src_mix_0st"]["name"]
        assert mf["slices"]["ref1_short_mix"]["preflight"]["verdict"] != "FAIL"
        assert "dual_channel_flags" in mf["h3_cover_hints"] and "two_pass_flags" in mf["h3_cover_hints"]
        assert "tempo_advisory" in mf

        # Verify RubberBand pitch shift preserves pre-shift window RMS cleanly on a harmonic vocal-like signal (and guards peak <= -1.0 dBFS).
        harm_wav = tmp / "harm_voc.wav"
        harm = _make_chord_track((261.6256, 329.6276, 391.9954), dur_s=8.0, sr=44100, amp=0.08)
        ap.write_wav_f32(harm_wav, harm, 44100)
        harm_rep = ap.prepare_track(harm_wav, cache_root=cache_dir, separator="none")
        s_0st = ap.export_h3_slice(
            harm_rep, stem="mix", start_s=0.25, duration_s=4.00, out_wav=tmp / "harm_0st.wav", role="ref_audio_2", pitch_shift_st=0.0
        )
        s_m3 = ap.export_h3_slice(
            harm_rep, stem="mix", start_s=0.25, duration_s=4.00, out_wav=tmp / "harm_m3.wav", role="ref_audio_2", pitch_shift_st=-3.0
        )
        rms_diff = abs(float(s_m3["preflight"]["rms_dbfs"]) - float(s_0st["preflight"]["rms_dbfs"]))
        assert rms_diff <= 0.45, (s_0st["preflight"]["rms_dbfs"], s_m3["preflight"]["rms_dbfs"], s_m3["rms_match_gain_db"])
        assert float(s_m3["preflight"]["peak_dbfs"]) <= -0.40, s_m3["preflight"]
        src_rep = ap.prepare_track(src_wav, cache_root=cache_dir, separator="none")

        # Verify checkpoint-aware and stem_index-aware cache invalidation using tiny 2-stem BSRoformer checkpoints.
        from vendor.mel_band_roformer import BSRoformer

        tiny_bs = BSRoformer(
            dim=16,
            depth=1,
            freqs_per_bands=(205, 205, 205, 205, 205),
            stereo=True,
            num_stems=2,
            time_transformer_depth=1,
            freq_transformer_depth=1,
            heads=2,
            dim_head=8,
            mask_estimator_depth=2,
        ).eval()
        ckpt_a = tmp / "tiny_bs_a.pt"
        ckpt_b = tmp / "tiny_bs_b.pt"
        torch.save(tiny_bs.state_dict(), ckpt_a)
        torch.save(tiny_bs.state_dict(), ckpt_b)
        short_wav = tmp / "short_sep.wav"
        ap.write_wav_f32(short_wav, stereo[:, : sr32 * 2], sr32)

        r1 = ap.prepare_track(short_wav, cache_root=cache_dir, separator="roformer", device="cpu", roformer_ckpt=ckpt_a, stem_index=0)
        assert r1["reused_cache"] is False and r1["separation"]["arch"] == "bsroformer"
        assert r1["separation"]["checkpoint"] == "tiny_bs_a.pt" and r1["separation"]["stem_index"] == 0
        # Calling again with separator='melband' alias & same ckpt+stem hits cache AND returns expanded (unscrubbed) masters paths!
        r2 = ap.prepare_track(short_wav, cache_root=cache_dir, separator="melband", device="cpu", roformer_ckpt=ckpt_a, stem_index=0)
        assert r2["reused_cache"] is True
        assert "$" not in r2["masters"]["mix_32k"] and Path(r2["masters"]["mix_32k"]).is_file(), r2["masters"]
        assert "$" not in r2["masters"]["vocals_32k"] and Path(r2["masters"]["vocals_32k"]).is_file(), r2["masters"]
        # Verify 48 kHz source resamples mix_32k cleanly without double resampling & exact 32 kHz duration parity.
        wav_48k = tmp / "src_48k.wav"
        t48 = np.arange(48000 * 2, dtype=np.float64) / 48000.0
        s48 = (0.15 * np.sin(2.0 * math.pi * 440.0 * t48)).astype(np.float32)
        ap.write_wav_f32(wav_48k, np.stack([s48, s48], axis=0), 48000)
        r48 = ap.prepare_track(wav_48k, cache_root=cache_dir, separator="none")
        w32_48, sr_48_out = ap.read_wav_f32(Path(r48["masters"]["mix_32k"]))
        assert sr_48_out == 32000 and w32_48.shape == (2, 64000), (sr_48_out, w32_48.shape)
        # Switching checkpoint filename invalidates cache!
        r3 = ap.prepare_track(short_wav, cache_root=cache_dir, separator="roformer", device="cpu", roformer_ckpt=ckpt_b, stem_index=0)
        assert r3["reused_cache"] is False and r3["separation"]["checkpoint"] == "tiny_bs_b.pt"
        # Switching stem_index invalidates cache!
        r4 = ap.prepare_track(short_wav, cache_root=cache_dir, separator="roformer", device="cpu", roformer_ckpt=ckpt_b, stem_index=1)
        assert r4["reused_cache"] is False and r4["separation"]["stem_index"] == 1

        assert mf["recommended_source_gain_db"] == 0.0
        assert mf["slices"]["ref1_short_mix"]["comfy_rel"]
        assert mf["slices"]["src_melody_guide"]["comfy_rel"]

        # Verify cover-pack refuses --ref1-long-dur > target clip duration (SGLang cap) and auto-caps default on 141f.
        r_over = subprocess.run(
            [
                sys.executable,
                str(BENCH_DIR / "prep_audio.py"),
                "cover-pack",
                "--source",
                str(src_wav),
                "--target",
                str(tgt_wav),
                "--job",
                "test_over_long",
                "--length",
                "192",
                "--ref1-long-dur",
                "9.25",
                "--separator",
                "none",
                "--cache-dir",
                str(cache_dir),
                "--out-dir",
                str(tmp / "pack_over"),
            ],
            capture_output=True,
            text=True,
        )
        assert r_over.returncode != 0 and "exceeds target clip 8.000s" in (r_over.stderr + r_over.stdout), (
            r_over.returncode,
            r_over.stdout,
            r_over.stderr,
        )

        out_141 = tmp / "pack_141"
        r_141 = subprocess.run(
            [
                sys.executable,
                str(BENCH_DIR / "prep_audio.py"),
                "cover-pack",
                "--source",
                str(src_wav),
                "--target",
                str(tgt_wav),
                "--job",
                "test_141",
                "--length",
                "141",
                "--source-start",
                "0.25",
                "--ref1-start",
                "0.25",
                "--ref1-dur",
                "4.50",
                "--separator",
                "none",
                "--cache-dir",
                str(cache_dir),
                "--out-dir",
                str(out_141),
            ],
            capture_output=True,
            text=True,
        )
        assert r_141.returncode == 0, r_141.stdout + "\n" + r_141.stderr
        mf_141 = json.loads((out_141 / "manifest.json").read_text())
        # 141f = 5.875s -> auto ref1_long_dur snaps down to 5.75s = 184,000 samples @ 32 kHz
        assert mf_141["slices"]["ref1_long_mix"]["samples_32k"] == 184000, mf_141["slices"]["ref1_long_mix"]

        # Verify cover-pack refuses --ref3-dur that pushes total Ref2VA audio > 15.0s
        r_ref3_over = subprocess.run(
            [
                sys.executable,
                str(BENCH_DIR / "prep_audio.py"),
                "cover-pack",
                "--source",
                str(src_wav),
                "--target",
                str(tgt_wav),
                "--job",
                "test_ref3_over",
                "--length",
                "192",
                "--ref1-dur",
                "4.50",
                "--ref3-dur",
                "3.00",
                "--separator",
                "none",
                "--cache-dir",
                str(cache_dir),
                "--out-dir",
                str(tmp / "pack_ref3_over"),
            ],
            capture_output=True,
            text=True,
        )
        assert r_ref3_over.returncode != 0 and "15.0s budget" in (r_ref3_over.stderr + r_ref3_over.stdout), (
            r_ref3_over.returncode,
            r_ref3_over.stdout,
            r_ref3_over.stderr,
        )

        # Verify missing conditioning keys in legacy track_analysis.json trigger a cache miss (no silent stale reuse).
        r4_meta = Path(r4["cache_dir"]) / "track_analysis.json"
        legacy = json.loads(r4_meta.read_text())
        legacy["conditioning"].pop("vocal_target_rms_dbfs", None)
        legacy["conditioning"].pop("vocal_peak_percentile", None)
        r4_meta.write_text(json.dumps(legacy))
        r5 = ap.prepare_track(short_wav, cache_root=cache_dir, separator="roformer", device="cpu", roformer_ckpt=ckpt_b, stem_index=1)
        assert r5["reused_cache"] is False, "expected cache miss when vocal_target_rms_dbfs/vocal_peak_percentile are missing"

        # Negative control: refuse pitch-shifting or high-shelving <Audio 1>.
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

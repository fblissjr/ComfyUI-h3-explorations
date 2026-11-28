#!/usr/bin/env python3
"""Agent-native single-source-of-truth audio audit sheet generator.

Extracts one canonical raw-data JSON (`audit_data.json`) reusing `bench/cover_audio_audit.py`
as the single source of truth for all audio metrics, then renders a high-density 4-panel
diagnostic PNG (`audit_sheet.png`) strictly from that JSON (`--from-json` re-renders with
zero audio decoding).

Panels driven purely from `audit_data.json`:
  - Top KPI table strip: exact decimals per arm (RMS/Pk, L/R f/v, d<120, d1-3k, ch_lift,
    on_r0, t_mgn, hf_cliff) so agents never have to guess decimals off axis ticks.
  - Panel 1 (Top-Left): Log-freq spectral EQ delta vs. Target B ref (or absolute PSD),
    highlighting <120 Hz bass scoop, 300 Hz-3 kHz tin-can zone, and HF brickwall cliffs.
  - Panel 2 (Top-Right): Stereo L/R coherence vs. frequency (30 Hz-15.5 kHz).
  - Panel 3 (Bottom-Left): Time-aligned spectrogram + harmonic-sum pitch contour overlay
    (top) synced with 40 Hz per-frame chroma cosine & target onset peaks (bottom).
  - Panel 4 (Bottom-Right): `[FlowChef:*]` step-loss & clamp-saturation trajectories when
    traces are present, or a Melody-vs-Timbre Pareto scatter otherwise.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

try:
    from . import cover_audio_audit
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import cover_audio_audit

SR = cover_audio_audit.SR  # 32000
HOP = cover_audio_audit.HOP  # 800 (40 Hz)
N_FFT_SPEC = cover_audio_audit.N_FFT_SPEC  # 2048
N_FFT_PITCH = 8192
WIN_PITCH = 4096
PITCH_MIDI_LO = 36  # C2 (65.41 Hz)
PITCH_MIDI_HI = 76  # E5 (659.25 Hz)
PITCH_N_SEMI = PITCH_MIDI_HI - PITCH_MIDI_LO + 1  # 41
PITCH_BANK_N = PITCH_N_SEMI + 19  # +19 reaches 3rd harmonic (MIDI 95)

BANDS_HZ: dict[str, list[float]] = {
    "lt120": [20.0, 120.0],
    "120_300": [120.0, 300.0],
    "300_1k": [300.0, 1000.0],
    "1k_3k": [1000.0, 3000.0],
    "3k_8k": [3000.0, 8000.0],
    "8k_16k": [8000.0, 16000.0],
}

FREQ_GRID_N = 64
SPEC_BINS_N = 48

_FLOWCHEF_RE = re.compile(
    r"\[FlowChef:(?P<mode>\w+)\]\s+"
    r"step\s+(?P<step>\d+)/(?P<total>\d+)\s+"
    r"sig_a=(?P<sig_a>[0-9.eE+-]+)\s+"
    r"phi=(?P<phi>[0-9.eE+-]+)\s+"
    r"L_ch=(?P<L_ch>[0-9.eE+-]+|nan)\s+"
    r"L_mel=(?P<L_mel>[0-9.eE+-]+|nan)\s+"
    r"L_on=(?P<L_on>[0-9.eE+-]+|nan)\s+"
    r"L_env=(?P<L_env>[0-9.eE+-]+|nan)\s+"
    r"shift=(?P<shift>[0-9.eE+-]+)\s+"
    r"grad=(?P<grad_ms>[0-9.eE+-]+)ms"
)


def _clean_float(val: float | None, ndigits: int = 4) -> float | None:
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return round(f, ndigits)


def _clean_list(arr: np.ndarray | list[Any], ndigits: int = 3) -> list[float | None]:
    out: list[float | None] = []
    for v in arr:
        if v is None:
            out.append(None)
        else:
            f = float(v)
            out.append(round(f, ndigits) if math.isfinite(f) else None)
    return out


def _log_bin_edges(centers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    log_c = np.log(centers)
    half = np.empty_like(log_c)
    half[1:-1] = 0.5 * (log_c[2:] - log_c[:-2]) * 0.5
    half[0] = 0.5 * (log_c[1] - log_c[0])
    half[-1] = 0.5 * (log_c[-1] - log_c[-2])
    return np.exp(log_c - half), np.exp(log_c + half)


def _pool_psd_log(power_tf: np.ndarray, freqs: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Pool STFT power [T, F] into mean-over-time log-frequency dB share on `centers`."""
    p_mean = np.mean(power_tf, axis=0)
    tot = float(np.sum(p_mean)) + 1e-18
    lo_e, hi_e = _log_bin_edges(centers)
    out = np.empty(len(centers), dtype=np.float64)
    for i, (f_lo, f_hi) in enumerate(zip(lo_e, hi_e)):
        m = (freqs >= f_lo) & (freqs <= f_hi)
        if not np.any(m):
            j = int(np.argmin(np.abs(freqs - centers[i])))
            val = float(p_mean[j])
        else:
            val = float(np.mean(p_mean[m]))
        out[i] = 10.0 * math.log10(max(val, 1e-18) / tot)
    return out


def _pool_lr_coh_log(sl: np.ndarray, sr: np.ndarray, freqs: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Compute stereo L/R coherence per log-frequency band on `centers`."""
    lo_e, hi_e = _log_bin_edges(centers)
    out = np.empty(len(centers), dtype=np.float64)
    for i, (f_lo, f_hi) in enumerate(zip(lo_e, hi_e)):
        m = (freqs >= f_lo) & (freqs <= f_hi)
        if not np.any(m):
            j = int(np.argmin(np.abs(freqs - centers[i])))
            lb, rb = sl[:, j : j + 1], sr[:, j : j + 1]
        else:
            lb, rb = sl[:, m], sr[:, m]
        num = float(np.sum(np.real(lb * np.conj(rb))))
        den = math.sqrt((float(np.sum(np.abs(lb) ** 2)) + 1e-18) * (float(np.sum(np.abs(rb) ** 2)) + 1e-18))
        out[i] = max(-1.0, min(1.0, num / max(den, 1e-18)))
    return out


def _compact_log_spectrogram(power_tf: np.ndarray, freqs: np.ndarray, spec_centers: np.ndarray) -> list[list[int]]:
    """Pool STFT power [T, F] into [n_bins, T] integer dB values in [-75, 0] relative to clip peak."""
    lo_e, hi_e = _log_bin_edges(spec_centers)
    n_t = power_tf.shape[0]
    grid = np.empty((len(spec_centers), n_t), dtype=np.float64)
    for i, (f_lo, f_hi) in enumerate(zip(lo_e, hi_e)):
        m = (freqs >= f_lo) & (freqs <= f_hi)
        if not np.any(m):
            j = int(np.argmin(np.abs(freqs - spec_centers[i])))
            grid[i] = power_tf[:, j]
        else:
            grid[i] = np.mean(power_tf[:, m], axis=-1)
    peak = float(np.max(grid)) + 1e-18
    db = 10.0 * np.log10(np.maximum(grid, 1e-18) / peak)
    db_q = np.clip(np.rint(db), -75, 0).astype(int)
    return db_q.tolist()


def _extract_harmonic_pitch_midi(mid_32k: np.ndarray) -> list[float | None]:
    """Extract 40 Hz dominant harmonic-sum pitch MIDI (C2..E5) using 8192-pt zero-padded STFT."""
    x = mid_32k.astype(np.float64)
    if len(x) < WIN_PITCH:
        x = np.pad(x, (0, WIN_PITCH - len(x)))
    n_frames = 1 + (len(x) - WIN_PITCH) // HOP
    win = np.hanning(WIN_PITCH)
    frames = np.lib.stride_tricks.as_strided(
        x, shape=(n_frames, WIN_PITCH), strides=(x.strides[0] * HOP, x.strides[0])
    ).copy()
    spec = np.fft.rfft(frames * win[None, :], n=N_FFT_PITCH, axis=-1)
    power = np.abs(spec) ** 2
    freqs = np.fft.rfftfreq(N_FFT_PITCH, d=1.0 / SR)

    f_lo = 440.0 * (2.0 ** ((PITCH_MIDI_LO - 0.5 - 69.0) / 12.0))
    f_hi = 440.0 * (2.0 ** ((PITCH_MIDI_LO + PITCH_BANK_N - 0.5 - 69.0) / 12.0))
    valid = (freqs >= f_lo) & (freqs <= f_hi)
    idx = np.nonzero(valid)[0]
    midi = np.rint(12.0 * np.log2(freqs[idx] / 440.0) + 69.0).astype(int)
    in_band = (midi >= PITCH_MIDI_LO) & (midi < PITCH_MIDI_LO + PITCH_BANK_N)
    idx, midi = idx[in_band], midi[in_band]

    proj = np.zeros((len(freqs), PITCH_BANK_N), dtype=np.float64)
    uniq_m, counts = np.unique(midi, return_counts=True)
    cmap = {int(m): float(c) for m, c in zip(uniq_m, counts)}
    for bi, m in zip(idx.tolist(), midi.tolist()):
        proj[bi, m - PITCH_MIDI_LO] += 1.0 / cmap[m]

    e_semi = power @ proj  # [T, PITCH_BANK_N]
    sal = (
        e_semi[:, :PITCH_N_SEMI]
        + 0.5 * e_semi[:, 12 : 12 + PITCH_N_SEMI]
        + 0.25 * e_semi[:, 19 : 19 + PITCH_N_SEMI]
    )
    active = cover_audio_audit._active_mask_from_mid(x, HOP, WIN_PITCH)[:n_frames]
    out: list[float | None] = []
    for t in range(n_frames):
        row = sal[t]
        s_tot = float(np.sum(row))
        if (t < len(active) and not active[t]) or s_tot <= 1e-12:
            out.append(None)
            continue
        best = int(np.argmax(row))
        conc = float(row[best]) / s_tot
        if conc < 0.14:
            out.append(None)
        else:
            out.append(float(PITCH_MIDI_LO + best))
    return out


def _detect_hf_cliff_hz(psd_db: np.ndarray, freq_grid_hz: np.ndarray, drop_db: float = 35.0) -> float:
    """Return highest frequency (Hz) within `drop_db` of the track's peak PSD."""
    if len(psd_db) == 0:
        return 0.0
    # Ignore sub-60 Hz rumble when computing reference peak
    ref_mask = freq_grid_hz >= 80.0
    ref_peak = float(np.max(psd_db[ref_mask])) if np.any(ref_mask) else float(np.max(psd_db))
    above = np.nonzero(psd_db >= ref_peak - float(drop_db))[0]
    if len(above) == 0:
        return round(float(freq_grid_hz[0]), 1)
    return round(float(freq_grid_hz[int(above[-1])]), 1)


def _find_onset_peaks_s(onset_env: np.ndarray, min_sep_s: float = 0.20, max_peaks: int = 24) -> list[float]:
    if len(onset_env) < 3:
        return []
    min_sep = max(1, int(round(min_sep_s * (SR / HOP))))
    cands = [
        (float(onset_env[i]), i)
        for i in range(1, len(onset_env) - 1)
        if onset_env[i] > 0.6 and onset_env[i] >= onset_env[i - 1] and onset_env[i] >= onset_env[i + 1]
    ]
    cands.sort(reverse=True)
    picked: list[int] = []
    for _, idx in cands:
        if all(abs(idx - p) >= min_sep for p in picked):
            picked.append(idx)
            if len(picked) >= max_peaks:
                break
    picked.sort()
    return [round(p * HOP / float(SR), 3) for p in picked]


def parse_flowchef_log(
    text: str,
    *,
    labels: list[str] | None = None,
    clamp_cap: float = 0.35,
) -> list[dict[str, Any]]:
    """Parse `[FlowChef:<mode>]` journal/log lines into per-run structured traces."""
    runs: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    prev_step = -1
    for line in text.splitlines():
        m = _FLOWCHEF_RE.search(line)
        if not m:
            continue
        step = int(m.group("step"))
        total = int(m.group("total"))
        if cur and (step == 0 or step <= prev_step):
            runs.append(cur)
            cur = []
        rec = {
            "mode": m.group("mode"),
            "step": step,
            "total": total,
            "sig_a": _clean_float(float(m.group("sig_a")), 4),
            "phi": _clean_float(float(m.group("phi")), 3),
            "L_ch": _clean_float(float(m.group("L_ch")), 4),
            "L_mel": _clean_float(float(m.group("L_mel")), 4),
            "L_on": _clean_float(float(m.group("L_on")), 4),
            "L_env": _clean_float(float(m.group("L_env")), 4),
            "shift": _clean_float(float(m.group("shift")), 4),
            "grad_ms": _clean_float(float(m.group("grad_ms")), 1),
        }
        cur.append(rec)
        prev_step = step
    if cur:
        runs.append(cur)

    out: list[dict[str, Any]] = []
    for i, steps in enumerate(runs):
        mode = steps[0]["mode"]
        guided = [s for s in steps if (s["phi"] or 0.0) > 0.0 and (s["sig_a"] or 0.0) > 1e-6]
        ratios = [float(s["shift"] or 0.0) / max(float(s["sig_a"] or 1e-6), 1e-6) for s in guided]
        sat = [r for r in ratios if r >= float(clamp_cap) - 0.006]
        lbl = labels[i] if (labels and i < len(labels)) else f"run_{i}_{mode}"
        out.append(
            {
                "label": lbl,
                "mode": mode,
                "n_steps": len(steps),
                "total_steps": steps[0]["total"],
                "guided_steps": len(guided),
                "max_shift_over_sig": _clean_float(max(ratios) if ratios else 0.0, 4),
                "clamp_sat_frac": _clean_float(len(sat) / len(guided) if guided else 0.0, 3),
                "steps": steps,
            }
        )
    return out


def _read_journal_since(since: str) -> str:
    try:
        proc = subprocess.run(
            ["journalctl", "-u", "comfyui.service", "--since", since, "--no-pager"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return proc.stdout if proc.returncode == 0 else ""
    except Exception:
        return ""


def _analyze_track(
    label: str,
    path: Path,
    *,
    freq_grid_hz: np.ndarray,
    spec_freqs_hz: np.ndarray,
    target_ref: Path | None = None,
    target_b_ref: Path | None = None,
    vocal_path: Path | None = None,
    max_samples: int | None = None,
    include_spec: bool = True,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    stereo = cover_audio_audit.load_audio_32k(path)
    if max_samples is not None and stereo.shape[1] > max_samples:
        stereo = stereo[:, :max_samples]
    mid = 0.5 * (stereo[0].astype(np.float64) + stereo[1].astype(np.float64))

    rms = math.sqrt(float(np.mean(stereo.astype(np.float64) ** 2)) + 1e-12)
    rms_db = 20.0 * math.log10(max(rms, 1e-12))
    peak_abs = float(np.max(np.abs(stereo))) if stereo.size else 0.0
    peak_dbfs = 20.0 * math.log10(max(peak_abs, 1e-12))

    lead_n = min(stereo.shape[1], int(round(0.40 * SR)))
    lead_rms = math.sqrt(float(np.mean(stereo[:, :lead_n].astype(np.float64) ** 2)) + 1e-12) if lead_n > 0 else 1e-12
    lead_in_ratio_db = 20.0 * math.log10(max(lead_rms, 1e-12) / max(rms, 1e-12))

    sl = cover_audio_audit._stft_complex(stereo[0].astype(np.float64), N_FFT_SPEC, HOP)
    sr = cover_audio_audit._stft_complex(stereo[1].astype(np.float64), N_FFT_SPEC, HOP)
    smid = 0.5 * (sl + sr)
    power_tf = np.abs(smid) ** 2
    freqs = np.fft.rfftfreq(N_FFT_SPEC, d=1.0 / SR)
    active = cover_audio_audit._active_mask_from_mid(mid, HOP, N_FFT_SPEC)[: len(power_tf)]
    use_tf = power_tf[active] if np.any(active) else power_tf

    p_mean = np.mean(use_tf, axis=0)
    tot = float(np.sum(p_mean)) + 1e-18
    band_db: dict[str, float] = {}
    for bname, (flo, fhi) in BANDS_HZ.items():
        m = (freqs >= flo) & (freqs < fhi)
        band_db[bname] = round(10.0 * math.log10(max(float(np.sum(p_mean[m])), 1e-18) / tot), 2)

    psd_db = _pool_psd_log(use_tf, freqs, freq_grid_hz)
    lr_coh = _pool_lr_coh_log(sl, sr, freqs, freq_grid_hz)
    hf_cliff_hz = _detect_hf_cliff_hz(psd_db, freq_grid_hz)
    onset_env = cover_audio_audit.extract_onset_env(mid)
    chroma, chroma_act = cover_audio_audit.extract_chromagram(mid)

    if vocal_path is not None and vocal_path.is_file():
        v_st = cover_audio_audit.load_audio_32k(vocal_path)
        if max_samples is not None and v_st.shape[1] > max_samples:
            v_st = v_st[:, :max_samples]
        v_mid = 0.5 * (v_st[0].astype(np.float64) + v_st[1].astype(np.float64))
        pitch_midi = _extract_harmonic_pitch_midi(v_mid)
        pitch_source = "vocal_stem"
    else:
        pitch_midi = _extract_harmonic_pitch_midi(mid)
        pitch_source = "mix"

    base_audit = cover_audio_audit.audit_audio(path, target_ref=target_ref, target_b_ref=target_b_ref)
    summary = dict(base_audit)
    summary.update(
        {
            "rms_db": round(rms_db, 2),
            "peak_abs": round(peak_abs, 4),
            "peak_dbfs": round(peak_dbfs, 2),
            "band_db": band_db,
            "hf_cliff_hz": hf_cliff_hz,
            "lead_in_ratio_db": round(lead_in_ratio_db, 2),
            "pitch_source": pitch_source,
        }
    )

    curves: dict[str, Any] = {
        "psd_db": _clean_list(psd_db, 2),
        "lr_coh_freq": _clean_list(lr_coh, 3),
        "onset_env": _clean_list(onset_env, 3),
        "pitch_midi": pitch_midi,
    }
    if include_spec:
        curves["spec_db"] = _compact_log_spectrogram(power_tf, freqs, spec_freqs_hz)

    rec = {
        "label": label,
        "file": str(path),
        "summary": summary,
        "curves": curves,
    }
    return rec, chroma, chroma_act


def extract_audit_data(
    arms: list[tuple[str, Path]],
    *,
    target_ref: Path | None = None,
    target_vocal_ref: Path | None = None,
    target_b_ref: Path | None = None,
    arm_vocals: dict[str, Path] | None = None,
    vocal_shift_semitones: int = 0,
    step_traces: list[dict[str, Any]] | None = None,
    clamp_cap: float = 0.35,
    sigma_stop: float = 0.18,
    title: str = "H3 Audio Audit Sheet",
) -> dict[str, Any]:
    """Build canonical JSON-serializable audit data dict for all tracks and traces."""
    freq_grid_hz = np.geomspace(30.0, 15500.0, FREQ_GRID_N)
    spec_freqs_hz = np.geomspace(40.0, 15500.0, SPEC_BINS_N)
    arm_vocals = arm_vocals or {}

    arm_recs: list[dict[str, Any]] = []
    arm_chromas: list[tuple[np.ndarray, np.ndarray]] = []
    max_arm_dur = 0.0
    for idx, (lbl, p) in enumerate(arms):
        rec, ch, ch_act = _analyze_track(
            lbl,
            p,
            freq_grid_hz=freq_grid_hz,
            spec_freqs_hz=spec_freqs_hz,
            target_ref=target_ref,
            target_b_ref=target_b_ref,
            vocal_path=arm_vocals.get(lbl),
            include_spec=(idx == len(arms) - 1 or len(arms) <= 2),
        )
        max_arm_dur = max(max_arm_dur, float(rec["summary"]["duration_s"]))
        arm_recs.append(rec)
        arm_chromas.append((ch, ch_act))

    max_samps = int(round(max_arm_dur * SR)) if max_arm_dur > 0 else None

    tgt_rec: dict[str, Any] | None = None
    tgt_chroma: tuple[np.ndarray, np.ndarray] | None = None
    tgt_onset_peaks_s: list[float] = []
    if target_ref is not None and target_ref.is_file():
        tgt_rec, tc, ta = _analyze_track(
            "target_ref",
            target_ref,
            freq_grid_hz=freq_grid_hz,
            spec_freqs_hz=spec_freqs_hz,
            max_samples=max_samps,
            include_spec=False,
        )
        tgt_chroma = (tc, ta)
        tgt_onset_peaks_s = _find_onset_peaks_s(np.asarray(tgt_rec["curves"]["onset_env"], dtype=np.float64))

    ref_b_rec: dict[str, Any] | None = None
    if target_b_ref is not None and target_b_ref.is_file():
        ref_b_rec, _, _ = _analyze_track(
            "target_b_ref",
            target_b_ref,
            freq_grid_hz=freq_grid_hz,
            spec_freqs_hz=spec_freqs_hz,
            include_spec=False,
        )

    tgt_voc_rec: dict[str, Any] | None = None
    if target_vocal_ref is not None and target_vocal_ref.is_file():
        tgt_voc_rec, _, _ = _analyze_track(
            "target_vocal_ref",
            target_vocal_ref,
            freq_grid_hz=freq_grid_hz,
            spec_freqs_hz=spec_freqs_hz,
            max_samples=max_samps,
            include_spec=False,
        )
        pm = tgt_voc_rec["curves"]["pitch_midi"]
        tgt_voc_rec["curves"]["pitch_midi_shifted"] = [
            (float(v) + float(vocal_shift_semitones)) if v is not None else None for v in pm
        ]

    # Cross-track deltas & per-frame chroma cosine
    for rec, (ch, ch_act) in zip(arm_recs, arm_chromas):
        if ref_b_rec is not None:
            rb_psd = np.asarray(ref_b_rec["curves"]["psd_db"], dtype=np.float64)
            a_psd = np.asarray(rec["curves"]["psd_db"], dtype=np.float64)
            rec["curves"]["psd_delta_vs_ref_b_db"] = _clean_list(a_psd - rb_psd, 2)
            rb_b = ref_b_rec["summary"]["band_db"]
            a_b = rec["summary"]["band_db"]
            rec["summary"]["band_delta_vs_ref_b_db"] = {
                k: round(float(a_b[k]) - float(rb_b[k]), 2) for k in BANDS_HZ
            }
        if tgt_chroma is not None:
            tc, ta = tgt_chroma
            n = min(len(ch), len(tc))
            dots = np.sum(ch[:n] * tc[:n], axis=-1)
            use = ch_act[:n] & ta[:n]
            rec["curves"]["frame_chroma_cos"] = [
                round(float(dots[i]), 4) if bool(use[i]) else None for i in range(n)
            ]

    n_time = max((len(r["curves"]["onset_env"]) for r in arm_recs), default=0)
    time_grid_s = [round(i * HOP / float(SR), 3) for i in range(n_time)]

    return {
        "meta": {
            "title": title,
            "sr": SR,
            "hop": HOP,
            "target_ref": str(target_ref) if target_ref else None,
            "target_vocal_ref": str(target_vocal_ref) if target_vocal_ref else None,
            "target_b_ref": str(target_b_ref) if target_b_ref else None,
            "vocal_shift_semitones": int(vocal_shift_semitones),
            "clamp_cap": float(clamp_cap),
            "sigma_stop": float(sigma_stop),
            "bands_hz": BANDS_HZ,
        },
        "freq_grid_hz": [round(float(x), 1) for x in freq_grid_hz],
        "spec_freqs_hz": [round(float(x), 1) for x in spec_freqs_hz],
        "time_grid_s": time_grid_s,
        "target_onset_peaks_s": tgt_onset_peaks_s,
        "target_ref": tgt_rec,
        "target_b_ref": ref_b_rec,
        "target_vocal_ref": tgt_voc_rec,
        "arms": arm_recs,
        "step_traces": step_traces or [],
    }


def _midi_to_hz(midi_vals: list[float | None]) -> np.ndarray:
    arr = np.full(len(midi_vals), np.nan, dtype=np.float64)
    for i, v in enumerate(midi_vals):
        if v is not None and math.isfinite(float(v)):
            arr[i] = 440.0 * (2.0 ** ((float(v) - 69.0) / 12.0))
    return arr


def _smooth_masked(vals: list[float | None], win: int = 5) -> np.ndarray:
    arr = np.array([np.nan if v is None else float(v) for v in vals], dtype=np.float64)
    if len(arr) == 0 or win <= 1:
        return arr
    out = np.full_like(arr, np.nan)
    half = win // 2
    for i in range(len(arr)):
        sl = arr[max(0, i - half) : min(len(arr), i + half + 1)]
        ok = sl[np.isfinite(sl)]
        if len(ok):
            out[i] = float(np.mean(ok))
    return out


def render_audit_sheet(data: dict[str, Any], out_png: Path) -> Path:
    """Render 4-panel agent-readable diagnostic PNG strictly from `audit_data.json` dict."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

    palette = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#7F7F7F"]
    meta = data.get("meta", {})
    arms = data.get("arms", [])
    ref_b = data.get("target_b_ref")
    tgt_ref = data.get("target_ref")
    tgt_voc = data.get("target_vocal_ref")
    traces = data.get("step_traces") or []

    freq_grid = np.asarray(data["freq_grid_hz"], dtype=np.float64)
    spec_freqs = np.asarray(data["spec_freqs_hz"], dtype=np.float64)
    time_grid = np.asarray(data["time_grid_s"], dtype=np.float64)

    fig = plt.figure(figsize=(16.5, 12.5), dpi=150, facecolor="#FFFFFF")
    gs = GridSpec(3, 2, figure=fig, height_ratios=[0.72, 1.85, 2.05], hspace=0.34, wspace=0.22)
    fig.subplots_adjust(left=0.055, right=0.955, top=0.94, bottom=0.055)
    fig.suptitle(meta.get("title", "H3 Audio Audit Sheet"), fontsize=14, fontweight="bold", y=0.98)

    # --- Top KPI Table Strip ---
    ax_tbl = fig.add_subplot(gs[0, :])
    ax_tbl.axis("off")

    cols = ["Arm", "RMS/Pk dB", "L/R f/v", "d<120", "d1-3k", "ch_lift", "on_r0", "t_mgn", "hf_cliff"]
    rows_txt: list[list[str]] = []
    cell_colors: list[list[str]] = []
    if ref_b is not None:
        s = ref_b["summary"]
        st = s["naturalness"]["stereo"]
        rows_txt.append(
            [
                "ref_b (target)",
                f"{s['rms_db']:.1f}/{s['peak_dbfs']:.1f}",
                f"{st['full']['lr_r']:.2f}/{st['vocal_300_3500']['lr_r']:.2f}",
                "0.0",
                "0.0",
                "-",
                "-",
                "-",
                f"{s['hf_cliff_hz']/1000:.1f}k",
            ]
        )
        cell_colors.append(["#F1F5F9"] * len(cols))

    for arm in arms:
        s = arm["summary"]
        st = s["naturalness"]["stereo"]
        bd = s.get("band_delta_vs_ref_b_db") or {}
        d_sub = bd.get("lt120")
        d_mid = bd.get("1k_3k")
        mr = s.get("melody_rhythm") or {}
        tm = s.get("timbre") or {}
        row = [
            arm["label"][:26],
            f"{s['rms_db']:.1f}/{s['peak_dbfs']:.1f}",
            f"{st['full']['lr_r']:.2f}/{st['vocal_300_3500']['lr_r']:.2f}",
            f"{d_sub:+.1f}" if d_sub is not None else "-",
            f"{d_mid:+.1f}" if d_mid is not None else "-",
            f"{mr['chroma_lift']:+.3f}" if "chroma_lift" in mr else "-",
            f"{mr['onset_r_0']:.3f}" if "onset_r_0" in mr else "-",
            f"{tm['timbre_margin']:+.3f}" if "timbre_margin" in tm else "-",
            f"{s['hf_cliff_hz']/1000:.1f}k",
        ]
        bg = ["#FFFFFF"] * len(cols)
        if d_sub is not None and d_sub <= -2.5:
            bg[3] = "#FEE2E2"
        if d_mid is not None and d_mid >= 2.0:
            bg[4] = "#FEE2E2"
        if s["hf_cliff_hz"] < 12500:
            bg[8] = "#FEF3C7"
        rows_txt.append(row)
        cell_colors.append(bg)

    if rows_txt:
        tbl = ax_tbl.table(
            cellText=rows_txt,
            colLabels=cols,
            cellColours=cell_colors,
            colColours=["#E2E8F0"] * len(cols),
            loc="center",
            cellLoc="center",
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(8.8)
        tbl.scale(1.0, 1.28)
        for (r_i, c_i), cell in tbl.get_celld().items():
            cell.set_edgecolor("#CBD5E1")
            if r_i == 0:
                cell.set_text_props(weight="bold", family="monospace")
            else:
                cell.set_text_props(family="monospace")

    # --- Panel 1: Spectral EQ Delta vs Target B Ref ---
    ax1 = fig.add_subplot(gs[1, 0])
    ax1.set_xscale("log")
    ax1.set_xlim(30, 15500)
    ax1.grid(True, which="both", color="#E2E8F0", linewidth=0.7)
    ax1.axvspan(30, 120, color="#DBEAFE", alpha=0.35, label="_nolegend_")
    ax1.axvspan(120, 300, color="#E0F2FE", alpha=0.25, label="_nolegend_")
    ax1.axvspan(300, 3000, color="#FFEDD5", alpha=0.45, label="_nolegend_")

    if ref_b is not None:
        ax1.axhline(0.0, color="#111827", linestyle="--", linewidth=1.4, label="ref_b (0 dB)")
        for i, arm in enumerate(arms):
            y = np.asarray(arm["curves"]["psd_delta_vs_ref_b_db"], dtype=np.float64)
            col = palette[i % len(palette)]
            ax1.plot(freq_grid, np.clip(y, -15, 15), color=col, linewidth=2.0, label=arm["label"][:22])
            cliff = arm["summary"]["hf_cliff_hz"]
            if cliff < 13000:
                ax1.axvline(cliff, color=col, linestyle=":", linewidth=1.2, alpha=0.8)
        ax1.set_ylim(-14, 15.8)
        ax1.set_ylabel("PSD Delta vs ref_b (dB)", fontsize=10, fontweight="bold")
        ax1.set_title("1. Spectral EQ Delta vs Target B (Tin-Can & Bass Check)", fontsize=11, fontweight="bold")
        pill = dict(facecolor="#FFFFFF", alpha=0.80, edgecolor="none", pad=1.8)
        ax1.text(55, 14.9, "<120\nBass", fontsize=8, ha="center", va="top", color="#1E3A8A", bbox=pill)
        ax1.text(
            950,
            14.9,
            "300 Hz - 3 kHz\nTIN-CAN ZONE",
            fontsize=8,
            ha="center",
            va="top",
            color="#9A3412",
            fontweight="bold",
            bbox=pill,
        )
    else:
        for i, arm in enumerate(arms):
            y = np.asarray(arm["curves"]["psd_db"], dtype=np.float64)
            ax1.plot(freq_grid, y, color=palette[i % len(palette)], linewidth=2.0, label=arm["label"][:22])
        ax1.set_ylabel("Normalized PSD (dB)", fontsize=10, fontweight="bold")
        ax1.set_title("1. Log-Frequency Spectral Balance", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Frequency (Hz)", fontsize=9.5)
    ax1.legend(loc="lower left", fontsize=8, framealpha=0.92, ncol=2)

    # --- Panel 2: Stereo L/R Coherence vs Frequency ---
    ax2 = fig.add_subplot(gs[1, 1])
    ax2.set_xscale("log")
    ax2.set_xlim(30, 15500)
    ax2.set_ylim(-0.1, 1.08)
    ax2.grid(True, which="both", color="#E2E8F0", linewidth=0.7)
    ax2.axvspan(800, 3500, color="#FEF3C7", alpha=0.45)
    ax2.text(1650, 1.01, "0.8-3.5 kHz Mid Phase Zone", fontsize=8, ha="center", color="#92400E", fontweight="bold")
    if ref_b is not None:
        rb_lr = np.asarray(ref_b["curves"]["lr_coh_freq"], dtype=np.float64)
        rb_st = ref_b["summary"]["naturalness"]["stereo"]
        ax2.plot(
            freq_grid,
            rb_lr,
            color="#111827",
            linestyle="--",
            linewidth=1.8,
            label=f"ref_b ({rb_st['full']['lr_r']:.2f}/{rb_st['vocal_300_3500']['lr_r']:.2f})",
        )
    for i, arm in enumerate(arms):
        y = np.asarray(arm["curves"]["lr_coh_freq"], dtype=np.float64)
        st = arm["summary"]["naturalness"]["stereo"]
        ax2.plot(
            freq_grid,
            y,
            color=palette[i % len(palette)],
            linewidth=2.0,
            label=f"{arm['label'][:18]} ({st['full']['lr_r']:.2f}/{st['vocal_300_3500']['lr_r']:.2f})",
        )
    ax2.set_ylabel("Stereo L/R Coherence", fontsize=10, fontweight="bold")
    ax2.set_xlabel("Frequency (Hz)", fontsize=9.5)
    ax2.set_title("2. Stereo L/R Phase Coherence by Frequency", fontsize=11, fontweight="bold")
    ax2.legend(loc="lower left", fontsize=7.8, framealpha=0.92)

    # --- Panel 3: Time-Aligned Spectrogram + Pitch Contour (3a) & Chroma/Onset Lock (3b) ---
    gs3 = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[2, 0], height_ratios=[1.35, 1.0], hspace=0.14)
    ax3a = fig.add_subplot(gs3[0])
    ax3b = fig.add_subplot(gs3[1], sharex=ax3a)

    spec_arm = None
    for arm in reversed(arms):
        if "spec_db" in arm["curves"]:
            spec_arm = arm
            break
    if spec_arm is not None:
        smat = np.asarray(spec_arm["curves"]["spec_db"], dtype=np.float64)
        t_s = np.arange(smat.shape[1]) * (HOP / float(SR))
        ax3a.pcolormesh(t_s, spec_freqs, smat, shading="nearest", cmap="magma", vmin=-65, vmax=0)
        ax3a.set_yscale("log")
        ax3a.set_ylim(60, 15500)
        spec_lbl = spec_arm["label"]
    else:
        ax3a.set_yscale("log")
        ax3a.set_ylim(60, 1200)
        spec_lbl = "none"

    if tgt_voc is not None and "pitch_midi_shifted" in tgt_voc["curves"]:
        thz = _midi_to_hz(tgt_voc["curves"]["pitch_midi_shifted"])
        tt = np.arange(len(thz)) * (HOP / float(SR))
        shift = meta.get("vocal_shift_semitones", 0)
        ax3a.plot(tt, thz, color="#00FFFF", linestyle="--", linewidth=2.0, label=f"tgt_voc ({shift:+d}st)")
    elif tgt_ref is not None:
        thz = _midi_to_hz(tgt_ref["curves"]["pitch_midi"])
        tt = np.arange(len(thz)) * (HOP / float(SR))
        ax3a.plot(tt, thz, color="#00FFFF", linestyle="--", linewidth=1.8, label="tgt_mix pitch")

    for i, arm in enumerate(arms[-2:] if len(arms) > 2 else arms):
        ahz = _midi_to_hz(arm["curves"]["pitch_midi"])
        at = np.arange(len(ahz)) * (HOP / float(SR))
        c_idx = arms.index(arm)
        ax3a.plot(at, ahz, color=palette[c_idx % len(palette)], linewidth=1.6, alpha=0.95, label=arm["label"][:18])

    if tgt_ref is not None and tgt_ref["summary"].get("lead_in_ratio_db", -99.0) > -3.5:
        ax3a.axvspan(0.0, 0.40, color="#FACC15", alpha=0.22)
        ax3a.text(
            0.22,
            0.94,
            "0-0.4s\npickup",
            transform=ax3a.get_xaxis_transform(),
            fontsize=7.3,
            color="#FEF08A",
            ha="left",
            va="top",
            fontweight="bold",
            bbox=dict(facecolor="#0F172A", alpha=0.65, edgecolor="none", pad=1.5),
        )

    ax3a.set_ylabel("Freq (Hz)", fontsize=9.5, fontweight="bold")
    ax3a.set_title(f"3. Time-Aligned Spectrogram ({spec_lbl[:20]}) + Pitch & Chroma Lock", fontsize=10.5, fontweight="bold")
    ax3a.tick_params(labelbottom=False)
    ax3a.legend(loc="upper right", fontsize=7.5, framealpha=0.82)

    ax3b.grid(True, color="#E2E8F0", linewidth=0.7)
    for pk_s in data.get("target_onset_peaks_s") or []:
        ax3b.axvline(pk_s, color="#94A3B8", linestyle=":", linewidth=0.8, alpha=0.6)
    has_ch = False
    for i, arm in enumerate(arms):
        fc = arm["curves"].get("frame_chroma_cos")
        if fc:
            has_ch = True
            sm = _smooth_masked(fc, win=5)
            tt = np.arange(len(sm)) * (HOP / float(SR))
            ax3b.plot(tt, sm, color=palette[i % len(palette)], linewidth=1.8, label=arm["label"][:18])
    ax3b.set_ylim(0.0, 1.05)
    ax3b.set_ylabel("Frame Chroma Cos", fontsize=9.5, fontweight="bold")
    ax3b.set_xlabel("Time (s)  [dotted verticals = target onset peaks]", fontsize=9.5)
    if has_ch:
        ax3b.legend(loc="lower right", fontsize=7.5, framealpha=0.9, ncol=2)
    if len(time_grid) > 1:
        ax3b.set_xlim(0.0, float(time_grid[-1]))

    # --- Panel 4: FlowChef Step Trajectories OR Melody-vs-Timbre Pareto ---
    ax4 = fig.add_subplot(gs[2, 1])
    if traces:
        guided_runs = [tr for tr in traces if tr.get("guided_steps", 0) > 0]
        show_runs = guided_runs[-2:] if guided_runs else traces[-1:]
        primary = show_runs[-1]
        steps = primary["steps"]
        sigs = np.array([float(s["sig_a"]) for s in steps], dtype=np.float64)
        ax4.grid(True, color="#E2E8F0", linewidth=0.7)
        sigma_stop = float(meta.get("sigma_stop", 0.18))
        ax4.axvspan(0.0, sigma_stop, color="#DCFCE7", alpha=0.55)
        ax4.text(sigma_stop * 0.5, 0.04, "Polish\ntail", fontsize=8, ha="center", color="#166534", fontweight="bold")

        for key, col, lbl in [
            ("L_ch", "#0072B2", "L_ch"),
            ("L_mel", "#D55E00", "L_mel"),
            ("L_on", "#009E73", "L_on"),
            ("L_env", "#CC79A7", "L_env"),
        ]:
            vals = np.array([np.nan if s[key] is None else float(s[key]) for s in steps], dtype=np.float64)
            ax4.plot(sigs, vals, color=col, linewidth=2.0, marker="o", markersize=3, label=f"{lbl} ({primary['label'][:14]})")

        if len(show_runs) == 2:
            prev = show_runs[0]
            psigs = np.array([float(s["sig_a"]) for s in prev["steps"]], dtype=np.float64)
            pmel = np.array([np.nan if s["L_mel"] is None else float(s["L_mel"]) for s in prev["steps"]], dtype=np.float64)
            ax4.plot(psigs, pmel, color="#D55E00", linestyle="--", linewidth=1.4, alpha=0.7, label=f"L_mel ({prev['label'][:14]})")

        ax4.set_xlim(1.02, -0.02)
        ax4.set_ylim(0.0, 1.05)
        ax4.set_xlabel("Audio Noise Sigma (sig_a: 1.0 -> 0.0)", fontsize=9.5)
        ax4.set_ylabel("Guidance Loss (lower = tighter lock)", fontsize=9.5, fontweight="bold")

        ax4_r = ax4.twinx()
        ratios = np.array(
            [
                (float(s["shift"] or 0.0) / max(float(s["sig_a"] or 1e-6), 1e-6)) if (s["phi"] or 0.0) > 0 else np.nan
                for s in steps
            ],
            dtype=np.float64,
        )
        cap = float(meta.get("clamp_cap", 0.35))
        ax4_r.plot(sigs, ratios, color="#111827", linestyle="-.", linewidth=1.6, label="shift/sig_a")
        ax4_r.axhline(cap, color="#DC2626", linestyle=":", linewidth=1.5, label=f"clamp={cap:.2f}")
        ax4_r.set_ylim(0.0, max(0.50, cap * 1.45))
        ax4_r.set_ylabel("shift / sig_a", fontsize=9, color="#111827")

        sat_pct = int(round(100.0 * float(primary.get("clamp_sat_frac") or 0.0)))
        ax4.set_title(
            f"4. FlowChef/FlowDPS Step Trajectory ({primary['mode']}, clamp_sat={sat_pct}%)",
            fontsize=10.5,
            fontweight="bold",
        )
        h1, l1 = ax4.get_legend_handles_labels()
        h2, l2 = ax4_r.get_legend_handles_labels()
        ax4.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.6, framealpha=0.92, ncol=2)
    else:
        ax4.grid(True, color="#E2E8F0", linewidth=0.7)
        ax4.axvline(0.0, color="#64748B", linestyle="--", linewidth=1.1)
        ax4.axhline(0.0, color="#64748B", linestyle="--", linewidth=1.1)
        pts: list[tuple[float, float, dict[str, Any], str]] = []
        for i, arm in enumerate(arms):
            mr = arm["summary"].get("melody_rhythm") or {}
            tm = arm["summary"].get("timbre") or {}
            x = float(mr.get("chroma_lift", 0.0))
            y = float(tm.get("timbre_margin", 0.0))
            pts.append((x, y, arm, palette[i % len(palette)]))
        xs = [p[0] for p in pts] or [0.0]
        ys = [p[1] for p in pts] or [0.0]
        x_lo, x_hi = min(xs), max(xs)
        y_lo, y_hi = min(ys), max(ys)
        x_span = max(x_hi - x_lo, 0.04)
        y_span = max(y_hi - y_lo, 0.02)
        ax4.set_xlim(x_lo - 0.18 * x_span, x_hi + 0.18 * x_span)
        ax4.set_ylim(y_lo - 0.22 * y_span, y_hi + 0.22 * y_span)
        x_mid = 0.5 * (x_lo + x_hi)
        y_mid = 0.5 * (y_lo + y_hi)
        placed_xy: list[tuple[float, float]] = []
        for x, y, arm, col in pts:
            bd = arm["summary"].get("band_delta_vs_ref_b_db") or {}
            d_mid = bd.get("1k_3k")
            ax4.scatter([x], [y], s=110, color=col, edgecolor="#111827", linewidth=1.0, zorder=4)
            tag = arm["label"][:18]
            if d_mid is not None:
                tag += f"\n(d1-3k={d_mid:+.1f}dB)"
            dx = -8 if x > x_mid else 8
            ha = "right" if dx < 0 else "left"
            dy = -16 if y > (y_lo + 0.90 * y_span) else 12
            # If close to an already-placed point, separate away from it vertically
            for px, py in placed_xy:
                if abs(x - px) < 0.22 * x_span and abs(y - py) < 0.22 * y_span:
                    dy = -18 if y <= py else 16
            placed_xy.append((x, y))
            ax4.annotate(
                tag,
                (x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.8,
                ha=ha,
                va="center",
                color="#111827",
                bbox=dict(facecolor="#FFFFFF", alpha=0.82, edgecolor="none", pad=1.0),
            )
        ax4.set_xlabel("Melody Lock: chroma_lift (higher = tighter melody)", fontsize=9.5, fontweight="bold")
        ax4.set_ylabel("Style Lock: timbre_margin (higher = closer to ref_b)", fontsize=9.5, fontweight="bold")
        ax4.set_title("4. Melody vs. Timbre Pareto (ideal = top-right, d1-3k near 0)", fontsize=10.5, fontweight="bold")

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return out_png


def _parse_kv_arms(items: list[str]) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    for raw in items:
        if "=" in raw:
            lbl, p = raw.split("=", 1)
            out.append((lbl.strip(), Path(p.strip())))
        else:
            p = Path(raw.strip())
            out.append((p.stem, p))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Single-source-of-truth audio audit JSON + 4-panel PNG generator.")
    ap.add_argument("--from-json", default=None, help="Re-render PNG strictly from an existing audit_data.json.")
    ap.add_argument("--arms", nargs="+", default=[], help="Audio files as LABEL=PATH or PATH.")
    ap.add_argument("--arm-vocals", nargs="*", default=[], help="Optional isolated vocal stems as LABEL=PATH.")
    ap.add_argument("--target-ref", default=None, help="Target A source song mix WAV/FLAC.")
    ap.add_argument("--target-vocal-ref", default=None, help="Optional Target A isolated vocal stem.")
    ap.add_argument("--vocal-shift", type=int, default=0, help="Semitone shift applied to target vocal pitch overlay.")
    ap.add_argument("--target-b-ref", default=None, help="Target B artist/style reference audio.")
    ap.add_argument("--trace-log", default=None, help="Path to text log containing [FlowChef:*] lines.")
    ap.add_argument("--trace-json", default=None, help="Path to pre-parsed step_traces JSON.")
    ap.add_argument("--journal-since", default=None, help="Read comfyui.service journalctl since this time (e.g. '30 min ago').")
    ap.add_argument("--clamp-cap", type=float, default=0.35, help="Expected max_rel_shift clamp ceiling for Panel 4.")
    ap.add_argument("--sigma-stop", type=float, default=0.18, help="Expected sigma_stop polish-tail threshold for Panel 4.")
    ap.add_argument("--title", default="H3 Audio Audit Sheet", help="Sheet title.")
    ap.add_argument("--out-json", default=None, help="Output canonical raw audit_data.json path.")
    ap.add_argument("--out-png", required=True, help="Output audit_sheet.png path.")
    args = ap.parse_args(argv)

    if args.from_json:
        data = json.loads(Path(args.from_json).read_text(encoding="utf-8"))
        out_png = render_audit_sheet(data, Path(args.out_png))
        print(f"RENDERED {out_png} from {args.from_json}")
        return 0

    if not args.arms:
        raise SystemExit("Provide --arms or --from-json")

    arms = _parse_kv_arms(args.arms)
    arm_vocals = dict(_parse_kv_arms(args.arm_vocals)) if args.arm_vocals else {}

    step_traces: list[dict[str, Any]] = []
    if args.trace_json:
        step_traces = json.loads(Path(args.trace_json).read_text(encoding="utf-8"))
    elif args.trace_log:
        step_traces = parse_flowchef_log(
            Path(args.trace_log).read_text(encoding="utf-8", errors="replace"),
            clamp_cap=args.clamp_cap,
        )
    elif args.journal_since:
        jtxt = _read_journal_since(args.journal_since)
        if jtxt:
            step_traces = parse_flowchef_log(jtxt, clamp_cap=args.clamp_cap)

    data = extract_audit_data(
        arms,
        target_ref=Path(args.target_ref) if args.target_ref else None,
        target_vocal_ref=Path(args.target_vocal_ref) if args.target_vocal_ref else None,
        target_b_ref=Path(args.target_b_ref) if args.target_b_ref else None,
        arm_vocals=arm_vocals,
        vocal_shift_semitones=args.vocal_shift,
        step_traces=step_traces,
        clamp_cap=args.clamp_cap,
        sigma_stop=args.sigma_stop,
        title=args.title,
    )

    if args.out_json:
        out_j = Path(args.out_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"WROTE {out_j} ({out_j.stat().st_size} bytes)")

    out_png = render_audit_sheet(data, Path(args.out_png))
    print(f"RENDERED {out_png} ({out_png.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

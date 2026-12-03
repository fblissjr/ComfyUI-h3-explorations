"""Single source of truth for MiniMax H3 audio contracts, grids, and input-health thresholds.

Parallel to `h3_rules.py` (which stays dependency-free so `workflows/h3_config.py` can load
it standalone), this module owns the shared audio constants, empirical `Ref2VA` input health
bands, channel/timing/PCM diagnostics, and deterministic markdown generation for
`docs/core/h3_audio_rules.md`.

Verified upstream contracts:
- `comfy/ldm/minimax/audio_vae.py` (`MiniMaxH3AudioVAE`): `32,000 Hz`, `hop = 800`,
  `40 Hz` latent steps, `32` latent channels, deterministic posterior `mean_proj`,
  dual-mono encoding/decoding (`[B, 2, L] -> [B*2, 1, L]` independent L/R DAC + BigVGAN).
- `comfy/ldm/minimax/model.py` (`MiniMaxH3Model`): channel-major `[2*T, 32]` audio packing
  with 3D RoPE `h = 0`, Left on `w = w_low`, Right on `w = w_high`.
- `comfy/sd.py` & `comfy_extras/nodes_minimax_h3.py`: `temporal_shape` rounds
  `round(frames / 24 * 40)`, making `39 + 51m` (`on_both_clocks`) exact on both clocks.
- `coderef/MiniMax-H3/README.md` & SGLang (`stages/audio_encoding.py`): Ref2VA supports
  `<= 3` `<Audio N>` clips (`REF2VA_MAX_AUDIO_CLIPS`), `2–15 s` each (`REF2VA_MIN_CLIP_SECONDS`),
  `<= 15.0 s` total (`REF2VA_MAX_AUDIO_SECONDS`), and `reference_conditioning.py::_prepare_audio`
  caps every standalone `<Audio N>` to `frame_count / 24` (`8.000 s` at `192f`) for SGLang parity.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Literal, Sequence

try:
    from . import h3_rules as _rules
except ImportError:  # standalone / bench scripts with repo root on sys.path
    import h3_rules as _rules


# ---------------------------------------------------------------------------
# Canonical Audio & Dual-Clock Constants (Single Authority)
# ---------------------------------------------------------------------------

AUDIO_SAMPLE_RATE: int = 32000
AUDIO_HOP_LENGTH: int = 800
AUDIO_ENCODER_RATES: tuple[int, ...] = (2, 4, 4, 5, 5)
AUDIO_LATENT_FPS: int = _rules.AUDIO_LATENT_RATE  # 40 Hz
AUDIO_LATENT_STEP_SECONDS: float = 1.0 / AUDIO_LATENT_FPS  # 0.025 s (25 ms)
AUDIO_LATENT_CHANNELS: int = 32
AUDIO_CHANNELS: int = 2  # Dual-mono DAC/BigVGAN; DiT w_low/w_high channel-major [2*T, 32]

VIDEO_FPS: int = _rules.FPS  # 24 fps
FRAME_FACTOR: int = _rules.FRAME_FACTOR  # 17 (1 + 4 + 4 + 4 + 4 causal clip)
FRAME_REMAINDER: int = _rules.FRAME_REMAINDER  # 5
FRAME_STEP_PATTERN: tuple[int, ...] = (1, 4, 4, 4, 4)
FRAME_RESCALE_EXACT: Fraction = Fraction(AUDIO_LATENT_FPS, VIDEO_FPS)  # 5/3
FRAME_RESCALE: float = float(FRAME_RESCALE_EXACT)

DUAL_CLOCK_FRAMES: tuple[int, ...] = _rules.dual_clock_lengths()  # (39, 90, 141, 192, 243, 294, 345)
CHAIN_FRAMES: tuple[int, ...] = _rules.chain_lengths()  # (141, 192, 243, 294, 345)
FIVE_CLOCK_STEP_SECONDS: float = 0.250  # exact across 24fps(6), 40Hz(10), 32k(8000), 44.1k(11025), 48k(12000)
FIVE_CLOCK_RATES_HZ: tuple[int, ...] = (24, 40, 32000, 44100, 48000)
RESAMPLE_MARGIN_SECONDS: float = 0.05  # pre-resample margin so edge ringing trims cleanly after 32k resample
REF2VA_MAX_AUDIO_SECONDS: float = _rules.REFERENCE_MAX_DURATION  # 15.0 s total Ref2VA audio budget
REF2VA_MAX_AUDIO_CLIPS: int = 3  # <= 3 <Audio N> clips per coderef/MiniMax-H3/README.md
REF2VA_MIN_CLIP_SECONDS: float = 2.0  # 2-15 s per <Audio N> clip per coderef/MiniMax-H3/README.md

VIDEO_SHIFT: float = 12.0
AUDIO_SHIFT: float = 3.0
AUDIO_CARRY_SCALE: float = VIDEO_SHIFT / AUDIO_SHIFT  # 4.0
AUDIO_COND_TIMESTEP: float = 1.0

SOUND_CUE_FRAME_STEP: int = 3  # 3 frames @ 24 fps = 5 audio tokens = 125 ms
SOUND_CUE_FLOOR_DBFS: float = float(_rules.SOUND_CUES_DEFAULTS["floor_dbfs"])  # -28.0

DC_OFFSET_WARN: float = 0.01
PEAK_CLIP_CEILING: float = 0.999
DIGITAL_CLIP_THRESHOLD: float = 0.9999  # |x| >= 0.9999 counted as hard-clipped sample

CORE_DECODE_STD_CRUSH_THRESHOLD: float = 0.20  # Core VAEDecodeAudio divides by std*5 when std > 0.20

STFT_NFFT: int = 2048
STFT_HOP: int = AUDIO_HOP_LENGTH
PSD_BANDS_HZ: tuple[tuple[str, float, float], ...] = (
    ("lt_120hz", 20.0, 120.0),
    ("120_300hz", 120.0, 300.0),
    ("300_1khz", 300.0, 1000.0),
    ("1k_3khz", 1000.0, 3000.0),
    ("3k_8khz", 3000.0, 8000.0),
    ("8k_16khz", 8000.0, 16000.0),
)
FLATNESS_BAND_HZ: tuple[float, float] = (1000.0, 4000.0)


@dataclass(frozen=True)
class AudioContract:
    """Architectural constants enforced across H3 audio encoding, routing, freezing, and decoding."""

    sample_rate: int = AUDIO_SAMPLE_RATE
    hop_length: int = AUDIO_HOP_LENGTH
    latent_fps: int = AUDIO_LATENT_FPS
    video_fps: int = VIDEO_FPS
    channels: int = AUDIO_CHANNELS
    latent_channels: int = AUDIO_LATENT_CHANNELS
    five_clock_step_s: float = FIVE_CLOCK_STEP_SECONDS
    resample_margin_s: float = RESAMPLE_MARGIN_SECONDS
    ref2va_max_audio_s: float = REF2VA_MAX_AUDIO_SECONDS
    dc_offset_warn: float = DC_OFFSET_WARN
    peak_clip_ceiling: float = PEAK_CLIP_CEILING
    digital_clip_threshold: float = DIGITAL_CLIP_THRESHOLD


DEFAULT_CONTRACT = AudioContract()


@dataclass(frozen=True)
class AudioHealthBands:
    """Empirical Ref2VA input-health thresholds measured across clean vs tin-can/compressed renders."""

    target_rms_min_dbfs: float = -24.0
    target_rms_max_dbfs: float = -14.0
    nominal_rms_dbfs: float = -17.0
    hot_master_rms_dbfs: float = -13.5  # > -13.5 dBFS: commercial hot master -> AudioVAE clipping / squash
    silent_rms_dbfs: float = -45.0
    brickwall_crest_db: float = 13.0  # < 13.0 dB: heavily compressed/limited dynamics
    dark_air_3k_8k_db: float = -19.0  # < -19.0 dB: missing HF air -> DiT +1-3 kHz tin-can lift
    severe_dark_air_3k_8k_db: float = -21.0
    low_flatness_1k_4k: float = 0.24  # < 0.24: narrowband/boxy 1-4 kHz energy (lossy/synthetic timbre risk)
    dc_offset_warn: float = DC_OFFSET_WARN
    peak_warn: float = 1.0  # > 1.0 linear: inter-sample float32 overshoot (triggers clip_guard 0.999/peak)
    clipped_samples_warn: int = 1
    clipped_samples_fail: int = 100
    phase_inverted_lr_r: float = -0.25
    excess_side_mid_db: float = 0.0
    near_mono_lr_r: float = 0.995


DEFAULT_HEALTH_BANDS = AudioHealthBands()


@dataclass(frozen=True)
class AudioFinding:
    """A single structured preflight finding."""

    level: Literal["PASS", "INFO", "WARN", "FAIL"]
    code: str
    message: str


@dataclass(frozen=True)
class AudioMetrics:
    """Measured acoustic & structural metrics of a 32 kHz stereo PCM slice."""

    role: str
    start_s: float
    duration_s: float
    source_sample_rate: int
    source_channels: int
    source_duration_s: float | None
    samples_32k: int
    peak: float
    peak_dbfs: float
    dc_offset: float
    rms_dbfs: float
    crest_db: float
    dyn_range_db: float
    clipped_samples: int
    mono_identical_lr: bool
    flatness_1k_4k: float
    lr_full: float
    lr_mid: float
    lr_high: float
    side_mid_full_db: float
    side_mid_mid_db: float
    side_mid_high_db: float
    psd_bands_db: dict[str, float]


# ---------------------------------------------------------------------------
# Pure Timing, Alignment, & Channel Policy Predicates
# ---------------------------------------------------------------------------

def is_dual_clock(length: int) -> bool:
    """True when `length` sits on both `17n + 5` (Video VAE `[1,4,4,4,4]`) and `40 Hz` audio (`39 + 51m`)."""
    return _rules.on_both_clocks(int(length))


def is_five_clock_aligned(seconds: float, tol: float = 1e-6) -> bool:
    """True when `seconds` is an exact multiple of `0.250 s` (exact on 24fps, 40Hz, 32k, 44.1k, 48k)."""
    val = float(seconds)
    if val < -tol:
        return False
    steps = val / FIVE_CLOCK_STEP_SECONDS
    return abs(steps - round(steps)) <= tol


def is_frame_aligned(seconds: float, tol: float = 1e-4) -> bool:
    """True when `seconds` lands on a whole `24 fps` frame boundary."""
    val = float(seconds)
    if val < -tol:
        return False
    frames = val * VIDEO_FPS
    return abs(frames - round(frames)) <= tol


def is_audio_step_aligned(seconds: float, tol: float = 1e-4) -> bool:
    """True when `seconds` lands on a whole `40 Hz` (`25 ms`) audio latent step."""
    val = float(seconds)
    if val < -tol:
        return False
    steps = val * AUDIO_LATENT_FPS
    return abs(steps - round(steps)) <= tol


def recommended_volume_trim_db(
    rms_dbfs: float,
    peak_dbfs: float,
    *,
    bands: AudioHealthBands = DEFAULT_HEALTH_BANDS,
) -> int:
    """Return an integer `AudioAdjustVolume` dB trim (<= 0) to restore headroom, or 0 if healthy."""
    if rms_dbfs <= bands.hot_master_rms_dbfs and peak_dbfs <= 0.0:
        return 0
    trim_for_rms = int(round(bands.nominal_rms_dbfs - rms_dbfs)) if rms_dbfs > bands.hot_master_rms_dbfs else 0
    # Ensure linear peak lands comfortably below 0.95 (-0.45 dBFS) if peak > 0 dBFS.
    trim_for_peak = int(-math.ceil(peak_dbfs + 1.0)) if peak_dbfs > 0.0 else 0
    return min(0, trim_for_rms, trim_for_peak)


def validate_role_channels(
    channels: int,
    role: str,
    *,
    mode: Literal["typed", "native", "freeze_audio", "guide", "output"] = "typed",
) -> AudioFinding:
    """Evaluate input channel count against the target MiniMax H3 boundary policy."""
    ch = int(channels)
    if ch <= 0:
        return AudioFinding("FAIL", "no_audio_channels", f"{role}: audio stream reports {ch} channels")
    if ch == 2:
        return AudioFinding("PASS", "stereo_native", f"{role}: 2-channel stereo matches H3 dual-mono AudioVAE")
    if ch == 1:
        if mode == "output":
            return AudioFinding("WARN", "mono_output", f"{role}: decoded output is 1-channel mono; expected 2-channel stereo")
        return AudioFinding(
            "INFO",
            "mono_replicated",
            f"{role}: 1-channel mono; boundary replicates [1,1,L] -> [1,2,L] identical L/R (core `pad_channel_value='replicate'` & typed boundary)",
        )
    # ch > 2
    if mode in ("typed", "guide"):
        return AudioFinding(
            "FAIL",
            "unsupported_channels",
            f"{role}: has {ch} channels; {mode} boundary accepts 1 or 2 channels only (downmix to stereo first)",
        )
    if mode == "freeze_audio":
        return AudioFinding(
            "INFO",
            "multichannel_downmix",
            f"{role}: {ch} channels will be downmixed to stereo inside MiniMaxH3FreezeAudio using ffmpeg coefficients",
        )
    return AudioFinding(
        "WARN",
        "native_channel_truncation",
        f"{role}: {ch} channels on stock core boundary silently drops channels 3..{ch} in `vae_encode_crop_pixels`",
    )


def audit_timing(
    *,
    role: str,
    length: int | None,
    start_s: float,
    duration_s: float | None,
    source_duration_s: float | None,
    other_ref_durations_s: Sequence[float] = (),
    require_dual_clock: bool = True,
    require_five_clock: bool = False,
    resample_margin_ok: bool = True,
    explicit_duration: bool = True,
    cap_to_target_duration: bool = True,
) -> list[AudioFinding]:
    """Audit frame grid, start/duration alignment, EOF bounds, and `Ref2VA` 15.0 s audio budget."""
    findings: list[AudioFinding] = []
    if length is not None:
        n = int(length)
        if _rules.is_single_frame(n):
            findings.append(AudioFinding("INFO", "single_frame", f"{role}: length={n} is single-frame mode (video/audio duration rules do not apply)"))
        else:
            snapped = _rules.snap_length(n)
            if snapped != n:
                findings.append(AudioFinding(
                    "FAIL",
                    "off_17n_plus_5",
                    f"{role}: length={n} is NOT on 17n+5 Video VAE grid (nearest legal >= {snapped}); Video VAE `[1,4,4,4,4]` cannot encode {n} frames",
                ))
            elif require_dual_clock and not is_dual_clock(n):
                findings.append(AudioFinding(
                    "FAIL",
                    "off_dual_clock",
                    f"{role}: length={n} is on 17n+5 but OFF dual-clock 39+51m {DUAL_CLOCK_FRAMES}; "
                    f"40 Hz audio tokens = {n * AUDIO_LATENT_FPS / VIDEO_FPS:.2f} (fractional +/-8.33 ms / +/-267-sample rounding drift)",
                ))
            else:
                tok_f = (n * AUDIO_LATENT_FPS) / VIDEO_FPS
                findings.append(AudioFinding(
                    "PASS",
                    "grid_ok",
                    f"{role}: length={n} frames ({n / VIDEO_FPS:.3f} s @ {VIDEO_FPS} fps) = {tok_f:g} audio tokens @ {AUDIO_LATENT_FPS} Hz",
                ))

    if start_s < 0.0:
        findings.append(AudioFinding("FAIL", "negative_start", f"{role}: start_s={start_s:.3f} must be >= 0"))
    elif role == "freeze_audio" and not is_audio_step_aligned(start_s):
        snapped_s = round(start_s * AUDIO_LATENT_FPS) / AUDIO_LATENT_FPS
        findings.append(AudioFinding(
            "WARN",
            "freeze_start_off_40hz",
            f"{role}: start_s={start_s:.3f}s is not on 40 Hz (0.025 s) grid; MiniMaxH3FreezeAudio snaps to {snapped_s:.3f}s",
        ))
    elif require_five_clock and not is_five_clock_aligned(start_s):
        findings.append(AudioFinding(
            "WARN",
            "off_five_clock_start",
            f"{role}: start_s={start_s:.3f}s is off 0.250 s 5-clock boundary (recommended when matching Pass-1 FreezeAudio & Pass-2 TrimAudioDuration)",
        ))

    if duration_s is not None:
        if duration_s <= 0.0:
            findings.append(AudioFinding("FAIL", "nonpositive_duration", f"{role}: duration={duration_s:.3f}s must be > 0"))
        else:
            matches_target = (
                length is not None
                and not _rules.is_single_frame(int(length))
                and abs(float(duration_s) - (int(length) / float(VIDEO_FPS))) <= 1e-4
            )
            if require_five_clock and role.startswith("ref_audio_") and not (role == "ref_audio_2" and matches_target):
                if not is_five_clock_aligned(duration_s):
                    findings.append(AudioFinding(
                        "WARN",
                        "off_five_clock_dur",
                        f"{role}: duration={duration_s:.3f}s is off 0.250 s 5-clock boundary (6f/24fps, 10tok/40Hz, exact at 32k/44.1k/48k)",
                    ))

    if source_duration_s is not None and duration_s is not None:
        end_s = float(start_s) + float(duration_s)
        if start_s >= source_duration_s:
            findings.append(AudioFinding(
                "FAIL",
                "slice_past_eof",
                f"{role}: start_s={start_s:.3f}s >= source duration {source_duration_s:.3f}s",
            ))
        elif end_s > source_duration_s + 1e-3:
            findings.append(AudioFinding(
                "WARN" if role == "freeze_audio" else "FAIL",
                "slice_past_eof",
                f"{role}: slice [{start_s:.3f}s .. {end_s:.3f}s] overruns source duration ({source_duration_s:.3f}s)",
            ))

    if not resample_margin_ok:
        findings.append(AudioFinding(
            "WARN",
            "missing_resample_margin",
            f"{role}: trimmed non-32 kHz source without +{RESAMPLE_MARGIN_SECONDS:.2f} s pre-resample margin (Hann-windowed sinc tail edge risk)",
        ))

    if role.startswith("ref_audio_") and duration_s is not None:
        # Upstream Ref2VA budget (coderef/MiniMax-H3/README.md): <= 3 <Audio> clips, total duration <= 15.0 s
        n_clips = 1 + len(other_ref_durations_s)
        if n_clips > REF2VA_MAX_AUDIO_CLIPS:
            findings.append(AudioFinding(
                "FAIL",
                "ref_audio_clip_count_exceeded",
                f"{role}: {n_clips} Ref2VA <Audio> clips exceed max {REF2VA_MAX_AUDIO_CLIPS} clips (coderef/MiniMax-H3/README.md)",
            ))
        total_ref = float(duration_s) + sum(float(d) for d in other_ref_durations_s)
        if total_ref > REF2VA_MAX_AUDIO_SECONDS + 1e-6:
            findings.append(AudioFinding(
                "FAIL",
                "budget_exceeded",
                f"{role}: total Ref2VA <Audio> refs ({total_ref:.3f}s) > {REF2VA_MAX_AUDIO_SECONDS:.1f}s Ref2VA audio budget",
            ))
        else:
            findings.append(AudioFinding(
                "PASS",
                "budget_ok",
                f"{role}: total Ref2VA <Audio> refs {total_ref:.3f}s <= {REF2VA_MAX_AUDIO_SECONDS:.1f}s ({REF2VA_MAX_AUDIO_SECONDS - total_ref:.3f}s headroom)",
            ))

    if (
        cap_to_target_duration
        and role.startswith("ref_audio_")
        and length is not None
        and not _rules.is_single_frame(int(length))
    ):
        target_dur = int(length) / float(VIDEO_FPS)
        limit_s = target_dur + RESAMPLE_MARGIN_SECONDS + 1e-3
        if explicit_duration and duration_s is not None:
            if float(duration_s) > limit_s:
                findings.append(AudioFinding(
                    "FAIL",
                    "ref_audio_exceeds_target_duration",
                    f"{role}: explicit duration {float(duration_s):.3f}s exceeds target clip {target_dur:.3f}s "
                    f"({int(length)}f @ {VIDEO_FPS} fps); MiniMaxH3EncodeReferences (SGLang parity) "
                    f"truncates standalone <Audio N> at {target_dur:.3f}s",
                ))
        elif (not explicit_duration) and source_duration_s is not None:
            avail_s = max(0.0, float(source_duration_s) - float(start_s))
            if avail_s > limit_s:
                findings.append(AudioFinding(
                    "WARN",
                    "ref_audio_exceeds_target_duration",
                    f"{role}: untrimmed source ({avail_s:.3f}s from {float(start_s):.3f}s) exceeds target clip "
                    f"{target_dur:.3f}s ({int(length)}f @ {VIDEO_FPS} fps); MiniMaxH3EncodeReferences "
                    f"(SGLang parity) truncates standalone <Audio N> at {target_dur:.3f}s",
                ))

    return findings


# ---------------------------------------------------------------------------
# 32 kHz Stereo PCM Acoustic Analysis & Empirical Health Grading
# ---------------------------------------------------------------------------

def _stft_complex(x_1d, np):
    if len(x_1d) < STFT_NFFT:
        pad = STFT_NFFT - len(x_1d)
        x_1d = np.pad(x_1d, (0, pad))
    n_frames = 1 + (len(x_1d) - STFT_NFFT) // STFT_HOP
    frames = np.lib.stride_tricks.as_strided(
        x_1d,
        shape=(n_frames, STFT_NFFT),
        strides=(x_1d.strides[0] * STFT_HOP, x_1d.strides[0]),
    )
    win = np.hanning(STFT_NFFT)[None, :]
    return np.fft.rfft(frames * win, axis=1)


def _corr_and_side_mid(L, R, mask, np) -> tuple[float, float]:
    l_m = L[:, mask]
    r_m = R[:, mask]
    num = float(np.sum(np.real(l_m * np.conj(r_m))))
    den = math.sqrt(float(np.sum(np.abs(l_m) ** 2)) * float(np.sum(np.abs(r_m) ** 2))) + 1e-12
    lr = num / den
    mid = 0.5 * (l_m + r_m)
    side = 0.5 * (l_m - r_m)
    sm_db = 10.0 * math.log10((float(np.sum(np.abs(side) ** 2)) + 1e-12) / (float(np.sum(np.abs(mid) ** 2)) + 1e-12))
    return lr, sm_db


def analyze_pcm_32k(
    stereo_32k,
    *,
    role: str,
    start_s: float = 0.0,
    source_sr: int = AUDIO_SAMPLE_RATE,
    source_ch: int = AUDIO_CHANNELS,
    source_dur_s: float | None = None,
    native_peak: float | None = None,
    native_clipped: int | None = None,
    native_dc: float | None = None,
) -> AudioMetrics:
    """Compute canonical H3 audio metrics on a `[2, N]` (or `[N, 2]`) float32 array @ 32 kHz."""
    import numpy as np

    arr = np.asarray(stereo_32k, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=0)
    elif arr.ndim == 2 and arr.shape[0] != 2 and arr.shape[1] == 2:
        arr = arr.T
    if arr.ndim != 2 or arr.shape[0] != 2 or arr.shape[1] == 0:
        raise ValueError(f"Expected non-empty [2, N] stereo PCM array, got shape {arr.shape}")

    n = int(arr.shape[1])
    duration_s = n / float(AUDIO_SAMPLE_RATE)
    dc = float(native_dc) if native_dc is not None else float(np.mean(arr))
    peak = float(native_peak) if native_peak is not None else float(np.max(np.abs(arr)))
    peak_db = 20.0 * math.log10(max(peak, 1e-9))
    clipped = (
        int(native_clipped)
        if native_clipped is not None
        else int(np.sum(np.abs(arr) >= DIGITAL_CLIP_THRESHOLD))
    )
    rms = math.sqrt(float(np.mean(arr.astype(np.float64) ** 2)) + 1e-12)
    rms_db = 20.0 * math.log10(max(rms, 1e-9))
    crest_db = peak_db - rms_db
    mono_identical_lr = bool(np.allclose(arr[0], arr[1], atol=1e-6))

    # Windowed 100 ms active dynamic range (p95 - p10)
    w_len = int(0.100 * AUDIO_SAMPLE_RATE)
    n_win = max(1, n // w_len)
    if n >= w_len:
        blocks = arr[:, : n_win * w_len].reshape(2, n_win, w_len)
        win_rms = np.sqrt(np.mean(blocks.astype(np.float64) ** 2, axis=(0, 2)) + 1e-12)
    else:
        win_rms = np.array([rms], dtype=np.float64)
    win_db = 20.0 * np.log10(np.maximum(win_rms, 1e-9))
    active_db = win_db[win_db > -55.0]
    dyn_range_db = float(np.percentile(active_db, 95) - np.percentile(active_db, 10)) if len(active_db) >= 4 else 0.0

    # 32 kHz STFT spectral balance & L/R stereo coherence
    L = _stft_complex(arr[0].astype(np.float64), np)
    R = _stft_complex(arr[1].astype(np.float64), np)
    freqs = np.fft.rfftfreq(STFT_NFFT, 1.0 / AUDIO_SAMPLE_RATE)
    psd = 0.5 * (np.mean(np.abs(L) ** 2, axis=0) + np.mean(np.abs(R) ** 2, axis=0))
    psd_tot = float(np.sum(psd)) + 1e-12
    psd_bands_db = {
        name: round(10.0 * math.log10((float(np.sum(psd[(freqs >= lo) & (freqs < hi)])) + 1e-12) / psd_tot), 3)
        for name, lo, hi in PSD_BANDS_HZ
    }

    f_mask = (freqs >= FLATNESS_BAND_HZ[0]) & (freqs <= FLATNESS_BAND_HZ[1])
    sub_psd = np.maximum(psd[f_mask], 1e-12)
    flatness_1k_4k = float(np.exp(np.mean(np.log(sub_psd))) / np.mean(sub_psd)) if sub_psd.size else 0.0

    lr_full, sm_full = _corr_and_side_mid(L, R, freqs >= 20.0, np)
    lr_mid, sm_mid = _corr_and_side_mid(L, R, (freqs >= 300.0) & (freqs < 3500.0), np)
    lr_high, sm_high = _corr_and_side_mid(L, R, (freqs >= 3500.0) & (freqs <= 16000.0), np)

    return AudioMetrics(
        role=role,
        start_s=float(start_s),
        duration_s=duration_s,
        source_sample_rate=int(source_sr),
        source_channels=int(source_ch),
        source_duration_s=source_dur_s,
        samples_32k=n,
        peak=peak,
        peak_dbfs=peak_db,
        dc_offset=dc,
        rms_dbfs=rms_db,
        crest_db=crest_db,
        dyn_range_db=dyn_range_db,
        clipped_samples=clipped,
        mono_identical_lr=mono_identical_lr,
        flatness_1k_4k=flatness_1k_4k,
        lr_full=lr_full,
        lr_mid=lr_mid,
        lr_high=lr_high,
        side_mid_full_db=sm_full,
        side_mid_mid_db=sm_mid,
        side_mid_high_db=sm_high,
        psd_bands_db=psd_bands_db,
    )


def evaluate_health(
    metrics: AudioMetrics,
    *,
    bands: AudioHealthBands = DEFAULT_HEALTH_BANDS,
) -> list[AudioFinding]:
    """Grade PCM health metrics against empirical H3 AudioVAE & DiT thresholds."""
    findings: list[AudioFinding] = []
    role = metrics.role

    if metrics.rms_dbfs < bands.silent_rms_dbfs:
        findings.append(AudioFinding(
            "FAIL" if role in ("ref_audio_1", "freeze_audio", "output") else "WARN",
            "silent_audio",
            f"{role}: near-silent RMS {metrics.rms_dbfs:.1f} dBFS (< {bands.silent_rms_dbfs:.1f} dBFS)",
        ))
        return findings

    if abs(metrics.dc_offset) > bands.dc_offset_warn:
        findings.append(AudioFinding(
            "WARN",
            "dc_offset",
            f"{role}: DC offset {metrics.dc_offset:+.4f} exceeds {bands.dc_offset_warn:.2f} (auto-subtracted inside ref/freeze boundary)",
        ))

    trim_db = recommended_volume_trim_db(metrics.rms_dbfs, metrics.peak_dbfs, bands=bands)
    if metrics.peak > 1.001:
        findings.append(AudioFinding(
            "WARN",
            "peak_over_unity",
            f"{role}: float32 overshoot peak {metrics.peak:.3f} ({metrics.peak_dbfs:+.2f} dBFS, {metrics.clipped_samples} sample(s) >= {DIGITAL_CLIP_THRESHOLD:.4f}); "
            f"triggers clip_guard 0.999/peak (try AudioAdjustVolume volume={trim_db} dB)",
        ))
    elif metrics.clipped_samples >= bands.clipped_samples_fail:
        findings.append(AudioFinding(
            "FAIL",
            "clipped_samples",
            f"{role}: {metrics.clipped_samples} flat-topped clipped sample(s) (|x| >= {DIGITAL_CLIP_THRESHOLD:.4f}, peak {metrics.peak_dbfs:+.2f} dBFS)",
        ))
    elif metrics.clipped_samples >= bands.clipped_samples_warn:
        findings.append(AudioFinding(
            "WARN",
            "clipped_samples",
            f"{role}: {metrics.clipped_samples} sample(s) at/above {DIGITAL_CLIP_THRESHOLD:.4f} (peak {metrics.peak_dbfs:+.2f} dBFS)",
        ))
    elif metrics.peak > bands.peak_warn:
        findings.append(AudioFinding(
            "WARN",
            "peak_over_unity",
            f"{role}: peak {metrics.peak:.3f} ({metrics.peak_dbfs:+.2f} dBFS) > 1.0 linear",
        ))

    if metrics.rms_dbfs > bands.hot_master_rms_dbfs:
        findings.append(AudioFinding(
            "WARN",
            "hot_master",
            f"{role}: hot RMS {metrics.rms_dbfs:.1f} dBFS (> {bands.hot_master_rms_dbfs:.1f} dBFS); risks AudioVAE saturation / loudness bias "
            f"(try AudioAdjustVolume volume={trim_db} dB to land near {bands.nominal_rms_dbfs:.0f} dBFS)",
        ))
    elif metrics.rms_dbfs < bands.target_rms_min_dbfs:
        findings.append(AudioFinding(
            "WARN",
            "quiet_input",
            f"{role}: quiet RMS {metrics.rms_dbfs:.1f} dBFS (< {bands.target_rms_min_dbfs:.1f} dBFS); may drag generated loudness down",
        ))

    if metrics.crest_db < bands.brickwall_crest_db:
        findings.append(AudioFinding(
            "WARN",
            "brickwall_crest",
            f"{role}: low crest factor {metrics.crest_db:.1f} dB (< {bands.brickwall_crest_db:.1f} dB); over-compressed / limited dynamics",
        ))

    air_db = metrics.psd_bands_db.get("3k_8khz", 0.0)
    if air_db < bands.dark_air_3k_8k_db:
        lvl: Literal["WARN", "PASS", "INFO", "FAIL"] = "WARN"
        findings.append(AudioFinding(
            lvl,
            "dark_air",
            f"{role}: dark/muffled 3-8 kHz air ({air_db:.1f} dB < {bands.dark_air_3k_8k_db:.1f} dB); "
            "low-pass / AI-MP3 timbre starvation often causes DiT +1-3 kHz tin-can resonance",
        ))

    if metrics.flatness_1k_4k < bands.low_flatness_1k_4k:
        findings.append(AudioFinding(
            "WARN",
            "boxy_mid_resonance",
            f"{role}: low 1-4 kHz spectral flatness {metrics.flatness_1k_4k:.3f} (< {bands.low_flatness_1k_4k:.2f}); "
            "narrowband mid resonance / synthetic or boxy coloration",
        ))

    if metrics.lr_mid < bands.phase_inverted_lr_r or metrics.lr_high < bands.phase_inverted_lr_r:
        findings.append(AudioFinding(
            "WARN",
            "phase_inverted",
            f"{role}: negative L/R correlation (LR_mid={metrics.lr_mid:+.3f}, LR_high={metrics.lr_high:+.3f} < {bands.phase_inverted_lr_r:.2f})",
        ))
    elif metrics.side_mid_mid_db > bands.excess_side_mid_db or metrics.side_mid_high_db > bands.excess_side_mid_db:
        findings.append(AudioFinding(
            "WARN",
            "excess_side_energy",
            f"{role}: Side >= Mid stereo energy (S/M_mid={metrics.side_mid_mid_db:+.1f} dB, S/M_high={metrics.side_mid_high_db:+.1f} dB); wide phasey artifacts risk",
        ))
    elif metrics.mono_identical_lr or metrics.lr_full >= bands.near_mono_lr_r:
        findings.append(AudioFinding(
            "INFO",
            "mono_identical_lr",
            f"{role}: effectively mono L/R (LR_full={metrics.lr_full:+.4f}); AudioVAE encodes L and R cleanly",
        ))

    if not any(f.level in ("WARN", "FAIL") for f in findings):
        findings.append(AudioFinding(
            "PASS",
            "health_ok",
            f"{role}: RMS {metrics.rms_dbfs:.1f} dBFS, crest {metrics.crest_db:.1f} dB, 1-4k flat {metrics.flatness_1k_4k:.3f}, 3-8k {air_db:.1f} dB, LR {metrics.lr_mid:+.2f}/{metrics.lr_high:+.2f}",
        ))
    return findings


# ---------------------------------------------------------------------------
# Deterministic Wiki Generator (`docs/core/h3_audio_rules.md`)
# ---------------------------------------------------------------------------

def render_rules_markdown() -> str:
    """Render `docs/core/h3_audio_rules.md` deterministically from this module's constants."""
    c = DEFAULT_CONTRACT
    b = DEFAULT_HEALTH_BANDS
    grid_rows = []
    for n in DUAL_CLOCK_FRAMES:
        dur = n / c.video_fps
        clips = (n - FRAME_REMAINDER) // FRAME_FACTOR
        v_steps = 5 * clips + 2
        a_toks = (n * c.latent_fps) // c.video_fps
        samps = a_toks * c.hop_length
        role = {
            39: "Minimum dual-clock window; short context / short `masked_v2v` shots",
            90: "Standard chained overlap (`workflows/h3_config.py::MASKED_JOB_CONTEXT`)",
            141: "`h3_rules.py::SHORTEST_CHAINED` (`>= 5.0 s` floor on both clocks)",
            192: "Mid-length chain / `8.0 s` window",
            243: "Canonical cover & medium chained window (`10.125 s`)",
            294: "Long chained window (`12.250 s`)",
            345: "`workflows/h3_config.py::LONG_WINDOW` (max chained window; max diffusers `<= 15.0 s` grid)",
        }.get(n, "Dual-clock window")
        grid_rows.append(
            f"| **`{n}`** | `{dur:.3f} s` | `{clips}` + `5f` tail | `{v_steps}` | `{a_toks}` | `{samps:,}` | {role} |"
        )

    five_clock_steps = (0.250, 0.500, 1.000, 4.750, 10.125)
    # Show exact counts across the 5 clocks for representative multiples of 0.250 s
    five_clock_rows = []
    for sec in five_clock_steps:
        q = sec / c.five_clock_step_s
        if abs(q - round(q)) < 1e-6:
            f24 = int(round(sec * c.video_fps))
            t40 = int(round(sec * c.latent_fps))
            s32 = int(round(sec * 32000))
            s441 = int(round(sec * 44100))
            s48 = int(round(sec * 48000))
            five_clock_rows.append(
                f"| `{sec:.3f} s` | `{f24}` | `{t40}` | `{s32:,}` | `{s441:,}` | `{s48:,}` |"
            )

    lines = [
        "# MiniMax H3 Audio Rules & Preflight Specification",
        "",
        "> Generated from [h3_audio_rules.py](../../h3_audio_rules.py) by [bench/check_audio_rules.py](../../bench/check_audio_rules.py) (`--write` / `--check`).",
        "> Sibling specification: [MiniMax H3 Frame, Latent-Step, and Audio-Clock Rules](h3_frame_rules.md) (`h3_rules.py`).",
        "",
        "Every MiniMax H3 audio lane (`ref2va` `<Audio N>`, `MiniMaxH3FreezeAudio`, `MiniMaxH3FreezeAudioChannel`, `MiniMaxH3UnfreezeAudioChannel`, `MiniMaxH3GuideLatent`, `MiniMaxH3SoundCues`, `MiniMaxH3AudioRefRouter`, `MiniMaxH3DecodeAudio`) obeys one shared physical contract defined in code inside [`h3_audio_rules.py`](../../h3_audio_rules.py). Pre-queue verification runs through the unified any-to-any inspector [`bench/preflight_transform.py`](../../bench/preflight_transform.py) (`h3_rules.py::audit_video_target` + audio checks) and [`bench/preflight_audio.py`](../../bench/preflight_audio.py).",
        "",
        "---",
        "",
        "## 1. Core AudioVAE & DiT Architecture Contract",
        "",
        "| Parameter | Authoritative Value | Code Owner / Ground Truth |",
        "| :--- | :--- | :--- |",
        f"| **Waveform sample rate** | **`{c.sample_rate:,} Hz`** (`float32` PCM) | `h3_audio_rules.py::AUDIO_SAMPLE_RATE`, `comfy/ldm/minimax/audio_vae.py::MiniMaxH3AudioVAE` |",
        f"| **AudioVAE hop size** | **`{c.hop_length}` samples** (`encoder_rates = {AUDIO_ENCODER_RATES}`) | `h3_audio_rules.py::AUDIO_HOP_LENGTH`, `comfy/sd.py::VAE` |",
        f"| **Audio latent clock** | **`{c.latent_fps} Hz`** (`{c.hop_length / c.sample_rate * 1000:.0f} ms` per step; never `25 Hz`) | `h3_audio_rules.py::AUDIO_LATENT_FPS`, `comfy_extras/nodes_minimax_h3.py::AUDIO_LATENT_FPS` |",
        f"| **Latent tensor shape** | `[B, {c.latent_channels}, {c.channels}, T]` stereo channel-major (`T` @ `{c.latent_fps} Hz`) | `comfy/ldm/minimax/audio_vae.py::MiniMaxH3AudioVAE` |",
        f"| **Mono-VAE + Spatial-RoPE L/R** | VAE encodes/decodes L and R **independently as `[B*2, 1, L]` mono**; DiT `pack_audio` emits `[2*T, {c.latent_channels}]` (`L_0..L_{{T-1}}`, then `R_0..R_{{T-1}}`) with RoPE `h=0`, `w=w_low` (L) / `w=w_high` (R) | `comfy/ldm/minimax/model.py::MiniMaxH3Model` |",
        "| **AudioVAE posterior** | Deterministic `mean_proj` (posterior mean only; no random reparameterization sample) | `comfy/ldm/minimax/audio_vae.py::MiniMaxH3AudioVAE` |",
        f"| **Video / Audio clock ratio** | `FRAME_RESCALE = {FRAME_RESCALE_EXACT.numerator}/{FRAME_RESCALE_EXACT.denominator}` (`{c.latent_fps}` / `{c.video_fps}`; `3` video frames = `5` audio tokens = `125 ms`) | `h3_audio_rules.py::FRAME_RESCALE_EXACT`, `h3_rules.py::AUDIO_LATENT_RATE` |",
        f"| **Flow noise shifts** | `shift_video = {VIDEO_SHIFT:g}`, `shift_audio = {AUDIO_SHIFT:g}` (audio carry scale = `{AUDIO_CARRY_SCALE:g}x`); `AUDIO_COND_TIMESTEP = {AUDIO_COND_TIMESTEP:g}` | `h3_audio_rules.py::VIDEO_SHIFT`, `h3_audio_rules.py::AUDIO_SHIFT` |",
        f"| **Unity-gain VAE decode** | Decode via `MiniMaxH3DecodeAudio` (`level='raw'` or `'clip_guard'`); core `VAEDecodeAudio` crushes audio by `std * 5.0` when `std > {CORE_DECODE_STD_CRUSH_THRESHOLD:.2f}` (`> -14 dBFS`) | [`h3_audio_vae.py`](../../h3_audio_vae.py) (`h3_audio_vae.py::MiniMaxH3DecodeAudio`) |",
        "",
        "---",
        "",
        "## 2. Frame Grids (`39 + 51m` vs. `4+1` `17n + 5`) & Multi-Clock Alignment",
        "",
        "For any video generation (`length > 1`), H3 uses a causal Video VAE with `[1, 4, 4, 4, 4]` temporal compression (`17n + 5` frames -> `5n + 2` video latent steps) alongside `40 Hz` audio (`round(frames / 24 * 40)` tokens). The two clocks land on exact integers **only when `frames % 17 == 5` AND `frames % 3 == 0`**, giving **`39 + 51m`**:",
        "",
        "- **Dual-clock required (`DUAL_CLOCK_FRAMES`):** all chained loops, `MiniMaxH3AudioFreezeSong`, `masked_v2v`, and `bench/h3_cover.py` (`{}`).".format(
            ", ".join(str(x) for x in DUAL_CLOCK_FRAMES)
        ),
        f"- **Off-grid standalone (`17n + 5` up to `362`):** valid **only** for standalone single-window clips with no seam (`frames % 3 != 0` rounds `audio_t` by `±1/3` token = `±8.33 ms` = `±267` samples at `{c.sample_rate:,} Hz`).",
        f"- **Ref2VA audio reference budget (`REF2VA_MAX_AUDIO_CLIPS = {REF2VA_MAX_AUDIO_CLIPS}`, `REF2VA_MIN_CLIP_SECONDS = {REF2VA_MIN_CLIP_SECONDS:.1f}`, `REF2VA_MAX_AUDIO_SECONDS = {c.ref2va_max_audio_s:.1f}`):** At most `{REF2VA_MAX_AUDIO_CLIPS}` `<Audio N>` clips (`{REF2VA_MIN_CLIP_SECONDS:.0f}–{c.ref2va_max_audio_s:.0f} s` each) with `sum(ref_audio_durations) <= {c.ref2va_max_audio_s:.1f} s` (`coderef/MiniMax-H3/README.md`; e.g., `4.50 + 8.00 + 2.50 = 15.00 s` for a 3-ref `192f` split, or `4.750 + 10.125 = 14.875 s` for 2-ref `243f`). Matching SGLang (`max_duration_seconds = frame_count / fps`), `reference_conditioning.py::_prepare_audio` also caps each standalone `<Audio N>` at `frame_count / {c.video_fps}` (`8.000 s` at `192f`) and logs a warning on truncation; `audit_timing` emits `FAIL ref_audio_exceeds_target_duration` on explicit trims and `WARN` on untrimmed sources past target length (skipped on stock core `MiniMaxH3ReferenceToVideo` native sockets, which do not apply that cap).",
        f"- **Pre-resample margin (`RESAMPLE_MARGIN_SECONDS`):** non-`32 kHz` sources must pass `target_duration + {c.resample_margin_s:.2f} s` into the Hann-windowed sinc resampler (`comfy.audio.resample`) and trim post-resample to `round(duration * 32000)` (`reference_conditioning.py::_encode_ref_audio_aligned`).",
        "",
        "### Canonical `39 + 51m` Dual-Clock Table (`h3_audio_rules.py::DUAL_CLOCK_FRAMES`)",
        "",
        "| `frames` | Duration (`24 fps`) | `17`-Frame `[1,4,4,4,4]` Clips | Video Latent Steps (`5n + 2`) | Audio Latent Tokens (`40 Hz`) | Exact `32 kHz` Samples | Standard Role |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        *grid_rows,
        "",
        f"### Five-Clock `0.250 s` Grid (`h3_audio_rules.py::FIVE_CLOCK_STEP_SECONDS = {c.five_clock_step_s:.3f}`)",
        "",
        "Choosing `source_start_s`, `ref_audio_start_s`, and `ref_audio_dur_s` on **`0.250 s` boundaries** lands on exact integers across all five clocks (`24 fps`, `40 Hz`, `32 kHz`, `44.1 kHz`, `48 kHz`) simultaneously:",
        "",
        "| Seconds | `24 fps` Frames | `40 Hz` Audio Tokens | `32 kHz` Samples | `44.1 kHz` Samples | `48 kHz` Samples |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
        *five_clock_rows,
        "",
        "---",
        "",
        "## 3. Channel & PCM Normalization Matrix Across Boundaries",
        "",
        "| Boundary / Node | `1 ch` (Mono) | `2 ch` (Stereo) | `> 2 ch` (Surround) | DC Removal & Peak Guard |",
        "| :--- | :--- | :--- | :--- | :--- |",
        f"| **Typed Ref / Guide** (`reference_conditioning.py`, `guide_latent.py`) | Duplicated `[1,2,L]` (`L == R`) | Native `[1,2,L]` | **Refuses** (`ValueError`) | Subtracts mean if `|dc| > {c.dc_offset_warn:.2f}`; scales by `{c.peak_clip_ceiling:.3f} / peak` if `peak > 1.0` |",
        f"| **FreezeAudio** (`audio_freeze.py`) | Duplicated `[1,2,L]` (`L == R`) | Native `[1,2,L]` | Downmixes (`3/4/5/6/8` ffmpeg coeff or mean) | Subtracts mean if `|dc| > {c.dc_offset_warn:.2f}`; `clip_guard` scales `{c.peak_clip_ceiling:.3f} / peak` if `peak > 1.0` |",
        "| **Stock Core `VAE.encode`** (`comfy/sd.py`) | Replicated (`pad_channel_value='replicate'`) | Native `[1,2,L]` | **Silently truncates** channels `3..N` | None (also center-crops remainder mod `800` via `vae_encode_crop_pixels`) |",
        f"| **Decode (`h3_audio_vae.py::MiniMaxH3DecodeAudio`)** | Outputs `2 ch` | Outputs `[1,2,L]` unity gain | N/A | Optional `clip_guard` at `{c.peak_clip_ceiling:.3f}`; avoids core `VAEDecodeAudio` `std*5.0` crush |",
        "",
        "---",
        "",
        "## 4. Empirical Input-Health Thresholds (`h3_audio_rules.py::AudioHealthBands`)",
        "",
        "Measured across raw, Lyria/AI-MP3, commercially brickwalled `.webm`, acoustic Unplugged, and `AudioVAE`-roundtripped renders ([`bench/results/2026-11-30_zero_prep_cover_ab_and_tincan_isolation.md`](../../bench/results/2026-11-30_zero_prep_cover_ab_and_tincan_isolation.md), [`bench/results/2026-12-01_audio_rules_preflight_and_kurt_cover_proofs.md`](../../bench/results/2026-12-01_audio_rules_preflight_and_kurt_cover_proofs.md), and `data/h3_cover_ab_20261130/ab_summary.json` / `data/h3_cover_proofs_20261201/summary.json`):",
        "",
        "| Metric | Healthy / Expected Band | Trigger Threshold (`WARN` / `FAIL`) | Why It Matters in H3 |",
        "| :--- | :--- | :--- | :--- |",
        f"| **Integrated RMS** | `{b.target_rms_min_dbfs:.1f} .. {b.target_rms_max_dbfs:.1f} dBFS` (nominal `{b.nominal_rms_dbfs:.1f}`) | `WARN` `> {b.hot_master_rms_dbfs:.1f}` (`hot_master`) or `< {b.target_rms_min_dbfs:.1f}` (`quiet_input`); `FAIL` `< {b.silent_rms_dbfs:.1f}` (`silent_audio`) | Commercial `-8..-12 dBFS` masters saturate AudioVAE / bias loudness; quiet refs drag output down. Recommend `AudioAdjustVolume` trim to `{b.nominal_rms_dbfs:.0f} dBFS` |",
        f"| **Linear Peak / Clipping** | `<= {b.peak_warn:.1f}` (`<= 0 dBFS`), `0` clipped samples | `WARN` `peak > {b.peak_warn:.1f}` (float32 overshoot `peak_over_unity`) or `1..{b.clipped_samples_fail - 1}` clips; `FAIL` `>= {b.clipped_samples_fail}` flat-topped clips at `peak <= 1.001` | Lossy Opus/AAC inter-sample float32 peaks (`+0.6..+1.4 dBFS`) trigger `clip_guard`; flat-topped `0 dBFS` waveforms embed harsh harmonics |",
        f"| **Crest Factor** (`Peak - RMS`) | `>= {b.brickwall_crest_db:.1f} dB` | `WARN` `< {b.brickwall_crest_db:.1f} dB` (`brickwall_crest`) | Squashed masters lack transient headroom before DiT + AudioVAE encode |",
        f"| **`3-8 kHz` HF Air** (`10*log10(E_band / E_tot)`) | `>= {b.dark_air_3k_8k_db:.1f} dB` | `WARN` `< {b.dark_air_3k_8k_db:.1f} dB` (`dark_air`; severe `< {b.severe_dark_air_3k_8k_db:.1f} dB`) | Starving `3-8 kHz` (e.g. dark AI MP3 `-21.4 dB`) causes DiT sampling to lift `1-3 kHz` (`+2.3..+3.3 dB`) -> tin-can midrange |",
        f"| **`1-4 kHz` Spectral Flatness** | `>= {b.low_flatness_1k_4k:.2f}` | `WARN` `< {b.low_flatness_1k_4k:.2f}` (`boxy_mid_resonance`) | Narrowband mid-frequency spikes / resonant peaks feed through AudioVAE as boxy / honky timbre |",
        f"| **DC Offset** | `|mean| <= {b.dc_offset_warn:.2f}` | `WARN` `> {b.dc_offset_warn:.2f}` (`dc_offset`) | Asymmetric DC biases BigVGAN & DAC latent means (auto-removed on typed/freeze boundaries) |",
        f"| **Stereo Coherence (`L/R`, `S/M`)** | `LR >= {b.phase_inverted_lr_r:.2f}`, `S/M <= {b.excess_side_mid_db:.1f} dB` | `WARN` `LR < {b.phase_inverted_lr_r:.2f}` (`phase_inverted`) or `S/M > {b.excess_side_mid_db:.1f} dB` (`excess_side_energy`) | Flags phase-swirled stems or anti-phase stereo; note `LR >= {b.near_mono_lr_r:.3f}` is safe mono-identical dual-mono |",
        "",
        "- **General Multi-`<Audio N>` Spectral, Level & Stereo Laws (`2026-12-01`..`12-03` — applies across all `ref2va` voice, redub, sound-design, and music-cover workflows):**",
        "  - *Late-step (`b: 0.50 -> 0.0`) surviving refs own output openness & balance (`[OBSERVED]`, `n = 1` Base-28 triple, `seed = 420242`, canonical `preflight_audio.py --role output`):* Keeping a full natural mix in `<Audio 1>` gave open acoustics (`Flat 0.470`, `Crest 16.1 dB`, `LR +0.87/+0.75`) but leaked `<Audio 1>`'s groove; dropping full-mix `<Audio 2>` at `40%` to leave **only** a quiet dry vocal in `<Audio 1>` eliminated target-drum bleed but narrowed flatness/crest (`Flat 0.241`, `Crest 14.1 dB`, `3-8 kHz -18.3 dB`, `LR +0.82/+0.41`); and a 3-ref split (`4.50 s` vocal `<Audio 1>` + `8.00 s` vocal `<Audio 2>` dropped @ `40%` + `2.50 s` kept `inst` `<Audio 3>`) recovered openness and air (`Flat 0.321`, `Crest 15.3 dB`, `3-8 kHz -15.3 dB`, `LR +0.77/+0.25`) with zero target-drum bleed, though `10.50 s` of source refs vs. `4.50 s` of `<Audio 1>` pulled styling toward the source. Match sibling `<Audio N>` RMS and performance register within `~1–2 dB`.",
        "  - *Joint stereo (`sigma_a = 1.0 -> 0.0`) vs. parked `dual_channel_cover.py`:* Keep both stereo channels jointly denoised as the reliable default. Note canonical `> 2 kHz` `lr_high` also reaches `+0.25..+0.33` on open full-stereo Base-28 2-pass renders (`kurt_pinky_raw_243f` `+0.29`, `kurt_espresso_raw_243f` `+0.33`, `bjork_stay_b28_2pass_3ref` `+0.25`), so low `lr_high` alone does **not** diagnose tin-can collapse. `dual_channel_cover.py` (bit-exact carry math, but 1-step-stale `x0` + fresh `seed + 1009` noise at unfreeze) is parked after mixed results (Kurt Base-28 `14/28..20/28`: `Flat 0.63..0.74`, `Crest 16.9..19.3 dB`, `LR +0.57..+0.74 / +0.27..+0.42` with late-unfreeze L/R doublet artifacts; `bjork_stay_b16_solo_step8` sounded tin-canny/compressed under 4 confounded variables).",
        "  - *Pure-PyTorch audio prep (`bench/prep_audio.py`, `bench/_lib/audio_prep.py`, vendored `MelBandRoformer`/`BSRoformer`):* General-purpose lossless float32 ingest, stem separation (`inst = mix - vocals`), ITU-R BS.1770 relative active loudness gating, single-resample `32 kHz` `pcm_f32le` five-clock slicing (`ref_audio_1..3` / `freeze_audio`), and honk + breath-valley window ranking.",
        "  - *Explicit `[OPEN]` questions:* (1) confounded root cause of `bjork_stay_b16_solo_step8` tin-can draw (`Base-16` vs. `dual_channel` vs. mid-word truncated isolated vocal `<Audio 1>` vs. solo prompt); (2) unconfounded `Base-16` vs. `Base-28` Euler audio A/B (`workflows/h3_config.py:167-173`); (3) what governs `lr_high` (`+0.25` vs. `+0.75`) across full-stereo renders; (4) recovering `<Audio 1>` likeness in 3-ref without target-drum bleed (`end_percent = 0.35`, `audio_cond_noise_aug < 1.0`, Regime B late boost, or target-artist/neutral `<Audio 3>`) plus cross-song/non-cover generalization; (5) untested zero-fresh-noise `x_L = x_R` `dual_channel` repair.",
        "",
        "---",
        "",
        "## 5. Non-Blocking Preflight CLIs & Automatic Runner Banners",
        "",
        "- **PyAV-first, zero `ffmpeg` `PATH` requirement:** `bench/preflight_audio.py` and `bench/preflight_transform.py` probe and decode `float32` PCM natively via PyAV (`av.open`) and `comfy.audio.resample`, falling back to `ffmpeg`/`ffprobe` only when PyAV/PyTorch are absent.",
        "- **Non-blocking by default (`exit 0`):** Both CLIs print structured `ACTUAL` vs. `H3 EXPECTED` tables (`PASS` / `WARN` / `INFO` / `FAIL`) without blocking exploration or queuing (`--strict` exits `1` on `WARN`/`FAIL`; `--fail-on-error` exits `1` on `FAIL`).",
        "- **Automatic runner visibility (`H3_SKIP_PREFLIGHT=1` opt-out):** `bench/_lib/comfy_client.py::submit_prompt`, `bench/bench_e2e_h3.py`, `bench/preflight_graph.py`, and `bench/h3_cover.py` automatically emit unified Video + Image + Latent + Audio preflight banners to `stderr`/`stdout` (deduplicated per graph SHA-256).",
        "",
        "```bash",
        "# Full Any-to-Any Video + Image + Latent + Audio graph & rendered MP4/FLAC inspection",
        "<comfy venv python> bench/preflight_transform.py \"$H3_OUTPUT_DIR/Video/cover_proofs_20261201/kurt_espresso_raw_243f/pass2_graph.json\" \"$H3_OUTPUT_DIR/Video/cover_proofs_20261201/kurt_espresso_raw_243f/cover_muxed.mp4\"",
        "",
        "# Raw audio slice against Ref2VA / FreezeAudio health bands & multi-clock timing",
        "<comfy venv python> bench/preflight_audio.py \"$H3_INPUT_DIR/pinky.webm\" --role ref_audio_2 --start 24.0 --duration 10.125 --length 243 --other-ref-dur 4.75",
        "```",
        "",
    ]
    return "\n".join(lines)

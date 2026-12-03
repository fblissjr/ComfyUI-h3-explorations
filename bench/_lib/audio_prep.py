"""Pure-H3 deterministic audio preparation library (`$H3_INPUT_DIR` -> `32 kHz` `pcm_f32le` slices).

General-purpose H3 audio conditioning utility for any voice, redub, sound-design,
music-video, or music-cover workflow. Enforces upstream MiniMax-H3 / SGLang audio
reference contracts (`h3_audio_rules.py`: `32 kHz`, `hop = 800`, `<= 3` `<Audio N>`
clips, `2–15 s` each, `<= 15.0 s` total, and `<= frame_count / 24` per clip).

Handles:
1. Lossless float32 decode via PyAV (preserving `> 1.0` inter-sample peaks) + A/V offset probe.
2. Full-track stereo `44.1 kHz` separation via vendored `MelBandRoformer` / `BSRoformer`
   (auto-detected from checkpoint weights, or `HDemucs` / `none`) with fixed reflect-padded
   overlap-add (`if` not `elif`), ComfyUI `:8188/queue` + `/free` VRAM guard, and exact
   float32 residual subtraction (`inst = mix - vocals`, verified `< 1e-6`).
3. Pure-DSP analysis (zero ASR, zero YIN on polyphonic mixes):
   - ITU-R BS.1770 two-pass relative active loudness gating (`-70 dBFS` abs, `-10 dB` rel) and
     single track-wide constant scalar gain (`-17.5 dBFS` true-peak capped for full mixes;
     `-16.0 dBFS` `p99.99` soft-capped for isolated vocals so transient peaks never starve RMS).
   - `10 ms` stereo RMS breath-valley & voiced-phrase detection on isolated vocals.
   - Auto `<Audio 1>` mix/vocal window ranking (`rank_ref1_windows`) with `1–3 kHz` honk
     penalty and breath-valley start/end edge scoring.
   - Auto `39 + 51m` (`192f = 8.000 s`, `243f = 10.125 s`) source window ranking with
     `0.250–0.500 s` pre-roll and clean breath-gap endings.
   - Narrow-bin STFT chroma key/tonic + symmetric window chroma shift + spectral-flux BPM.
4. Direct `raw_native -> 32.0 kHz` bandlimited sinc resample for `mix_32k` (avoiding double
   resampling on `48 kHz` sources; RoFormer stems separate at `44.1 kHz` then resample once to
   `32.0 kHz`), exact integer `32 kHz` (`hop = 800`) slicing (`ref_audio_1..3` / `freeze_audio`),
   optional `rubberband` `channels=together:pitchq=quality` key-shift + pre-shift RMS matching
   at `44.1 kHz` on discarded guides only (never `<Audio 1>`), opt-in `--melody-high-shelf-hz`,
   and automatic `bench/preflight_audio.py` validation.
"""

from __future__ import annotations

import gc
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import urllib.error
import urllib.request
from typing import Any, Callable

import numpy as np
from scipy import signal as sp_signal
from scipy.io import wavfile
import torch
import torch.nn.functional as F

BENCH_DIR = Path(__file__).resolve().parent.parent
REPO = BENCH_DIR.parent
COMFY = REPO.parent.parent
for _p in (str(REPO), str(BENCH_DIR), str(REPO / "workflows")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import audio_resample as _audio_resample  # noqa: E402
import h3_audio_rules as ar  # noqa: E402
import h3_env  # noqa: E402
import h3_rules  # noqa: E402

h3_env.load()

STEM_SR: int = 44100
H3_SR: int = ar.AUDIO_SAMPLE_RATE  # 32000
H3_HOP: int = ar.AUDIO_HOP_LENGTH  # 800
FIVE_CLOCK_STEP_S: float = ar.FIVE_CLOCK_STEP_SECONDS  # 0.250
ROFORMER_CHUNK_SAMPLES: int = 352800  # 8.000 s @ 44.1 kHz (800 * 441)
DEFAULT_COMFY_URL: str = "http://127.0.0.1:8188"

DEFAULT_ROFORMER_CONFIG: dict[str, Any] = {
    "dim": 384,
    "depth": 6,
    "stereo": True,
    "num_stems": 1,
    "time_transformer_depth": 1,
    "freq_transformer_depth": 1,
    "num_bands": 60,
    "dim_head": 64,
    "heads": 8,
    "attn_dropout": 0,
    "ff_dropout": 0,
    "flash_attn": True,
    "dim_freqs_in": 1025,
    "sample_rate": STEM_SR,
    "stft_n_fft": 2048,
    "stft_hop_length": 441,
    "stft_win_length": 2048,
    "stft_normalized": False,
    "mask_estimator_depth": 2,
    "multi_stft_resolution_loss_weight": 1.0,
    "multi_stft_resolutions_window_sizes": (4096, 2048, 1024, 512, 256),
    "multi_stft_hop_size": 147,
    "multi_stft_normalized": False,
    "match_input_audio_length": True,
    "skip_connection": False,
}

DEFAULT_BS_ROFORMER_CONFIG: dict[str, Any] = {
    "dim": 384,
    "depth": 6,
    "stereo": True,
    "num_stems": 1,
    "time_transformer_depth": 1,
    "freq_transformer_depth": 1,
    "dim_head": 64,
    "heads": 8,
    "attn_dropout": 0,
    "ff_dropout": 0,
    "flash_attn": True,
    "dim_freqs_in": 1025,
    "stft_n_fft": 2048,
    "stft_hop_length": 512,
    "stft_win_length": 2048,
    "stft_normalized": False,
    "mask_estimator_depth": 2,
}

# Known HF checkpoints whose STFT hop / skip_connection cannot be inferred from tensor shapes alone.
KNOWN_ROFORMER_OVERRIDES_BY_FILENAME: dict[str, dict[str, Any]] = {
    "bs_roformer_revive3e.ckpt": {"stft_hop_length": 441},
    "bs_roformer_revive2.ckpt": {"stft_hop_length": 441},
    "bs_roformer_revive.ckpt": {"stft_hop_length": 441},
    "mel_band_roformer_4stems_large_ver1.ckpt": {
        "dim_freqs_in": 2049,
        "stft_n_fft": 4096,
        "stft_hop_length": 882,
        "stft_win_length": 4096,
        "skip_connection": True,
    },
    "mel_band_roformer_4stems_xl_ver1.ckpt": {
        "dim_freqs_in": 2049,
        "stft_n_fft": 4096,
        "stft_hop_length": 882,
        "stft_win_length": 4096,
        "skip_connection": True,
    },
}

# Standard ffmpeg stereo downmix weights (matching `audio_freeze.py`).
_SIDE = 0.7071067811865476
_DOWNMIX_WEIGHTS: dict[int, tuple[tuple[float, ...], tuple[float, ...]]] = {
    3: ((1.0, 0.0, _SIDE), (0.0, 1.0, _SIDE)),
    4: ((1.0, 0.0, _SIDE, 0.0), (0.0, 1.0, 0.0, _SIDE)),
    5: ((1.0, 0.0, _SIDE, _SIDE, 0.0), (0.0, 1.0, _SIDE, 0.0, _SIDE)),
    6: ((1.0, 0.0, _SIDE, 0.0, _SIDE, 0.0), (0.0, 1.0, _SIDE, 0.0, 0.0, _SIDE)),
    8: ((1.0, 0.0, _SIDE, 0.0, _SIDE, 0.0, _SIDE, 0.0), (0.0, 1.0, _SIDE, 0.0, 0.0, _SIDE, 0.0, _SIDE)),
}

# Krumhansl-Schmuckler tonal pitch-class profiles (C, C#, D, ..., B).
_NOTE_NAMES: tuple[str, ...] = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
_KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64)
_KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float64)


def slugify(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name).strip())
    return s.strip("_.") or "track"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scrub_path(val: str | Path) -> str:
    s = str(val)
    for key in ("H3_OUTPUT_DIR", "H3_COMFY_OUTPUT", "H3_INPUT_DIR", "H3_COMFY_INPUT", "H3_MODEL_STORE"):
        env_v = os.environ.get(key)
        if env_v and env_v.rstrip("/") in s:
            s = s.replace(env_v.rstrip("/"), f"${key}")
    home = str(Path.home())
    if home and home in s:
        s = s.replace(home, "$HOME")
    return s


def scrub_obj(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: scrub_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [scrub_obj(v) for v in obj]
    if isinstance(obj, Path):
        return scrub_path(obj)
    if isinstance(obj, str):
        return scrub_path(obj)
    return obj


def default_roformer_ckpt() -> Path:
    env_p = os.environ.get("H3_ROFORMER_CKPT")
    if env_p:
        return Path(os.path.expandvars(env_p)).expanduser()
    return COMFY / "models" / "diffusion_models" / "MelBandRoformer_fp16.safetensors"


def default_prep_cache_root() -> Path:
    out_dir = os.environ.get("H3_OUTPUT_DIR") or os.environ.get("H3_COMFY_OUTPUT")
    if not out_dir:
        raise RuntimeError("H3_OUTPUT_DIR is not set (source h3.env or pass --cache-dir)")
    return Path(out_dir) / "audio_prep"


def default_input_dir() -> Path:
    in_dir = os.environ.get("H3_INPUT_DIR") or os.environ.get("H3_COMFY_INPUT")
    if not in_dir:
        raise RuntimeError("H3_INPUT_DIR is not set (source h3.env or pass an explicit path)")
    return Path(in_dir)


def resolve_source_path(spec: str | Path) -> Path:
    p = Path(os.path.expandvars(str(spec))).expanduser()
    if p.is_file():
        return p
    for key in ("H3_INPUT_DIR", "H3_COMFY_INPUT", "H3_OUTPUT_DIR", "H3_COMFY_OUTPUT"):
        base = os.environ.get(key)
        if base:
            cand = Path(base) / str(spec)
            if cand.is_file():
                return cand
    raise FileNotFoundError(f"Audio/video source not found: {spec}")


# ---------------------------------------------------------------------------
# Stage 1: Lossless Float32 I/O & Resampling
# ---------------------------------------------------------------------------


def to_stereo_2d(arr: np.ndarray) -> np.ndarray:
    """Convert `[N]`, `[C, N]`, or `[1, C, N]` float array to contiguous `[2, N]` float32."""
    x = np.asarray(arr, dtype=np.float32)
    if x.ndim == 3:
        x = x[0]
    if x.ndim == 1:
        x = np.stack([x, x], axis=0)
    elif x.ndim == 2:
        ch = int(x.shape[0])
        if ch == 1:
            x = np.repeat(x, 2, axis=0)
        elif ch == 2:
            pass
        elif ch in _DOWNMIX_WEIGHTS:
            lw, rw = _DOWNMIX_WEIGHTS[ch]
            lw_a = np.asarray(lw, dtype=np.float32)[:, None]
            rw_a = np.asarray(rw, dtype=np.float32)[:, None]
            norm = max(float(lw_a.sum()), float(rw_a.sum()))
            x = np.stack([(lw_a * x).sum(axis=0), (rw_a * x).sum(axis=0)], axis=0) / norm
        else:
            mono = x.mean(axis=0, keepdims=True)
            x = np.repeat(mono, 2, axis=0)
    else:
        raise ValueError(f"Expected 1D/2D/3D audio array, got shape {x.shape}")
    return np.ascontiguousarray(x, dtype=np.float32)


def write_wav_f32(path: Path, stereo_2d: np.ndarray, sample_rate: int) -> Path:
    """Write `[2, N]` float32 array as IEEE 32-bit float WAV (`pcm_f32le`, unclipped)."""
    x = to_stereo_2d(stereo_2d)
    if not np.isfinite(x).all():
        raise ValueError(f"Refusing to write non-finite samples to {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(path), int(sample_rate), np.ascontiguousarray(x.T, dtype=np.float32))
    return path


def read_wav_f32(path: Path) -> tuple[np.ndarray, int]:
    """Read WAV file as `[2, N]` float32 array + sample rate."""
    sr, data = wavfile.read(str(path))
    if data.dtype == np.int16:
        arr = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        arr = data.astype(np.float32) / 2147483648.0
    elif data.dtype == np.uint8:
        arr = (data.astype(np.float32) - 128.0) / 128.0
    else:
        arr = data.astype(np.float32)
    if arr.ndim == 1:
        stereo = np.stack([arr, arr], axis=0)
    else:
        stereo = to_stereo_2d(arr.T)
    return np.ascontiguousarray(stereo, dtype=np.float32), int(sr)


def resample_stereo_f32(stereo_2d: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Resample `[2, N]` float32 stereo once via `comfy.audio.resample` (bandlimited sinc)."""
    x = to_stereo_2d(stereo_2d)
    if int(src_sr) == int(dst_sr):
        return x.copy()
    t = torch.from_numpy(x)
    out = _audio_resample.resample(t, int(src_sr), int(dst_sr))
    return np.ascontiguousarray(out.detach().cpu().to(torch.float32).numpy(), dtype=np.float32)


def decode_audio_f32(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Decode any media container directly to native-rate stereo float32 (no `int16` clipping)."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing media file: {path}")

    meta: dict[str, Any] = {
        "source_path": str(path),
        "source_name": path.name,
        "sha256": sha256_file(path),
        "codec": "unknown",
        "src_sample_rate": 0,
        "src_channels": 0,
        "av_offset_s": None,
    }

    if path.suffix.lower() == ".wav":
        try:
            stereo, sr = read_wav_f32(path)
            meta["codec"] = "pcm_wav"
            meta["src_sample_rate"] = int(sr)
            meta["src_channels"] = 2
            raw = stereo
        except Exception:
            raw = None
    else:
        raw = None

    if raw is None:
        try:
            import av

            chunks: list[np.ndarray] = []
            with av.open(str(path)) as container:
                if not container.streams.audio:
                    raise RuntimeError(f"No audio stream found in {path}")
                ast = container.streams.audio[0]
                sr = int(ast.rate or 0)
                ch = int(ast.channels or 0)
                if sr <= 0 or ch <= 0:
                    raise RuntimeError(f"Invalid audio stream in {path}: sr={sr} ch={ch}")
                meta["codec"] = str(getattr(ast.codec_context, "name", None) or "unknown")
                meta["src_sample_rate"] = sr
                meta["src_channels"] = ch
                if container.streams.video:
                    vst = container.streams.video[0]
                    if ast.start_time is not None and vst.start_time is not None and ast.time_base and vst.time_base:
                        a0 = float(ast.start_time * ast.time_base)
                        v0 = float(vst.start_time * vst.time_base)
                        meta["av_offset_s"] = round(a0 - v0, 6)
                res = av.AudioResampler(format="fltp", layout="stereo" if ch <= 2 else None, rate=sr)
                for frame in container.decode(ast):
                    for of in res.resample(frame):
                        chunks.append(of.to_ndarray().astype(np.float32))
                for of in res.resample(None):
                    chunks.append(of.to_ndarray().astype(np.float32))
            if not chunks:
                raise RuntimeError(f"Empty decoded audio from {path}")
            cat = np.concatenate(chunks, axis=-1)
            raw = to_stereo_2d(cat)
        except ImportError:
            probe_out = subprocess.check_output(
                [
                    "ffprobe", "-v", "error", "-select_streams", "a:0",
                    "-show_entries", "stream=codec_name,sample_rate,channels",
                    "-of", "json", str(path),
                ],
                text=True,
            )
            st = json.loads(probe_out)["streams"][0]
            sr = int(st["sample_rate"])
            meta["codec"] = str(st.get("codec_name") or "unknown")
            meta["src_sample_rate"] = sr
            meta["src_channels"] = int(st.get("channels") or 2)
            pcm = subprocess.check_output(
                ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "2", "-ar", str(sr), "-f", "f32le", "-"]
            )
            raw = np.frombuffer(pcm, dtype=np.float32).copy().reshape(-1, 2).T

    sr_out = int(meta["src_sample_rate"])
    peak = float(np.max(np.abs(raw))) if raw.size else 0.0
    rms = float(np.sqrt(np.mean(raw.astype(np.float64) ** 2))) if raw.size else 0.0
    over_unity = int(np.sum(np.abs(raw) > 1.0))
    meta["samples_native"] = int(raw.shape[1])
    meta["duration_s"] = round(raw.shape[1] / float(sr_out), 4)
    meta["raw_rms_dbfs"] = round(20.0 * math.log10(max(rms, 1e-12)), 2)
    meta["raw_peak_linear"] = round(peak, 5)
    meta["raw_peak_dbfs"] = round(20.0 * math.log10(max(peak, 1e-12)), 2)
    meta["samples_over_unity"] = over_unity
    return raw, meta


# ---------------------------------------------------------------------------
# Stage 2: Full-Song Stereo 44.1 kHz Separation (Vendored MelBandRoFormer)
# ---------------------------------------------------------------------------


def _comfy_queue_busy(base_url: str = DEFAULT_COMFY_URL, timeout_s: float = 1.5) -> bool:
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/queue", timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return bool((data.get("queue_running") or []) or (data.get("queue_pending") or []))
    except (urllib.error.URLError, OSError, TimeoutError, ValueError, json.JSONDecodeError):
        return False


def _free_comfy_vram(base_url: str = DEFAULT_COMFY_URL, timeout_s: float = 2.0) -> None:
    payload = json.dumps({"unload_models": True, "free_memory": True}).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/free",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            resp.read()
    except (urllib.error.URLError, OSError, TimeoutError):
        pass


def resolve_compute_device(device: torch.device | str | None = None) -> torch.device:
    if device is None:
        want = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        want = torch.device(device)
    if want.type != "cuda" or not torch.cuda.is_available():
        return torch.device("cpu")
    if _comfy_queue_busy():
        print("note: :8188 queue is active; falling back to CPU for separation", file=sys.stderr, flush=True)
        return torch.device("cpu")
    # Only ask :8188 to unload warm weights when free VRAM is below 4 GiB.
    try:
        free_bytes, _total_bytes = torch.cuda.mem_get_info(want)
    except Exception:
        free_bytes = 0
    if free_bytes < 4 * (1024 ** 3):
        _free_comfy_vram()
    return want


def _is_cuda_oom(exc: BaseException) -> bool:
    return isinstance(exc, torch.cuda.OutOfMemoryError) or (
        isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()
    )


def _pad_reflect_safe(x: torch.Tensor, pad_left: int, pad_right: int) -> torch.Tensor:
    """Reflect-pad `[C, L]` safely even when `pad_left`/`pad_right >= L`."""
    cur = x
    left_rem = int(pad_left)
    right_rem = int(pad_right)
    while left_rem > 0 or right_rem > 0:
        cur_len = int(cur.shape[-1])
        if cur_len <= 1:
            cur = F.pad(cur, (left_rem, right_rem), mode="constant", value=0.0)
            break
        step_l = min(left_rem, cur_len - 1)
        step_r = min(right_rem, cur_len - 1)
        cur = F.pad(cur, (step_l, step_r), mode="reflect")
        left_rem -= step_l
        right_rem -= step_r
    return cur


def _trapezoidal_window(chunk: int, fade_size: int) -> torch.Tensor:
    win = torch.ones(chunk, dtype=torch.float32)
    if fade_size > 0:
        win[:fade_size] *= torch.linspace(0.0, 1.0, fade_size, dtype=torch.float32)
        win[-fade_size:] *= torch.linspace(1.0, 0.0, fade_size, dtype=torch.float32)
    return win


def separate_waveform_ola(
    wav_44k: torch.Tensor,
    forward_chunk_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    chunk: int = ROFORMER_CHUNK_SAMPLES,
    overlap: int = 2,
    batch_size: int = 1,
) -> torch.Tensor:
    """Fixed reflect-padded overlap-add over `[2, L]` float32 audio (supports chunk batching).

    Fixes Kijai `ComfyUI-MelBandRoFormer/nodes.py`'s short-clip tail zero-padding,
    pre-resample length bug, and `elif` tail-window bug (uses two independent `if`
    boundary checks and single-chunk reflect pad when `L <= chunk`).

    When `batch_size == 1`, `forward_chunk_fn` receives `[C, chunk]` and returns `[C, chunk]`.
    When `batch_size > 1`, `forward_chunk_fn` receives `[B, C, chunk]` and returns `[B, C, chunk]`.
    """
    orig_len = int(wav_44k.shape[1])
    if orig_len == 0:
        return torch.zeros_like(wav_44k, dtype=torch.float32)

    overlap = max(1, int(overlap))
    bsz = max(1, int(batch_size))
    step = max(1, chunk // overlap)
    fade_size = 0 if overlap <= 1 else chunk // 10

    if orig_len <= chunk:
        padded = _pad_reflect_safe(wav_44k, 0, chunk - orig_len)
        if bsz > 1:
            return forward_chunk_fn(padded.unsqueeze(0))[0, :, :orig_len].contiguous()
        return forward_chunk_fn(padded)[:, :orig_len].contiguous()

    border = chunk - step
    padded = _pad_reflect_safe(wav_44k, border, border)
    total_len = int(padded.shape[1])
    base_win = _trapezoidal_window(chunk, fade_size)

    acc = torch.zeros_like(padded, dtype=torch.float32)
    weight = torch.zeros(total_len, dtype=torch.float32)

    starts: list[int] = []
    for start in range(0, total_len, step):
        starts.append(start)
        if start + chunk >= total_len:
            break

    for b0 in range(0, len(starts), bsz):
        batch_starts = starts[b0 : b0 + bsz]
        parts: list[torch.Tensor] = []
        lengths: list[int] = []
        for start in batch_starts:
            part = padded[:, start : start + chunk]
            length = int(part.shape[1])
            lengths.append(length)
            if length < chunk:
                part = _pad_reflect_safe(part, 0, chunk - length)
            parts.append(part)

        if bsz > 1:
            ests = forward_chunk_fn(torch.stack(parts, dim=0))
        else:
            ests = forward_chunk_fn(parts[0]).unsqueeze(0)

        for idx, (start, length) in enumerate(zip(batch_starts, lengths)):
            est_full = ests[idx]
            eff = min(length, int(est_full.shape[-1]))
            est = est_full[:, :eff]
            w = base_win[:eff].clone()
            if fade_size > 0:
                if start == 0:
                    w[: min(fade_size, eff)] = 1.0
                if start + eff >= total_len:
                    w[-min(fade_size, eff) :] = 1.0
            acc[:, start : start + eff] += est * w.unsqueeze(0)
            weight[start : start + eff] += w

    out = acc / weight.clamp(min=1e-8).unsqueeze(0)
    return out[:, border : border + orig_len].contiguous()


def load_roformer_config_file(path: Path) -> dict[str, Any]:
    """Load an optional JSON or MSST YAML RoFormer model config file."""
    text = path.read_text()
    if path.suffix.lower() in (".yaml", ".yml"):
        import yaml

        data = yaml.safe_load(text) or {}
    else:
        data = json.loads(text)
    if isinstance(data, dict) and isinstance(data.get("model"), dict):
        data = data["model"]
    if not isinstance(data, dict):
        raise ValueError(f"RoFormer config file must contain a mapping: {path}")
    return dict(data)


def detect_roformer_arch(sd: dict[str, torch.Tensor]) -> str:
    """Detect `'bsroformer'` vs `'melband'` directly from checkpoint state-dict keys & shapes."""
    if "final_norm.gamma" in sd:
        return "bsroformer"
    if "layers.0.0.norm.gamma" in sd:
        return "melband"
    band_weights = [
        v for k, v in sd.items()
        if k.startswith("band_split.to_features.") and k.endswith(".1.weight")
    ]
    if not band_weights:
        return "melband"
    total_input = sum(int(w.shape[1]) for w in band_weights)
    # Exact non-overlapping STFT bin totals only (mono/stereo at n_fft 1024/2048/4096)
    # so mono overlapping MelBandRoformer checkpoints (e.g. total_input=3926) are never misclassified.
    bs_exact_totals = {
        mult * (n_fft // 2 + 1)
        for n_fft in (1024, 2048, 4096)
        for mult in (2, 4)
    }
    return "bsroformer" if total_input in bs_exact_totals else "melband"


def _infer_shared_roformer_params(sd: dict[str, torch.Tensor], config: dict[str, Any]) -> None:
    if "band_split.to_features.0.1.weight" in sd:
        config["dim"] = int(sd["band_split.to_features.0.1.weight"].shape[0])
    layer_indices = [int(k.split(".")[1]) for k in sd if k.startswith("layers.") and k.split(".")[1].isdigit()]
    if layer_indices:
        config["depth"] = max(layer_indices) + 1
    stem_indices = [int(k.split(".")[1]) for k in sd if k.startswith("mask_estimators.") and k.split(".")[1].isdigit()]
    if stem_indices:
        config["num_stems"] = max(stem_indices) + 1
    time_keys = [k for k in sd if k.startswith("layers.0.0.layers.")]
    if time_keys:
        config["time_transformer_depth"] = max(int(k.split(".")[4]) for k in time_keys) + 1
    freq_keys = [k for k in sd if k.startswith("layers.0.1.layers.")]
    if freq_keys:
        config["freq_transformer_depth"] = max(int(k.split(".")[4]) for k in freq_keys) + 1
    if "layers.0.0.layers.0.0.to_gates.weight" in sd:
        heads = int(sd["layers.0.0.layers.0.0.to_gates.weight"].shape[0])
        config["heads"] = heads
        if "layers.0.0.layers.0.0.to_qkv.weight" in sd and heads > 0:
            qkv_out = int(sd["layers.0.0.layers.0.0.to_qkv.weight"].shape[0])
            if qkv_out % (3 * heads) == 0:
                config["dim_head"] = qkv_out // (3 * heads)


def _mask_estimator_last_linear(sd: dict[str, torch.Tensor]) -> int | None:
    keys = [
        k for k in sd
        if k.startswith("mask_estimators.0.to_freqs.0.0.") and k.endswith(".weight")
    ]
    return max((int(k.split(".")[5]) for k in keys), default=None)


def _is_roformer_sep(separator: str) -> bool:
    return separator in ("melband", "roformer")


def _normalize_roformer_override(override: dict[str, Any] | None) -> dict[str, Any]:
    if not override:
        return {}
    out = dict(override)
    if "freqs_per_bands" in out and isinstance(out["freqs_per_bands"], list):
        out["freqs_per_bands"] = tuple(int(x) for x in out["freqs_per_bands"])
    if "linear_transformer_depth" in out and int(out["linear_transformer_depth"] or 0) > 0:
        raise ValueError(
            f"Unsupported RoFormer config linear_transformer_depth={out['linear_transformer_depth']} "
            "(vendored MelBandRoformer/BSRoformer supports linear_transformer_depth == 0 only)"
        )
    if "mlp_expansion_factor" in out and int(out["mlp_expansion_factor"]) != 4:
        raise ValueError(
            f"Unsupported RoFormer config mlp_expansion_factor={out['mlp_expansion_factor']} "
            "(vendored MaskEstimator uses mlp_expansion_factor == 4)"
        )
    for win_key in ("stft_window_fn", "multi_stft_window_fn"):
        if win_key in out and isinstance(out[win_key], str):
            if out[win_key] in ("hann_window", "torch.hann_window"):
                out[win_key] = torch.hann_window
            else:
                out.pop(win_key, None)
    return out


def infer_roformer_config(
    sd: dict[str, torch.Tensor],
    *,
    ckpt_name: str | None = None,
    config_override: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Auto-detect `'melband'` or `'bsroformer'` architecture and full constructor kwargs from `sd`."""
    arch = detect_roformer_arch(sd)
    norm_override = _normalize_roformer_override(config_override)
    band_keys = sorted(
        (int(k.split(".")[2]), k)
        for k in sd
        if k.startswith("band_split.to_features.") and k.endswith(".1.weight")
    )
    if arch == "bsroformer":
        config = dict(DEFAULT_BS_ROFORMER_CONFIG)
        _infer_shared_roformer_params(sd, config)
        if ckpt_name and ckpt_name in KNOWN_ROFORMER_OVERRIDES_BY_FILENAME:
            config.update(KNOWN_ROFORMER_OVERRIDES_BY_FILENAME[ckpt_name])
        if norm_override:
            config.update(norm_override)
        if not band_keys:
            raise ValueError("BS-RoFormer checkpoint has no band_split.to_features.*.1.weight tensors")
        total_in = sum(int(sd[k].shape[1]) for _, k in band_keys)
        # Support both n_fft=2048 (1025 bins) and n_fft=4096 (2049 bins), stereo or mono.
        matched = None
        for n_fft in (2048, 4096, 1024):
            f_bins = n_fft // 2 + 1
            if total_in == 4 * f_bins:
                matched = (n_fft, f_bins, True, 4)
                break
            if total_in == 2 * f_bins:
                matched = (n_fft, f_bins, False, 2)
                break
        if matched is None:
            raise ValueError(f"Unsupported BS-RoFormer band total_input={total_in}")
        n_fft, f_bins, is_stereo, divisor = matched
        config["stft_n_fft"] = n_fft
        config["stft_win_length"] = n_fft
        config["dim_freqs_in"] = f_bins
        config["stereo"] = is_stereo
        config["freqs_per_bands"] = tuple(int(sd[k].shape[1]) // divisor for _, k in band_keys)
        last_lin = _mask_estimator_last_linear(sd)
        if last_lin is not None:
            config["mask_estimator_depth"] = last_lin // 2 + 1
        if norm_override:
            config.update(norm_override)
        return "bsroformer", config

    # MelBandRoformer
    config = dict(DEFAULT_ROFORMER_CONFIG)
    _infer_shared_roformer_params(sd, config)
    if band_keys:
        config["num_bands"] = len(band_keys)
    last_lin = _mask_estimator_last_linear(sd)
    if last_lin is not None:
        config["mask_estimator_depth"] = last_lin // 2
    if ckpt_name and ckpt_name in KNOWN_ROFORMER_OVERRIDES_BY_FILENAME:
        config.update(KNOWN_ROFORMER_OVERRIDES_BY_FILENAME[ckpt_name])
    if norm_override:
        config.update(norm_override)
    # Auto-detect stereo/mono AND stft_n_fft (2048 vs 4096) by exact match across all mel-band input widths.
    if band_keys:
        from vendor.mel_band_roformer.mel_converter import librosa_mel_fn

        actual_widths = tuple(int(sd[k].shape[1]) for _, k in band_keys)
        cand_ffts: list[int] = [int(config["stft_n_fft"])]
        for f_try in (2048, 4096):
            if f_try not in cand_ffts:
                cand_ffts.append(f_try)
        for cand_fft in cand_ffts:
            mfb = librosa_mel_fn(sr=config["sample_rate"], n_fft=cand_fft, n_mels=config["num_bands"])
            mfb[0, 0] = 1.0
            mfb[-1, -1] = 1.0
            fb_counts = tuple(int(c) for c in (mfb > 0).sum(axis=1).tolist())
            stereo_widths = tuple(4 * c for c in fb_counts)
            mono_widths = tuple(2 * c for c in fb_counts)
            if actual_widths == stereo_widths or actual_widths == mono_widths:
                if "stereo" not in norm_override:
                    config["stereo"] = (actual_widths == stereo_widths)
                if cand_fft != int(config["stft_n_fft"]) and "stft_n_fft" not in norm_override:
                    config["stft_n_fft"] = cand_fft
                    config["stft_win_length"] = cand_fft
                    config["dim_freqs_in"] = cand_fft // 2 + 1
                    if "stft_hop_length" not in norm_override and cand_fft == 4096 and config["stft_hop_length"] == 441:
                        config["stft_hop_length"] = 882
                break
    return "melband", config


def load_vendored_roformer(
    ckpt_path: Path | None = None,
    *,
    device: torch.device,
    config_override: dict[str, Any] | Path | None = None,
) -> tuple[torch.nn.Module, str, dict[str, Any]]:
    """Auto-detect and load any Mel-Band RoFormer or BS-RoFormer checkpoint via vendored models."""
    from vendor.mel_band_roformer import BSRoformer, MelBandRoformer

    ckpt = ckpt_path or default_roformer_ckpt()
    if not ckpt.is_file():
        raise FileNotFoundError(f"Missing RoFormer checkpoint: {ckpt}")
    if isinstance(config_override, (str, Path)):
        cfg_ov: dict[str, Any] | None = load_roformer_config_file(Path(config_override))
    else:
        cfg_ov = config_override

    if ckpt.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file

        sd = load_file(str(ckpt))
    else:
        raw = torch.load(str(ckpt), map_location="cpu", weights_only=True)
        sd = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw

    arch, cfg = infer_roformer_config(sd, ckpt_name=ckpt.name, config_override=cfg_ov)
    cls = BSRoformer if arch == "bsroformer" else MelBandRoformer
    valid_params = set(inspect.signature(cls.__init__).parameters) - {"self"}
    filtered_cfg = {k: v for k, v in cfg.items() if k in valid_params}
    model = cls(**filtered_cfg).eval()
    model.load_state_dict(sd, strict=True)
    return model.to(device), arch, filtered_cfg


def load_vendored_melband_roformer(
    ckpt_path: Path | None = None,
    *,
    device: torch.device,
    config_override: dict[str, Any] | Path | None = None,
) -> torch.nn.Module:
    model, _arch, _cfg = load_vendored_roformer(ckpt_path, device=device, config_override=config_override)
    return model


@torch.no_grad()
def _run_roformer_on_device(
    wav_44k: torch.Tensor,
    device: torch.device,
    *,
    ckpt_path: Path | None = None,
    config_override: dict[str, Any] | Path | None = None,
    overlap: int = 2,
    stem_index: int = 0,
    batch_size: int | None = None,
) -> tuple[torch.Tensor, str, dict[str, Any], int]:
    model, arch, cfg = load_vendored_roformer(ckpt_path, device=device, config_override=config_override)
    num_stems = int(cfg.get("num_stems", 1))
    if not (0 <= int(stem_index) < num_stems):
        raise ValueError(f"stem_index={stem_index} out of range for checkpoint with num_stems={num_stems}")
    is_stereo = bool(cfg.get("stereo", True))
    eff_bsz = max(1, int(batch_size)) if batch_size is not None else (2 if device.type == "cuda" else 1)
    try:
        def _fwd_batch(batch_cpu: torch.Tensor) -> torch.Tensor:
            # batch_cpu: [B, 2, chunk]
            x_in = batch_cpu if is_stereo else batch_cpu.mean(dim=1, keepdim=True)
            out = model(x_in.to(device=device, dtype=torch.float32))
            if out.ndim == 4:
                # Multi-stem [B, num_stems, C, L]
                out = out[:, int(stem_index)]
            if not is_stereo and out.shape[1] == 1:
                out = out.repeat(1, 2, 1)
            return out.detach().to(device="cpu", dtype=torch.float32)

        if eff_bsz > 1:
            est = separate_waveform_ola(wav_44k, _fwd_batch, chunk=ROFORMER_CHUNK_SAMPLES, overlap=overlap, batch_size=eff_bsz)
        else:
            est = separate_waveform_ola(
                wav_44k, lambda part: _fwd_batch(part.unsqueeze(0))[0], chunk=ROFORMER_CHUNK_SAMPLES, overlap=overlap, batch_size=1
            )
        return est, arch, cfg, eff_bsz
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


@torch.no_grad()
def _run_hdemucs_vocals(wav_44k: torch.Tensor, device: torch.device) -> torch.Tensor:
    import torchaudio

    bundle = torchaudio.pipelines.HDEMUCS_HIGH_MUSDB_PLUS
    model = bundle.get_model().eval().to(device)
    try:
        sources = list(model.sources)
        voc_idx = sources.index("vocals")
        seg_len = int(round(10.0 * STEM_SR))
        step = int(round(seg_len * 0.75))
        orig_len = int(wav_44k.shape[1])

        def _norm_fwd(part_cpu: torch.Tensor) -> torch.Tensor:
            ref = part_cpu.mean(0)
            m = float(ref.mean().item())
            s = max(float(ref.std().item()), 1e-6)
            x = ((part_cpu - m) / s).unsqueeze(0).to(device=device, dtype=torch.float32)
            est = model(x)[0, voc_idx].detach().to(device="cpu", dtype=torch.float32) * s + m
            return est

        if orig_len <= seg_len:
            in_len = max(orig_len, 4410)
            padded = _pad_reflect_safe(wav_44k, 0, in_len - orig_len) if orig_len < in_len else wav_44k
            return _norm_fwd(padded)[:, :orig_len].contiguous()

        win = torch.hann_window(seg_len + 2, dtype=torch.float32)[1:-1]
        acc = torch.zeros_like(wav_44k, dtype=torch.float32)
        weight = torch.zeros(orig_len, dtype=torch.float32)
        for start in range(0, orig_len, step):
            part = wav_44k[:, start : start + seg_len]
            length = int(part.shape[1])
            if length < seg_len:
                part = _pad_reflect_safe(part, 0, seg_len - length)
            est = _norm_fwd(part)[:, :length]
            w = win[:length]
            acc[:, start : start + length] += est * w.unsqueeze(0)
            weight[start : start + length] += w
            if start + seg_len >= orig_len:
                break
        return (acc / weight.clamp(min=1e-8).unsqueeze(0)).contiguous()
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def separate_full_track_44k(
    mix_44k: np.ndarray,
    *,
    separator: str = "melband",
    device: torch.device | str | None = None,
    roformer_ckpt: Path | None = None,
    roformer_config: dict[str, Any] | Path | None = None,
    overlap: int = 2,
    stem_index: int = 0,
    batch_size: int | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None, dict[str, Any]]:
    """Separate full stereo `44.1 kHz` float32 track with exact float32 residual `inst = mix - vocals`."""
    mix = to_stereo_2d(mix_44k)
    if separator == "none":
        return None, None, {"separator": "none", "device": "none", "residual_max_abs": 0.0}

    run_dev = resolve_compute_device(device)
    mix_t = torch.from_numpy(mix)
    is_roformer = _is_roformer_sep(separator)
    if not is_roformer and separator != "hdemucs":
        raise ValueError(
            f"Unsupported separator {separator!r}; expected 'melband', 'roformer', 'hdemucs', or 'none'"
        )

    used_dev = run_dev
    used_arch = "hdemucs"
    used_cfg: dict[str, Any] = {}
    used_bsz = 1

    if is_roformer:
        try_bsz = max(1, int(batch_size)) if batch_size is not None else (2 if run_dev.type == "cuda" else 1)
        try:
            voc_t, used_arch, used_cfg, used_bsz = _run_roformer_on_device(
                mix_t,
                run_dev,
                ckpt_path=roformer_ckpt,
                config_override=roformer_config,
                overlap=overlap,
                stem_index=stem_index,
                batch_size=try_bsz,
            )
        except Exception as exc:
            if run_dev.type == "cuda" and _is_cuda_oom(exc):
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                freed_comfy = False
                if not _comfy_queue_busy():
                    _free_comfy_vram()
                    freed_comfy = True
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                if try_bsz > 1 or freed_comfy:
                    note_free = " after unloading idle :8188 VRAM" if freed_comfy else ""
                    print(
                        f"warning: CUDA OOM in {separator} (batch_size={try_bsz}); retrying CUDA at batch_size=1{note_free}",
                        file=sys.stderr,
                        flush=True,
                    )
                    try:
                        voc_t, used_arch, used_cfg, used_bsz = _run_roformer_on_device(
                            mix_t,
                            run_dev,
                            ckpt_path=roformer_ckpt,
                            config_override=roformer_config,
                            overlap=overlap,
                            stem_index=stem_index,
                            batch_size=1,
                        )
                    except Exception as exc2:
                        if _is_cuda_oom(exc2):
                            print(f"warning: CUDA OOM in {separator} at batch_size=1; retrying on CPU", file=sys.stderr, flush=True)
                            gc.collect()
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                            used_dev = torch.device("cpu")
                            voc_t, used_arch, used_cfg, used_bsz = _run_roformer_on_device(
                                mix_t,
                                used_dev,
                                ckpt_path=roformer_ckpt,
                                config_override=roformer_config,
                                overlap=overlap,
                                stem_index=stem_index,
                                batch_size=1,
                            )
                        else:
                            raise
                else:
                    print(f"warning: CUDA OOM in {separator}; retrying on CPU", file=sys.stderr, flush=True)
                    used_dev = torch.device("cpu")
                    voc_t, used_arch, used_cfg, used_bsz = _run_roformer_on_device(
                        mix_t,
                        used_dev,
                        ckpt_path=roformer_ckpt,
                        config_override=roformer_config,
                        overlap=overlap,
                        stem_index=stem_index,
                        batch_size=1,
                    )
            else:
                raise
    else:
        try:
            voc_t = _run_hdemucs_vocals(mix_t, run_dev)
        except Exception as exc:
            if run_dev.type == "cuda" and _is_cuda_oom(exc):
                print(f"warning: CUDA OOM in {separator}; retrying on CPU", file=sys.stderr, flush=True)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                used_dev = torch.device("cpu")
                voc_t = _run_hdemucs_vocals(mix_t, used_dev)
            else:
                raise

    vocals = np.ascontiguousarray(voc_t.numpy(), dtype=np.float32)
    inst = np.ascontiguousarray(mix - vocals, dtype=np.float32)
    residual_err = float(np.max(np.abs(mix - (vocals + inst)))) if mix.size else 0.0
    if not (np.isfinite(vocals).all() and np.isfinite(inst).all()):
        raise RuntimeError(f"{separator} produced non-finite samples")
    if residual_err >= 1e-6:
        raise RuntimeError(f"Exact residual check failed: max_abs={residual_err:.3e} >= 1e-6")

    info: dict[str, Any] = {
        "separator": separator,
        "device": str(used_dev),
        "residual_max_abs": residual_err,
    }
    if is_roformer:
        info["arch"] = used_arch
        info["checkpoint"] = (roformer_ckpt or default_roformer_ckpt()).name
        info["num_stems"] = int(used_cfg.get("num_stems", 1))
        info["stem_index"] = int(stem_index)
        info["inferred_dim"] = int(used_cfg.get("dim", 0))
        info["inferred_depth"] = int(used_cfg.get("depth", 0))
        info["stereo"] = bool(used_cfg.get("stereo", True))
        info["skip_connection"] = bool(used_cfg.get("skip_connection", False))
        info["batch_size"] = int(used_bsz)
    return vocals, inst, info


# ---------------------------------------------------------------------------
# Stage 3: Pure-DSP Loudness, Breath Valleys, Window Ranking, Chroma Key & BPM
# ---------------------------------------------------------------------------


def measure_gated_rms_dbfs(
    stereo_2d: np.ndarray,
    sr: int,
    *,
    block_s: float = 0.400,
    hop_s: float = 0.100,
    abs_gate_dbfs: float = -70.0,
    rel_gate_db: float = -10.0,
) -> dict[str, float]:
    """ITU-R BS.1770-style two-pass relative active loudness gating."""
    x = to_stereo_2d(stereo_2d).astype(np.float64)
    n = int(x.shape[1])
    if n == 0:
        return {"ungated_rms_dbfs": -120.0, "abs_gated_rms_dbfs": -120.0, "active_rms_dbfs": -120.0, "active_fraction": 0.0}

    ungated_p = float(np.mean(x ** 2))
    ungated_db = 10.0 * math.log10(max(ungated_p, 1e-12))

    win = max(1, int(round(block_s * sr)))
    hop = max(1, int(round(hop_s * sr)))
    if n < win:
        return {
            "ungated_rms_dbfs": round(ungated_db, 2),
            "abs_gated_rms_dbfs": round(ungated_db, 2),
            "active_rms_dbfs": round(ungated_db, 2),
            "active_fraction": 1.0 if ungated_db > abs_gate_dbfs else 0.0,
        }

    # Stereo block mean-square power via cumulative sum (O(N), zero copies).
    sq = np.mean(x ** 2, axis=0)
    csum = np.concatenate([[0.0], np.cumsum(sq)])
    starts = np.arange(0, n - win + 1, hop)
    block_p = (csum[starts + win] - csum[starts]) / float(win)
    block_db = 10.0 * np.log10(np.maximum(block_p, 1e-12))

    pass1 = block_p[block_db > abs_gate_dbfs]
    if pass1.size == 0:
        return {
            "ungated_rms_dbfs": round(ungated_db, 2),
            "abs_gated_rms_dbfs": round(abs_gate_dbfs, 2),
            "active_rms_dbfs": round(ungated_db, 2),
            "active_fraction": 0.0,
        }
    l0_db = 10.0 * math.log10(max(float(np.mean(pass1)), 1e-12))
    rel_thresh = max(abs_gate_dbfs, l0_db + rel_gate_db)
    pass2 = block_p[block_db > rel_thresh]
    active_p = float(np.mean(pass2)) if pass2.size else float(np.mean(pass1))
    active_db = 10.0 * math.log10(max(active_p, 1e-12))
    return {
        "ungated_rms_dbfs": round(ungated_db, 2),
        "abs_gated_rms_dbfs": round(l0_db, 2),
        "active_rms_dbfs": round(active_db, 2),
        "active_fraction": round(float(pass2.size) / float(len(block_p)), 4),
    }


def compute_track_gain_db(
    stereo_2d: np.ndarray,
    sr: int,
    *,
    target_rms_dbfs: float = -17.5,
    max_gain_db: float = 16.0,
    peak_ceiling_dbfs: float = -1.0,
    peak_percentile: float = 100.0,
    hard_peak_cap_dbfs: float = 6.0,
) -> tuple[float, dict[str, float]]:
    """Compute one track-wide constant scalar gain (clamped by `max_gain_db` and peak ceiling).

    When `peak_percentile < 100.0` (used for isolated vocal masters so a single climax shout does
    not pull every verse below H3's `-24 dBFS` floor), the soft peak ceiling uses that percentile
    while `hard_peak_cap_dbfs` guards extreme float32 peaks and `slice_exact_32k` enforces `<= 0.95`
    on every exported 32 kHz slice.
    """
    x = to_stereo_2d(stereo_2d)
    dc = x.mean(axis=1, keepdims=True)
    x_dc = x - dc
    stats = measure_gated_rms_dbfs(x_dc, sr)
    abs_x = np.abs(x_dc)
    true_peak = float(np.max(abs_x)) if abs_x.size else 0.0
    true_peak_db = 20.0 * math.log10(max(true_peak, 1e-12))
    pct = float(peak_percentile)
    if pct < 100.0 and abs_x.size:
        ref_peak = float(np.percentile(abs_x, pct))
    else:
        ref_peak = true_peak
    ref_peak_db = 20.0 * math.log10(max(ref_peak, 1e-12))

    raw_want_db = float(target_rms_dbfs) - stats["active_rms_dbfs"]
    peak_headroom_db = float(peak_ceiling_dbfs) - ref_peak_db
    if pct < 100.0:
        peak_headroom_db = min(peak_headroom_db, float(hard_peak_cap_dbfs) - true_peak_db)
    gain_db = min(raw_want_db, float(max_gain_db), peak_headroom_db)
    # Never boost near-silent tracks (> -60 dBFS floor required).
    if stats["active_rms_dbfs"] <= -60.0:
        gain_db = min(0.0, peak_headroom_db)

    out_stats = dict(stats)
    out_stats["raw_peak_dbfs"] = round(true_peak_db, 2)
    out_stats["peak_percentile"] = round(pct, 4)
    out_stats["applied_gain_db"] = round(gain_db, 2)
    out_stats["conditioned_active_rms_dbfs"] = round(stats["active_rms_dbfs"] + gain_db, 2)
    out_stats["conditioned_peak_dbfs"] = round(true_peak_db + gain_db, 2)
    return float(gain_db), out_stats


def apply_dc_and_gain(stereo_2d: np.ndarray, gain_db: float) -> np.ndarray:
    """Remove per-channel DC offset and apply one constant scalar gain (zero compression)."""
    x = to_stereo_2d(stereo_2d).astype(np.float32, copy=True)
    x -= x.mean(axis=1, keepdims=True)
    scale = float(10.0 ** (float(gain_db) / 20.0))
    return np.ascontiguousarray(x * scale, dtype=np.float32)


def compute_rms_envelope_db(
    stereo_2d: np.ndarray,
    sr: int,
    *,
    hop_s: float = 0.010,
    win_s: float = 0.025,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(times_s, rms_dbfs)` on a fine stereo RMS envelope (default `10 ms` hop)."""
    x = to_stereo_2d(stereo_2d).astype(np.float64)
    n = int(x.shape[1])
    hop = max(1, int(round(hop_s * sr)))
    win = max(1, int(round(win_s * sr)))
    if n < win:
        p = float(np.mean(x ** 2)) if n else 1e-12
        return np.array([0.0], dtype=np.float64), np.array([10.0 * math.log10(max(p, 1e-12))], dtype=np.float64)
    sq = np.mean(x ** 2, axis=0)
    csum = np.concatenate([[0.0], np.cumsum(sq)])
    starts = np.arange(0, n - win + 1, hop)
    p = (csum[starts + win] - csum[starts]) / float(win)
    db = 10.0 * np.log10(np.maximum(p, 1e-12))
    times = (starts + 0.5 * win) / float(sr)
    return times, db


def detect_breath_valleys(
    vocals_gained: np.ndarray,
    sr: int,
    *,
    hop_s: float = 0.010,
    min_gap_s: float = 0.250,
    min_phrase_s: float = 0.300,
    valley_offset_db: float = 26.0,
) -> dict[str, Any]:
    """Find `>= min_gap_s` vocal breath valleys & voiced phrase spans on a `10 ms` RMS envelope."""
    gated = measure_gated_rms_dbfs(vocals_gained, sr)
    active_db = gated["active_rms_dbfs"]
    # Relative threshold capped at -45 dBFS so it tracks both dense and airy stems cleanly.
    thresh_db = min(-45.0, active_db - float(valley_offset_db))
    times, env_db = compute_rms_envelope_db(vocals_gained, sr, hop_s=hop_s, win_s=0.025)
    dur_s = vocals_gained.shape[1] / float(sr)

    is_quiet = env_db < thresh_db
    valleys: list[dict[str, float]] = []
    i = 0
    m = len(is_quiet)
    while i < m:
        if not is_quiet[i]:
            i += 1
            continue
        j = i
        while j < m and is_quiet[j]:
            j += 1
        t0 = float(times[i])
        t1 = float(times[j - 1] + hop_s)
        if t1 - t0 >= min_gap_s:
            valleys.append({
                "start_s": round(t0, 3),
                "end_s": round(min(t1, dur_s), 3),
                "dur_s": round(min(t1, dur_s) - t0, 3),
                "min_db": round(float(np.min(env_db[i:j])), 2),
            })
        i = j

    # Voiced spans = complement of valleys (merging gaps < min_gap_s).
    phrases: list[dict[str, float]] = []
    cursor = 0.0
    for v in valleys:
        if v["start_s"] - cursor >= min_phrase_s:
            s0 = int(round(cursor * sr))
            s1 = int(round(v["start_s"] * sr))
            seg = vocals_gained[:, s0:s1]
            p_db = 10.0 * math.log10(max(float(np.mean(seg.astype(np.float64) ** 2)), 1e-12)) if seg.size else -120.0
            if p_db > thresh_db + 3.0:
                phrases.append({
                    "start_s": round(cursor, 3),
                    "end_s": round(v["start_s"], 3),
                    "dur_s": round(v["start_s"] - cursor, 3),
                    "rms_dbfs": round(p_db, 2),
                })
        cursor = v["end_s"]
    if dur_s - cursor >= min_phrase_s:
        s0 = int(round(cursor * sr))
        seg = vocals_gained[:, s0:]
        p_db = 10.0 * math.log10(max(float(np.mean(seg.astype(np.float64) ** 2)), 1e-12)) if seg.size else -120.0
        if p_db > thresh_db + 3.0:
            phrases.append({
                "start_s": round(cursor, 3),
                "end_s": round(dur_s, 3),
                "dur_s": round(dur_s - cursor, 3),
                "rms_dbfs": round(p_db, 2),
            })

    return {
        "active_vocal_rms_dbfs": active_db,
        "valley_threshold_dbfs": round(thresh_db, 2),
        "valleys": valleys,
        "phrases": phrases,
    }


def _band_power_cumsum(stereo_2d: np.ndarray, sr: int) -> tuple[float, np.ndarray, np.ndarray]:
    """Return `(frame_hop_s, csum_1_3k, csum_3_8k)` from one vectorized STFT for O(1) window honk queries."""
    mono = to_stereo_2d(stereo_2d).mean(axis=0).astype(np.float64)
    n_fft = 2048
    hop = 1024
    if mono.size < n_fft:
        mono = np.pad(mono, (0, n_fft - mono.size))
    freqs, _, Z = sp_signal.stft(mono, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    pwr = np.abs(Z) ** 2
    m_mid = (freqs >= 1000.0) & (freqs < 3000.0)
    m_air = (freqs >= 3000.0) & (freqs <= 8000.0)
    p_mid = np.sum(pwr[m_mid], axis=0)
    p_air = np.sum(pwr[m_air], axis=0)
    return (
        float(hop) / float(sr),
        np.concatenate([[0.0], np.cumsum(p_mid)]),
        np.concatenate([[0.0], np.cumsum(p_air)]),
    )


def rank_ref1_windows(
    vocals_gained: np.ndarray,
    inst_gained: np.ndarray | None,
    sr: int,
    *,
    durations: tuple[float, ...] = (4.50, 4.75, 8.00, 10.00),
    top_k: int = 5,
    mode: str = "mix",
) -> dict[str, list[dict[str, float]]]:
    """Rank `0.250 s`-aligned `<Audio 1>` windows for `mode='mix'` (voice+band) or `mode='vocals'` (solo voice).

    Penalizes `1–3 kHz` honk excess (`1–3k - 3–8k dB`) and mid-word chops at window start/end
    so `<Audio 1>` prefers balanced, phrase-complete spans over honky climaxes or clipped words.
    """
    if mode not in ("mix", "vocals"):
        raise ValueError(f"Unsupported rank_ref1_windows mode {mode!r}; expected 'mix' or 'vocals'")
    hop_s = 0.010
    _, v_db = compute_rms_envelope_db(vocals_gained, sr, hop_s=hop_s, win_s=0.025)
    if inst_gained is not None:
        _, i_db = compute_rms_envelope_db(inst_gained, sr, hop_s=hop_s, win_s=0.100)
        n_env = min(len(v_db), len(i_db))
        v_db = v_db[:n_env]
        i_db = i_db[:n_env]
        i_active = measure_gated_rms_dbfs(inst_gained, sr)["active_rms_dbfs"]
        i_floor = max(-34.0, i_active - 12.0)
    else:
        i_db = np.full_like(v_db, -120.0)
        n_env = len(v_db)
        i_active = -120.0
        i_floor = -34.0

    v_active = measure_gated_rms_dbfs(vocals_gained, sr)["active_rms_dbfs"]
    v_floor = max(-42.0, v_active - 16.0)
    honk_sig = vocals_gained if (mode == "vocals" or inst_gained is None) else (vocals_gained + inst_gained)
    stft_hop_s, csum_mid, csum_air = _band_power_cumsum(honk_sig, sr)
    n_stft = len(csum_mid) - 1

    dur_total = vocals_gained.shape[1] / float(sr)
    step_frames = int(round(FIVE_CLOCK_STEP_S / hop_s))  # 25 frames = 0.250 s
    results: dict[str, list[dict[str, float]]] = {}

    for dur in durations:
        w_frames = int(round(dur / hop_s))
        cands: list[dict[str, float]] = []
        max_start = dur_total - dur - 0.05
        n_steps = max(0, int(math.floor(max_start / FIVE_CLOCK_STEP_S)) + 1)
        for k in range(n_steps):
            st_s = round(k * FIVE_CLOCK_STEP_S, 3)
            f0 = k * step_frames
            f1 = f0 + w_frames
            if f1 > n_env:
                break
            v_seg = v_db[f0:f1]
            i_seg = i_db[f0:f1]
            voiced_ratio = float(np.mean(v_seg > v_floor))
            inst_ratio = float(np.mean(i_seg > i_floor)) if inst_gained is not None else 0.0
            v_p = 10.0 * math.log10(max(float(np.mean(10.0 ** (v_seg / 10.0))), 1e-12))
            i_p = 10.0 * math.log10(max(float(np.mean(10.0 ** (i_seg / 10.0))), 1e-12)) if inst_gained is not None else -120.0

            # Phrase-boundary cleanliness: reward quiet breath gaps at both start (100 ms) and end (150 ms).
            start_v = float(np.mean(v_seg[: min(10, len(v_seg))]))
            end_v = float(np.mean(v_seg[-min(15, len(v_seg)) :]))
            start_clean = max(0.0, min(1.0, (v_active - start_v) / 18.0))
            end_clean = max(0.0, min(1.0, (v_active - end_v) / 18.0))
            edge_clean = 0.45 * start_clean + 0.55 * end_clean

            # Spectral honk metric: 1–3 kHz minus 3–8 kHz dB (<= 3.5 dB ideal, >= 9.5 dB heavily penalized).
            s0 = min(n_stft - 1, max(0, int(round(st_s / stft_hop_s))))
            s1 = min(n_stft, max(s0 + 1, int(round((st_s + dur) / stft_hop_s))))
            mid_e = float(csum_mid[s1] - csum_mid[s0])
            air_e = float(csum_air[s1] - csum_air[s0])
            honk_db = 10.0 * math.log10(max(mid_e, 1e-12) / max(air_e, 1e-12))
            honk_score = max(0.0, min(1.0, (9.5 - honk_db) / 6.0))

            v_balance = max(0.0, min(1.0, (v_p - (v_active - 10.0)) / 12.0))
            if mode == "vocals":
                score = (
                    0.34 * min(voiced_ratio, 0.90) / 0.90
                    + 0.28 * honk_score
                    + 0.28 * edge_clean
                    + 0.10 * v_balance
                )
                if voiced_ratio < 0.45:
                    score *= 0.4
            else:
                score = (
                    0.25 * min(voiced_ratio, 0.90) / 0.90
                    + 0.23 * inst_ratio
                    + 0.22 * honk_score
                    + 0.22 * edge_clean
                    + 0.08 * v_balance
                )
                if voiced_ratio < 0.45 or inst_ratio < 0.65:
                    score *= 0.4

            cands.append({
                "start_s": st_s,
                "duration_s": round(dur, 3),
                "end_s": round(st_s + dur, 3),
                "score": round(score, 4),
                "voiced_ratio": round(voiced_ratio, 3),
                "inst_continuity": round(inst_ratio, 3),
                "edge_clean": round(edge_clean, 3),
                "honk_1_3k_vs_3_8k_db": round(honk_db, 2),
                "vocal_rms_dbfs": round(v_p, 2),
                "inst_rms_dbfs": round(i_p, 2),
            })

        # Non-maximum suppression: keep top_k separated by at least dur/2 so diverse sections surface.
        cands.sort(key=lambda r: r["score"], reverse=True)
        picked: list[dict[str, float]] = []
        min_sep = max(2.0, 0.5 * dur)
        for c in cands:
            if all(abs(c["start_s"] - p["start_s"]) >= min_sep for p in picked):
                picked.append(c)
                if len(picked) >= top_k:
                    break
        results[f"{dur:.2f}s"] = picked
    return results


def rank_source_windows(
    vocals_gained: np.ndarray,
    inst_gained: np.ndarray,
    sr: int,
    *,
    lengths: tuple[int, ...] = (192, 243),
    top_k: int = 8,
) -> dict[str, list[dict[str, float]]]:
    """Rank `0.250 s`-aligned `39 + 51m` cover windows with `0.25–0.50 s` pre-roll & non-chopped endings."""
    hop_s = 0.010
    _, v_db = compute_rms_envelope_db(vocals_gained, sr, hop_s=hop_s, win_s=0.025)
    _, i_db = compute_rms_envelope_db(inst_gained, sr, hop_s=hop_s, win_s=0.100)
    n_env = min(len(v_db), len(i_db))
    v_db = v_db[:n_env]
    i_db = i_db[:n_env]

    v_active = measure_gated_rms_dbfs(vocals_gained, sr)["active_rms_dbfs"]
    v_voiced_thresh = max(-42.0, v_active - 16.0)
    v_quiet_thresh = min(-40.0, v_active - 20.0)

    dur_total = vocals_gained.shape[1] / float(sr)
    step_frames = int(round(FIVE_CLOCK_STEP_S / hop_s))  # 25 frames = 0.250 s
    results: dict[str, list[dict[str, float]]] = {}

    for length in lengths:
        if not h3_rules.on_both_clocks(int(length)):
            raise ValueError(f"Window length {length} is not on 39 + 51m dual-clock grid")
        dur = float(length) / float(ar.VIDEO_FPS)
        w_frames = int(round(dur / hop_s))
        cands: list[dict[str, float]] = []
        max_start = dur_total - dur - 0.05
        n_steps = max(0, int(math.floor(max_start / FIVE_CLOCK_STEP_S)) + 1)

        for k in range(n_steps):
            st_s = round(k * FIVE_CLOCK_STEP_S, 3)
            f0 = k * step_frames
            f1 = f0 + w_frames
            if f1 > n_env:
                break
            v_seg = v_db[f0:f1]
            voiced_mask = v_seg > v_voiced_thresh
            voiced_ratio = float(np.mean(voiced_mask))
            if voiced_ratio < 0.25:
                continue

            # Measure opening pre-roll (seconds until first voiced frame).
            voiced_idx = np.flatnonzero(voiced_mask)
            preroll_s = float(voiced_idx[0]) * hop_s if voiced_idx.size else dur
            # Measure trailing rest (seconds from last voiced frame to window end).
            tail_rest_s = float(w_frames - 1 - voiced_idx[-1]) * hop_s if voiced_idx.size else dur

            # Ideal pre-roll: 0.250..0.600 s; penalize < 0.15 s (onset clipped!) or > 1.5 s (dead open).
            if 0.20 <= preroll_s <= 0.65:
                preroll_score = 1.0
            elif 0.12 <= preroll_s < 0.20:
                preroll_score = 0.5
            elif 0.65 < preroll_s <= 1.25:
                preroll_score = 0.7
            else:
                preroll_score = 0.1

            # Ideal tail: ends in a breath rest (>= 0.15 s) and final 125 ms is quiet.
            tail_125_db = float(np.mean(v_seg[-13:]))
            if tail_rest_s >= 0.20 and tail_125_db < v_quiet_thresh:
                tail_score = 1.0
            elif tail_rest_s >= 0.12 or tail_125_db < v_quiet_thresh + 4.0:
                tail_score = 0.6
            else:
                tail_score = 0.05  # likely chops mid-syllable!

            # Sweet spot for voiced density in an 8-10s cover clip: 0.45..0.85.
            if 0.45 <= voiced_ratio <= 0.85:
                density_score = 1.0
            else:
                density_score = max(0.2, 1.0 - abs(voiced_ratio - 0.65) * 1.5)

            v_p = 10.0 * math.log10(max(float(np.mean(10.0 ** (v_seg / 10.0))), 1e-12))
            score = 0.35 * preroll_score + 0.35 * tail_score + 0.30 * density_score
            cands.append({
                "length_frames": int(length),
                "start_s": st_s,
                "duration_s": round(dur, 4),
                "end_s": round(st_s + dur, 4),
                "score": round(score, 4),
                "preroll_s": round(preroll_s, 3),
                "tail_rest_s": round(tail_rest_s, 3),
                "tail_125ms_db": round(tail_125_db, 2),
                "voiced_ratio": round(voiced_ratio, 3),
                "vocal_rms_dbfs": round(v_p, 2),
            })

        cands.sort(key=lambda r: r["score"], reverse=True)
        picked: list[dict[str, float]] = []
        min_sep = max(3.0, 0.5 * dur)
        for c in cands:
            if all(abs(c["start_s"] - p["start_s"]) >= min_sep for p in picked):
                picked.append(c)
                if len(picked) >= top_k:
                    break
        results[f"{length}f"] = picked
    return results


def _stft_chroma(stereo_2d: np.ndarray, sr: int = STEM_SR, *, fmin: float = 65.4, fmax: float = 2093.0) -> np.ndarray:
    """Narrow-bin `n_fft=8192` STFT pitch-class chroma (`[12]`, L2-normalized, zero YIN)."""
    mono = to_stereo_2d(stereo_2d).mean(axis=0).astype(np.float64)
    n_fft = 8192
    hop = 2048
    if mono.size < n_fft:
        mono = np.pad(mono, (0, n_fft - mono.size))
    freqs, _, Z = sp_signal.stft(mono, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    mag = np.abs(Z)
    # Gate out near-silent frames (keep frames in top 80% of energy above floor).
    frame_e = np.sum(mag ** 2, axis=0)
    if frame_e.size and float(np.max(frame_e)) > 0:
        keep = frame_e >= float(np.percentile(frame_e, 25))
        mag = mag[:, keep]
    spec = np.mean(mag, axis=1)

    mask = (freqs >= fmin) & (freqs <= fmax)
    f_sel = freqs[mask]
    s_sel = spec[mask]
    midi = 69.0 + 12.0 * np.log2(np.maximum(f_sel, 1e-6) / 440.0)
    pc_float = np.mod(midi, 12.0)

    chroma = np.zeros(12, dtype=np.float64)
    for pc in range(12):
        # Circular distance on pitch-class circle (Gaussian width 0.25 semitones).
        d = np.abs(pc_float - pc)
        d = np.minimum(d, 12.0 - d)
        w = np.exp(-0.5 * (d / 0.25) ** 2)
        chroma[pc] = float(np.sum(s_sel * w))
    norm = float(np.linalg.norm(chroma))
    return chroma / norm if norm > 1e-12 else chroma


def _rank_ks_keys(chroma: np.ndarray, top_k: int = 3) -> list[dict[str, Any]]:
    c = chroma - float(np.mean(chroma))
    c_norm = float(np.linalg.norm(c))
    if c_norm < 1e-12:
        return [{"key": "unknown", "tonic_pc": 0, "mode": "unknown", "corr": 0.0}]
    scored: list[dict[str, Any]] = []
    for mode, prof in (("major", _KS_MAJOR), ("minor", _KS_MINOR)):
        for shift in range(12):
            p = np.roll(prof, shift)
            p_z = p - float(np.mean(p))
            r = float(np.dot(c, p_z) / (c_norm * float(np.linalg.norm(p_z)) + 1e-12))
            scored.append({
                "key": f"{_NOTE_NAMES[shift]} {mode}",
                "tonic_pc": shift,
                "mode": mode,
                "corr": round(r, 4),
            })
    scored.sort(key=lambda item: item["corr"], reverse=True)
    return scored[:top_k]


def _estimate_bpm_flux(stereo_2d: np.ndarray, sr: int = STEM_SR) -> dict[str, Any]:
    """Spectral-flux onset autocorrelation BPM estimator over `[60, 180]` BPM."""
    mono = to_stereo_2d(stereo_2d).mean(axis=0).astype(np.float64)
    # Downsample to ~22 kHz equivalent step via n_fft=2048, hop=512 (~86.13 Hz onset rate).
    n_fft = 2048
    hop = 512
    if mono.size < n_fft * 4:
        return {"bpm": None, "candidates": []}
    _, _, Z = sp_signal.stft(mono, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    mag = np.log1p(10.0 * np.abs(Z))
    flux = np.maximum(0.0, np.diff(mag, axis=1)).sum(axis=0)
    flux -= np.mean(flux)
    if float(np.std(flux)) < 1e-8:
        return {"bpm": None, "candidates": []}

    onset_rate = float(sr) / float(hop)
    ac = sp_signal.correlate(flux, flux, mode="full")[len(flux) - 1 :]
    if ac[0] > 0:
        ac = ac / ac[0]

    min_lag = max(1, int(round(onset_rate * 60.0 / 185.0)))
    max_lag = min(len(ac) - 1, int(round(onset_rate * 60.0 / 58.0)))
    if max_lag <= min_lag + 2:
        return {"bpm": None, "candidates": []}

    lags = np.arange(min_lag, max_lag + 1)
    bpms = 60.0 * onset_rate / lags
    # Mild log-normal prior centered at 115 BPM (Ellis 2007 style) to break 2x/0.5x ties gently.
    prior = np.exp(-0.5 * (np.log2(bpms / 115.0) / 0.85) ** 2)
    weighted = ac[lags] * (0.75 + 0.25 * prior)

    peaks, _ = sp_signal.find_peaks(weighted, distance=max(2, int(round(0.08 * onset_rate))))
    if peaks.size == 0:
        best_i = int(np.argmax(weighted))
        peaks = np.array([best_i])
    order = peaks[np.argsort(weighted[peaks])[::-1]]
    cands = []
    for idx in order[:4]:
        lag = int(lags[idx])
        cands.append({
            "bpm": round(60.0 * onset_rate / lag, 2),
            "strength": round(float(ac[lag]), 4),
        })
    return {"bpm": cands[0]["bpm"] if cands else None, "candidates": cands}


def estimate_key_and_bpm(
    inst_44k: np.ndarray | None,
    vocals_44k: np.ndarray | None,
    mix_44k: np.ndarray,
    *,
    sr: int = STEM_SR,
) -> dict[str, Any]:
    """Empirical STFT chroma key/tonic + spectral-flux BPM estimation (zero YIN)."""
    mix_chroma = _stft_chroma(mix_44k, sr)
    inst_chroma = _stft_chroma(inst_44k, sr) if inst_44k is not None else mix_chroma
    voc_chroma = _stft_chroma(vocals_44k, sr) if vocals_44k is not None else mix_chroma
    # Weighted consensus (harmonic accompaniment 0.65 + vocals 0.35).
    combined = 0.65 * inst_chroma + 0.35 * voc_chroma
    cn = float(np.linalg.norm(combined))
    combined = combined / cn if cn > 1e-12 else combined

    top_inst = _rank_ks_keys(inst_chroma, top_k=3)
    top_voc = _rank_ks_keys(voc_chroma, top_k=3)
    top_comb = _rank_ks_keys(combined, top_k=3)
    bpm_src = inst_44k if inst_44k is not None else mix_44k
    bpm_info = _estimate_bpm_flux(bpm_src, sr)

    return {
        "consensus": top_comb[0],
        "consensus_top3": top_comb,
        "inst_top3": top_inst,
        "vocals_top3": top_voc,
        "chroma_12_consensus": {n: round(float(v), 4) for n, v in zip(_NOTE_NAMES, combined)},
        "bpm": bpm_info["bpm"],
        "bpm_candidates": bpm_info["candidates"],
    }


def _blended_window_chroma(
    primary_44k: np.ndarray,
    *,
    inst_44k: np.ndarray | None = None,
    vocals_44k: np.ndarray | None = None,
    sr: int = STEM_SR,
) -> np.ndarray:
    """Symmetric `0.65 * inst + 0.35 * vocals` STFT chroma when both stems exist, else `_stft_chroma(primary)`."""
    if inst_44k is not None and vocals_44k is not None:
        c = 0.65 * _stft_chroma(inst_44k, sr) + 0.35 * _stft_chroma(vocals_44k, sr)
        n = float(np.linalg.norm(c))
        return c / n if n > 1e-12 else c
    return _stft_chroma(primary_44k, sr)


def estimate_window_chroma_shift(
    src_seg_44k: np.ndarray,
    tgt_seg_44k: np.ndarray,
    *,
    src_inst_seg_44k: np.ndarray | None = None,
    src_vocals_seg_44k: np.ndarray | None = None,
    tgt_inst_seg_44k: np.ndarray | None = None,
    tgt_vocals_seg_44k: np.ndarray | None = None,
    sr: int = STEM_SR,
    max_abs_st: int = 5,
    shift_penalty: float = 0.004,
) -> dict[str, Any]:
    """Rank semitone shifts by direct circular STFT chroma overlap between exact source and target slices.

    Uses the symmetric `0.65 * inst + 0.35 * vocals` blend on both windows whenever separated stems
    are supplied, falling back to `src_seg_44k` / `tgt_seg_44k` mixes otherwise.
    """
    c_src = _blended_window_chroma(src_seg_44k, inst_44k=src_inst_seg_44k, vocals_44k=src_vocals_seg_44k, sr=sr)
    c_tgt = _blended_window_chroma(tgt_seg_44k, inst_44k=tgt_inst_seg_44k, vocals_44k=tgt_vocals_seg_44k, sr=sr)
    used_symmetric = (
        src_inst_seg_44k is not None
        and src_vocals_seg_44k is not None
        and tgt_inst_seg_44k is not None
        and tgt_vocals_seg_44k is not None
    )
    rows: list[dict[str, Any]] = []
    lim = max(0, min(6, int(max_abs_st)))
    for k in range(-lim, lim + 1):
        ov = float(np.dot(np.roll(c_src, k), c_tgt))
        adj = ov - float(shift_penalty) * abs(k)
        rows.append({"shift_st": k, "overlap": round(ov, 4), "adjusted": round(adj, 4)})
    rows.sort(key=lambda r: r["adjusted"], reverse=True)
    best = rows[0]
    zero_ov = next(r["overlap"] for r in rows if r["shift_st"] == 0)
    return {
        "recommended_st": int(best["shift_st"]),
        "best_overlap": best["overlap"],
        "zero_shift_overlap": zero_ov,
        "symmetric_stem_blend": used_symmetric,
        "top5": rows[:5],
        "src_window_top_notes": [
            (n, round(float(v), 3))
            for n, v in sorted(zip(_NOTE_NAMES, c_src), key=lambda kv: -kv[1])[:5]
        ],
        "tgt_window_top_notes": [
            (n, round(float(v), 3))
            for n, v in sorted(zip(_NOTE_NAMES, c_tgt), key=lambda kv: -kv[1])[:5]
        ],
    }


def recommended_semitone_shifts(src_key: dict[str, Any], tgt_key: dict[str, Any]) -> dict[str, Any]:
    """Return shortest circular semitone deltas (`[-6, +6]`) aligning source tonic & relative major/minor."""
    s_pc = int(src_key.get("tonic_pc", 0))
    t_pc = int(tgt_key.get("tonic_pc", 0))
    s_mode = str(src_key.get("mode", "major"))
    t_mode = str(tgt_key.get("mode", "major"))

    def _wrap(delta: int) -> int:
        d = (delta + 6) % 12 - 6
        return d

    direct_st = _wrap(t_pc - s_pc)
    # Relative key: major <-> relative minor (-3 st); minor <-> relative major (+3 st).
    t_rel_pc = (t_pc - 3) % 12 if t_mode == "major" else (t_pc + 3) % 12
    t_rel_mode = "minor" if t_mode == "major" else "major"
    relative_st = _wrap(t_rel_pc - s_pc)

    if s_mode == t_mode:
        preferred = direct_st
        reason = f"same mode ({s_mode}): direct tonic match {src_key.get('key')} -> {tgt_key.get('key')}"
    else:
        preferred = relative_st
        reason = (
            f"cross-mode ({s_mode} -> {t_mode}): relative scale match "
            f"{src_key.get('key')} -> {_NOTE_NAMES[t_rel_pc]} {t_rel_mode} (shared notes with {tgt_key.get('key')})"
        )
    return {
        "source_key": src_key.get("key"),
        "target_key": tgt_key.get("key"),
        "direct_tonic_st": direct_st,
        "relative_scale_st": relative_st,
        "recommended_st": preferred,
        "reason": reason,
    }


# ---------------------------------------------------------------------------
# Stage 4 & 5: Optional Guide Filters, Exact 32 kHz Slicing & Preflight Gate
# ---------------------------------------------------------------------------


def apply_high_shelf(
    stereo_2d: np.ndarray,
    sr: int,
    *,
    cutoff_hz: float,
    gain_db: float = -9.0,
) -> np.ndarray:
    """Zero-phase RBJ high-shelf filter (opt-in ONLY for discarded source melody guides)."""
    x = to_stereo_2d(stereo_2d).astype(np.float64)
    if cutoff_hz <= 0.0 or abs(gain_db) < 1e-3:
        return np.ascontiguousarray(x, dtype=np.float32)
    nyq = 0.5 * float(sr)
    fc = min(max(float(cutoff_hz), 100.0), nyq * 0.90)
    # Half gain per pass because filtfilt applies H(z) forward and backward (2x gain in dB).
    A = 10.0 ** (float(gain_db) / 80.0)
    w0 = 2.0 * math.pi * fc / float(sr)
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    # Shelf slope S = 0.707 (gentle Butterworth-like transition).
    alpha = sin_w0 / 2.0 * math.sqrt((A + 1.0 / A) * (1.0 / 0.707 - 1.0) + 2.0)
    two_sqrt_a_alpha = 2.0 * math.sqrt(A) * alpha
    b0 = A * ((A + 1.0) + (A - 1.0) * cos_w0 + two_sqrt_a_alpha)
    b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cos_w0)
    b2 = A * ((A + 1.0) + (A - 1.0) * cos_w0 - two_sqrt_a_alpha)
    a0 = (A + 1.0) - (A - 1.0) * cos_w0 + two_sqrt_a_alpha
    a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cos_w0)
    a2 = (A + 1.0) - (A - 1.0) * cos_w0 - two_sqrt_a_alpha
    b = np.array([b0 / a0, b1 / a0, b2 / a0], dtype=np.float64)
    a = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float64)
    out = np.stack([sp_signal.filtfilt(b, a, x[0]), sp_signal.filtfilt(b, a, x[1])], axis=0)
    return np.ascontiguousarray(out, dtype=np.float32)


def pitch_shift_rubberband_44k(
    wav_44k: np.ndarray,
    semitones: float,
    *,
    sr: int = STEM_SR,
    start_s: float = 0.0,
    dur_s: float | None = None,
    pad_s: float = 1.0,
    preserve_formant: bool = True,
) -> np.ndarray:
    """Pitch-shift a `44.1 kHz` float32 slice via `ffmpeg` `rubberband` (`channels=together:pitchq=quality`).

    Pads `±pad_s` of source context around the target window so RubberBand's analysis window
    never produces edge artifacts, then returns the exact trimmed `44.1 kHz` stereo slice.
    """
    x = to_stereo_2d(wav_44k)
    total_n = int(x.shape[1])
    s0 = int(round(start_s * sr))
    n_want = int(round(dur_s * sr)) if dur_s is not None else (total_n - s0)
    if abs(semitones) < 1e-6:
        return np.ascontiguousarray(x[:, s0 : s0 + n_want], dtype=np.float32)

    pad_n = int(round(pad_s * sr))
    ctx_start = max(0, s0 - pad_n)
    ctx_end = min(total_n, s0 + n_want + pad_n)
    left_pad_actual = s0 - ctx_start
    ctx = np.ascontiguousarray(x[:, ctx_start:ctx_end].T, dtype=np.float32)

    pitch_ratio = 2.0 ** (float(semitones) / 12.0)
    formant_opt = "preserved" if preserve_formant else "shifted"
    af = f"rubberband=pitch={pitch_ratio:.8f}:channels=together:pitchq=quality:formant={formant_opt}"
    proc = subprocess.run(
        [
            "ffmpeg", "-v", "error",
            "-f", "f32le", "-ar", str(int(sr)), "-ac", "2", "-i", "pipe:0",
            "-af", af,
            "-f", "f32le", "-ar", str(int(sr)), "-ac", "2", "pipe:1",
        ],
        input=ctx.tobytes(),
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg rubberband failed: {proc.stderr.decode(errors='replace')}")
    shifted = np.frombuffer(proc.stdout, dtype=np.float32).copy().reshape(-1, 2).T
    if shifted.shape[1] < left_pad_actual + n_want:
        deficit = left_pad_actual + n_want - shifted.shape[1]
        shifted = np.pad(shifted, ((0, 0), (0, deficit)), mode="constant")
    return np.ascontiguousarray(shifted[:, left_pad_actual : left_pad_actual + n_want], dtype=np.float32)


def slice_exact_32k(
    wav_32k: np.ndarray,
    start_s: float,
    dur_s: float,
    *,
    fade_ms: float = 15.0,
    peak_ceiling: float = 0.95,
) -> np.ndarray:
    """Slice exact `32,000 Hz` integer samples (`n % 800 == 0`) with DC removal and micro-fade."""
    x = to_stereo_2d(wav_32k)
    s0 = int(round(float(start_s) * H3_SR))
    n = int(round(float(dur_s) * H3_SR))
    if n <= 0 or (n % H3_HOP) != 0:
        raise ValueError(
            f"Slice duration {dur_s}s ({n} samples @ {H3_SR} Hz) is not an exact multiple of {H3_HOP} hop"
        )
    if s0 < 0 or s0 + n > int(x.shape[1]):
        raise ValueError(
            f"Slice [{start_s:.3f}s .. {start_s + dur_s:.3f}s] ({s0}..{s0 + n}) out of range (len={x.shape[1]})"
        )
    seg = x[:, s0 : s0 + n].astype(np.float32, copy=True)
    seg -= seg.mean(axis=1, keepdims=True)

    pk = float(np.max(np.abs(seg))) if seg.size else 0.0
    if pk > peak_ceiling:
        seg *= float(peak_ceiling) / pk

    fade = min(int(round(fade_ms * H3_SR / 1000.0)), n // 4)
    if fade > 1:
        ramp = (0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, fade, dtype=np.float32)))[None, :]
        seg[:, :fade] *= ramp
        seg[:, -fade:] *= ramp[:, ::-1]

    if not np.isfinite(seg).all():
        raise RuntimeError("Non-finite samples after 32 kHz slicing")
    return np.ascontiguousarray(seg, dtype=np.float32)


def preflight_slice(
    wav_path: Path,
    *,
    role: str,
    length: int | None = None,
    other_ref_durs: list[float] | None = None,
) -> dict[str, Any]:
    """Run `bench/preflight_audio.py::audit_raw_target` in-process on a prepared 32 kHz slice."""
    import preflight_audio as pa

    rep = pa.audit_raw_target(
        str(wav_path),
        role=role,
        start_s=0.0,
        duration_s=None,
        length=length,
        other_ref_durs=list(other_ref_durs or []),
        volume_db=0.0,
    )
    findings = rep.get("findings") or []
    fails = [f for f in findings if f.get("level") == "FAIL"]
    warns = [f for f in findings if f.get("level") == "WARN"]
    row = (rep.get("rows") or [{}])[0]
    return {
        "verdict": "FAIL" if fails else ("WARN" if warns else "PASS"),
        "rms_dbfs": row.get("rms_dbfs"),
        "peak_dbfs": row.get("peak_dbfs"),
        "crest_db": row.get("crest_db"),
        "flatness_1k_4k": row.get("flatness_1k_4k"),
        "air_3k_8k_db": row.get("air_3k_8k_db"),
        "lr_mid": row.get("lr_mid"),
        "lr_high": row.get("lr_high"),
        "clipped": row.get("clipped"),
        "fails": fails,
        "warns": warns,
    }


def prepare_track(
    source: str | Path,
    *,
    cache_root: Path | None = None,
    slug: str | None = None,
    separator: str = "melband",
    device: str | None = None,
    roformer_ckpt: Path | None = None,
    roformer_config: dict[str, Any] | Path | None = None,
    stem_index: int = 0,
    batch_size: int | None = None,
    target_rms_dbfs: float = -17.5,
    vocal_target_rms_dbfs: float = -16.0,
    vocal_peak_percentile: float = 99.99,
    max_gain_db: float = 16.0,
    peak_ceiling_dbfs: float = -1.0,
    force: bool = False,
) -> dict[str, Any]:
    """Ingest, separate (`44.1 kHz`), condition (BS.1770 relative gate), resample once to `32 kHz`, and analyze."""
    src_path = resolve_source_path(source)
    track_slug = slugify(slug or src_path.stem)
    root = (cache_root or default_prep_cache_root()) / track_slug
    root.mkdir(parents=True, exist_ok=True)
    meta_path = root / "track_analysis.json"

    mix_44k_p = root / "mix_44k_f32.wav"
    voc_44k_p = root / "vocals_44k_f32.wav"
    inst_44k_p = root / "inst_44k_f32.wav"
    mix_32k_p = root / "mix_32k_f32.wav"
    voc_32k_p = root / "vocals_32k_f32.wav"
    inst_32k_p = root / "inst_32k_f32.wav"

    src_sha = sha256_file(src_path)
    want_sep_family = "roformer" if _is_roformer_sep(separator) else separator
    want_ckpt_name = (roformer_ckpt or default_roformer_ckpt()).name if _is_roformer_sep(separator) else None
    if not force and meta_path.is_file() and mix_32k_p.is_file():
        cached = json.loads(meta_path.read_text())
        cached_sep = cached.get("separation", {})
        cached_sep_raw = str(cached_sep.get("separator", ""))
        cached_sep_family = "roformer" if _is_roformer_sep(cached_sep_raw) else cached_sep_raw
        cached_cond = cached.get("conditioning", {})
        roformer_match = (
            (not _is_roformer_sep(separator))
            or (
                cached_sep.get("checkpoint") == want_ckpt_name
                and "stem_index" in cached_sep
                and int(cached_sep["stem_index"]) == int(stem_index)
            )
        )
        # Treat missing conditioning keys in older cache files as cache misses (never silently reuse stale gains).
        want_cond = {
            "target_rms_dbfs": float(target_rms_dbfs),
            "vocal_target_rms_dbfs": float(vocal_target_rms_dbfs),
            "vocal_peak_percentile": float(vocal_peak_percentile),
            "max_gain_db": float(max_gain_db),
            "peak_ceiling_dbfs": float(peak_ceiling_dbfs),
        }
        cond_match = all(
            (k in cached_cond) and (cached_cond[k] is not None) and abs(float(cached_cond[k]) - v) < 1e-6
            for k, v in want_cond.items()
        )
        if (
            cached.get("ingest", {}).get("sha256") == src_sha
            and cached_sep_family == want_sep_family
            and roformer_match
            and cond_match
            and (separator == "none" or (voc_32k_p.is_file() and inst_32k_p.is_file() and voc_44k_p.is_file()))
            and (separator == "none" or "candidate_ref1_vocal_windows" in cached)
        ):
            cached["cache_dir"] = str(root)
            cached["reused_cache"] = True
            has_stems = voc_44k_p.is_file() and inst_44k_p.is_file()
            cached["masters"] = {
                "mix_44k": str(mix_44k_p),
                "vocals_44k": str(voc_44k_p) if has_stems else None,
                "inst_44k": str(inst_44k_p) if has_stems else None,
                "mix_32k": str(mix_32k_p),
                "vocals_32k": str(voc_32k_p) if has_stems else None,
                "inst_32k": str(inst_32k_p) if has_stems else None,
            }
            return cached

    # Stage 1: Lossless float32 decode + resample to 44.1 kHz only for RoFormer separation when needed
    raw_native, ingest_meta = decode_audio_f32(src_path)
    src_sr = int(ingest_meta["src_sample_rate"])
    mix_44k_raw = resample_stereo_f32(raw_native, src_sr, STEM_SR) if src_sr != STEM_SR else raw_native

    # Stage 2: Full-song stereo 44.1 kHz separation with exact residual complement
    voc_44k_raw, inst_44k_raw, sep_info = separate_full_track_44k(
        mix_44k_raw,
        separator=separator,
        device=device,
        roformer_ckpt=roformer_ckpt,
        roformer_config=roformer_config,
        stem_index=stem_index,
        batch_size=batch_size,
    )

    # Stage 3 & 4: Track-wide BS.1770 relative active gating + single scalar gain (zero per-window pumping).
    # Condition `mix_32k` directly from `raw_native` so `48 kHz` sources resample ONCE (`48 -> 32 kHz`),
    # never twice (`48 -> 44.1 -> 32 kHz`).
    mix_gain_db, mix_gain_stats = compute_track_gain_db(
        raw_native, src_sr, target_rms_dbfs=target_rms_dbfs, max_gain_db=max_gain_db, peak_ceiling_dbfs=peak_ceiling_dbfs
    )
    mix_native_cond = apply_dc_and_gain(raw_native, mix_gain_db)
    mix_44k_cond = apply_dc_and_gain(mix_44k_raw, mix_gain_db) if src_sr != STEM_SR else mix_native_cond
    write_wav_f32(mix_44k_p, mix_44k_cond, STEM_SR)
    mix_32k = resample_stereo_f32(mix_native_cond, src_sr, H3_SR) if src_sr != H3_SR else mix_native_cond
    write_wav_f32(mix_32k_p, mix_32k, H3_SR)

    voc_gain_stats: dict[str, float] | None = None
    inst_gain_stats: dict[str, float] | None = None
    voc_44k_cond: np.ndarray | None = None
    inst_44k_cond: np.ndarray | None = None

    if voc_44k_raw is not None and inst_44k_raw is not None:
        voc_gain_db, voc_gain_stats = compute_track_gain_db(
            voc_44k_raw,
            STEM_SR,
            target_rms_dbfs=vocal_target_rms_dbfs,
            max_gain_db=max_gain_db,
            peak_ceiling_dbfs=peak_ceiling_dbfs,
            peak_percentile=vocal_peak_percentile,
        )
        # Apply mix's own gain to `inst` so `inst` retains natural balance relative to `mix`,
        # while `vocals` gets its own active-gated gain with soft outlier peak budget (per-slice
        # peak cap in `slice_exact_32k` still guards climax slices <= 0.95).
        voc_44k_cond = apply_dc_and_gain(voc_44k_raw, voc_gain_db)
        inst_44k_cond = apply_dc_and_gain(inst_44k_raw, mix_gain_db)
        inst_gain_stats = measure_gated_rms_dbfs(inst_44k_cond, STEM_SR)
        inst_gain_stats["applied_gain_db"] = round(mix_gain_db, 2)

        write_wav_f32(voc_44k_p, voc_44k_cond, STEM_SR)
        write_wav_f32(inst_44k_p, inst_44k_cond, STEM_SR)
        write_wav_f32(voc_32k_p, resample_stereo_f32(voc_44k_cond, STEM_SR, H3_SR), H3_SR)
        write_wav_f32(inst_32k_p, resample_stereo_f32(inst_44k_cond, STEM_SR, H3_SR), H3_SR)

    # Pure-DSP musical analysis on conditioned 44.1 kHz tracks
    key_bpm = estimate_key_and_bpm(inst_44k_cond, voc_44k_cond, mix_44k_cond, sr=STEM_SR)
    valleys_info = detect_breath_valleys(voc_44k_cond, STEM_SR) if voc_44k_cond is not None else None
    ref1_ranks = (
        rank_ref1_windows(voc_44k_cond, inst_44k_cond, STEM_SR, mode="mix")
        if (voc_44k_cond is not None and inst_44k_cond is not None)
        else {}
    )
    ref1_vocal_ranks = (
        rank_ref1_windows(voc_44k_cond, None, STEM_SR, mode="vocals")
        if voc_44k_cond is not None
        else {}
    )
    src_ranks = (
        rank_source_windows(voc_44k_cond, inst_44k_cond, STEM_SR)
        if (voc_44k_cond is not None and inst_44k_cond is not None)
        else {}
    )

    report: dict[str, Any] = {
        "slug": track_slug,
        "cache_dir": str(root),
        "reused_cache": False,
        "ingest": ingest_meta,
        "separation": sep_info,
        "conditioning": {
            "target_rms_dbfs": target_rms_dbfs,
            "vocal_target_rms_dbfs": vocal_target_rms_dbfs,
            "vocal_peak_percentile": vocal_peak_percentile,
            "max_gain_db": max_gain_db,
            "peak_ceiling_dbfs": peak_ceiling_dbfs,
            "mix": mix_gain_stats,
            "vocals": voc_gain_stats,
            "inst": inst_gain_stats,
        },
        "masters": {
            "mix_44k": str(mix_44k_p),
            "vocals_44k": str(voc_44k_p) if voc_44k_cond is not None else None,
            "inst_44k": str(inst_44k_p) if inst_44k_cond is not None else None,
            "mix_32k": str(mix_32k_p),
            "vocals_32k": str(voc_32k_p) if voc_44k_cond is not None else None,
            "inst_32k": str(inst_32k_p) if inst_44k_cond is not None else None,
        },
        "musical": key_bpm,
        "breath_analysis": {
            "active_vocal_rms_dbfs": valleys_info["active_vocal_rms_dbfs"],
            "valley_threshold_dbfs": valleys_info["valley_threshold_dbfs"],
            "valley_count": len(valleys_info["valleys"]),
            "phrase_count": len(valleys_info["phrases"]),
            "valleys": valleys_info["valleys"],
            "phrases": valleys_info["phrases"],
        } if valleys_info else None,
        "candidate_ref1_windows": ref1_ranks,
        "candidate_ref1_vocal_windows": ref1_vocal_ranks,
        "candidate_source_windows": src_ranks,
    }
    meta_path.write_text(json.dumps(scrub_obj(report), indent=2) + "\n")
    return report


def export_h3_slice(
    track_report: dict[str, Any],
    *,
    stem: str,
    start_s: float,
    duration_s: float,
    out_wav: Path,
    role: str,
    length: int | None = None,
    other_ref_durs: list[float] | None = None,
    pitch_shift_st: float = 0.0,
    preserve_formant: bool = True,
    melody_high_shelf_hz: float = 0.0,
    melody_high_shelf_db: float = -9.0,
    fade_ms: float = 15.0,
) -> dict[str, Any]:
    """Emit one preflight-verified `32,000 Hz`, `2 ch`, `pcm_f32le` `.wav` H3 conditioning slice."""
    if not ar.is_five_clock_aligned(start_s):
        raise ValueError(f"start_s={start_s} must sit on H3's 0.250 s 5-clock boundary")
    if role in ("ref_audio_1", "ref_audio_3") and not ar.is_five_clock_aligned(duration_s):
        raise ValueError(f"{role} duration_s={duration_s} must sit on H3's 0.250 s 5-clock boundary")
    if role == "ref_audio_1" and abs(pitch_shift_st) > 1e-6:
        raise ValueError("Never pitch-shift <Audio 1> timbre reference (shift only discarded source guide)")
    if role == "ref_audio_1" and melody_high_shelf_hz > 0.0:
        raise ValueError("Never apply high-shelf roll-off to <Audio 1> timbre reference")

    cache_dir = Path(track_report["cache_dir"])
    stem_map_32k = {"mix": cache_dir / "mix_32k_f32.wav", "vocals": cache_dir / "vocals_32k_f32.wav", "inst": cache_dir / "inst_32k_f32.wav"}
    stem_map_44k = {"mix": cache_dir / "mix_44k_f32.wav", "vocals": cache_dir / "vocals_44k_f32.wav", "inst": cache_dir / "inst_44k_f32.wav"}
    if stem not in stem_map_32k:
        raise ValueError(f"Unknown stem {stem!r}; expected 'mix', 'vocals', or 'inst'")

    rms_match_gain_db = 0.0
    if abs(pitch_shift_st) > 1e-6:
        p44 = stem_map_44k[stem]
        if not p44.is_file():
            raise FileNotFoundError(f"Missing 44.1 kHz stem for pitch shift: {p44}")
        w44, sr44 = read_wav_f32(p44)
        s0_44 = int(round(float(start_s) * sr44))
        n_44 = int(round(float(duration_s) * sr44))
        orig_win = w44[:, s0_44 : s0_44 + n_44].astype(np.float64, copy=False)
        orig_win_dc = orig_win - orig_win.mean(axis=1, keepdims=True)
        pre_rms = math.sqrt(float(np.mean(orig_win_dc ** 2))) if orig_win_dc.size else 0.0
        # Pitch-shift at 44.1 kHz with ±1.0 s context + 0.05 s resample margin, then single 44.1->32 kHz sinc resample.
        margin_s = ar.RESAMPLE_MARGIN_SECONDS
        dur_plus = float(duration_s) + margin_s
        shifted_44k = pitch_shift_rubberband_44k(
            w44, pitch_shift_st, sr=sr44, start_s=start_s, dur_s=dur_plus, pad_s=1.0, preserve_formant=preserve_formant
        )
        res_32k = resample_stereo_f32(shifted_44k, sr44, H3_SR)
        # Preserve pre-shift window RMS with one constant scalar (clamped [-6, +6] dB, peak <= 0.95)
        # so RubberBand formant preservation never drops shifted guides into quiet_input WARN.
        seg_raw = slice_exact_32k(res_32k, 0.0, duration_s, fade_ms=0.0, peak_ceiling=1e6)
        post_rms = math.sqrt(float(np.mean(seg_raw.astype(np.float64) ** 2))) if seg_raw.size else 0.0
        if pre_rms > 1e-5 and post_rms > 1e-5:
            want_gain = pre_rms / post_rms
            min_g = 10.0 ** (-6.0 / 20.0)
            max_g = 10.0 ** (6.0 / 20.0)
            gain = min(max(want_gain, min_g), max_g)
            pk_cap = 10.0 ** (-1.0 / 20.0)  # -1.0 dBFS true-peak headroom
            pk_after = float(np.max(np.abs(seg_raw))) * gain
            if pk_after > pk_cap and pk_after > 0.0:
                gain *= pk_cap / pk_after
            seg_raw = np.ascontiguousarray(seg_raw * float(gain), dtype=np.float32)
            rms_match_gain_db = round(20.0 * math.log10(max(gain, 1e-12)), 2)
        seg = slice_exact_32k(seg_raw, 0.0, duration_s, fade_ms=fade_ms)
    else:
        p32 = stem_map_32k[stem]
        if not p32.is_file():
            raise FileNotFoundError(f"Missing 32 kHz stem: {p32}")
        w32, sr32 = read_wav_f32(p32)
        if sr32 != H3_SR:
            raise ValueError(f"Expected {H3_SR} Hz master at {p32}, got {sr32} Hz")
        seg = slice_exact_32k(w32, start_s, duration_s, fade_ms=fade_ms)

    if melody_high_shelf_hz > 0.0:
        seg = apply_high_shelf(seg, H3_SR, cutoff_hz=melody_high_shelf_hz, gain_db=melody_high_shelf_db)
        # Re-guard peak after filtering without boosting quiet sections.
        pk = float(np.max(np.abs(seg))) if seg.size else 0.0
        if pk > 0.95:
            seg = np.ascontiguousarray(seg * (0.95 / pk), dtype=np.float32)

    write_wav_f32(out_wav, seg, H3_SR)
    pf = preflight_slice(out_wav, role=role, length=length, other_ref_durs=other_ref_durs)
    return {
        "file": str(out_wav),
        "name": out_wav.name,
        "role": role,
        "stem": stem,
        "start_s": round(float(start_s), 4),
        "duration_s": round(float(duration_s), 4),
        "samples_32k": int(seg.shape[1]),
        "audio_tokens_40hz": int(seg.shape[1]) // H3_HOP,
        "pitch_shift_st": float(pitch_shift_st),
        "rms_match_gain_db": float(rms_match_gain_db),
        "melody_high_shelf_hz": float(melody_high_shelf_hz),
        "melody_high_shelf_db": float(melody_high_shelf_db) if melody_high_shelf_hz > 0 else 0.0,
        "preflight": pf,
    }

"""Standalone unity-gain MiniMax H3 audio VAE decoder (`MiniMaxH3DecodeAudio`).

Decodes H3 stereo audio latents (`[B, C, 2, T]` or `NestedTensor(video, audio)`)
without ComfyUI core `VAEDecodeAudio`'s `std * 5.0` loudness crush (which attenuates
mastered music above -14 dBFS by up to -6 dB and causes seam pumping across chained
windows) and without core's broken 2D spatial image tiling OOM fallback.

`_is_oom_or_core_2d_tiler_crash` inspects the traceback for ComfyUI core
`VAE.decode()`'s swallowed-OOM 2D image-tiler fallback (`decode_tiled_` /
`tiled_scale` / `tiled_scale_multidim` raising `IndexError` on 4D `[B, C, 2, T]`
audio tensors) so `decode_audio_1d_chunked` is actually reached on low-VRAM runs.
"""

from __future__ import annotations

import logging
import math
import traceback
from collections.abc import Mapping
from typing import Any

import torch
from comfy_api.latest import io

try:
    from .audio_resample import resample as _resample_audio
    from .h3_audio_rules import (
        AUDIO_HOP_LENGTH,
        AUDIO_SAMPLE_RATE,
        DC_OFFSET_WARN,
        PEAK_CLIP_CEILING,
    )
except ImportError:
    from audio_resample import resample as _resample_audio
    from h3_audio_rules import (
        AUDIO_HOP_LENGTH,
        AUDIO_SAMPLE_RATE,
        DC_OFFSET_WARN,
        PEAK_CLIP_CEILING,
    )

logger = logging.getLogger(__name__)


def _clip_guard(audio: torch.Tensor, ceiling: float = PEAK_CLIP_CEILING) -> tuple[torch.Tensor, list[str]]:
    peak = float(audio.abs().max().item()) if audio.numel() else 0.0
    if peak <= ceiling:
        return audio, []
    scale = ceiling / peak
    return audio * scale, [f"clip_guard scaled peak {peak:.4f} -> {ceiling:.3f}"]


def condition_audio_level(waveform: torch.Tensor, level: str = "clip_guard") -> tuple[torch.Tensor, list[str]]:
    """Normalize DC offset and full-scale peaks (`clip_guard`, `peak`, or `none`) for H3 AudioVAE."""
    notes: list[str] = []
    if level == "none" or not waveform.numel():
        return waveform, notes
    dc = float(waveform.mean().item())
    if abs(dc) > DC_OFFSET_WARN:
        waveform = waveform - dc
        notes.append(f"DC offset {dc:+.4f} removed")
    peak = float(waveform.abs().max().item())
    target = PEAK_CLIP_CEILING
    if level == "peak" and peak > 1e-6:
        waveform = waveform * (target / peak)
        notes.append(f"peak {peak:.3f} scaled to {target}")
    elif peak > 1.0:
        waveform = waveform * (target / peak)
        notes.append(f"peak {peak:.3f} exceeded full scale; scaled to {target}")
    return waveform, notes


def right_pad_to_hop(waveform: torch.Tensor, hop: int) -> torch.Tensor:
    """Right-pad a `[B, C, L]` waveform with zeros to an exact integer multiple of `hop`."""
    right = -int(waveform.shape[-1]) % int(hop)
    if right:
        return torch.nn.functional.pad(waveform, (0, right))
    return waveform


def prepare_audio_for_vae_encode(
    audio_vae,
    audio: Mapping[str, Any],
    *,
    max_duration: float | None = None,
    field: str = "audio",
) -> dict[str, Any]:
    """Prepare audio for `H3-AudioVAE` encode: stereo, VAE rate, clip guard, right-pad to hop."""
    waveform = audio["waveform"][:1].to(torch.float32)
    sample_rate = audio["sample_rate"]
    channels = int(waveform.shape[1])
    if channels == 1:
        waveform = waveform.repeat(1, 2, 1)
    elif channels != 2:
        raise ValueError(f"{field}: audio must be mono or stereo, got {channels} channels")
    vae_rate = getattr(audio_vae, "audio_sample_rate", AUDIO_SAMPLE_RATE)
    if sample_rate != vae_rate:
        waveform = _resample_audio(waveform, sample_rate, vae_rate)
    if max_duration is not None:
        cap = max(1, int(round(float(max_duration) * vae_rate)))
        if int(waveform.shape[-1]) > cap:
            waveform = waveform[..., :cap]
    waveform, _ = condition_audio_level(waveform, "clip_guard")
    spacial_fn = getattr(audio_vae, "spacial_compression_encode", None)
    hop = int(spacial_fn()) if callable(spacial_fn) else AUDIO_HOP_LENGTH
    waveform = right_pad_to_hop(waveform, hop)
    return {"waveform": waveform, "sample_rate": vae_rate}


def decode_audio_1d_chunked(
    audio_vae,
    latent: torch.Tensor,
    *,
    chunk_t: int = 400,
    overlap_t: int = 20,
    hop: int = 800,
) -> torch.Tensor:
    """Decode [B, C, 2, T] audio latents in 1D overlap-add chunks (avoids core 2D image tiling)."""
    b, _, _, total_t = latent.shape
    if total_t <= chunk_t:
        return audio_vae.decode(latent).movedim(-1, 1).to(torch.float32)
    step = max(1, chunk_t - overlap_t)
    out = torch.zeros((b, 2, total_t * hop), dtype=torch.float32, device="cpu")
    weight = torch.zeros((1, 1, total_t * hop), dtype=torch.float32, device="cpu")
    pos = 0
    while pos < total_t:
        end = min(total_t, pos + chunk_t)
        piece = audio_vae.decode(latent[..., pos:end]).movedim(-1, 1).to(device="cpu", dtype=torch.float32)
        n_samps = int(piece.shape[-1])
        w = torch.ones((1, 1, n_samps), dtype=torch.float32)
        fade = min(overlap_t * hop, n_samps // 2)
        if pos > 0 and fade > 0:
            w[..., :fade] = torch.linspace(0.0, 1.0, fade, dtype=torch.float32)
        if end < total_t and fade > 0:
            w[..., -fade:] = torch.linspace(1.0, 0.0, fade, dtype=torch.float32)
        s0 = pos * hop
        s1 = min(out.shape[-1], s0 + n_samps)
        take = s1 - s0
        out[..., s0:s1] += piece[..., :take] * w[..., :take]
        weight[..., s0:s1] += w[..., :take]
        if end >= total_t:
            break
        pos += step
    return out / weight.clamp(min=1e-6)


_CORE_2D_TILER_FRAMES = frozenset({"decode_tiled_", "tiled_scale", "tiled_scale_multidim"})


def _is_oom_or_core_2d_tiler_crash(exc: BaseException) -> bool:
    """True on direct CUDA OOM or ComfyUI core's broken 2D spatial tiler fallback after swallowing OOM."""
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    if "out of memory" in str(exc).lower():
        return True
    tb = exc.__traceback__
    if tb is not None:
        for frame in traceback.extract_tb(tb):
            if frame.name in _CORE_2D_TILER_FRAMES:
                return True
    return False


class MiniMaxH3DecodeAudio(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3DecodeAudio",
            display_name="MiniMax H3 Decode Audio",
            category="model/latent/minimax",
            description=(
                "Decode MiniMax H3 audio latents (plain 4D or NestedTensor AV) at unity gain "
                "without ComfyUI core VAEDecodeAudio's std*5.0 loudness crush or 2D spatial "
                "OOM tiling fallback."
            ),
            inputs=[
                io.Vae.Input("audio_vae"),
                io.Latent.Input("samples"),
                io.Combo.Input("level", options=["raw", "clip_guard"], default="raw"),
            ],
            outputs=[io.Audio.Output(display_name="audio"), io.String.Output(display_name="report")],
        )

    @classmethod
    def execute(cls, audio_vae, samples, level: str = "raw") -> io.NodeOutput:
        latent = samples["samples"]
        if getattr(latent, "is_nested", False):
            latent = latent.unbind()[-1]
        if not torch.is_tensor(latent) or latent.ndim != 4 or int(latent.shape[2]) != 2:
            raise ValueError(
                f"MiniMaxH3DecodeAudio expects stereo [B, C, 2, T] audio latent, got {tuple(getattr(latent, 'shape', ()))}"
            )
        vae_rate = int(
            samples.get("sample_rate")
            if isinstance(samples, Mapping) and samples.get("sample_rate") is not None
            else getattr(audio_vae, "audio_sample_rate_output", getattr(audio_vae, "audio_sample_rate", AUDIO_SAMPLE_RATE))
        )
        hop = int(getattr(audio_vae, "downscale_ratio", AUDIO_HOP_LENGTH) or AUDIO_HOP_LENGTH)
        try:
            audio = audio_vae.decode(latent).movedim(-1, 1).to(torch.float32)
        except (torch.cuda.OutOfMemoryError, RuntimeError, IndexError) as exc:
            if not _is_oom_or_core_2d_tiler_crash(exc):
                raise
            logger.warning(
                "[h3] MiniMaxH3DecodeAudio falling back to 1D chunked decode after %s: %s",
                type(exc).__name__,
                exc,
            )
            fallback_chunk = min(400, max(32, int(latent.shape[-1]) // 2))
            audio = decode_audio_1d_chunked(audio_vae, latent, chunk_t=fallback_chunk, hop=hop)

        fixes: list[str] = []
        if level == "clip_guard":
            audio, fixes = _clip_guard(audio)
        elif level != "raw":
            raise ValueError(f"MiniMaxH3DecodeAudio: unsupported level {level!r}")

        peak = float(audio.abs().max().item()) if audio.numel() else 0.0
        rms = math.sqrt(float((audio * audio).mean().item()) + 1e-12) if audio.numel() else 0.0
        rms_db = 20.0 * math.log10(max(rms, 1e-9))
        report = (
            f"decoded {int(audio.shape[-1])} samples ({audio.shape[-1] / vae_rate:.3f}s @ {vae_rate} Hz), "
            f"peak={peak:.4f}, rms={rms_db:.2f} dBFS"
            + ("; " + "; ".join(fixes) if fixes else "")
        )
        logger.info("[h3] MiniMaxH3DecodeAudio: %s", report)
        return io.NodeOutput({"waveform": audio, "sample_rate": vae_rate}, report)

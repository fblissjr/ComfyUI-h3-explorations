"""Freeze a known audio track into an H3 AV latent so the video follows it.

`docs/core/h3_audio_freeze.md` owns the lane; this file is the node.

**What it does.** Takes the joint video+audio latent the conditioner emits,
slices one window of a song onto H3's audio latent grid, encodes it with the
audio VAE, writes it into the target audio rows, and attaches a nested
`noise_mask` (video ones, audio zeros). Core does the rest: the sampler
unbinds the nested mask per stream (`comfy/samplers.py::CFGGuider.sample`),
`comfy/model_base.py::MiniMaxH3.scale_latent_inpaint` re-injects the clean
audio every step through the schedule carry, and the DiT labels a mask-zero
row with the conditioning timestep (`comfy/ldm/minimax/model.py`, the
`audio_denoise_mask` block). Nothing here patches core.

**The frozen latent is a control signal, not the deliverable.** The audio VAE
round trip is lossy, so the node also returns the exact waveform slice it
encoded, at the VAE's rate, for the muxer. Mux that; do not decode the audio
stream. A consequence worth knowing: the track you freeze need not be the
track you ship (a stem for the latent, the mix for the file).

**The grid.** H3's audio latent runs at `AUDIO_LATENT_FPS` steps per second,
each one hop of `spacial_compression_encode()` samples at the VAE's rate
(`comfy_extras/nodes_minimax_h3.py::temporal_shape`; `comfy/sd.py`, the H3
audio VAE block). The start time snaps to that grid and the slice is exactly
`audio_t * hop` samples, so core's generic input crop
(`comfy/sd.py::vae_encode_crop_pixels`, which our
`reference_conditioning._encode_ref_audio_aligned` pads around) is a no-op
here by construction: the check asserts the encoder returned exactly
`audio_t` steps rather than trusting it.

**Mask value.** `audio_mask` 0.0 is the hard freeze. A value above zero puts
the audio rows at `1 - m * sigma` instead of the clean timestep, which lets
the model own them a little (idea 2 in the lane doc). Core quantises masks
to a 1/256 grid and DROPS a stream's mask when every value is within a
thousandth of 1.0 (`MiniMaxH3._denoise_mask_values`), so 1.0 here means
"no freeze at all", and values just under it do not survive.

**What it fixes, and says so.** The vendor's path takes float PCM in
[-1, 1] at the VAE's rate, stereo, with no gain. This node resamples with
the vendor's resampler, duplicates mono, downmixes more than two channels
with ffmpeg's default coefficients under the standard channel order for
that count (a ComfyUI AUDIO tensor carries no layout, so the order is
assumed and reported), removes a DC offset, and pulls a clipped window back
under full scale (`level`, default `clip_guard`, which changes a well-formed
file by nothing). Every transform is named in the report.

**Trap this node guards.** Stock `SetLatentNoiseMask` reshapes one tensor
and stores it flat; on an AV latent the sampler then pads a ones mask for the
audio stream and the track regenerates silently. A flat mask on the input is
refused here with that sentence rather than overwritten.

Not in the release, not in sglang, not in DiffSynth's inference path: all
three treat this as inpainting, and the fl2va checkpoint never saw a clean
audio row (sglang's fl2va task admits image keyframes only). The lane doc
carries the argument for why it is still close to the trained regime.

**The other presentation: `frozen_rows = noised`.** The freeze above shows
the DiT the track clean on every step, labelled as a condition. `noised`
shows it the same rows the way it sees any audio it is generating: at the
audio stream's own noise level for that step, `lerp(track, noise, sigma_a)`
on one fixed noise draw, labelled as ordinary target audio. The sampler
still returns the track on those rows, exactly as before. This is
sglang #56362's `pin_reference_audio` (open and unreviewed when written
here, 2026-12-15) and, in ComfyUI's terms, ordinary inpainting where core's
H3 path substitutes a clean condition. It lives on the model, not the
latent: the label and the returned value both hang off the one mask value,
so a latent alone cannot ask for a row that is returned clean and labelled
as a target. The node therefore takes the model in and hands it back with a
diffusion-model wrapper (`noised_rows_wrapper`), the model patcher's own,
as `reference_noise.py` does. What it costs: on the first step the rows are
pure noise, so the picture gets nothing from the track there, where the
clean presentation gives it the whole track from the start. Not rendered
when written.
"""

from __future__ import annotations

import logging
import math
import os
import re
import shutil
import wave
from collections.abc import Mapping

import torch
from comfy_api.latest import io

from .attention import install_audio_gain_override, install_lse_balance_override
from .audio_resample import RESAMPLER, resample
from .h3_audio_rules import AUDIO_SAMPLE_RATE
from .h3_audio_vae import condition_audio_level, right_pad_to_hop
from .h3_rules import chain_lengths

#: The chained window lengths as words, for the messages and tooltips below: worked out from the rule
#: (`h3_rules.chain_lengths`), never typed.
_CHAIN = chain_lengths()
_CHAIN_WORDS = ", ".join(str(n) for n in _CHAIN[:-1]) + f" or {_CHAIN[-1]}"

import comfy.nested_tensor
from comfy.ldm.minimax.model import FRAME_PER_TOKEN, time_shift_sigma
from comfy.patcher_extension import WrappersMP
from comfy_extras.nodes_minimax_h3 import AUDIO_LATENT_FPS, FPS, video_latent_t

logger = logging.getLogger(__name__)


def _av_streams(samples):
    """Return (video, audio) from an H3 AV latent, or raise naming what came in."""
    if not getattr(samples, "is_nested", False):
        raise ValueError(
            "MiniMaxH3FreezeAudio expects the joint video+audio latent from the H3 "
            "conditioner (a nested tensor), got a plain tensor of shape "
            f"{tuple(getattr(samples, 'shape', ()))}")
    streams = list(samples.unbind())
    if len(streams) != 2 or streams[0].ndim != 5 or streams[1].ndim != 4:
        raise ValueError(
            "MiniMaxH3FreezeAudio expects video [B,24,T,H,W] and audio [B,32,2,T] "
            f"streams, got {[tuple(s.shape) for s in streams]}")
    if streams[0].shape[0] != 1:
        raise ValueError("MiniMaxH3FreezeAudio: batch size 1 only")
    return streams[0], streams[1]


# ffmpeg's default channel orders and stereo downmix, the ones sglang's
# `-ac 2` applies from the file's own layout. A ComfyUI AUDIO tensor carries
# no layout, so the order is assumed by channel count and the report says so.
# Coefficients: front pair straight, centre and rears at 1/sqrt(2), LFE
# dropped, then scaled so the largest gain sum is one (ffmpeg's rematrix
# normalisation). 3 = FL FR FC, 4 = FL FR BL BR, 5 = FL FR FC BL BR,
# 6 = FL FR FC LFE BL BR, 8 = FL FR FC LFE BL BR SL SR.
_SIDE = 0.7071067811865476
_DOWNMIX = {
    3: ("FL FR FC", [(1.0, 0.0, _SIDE)], [(0.0, 1.0, _SIDE)]),
    4: ("FL FR BL BR", [(1.0, 0.0, _SIDE, 0.0)], [(0.0, 1.0, 0.0, _SIDE)]),
    5: ("FL FR FC BL BR", [(1.0, 0.0, _SIDE, _SIDE, 0.0)], [(0.0, 1.0, _SIDE, 0.0, _SIDE)]),
    6: ("FL FR FC LFE BL BR", [(1.0, 0.0, _SIDE, 0.0, _SIDE, 0.0)], [(0.0, 1.0, _SIDE, 0.0, 0.0, _SIDE)]),
    8: ("FL FR FC LFE BL BR SL SR",
        [(1.0, 0.0, _SIDE, 0.0, _SIDE, 0.0, _SIDE, 0.0)],
        [(0.0, 1.0, _SIDE, 0.0, 0.0, _SIDE, 0.0, _SIDE)]),
}


def _stereo(audio, field: str = "audio") -> tuple[torch.Tensor, int, list[str]]:
    """First batch item as [1, 2, L] float32, plus the transforms applied, in words.

    Mono is duplicated (what ffmpeg does for sglang). More than two channels
    is downmixed with ffmpeg's default coefficients under the standard order
    for that count, and the assumed order is reported; a count with no
    standard layout is averaged into both channels.
    """
    if not isinstance(audio, Mapping):
        raise ValueError(f"{field} must be a Comfy AUDIO value")
    waveform = audio.get("waveform")
    rate = audio.get("sample_rate")
    if not isinstance(waveform, torch.Tensor):
        raise ValueError(f"{field}.waveform must be a tensor of shape [batch, channels, samples]")
    if waveform.ndim != 3:
        raise ValueError(f"{field}.waveform must have shape [batch, channels, samples]")
    if isinstance(rate, bool) or not isinstance(rate, (int, float)) or rate <= 0:
        raise ValueError(f"{field}.sample_rate must be a positive number")
    waveform = waveform[:1].to(torch.float32)
    channels = int(waveform.shape[1])
    notes: list[str] = []
    if channels == 1:
        waveform = waveform.repeat(1, 2, 1)
        notes.append("mono duplicated to both channels")
    elif channels == 2:
        pass
    elif channels in _DOWNMIX:
        order, left, right = _DOWNMIX[channels]
        lw = torch.tensor(left[0], dtype=torch.float32)
        rw = torch.tensor(right[0], dtype=torch.float32)
        norm = max(float(lw.sum()), float(rw.sum()))
        x = waveform[0]  # [C, L]
        mixed = torch.stack([(lw[:, None] * x).sum(0), (rw[:, None] * x).sum(0)]) / norm
        waveform = mixed.unsqueeze(0)
        notes.append(f"{channels} channels downmixed to stereo with ffmpeg's default "
                     f"coefficients, assuming the order {order}")
    else:
        mono = waveform.mean(dim=1, keepdim=True)
        waveform = mono.repeat(1, 2, 1)
        notes.append(f"{channels} channels have no standard layout; averaged into both channels")
    return waveform, int(rate), notes


def condition_level(piece: torch.Tensor, level: str) -> tuple[torch.Tensor, list[str]]:
    """Bring the window into the VAE's input contract, float PCM in [-1, 1], and say what changed.

    `clip_guard`: remove a DC offset above a hundredth of full scale, and
    scale down only when the peak exceeds one. `peak`: also scale so the
    peak sits just under full scale, up or down. `none`: touch nothing.
    The vendor's path applies no gain at all, so `clip_guard` changes a
    well-formed file by nothing.
    """
    return condition_audio_level(piece, level)


def audio_grid(audio_vae) -> tuple[int, int]:
    """(sample rate, samples per latent step) as the loaded audio VAE declares them."""
    rate = int(getattr(audio_vae, "audio_sample_rate", AUDIO_SAMPLE_RATE))  # core's own fallback
    hop = int(audio_vae.spacial_compression_encode())
    nominal = rate / AUDIO_LATENT_FPS
    if abs(hop - nominal) > 1e-6:
        raise ValueError(
            f"audio VAE declares {hop} samples per latent step at {rate} Hz, which is "
            f"not the {AUDIO_LATENT_FPS:g} steps/s grid H3's latent runs on")
    return rate, hop


def slice_window(waveform: torch.Tensor, rate: int, audio_vae, start_seconds: float,
                 audio_t: int) -> tuple[torch.Tensor, int, int, int]:
    """Cut exactly `audio_t` latent steps of samples from `start_seconds`, on the grid.

    Returns (slice [1,2,audio_t*hop] at the VAE rate, start step, VAE rate,
    steps of trailing silence that were padded because the song ran out).
    The start snaps to the nearest latent step; the slice length is exact by
    construction, so the VAE's generic input crop cannot move anything.
    """
    vae_rate, hop = audio_grid(audio_vae)
    if rate != vae_rate:
        waveform = resample(waveform, rate, vae_rate)
    start_step = int(round(float(start_seconds) * AUDIO_LATENT_FPS))
    if start_step < 0:
        raise ValueError(f"start_seconds {start_seconds} is before the song starts")
    want = int(audio_t) * hop
    start = start_step * hop
    total = int(waveform.shape[-1])
    if start >= total:
        raise ValueError(
            f"start_seconds {start_seconds} ({start_step} latent steps) is past the "
            f"end of the audio ({total / vae_rate:.3f}s)")
    piece = waveform[..., start:start + want]
    short = want - int(piece.shape[-1])
    padded_steps = 0
    if short > 0:
        piece = torch.nn.functional.pad(piece, (0, short))
        padded_steps = math.ceil(short / hop)
    return piece.contiguous(), start_step, vae_rate, padded_steps


_SPAN_ENTRY_RE = re.compile(
    r"^\s*([+-]?\d+(?:\.\d+)?)\s*s?\s*-\s*([+-]?\d+(?:\.\d+)?)\s*s?\s*$"
)


def parse_freeze_spans(spec: str | None, audio_t: int) -> list[tuple[int, int]]:
    """Parse comma/newline `<start>-<end>` seconds spans onto 40 Hz audio latent steps."""
    if spec is None or not str(spec).strip():
        return []
    raw_lines = [line.split("#", 1)[0] for line in str(spec).splitlines()]
    entries = [tok.strip() for line in raw_lines for tok in line.split(",") if tok.strip()]
    if not entries:
        return []
    fps = int(AUDIO_LATENT_FPS)
    max_s = float(audio_t) / float(fps)
    parsed: list[tuple[int, int]] = []
    for entry in entries:
        m = _SPAN_ENTRY_RE.match(entry)
        if m is None:
            raise ValueError(
                f"MiniMaxH3FreezeAudio: malformed freeze_spans entry {entry!r}; "
                "expected '<start>-<end>' in seconds (e.g. '0.0-2.0, 4.0-4.5')."
            )
        start_s = float(m.group(1))
        end_s = float(m.group(2))
        if start_s < 0.0 or end_s < 0.0 or start_s >= end_s:
            raise ValueError(
                f"MiniMaxH3FreezeAudio: invalid freeze_spans range {entry!r}; "
                "start and end must be >= 0 with start < end."
            )
        s = int(round(start_s * fps))
        e = int(round(end_s * fps))
        if s >= e:
            raise ValueError(
                f"MiniMaxH3FreezeAudio: freeze_spans entry {entry!r} collapses to empty span on {fps} Hz grid."
            )
        if e > int(audio_t):
            raise ValueError(
                f"MiniMaxH3FreezeAudio: freeze_spans entry {entry!r} exceeds clip length "
                f"({max_s:.3f}s / {int(audio_t)} steps)."
            )
        parsed.append((s, e))
    parsed.sort()
    merged: list[tuple[int, int]] = []
    for s, e in parsed:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def freeze_masks(video: torch.Tensor, audio: torch.Tensor, audio_mask: float,
                 existing=None, freeze_spans: list[tuple[int, int]] | None = None):
    """The nested mask: video ones (or the incoming video mask), audio at `audio_mask`.

    A flat incoming mask is refused: it is what stock SetLatentNoiseMask
    writes, and the sampler would pad a ones mask for the audio stream
    (`comfy/samplers.py::CFGGuider.sample`), un-freezing the track silently.
    """
    video_mask = torch.ones((1, 1) + tuple(video.shape[2:]), dtype=torch.float32)
    if existing is not None:
        if not getattr(existing, "is_nested", False):
            raise ValueError(
                "the incoming latent carries a flat noise_mask, which is what stock "
                "SetLatentNoiseMask writes; on an H3 AV latent the sampler pads a ones "
                "mask for the audio stream and the track regenerates. Remove it, or "
                "feed this node a nested (video, audio) mask.")
        parts = list(existing.unbind())
        if parts and tuple(parts[0].shape[-3:]) == tuple(video.shape[2:]):
            video_mask = parts[0].to(torch.float32).reshape((1, 1) + tuple(video.shape[2:]))
        else:
            raise ValueError(
                "the incoming nested noise_mask's video part does not match the "
                f"video latent: mask {tuple(parts[0].shape) if parts else ()} against "
                f"latent {tuple(video.shape)}")
    if freeze_spans:
        audio_part = torch.ones((1, 1) + tuple(audio.shape[2:]), dtype=torch.float32)
        for s, e in freeze_spans:
            audio_part[:, :, :, s:e] = float(audio_mask)
    else:
        audio_part = torch.full((1, 1) + tuple(audio.shape[2:]), float(audio_mask),
                                dtype=torch.float32)
    return comfy.nested_tensor.NestedTensor((video_mask, audio_part))


#: How the DiT is shown hard-frozen audio rows. `clean` is core's own path.
FROZEN_ROWS = ("clean", "noised")
FROZEN_ROWS_DEFAULT = "clean"
NOISED_ROWS_WRAPPER_KEY = "h3_freeze_audio_noised_rows"
#: A row counts as hard-frozen at or under this mask value; core drops a mask
#: within the same distance of one (`comfy/model_base.py::MiniMaxH3._denoise_mask_values`).
FROZEN_MASK_BELOW = 1e-3
#: The one noise draw the frozen rows ride. Fixed, so it is the same on every
#: step and in the cond and uncond passes, and independent of the sampler's
#: seed: the rows return the track whatever the draw is.
NOISED_ROWS_SEED = 56362


_NOISED_ROWS_NOISE_CACHE: dict[tuple[tuple[int, ...], torch.dtype, torch.device], torch.Tensor] = {}
_NOISED_ROWS_NOISE_CACHE_MAX = 8


def noised_rows_noise(audio: torch.Tensor) -> torch.Tensor:
    """The fixed draw for an audio latent `[B, C, 2, T]`, the same for every batch row."""
    key = (tuple(audio.shape[1:]), audio.dtype, audio.device)
    cached = _NOISED_ROWS_NOISE_CACHE.get(key)
    if cached is None:
        generator = torch.Generator(device="cpu").manual_seed(NOISED_ROWS_SEED)
        noise = torch.randn(key[0], generator=generator, dtype=torch.float32)
        cached = noise.to(device=audio.device, dtype=audio.dtype)
        if len(_NOISED_ROWS_NOISE_CACHE) >= _NOISED_ROWS_NOISE_CACHE_MAX:
            _NOISED_ROWS_NOISE_CACHE.pop(next(iter(_NOISED_ROWS_NOISE_CACHE)))
        _NOISED_ROWS_NOISE_CACHE[key] = cached
    return cached.unsqueeze(0).expand_as(audio)


def _analyze_frozen_mask(mask: torch.Tensor, device: torch.device, dtype: torch.dtype):
    """Classify hard-frozen mask entries with at most one device->host sync (zero if CPU)."""
    if mask.device.type == "cpu":
        m_cpu = mask[:1]
        frozen_cpu = m_cpu <= FROZEN_MASK_BELOW
        rows = int(frozen_cpu.sum().item())
        if rows == 0:
            return None, m_cpu.to(device=device, dtype=dtype), 0
        label_cpu = torch.where(frozen_cpu, torch.ones_like(m_cpu), m_cpu)
        all_open = bool((label_cpu >= 1.0 - FROZEN_MASK_BELOW).all().item())
        frozen_dev = frozen_cpu.to(device=device)
        label_dev = None if all_open else label_cpu.to(device=device, dtype=dtype)
        return frozen_dev, label_dev, rows

    m_dev = mask[:1].to(device=device, dtype=dtype)
    frozen_dev = m_dev <= FROZEN_MASK_BELOW
    label_dev = torch.where(frozen_dev, torch.ones_like(m_dev), m_dev)
    stats = torch.stack((
        frozen_dev.sum(),
        (label_dev < 1.0 - FROZEN_MASK_BELOW).sum(),
    )).tolist()
    rows = int(stats[0])
    if rows == 0:
        return None, m_dev, 0
    if int(stats[1]) == 0:
        label_dev = None
    return frozen_dev, label_dev, rows


def noise_frozen_rows(audio: torch.Tensor, mask: torch.Tensor, sigma_a: float, noise: torch.Tensor):
    """Hard-frozen rows of `audio` at `sigma_a`, and the mask the DiT should label them by.

    `audio` is the stream's own latent as the DiT is about to see it, where a
    hard-frozen row holds the clean track (core's inpaint path put it there).
    Those rows become `lerp(track, noise, sigma_a)` and their mask value
    becomes one, which is what core reads as an ordinary target row; every
    other row and mask value is returned as it came. The mask comes back as
    `None` when nothing is left under one, as core itself drops such a mask.
    """
    frozen, label_mask, rows = _analyze_frozen_mask(mask, audio.device, audio.dtype)
    if rows == 0 or frozen is None:
        return audio, label_mask, 0
    shown = torch.where(frozen, torch.lerp(audio, noise, float(sigma_a)), audio)
    return shown, label_mask, rows


def noised_rows_wrapper():
    """The diffusion-model wrapper behind `frozen_rows = noised`.

    It runs inside `comfy/ldm/minimax/model.py::MiniMaxH3Model.forward`, after
    core has undone the sampler's audio carry, so `x[1]` is the audio latent
    itself and the audio noise level is `time_shift_sigma` of the video one,
    as core computes it a few lines on. It changes what the DiT is shown and
    how the rows are labelled, and nothing else: `forward` keeps its own copy
    of the mask, and the sampler writes the track back over these rows after
    every step (`comfy/samplers.py::KSamplerX0Inpaint`).
    """
    seen = {"sigma_v": -1.0}
    mask_cache: list = [None, None, None, None, None, 0]  # [mask_obj, device, dtype, frozen, label_mask, rows]

    def wrapper(executor, x, timestep, context, transformer_options={}, **kwargs):
        mask = kwargs.get("audio_denoise_mask")
        if mask is None:
            return executor(x, timestep, context, transformer_options, **kwargs)
        dit = executor.class_obj
        shift_v = float(transformer_options.get("minimax_h3_sigma_shift_video", dit.sigma_shift_video))
        shift_a = float(transformer_options.get("minimax_h3_sigma_shift_audio", dit.sigma_shift_audio))
        sigma_v = float((timestep.flatten()[0] / 1000.0).float().clamp(min=1e-6))
        sigma_a = float(time_shift_sigma(sigma_v, shift_v, shift_a))
        audio = x[1]
        if (
            mask_cache[0] is mask
            and mask_cache[1] == audio.device
            and mask_cache[2] == audio.dtype
        ):
            frozen, label_mask, rows = mask_cache[3], mask_cache[4], mask_cache[5]
        else:
            frozen, label_mask, rows = _analyze_frozen_mask(mask, audio.device, audio.dtype)
            mask_cache[:] = [mask, audio.device, audio.dtype, frozen, label_mask, rows]
        if rows and sigma_v > seen["sigma_v"]:
            # the first call of a run: a noise level above the last one seen
            logger.info("[h3] MiniMaxH3FreezeAudio: frozen audio rows shown noised (%d of %d latent values, "
                        "audio sigma %.4f at video sigma %.4f); the sampler returns the track on them",
                        rows * int(audio.shape[1]), int(audio[:1].numel()), sigma_a, sigma_v)
        seen["sigma_v"] = sigma_v
        if not rows or frozen is None:
            return executor(x, timestep, context, transformer_options, **kwargs)
        shown = torch.where(frozen, torch.lerp(audio, noised_rows_noise(audio), sigma_a), audio)
        kwargs["audio_denoise_mask"] = label_mask
        return executor([x[0], shown], timestep, context, transformer_options, **kwargs)
    return wrapper


class MiniMaxH3FreezeAudio(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3FreezeAudio",
            display_name="MiniMax H3 Freeze Audio",
            category="model/latent/minimax",
            description=(
                "Write a window of a known audio track into the H3 AV latent's audio "
                "rows and freeze them, so the video is generated against that track. "
                "Sits between the conditioner (or preflight) and the sampler. For full-clip "
                "freezes (empty freeze_spans), mux the clip_audio output rather than "
                "decoding: the latent is a control signal and the VAE round trip is lossy. "
                "For partial freeze_spans, decode the sampled latent with MiniMaxH3DecodeAudio "
                "so generated audio in open regions is preserved. docs/core/h3_audio_freeze.md."
            ),
            inputs=[
                io.Latent.Input("latent", tooltip="The joint video+audio latent from the H3 conditioner."),
                io.Vae.Input("audio_vae", tooltip="The H3 audio VAE."),
                io.Audio.Input("audio", tooltip="The track. Mono is duplicated to stereo; multichannel (>2 ch) is downmixed to stereo."),
                io.Float.Input("start_seconds", default=0.0, min=0.0, max=36000.0, step=0.025,
                               tooltip=("Where in the track this window starts. Snaps to the "
                                        "audio latent grid (one step per 1/40 s). For a loop, "
                                        "advance it by the window minus the context each pass.")),
                io.Float.Input("audio_mask", default=0.0, min=0.0, max=1.0, step=0.01,
                               tooltip=("Sampler mask value for the audio rows. 0.0 freezes the "
                                        "track (rows at the clean timestep every step). Above zero "
                                        "lets the model own the rows a little (1 - m * sigma). "
                                        "1.0 is no freeze; values within 0.001 of 1.0 are dropped "
                                        "by core and behave as 1.0.")),
                io.Combo.Input("level", options=["clip_guard", "peak", "none"], default="clip_guard",
                               tooltip=("What to do about the window's level before encoding. clip_guard "
                                        "(default): remove a DC offset and scale down only if the peak "
                                        "exceeds full scale, so a well-formed file is untouched, as in the "
                                        "vendor's path. peak: also scale the peak to just under full scale. "
                                        "none: encode as given. The report says what happened.")),
                # Optional, as `context_noise` is on the window node: a graph saved before
                # 2026-12-15 has no such input and must keep validating, as `clean`.
                io.Combo.Input("frozen_rows", options=list(FROZEN_ROWS), default=FROZEN_ROWS_DEFAULT, optional=True,
                               tooltip=("How the video model is shown the frozen track while it samples.\n\n"
                                        "clean (default): the track with no noise on every step, labelled as a "
                                        "condition. The picture has the whole track from the first step.\n\n"
                                        "noised: the track at the audio's own noise level for each step, "
                                        "labelled as audio the model is generating, on one fixed noise draw "
                                        "(sglang's pin_reference_audio). The first step shows pure noise. "
                                        "Needs the model wired through this node, and audio_mask 0.0.\n\n"
                                        "Either way the sampler returns the track on these rows.")),
                io.Model.Input("model", optional=True,
                               tooltip=("Only frozen_rows = noised reads this: wire the model in here and take "
                                        "it from the model output to the sampler. With clean it passes through "
                                        "untouched and may be left unwired.")),
                io.String.Input("freeze_spans", default="", optional=True, multiline=True,
                                tooltip=("Optional clip-relative time spans to freeze in seconds, where 0.0 is "
                                         "the start of the sliced window after start_seconds (e.g. '0.0-2.0' "
                                         "or '4.0-4.5, 6.0-6.5'). Empty freezes the whole clip. Non-empty spans "
                                         "leave outside steps at mask=1.0 so H3 generates open sections; decode "
                                         "with MiniMaxH3DecodeAudio for partial freezes (do not mux clip_audio).")),
            ],
            outputs=[
                io.Latent.Output(display_name="latent",
                                 tooltip="The latent with the track written in and a nested noise_mask attached."),
                io.Audio.Output(display_name="clip_audio",
                                tooltip=("Exactly the window that was encoded, at the VAE's rate. Wire this "
                                         "to the muxer for full-clip freezes only; for partial freeze_spans, "
                                         "decode the sampled audio with MiniMaxH3DecodeAudio instead.")),
                io.String.Output(display_name="report"),
                io.Model.Output(display_name="model",
                                tooltip=("The model input, handed on. With frozen_rows = noised it carries the "
                                         "wrapper that shows the frozen rows noised; with clean it is unchanged.")),
            ],
        )

    @classmethod
    def execute(cls, latent, audio_vae, audio, start_seconds, audio_mask, level="clip_guard",
                frozen_rows=FROZEN_ROWS_DEFAULT, model=None, freeze_spans: str = "") -> io.NodeOutput:
        if frozen_rows not in FROZEN_ROWS:
            raise ValueError(f"frozen_rows is {frozen_rows!r}; it is one of {', '.join(FROZEN_ROWS)}")
        if frozen_rows == "noised":
            if model is None:
                raise ValueError(
                    "frozen_rows = noised changes what the model is shown on every step, so it lives on the "
                    "model: wire the model into this node and take this node's model output to the sampler.")
            if float(audio_mask) > FROZEN_MASK_BELOW:
                raise ValueError(
                    f"frozen_rows = noised is for a hard freeze, and audio_mask is {float(audio_mask):g}: a row "
                    "the sampler does not hold to the track cannot be shown as the track plus noise. Set "
                    "audio_mask to 0.0, or frozen_rows to clean.")
        video, target_audio = _av_streams(latent["samples"])
        audio_t = int(target_audio.shape[-1])
        spans = parse_freeze_spans(freeze_spans, audio_t)
        in_channels = int(audio["waveform"].shape[1]) if isinstance(audio, Mapping) and isinstance(audio.get("waveform"), torch.Tensor) else -1
        waveform, rate, fixes = _stereo(audio)
        piece, start_step, vae_rate, padded_steps = slice_window(
            waveform, rate, audio_vae, start_seconds, audio_t)
        piece, level_fixes = condition_level(piece, level)
        fixes += level_fixes
        # What the VAE is about to see, stated so a wrong input cannot pass
        # quietly: the vendor's path takes float PCM in [-1, 1] at 32 kHz,
        # stereo, with no gain or normalisation (docs/core/h3_audio_freeze.md
        # section 9). Anything outside that is reported, not corrected.
        peak = float(piece.abs().max()) if piece.numel() else 0.0
        rms = float(piece.pow(2).mean().sqrt()) if piece.numel() else 0.0
        level_note = ""
        if peak > 1.0:
            level_note = f" PEAK {peak:.3f} still exceeds 1.0 (level={level}): the VAE was trained on [-1, 1];"
        elif peak < 1e-4:
            level_note = " the window is silent;"

        # Core's own call shape: VAE.encode takes [B, samples, channels].
        z = audio_vae.encode(piece.movedim(1, -1))
        if tuple(z.shape[:3]) != tuple(target_audio.shape[:3]) or int(z.shape[-1]) != audio_t:
            raise ValueError(
                f"audio VAE returned {tuple(z.shape)} for a {audio_t}-step window; the "
                f"target audio latent is {tuple(target_audio.shape)}. The encoder did not "
                "land on the grid this node cut, which is a contract error, not something "
                "to pad over.")
        z = z.to(device=target_audio.device, dtype=target_audio.dtype)

        out = latent.copy()
        out["samples"] = comfy.nested_tensor.NestedTensor((video, z))
        out["noise_mask"] = freeze_masks(
            video, z, audio_mask, latent.get("noise_mask"), freeze_spans=spans
        )

        clip_audio = {"waveform": piece, "sample_rate": vae_rate}
        mask_noop = float(audio_mask) >= 1.0 - FROZEN_MASK_BELOW
        if spans:
            frozen_steps = sum(e - s for s, e in spans)
            open_steps = audio_t - frozen_steps
            span_desc = ", ".join(
                f"{s / AUDIO_LATENT_FPS:.3f}-{e / AUDIO_LATENT_FPS:.3f}s" for s, e in spans
            )
            if frozen_steps < audio_t:
                freeze_lead = (
                    f"froze {frozen_steps} of {audio_t} audio latent steps "
                    f"({frozen_steps / AUDIO_LATENT_FPS:.3f}s of {audio_t / AUDIO_LATENT_FPS:.3f}s) "
                    f"from step {start_step} ({start_step / AUDIO_LATENT_FPS:.3f}s) of the track; "
                )
                span_note = (
                    f"partial freeze spans [{span_desc}] ({frozen_steps} frozen steps, "
                    f"{open_steps} open steps; decode with MiniMaxH3DecodeAudio for open regions); "
                )
            else:
                freeze_lead = (
                    f"froze {audio_t} audio latent steps ({audio_t / AUDIO_LATENT_FPS:.3f}s) from "
                    f"step {start_step} ({start_step / AUDIO_LATENT_FPS:.3f}s) of the track; "
                )
                span_note = f"freeze spans [{span_desc}] (full clip covered); "
        else:
            freeze_lead = (
                f"froze {audio_t} audio latent steps ({audio_t / AUDIO_LATENT_FPS:.3f}s) from "
                f"step {start_step} ({start_step / AUDIO_LATENT_FPS:.3f}s) of the track; "
            )
            span_note = ""

        if mask_noop:
            if spans:
                mask_noop_note = (
                    "WARNING: audio_mask >= 0.999 is dropped by core, making freeze_spans "
                    "a no-op (no audio rows frozen); "
                )
                logger.warning(
                    "[h3] MiniMaxH3FreezeAudio: audio_mask=%g >= 0.999 makes freeze_spans a no-op",
                    float(audio_mask),
                )
            else:
                mask_noop_note = "WARNING: audio_mask >= 0.999 is dropped by core (no audio rows frozen); "
        else:
            mask_noop_note = ""

        pad_note = ""
        if padded_steps:
            if spans:
                valid_end = audio_t - padded_steps
                overlap_steps = sum(max(0, e - max(s, valid_end)) for s, e in spans)
                if overlap_steps > 0:
                    pad_note = (
                        f"WARNING: {overlap_steps} frozen step(s) overlap {padded_steps} trailing "
                        f"silence-padded step(s) past track EOF ({valid_end / AUDIO_LATENT_FPS:.3f}s); "
                    )
                    logger.warning(
                        "[h3] MiniMaxH3FreezeAudio: %d frozen step(s) overlap trailing silence past track EOF (%.3fs)",
                        overlap_steps,
                        valid_end / AUDIO_LATENT_FPS,
                    )
            else:
                pad_note = f"{padded_steps} trailing steps are silence (the track ran out); "

        report = (
            freeze_lead
            + span_note
            + f"audio_mask {float(audio_mask):g}; "
            + mask_noop_note
            + ("frozen rows shown noised to the audio stream's level each step, one fixed draw; "
               if frozen_rows == "noised" else "frozen rows shown clean; ")
            + pad_note
            + f"video mask {'kept from input' if latent.get('noise_mask') is not None else 'all ones'}; "
            + f"source {rate} Hz {in_channels} ch -> {vae_rate} Hz stereo "
            + ("(resampled, " + RESAMPLER + ")" if rate != vae_rate else "(no resample)")
            + ("; " + "; ".join(fixes) if fixes else "")
            + f"; peak {peak:.3f} rms {rms:.4f};" + level_note
        )
        logger.info("[h3] MiniMaxH3FreezeAudio: %s", report)
        if frozen_rows == "noised":
            model = model.clone()
            model.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, NOISED_ROWS_WRAPPER_KEY, noised_rows_wrapper())
        return io.NodeOutput(out, clip_audio, report, model)


# ---------------------------------------------------------------------------
# The loop: one window of a long track, with the previous window's tail frozen
# in as context. The LTX pack's geometry (window, context, stride) on H3's grid.

def pixel_frames(latent_t: int) -> int:
    return sum(FRAME_PER_TOKEN[k % len(FRAME_PER_TOKEN)] for k in range(int(latent_t)))


def window_geometry(latent_t: int, context_frames: int) -> dict:
    """Frames, context steps and stride for one window, or raise naming the rule broken.

    Three rules, all derived from core's grid and stated in
    docs/core/h3_audio_freeze.md section 4 step 6:
    - the context is a valid video run (17k + 5 frames) so it maps to whole
      latent steps;
    - it lands on the audio grid (frames * 5/3 whole), so the seam is at an
      audio step: 39, 90, 141, ... frames (39 + 51k);
    - the previous window's tail starts on the run pattern's phase
      ((latent_t - context_steps) % 5 == 0), or the copied latents would
      describe 1-frame and 4-frame steps in the wrong order.
    """
    frames = pixel_frames(latent_t)
    c = int(context_frames)
    if c < 39:
        raise ValueError(
            f"context_frames {c} is below the smallest run on both clocks (39). A window "
            "with no previous window takes no context: leave `previous` unwired.")
    if c % 17 != 5:
        raise ValueError(f"context_frames {c} is not a video run (17k + 5): 39, 56, 73, ...")
    if (c * 5) % 3 != 0:
        raise ValueError(f"context_frames {c} does not land on the audio grid; use 39 + 51k: 39, 90, 141, ...")
    steps = video_latent_t(c)
    if steps >= latent_t:
        raise ValueError(f"context {c} frames ({steps} latent steps) is not shorter than the window ({latent_t} steps)")
    if (latent_t - steps) % len(FRAME_PER_TOKEN) != 0:
        raise ValueError(
            f"a {c}-frame context ({steps} steps) does not start on the run phase of a "
            f"{latent_t}-step window; the tail would be copied out of phase")
    stride = frames - c
    if (stride * 5) % 3 != 0:
        raise ValueError(
            f"a {frames}-frame window with a {c}-frame context strides {stride} frames, which is "
            "not on the audio grid. A chained window must itself land on both clocks: "
            f"39 + 51k frames, so {_CHAIN_WORDS} ({_CHAIN[0] / FPS:.1f} s to {_CHAIN[-1] / FPS:.1f} s in "
            f"{(_CHAIN[1] - _CHAIN[0]) / FPS:.1f} s steps)")
    return {"frames": frames, "context_frames": c, "context_steps": steps,
            "stride_frames": stride, "stride_seconds": stride / FPS}


def no_context_geometry(latent_t: int) -> dict:
    """The first window of a chain: nothing frozen, the whole window strides.

    Reached by NOT wiring `previous`, never by a widget value: a context of
    zero frames is not a run on either clock, and the owner's rule
    (2026-09-13) is that a number never means a mode. `context_frames` and
    `context_steps` are 0 here because that is literally how many are frozen.
    """
    frames = pixel_frames(latent_t)
    return {"frames": frames, "context_frames": 0, "context_steps": 0,
            "stride_frames": frames, "stride_seconds": frames / FPS}


#: The mask the context's latent steps carry: how much of the stream's noise the frames a window inherits are
#: shown with. 0 is what the node has always written: the previous window's frames fed clean on every step,
#: labelled at the conditioning timestep and never moved (`comfy/model_base.py::MiniMaxH3.scale_latent_inpaint`,
#: `comfy/ldm/minimax/model.py::_forward`, `t_pin_v`). Inherited. A value above 0 is REASONED and untested
#: (2026-10-10): core runs a mask value m as that row's own strength ("mask value m puts a row at sigma =
#: m * sigma_stream"), so the context is shown part noised and is redrawn by that share on every step. It is
#: for a continuation that follows its context more than its motion reference; the reference-noise node
#: cannot reach these rows, because masked rows read core's constant and not the payload it sets.
CONTEXT_NOISE = 0.0
CONTEXT_PROFILES = ("flat", "seam_taper")
CONTEXT_PROFILE_DEFAULT = "flat"
SEAM_LOCK_STEPS = 2


def context_noise_schedule(
    n_steps: int,
    context_noise: float,
    context_profile: str = CONTEXT_PROFILE_DEFAULT,
) -> torch.Tensor:
    """Return the per-step noise mask vector [n_steps] for copied context latent steps.

    Supports ``"flat"`` (constant ``context_noise`` across all ``n_steps`` steps) and
    clean-room ``"seam_taper"``, which ramps linearly from ``context_noise`` at step 0
    down to ``0.0`` while locking the final ``SEAM_LOCK_STEPS = 2`` steps (``c-2``,
    ``c-1``) at exact ``0.0`` to preserve H3's causal Video VAE chunk overlap
    (``comfy/ldm/minimax/vae.py``, ``tokens_chunk_size=5``, ``token_overlap=2``, where
    every dual-clock context ``39/90/141`` satisfies ``c % 5 == 2``). Clean-room
    adaptation crediting ``ethanfel/ComfyUI-MiniMaxH3-Context-Loop`` (``Lumifel``
    tapered ramp) and ``roycho87/geiru_context_suite``.
    """
    n_steps = int(n_steps)
    if n_steps < 0:
        raise ValueError(f"context steps n_steps must be >= 0, got {n_steps}")
    noise_f = float(context_noise)
    if not 0.0 <= noise_f <= 1.0:
        raise ValueError(
            f"context_noise {context_noise} is not between 0 (the context shown clean) and 1 (redrawn whole)"
        )
    if context_profile not in CONTEXT_PROFILES:
        raise ValueError(
            f"unknown context_profile {context_profile!r}; expected one of {CONTEXT_PROFILES}"
        )
    if context_profile == "flat":
        return torch.full((n_steps,), noise_f, dtype=torch.float32)
    if n_steps <= SEAM_LOCK_STEPS:
        return torch.zeros((n_steps,), dtype=torch.float32)
    ramp = torch.linspace(noise_f, 0.0, n_steps - SEAM_LOCK_STEPS + 1, dtype=torch.float32)
    return torch.cat([ramp, torch.zeros(SEAM_LOCK_STEPS - 1, dtype=torch.float32)])


class MiniMaxH3FreezeAudioWindow(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3FreezeAudioWindow",
            display_name="MiniMax H3 Freeze Audio Window (loop)",
            category="model/latent/minimax",
            description=(
                "One window of a long track: freezes the track's slice from start_seconds, and, "
                "when a previous window's sampled latent is connected, copies its video latent "
                "tail into this window's head and freezes it as context. Windows may differ in "
                "length (one shot each); the canvas must match. Chain one per window, each "
                "feeding its own sampler, next_start_seconds into the next window's start; drop "
                "trim_frames from each decoded window after the first and concatenate. "
                "span_audio is the track from 0 to the end of this window, for the muxer. "
                "docs/core/h3_audio_freeze.md section 4 step 6."
            ),
            inputs=[
                io.Latent.Input("latent", tooltip="A fresh joint video+audio latent for this window, from the H3 conditioner."),
                io.Vae.Input("audio_vae"),
                io.Audio.Input("audio", tooltip="The whole track."),
                io.Float.Input("start_seconds", default=0.0, min=0.0, max=36000.0, step=0.025,
                               tooltip=("Where in the track this window starts; snaps to the audio latent grid. "
                                        "0 for the first window; wire the previous window's next_start_seconds after that.")),
                io.Int.Input("context_frames", default=39, min=39, max=999, step=51,
                             tooltip=("Frames of the previous window kept as frozen context at the head of "
                                      "this one: a video run that lands on the audio grid, 39, 90, 141 "
                                      "(39 + 51k). Read only when previous is connected; the first window "
                                      "of a chain has no previous and freezes nothing.")),
                io.Latent.Input("previous", optional=True,
                                tooltip=("The previous window's SAMPLED latent (the sampler's output). Windows may "
                                         "differ in length, one shot each, but each must land on both clocks: "
                                         f"{_CHAIN_WORDS} frames. Same canvas.")),
                io.Float.Input("audio_mask", default=0.0, min=0.0, max=1.0, step=0.01),
                io.Combo.Input("level", options=["clip_guard", "peak", "none"], default="clip_guard"),
                io.Latent.Input("track_latent", optional=True,
                                tooltip=("The whole track pre-encoded once by MiniMax H3 Encode Track. When "
                                         "connected, this window's audio rows are sliced from it on the grid "
                                         "instead of encoding the slice, so every window shares the seam's "
                                         "values exactly. `audio` is still needed for the muxer outputs.")),
                # appended 2026-10-10: the context shown weaker (`CONTEXT_NOISE`)
                io.Float.Input("context_noise", default=CONTEXT_NOISE, min=0.0, max=1.0, step=0.05, optional=True,
                               tooltip=("How much noise the frames kept from the previous window are shown with. "
                                        "0 shows them clean and fixed, as always. Higher, the model sees them "
                                        "less sharply and redraws them by that share, so they hold the new "
                                        "frames less tightly; at 1 they are redrawn whole, which is no context. "
                                        "The cost: what the previous window already wrote is not redrawn, so the "
                                        "higher this is, the more this window's first new frame can differ from "
                                        "the last frame written before it. Those frames are not written either "
                                        "way. With no source video the whole of them is redrawn by that share.")),
                # appended 2026-11-16: tapered causal-overlap schedule (`context_profile`)
                io.Combo.Input(
                    "context_profile",
                    options=list(CONTEXT_PROFILES),
                    default=CONTEXT_PROFILE_DEFAULT,
                    optional=True,
                    tooltip=(
                        "How context_noise is distributed across the copied context latent steps. "
                        "'flat' applies context_noise uniformly to every context step (default, matching "
                        "existing graphs). 'seam_taper' linearly ramps from context_noise at the oldest "
                        "context step down to 0.0 while locking the final 2 context steps (c-2, c-1) to 0.0, "
                        "matching the H3 causal Video VAE's token_overlap=2 chunk boundary (c % 5 == 2) so "
                        "autoregressive drift breaks without disturbing the seam frame "
                        "(clean-room adaptation crediting Lumifel & geiru_context_suite)."
                    ),
                ),
            ],
            outputs=[
                io.Latent.Output(display_name="latent"),
                io.Audio.Output(display_name="clip_audio", tooltip="This window's slice, at the VAE's rate."),
                io.Audio.Output(display_name="span_audio", tooltip="The track from its start to the end of this window, for the muxer of the concatenated video."),
                io.Int.Output(display_name="trim_frames", tooltip="Frames to drop from the head of this window's decode: context_frames when previous was connected, else 0."),
                io.Float.Output(display_name="next_start_seconds", tooltip="start_seconds + this window's frames minus the context the NEXT window will keep, if it keeps the same context_frames. Wire into the next window's start_seconds."),
                io.String.Output(display_name="report"),
                io.Audio.Output(display_name="new_audio", tooltip="This window's slice minus its context: the audio for the frames this window adds. Wire into this window's own muxer."),
            ],
        )

    @classmethod
    def execute(cls, latent, audio_vae, audio, start_seconds, context_frames, previous=None,
                audio_mask=0.0, level="clip_guard", track_latent=None,
                context_noise=CONTEXT_NOISE, context_profile=CONTEXT_PROFILE_DEFAULT) -> io.NodeOutput:
        context_noise = float(context_noise)
        if not 0.0 <= context_noise <= 1.0:
            raise ValueError(f"context_noise {context_noise} is not between 0 (the context shown clean) and 1 (redrawn whole)")
        if context_profile not in CONTEXT_PROFILES:
            raise ValueError(
                f"unknown context_profile {context_profile!r}; expected one of {CONTEXT_PROFILES}"
            )
        video, target_audio = _av_streams(latent["samples"])
        latent_t = int(video.shape[2])
        audio_t = int(target_audio.shape[-1])
        has_context = previous is not None
        # This window's own geometry decides what the NEXT window may copy
        # from it (the phase rule); what THIS window copies is checked against
        # the previous window's length below. A first window (no previous)
        # freezes nothing; the widget still names what the NEXT window keeps.
        geo = (window_geometry(latent_t, context_frames) if has_context
               else no_context_geometry(latent_t))
        start_seconds = float(start_seconds)

        waveform, rate, fixes = _stereo(audio)
        vae_rate, hop = audio_grid(audio_vae)
        full = resample(waveform, rate, vae_rate) if rate != vae_rate else waveform
        if track_latent is not None:
            full, level_fixes = condition_level(full, level)
            fixes += level_fixes
            piece, start_step, vae_rate, padded_steps = slice_window(
                full, vae_rate, audio_vae, start_seconds, audio_t)
            zt = track_latent["samples"]
            if getattr(zt, "is_nested", False) or zt.ndim != 4 or int(zt.shape[1]) != int(target_audio.shape[1]):
                raise ValueError(
                    f"track_latent must be the audio latent of the whole track [1, 32, 2, T]; got "
                    f"{tuple(getattr(zt, 'shape', ()))}")
            z = zt[..., start_step:start_step + audio_t]
            short = audio_t - int(z.shape[-1])
            if short > 0:
                if short > padded_steps + 1:
                    raise ValueError(
                        f"the pre-encoded track ends {short} steps before this window does, but the "
                        f"waveform only ran out {padded_steps} steps early: the track latent and the "
                        "audio input are not the same track")
                z = torch.nn.functional.pad(z, (0, short))
            fixes.append("audio rows sliced from the pre-encoded track")
        else:
            piece, start_step, vae_rate, padded_steps = slice_window(
                full, vae_rate, audio_vae, start_seconds, audio_t)
            piece, level_fixes = condition_level(piece, level)
            fixes += level_fixes
            z = audio_vae.encode(piece.movedim(1, -1))
        if tuple(z.shape[:3]) != tuple(target_audio.shape[:3]) or int(z.shape[-1]) != audio_t:
            raise ValueError(
                f"audio VAE returned {tuple(z.shape)} for a {audio_t}-step window; the target "
                f"audio latent is {tuple(target_audio.shape)}")
        z = z.to(device=target_audio.device, dtype=target_audio.dtype)

        video = video.clone()
        video_mask = torch.ones((1, 1) + tuple(video.shape[2:]), dtype=torch.float32)
        c = geo["context_steps"]
        sched = context_noise_schedule(c, context_noise, context_profile)
        if has_context:
            prev_video, _prev_audio = _av_streams(previous["samples"])
            if tuple(prev_video.shape[1:2] + prev_video.shape[3:]) != tuple(video.shape[1:2] + video.shape[3:]):
                raise ValueError(
                    f"previous window's video latent {tuple(prev_video.shape)} does not match this "
                    f"window's canvas {tuple(video.shape)}: windows may differ in length, not in canvas")
            prev_t = int(prev_video.shape[2])
            # the tail copied from the previous window must start on its run phase
            window_geometry(prev_t, int(context_frames))
            video[:, :, :c] = prev_video[:, :, prev_t - c:].to(device=video.device, dtype=video.dtype)
            video_mask[:, :, :c] = sched.view(1, 1, c, 1, 1)
        out = latent.copy()
        out["samples"] = comfy.nested_tensor.NestedTensor((video, z))
        audio_part = torch.full((1, 1) + tuple(z.shape[2:]), float(audio_mask), dtype=torch.float32)
        out["noise_mask"] = comfy.nested_tensor.NestedTensor((video_mask, audio_part))

        # the track from 0 to the end of this window, on the same grid, for the muxer
        end = (start_step + audio_t) * hop
        span = full[..., :end]
        if span.shape[-1] < end:
            span = torch.nn.functional.pad(span, (0, end - span.shape[-1]))
        if track_latent is None:
            span, _ = condition_level(span.contiguous(), level)
        else:
            span = span.contiguous()

        trim = int(geo["context_frames"]) if has_context else 0
        # what the next window starts at if it keeps context_frames of this one
        # A first window that no window can follow (it is off the audio grid, or no longer than the context a next
        # one would keep) is a window that stands alone, `loop_plan.stands_alone`: nothing is asked of a next
        # window's geometry, and the next start is simply where this one ends. Until 2026-10-13 the next window's
        # geometry was demanded of every window, which refused every length but the chained ones.
        alone = not has_context and ((geo["frames"] * 5) % 3 != 0 or video_latent_t(int(context_frames)) >= latent_t)
        next_start = start_seconds + (geo["frames"] / FPS if alone else window_geometry(latent_t, int(context_frames))["stride_seconds"])
        report = (
            f"window from {start_seconds:.3f}s: {geo['frames']} frames, context {geo['context_frames']} frames "
            f"({c} latent steps{' copied from the previous window and frozen' if has_context else ''}"
            + (
                f", tapered from noise {context_noise:g} to 0 with the last {SEAM_LOCK_STEPS} context steps locked clean at the seam"
                if (has_context and context_noise > 0 and context_profile == "seam_taper")
                else (
                    f", shown at noise {context_noise:g} and redrawn by that share: this window may not start where the last one ended"
                    if (has_context and context_noise > 0)
                    else ""
                )
            )
            + "), "
            f"{'no window can follow this one; it ends' if alone else 'next window starts'} at {next_start:.3f}s; track from step {start_step} ({start_seconds:.3f}s), "
            f"{audio_t} steps frozen at mask {float(audio_mask):g}"
            + (f", {padded_steps} trailing steps silent" if padded_steps else "")
            + f"; trim {trim} frames from this window's decode; source {rate} Hz -> {vae_rate} Hz"
            + ("; " + "; ".join(fixes) if fixes else "")
        )
        logger.info("[h3] MiniMaxH3FreezeAudioWindow: %s", report)
        # the window's audio minus its context, on the grid: context_frames * 5/3 steps
        ctx_steps = int(round(trim * AUDIO_LATENT_FPS / FPS)) if trim else 0
        new_audio = {"waveform": piece[..., ctx_steps * hop:].contiguous(), "sample_rate": vae_rate}
        return io.NodeOutput(out, {"waveform": piece, "sample_rate": vae_rate},
                             {"waveform": span, "sample_rate": vae_rate}, trim, next_start, report, new_audio)


def encode_track_once(audio_vae, audio, level: str = "clip_guard"):
    """Resample, level-condition, and VAE-encode the whole track once, returning `(track_latent, report, meta)`."""
    waveform, rate, fixes = _stereo(audio)
    vae_rate, hop = audio_grid(audio_vae)
    if rate != vae_rate:
        waveform = resample(waveform, rate, vae_rate)
    waveform, level_fixes = condition_level(waveform, level)
    fixes += level_fixes
    total_samples = int(waveform.shape[-1])
    padded = right_pad_to_hop(waveform, hop)
    z = audio_vae.encode(padded.movedim(1, -1))
    report = (f"encoded {int(z.shape[-1])} audio latent steps ({z.shape[-1] / AUDIO_LATENT_FPS:.3f}s) "
              f"from {rate} Hz {int(audio['waveform'].shape[1])} ch"
              + ("; " + "; ".join(fixes) if fixes else ""))
    logger.info("[h3] MiniMaxH3EncodeTrack: %s", report)
    meta = {
        "source_rate": rate,
        "vae_rate": vae_rate,
        "hop": hop,
        "samples": total_samples,
        "fixes": list(fixes),
    }
    return {"samples": z}, report, meta


def freeze_window_from_track_latent(
    latent,
    audio_vae,
    track_latent,
    track_samples: int,
    source_rate: int,
    start_seconds: float,
    context_frames: int,
    *,
    previous=None,
    audio_mask: float = 0.0,
    context_noise: float = CONTEXT_NOISE,
    context_profile: str = CONTEXT_PROFILE_DEFAULT,
    base_fixes=(),
):
    """Slice a pre-encoded `track_latent` + build `noise_mask` with zero resampling or waveform copies.

    Internal fast path for `MiniMaxH3AudioFreezeSong`, producing identical `(wlatent, trim,
    next_start, report)` to `MiniMaxH3FreezeAudioWindow.execute(..., track_latent=track_latent)`
    without re-resampling the song or allocating unused `clip_audio`/`span`/`new_audio` buffers.
    """
    context_noise = float(context_noise)
    if not 0.0 <= context_noise <= 1.0:
        raise ValueError(f"context_noise {context_noise} is not between 0 (the context shown clean) and 1 (redrawn whole)")
    if context_profile not in CONTEXT_PROFILES:
        raise ValueError(
            f"unknown context_profile {context_profile!r}; expected one of {CONTEXT_PROFILES}"
        )
    video, target_audio = _av_streams(latent["samples"])
    latent_t = int(video.shape[2])
    audio_t = int(target_audio.shape[-1])
    has_context = previous is not None
    geo = (window_geometry(latent_t, context_frames) if has_context
           else no_context_geometry(latent_t))
    start_seconds = float(start_seconds)

    vae_rate, hop = audio_grid(audio_vae)
    start_step = int(round(start_seconds * AUDIO_LATENT_FPS))
    if start_step < 0:
        raise ValueError(f"start_seconds {start_seconds} is before the song starts")
    want = int(audio_t) * hop
    start = start_step * hop
    total = int(track_samples)
    if start >= total:
        raise ValueError(
            f"start_seconds {start_seconds} ({start_step} latent steps) is past the "
            f"end of the audio ({total / vae_rate:.3f}s)")
    avail = min(total - start, want)
    short_samples = want - avail
    padded_steps = math.ceil(short_samples / hop) if short_samples > 0 else 0

    zt = track_latent["samples"]
    if getattr(zt, "is_nested", False) or zt.ndim != 4 or int(zt.shape[1]) != int(target_audio.shape[1]):
        raise ValueError(
            f"track_latent must be the audio latent of the whole track [1, 32, 2, T]; got "
            f"{tuple(getattr(zt, 'shape', ()))}")
    z = zt[..., start_step:start_step + audio_t]
    short = audio_t - int(z.shape[-1])
    if short > 0:
        if short > padded_steps + 1:
            raise ValueError(
                f"the pre-encoded track ends {short} steps before this window does, but the "
                f"waveform only ran out {padded_steps} steps early: the track latent and the "
                "audio input are not the same track")
        z = torch.nn.functional.pad(z, (0, short))
    if tuple(z.shape[:3]) != tuple(target_audio.shape[:3]) or int(z.shape[-1]) != audio_t:
        raise ValueError(
            f"audio VAE returned {tuple(z.shape)} for a {audio_t}-step window; the target "
            f"audio latent is {tuple(target_audio.shape)}")
    z = z.to(device=target_audio.device, dtype=target_audio.dtype)

    video = video.clone()
    video_mask = torch.ones((1, 1) + tuple(video.shape[2:]), dtype=torch.float32)
    c = geo["context_steps"]
    sched = context_noise_schedule(c, context_noise, context_profile)
    if has_context:
        prev_video, _prev_audio = _av_streams(previous["samples"])
        if tuple(prev_video.shape[1:2] + prev_video.shape[3:]) != tuple(video.shape[1:2] + video.shape[3:]):
            raise ValueError(
                f"previous window's video latent {tuple(prev_video.shape)} does not match this "
                f"window's canvas {tuple(video.shape)}: windows may differ in length, not in canvas")
        prev_t = int(prev_video.shape[2])
        window_geometry(prev_t, int(context_frames))
        video[:, :, :c] = prev_video[:, :, prev_t - c:].to(device=video.device, dtype=video.dtype)
        video_mask[:, :, :c] = sched.view(1, 1, c, 1, 1)
    out = latent.copy()
    out["samples"] = comfy.nested_tensor.NestedTensor((video, z))
    audio_part = torch.full((1, 1) + tuple(z.shape[2:]), float(audio_mask), dtype=torch.float32)
    out["noise_mask"] = comfy.nested_tensor.NestedTensor((video_mask, audio_part))

    trim = int(geo["context_frames"]) if has_context else 0
    alone = not has_context and ((geo["frames"] * 5) % 3 != 0 or video_latent_t(int(context_frames)) >= latent_t)
    next_start = start_seconds + (geo["frames"] / FPS if alone else window_geometry(latent_t, int(context_frames))["stride_seconds"])
    fixes = list(base_fixes) + ["audio rows sliced from the pre-encoded track"]
    report = (
        f"window from {start_seconds:.3f}s: {geo['frames']} frames, context {geo['context_frames']} frames "
        f"({c} latent steps{' copied from the previous window and frozen' if has_context else ''}"
        + (
            f", tapered from noise {context_noise:g} to 0 with the last {SEAM_LOCK_STEPS} context steps locked clean at the seam"
            if (has_context and context_noise > 0 and context_profile == "seam_taper")
            else (
                f", shown at noise {context_noise:g} and redrawn by that share: this window may not start where the last one ended"
                if (has_context and context_noise > 0)
                else ""
            )
        )
        + "), "
        f"{'no window can follow this one; it ends' if alone else 'next window starts'} at {next_start:.3f}s; track from step {start_step} ({start_seconds:.3f}s), "
        f"{audio_t} steps frozen at mask {float(audio_mask):g}"
        + (f", {padded_steps} trailing steps silent" if padded_steps else "")
        + f"; trim {trim} frames from this window's decode; source {int(source_rate)} Hz -> {vae_rate} Hz"
        + ("; " + "; ".join(fixes) if fixes else "")
    )
    logger.info("[h3] MiniMaxH3FreezeAudioWindow: %s", report)
    return out, trim, next_start, report


class MiniMaxH3EncodeTrack(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3EncodeTrack",
            display_name="MiniMax H3 Encode Track (once)",
            category="model/latent/minimax",
            description=(
                "Encode a whole track with the H3 audio VAE once, on the audio latent grid, "
                "for the window nodes to slice. Same fixes as the freeze node (rate, channels, "
                "level). The encoder is convolutional, so a window sliced from this latent "
                "carries the same seam values as its neighbour."
            ),
            inputs=[
                io.Vae.Input("audio_vae"),
                io.Audio.Input("audio"),
                io.Combo.Input("level", options=["clip_guard", "peak", "none"], default="clip_guard"),
            ],
            outputs=[io.Latent.Output(display_name="track_latent"), io.String.Output(display_name="report")],
        )

    @classmethod
    def execute(cls, audio_vae, audio, level="clip_guard") -> io.NodeOutput:
        track_latent, report, _meta = encode_track_once(audio_vae, audio, level)
        return io.NodeOutput(track_latent, report)


def _write_wav(path: str, waveform: torch.Tensor, rate: int) -> None:
    """[1, C, L] float in [-1, 1] to 16-bit PCM WAV, with the stdlib only."""
    x = waveform[0].clamp(-1.0, 1.0).transpose(0, 1).contiguous()  # [L, C]
    pcm = (x * 32767.0).round().to(torch.int16).cpu().numpy().tobytes()
    with wave.open(path, "wb") as w:
        w.setnchannels(int(x.shape[1]))
        w.setsampwidth(2)
        w.setframerate(int(rate))
        w.writeframes(pcm)


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("ffmpeg is not on PATH and imageio_ffmpeg is not installed") from exc


def _parse_blocks(text: str, count: int = 50):
    """"all", or ranges like "0-9,20,30-49" -> a frozenset of block indices."""
    text = (text or "all").strip().lower()
    if text in ("", "all"):
        return None
    out = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    bad = [i for i in out if i < 0 or i >= count]
    if bad:
        raise ValueError(f"blocks {sorted(bad)} are outside 0..{count - 1}")
    return frozenset(out)


AUDIO_GAIN_MODES = ("kv_scale", "lse_balance")
AUDIO_GAIN_MODE_DEFAULT = "kv_scale"


class MiniMaxH3AudioAttentionGain(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3AudioAttentionGain",
            display_name="MiniMax H3 Audio Attention Gain",
            category="model/patches/minimax",
            is_deprecated=True,
            description=(
                "Deprecated — superseded by MiniMaxH3QueryRouter and MiniMaxH3ClauseVolume. "
                "A knob on how much the audio rows weigh in attention (docs/core/h3_audio_freeze.md, "
                "the lane's 'more audio influence' ask). In 'kv_scale' mode, key_gain scales the audio "
                "rows' keys and value_gain scales what they contribute; in 'lse_balance' mode, key_gain "
                "acts as a mass-conserving within-slice LSE factor (`A` = audio rows vs complement "
                "for video queries via FlashAttention-2 / `sage-fork` `return_lse=True`). Both 1.0 is "
                "inert. On 6-step Pika (2026-11-16 Gate 1 probe, aligning with roycho87/NerdNotes "
                "block-split findings), blocks='all' collapses into dark static while scoping "
                "blocks='0-29' keeps early/mid structure-motion blocks active and avoids late-block "
                "(30-49) visual exposure overwrite."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Float.Input("key_gain", default=1.0, min=0.1, max=8.0, step=0.05),
                io.Float.Input("value_gain", default=1.0, min=0.1, max=8.0, step=0.05),
                io.Float.Input("start_percent", default=0.0, min=0.0, max=1.0, step=0.01),
                io.Float.Input("end_percent", default=1.0, min=0.0, max=1.0, step=0.01),
                io.String.Input(
                    "blocks",
                    default="all",
                    tooltip="all, or ranges like 0-29,30-49 (on 6-step Pika use '0-29' to avoid late-block visual collapse).",
                ),
                io.Boolean.Input("include_reference_rows", default=False,
                                 tooltip="Also scale reference and guide audio rows, not only the target audio rows."),
                io.Combo.Input(
                    "mode",
                    options=list(AUDIO_GAIN_MODES),
                    default=AUDIO_GAIN_MODE_DEFAULT,
                    optional=True,
                    tooltip=(
                        "'kv_scale' (default): scales audio K and V tensors in-place. "
                        "'lse_balance': treats key_gain as a mass-conserving LSE weight for target "
                        "video queries attending audio rows (runs via FlashAttention-2 / `sage-fork` "
                        "`return_lse=True` and routes Sol blocks through its dense fallback)."
                    ),
                ),
            ],
            outputs=[io.Model.Output(display_name="model")],
        )

    @classmethod
    def execute(cls, model, key_gain, value_gain, start_percent, end_percent, blocks="all",
                include_reference_rows=False, mode=AUDIO_GAIN_MODE_DEFAULT) -> io.NodeOutput:
        if mode not in AUDIO_GAIN_MODES:
            raise ValueError(f"unknown MiniMaxH3AudioAttentionGain mode {mode!r}; expected {AUDIO_GAIN_MODES}")
        kg = float(key_gain)
        vg = float(value_gain)
        ms = model.get_model_object("model_sampling")
        sigma_start = float(ms.percent_to_sigma(start_percent))
        sigma_end = float(ms.percent_to_sigma(end_percent))
        n_blocks = 50
        if hasattr(model, "get_model_object"):
            try:
                dm = model.get_model_object("diffusion_model")
                dm_blocks = getattr(dm, "blocks", None)
                if dm_blocks is not None:
                    n_blocks = len(dm_blocks)
            except Exception:
                pass
        blk_set = _parse_blocks(blocks, n_blocks)

        m = model.clone()
        opts = m.model_options["transformer_options"] = dict(m.model_options.get("transformer_options") or {})

        if mode == "lse_balance":
            # Install `audio_gain` beneath `lse_balance` when `vg != 1.0` so `lse_balance` stays
            # outermost (handles active LSE blocks via its built-in `apply_audio_gain`) while
            # `kg == 1.0` or fallback blocks still reach `audio_gain`.
            if abs(vg - 1.0) > 1e-6:
                m = install_audio_gain_override(m)
                opts = m.model_options["transformer_options"] = dict(m.model_options.get("transformer_options") or {})
                opts["minimax_h3_audio_gain"] = {
                    "key_gain": 1.0,
                    "value_gain": vg,
                    "sigma_start": sigma_start,
                    "sigma_end": sigma_end,
                    "blocks": blk_set,
                    "include_reference_rows": bool(include_reference_rows),
                }
            else:
                opts.pop("minimax_h3_audio_gain", None)

            if abs(kg - 1.0) > 1e-6:
                m = install_lse_balance_override(m)
                opts = m.model_options["transformer_options"] = dict(m.model_options.get("transformer_options") or {})
                kinds_a = {"audio"} | ({"ref_audio", "cond_audio"} if include_reference_rows else set())
                opts["minimax_h3_lse_balance"] = {
                    "weight": kg,
                    "kinds_a": kinds_a,
                    "kinds_b": None,
                    "query_kinds": {"video"},
                    "sigma_start": sigma_start,
                    "sigma_end": sigma_end,
                    "blocks": blk_set,
                    "require_layout": True,
                }
            else:
                opts.pop("minimax_h3_lse_balance", None)
            logger.info("[h3] MiniMaxH3AudioAttentionGain (lse_balance): kg=%s vg=%s", kg, vg)
            return io.NodeOutput(m)

        opts.pop("minimax_h3_lse_balance", None)
        if abs(kg - 1.0) <= 1e-6 and abs(vg - 1.0) <= 1e-6:
            opts.pop("minimax_h3_audio_gain", None)
            return io.NodeOutput(m)
        m = install_audio_gain_override(m)
        opts = m.model_options["transformer_options"] = dict(m.model_options.get("transformer_options") or {})
        opts.pop("minimax_h3_lse_balance", None)
        opts["minimax_h3_audio_gain"] = {
            "key_gain": kg, "value_gain": vg,
            "sigma_start": sigma_start,
            "sigma_end": sigma_end,
            "blocks": blk_set,
            "include_reference_rows": bool(include_reference_rows),
        }
        logger.info("[h3] MiniMaxH3AudioAttentionGain: %s", opts["minimax_h3_audio_gain"])
        return io.NodeOutput(m)


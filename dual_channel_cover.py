"""Dual-channel audio freeze & Stage-2 unfreeze nodes for 1-pass H3 covers.

`H3-AudioVAE` is dual-mono (`[B, C, 2, T]`), while stereo correlation and
timbre consistency are learned inside MiniMax H3's 50-block AV DiT, which also
supports per-channel `audio_denoise_mask` (`comfy/model_base.py`). Together,
these two nodes implement 1-pass dual-channel audio unfreeze covers:

1. `MiniMaxH3FreezeAudioChannel`: before Stage-1 `SamplerCustomAdvanced`,
   writes a stereo-balanced, attenuated source guide track into one latent
   channel (`left` or `right`) with `audio_denoise_mask = 0.0` on that channel
   and `1.0` on the open channel. Stage 1 denoises video and the open audio
   channel jointly against `<Picture 1..N>`, `<Audio 1>`, and `<d>` lyrics.
2. `MiniMaxH3UnfreezeAudioChannel`: at `unfreeze_step` (`SplitSigmas` boundary),
   splices Stage-1's clean open-channel `x0` (`denoised` output of
   `SamplerCustomAdvanced`, already unscaled by `process_latent_out`) into the
   previously frozen channel, drops `noise_mask`, and emits a selective
   `NOISE` generator (`_SelectiveChannelNoise`) that injects fresh Gaussian
   noise only on the newly unfrozen channel while keeping video and the open
   audio channel at zero additional noise for bit-exact carried ODE
   continuation across Stage 2.

Empirical status & open questions (`2026-12-02..12-03`, see
`docs/cross_modal_reinterpretation.md` §3.5 and §4.5):
- `ModelSamplingAV` carry algebra (`shift_v=12.0, shift_a=3.0`, `S=4.0`) and
  channel-major `audio_denoise_mask` slicing are bit-exact (`<= 3e-16`).
- On `Base-28` Kurt × Espresso (`2026-12-02`, full-mix `<Audio 1>`), `step 17..20`
  scored high crest/flatness (`16.9..18.1 dB`, `0.65..0.69`, `LRh +0.34..+0.39`)
  while trading key/melody lock against voice transfer. On `Björk × Stay`
  (`2026-12-03`, `Base-16`, `step 8/16`, solo-vocal `<Audio 1>` capped at `8.0 s`,
  `non_diegetic_music: N/A`), the output sounded compressed/tin-can by the
  owner's ear (`LRh +0.23`, `CR 14.0`). Currently parked/experimental behind
  full-stereo 2-pass (`--mode 2pass`).
- **[OPEN]:** Because `bjork_stay_b16_solo_step8` confounded 4 variables (`Base-16`,
  independent fresh Left noise `seed + 1009`, solo-vocal `<Audio 1>`, and a
  cappella prompt) and full-stereo 2-pass renders also hit `LRh +0.24..+0.33`,
  neither the exact tin-can driver nor a zero-fresh-noise unfreeze (`x_L = x_R`
  from Stage-1 `s1_a[open_idx]` without independent `eps_L`) has been isolated yet.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping

import torch
from comfy_api.latest import io

import comfy.nested_tensor

from .audio_freeze import _av_streams, _stereo, condition_level, slice_window
from .h3_audio_rules import AUDIO_HOP_LENGTH

logger = logging.getLogger(__name__)

_CHANNELS = ("left", "right")
_UNFREEZE_MODES = ("from_mask", "left", "right")


class _SelectiveChannelNoise:
    """ComfyUI `NOISE` object injecting noise into one H3 audio channel only."""

    def __init__(self, seed: int, channel_idx: int) -> None:
        self._seed = int(seed)
        self._channel_idx = int(channel_idx)

    @property
    def seed(self) -> int:
        return self._seed

    def generate_noise(self, input_latent: Mapping[str, object]) -> comfy.nested_tensor.NestedTensor:
        video, audio = _av_streams(input_latent["samples"])
        zeros_v = torch.zeros(video.shape, dtype=torch.float32, device="cpu")
        noise_a = torch.zeros(audio.shape, dtype=torch.float32, device="cpu")
        gen = torch.Generator(device="cpu")
        gen.manual_seed(self._seed)
        eps = torch.randn(
            (int(audio.shape[0]), int(audio.shape[1]), 1, int(audio.shape[3])),
            generator=gen,
            dtype=torch.float32,
            device="cpu",
        )
        noise_a[:, :, self._channel_idx : self._channel_idx + 1, :] = eps
        return comfy.nested_tensor.NestedTensor((zeros_v, noise_a))


def _channel_index(name: str) -> int:
    if name == "left":
        return 0
    if name == "right":
        return 1
    raise ValueError(f"channel must be 'left' or 'right', got {name!r}")


def _resolve_unfreeze_channel(samples: Mapping[str, object], channel: str) -> int:
    if channel != "from_mask":
        return _channel_index(channel)
    mask = samples.get("noise_mask") if isinstance(samples, Mapping) else None
    if mask is None or not getattr(mask, "is_nested", False):
        raise ValueError(
            "MiniMaxH3UnfreezeAudioChannel(channel='from_mask') requires Stage-1 "
            "samples to carry a nested (video, audio) noise_mask"
        )
    parts = list(mask.unbind())
    if len(parts) < 2 or parts[1].ndim != 4 or int(parts[1].shape[2]) != 2:
        raise ValueError(
            "MiniMaxH3UnfreezeAudioChannel expected audio mask shape [B, C, 2, T], "
            f"got {tuple(parts[1].shape) if len(parts) >= 2 else ()}"
        )
    am = parts[1]
    m0 = float(am[:, :, 0, :].mean().item())
    m1 = float(am[:, :, 1, :].mean().item())
    c0_frozen, c0_open = m0 <= 0.1, m0 >= 0.9
    c1_frozen, c1_open = m1 <= 0.1, m1 >= 0.9
    if c0_frozen and c1_open:
        return 0
    if c1_frozen and c0_open:
        return 1
    raise ValueError(
        "MiniMaxH3UnfreezeAudioChannel(channel='from_mask') requires one frozen "
        f"(<=0.1) and one open (>=0.9) channel; got means ({m0:.3f}, {m1:.3f})"
    )


class MiniMaxH3FreezeAudioChannel(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3FreezeAudioChannel",
            display_name="MiniMax H3 Freeze Audio Channel",
            category="model/latent/minimax",
            is_experimental=True,
            description=(
                "Experimental (parked asymmetric dual-channel cover lane). "
                "Encode an audio slice and freeze only one stereo latent channel "
                "(left or right) while leaving the opposite channel open (mask=1.0) "
                "for joint Stage-1 synthesis before unfreezing."
            ),
            inputs=[
                io.Latent.Input("latent", tooltip="Joint AV latent from H3 conditioning."),
                io.Vae.Input("audio_vae", tooltip="The H3 audio VAE."),
                io.Audio.Input("audio", tooltip="Source guide track to freeze into one channel."),
                io.Float.Input(
                    "start_seconds",
                    default=0.0,
                    min=0.0,
                    max=36000.0,
                    step=0.025,
                    tooltip="Window start time in seconds, snapped to the 40 Hz audio latent grid.",
                ),
                io.Combo.Input(
                    "frozen_channel",
                    options=list(_CHANNELS),
                    default="left",
                    tooltip="Which latent channel carries the frozen guide track.",
                ),
                io.Float.Input(
                    "gain_db",
                    default=-10.0,
                    min=-36.0,
                    max=12.0,
                    step=0.5,
                    tooltip="Gain applied to the source slice before VAE encoding (dB).",
                ),
                io.Boolean.Input(
                    "mono_mix",
                    default=True,
                    tooltip="Sum stereo channels to balanced mono before encoding so the frozen channel misses nothing.",
                ),
                io.Combo.Input(
                    "level",
                    options=["clip_guard", "peak", "none"],
                    default="clip_guard",
                    tooltip="Waveform level conditioning applied after gain and mono mixdown.",
                ),
            ],
            outputs=[
                io.Latent.Output(display_name="latent", tooltip="AV latent with one channel frozen and nested noise_mask attached."),
                io.Audio.Output(display_name="clip_audio", tooltip="Processed 32 kHz audio slice as fed to the audio VAE."),
                io.String.Output(display_name="report"),
            ],
        )

    @classmethod
    def execute(
        cls,
        latent,
        audio_vae,
        audio,
        start_seconds: float = 0.0,
        frozen_channel: str = "left",
        gain_db: float = -10.0,
        mono_mix: bool = True,
        level: str = "clip_guard",
    ) -> io.NodeOutput:
        video, target_audio = _av_streams(latent["samples"])
        audio_t = int(target_audio.shape[-1])
        ch_idx = _channel_index(frozen_channel)

        waveform, rate, fixes = _stereo(audio)
        piece, start_step, vae_rate, padded_steps = slice_window(
            waveform, rate, audio_vae, start_seconds, audio_t
        )
        if mono_mix:
            piece = piece.mean(dim=1, keepdim=True).repeat(1, 2, 1)
            fixes.append("mono-mixed to both channels")
        lin_gain = 10.0 ** (float(gain_db) / 20.0)
        piece = piece * lin_gain
        fixes.append(f"gain {float(gain_db):+.1f} dB")
        piece, level_fixes = condition_level(piece, level)
        fixes += level_fixes

        encoded = audio_vae.encode(piece.movedim(1, -1))
        if encoded.ndim != 4 or int(encoded.shape[2]) != 2 or int(encoded.shape[-1]) != audio_t:
            raise ValueError(
                f"MiniMaxH3FreezeAudioChannel expected encoded shape [1, C, 2, {audio_t}], "
                f"got {tuple(encoded.shape)} (hop={AUDIO_HOP_LENGTH})"
            )

        out_audio = target_audio.clone().to(dtype=encoded.dtype)
        out_audio[:, :, ch_idx : ch_idx + 1, :] = encoded[:, :, ch_idx : ch_idx + 1, :].to(
            device=out_audio.device, dtype=out_audio.dtype
        )

        existing = latent.get("noise_mask") if isinstance(latent, Mapping) else None
        video_mask = torch.ones((1, 1) + tuple(video.shape[2:]), dtype=torch.float32)
        if existing is not None:
            if not getattr(existing, "is_nested", False):
                raise ValueError(
                    "the incoming latent carries a flat noise_mask, which is what stock "
                    "SetLatentNoiseMask writes; on an H3 AV latent the sampler pads a ones "
                    "mask for the audio stream and unfreezes the channel silently."
                )
            parts = list(existing.unbind())
            if parts and tuple(parts[0].shape[-3:]) == tuple(video.shape[2:]):
                video_mask = parts[0].to(torch.float32).reshape((1, 1) + tuple(video.shape[2:]))
            else:
                raise ValueError(
                    "incoming nested noise_mask video shape "
                    f"{tuple(parts[0].shape) if parts else ()} does not match video {tuple(video.shape)}"
                )

        audio_mask = torch.ones((1, 1, 2, audio_t), dtype=torch.float32)
        audio_mask[:, :, ch_idx, :] = 0.0
        noise_mask = comfy.nested_tensor.NestedTensor((video_mask, audio_mask))

        out = dict(latent)
        out["samples"] = comfy.nested_tensor.NestedTensor((video, out_audio))
        out["noise_mask"] = noise_mask
        report = (
            f"froze channel={frozen_channel} (idx={ch_idx}) at step={start_step} "
            f"({start_step / 40.0:.3f}s), audio_t={audio_t}, padded_steps={padded_steps}; "
            + "; ".join(fixes)
        )
        logger.info("[h3] MiniMaxH3FreezeAudioChannel: %s", report)
        return io.NodeOutput(out, {"waveform": piece.to(torch.float32).cpu(), "sample_rate": vae_rate}, report)


class MiniMaxH3UnfreezeAudioChannel(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3UnfreezeAudioChannel",
            display_name="MiniMax H3 Unfreeze Audio Channel",
            category="model/latent/minimax",
            is_experimental=True,
            description=(
                "Experimental (parked asymmetric dual-channel cover lane). "
                "Hand off Stage-1 output (`samples` and `denoised` from SamplerCustomAdvanced) "
                "to Stage-2 stereo sampling: fills the frozen channel with the open channel's clean "
                "x0 prediction, strips `noise_mask`, and returns a selective `NOISE` generator that "
                "re-noises only the newly unfrozen channel."
            ),
            inputs=[
                io.Latent.Input("samples", tooltip="Stage-1 SamplerCustomAdvanced output 0."),
                io.Latent.Input("denoised", tooltip="Stage-1 SamplerCustomAdvanced output 1 (unscaled x0)."),
                io.Int.Input(
                    "noise_seed",
                    default=0,
                    min=0,
                    max=0xFFFFFFFFFFFFFFFF,
                    control_after_generate=True,
                    tooltip="Fresh Gaussian noise seed applied exclusively to the unfrozen audio channel.",
                ),
                io.Combo.Input(
                    "channel",
                    options=list(_UNFREEZE_MODES),
                    default="from_mask",
                    tooltip="Channel to unfreeze ('from_mask' reads Stage-1 nested audio noise_mask).",
                ),
            ],
            outputs=[
                io.Latent.Output(display_name="latent", tooltip="Unmasked Stage-2 latent for SamplerCustomAdvanced."),
                io.Noise.Output(display_name="noise", tooltip="Selective single-channel NOISE for Stage-2 SamplerCustomAdvanced."),
                io.String.Output(display_name="report"),
            ],
        )

    @classmethod
    def execute(
        cls,
        samples,
        denoised,
        noise_seed: int = 0,
        channel: str = "from_mask",
    ) -> io.NodeOutput:
        s1_v, s1_a = _av_streams(samples["samples"])
        _x0_v, x0_a = _av_streams(denoised["samples"])
        if tuple(x0_a.shape) != tuple(s1_a.shape):
            raise ValueError(
                f"MiniMaxH3UnfreezeAudioChannel expected denoised audio shape {tuple(s1_a.shape)}, "
                f"got {tuple(x0_a.shape)}"
            )
        ch_idx = _resolve_unfreeze_channel(samples, channel)
        open_idx = 1 - ch_idx

        out_a = s1_a.clone().to(torch.float32)
        out_a[:, :, ch_idx : ch_idx + 1, :] = x0_a[:, :, open_idx : open_idx + 1, :].to(
            device=out_a.device, dtype=torch.float32
        )

        out = {k: v for k, v in samples.items() if k != "noise_mask"}
        out["samples"] = comfy.nested_tensor.NestedTensor((s1_v.to(torch.float32), out_a))
        noise = _SelectiveChannelNoise(int(noise_seed), ch_idx)
        report = (
            f"unfroze channel={_CHANNELS[ch_idx]} (idx={ch_idx}) from open idx={open_idx} "
            f"(x0 std={float(x0_a[:, :, open_idx : open_idx + 1, :].std().item()):.3f}), "
            f"seed={int(noise_seed)}"
        )
        logger.info("[h3] MiniMaxH3UnfreezeAudioChannel: %s", report)
        return io.NodeOutput(out, noise, report)

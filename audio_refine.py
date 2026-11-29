"""Freeze a sampled H3 latent's video and reopen its audio, for an audio-only refinement pass.

The design is Adudeguyman's ComfyUI-H3-AudioRefine (MIT,
`coderef/ComfyUI-H3-AudioRefine`, `H3AudioRefineMask` / `H3AudioRefineSampler`):
take a distilled pass's output, keep the video exactly, and run a few more
steps on the audio with the model from BEFORE the distill LoRA, so those steps
run undistilled. Core already has everything the pass needs. A nested
`noise_mask` (video, audio) goes to core's H3 inpaint path
(`comfy/model_base.py::MiniMaxH3.scale_latent_inpaint` and
`_denoise_mask_conds`). Frozen video rows are injected at the visual cond
timestep each step, and the sampler's final masked blend returns them
bit-identical. So this node only writes the mask, and the pass itself is
core's `SamplerCustomAdvanced` with a partial-denoise schedule.

Why it is worth a pass here: PDD's audio loses energy at coarse partitions
(`docs/wiki/research/pdd/audio_under_pdd.md`, "What actually holds"), and that loss
is PDD's own, not a ComfyUI artefact
(`docs/wiki/research/pdd/2026-09-25_upstream_pdd_comparison.md`).

Both masks are real values in [0, 1], and neither selects a mode by being 0:
0 preserves the stream, 1 regenerates it.
"""

from __future__ import annotations

import torch
from comfy_api.latest import io

import comfy.nested_tensor


class MiniMaxH3AudioRefineMask(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3AudioRefineMask",
            display_name="MiniMax H3 Audio Refine Mask",
            category="MiniMax H3/audio",
            description=(
                "Writes a per-stream noise_mask onto a sampled H3 AV latent: video "
                "kept, audio reopened. Feed the result to a partial-denoise "
                "SamplerCustomAdvanced whose model comes from before the distill "
                "LoRA, so the extra audio steps run undistilled. Design from "
                "ComfyUI-H3-AudioRefine (MIT)."),
            inputs=[
                io.Latent.Input("latent", tooltip="A sampled MiniMax H3 AV latent (nested video, audio)."),
                io.Float.Input("video_mask", default=0.0, min=0.0, max=1.0, step=0.01,
                               tooltip="How far the video is reopened: 0 keeps it exactly, 1 regenerates it."),
                io.Float.Input("audio_mask", default=1.0, min=0.0, max=1.0, step=0.01,
                               tooltip="How far the audio is reopened: 1 regenerates it within the pass's denoise, 0 keeps it."),
                io.Latent.Input(
                    "previous_audio",
                    optional=True,
                    tooltip=(
                        "Optional previous window's sampled audio latent ([B,32,2,T] or nested AV latent). "
                        "When connected, copies its trailing `context_audio_steps` into the head of this "
                        "window's audio latent and freezes them at mask 0.0 for seamless multi-window "
                        "acoustic continuation."
                    ),
                ),
                io.Int.Input(
                    "context_audio_steps",
                    default=65,
                    min=1,
                    max=405,
                    step=1,
                    optional=True,
                    tooltip=(
                        "Trailing 40 Hz audio latent steps copied from `previous_audio` and frozen at "
                        "mask 0.0 when `previous_audio` is connected (65 = 39f = 1.625 s; 150 = 90f = 3.75 s). "
                        "Read only when `previous_audio` is connected."
                    ),
                ),
            ],
            outputs=[io.Latent.Output(display_name="latent")],
        )

    @classmethod
    def execute(
        cls,
        latent,
        video_mask=0.0,
        audio_mask=1.0,
        previous_audio=None,
        context_audio_steps=65,
    ) -> io.NodeOutput:
        samples = latent["samples"]
        if not getattr(samples, "is_nested", False):
            raise ValueError(
                "MiniMaxH3AudioRefineMask needs a MiniMax H3 AV latent (a nested "
                "video, audio tensor); this one is a single tensor.")
        video, audio = samples.unbind()
        v_mask = torch.full((1, 1) + tuple(video.shape[2:]), float(video_mask), dtype=torch.float32)
        a_mask = torch.full((1, 1) + tuple(audio.shape[2:]), float(audio_mask), dtype=torch.float32)

        if previous_audio is not None:
            if not isinstance(previous_audio, dict) or "samples" not in previous_audio:
                raise ValueError(
                    "MiniMaxH3AudioRefineMask: `previous_audio` must be a LATENT dict with 'samples'"
                )
            prev_s = previous_audio["samples"]
            if getattr(prev_s, "is_nested", False):
                prev_streams = list(prev_s.unbind())
                if len(prev_streams) < 2:
                    raise ValueError(
                        "MiniMaxH3AudioRefineMask: nested `previous_audio` must hold (video, audio) streams"
                    )
                prev_aud = prev_streams[1]
            else:
                prev_aud = prev_s
            if not isinstance(prev_aud, torch.Tensor) or prev_aud.ndim != 4:
                raise ValueError(
                    "MiniMaxH3AudioRefineMask: `previous_audio` audio tensor must be 4D [B, 32, 2, T], "
                    f"got {tuple(getattr(prev_aud, 'shape', ()))}"
                )
            if tuple(prev_aud.shape[1:3]) != tuple(audio.shape[1:3]):
                raise ValueError(
                    f"MiniMaxH3AudioRefineMask: `previous_audio` shape {tuple(prev_aud.shape)} "
                    f"does not match target audio channels/stereo {tuple(audio.shape)}"
                )
            c = int(context_audio_steps)
            audio_t = int(audio.shape[-1])
            prev_t = int(prev_aud.shape[-1])
            if c < 1 or c >= audio_t:
                raise ValueError(
                    f"MiniMaxH3AudioRefineMask: context_audio_steps ({c}) must be in [1, {audio_t - 1}]"
                )
            if c > prev_t:
                raise ValueError(
                    f"MiniMaxH3AudioRefineMask: context_audio_steps ({c}) exceeds previous_audio length ({prev_t})"
                )
            audio = audio.clone()
            audio[..., :c] = prev_aud[:1, ..., -c:].to(device=audio.device, dtype=audio.dtype)
            a_mask[..., :c] = 0.0
            samples = comfy.nested_tensor.NestedTensor((video, audio))

        out = {k: v for k, v in latent.items() if k not in ("samples", "noise_mask")}
        out["samples"] = samples
        out["noise_mask"] = comfy.nested_tensor.NestedTensor((v_mask, a_mask))
        return io.NodeOutput(out)

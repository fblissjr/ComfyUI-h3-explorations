"""Dual-edge x0-pin continuation and single-decode splicing for MiniMax H3.

Adapts the continuation overlap pinning and audio-dropout fix from vllm-omni
(`#12627`, `#12628`):
- Pin leading and/or trailing overlap latent slices in `x0` (`denoised`) on every
  sampling step via `set_model_sampler_post_cfg_function(..., disable_cfg1_optimization=False)`
  (no ComfyUI core patches; `cfg_function` runs post-CFG hooks even at `cfg=1.0`).
- Also attach the matching `minimax_keyframes` conditioning anchors (`resolved_frame_index=0`
  for head, `target_frames - overlap_frames` for tail) so the DiT sees clean context
  tokens aligned with the target timeline.
- Clamp `pinned_audio_t = overlap_audio_t - (overlap_audio_t * 3 > overlap_frames * 5)`
  so an overlap whose rounded 40 Hz token count overshoots its 24 fps span leaves the
  final audio token free rather than pinching into the next clip (`#12628`).
"""

from __future__ import annotations

import logging
from typing import Any

import torch
from comfy_api.latest import io

import comfy.nested_tensor
import comfy.utils

try:
    from . import h3_audio_rules as _audio_rules
    from . import h3_rules as _rules
except ImportError:  # standalone / bench scripts
    import h3_audio_rules as _audio_rules
    import h3_rules as _rules

log = logging.getLogger(__name__)


def overlap_geometry(overlap_frames: int) -> tuple[int, int, int]:
    """Return `(overlap_v, overlap_audio_t, pinned_audio_t)` for a `17n + 5` overlap.

    Examples:
        5  -> (2, 8, 8)
        22 -> (7, 37, 36)   # #12628: 37*3=111 > 22*5=110 -> pin 36 tokens
        39 -> (12, 65, 65)
    """
    n = int(overlap_frames)
    step = _rules.FRAME_FACTOR
    rem = _rules.FRAME_REMAINDER
    if n < rem or (n - rem) % step != 0:
        valid = ", ".join(str(k * step + rem) for k in range(6))
        raise ValueError(
            f"overlap_frames must sit on the Video VAE 17n+{rem} grid ({valid}, ...), got {n}"
        )
    overlap_v = ((n - rem) // step) * 5 + 2
    num = n * _audio_rules.AUDIO_LATENT_FPS
    den = _audio_rules.VIDEO_FPS
    overlap_audio_t = round(num / den)
    # Exact integer equivalent of `overlap_audio_t * 3 > overlap_frames * 5` (vllm-omni #12628).
    pinned_audio_t = overlap_audio_t - int(overlap_audio_t * den > num)
    return overlap_v, overlap_audio_t, pinned_audio_t


def latent_t_to_frames(t_lat: int) -> int:
    """Convert a H3 video latent temporal count (`5n + 2`) to pixel frames (`17n + 5`)."""
    t = int(t_lat)
    if t < 2 or (t - 2) % 5 != 0:
        raise ValueError(
            f"Expected H3 video latent_t on the 5n+2 grid (2, 7, 12, 17, 22, 27, ...), got {t}"
        )
    return ((t - 2) // 5) * _rules.FRAME_FACTOR + _rules.FRAME_REMAINDER


def _unbind_av(latent_dict: dict[str, Any], name: str) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(latent_dict, dict) or "samples" not in latent_dict:
        raise ValueError(f"{name} must be a ComfyUI LATENT dict with 'samples'")
    samples = latent_dict["samples"]
    if not getattr(samples, "is_nested", False):
        raise ValueError(
            f"{name} must be a joint H3 audio-video NestedTensor latent, "
            f"got plain tensor of shape {tuple(getattr(samples, 'shape', ()))}"
        )
    streams = list(samples.unbind())
    if len(streams) != 2 or streams[0].ndim != 5 or streams[1].ndim != 4:
        raise ValueError(
            f"{name} must contain video [B,24,T,H,W] and audio [B,32,2,T] streams, "
            f"got {[tuple(s.shape) for s in streams]}"
        )
    if streams[0].shape[0] != 1 or streams[1].shape[0] != 1:
        raise ValueError(f"{name} supports batch size 1 only")
    return streams[0], streams[1]


def _resolve_audio_scale(model_obj: Any) -> float:
    if model_obj is None:
        return 1.0
    ms = getattr(model_obj, "model_sampling", None)
    if ms is not None and hasattr(ms, "audio_scale"):
        return float(ms.audio_scale)
    fn = getattr(model_obj, "audio_scale", None)
    if callable(fn):
        return float(fn())
    return 1.0


def _make_post_cfg_pin_fn(
    latent_shapes: list[tuple[int, ...]],
    keep_a: int,
    head_v: torch.Tensor | None = None,
    head_a: torch.Tensor | None = None,
    tail_v: torch.Tensor | None = None,
    tail_a: torch.Tensor | None = None,
):
    """Build a `sampler_post_cfg_function` that pins overlap rows in `x0` (`denoised`)."""

    def pin_fn(args: dict[str, Any]):
        d = args["denoised"]
        audio_scale = _resolve_audio_scale(args.get("model"))
        streams = comfy.utils.unpack_latents(d, latent_shapes)
        v0 = streams[0].clone()
        a0 = streams[1].clone()
        if head_v is not None:
            v0[:, :, : head_v.shape[2]] = head_v.to(device=v0.device, dtype=v0.dtype)
        if tail_v is not None:
            v0[:, :, -tail_v.shape[2] :] = tail_v.to(device=v0.device, dtype=v0.dtype)
        if head_a is not None:
            a0[:, :, :, : head_a.shape[3]] = (head_a * audio_scale).to(
                device=a0.device, dtype=a0.dtype
            )
        if tail_a is not None:
            a0[:, :, :, keep_a : keep_a + tail_a.shape[3]] = (tail_a * audio_scale).to(
                device=a0.device, dtype=a0.dtype
            )
        repacked, _ = comfy.utils.pack_latents([v0, a0])
        return repacked

    return pin_fn


def _attach_keyframes(positive: list, new_keyframes: list[dict[str, Any]]) -> list:
    out = []
    for t, d in positive:
        nd = dict(d)
        existing = list(nd.get("minimax_keyframes") or [])
        nd["minimax_keyframes"] = existing + new_keyframes
        out.append([t, nd])
    return out


class MiniMaxH3ContinuationPin(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3ContinuationPin",
            display_name="MiniMax H3 Continuation Pin",
            category="MiniMax H3/continuation",
            description=(
                "Pin leading and/or trailing overlap latents from neighboring H3 clips "
                "in x0 on every sampling step (with vllm-omni #12628 audio-token clamp) "
                "and attach matching minimax_keyframes anchors. Zero core patches."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Conditioning.Input("positive"),
                io.Latent.Input(
                    "latent",
                    tooltip="Target clip AV NestedTensor latent (sets latent shapes and tail offset).",
                ),
                io.Int.Input(
                    "overlap_frames",
                    default=22,
                    min=5,
                    max=90,
                    step=1,
                    tooltip="Overlap in pixel frames on the Video VAE 17n+5 grid (5, 22, 39, 56, 73, 90).",
                ),
                io.Latent.Input(
                    "head_latent",
                    optional=True,
                    tooltip="Previous clip AV NestedTensor latent to pin at the start (continue_from).",
                ),
                io.Latent.Input(
                    "tail_latent",
                    optional=True,
                    tooltip="Next clip AV NestedTensor latent to pin at the end (continue_into).",
                ),
            ],
            outputs=[
                io.Model.Output(display_name="model"),
                io.Conditioning.Output(display_name="positive"),
                io.String.Output(display_name="report"),
            ],
        )

    @classmethod
    def execute(
        cls,
        model,
        positive,
        latent,
        overlap_frames: int = 22,
        head_latent=None,
        tail_latent=None,
    ) -> io.NodeOutput:
        if head_latent is None and tail_latent is None:
            return io.NodeOutput(model, positive, "continuation pin: none wired (passthrough)")

        overlap_v, overlap_audio_t, pinned_audio_t = overlap_geometry(overlap_frames)
        tv, ta = _unbind_av(latent, "latent")
        target_t = int(tv.shape[2])
        target_a = int(ta.shape[3])
        target_frames = latent_t_to_frames(target_t)
        latent_shapes = [tuple(tv.shape), tuple(ta.shape)]
        keep_v = target_t - overlap_v
        keep_a = target_a - overlap_audio_t
        tail_frame = target_frames - int(overlap_frames)

        if overlap_v >= target_t:
            raise ValueError(
                f"overlap_frames={overlap_frames} (overlap_v={overlap_v}) must be smaller than "
                f"target latent_t={target_t} ({target_frames}f)"
            )
        if keep_a < 0 or keep_a + pinned_audio_t > target_a:
            raise ValueError(
                f"Target audio_t={target_a} too short for overlap_audio_t={overlap_audio_t}, "
                f"pinned_audio_t={pinned_audio_t}"
            )
        if head_latent is not None and tail_latent is not None:
            if 2 * overlap_v >= target_t:
                raise ValueError(
                    f"Dual-edge pin overlap_frames={overlap_frames} (2*overlap_v={2 * overlap_v}) "
                    f"leaves no free video steps in target latent_t={target_t} ({target_frames}f)"
                )
            if keep_a < pinned_audio_t:
                raise ValueError(
                    f"Dual-edge pin audio overlaps: pinned_audio_t={pinned_audio_t} > keep_a={keep_a} "
                    f"(target audio_t={target_a}, overlap_audio_t={overlap_audio_t})"
                )

        head_v = head_a = tail_v = tail_a = None
        new_keyframes: list[dict[str, Any]] = []
        parts: list[str] = []

        if head_latent is not None:
            pv, pa = _unbind_av(head_latent, "head_latent")
            if pv.shape[2] < overlap_v or pa.shape[3] < overlap_audio_t:
                raise ValueError(
                    f"head_latent too short for overlap: got v_t={pv.shape[2]} a_t={pa.shape[3]}, "
                    f"need >= ({overlap_v}, {overlap_audio_t})"
                )
            if pv.shape[:2] != tv.shape[:2] or pv.shape[3:] != tv.shape[3:] or pa.shape[:3] != ta.shape[:3]:
                raise ValueError(
                    f"head_latent shape {tuple(pv.shape)}/{tuple(pa.shape)} does not match "
                    f"target {tuple(tv.shape)}/{tuple(ta.shape)}"
                )
            a_start = int(pa.shape[3]) - overlap_audio_t
            head_v = pv[:, :, -overlap_v:].detach().cpu().float()
            head_a = pa[:, :, :, a_start : a_start + pinned_audio_t].detach().cpu().float()
            new_keyframes.append({
                "resolved_frame_index": 0,
                "latent": head_v,
                "audio_latent": head_a,
            })
            parts.append(f"head@f0 (v={overlap_v}, a={pinned_audio_t}/{overlap_audio_t})")

        if tail_latent is not None:
            nv, na = _unbind_av(tail_latent, "tail_latent")
            if nv.shape[2] < overlap_v or na.shape[3] < pinned_audio_t:
                raise ValueError(
                    f"tail_latent too short for overlap: got v_t={nv.shape[2]} a_t={na.shape[3]}, "
                    f"need >= ({overlap_v}, {pinned_audio_t})"
                )
            if nv.shape[:2] != tv.shape[:2] or nv.shape[3:] != tv.shape[3:] or na.shape[:3] != ta.shape[:3]:
                raise ValueError(
                    f"tail_latent shape {tuple(nv.shape)}/{tuple(na.shape)} does not match "
                    f"target {tuple(tv.shape)}/{tuple(ta.shape)}"
                )
            tail_v = nv[:, :, :overlap_v].detach().cpu().float()
            tail_a = na[:, :, :, :pinned_audio_t].detach().cpu().float()
            new_keyframes.append({
                "resolved_frame_index": tail_frame,
                "latent": tail_v,
                "audio_latent": tail_a,
            })
            parts.append(
                f"tail@f{tail_frame} (v[{keep_v}:{target_t}], a[{keep_a}:{keep_a + pinned_audio_t}])"
            )

        m = model.clone()
        pin_fn = _make_post_cfg_pin_fn(
            latent_shapes=latent_shapes,
            keep_a=keep_a,
            head_v=head_v,
            head_a=head_a,
            tail_v=tail_v,
            tail_a=tail_a,
        )
        m.set_model_sampler_post_cfg_function(pin_fn, disable_cfg1_optimization=False)
        pos_out = _attach_keyframes(positive, new_keyframes)
        report = (
            f"continuation pin: overlap={overlap_frames}f (v={overlap_v}, "
            f"a_pin={pinned_audio_t}/{overlap_audio_t}), target={target_frames}f; "
            + ", ".join(parts)
        )
        log.info("[h3] %s", report)
        return io.NodeOutput(m, pos_out, report)


class MiniMaxH3ContinuationSplice(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3ContinuationSplice",
            display_name="MiniMax H3 Continuation Splice",
            category="MiniMax H3/continuation",
            description=(
                "Drop trailing overlap steps from each non-final clip and concatenate 2 or 3 "
                "H3 AV NestedTensor latents for a single seamless VAE decode."
            ),
            inputs=[
                io.Latent.Input("first_latent"),
                io.Latent.Input("second_latent"),
                io.Int.Input(
                    "overlap_frames",
                    default=22,
                    min=5,
                    max=90,
                    step=1,
                    tooltip="Overlap in pixel frames on the Video VAE 17n+5 grid (5, 22, 39, 56, 73, 90).",
                ),
                io.Latent.Input(
                    "third_latent",
                    optional=True,
                    tooltip="Optional third clip AV NestedTensor latent (e.g. for continue_into chains).",
                ),
            ],
            outputs=[
                io.Latent.Output(display_name="latent"),
                io.String.Output(display_name="report"),
            ],
        )

    @classmethod
    def execute(
        cls,
        first_latent,
        second_latent,
        overlap_frames: int = 22,
        third_latent=None,
    ) -> io.NodeOutput:
        overlap_v, overlap_audio_t, _pinned_a = overlap_geometry(overlap_frames)
        raw_clips = [("first_latent", first_latent), ("second_latent", second_latent)]
        if third_latent is not None:
            raw_clips.append(("third_latent", third_latent))

        streams = [_unbind_av(lat, name) for name, lat in raw_clips]
        v0, a0 = streams[0]
        for (name, _), (vi, ai) in zip(raw_clips[1:], streams[1:]):
            if vi.shape[:2] != v0.shape[:2] or vi.shape[3:] != v0.shape[3:]:
                raise ValueError(
                    f"{name} video shape {tuple(vi.shape)} does not match first_latent {tuple(v0.shape)}"
                )
            if ai.shape[:3] != a0.shape[:3]:
                raise ValueError(
                    f"{name} audio shape {tuple(ai.shape)} does not match first_latent {tuple(a0.shape)}"
                )

        v_parts: list[torch.Tensor] = []
        a_parts: list[torch.Tensor] = []
        for idx, ((name, _), (vi, ai)) in enumerate(zip(raw_clips, streams)):
            if idx < len(streams) - 1:
                if vi.shape[2] <= overlap_v or ai.shape[3] <= overlap_audio_t:
                    raise ValueError(
                        f"{name} too short to trim overlap ({overlap_v}, {overlap_audio_t}): "
                        f"got ({vi.shape[2]}, {ai.shape[3]})"
                    )
                v_parts.append(vi[:, :, :-overlap_v])
                a_parts.append(ai[:, :, :, :-overlap_audio_t])
            else:
                v_parts.append(vi)
                a_parts.append(ai)

        v_cat = torch.cat(v_parts, dim=2)
        a_cat = torch.cat(a_parts, dim=3)
        out_frames = latent_t_to_frames(int(v_cat.shape[2]))
        out_latent = {"samples": comfy.nested_tensor.NestedTensor([v_cat, a_cat])}
        report = (
            f"spliced {len(streams)} clips (overlap={overlap_frames}f, "
            f"trim=({overlap_v}v, {overlap_audio_t}a)) -> "
            f"v_t={int(v_cat.shape[2])} ({out_frames}f), a_t={int(a_cat.shape[3])}"
        )
        log.info("[h3] %s", report)
        return io.NodeOutput(out_latent, report)

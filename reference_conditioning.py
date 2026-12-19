"""Typed, ordered reference conditioning for MiniMax H3.

The core node accepts four parallel socket groups and reconstructs ordering
and video/audio pairing from their names.  These nodes instead carry one
copy-on-append tuple.  A video record owns its metadata and optional
soundtrack, and the compiler walks the tuple exactly once to build both the
Qwen presentation and the DiT payload.

Still images retain their per-record ``match``/``max`` policy. Reference video
preparation is selected once at the compiler boundary: ``comfy`` keeps core's
no-upscale/shared-frame behaviour, and ``release`` both puts the VAE view on
the release canvas and uses the release processor settings. The two release
stages are one policy because enabling the upscale alone overshoots Qwen's
long-clip budget. A third policy, ``encoder``, read a contract stamped by the
AWQ adapter; that lane closed and the policy went with it on 2026-09-13
(`docs/decisions.md`).

**Every still is read twice.** The video VAE encodes one copy into reference
latent rows the DiT attends on every sampling step; Qwen3-VL reads a copy as
vision tokens placed in the text segment ahead of the prompt. `size_policy`
sizes the first, `qwen_view` the second, and the report
(`reference_report.py`) prices both before anything is encoded.

This is local release-parity handling. It does not change native ComfyUI's
``MiniMaxH3ReferenceToVideo`` node or close either upstream gap.

Audio reference cap (`2026-12-03`): `_prepare_audio` caps each standalone
`<Audio N>` (and owned video soundtrack) at `frame_count / 24.0` to match
upstream SGLang (`stages/audio_encoding.py:147-191`, whereas core
`MiniMaxH3ReferenceToVideo` does not truncate) and emits a `logger.warning`
whenever input audio is clipped by that target-duration ceiling. Official
Ref2VA limits (`<= 3` audio clips, `2-15 s` each, `<= 15.0 s` aggregate per
`coderef/MiniMax-H3/README.md:85`) are audited by `bench/preflight_audio.py`
and documented in `docs/core/h3_references.md`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from collections.abc import Mapping
import contextlib
from dataclasses import dataclass
import functools
import logging
import math
from typing import Any

import node_helpers
import torch
from comfy_api.latest import io, ui
from comfy_extras.nodes_minimax_h3 import (
    CANVAS_MULTIPLE,
    FPS,
    REF_IMAGE_SHORT_EDGE,
    _av_latent,
    _empty_av_latent,
    _encode_ref_audio,
    _resize,
    adapt_canvas,
)

from .codec_prune import (
    REF_PRUNE_MODES,
    PruneRefEntry,
    _normalize_mask_3d,
    _or_resize,
    attach_text_rows_to_refs,
    codec_pruning_schema_input,
    compute_prune_masks,
    frame_groups,
    parse_codec_pruning,
    submit_prune,
)

from .h3_audio_rules import (
    AUDIO_SAMPLE_RATE,
    RESAMPLE_MARGIN_SECONDS,
)
from .h3_audio_vae import prepare_audio_for_vae_encode
from .h3_rules import (REF_DIT_SHORT_EDGE, REF_QWEN_SHORT_EDGE, aspect_in_range,
                       describe_aspect_range,
                       normalize_prompt)
from .reference_order import AudioRef, ImageRef, VideoRef, assign_labels
from .reference_geometry import (
    IMAGE_POLICIES,
    SIZE_POLICIES,
    fit_reference_image,
    latent_rows,
    qwen_image_settings,
    qwen_image_size,
    snap_to_multiple,
)
from .vendor_config import (
    image_pixel_bounds,
    patch_geometry,
    video_patch_geometry,
    video_pixel_bounds,
)
logger = logging.getLogger(__name__)

H3References = io.Custom("MINIMAX_H3_REFERENCES")
VHSVideoInfo = io.Custom("VHS_VIDEOINFO")
VIDEO_POLICIES = ("comfy", "release")


@dataclass(frozen=True)
class RuntimeImageReference:
    """One still reference and the stage-one sizing decision made for it.

    `short_edge` and `allow_upscale` ride the record rather than being applied
    upstream so that exactly one resize happens, at the compiler, where the
    canvas is also known. Their defaults reproduce ComfyUI's own sizing, which
    is what a saved graph built before they existed must keep getting.
    """

    image: Any
    size_policy: str
    short_edge: int = REF_DIT_SHORT_EDGE
    allow_upscale: bool = False
    # A separate view for the encoder. 0 means Qwen sees the VAE view, which
    # is what every serving implementation does and the node default since
    # 2026-09-13. N scales the SOURCE so its shorter side reaches N, for the
    # conditioner alone; the VAE view is unchanged.
    # `docs/core/h3_conditioning_end_to_end.md` section 1b is why the two branches
    # need not share a geometry.
    qwen_short_edge: int = 0
    # False: this still reaches the model through the text encoder only. No
    # VAE encode, no reference latent rows for the DiT. The same thing as
    # leaving `vae` unwired on the conditioner, for one reference
    # (2026-10-03, the owner, after one clip rendered that way looked the
    # same to them: bench/results/2026-10-03_encoder_only_reference.md).
    use_vae: bool = True
    prune: str = "inherit"
    keep_mask: Any | None = None
    valid_mask: Any | None = None


@dataclass(frozen=True)
class RuntimeVideoReference:
    frames: Any
    loaded_fps: float
    soundtrack: Any | None
    # False: this video reaches the model through the text encoder only (its
    # 2 fps samples with timestamps); no VAE encode, no reference rows, and
    # no audio rows either, since core builds the audio latent only behind
    # the video one. The same gate as `vae` unwired, for one video
    # (2026-10-05; the still's switch is 2026-10-03). Appended for the
    # masked lane's encoder-only motion reference (`docs/research/masking/
    # 2026-10-05_mryellow.md`, section 7).
    use_vae: bool = True
    # False on synthetic low-cost canvases (`MiniMaxH3AppendSpriteTrajectory`),
    # so `video_policy="release"` never enlarges a 384x224 kinematic guide 11.7x
    # to 1312x768 (`3,108` -> `36,408` VAE rows).
    allow_upscale: bool = True
    prune: str = "inherit"
    keep_mask: Any | None = None
    valid_mask: Any | None = None


@dataclass(frozen=True)
class RuntimeAudioReference:
    audio: Any


RuntimeReference = RuntimeImageReference | RuntimeVideoReference | RuntimeAudioReference


def _reference_tuple(references) -> tuple[RuntimeReference, ...]:
    """Validate the runtime value instead of accepting a list-shaped impostor."""
    if references is None:
        return ()
    if not isinstance(references, tuple):
        raise TypeError(
            "MINIMAX_H3_REFERENCES must come from an H3 append-reference "
            f"node; got {type(references).__name__} instead of its tuple"
        )
    allowed = (RuntimeImageReference, RuntimeVideoReference, RuntimeAudioReference)
    for index, record in enumerate(references):
        if not isinstance(record, allowed):
            raise TypeError(
                f"MINIMAX_H3_REFERENCES item {index} is not an H3 reference "
                f"record: {type(record).__name__}"
            )
    return references


def _image_shape(image, field: str) -> tuple[int, int, int]:
    if not isinstance(image, torch.Tensor) or image.ndim != 4:
        raise ValueError(
            f"{field} must be an IMAGE tensor [frames, height, width, channels]"
        )
    count, height, width = image.shape[:3]
    if count < 1 or height < 1 or width < 1:
        raise ValueError(f"{field} is empty: shape={tuple(image.shape)}")
    return int(count), int(height), int(width)


def _audio_shape(audio, field: str) -> tuple[torch.Tensor, int]:
    # VHS returns LazyAudioMap, a Mapping that decodes through ffmpeg on first
    # access. Core LoadAudio returns a plain dict. AUDIO is the public socket
    # type for both, so rejecting everything but dict makes a schema-valid VHS
    # soundtrack fail only at execution time.
    if not isinstance(audio, Mapping):
        raise ValueError(f"{field} must be a Comfy AUDIO value")
    waveform = audio.get("waveform")
    sample_rate = audio.get("sample_rate")
    if not isinstance(waveform, torch.Tensor) or waveform.ndim != 3:
        raise ValueError(f"{field}.waveform must have shape [batch, channels, samples]")
    if waveform.shape[0] < 1 or waveform.shape[1] < 1 or waveform.shape[2] < 1:
        raise ValueError(f"{field}.waveform is empty: shape={tuple(waveform.shape)}")
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, (int, float)):
        raise ValueError(f"{field}.sample_rate must be a positive number")
    sample_rate = int(sample_rate)
    if sample_rate <= 0:
        raise ValueError(f"{field}.sample_rate must be positive, got {sample_rate}")
    return waveform, sample_rate


def _loaded_fps(video_info, frame_count: int, height: int, width: int) -> float:
    if not isinstance(video_info, dict):
        raise ValueError("video_info must be the VHS_VIDEOINFO from the frames' loader")
    loaded_fps = video_info.get("loaded_fps")
    if isinstance(loaded_fps, bool) or not isinstance(loaded_fps, (int, float)):
        raise ValueError("VHS_VIDEOINFO.loaded_fps must be a positive number")
    loaded_fps = float(loaded_fps)
    if not math.isfinite(loaded_fps) or loaded_fps <= 0:
        raise ValueError(
            f"VHS_VIDEOINFO.loaded_fps must be finite and positive, got {loaded_fps}"
        )

    # These are redundant with the static same-loader/slot check on a saved
    # graph, intentionally. API callers can execute a node without that graph
    # context, so the runtime value must defend its own ownership claim too.
    expected = {
        "loaded_frame_count": frame_count,
        "loaded_height": height,
        "loaded_width": width,
    }
    for key, actual in expected.items():
        value = video_info.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"VHS_VIDEOINFO.{key} is missing or not numeric")
        if int(value) != actual:
            raise ValueError(
                f"VHS_VIDEOINFO.{key} says {value}, but the wired frames say "
                f"{actual}; frames and metadata must describe one decode"
            )
    return loaded_fps


def _resample_24fps_indices(source_count: int, loaded_fps: float) -> torch.Tensor | None:
    """Nearest-timestamp source frame indices at 24 fps, or None if already 24 fps."""
    if math.isclose(loaded_fps, FPS, rel_tol=0.0, abs_tol=1e-6):
        return None
    # Frames are samples at 0, 1/fps, ..., (N-1)/fps.  Include every 24 fps
    # target timestamp that lies within that closed source interval.
    target_count = int(math.floor((source_count - 1) * FPS / loaded_fps + 1e-9)) + 1
    target_count = max(1, target_count)
    positions = torch.arange(target_count, dtype=torch.float64) * (loaded_fps / FPS)
    return positions.round().to(torch.long).clamp_(0, source_count - 1)


def _resample_video_to_24fps(frames, loaded_fps: float):
    """Nearest-timestamp normalization with the first source frame at t=0.

    VHS already returns 24 fps when ``force_rate=24``.  That path returns the
    original tensor without an allocation.  Other rates get a deterministic
    timestamp map before either Qwen or the VAE sees the material, so the two
    encoders cannot disagree about which clip the metadata described.
    """
    indices = _resample_24fps_indices(int(frames.shape[0]), loaded_fps)
    if indices is None:
        return frames
    return frames.index_select(0, indices.to(device=frames.device))


def _prepare_audio(audio, duration: float, field: str):
    """Return stereo audio capped at the aligned target duration."""
    waveform, sample_rate = _audio_shape(audio, field)
    channels = int(waveform.shape[1])
    if channels == 1:
        waveform = waveform.repeat(1, 2, 1)
    elif channels != 2:
        raise ValueError(
            f"{field} must be mono or stereo; got {channels} channels. "
            "Choose the intended pair before H3 reference conditioning."
        )
    orig_samples = int(waveform.shape[-1])
    cap_samples = int(round(duration * sample_rate))
    sample_count = min(orig_samples, cap_samples)
    if sample_count < 1:
        raise ValueError(f"{field} has no samples inside the target duration")
    if orig_samples > cap_samples:
        logger.warning(
            "[h3] %s: truncated %.3fs -> %.3fs to match target duration "
            "(upstream SGLang frame_count/fps cap)",
            field,
            orig_samples / float(sample_rate),
            cap_samples / float(sample_rate),
        )
    # A fresh dict prevents normalization from mutating a value used by a
    # second graph branch. The slice itself is a view, which is sufficient:
    # the audio encoder reads it and never writes it.
    return {"waveform": waveform[..., :sample_count], "sample_rate": sample_rate}


def _encode_ref_audio_aligned(audio_vae, audio, *, max_duration: float | None = None):
    """Encode a reference waveform with its END zero-padded to the VAE's hop.

    Core's `_encode_ref_audio` hands the waveform to `VAE.encode`, whose generic
    crop (`comfy/sd.py::vae_encode_crop_pixels`) narrows the SAMPLE axis to a
    multiple of `spacial_compression_encode()` and takes the remainder off both
    ends, so the leading samples go and a soundtrack drifts early against its
    own frames: gap 16 in `docs/archive/comfyui_vendor_gaps.md`, measured by
    `bench/audit_ref_audio_crop.py`.

    The release pads the end instead. Its audio VAE's `preprocess`
    right-pads with zeros to a whole number of hops, the hop being the product
    of `encoder_rates` (`coderef/MiniMax-H3/Ref2VA/audio_vae/dac_audio_vae.py`,
    `preprocess`), and sglang's port does the same
    (`minimax_h3_audio_vae/audio_vae.py::preprocess`). Credit where it is due:
    the behaviour is MiniMax's, and silveroxides/ComfyUI-UtilsCollection
    (`image_helpers.py`, its H3 reference-video audio path) is where this repo
    saw it done in a ComfyUI pack first (2026-09-10).

    Padding here, at the VAE's own rate and to the VAE's own ratio -- the same
    `spacial_compression_encode()` the crop reads -- makes the crop a no-op, so
    no sample is dropped and the last partial hop becomes one more latent step,
    as the release encodes it. Resampling first is the same call core makes
    (`audio_resample.py`); core then sees the VAE's rate and does not
    resample again.
    Core's own H3 nodes still take the crop until Comfy-Org/ComfyUI#15972 or an
    equivalent lands; this is our reference path only.
    """
    prepared = prepare_audio_for_vae_encode(audio_vae, audio, max_duration=max_duration)
    return _encode_ref_audio(audio_vae, prepared)


def _prepare_reference_video_with_indices(
    frames, loaded_fps: float, frame_count: int
) -> tuple[torch.Tensor, torch.Tensor | None]:
    indices = _resample_24fps_indices(int(frames.shape[0]), loaded_fps)
    if indices is not None:
        frames = frames.index_select(0, indices.to(device=frames.device))
    if frames.shape[0] > frame_count:
        frames = frames[:frame_count]
        if indices is not None:
            indices = indices[:frame_count]
    n = int(frames.shape[0])
    if n < 5:
        raise ValueError(
            "MiniMax H3 reference videos need at least 5 frames after 24 fps "
            "normalization (~0.2 seconds)"
        )
    while n % 17 != 5:
        n -= 1
    return frames[:n], (indices[:n] if indices is not None else None)


def _prepare_reference_video(frames, loaded_fps: float, frame_count: int):
    frames, _ = _prepare_reference_video_with_indices(frames, loaded_fps, frame_count)
    return frames


def _align_video_mask(
    mask: torch.Tensor | None,
    raw_frame_count: int,
    loaded_fps: float,
    prepared_frame_count: int,
    prep_indices: torch.Tensor | None,
) -> torch.Tensor | None:
    """Align a static (`[H, W]`/`[1, H, W]`) or per-frame video mask to `_prepare_reference_video`."""
    if mask is None:
        return None
    m = _normalize_mask_3d(mask, name="video mask")
    t_m = int(m.shape[0])
    if t_m == 1:
        return m
    if t_m == raw_frame_count:
        if prep_indices is not None:
            return m.index_select(0, prep_indices)
        return m[:prepared_frame_count]
    if t_m == prepared_frame_count or t_m == len(frame_groups(prepared_frame_count)):
        return m
    m = _resample_video_to_24fps(m, loaded_fps)
    if int(m.shape[0]) > prepared_frame_count:
        m = m[:prepared_frame_count]
    elif int(m.shape[0]) < prepared_frame_count:
        pad_n = prepared_frame_count - int(m.shape[0])
        m = torch.cat([m, m[-1:].expand(pad_n, -1, -1)], dim=0)
    return m


def _qwen_image_settings(image_policy: str) -> tuple[tuple[int, int], dict]:
    """Delegate to `reference_geometry`, which the static readers share."""
    return qwen_image_settings(image_policy)


def _configured_qwen_image_size(
    width: int, height: int, image_policy: str,
) -> tuple[int, int]:
    """Delegate to `reference_geometry`, which the static readers share."""
    return qwen_image_size(width, height, image_policy)


def _qwen_video_settings(video_policy: str) -> tuple[tuple[int, int], dict]:
    """Return the settings owned by the selected Qwen preprocessing policy.

    Only `release` has one: the release's own video processor declaration,
    read through `vendor_config`. `comfy` runs core's per-pair processor
    inside the encoder and pre-applies nothing here.
    """
    if video_policy == "release":
        return video_pixel_bounds(), video_patch_geometry()
    raise ValueError(f"no configured Qwen processor for policy {video_policy!r}")


def _configured_qwen_video_size(
    sampled_count: int, width: int, height: int, video_policy: str,
) -> tuple[int, int]:
    """Return a configured processor's Qwen view as ``(width, height)``.

    The clip-wide pixel budget is divided by the RAW 2 fps sample count. The
    odd repeat pad belongs to Comfy's later temporal-block presentation and
    must not be passed here: at 31 versus 32 samples it changes the spatial
    grid despite leaving the temporal-block count unchanged.

    ``smart_resize`` is imported from the installed processor rather than
    copied. Bounds and patch geometry come from the selected policy's config,
    never from literals or Comfy's shared Qwen defaults.
    """
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import smart_resize

    (min_pixels, max_pixels), geometry = _qwen_video_settings(video_policy)
    # `smart_resize` needs a full temporal patch, not merely one frame: it
    # raises `t:1 must be larger than temporal_factor:2` from inside
    # transformers, which names neither the reference nor the policy. The bound
    # is read from the release geometry rather than written as 2, because it is
    # the same constant `smart_resize` is about to enforce.
    #
    # This is error handling, NOT support for shorter clips. The release
    # deliberately requires two 2 fps samples. Reference lengths are snapped to
    # 17n+5 by `_prepare_reference_video`, and `sample_indices` steps by 12, so
    # the legal counts are 5, 22, 39, ... and 5 yields exactly one sample.
    # Release mode's practical minimum is therefore **22 prepared frames**;
    # comfy mode still accepts 5, which is why this refuses here rather than
    # tightening `_prepare_reference_video` for everyone.
    temporal_factor = int(geometry["temporal_patch_size"])
    if sampled_count < temporal_factor:
        raise ValueError(
            f"{video_policy} video policy needs at least {temporal_factor} sampled "
            f"frames at 2 fps, got {sampled_count}. Reference lengths snap to "
            f"17n+5, so the shortest clip this policy can take is 22 prepared "
            f"frames (~0.9s); 5 frames samples to one. Use video_policy="
            f"'comfy' for a reference this short."
        )
    target_h, target_w = smart_resize(
        num_frames=sampled_count,
        height=height,
        width=width,
        temporal_factor=int(geometry["temporal_patch_size"]),
        factor=int(geometry["patch_size"]) * int(geometry["merge_size"]),
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )
    return int(target_w), int(target_h)


def _release_qwen_video_size(
    sampled_count: int, width: int, height: int
) -> tuple[int, int]:
    """Compatibility wrapper for the release-policy sizing seam."""
    return _configured_qwen_video_size(
        sampled_count, width, height, video_policy="release"
    )


def _configured_qwen_video_frames(frames, video_policy: str):
    """Resize one raw sampled clip with the policy's bicubic processor.

    Only the sampled Qwen view reaches this function. The full-rate frames for
    the video VAE remain on the release canvas, matching the serving path's
    two independently prepared views.
    """
    sampled_count, height, width = _image_shape(frames, "sampled Qwen video")
    target_w, target_h = _configured_qwen_video_size(
        sampled_count, width, height, video_policy
    )
    if (target_w, target_h) == (width, height):
        return frames

    # The processor's resize method is the pixel authority as well as
    # `smart_resize` being the geometry authority: it preserves the release's
    # bicubic kernel instead of substituting Comfy's bilinear video-block path.
    processor = _qwen_video_processor(video_policy)
    # The released serving path decodes media into uint8 and the HF processor
    # resizes those pixels before its 1/255 rescale. Comfy IMAGE values arrive
    # as floats in [0, 1], so temporarily restore that uint8 boundary; running
    # bicubic directly on floats can retain overshoot values the release clips.
    source_dtype = frames.dtype
    if frames.is_floating_point():
        processor_pixels = frames.mul(255).round().clamp_(0, 255).to(torch.uint8)
    else:
        processor_pixels = frames.to(torch.uint8)
    channel_first = processor_pixels.permute(0, 3, 1, 2).unsqueeze(0)
    resized = processor.resize(
        videos=channel_first,
        size=processor.size,
        resample=processor.resample,
        factor=int(processor.patch_size) * int(processor.merge_size),
        temporal_factor=int(processor.temporal_patch_size),
    )
    if tuple(resized.shape[-2:]) != (target_h, target_w):
        raise RuntimeError(
            f"{video_policy} Qwen processor disagreed with its smart_resize result: "
            f"planned {target_w}x{target_h}, produced "
            f"{int(resized.shape[-1])}x{int(resized.shape[-2])}"
        )
    resized = resized[0].permute(0, 2, 3, 1).contiguous()
    if source_dtype.is_floating_point:
        resized = resized.to(source_dtype).div_(255)
    return resized


def _release_qwen_video_frames(frames):
    """Resize with the local release-parity processor configuration."""
    return _configured_qwen_video_frames(frames, video_policy="release")


def _qwen_video_processor(video_policy: str):
    """A configured processor, built once per distinct configuration."""
    (min_pixels, max_pixels), geometry = _qwen_video_settings(video_policy)
    frozen = tuple(sorted(
        (key, tuple(value) if isinstance(value, list) else value)
        for key, value in geometry.items()
    ))
    return _build_qwen_video_processor(min_pixels, max_pixels, frozen)


@functools.lru_cache(maxsize=4)
def _build_qwen_video_processor(min_pixels: int, max_pixels: int, frozen: tuple):
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import (
        Qwen3VLVideoProcessor,
    )

    geometry = {key: list(value) if isinstance(value, tuple) else value
                for key, value in frozen}
    return Qwen3VLVideoProcessor(
        size={"shortest_edge": min_pixels, "longest_edge": max_pixels},
        **geometry,
    )


def _order_records(records) -> list[ImageRef | VideoRef | AudioRef]:
    """Project runtime payloads onto the pure ordering authority."""
    ordered = []
    for index, record in enumerate(records):
        name = str(index)
        if isinstance(record, RuntimeImageReference):
            ordered.append(ImageRef(name=name))
        elif isinstance(record, RuntimeVideoReference):
            ordered.append(VideoRef(name=name, has_soundtrack=record.soundtrack is not None))
        elif isinstance(record, RuntimeAudioReference):
            ordered.append(AudioRef(name=name))
        else:  # `_reference_tuple` should make this unreachable.
            raise TypeError(f"not a runtime reference record: {record!r}")
    return ordered


def _appended_preview(records, added: int, detail: str) -> str:
    """What an append node shows once it has run: the label the prompt must
    use for what it just appended, and the chain so far.

    The label is a position, not a property of the node: `<Picture 2>` is the
    second still in the chain whichever node holds it (`assign_labels`). Until
    2026-10-03 nothing on the graph said which was which (the owner: "its hard
    to know which one goes to picture1, 2, etc")."""
    labels = assign_labels(_order_records(records))
    lines = [f"{' and '.join(labels[-added:])}: {detail}"]
    if len(labels) > added:
        lines.append("chain so far: " + ", ".join(labels))
    return "\n".join(lines)


def _view_or_source(image, source_w: int, source_h: int, w: int, h: int):
    """One resize, or the source sliced to RGB when the size is unchanged.

    The identity guard. `comfy/utils.py::lanczos` has no short-circuit and
    round-trips through PIL uint8 unconditionally, so a no-op resize is not
    free: it costs a full resample and a float32 -> uint8 -> float32
    quantization for nothing. `[..., :3]` is NOT optional: `_resize` does it
    on every other path, so a bare `image[:1]` would hand `vae.encode` a
    4-channel RGBA reference that every pre-fold render had been sliced to RGB.
    """
    if (w, h) == (source_w, source_h):
        return image[:1, ..., :3]
    return _resize(image[:1], w, h, "disabled")


def qwen_view_size(source_w: int, source_h: int, qwen_short_edge: int) -> tuple[int, int]:
    """The encoder-only view: scale the SOURCE so its shorter side reaches N.

    From the source, not from the stage-one output, so the view is one
    resample from the pixels rather than two. Nearest 32 via the same snap the
    stage-one policies use. Shared with `bench/preflight_graph.py`.

    **Bidirectional, and deliberately so.** There is no `min(1.0, ...)` here,
    unlike the stage-one `max` policy, so N below the source shrinks the view.
    The knob was built to ENLARGE what the encoder sees without paying DiT
    reference rows; under the v2 encoder the useful direction is usually the
    other one. Reference tokens land in the text segment ahead of the prompt,
    so a large view does not merely cost tokens -- it costs the prompt its
    share of the segment, and the prompt is where the subject-to-speaker
    binding lives. Lowering N is how you keep full-resolution references for
    the DiT and still leave the prompt legible to the encoder.
    """
    scale = qwen_short_edge / min(source_w, source_h)
    return snap_to_multiple(source_w, scale), snap_to_multiple(source_h, scale)


def _reference_views(image, source_w, source_h, role_w, role_h, record,
                     image_policy):
    """Return `(vae_view, qwen_view, info)` for one still reference.

    With `qwen_short_edge == 0` one tensor is sized at stage one and, under
    `release`, pre-clamped to the stage-two bounds so both towers encode one
    size. This is what every serving implementation does.

    With `qwen_short_edge == N` the two branches part: the VAE encodes the
    stage-one tensor unclamped, and the encoder is shown a second view of the
    source at an N short edge, with the stage-two bounds pre-applied to that
    view alone under `release`. Section 1b of
    `docs/core/h3_conditioning_end_to_end.md` is why nothing indexes a Qwen token
    against a latent patch, so this breaks no contract; what it changes is a
    quality question the blind comparison owns.
    """
    info = {"role": (role_w, role_h), "separate": bool(record.qwen_short_edge)}
    if not record.qwen_short_edge:
        target_w, target_h = role_w, role_h
        if image_policy != "comfy":
            target_w, target_h = _configured_qwen_image_size(
                role_w, role_h, image_policy)
        shared = _view_or_source(image, source_w, source_h, target_w, target_h)
        info.update(vae=(target_w, target_h), qwen=(target_w, target_h))
        return shared, shared, info

    vae_view = _view_or_source(image, source_w, source_h, role_w, role_h)
    qwen_w, qwen_h = qwen_view_size(source_w, source_h, record.qwen_short_edge)
    if image_policy != "comfy":
        qwen_w, qwen_h = _configured_qwen_image_size(
            qwen_w, qwen_h, image_policy)
    qwen_view = _view_or_source(image, source_w, source_h, qwen_w, qwen_h)
    info.update(vae=(role_w, role_h), qwen=(qwen_w, qwen_h))
    return vae_view, qwen_view, info


def _effective_record_prune(record_prune: str, codec_pruning: str) -> str:
    if record_prune == "keep":
        return "off"
    if record_prune == "inherit":
        return codec_pruning
    return record_prune


def _fit_dit_keep_grid(dit_keep: torch.Tensor, target_t: int, target_h: int, target_w: int) -> torch.Tensor:
    k = dit_keep.bool().cpu()
    if k.shape == (target_t, target_h, target_w):
        return k
    if k.shape[0] != target_t:
        if k.shape[0] > target_t:
            k = k[:target_t]
        else:
            k = torch.cat([k, k[-1:].expand(target_t - k.shape[0], -1, -1)], dim=0)
    if k.shape[1:] != (target_h, target_w):
        k = torch.stack([_or_resize(k[ti], target_h, target_w) for ti in range(target_t)], dim=0)
    return k


def _compile_reference_records(
    records, vae, audio_vae, width, height, frame_count,
    video_policy="comfy", image_policy="comfy",
    *, codec_pruning: str = "off", drop_rate: int = 66,
    vlm_drop: bool = True, prune_backend: str = "pytorch",
    out_vlm_keeps: list | None = None,
):
    """Compile one ordered record list into Qwen items and DiT blocks.

    `vae` and `audio_vae` may each be `None`, mirroring core since ComfyUI
    PR 16065 (merged 2026-09-03, commit `1aec3a13`): a reference whose VAE
    is absent is presented to Qwen exactly as before -- same item, same
    label -- and contributes no DiT block. Core's gates are reproduced
    rather than improved: a sounded video needs the video VAE before its
    soundtrack is even considered, and a video whose soundtrack has no
    audio VAE keeps its `<Audio>` label and becomes a silent `video` block.
    `bench/check_reference_runtime.py::encoder_only_references_skip_the_dit_rows`
    holds the two nodes to the same three cells.
    """
    if video_policy not in VIDEO_POLICIES:
        raise ValueError(
            f"unknown reference video policy {video_policy!r}; "
            f"expected one of {VIDEO_POLICIES}"
        )
    if image_policy not in IMAGE_POLICIES:
        raise ValueError(
            f"unknown reference image policy {image_policy!r}; "
            f"expected one of {IMAGE_POLICIES}"
        )
    ref_items = []
    ref_blocks = []
    vlm_keeps_local: list[tuple[torch.Tensor, int] | None] = []
    duration = frame_count / FPS
    any_prune = codec_pruning != "off" or any(
        getattr(r, "prune", "inherit") not in ("inherit", "keep") for r in records
    )

    with (ThreadPoolExecutor(max_workers=2) if any_prune else contextlib.nullcontext(None)) as executor:
        for index, record in enumerate(records):
            if isinstance(record, RuntimeImageReference):
                eff_prune = _effective_record_prune(getattr(record, "prune", "inherit"), codec_pruning)
                keep_mask = getattr(record, "keep_mask", None)
                valid_mask = getattr(record, "valid_mask", None)
                image = record.image
                _, source_h, source_w = _image_shape(image, f"reference image {index + 1}")
                # Stage one: upstream role sizing. Shared with the calibration
                # builder rather than reimplemented here; see reference_geometry.
                role_w, role_h = fit_reference_image(
                    source_w, source_h,
                    size_policy=record.size_policy,
                    short_edge=record.short_edge,
                    allow_upscale=record.allow_upscale,
                    canvas_w=width, canvas_h=height,
                )
                # Stage two, and the branch split. With no Qwen view of its own
                # the selected still policy is applied BEFORE the VAE so both
                # towers encode one size; `comfy` declines to have an opinion,
                # which is what core does and what every graph built before this
                # input existed must keep getting. With a Qwen view, the VAE keeps
                # the stage-one tensor and only the encoder's view is shaped.
                vae_view, qwen_view, views = _reference_views(
                    image, source_w, source_h, role_w, role_h, record,
                    image_policy)
                target_w, target_h = views["vae"]
                if not views["separate"] and (target_w, target_h) != (role_w, role_h):
                    logger.info(
                        "[h3] reference %d: %s still policy moved %dx%d to "
                        "%dx%d before the VAE, so the VAE and Qwen stay on one "
                        "size.", index + 1, image_policy, role_w, role_h,
                        target_w, target_h)
                qwen_w, qwen_h = views["qwen"]
                logger.info(
                    "[h3] reference %d: %dx%d source -> %dx%d role (%s, "
                    "short_edge=%d, allow_upscale=%s) -> VAE %dx%d, %d latent rows; "
                    "Qwen view %dx%d (%s; image_policy=%s), about %d merged tokens "
                    "before the encoder's own processor",
                    index + 1, source_w, source_h, role_w, role_h,
                    record.size_policy, record.short_edge, record.allow_upscale,
                    target_w, target_h, latent_rows(target_w, target_h),
                    qwen_w, qwen_h,
                    (f"qwen_short_edge={record.qwen_short_edge}" if views["separate"]
                     else "same tensor as the VAE view"),
                    image_policy, (qwen_w // 32) * (qwen_h // 32))
                ref_items.append({"type": "image", "data": qwen_view})
                if vae is None or not record.use_vae:
                    # Encoder-only still: Qwen sees it, the DiT gets no rows.
                    # Either no VAE is wired, or this reference's append node
                    # turned its own off.
                    if vae is not None:
                        logger.info(
                            "[h3] reference %d: use_vae is off on its append node; "
                            "text encoder only, no reference rows", index + 1)
                    if eff_prune != "off" and vlm_drop:
                        masks = compute_prune_masks(
                            qwen_view, kind="image", mode=eff_prune, drop_rate=drop_rate,
                            vlm_drop=True, backend=prune_backend, out_height=height,
                            out_width=width, keep_mask=keep_mask, valid_mask=valid_mask,
                        )
                        vlm_keeps_local.append(
                            (masks.vlm_keep, 1) if masks is not None and masks.vlm_keep is not None else None
                        )
                    else:
                        vlm_keeps_local.append(None)
                    continue
                prune_fut = None
                if eff_prune != "off":
                    prune_fut = submit_prune(
                        executor, vae_view, kind="image", mode=eff_prune, drop_rate=drop_rate,
                        vlm_drop=vlm_drop, backend=prune_backend, out_height=height,
                        out_width=width, keep_mask=keep_mask, valid_mask=valid_mask,
                    )
                latent = vae.encode(vae_view)
                # Read the grid off the tensor the VAE returned, not off the pixel
                # size. `target_*` is a multiple of 32 only because both installed
                # processor configs declare patch_size 16 / merge_size 2; stage two
                # derives its factor from whichever config is loaded, and an
                # artifact declaring patch_size 14 (the Qwen2-VL value, and the
                # reason `smart_resize`'s own default factor is 28) would make
                # `target_w // 16` disagree with the latent silently, for one
                # reference. This repo's "an assumption that has only ever met one
                # implementation is not a tested assumption" case.
                latent_h, latent_w = int(latent.shape[-2]), int(latent.shape[-1])
                if (latent_h, latent_w) != (target_h // 16, target_w // 16):
                    logger.warning(
                        "[h3] reference %d: the VAE returned a %dx%d latent grid "
                        "where %dx%d pixels implies %dx%d. Using the VAE's. Check "
                        "the loaded processor's patch/merge geometry.",
                        index + 1, latent_h, latent_w, target_w, target_h,
                        target_w // 16, target_h // 16)
                blk = {
                    "kind": "image",
                    "latent_h": latent_h,
                    "latent_w": latent_w,
                    "latent": latent,
                }
                if prune_fut is not None:
                    masks = prune_fut.result()
                    if masks is not None:
                        k_grid = _fit_dit_keep_grid(masks.dit_keep, 1, latent_h // 2, latent_w // 2)
                        blk["codec_prune"] = PruneRefEntry(k_grid)
                        vlm_keeps_local.append(
                            (masks.vlm_keep, 1) if masks.vlm_keep is not None else None
                        )
                    else:
                        vlm_keeps_local.append(None)
                else:
                    vlm_keeps_local.append(None)
                ref_blocks.append(blk)
                continue

            if isinstance(record, RuntimeVideoReference):
                eff_prune = _effective_record_prune(getattr(record, "prune", "inherit"), codec_pruning)
                keep_mask = getattr(record, "keep_mask", None)
                valid_mask = getattr(record, "valid_mask", None)
                raw_frame_count = int(record.frames.shape[0])
                frames, prep_indices = _prepare_reference_video_with_indices(
                    record.frames, record.loaded_fps, frame_count
                )
                if eff_prune != "off":
                    prep_t = int(frames.shape[0])
                    keep_mask = _align_video_mask(
                        keep_mask, raw_frame_count, record.loaded_fps, prep_t, prep_indices
                    )
                    valid_mask = _align_video_mask(
                        valid_mask, raw_frame_count, record.loaded_fps, prep_t, prep_indices
                    )
                _, source_h, source_w = _image_shape(frames, f"reference video {index + 1}")
                canvas_w, canvas_h = adapt_canvas(source_w, source_h)
                if ((video_policy == "comfy" or not getattr(record, "allow_upscale", True))
                        and source_w * source_h < canvas_w * canvas_h):
                    # Core never upscales a reference video.
                    canvas_w = max(
                        CANVAS_MULTIPLE,
                        round(source_w / CANVAS_MULTIPLE) * CANVAS_MULTIPLE,
                    )
                    canvas_h = max(
                        CANVAS_MULTIPLE,
                        round(source_h / CANVAS_MULTIPLE) * CANVAS_MULTIPLE,
                    )
                frames = _resize(frames, canvas_w, canvas_h, "disabled")

                soundtrack = None
                soundtrack_max_dur = None
                if record.soundtrack is not None:
                    st_rate = int(record.soundtrack["sample_rate"]) if isinstance(record.soundtrack, Mapping) and "sample_rate" in record.soundtrack else None
                    vae_rate = getattr(audio_vae, "audio_sample_rate", AUDIO_SAMPLE_RATE) if audio_vae is not None else None
                    prep_dur = duration
                    if audio_vae is not None and st_rate is not None and st_rate != vae_rate:
                        prep_dur = duration + RESAMPLE_MARGIN_SECONDS
                        soundtrack_max_dur = duration
                    soundtrack = _prepare_audio(
                        record.soundtrack, prep_dur, f"reference video {index + 1} soundtrack"
                    )
                    # The label is emitted whether or not an audio latent follows;
                    # core does the same, and the two nodes must present one
                    # prompt to the encoder.
                    ref_items.append({"type": "audio"})
                    vlm_keeps_local.append(None)

                sample_indices = list(range(0, int(frames.shape[0]), FPS // 2))
                qwen_frames = frames[sample_indices]
                if video_policy == "release":
                    qwen_frames = _release_qwen_video_frames(qwen_frames)
                ref_items.append({
                    "type": "video",
                    "data": qwen_frames,
                    "timestamps": [i / 2.0 for i in range(len(sample_indices))],
                })
                if vae is None or not record.use_vae:
                    # Encoder-only video: the whole block goes, soundtrack
                    # included, which is core's gate (the audio latent is built
                    # after the video one and never without it). Either no VAE
                    # is wired, or this video's append node turned its own off.
                    logger.info(
                        "[h3] reference video %d policy=%s: encoder only (%s); "
                        "%d raw frame(s) reach Qwen and no DiT rows",
                        index + 1, video_policy,
                        "no video VAE wired" if vae is None else "use_vae is off on its append node",
                        int(qwen_frames.shape[0]))
                    if eff_prune != "off" and vlm_drop:
                        masks = compute_prune_masks(
                            frames, kind="video", mode=eff_prune, drop_rate=drop_rate,
                            vlm_drop=True, backend=prune_backend, out_height=height,
                            out_width=width, keep_mask=keep_mask, valid_mask=valid_mask,
                        )
                        vlm_keeps_local.append(
                            (masks.vlm_keep, int(frames.shape[0]))
                            if masks is not None and masks.vlm_keep is not None
                            else None
                        )
                    else:
                        vlm_keeps_local.append(None)
                    continue
                prune_fut = None
                if eff_prune != "off":
                    prune_fut = submit_prune(
                        executor, frames, kind="video", mode=eff_prune, drop_rate=drop_rate,
                        vlm_drop=vlm_drop, backend=prune_backend, out_height=height,
                        out_width=width, keep_mask=keep_mask, valid_mask=valid_mask,
                    )
                latent = vae.encode(frames)
                # The grid comes off the tensor the VAE returned, as for a still
                # above; `canvas // 16` is what the installed video VAE returns for
                # these frames, and would disagree silently with any VAE that
                # compresses differently. Inherited from the still branch.
                latent_h, latent_w = int(latent.shape[-2]), int(latent.shape[-1])
                if (latent_h, latent_w) != (canvas_h // 16, canvas_w // 16):
                    logger.warning(
                        "[h3] reference video %d: the VAE returned a %dx%d latent "
                        "grid where %dx%d pixels implies %dx%d. Using the VAE's.",
                        index + 1, latent_h, latent_w, canvas_w, canvas_h,
                        canvas_h // 16, canvas_w // 16)
                audio_latent, ref_audio_t = None, 0
                if soundtrack is not None and audio_vae is not None:
                    audio_latent, ref_audio_t = _encode_ref_audio_aligned(
                        audio_vae, soundtrack, max_duration=soundtrack_max_dur
                    )
                blk = {
                    "kind": "video_audio" if ref_audio_t else "video",
                    "latent_t": latent.shape[2],
                    "latent_h": latent_h,
                    "latent_w": latent_w,
                    "ref_audio_t": ref_audio_t,
                    "latent": latent,
                    "audio_latent": audio_latent,
                }
                if prune_fut is not None:
                    masks = prune_fut.result()
                    if masks is not None:
                        k_grid = _fit_dit_keep_grid(
                            masks.dit_keep, int(latent.shape[2]), latent_h // 2, latent_w // 2
                        )
                        blk["codec_prune"] = PruneRefEntry(k_grid)
                        vlm_keeps_local.append(
                            (masks.vlm_keep, int(frames.shape[0])) if masks.vlm_keep is not None else None
                        )
                    else:
                        vlm_keeps_local.append(None)
                else:
                    vlm_keeps_local.append(None)
                ref_blocks.append(blk)
                logger.info(
                    "[h3] reference video %d policy=%s: source %dx%d, VAE "
                    "%dx%d, Qwen sampled view %dx%d x%d raw frame(s)",
                    index + 1, video_policy, source_w, source_h,
                    canvas_w, canvas_h, int(qwen_frames.shape[2]),
                    int(qwen_frames.shape[1]), int(qwen_frames.shape[0]),
                )
                continue

            if isinstance(record, RuntimeAudioReference):
                aud_rate = int(record.audio["sample_rate"]) if isinstance(record.audio, Mapping) and "sample_rate" in record.audio else None
                vae_rate = getattr(audio_vae, "audio_sample_rate", AUDIO_SAMPLE_RATE) if audio_vae is not None else None
                prep_dur = duration
                aud_max_dur = None
                if audio_vae is not None and aud_rate is not None and aud_rate != vae_rate:
                    prep_dur = duration + RESAMPLE_MARGIN_SECONDS
                    aud_max_dur = duration
                audio = _prepare_audio(
                    record.audio, prep_dur, f"standalone reference audio {index + 1}"
                )
                ref_items.append({"type": "audio"})
                vlm_keeps_local.append(None)
                if audio_vae is None:
                    # Encoder-only audio is a bare label: Qwen is never handed
                    # the waveform, so nothing but "<Audio j>" reaches either
                    # model. Kept for parity with core, and worth knowing before
                    # wiring it as an experiment.
                    continue
                audio_latent, ref_audio_t = _encode_ref_audio_aligned(
                    audio_vae, audio, max_duration=aud_max_dur
                )
                ref_blocks.append({
                    "kind": "audio",
                    "ref_audio_t": ref_audio_t,
                    "audio_latent": audio_latent,
                })
                continue

            raise TypeError(f"not a runtime reference record: {record!r}")

    if out_vlm_keeps is not None:
        out_vlm_keeps.extend(vlm_keeps_local)
    return ref_items, ref_blocks


# ---- What the reference nodes say about themselves --------------------------
# A tooltip tells the person wiring the node what the input does, when to
# change it and what it costs. Why a default is what it is (who chose it, on
# which clips, which upstream it follows) is a comment beside the input and a
# dated entry in `docs/decisions.md`, never tooltip text (owner,
# 2026-10-04). Texts more than one node shows live here, one copy each.
REFERENCES_CHAIN_TOOLTIP = (
    "The reference chain so far, from another Append node. Leave it "
    "unconnected on the first reference."
)
REFERENCES_LIST_TOOLTIP = (
    "The reference chain, from the last Append node. Its order is the order "
    "of the labels: the first still is <Picture 1>, the next <Picture 2>."
)
CLIP_TOOLTIP = "The H3 text encoder (Qwen3-VL)."
PROMPT_TOOLTIP = (
    "The prompt. Refer to each reference by its label: <Picture 1>, "
    "<Video 1>, <Audio 1>, numbered in chain order."
)
WIDTH_TOOLTIP = "Width of the render, in pixels."
HEIGHT_TOOLTIP = "Height of the render, in pixels."
LENGTH_TOOLTIP = (
    "Length of the render, in frames at 24 fps. Reference videos and audio "
    "are cut to it."
)
VIDEO_VAE_TOOLTIP = (
    "Video VAE. Wire it so the video model gets its own copy of each "
    "reference still and video. Unwired, they reach the model only through "
    "the text encoder's copy."
)
AUDIO_VAE_TOOLTIP = (
    "Audio VAE. Wire it so the video model can hear reference audio. "
    "Unwired, an audio reference is only its <Audio N> label in the prompt "
    "(the text encoder never hears audio), and a reference video is used "
    "without its soundtrack."
)
# `release` scales the video model's copy AND changes how the encoder samples
# it; they are one policy because the upscale alone overshoots the encoder's
# long-clip budget. Neither policy changes a native ComfyUI node.
VIDEO_POLICY_TOOLTIP = (
    "How reference videos are prepared. Stills are not affected.\n\n"
    "comfy (default): what ComfyUI's own H3 node does. A small video is "
    "never enlarged.\n\n"
    "release: what the model's release pipeline does. The video is scaled "
    "to the release's standard size, enlarged if it is smaller, and the "
    "text encoder samples it the release's way. Costs more render time for "
    "a small video."
)
# On the shipped encoder the two give the same sizes at every legal short
# edge; `release` differs only for a still under the release's pixel floor,
# where it applies the floor before the VAE so both copies are one size.
IMAGE_POLICY_TOOLTIP = (
    "How reference stills are fitted to the text encoder's size limits, "
    "after each still's own size_policy.\n\n"
    "comfy (default): what ComfyUI's own H3 node does.\n\n"
    "release: what the model's release pipeline does. The result is the "
    "same except for very small stills, which release enlarges to its "
    "minimum size.\n\n"
    "Leave it on comfy unless you use very small stills."
)


class MiniMaxH3AppendRefImage(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3AppendRefImage",
            display_name="Append MiniMax H3 Image Reference",
            category="MiniMaxH3/references",
            description=(
                "Add one still to the reference chain. Its place in the chain "
                "decides its label in the prompt: the first still is "
                "<Picture 1>, the next <Picture 2>. After a run, this node's "
                "preview shows the label it got.\n\n"
                "The still is used twice. The video model gets a full-size "
                "copy, sized by size_policy. The text encoder reads a second "
                "copy alongside your prompt, sized by qwen_view. Larger "
                "copies cost render time."
            ),
            inputs=[
                io.Image.Input("image", tooltip="The still. If it holds several images, only the first is used."),
                H3References.Input("references", optional=True, tooltip=REFERENCES_CHAIN_TOOLTIP),
                # A DynamicCombo, not four flat widgets: `dit_short_edge` and
                # `allow_upscale` are read ONLY under `max`, and nesting them
                # under the branch that reads them makes the inert state
                # unreachable rather than warned about (owner, 2026-08-27).
                # `max` first: it is the release pipeline's rule.
                io.DynamicCombo.Input(
                    "size_policy",
                    options=[
                        io.DynamicCombo.Option("max", [
                            io.Int.Input(
                                # Default is `h3_rules.REF_DIT_SHORT_EDGE` (1024, owner
                                # decision 2026-12-08: 1.36x-1.60x faster than 2048 on
                                # 1-seed portrait timing; 512 is a fast draft setting).
                                "dit_short_edge", default=REF_DIT_SHORT_EDGE,
                                min=CANVAS_MULTIPLE, max=4096, step=32,
                                tooltip=(
                                    "Shorter side, in pixels, of the video "
                                    "model's copy, rounded to 32 (default 1024; "
                                    "512 for fast drafts; 2048 only for extreme "
                                    "fine-print close-ups).\n\n"
                                    "With allow_upscale on, every still is "
                                    "scaled to this size. With it off, this is "
                                    "a ceiling: a smaller still is left as it "
                                    "is.\n\n"
                                    "Render time grows with the square of this "
                                    "value."
                                ),
                            ),
                            io.Boolean.Input(
                                # Off since 2026-11-15 (owner decision,
                                # following sglang #47907 / `92a6910ef2` on
                                # 2026-11-05): ranked #1 sglang (`max` mode),
                                # #2 vllm-omni, and ComfyUI core all leave
                                # small stills at native size rounded to 32;
                                # diffusers, DiffSynth, LightX2V, and FastH3
                                # Omni still enlarge (`docs/upstream/topics/reference_sizing.md`).
                                "allow_upscale", default=False,
                                tooltip=(
                                    "Off (default): stills are only ever shrunk. A small "
                                    "still stays small and costs less render "
                                    "time.\n\n"
                                    "On: a still smaller than "
                                    "dit_short_edge is enlarged to reach it.\n\n"
                                    "Enlarging adds render time, not detail "
                                    "the still did not have."
                                ),
                            ),
                        ]),
                        io.DynamicCombo.Option("match", []),
                        io.DynamicCombo.Option("tiered", []),
                    ],
                    tooltip=(
                        "How big the video model's copy of this still is. A "
                        "bigger copy keeps more detail and makes every "
                        "sampling step slower.\n\n"
                        "max (default): scale the still so its shorter side "
                        "is dit_short_edge. The output size is ignored.\n\n"
                        "match: shrink the still to fit the output's pixel "
                        "area; never enlarges it. dit_short_edge and "
                        "allow_upscale do not apply.\n\n"
                        "tiered: scale the still's shorter side to 1024 when "
                        "the output's shorter side is 544 or below, or 2048 "
                        "above 544."
                    ),
                ),
                # A DynamicCombo since 2026-08-31; it was an Int whose 0 meant
                # "no separate view", a number quietly selecting a mode.
                # The FIRST option is what the UI pre-selects, and the
                # generator writes the selection into every graph. An API
                # prompt has to name it too: core substitutes nothing for an
                # omitted DynamicCombo and `execute` then fails (driven through
                # core's input building, 2026-10-04).
                # `separate` first since 2026-10-03, the owner's decision on a
                # few clips at one seed (docs/decisions.md;
                # h3_rules.REF_QWEN_SHORT_EDGE has the history). `shared` was
                # first from 2026-09-13 and is what every serving
                # implementation does. Known of `separate`: on the one
                # dialogue scene measured, the mix came out louder. Not looked
                # at: several references, a small face in a wide still, text
                # or a logo in the still. None of that is tooltip text (owner,
                # 2026-10-04: say what the input does and what its values do).
                io.DynamicCombo.Input(
                    "qwen_view",
                    options=[
                        io.DynamicCombo.Option("separate", [
                            io.Int.Input(
                                # The pre-filled value is the owner's choice,
                                # not a measured optimum.
                                "qwen_short_edge",
                                default=REF_QWEN_SHORT_EDGE,
                                min=CANVAS_MULTIPLE, max=4096, step=32,
                                tooltip=(
                                    "Shorter side, in pixels, of the text "
                                    "encoder's copy, rounded to 32. The still "
                                    "is scaled to this size whether it starts "
                                    "larger or smaller.\n\n"
                                    "Smaller is faster: render time grows with "
                                    "the square of this value. Raise it if the "
                                    "prompt depends on fine detail in the "
                                    "still."
                                ),
                            ),
                        ]),
                        io.DynamicCombo.Option("shared", []),
                    ],
                    tooltip=(
                        "How big a copy of this still the text encoder "
                        "reads.\n\n"
                        "separate (default): its own small copy, sized by "
                        "qwen_short_edge. Faster.\n\n"
                        "shared: the same full-size copy the video model "
                        "gets. Slower."
                    ),
                ),
                # Appended 2026-10-03. On is what every serving implementation
                # does. Off passed the owner's eye on one clip and is not
                # measured beyond that.
                io.Boolean.Input(
                    "use_vae", default=True, optional=True,
                    tooltip=(
                        "On (default): the video model gets its own full-size "
                        "copy of this still.\n\n"
                        "Off: the still reaches the model only through the "
                        "text encoder's copy. Faster, but the model sees less "
                        "of the still.\n\n"
                        "The same as leaving vae unwired on the conditioning "
                        "node, for this one still."
                    ),
                ),
                io.Combo.Input(
                    "prune",
                    options=list(REF_PRUNE_MODES),
                    default="inherit",
                    optional=True,
                    tooltip=(
                        "Per-reference CodecOPSD pruning override. 'inherit' follows the encode node; "
                        "'keep' keeps 100% of this picture's tokens (recommended for hero faces, "
                        "logos, and Layout-only depth maps)."
                    ),
                ),
                io.Mask.Input(
                    "keep_mask",
                    optional=True,
                    tooltip=(
                        "Optional spatial keep mask (> 0.5): guarantees 100% token retention inside "
                        "the masked region (e.g. face/subject/logo) when pruning is active."
                    ),
                ),
            ],
            outputs=[H3References.Output(display_name="references")],
        )

    @classmethod
    # `qwen_view` before `references` because it is REQUIRED in the schema
    # and `references` is optional; a signature default on a required input
    # is a UI-versus-API split (2026-08-31). So there is no default here and
    # no None branch: a prompt that omits `size_policy` or `qwen_view` passes
    # core's validation (the expansion drops an absent DynamicCombo from the
    # required set) and fails at this call. The UI and the generator always
    # send both.
    def execute(cls, image, size_policy, qwen_view, references=None, use_vae=True,
                prune="inherit", keep_mask=None):
        # A DynamicCombo arrives as ONE nested dict: the selected key under the
        # input's own id, and the chosen option's inputs alongside it. NOT as
        # flattened kwargs. `MiniMaxH3Resolution.execute` carries the scar from
        # getting this wrong.
        policy = (size_policy if isinstance(size_policy, str)
                  else size_policy["size_policy"])
        if policy not in SIZE_POLICIES:
            raise ValueError(f"unknown image size policy {policy!r}")
        if policy == "max" and not isinstance(size_policy, str):
            short_edge = int(size_policy["dit_short_edge"])
            allow_upscale = bool(size_policy["allow_upscale"])
        elif policy == "max":
            # The bare selection: the schema's own defaults.
            short_edge, allow_upscale = REF_DIT_SHORT_EDGE, False
        elif policy == "tiered":
            # `tiered` computes 1024 (<= 544) or 2048 (> 544) from the canvas at conditioning time.
            short_edge, allow_upscale = REF_IMAGE_SHORT_EDGE, True
        else:
            # `match` reads neither, and they are not reachable under it.
            short_edge, allow_upscale = REF_IMAGE_SHORT_EDGE, False
        size_policy = policy
        count, source_h, source_w = _image_shape(image, "image")
        if count > 1:
            # `_compile_reference_records` keeps only the first. Saying so is
            # the whole fix: wiring a video loader's IMAGE output here dropped
            # frames 2..N with no message at all.
            logger.warning(
                "[h3] image reference carries %d images; using the first. "
                "Append one node per reference, or use the video reference "
                "node for a clip.", count)
        # The aspect gate, at the node rather than at the compiler, so a
        # reference that cannot be conditioned fails before the VAE is touched.
        if not aspect_in_range(source_w, source_h):
            raise RuntimeError(
                f"A MiniMax H3 reference image must be within "
                f"{describe_aspect_range()}; this one is {source_w}x{source_h} "
                f"({source_w / source_h:.3g}). Crop it before referencing it.")
        if short_edge < CANVAS_MULTIPLE:
            raise ValueError(
                f"short_edge must be at least {CANVAS_MULTIPLE}, got {short_edge}")
        view = (qwen_view if isinstance(qwen_view, str)
                else qwen_view["qwen_view"])
        if view not in ("separate", "shared"):
            raise ValueError(f"unknown qwen_view {view!r}")
        if view == "shared":
            # 0 remains the INTERNAL representation of "one shared view" on
            # `RuntimeImageReference`, a derived value nobody types.
            qwen_short_edge = 0
        elif isinstance(qwen_view, str):
            qwen_short_edge = REF_QWEN_SHORT_EDGE
        else:
            qwen_short_edge = int(qwen_view["qwen_short_edge"])
            if qwen_short_edge < CANVAS_MULTIPLE:
                raise ValueError(
                    f"qwen_short_edge must be at least {CANVAS_MULTIPLE}, "
                    f"got {qwen_short_edge}")
        if prune not in REF_PRUNE_MODES:
            raise ValueError(f"unknown prune mode {prune!r}; expected one of {REF_PRUNE_MODES}")
        records = _reference_tuple(references) + (RuntimeImageReference(
            image=image, size_policy=size_policy,
            short_edge=int(short_edge), allow_upscale=bool(allow_upscale),
            qwen_short_edge=qwen_short_edge, use_vae=bool(use_vae),
            prune=str(prune), keep_mask=keep_mask,
        ),)
        detail = f"still, {source_w}x{source_h}"
        if not use_vae:
            detail += ", text encoder only (use_vae off)"
            if 0 < qwen_short_edge < short_edge:
                # Each alone passed the owner's eye once; together they leave
                # the model the encoder's reading of a small copy and nothing
                # else, and nobody has looked at that.
                detail += (f". Its only copy is the encoder's at a {qwen_short_edge} short "
                           "edge: untested together; set qwen_view to shared, or turn "
                           "use_vae on, if the still's detail matters")
        return io.NodeOutput(records, ui=ui.PreviewText(_appended_preview(records, 1, detail)))


class MiniMaxH3AppendRefVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3AppendRefVideo",
            display_name="Append MiniMax H3 Video Reference",
            category="MiniMaxH3/references",
            description=(
                "Add one video, and optionally its soundtrack, to the "
                "reference chain as <Video N> (and <Audio N>). Connect "
                "frames and video_info from the same video loader. Any frame "
                "rate works: the video is converted to 24 fps and cut to the "
                "length of the render. After a run, this node's preview "
                "shows the labels it got."
            ),
            inputs=[
                io.Image.Input("frames", tooltip="The video's frames, from a Video Helper Suite loader."),
                VHSVideoInfo.Input(
                    "video_info",
                    tooltip="The same loader's video_info output. This node reads the frame rate from it."),
                io.Audio.Input(
                    "soundtrack", optional=True,
                    tooltip=(
                        "Optional: the video's audio. It adds an <Audio N> "
                        "label to the prompt. The model hears it only when "
                        "both VAEs are wired on the conditioning node.")),
                H3References.Input("references", optional=True, tooltip=REFERENCES_CHAIN_TOOLTIP),
                # Appended 2026-10-05, last and optional, as the still's
                # switch was on 2026-10-03. On is what every serving
                # implementation does. Off is the masked lane's cheap motion
                # reference: the encoder reads the clip at two frames per
                # second and the video model gets no rows for it.
                io.Boolean.Input(
                    "use_vae", default=True, optional=True,
                    tooltip=(
                        "On (default): the video model gets its own copy of "
                        "this video, which costs rows on every sampling step.\n\n"
                        "Off: the video reaches the model only through the "
                        "text encoder's copy (two frames per second), and its "
                        "soundtrack is not used. Much cheaper; the model sees "
                        "less of the video.\n\n"
                        "The same as leaving vae unwired on the conditioning "
                        "node, for this one video."
                    ),
                ),
                io.Combo.Input(
                    "prune",
                    options=list(REF_PRUNE_MODES),
                    default="inherit",
                    optional=True,
                    tooltip=(
                        "Per-reference CodecOPSD pruning override. 'inherit' follows the encode node; "
                        "'keep' keeps 100% of this video's tokens."
                    ),
                ),
                io.Mask.Input(
                    "keep_mask",
                    optional=True,
                    tooltip=(
                        "Optional spatial/spatio-temporal keep mask (> 0.5): guarantees 100% token "
                        "retention inside the masked region when pruning is active."
                    ),
                ),
            ],
            outputs=[H3References.Output(display_name="references")],
        )

    @classmethod
    def execute(cls, frames, video_info, soundtrack=None, references=None, use_vae=True,
                prune="inherit", keep_mask=None):
        if prune not in REF_PRUNE_MODES:
            raise ValueError(f"unknown prune mode {prune!r}; expected one of {REF_PRUNE_MODES}")
        frame_count, height, width = _image_shape(frames, "frames")
        loaded_fps = _loaded_fps(video_info, frame_count, height, width)
        if soundtrack is not None:
            _audio_shape(soundtrack, "soundtrack")
        records = _reference_tuple(references) + (RuntimeVideoReference(
            frames=frames, loaded_fps=loaded_fps, soundtrack=soundtrack, use_vae=bool(use_vae),
            prune=str(prune), keep_mask=keep_mask,
        ),)
        detail = (f"video, {width}x{height}, {frame_count} frames"
                  + (" with its soundtrack" if soundtrack is not None else ""))
        if not use_vae:
            detail += ", text encoder only (use_vae off)"
            if soundtrack is not None:
                detail += "; the soundtrack keeps its label and is not heard"
        return io.NodeOutput(records, ui=ui.PreviewText(_appended_preview(
            records, 2 if soundtrack is not None else 1, detail)))


class MiniMaxH3AppendRefAudio(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3AppendRefAudio",
            display_name="Append MiniMax H3 Audio Reference",
            category="MiniMaxH3/references",
            description=(
                "Add one audio clip to the reference chain as <Audio N>. "
                "After a run, this node's preview shows the label it got."
            ),
            inputs=[
                io.Audio.Input(
                    "audio",
                    tooltip=(
                        "The audio clip, cut to the length of the render. The "
                        "text encoder never hears it: the video model does, "
                        "and only when an audio VAE is wired on the "
                        "conditioning node.")),
                H3References.Input("references", optional=True, tooltip=REFERENCES_CHAIN_TOOLTIP),
            ],
            outputs=[H3References.Output(display_name="references")],
        )

    @classmethod
    def execute(cls, audio, references=None):
        _audio_shape(audio, "audio")
        records = _reference_tuple(references) + (RuntimeAudioReference(audio=audio),)
        return io.NodeOutput(records, ui=ui.PreviewText(_appended_preview(
            records, 1, "audio")))


class MiniMaxH3ReferenceConditioning(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3ReferenceConditioning",
            display_name="MiniMax H3 Reference Conditioning (Ordered)",
            category="MiniMaxH3",
            description=(
                "Turn a reference chain and a prompt into the conditioning "
                "for the sampler, plus an empty latent of the right size. "
                "The prompt refers to each reference by its label: "
                "<Picture 1>, <Video 1>, <Audio 1>, numbered in chain "
                "order.\n\n"
                "Works with the H3 reference checkpoint and with fl2va; it "
                "does not check which one is loaded. After a run, the "
                "preview shows each reference's size and cost."
            ),
            inputs=[
                io.Clip.Input("clip", tooltip=CLIP_TOOLTIP),
                # Both optional since 0.99.33, mirroring core's
                # MiniMaxH3ReferenceToVideo after ComfyUI PR 16065. Absent,
                # a reference of that kind conditions the text encoder only.
                io.Vae.Input("vae", optional=True, tooltip=VIDEO_VAE_TOOLTIP),
                io.Vae.Input("audio_vae", optional=True, tooltip=AUDIO_VAE_TOOLTIP),
                H3References.Input("references", tooltip=REFERENCES_LIST_TOOLTIP),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True, tooltip=PROMPT_TOOLTIP),
                io.Int.Input("width", default=1344, min=32, max=16384, step=32, tooltip=WIDTH_TOOLTIP),
                io.Int.Input("height", default=768, min=32, max=16384, step=32, tooltip=HEIGHT_TOOLTIP),
                io.Int.Input("length", default=124, min=5, max=3600, step=17, tooltip=LENGTH_TOOLTIP),
                io.Combo.Input(
                    "video_policy", options=list(VIDEO_POLICIES),
                    default="comfy", optional=True, tooltip=VIDEO_POLICY_TOOLTIP,
                ),
                io.Combo.Input(
                    "image_policy", options=list(IMAGE_POLICIES),
                    default="comfy", optional=True, tooltip=IMAGE_POLICY_TOOLTIP,
                ),
                io.Boolean.Input(
                    "single_frame", default=False, optional=True,
                    tooltip=(
                        "On: the latent is one frame, a still image, and "
                        "length is not used. Still references only: a "
                        "reference video or audio has no duration to land in "
                        "on a one-frame target."
                    ),
                ),
                codec_pruning_schema_input(include_keep_slots=False),
            ],
            outputs=[
                io.Conditioning.Output(display_name="positive"),
                io.Latent.Output(),
            ],
        )

    @classmethod
    def execute(
        cls, clip, references, prompt, width=1344,
        height=768, length=124, video_policy="comfy",
        image_policy="comfy", vae=None, audio_vae=None,
        single_frame=False, codec_pruning="off",
    ):
        records = _reference_tuple(references)
        if not records:
            raise ValueError(
                "MiniMaxH3ReferenceConditioning needs at least one appended reference"
            )
        if not prompt or not prompt.strip():
            raise ValueError(
                "MiniMaxH3ReferenceConditioning needs a prompt; empty prompts "
                "condition on a pad token in core and are refused here"
            )
        if single_frame:
            if any(not isinstance(r, RuntimeImageReference) for r in records):
                raise ValueError(
                    "MiniMaxH3ReferenceConditioning: single_frame takes still "
                    "references only. A reference video or audio has no "
                    "duration to land in on a one-frame target; remove it, or "
                    "turn single_frame off."
                )
            # One frame, with the two audio steps the shared clock gives it.
            # Core's own empty latent cannot be asked for this: its
            # `temporal_shape` floors every length at five frames.
            latent, frame_count = _av_latent(width, height, 1, 2), 1
        else:
            latent, frame_count = _empty_av_latent(width, height, length)
        prune_mode, drop_rate, vlm_drop, prune_backend, _keep_slots = parse_codec_pruning(codec_pruning)
        vlm_keeps: list[tuple[torch.Tensor, int] | None] = []
        ref_items, ref_blocks = _compile_reference_records(
            records, vae, audio_vae, width, height, frame_count,
            video_policy=video_policy, image_policy=image_policy,
            codec_pruning=prune_mode, drop_rate=drop_rate,
            vlm_drop=vlm_drop, prune_backend=prune_backend,
            out_vlm_keeps=vlm_keeps,
        )
        labels = assign_labels(_order_records(records))
        if any(k is not None for k in vlm_keeps):
            from .reference_encode import condition_prompt, encode_references

            encoded = encode_references(
                clip, ref_items, labels=labels, vlm_keeps=vlm_keeps,
            )
            conditioning = condition_prompt(encoded, normalize_prompt(prompt))
            text_rows = conditioning[0][1].pop("minimax_codec_text_rows", None)
            ref_blocks = attach_text_rows_to_refs(ref_blocks, text_rows)
        else:
            tokens = clip.tokenize(normalize_prompt(prompt), minimax_ref_items=ref_items)
            conditioning = clip.encode_from_tokens_scheduled(tokens)
            from .h3_spans import attach_span_masks
            attach_span_masks(conditioning, clip, tokens)
        if ref_blocks:
            # Absent, not []: `model_base` builds the text-only layout for a
            # missing key and a refs=[] layout for an empty one, and core
            # sends the former, so the encoder-only arm of the two nodes
            # must reach the DiT by the same door.
            conditioning = node_helpers.conditioning_set_values(
                conditioning, {"minimax_refs": ref_blocks}
            )
        logger.info(
            "[h3] ordered reference conditioning: %dx%d, %d frames, %d "
            "record(s), presentation=%s, DiT reference block(s)=%d%s, "
            "video_policy=%s, image_policy=%s",
            width, height, frame_count, len(records), labels,
            len(ref_blocks),
            "" if ref_blocks else " (encoder only: no reference got a VAE copy)",
            video_policy, image_policy,
        )
        # The same pricing the report node shows beforehand, on the node
        # itself once it has run. Geometry only; a failure here must never
        # fail the render, so it is logged and the preview is skipped.
        preview = None
        try:
            from .reference_report import format_report, price_references
            preview = format_report(price_references(
                records, width, height, length, image_policy=image_policy,
                video_policy=video_policy, clip=clip, prompt=prompt,
                single_frame=single_frame))
        except Exception as exc:  # pragma: no cover - reporting must not gate
            logger.warning("[h3] reference report skipped: %s", exc)
        return io.NodeOutput(conditioning, latent,
                             ui=ui.PreviewText(preview) if preview else None)

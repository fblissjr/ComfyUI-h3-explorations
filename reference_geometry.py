"""The one implementation of H3 reference-image sizing.

**Why this is a module and not a method.** Two consumers apply this arithmetic
and they do not share a process. `MiniMaxH3AppendRefImage` records the decision
inside a ComfyUI graph; `bench/preflight_graph.py` and
`bench/price_reference_settings.py` apply the same decision to image sizes
named on a command line, with no graph anywhere. Two implementations of that
is the drift nothing would have caught, because both copies would be
individually correct and would disagree only on inputs neither author tried.

**Stage one of two.** This is *upstream role sizing*: what geometry the
reference is prepared at before any Qwen processor sees it. The second stage,
what the selected Qwen still-image policy then does to it, is
`qwen_image_settings` below. Keeping the two stages in separate modules is
deliberate: they were conflated in `reference_fit.py`, which read Comfy's
native `process_qwen2vl_images` default as though it were the ceiling for
every deployment.

**Two policies, since 2026-09-13.** `comfy` applies nothing here and leaves
the still to whatever processor the loaded CLIP carries, which for a
core-loaded encoder is `comfy/text_encoders/qwen_vl.py::process_qwen2vl_images`
with its own defaults. `release` pre-applies the bounds the release declares
in `vendor_config/preprocessor_config.json`. A third policy, `encoder`, read a
processor contract stamped by the AWQ adapter and resolved to `comfy` on any
core-loaded CLIP; the AWQ lane closed on 2026-08-27 and the policy was removed
with it (`docs/decisions.md`).
"""

from __future__ import annotations

import math

from comfy_extras.nodes_minimax_h3 import CANVAS_MULTIPLE, REF_IMAGE_SHORT_EDGE

SIZE_POLICIES = ("match", "max", "tiered")
TIER_CANVAS_SHORT_EDGE = 544
TIER_BELOW_SHORT_EDGE = 1024
TIER_AT_OR_ABOVE_SHORT_EDGE = 2048

__all__ = [
    "CANVAS_MULTIPLE",
    "REF_IMAGE_SHORT_EDGE",
    "IMAGE_POLICIES",
    "SIZE_POLICIES",
    "TIER_CANVAS_SHORT_EDGE",
    "TIER_BELOW_SHORT_EDGE",
    "TIER_AT_OR_ABOVE_SHORT_EDGE",
    "tier_short_edge",
    "fit_reference_image",
    "qwen_image_settings",
    "qwen_image_size",
    "qwen_smart_resize",
    "qwen_video_smart_resize",
    "latent_rows",
    "snap_to_multiple",
]


def tier_short_edge(canvas_w: int, canvas_h: int) -> int:
    """Return the `tiered` reference short edge (`1024` at `<= 544` short edge, `2048` above `544`).

    Matches upstream `pika_h3.core.buckets.reference_short_edge_for_canvas`,
    which places a canvas in the smallest tier whose `short_edge >= min(w, h)`:
    `p480` (`480`) and `p544` (`544`) map to `1024`, while any canvas above
    `544` lands in `p768` (`768`) or higher and maps to `2048`.
    """
    return (
        TIER_BELOW_SHORT_EDGE
        if min(int(canvas_w), int(canvas_h)) <= TIER_CANVAS_SHORT_EDGE
        else TIER_AT_OR_ABOVE_SHORT_EDGE
    )


def snap_to_multiple(value: float, scale: float = 1.0) -> int:
    """Round `value * scale` to the canvas multiple, never below one step."""
    return max(CANVAS_MULTIPLE,
               round(value * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)


def fit_reference_image(
    source_w: int, source_h: int, *, size_policy: str = "max",
    short_edge: int = REF_IMAGE_SHORT_EDGE, allow_upscale: bool = False,
    canvas_w: int | None = None, canvas_h: int | None = None,
) -> tuple[int, int]:
    """Return the `(width, height)` a reference image is prepared at.

    `match` sizes from the target canvas area, which is why `canvas_w` and
    `canvas_h` are required for it and meaningless for `max`. `max` sizes from
    `short_edge` alone and is therefore resolvable without a canvas -- that
    asymmetry is why the sizing knobs can live on the append node while the
    resize itself happens at the conditioner.

    `allow_upscale` applies to `max` ONLY. False reproduces ComfyUI, which
    clamps its scale with `min(1.0, ...)` and only ever shrinks, and sglang's
    `max` resize mode; True reproduces diffusers, DiffSynth-Studio and
    sglang's default `diffusers` mode, which scale the short edge to its
    target up or down. vllm-omni keeps a still at its own size (since its
    #8253) unless a caller passes a canvas area to shrink it to.
    `docs/core/h3_references.md` owns what that costs. Under
    `match` the flag is ignored -- see the branch below for why.
    """
    if size_policy not in SIZE_POLICIES:
        raise ValueError(
            f"unknown image size policy {size_policy!r}; "
            f"expected one of {SIZE_POLICIES}")
    if source_w < 1 or source_h < 1:
        raise ValueError(f"reference image has no area: {source_w}x{source_h}")

    if size_policy == "match":
        if not canvas_w or not canvas_h:
            raise ValueError(
                "size_policy='match' sizes a reference from the target canvas "
                "area, so canvas_w and canvas_h are required. 'max' is the "
                "canvas-independent policy.")
        # **`match` never enlarges, whatever `allow_upscale` says.** Core
        # clamps with `min(1.0, ...)` in BOTH of its modes, and `match` means
        # "cap at the target pixel area" -- a cap that could raise a small
        # reference is not a cap. Honouring `allow_upscale` here would also
        # silently change what every pre-fold saved graph does, since before
        # the fold this branch had no upscale knob to read at all. The append
        # node warns when the two are combined; this is what that warning is
        # telling the truth about.
        full = math.sqrt((canvas_w * canvas_h) / (source_w * source_h))
        scale = min(1.0, full)
    elif size_policy == "tiered":
        if not canvas_w or not canvas_h:
            raise ValueError(
                "size_policy='tiered' chooses a 1024 or 2048 reference short "
                "edge from the target canvas, so canvas_w and canvas_h are "
                "required. 'max' is the canvas-independent policy.")
        edge = tier_short_edge(canvas_w, canvas_h)
        scale = edge / min(source_w, source_h)
    else:
        if short_edge < CANVAS_MULTIPLE:
            raise ValueError(
                f"short_edge must be at least {CANVAS_MULTIPLE}, got {short_edge}")
        full = short_edge / min(source_w, source_h)
        scale = full if allow_upscale else min(1.0, full)

    return snap_to_multiple(source_w, scale), snap_to_multiple(source_h, scale)


IMAGE_POLICIES = ("comfy", "release")


def _vendor_config():
    """The release's declared processor configs, imported lazily.

    Lazily and both ways: this module is imported as a package member by the
    nodes and as a top-level module by `bench/preflight_graph.py` and
    `bench/count_packed_rows.py`, and a caller that only wants
    `fit_reference_image` should not pay for the import.
    """
    try:
        from . import vendor_config
    except ImportError:  # pragma: no cover - top-level import for the tools
        import vendor_config  # type: ignore[no-redef]
    return vendor_config


def qwen_image_settings(image_policy: str) -> tuple[tuple[int, int], dict]:
    """Return the bounds and geometry owned by the selected STILL policy.

    `comfy` returns nothing to apply: it is the passthrough that leaves the
    still exactly as core would, which is what every graph got before this
    existed and therefore what the default has to be. `release` is the
    release's own declaration, read through `vendor_config`.
    """
    if image_policy == "comfy":
        raise ValueError(
            "the comfy still policy has no configured processor; callers must "
            "skip the Qwen stage entirely rather than ask for its settings")
    if image_policy == "release":
        vendor_config = _vendor_config()
        return vendor_config.image_pixel_bounds(), vendor_config.patch_geometry()
    raise ValueError(f"no configured Qwen processor for policy {image_policy!r}")


def release_qwen_grid_bounds() -> tuple[int, int, int]:
    """Return `(grid_factor, min_pixels, max_pixels)` from `vendor_config`."""
    (min_pixels, max_pixels), geometry = qwen_image_settings("release")
    return int(geometry["patch_size"]) * int(geometry["merge_size"]), int(min_pixels), int(max_pixels)


def qwen_smart_resize(
    height: int, width: int, factor: int, min_pixels: int, max_pixels: int,
) -> tuple[int, int]:
    """Qwen2/3-VL still-image grid resize returning ``(height, width)``.

    Exact release math (matching ``Qwen2VLImageProcessorFast`` / ``vendor_config``)
    without importing ``transformers`` or ComfyUI's internal ``qwen_vl`` module.
    """
    if max(height, width) / min(height, width) > 200:
        raise ValueError(
            f"absolute aspect ratio must be smaller than 200, "
            f"got {max(height, width) / min(height, width)}"
        )
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return int(h_bar), int(w_bar)


def qwen_video_smart_resize(
    num_frames: int, height: int, width: int,
    temporal_factor: int = 2, factor: int = 32,
    min_pixels: int = 4096, max_pixels: int = 25165824,
) -> tuple[int, int]:
    """Qwen3-VL video grid resize returning ``(height, width)``.

    Matches ``Qwen3VLVideoProcessor`` / ``vendor_config/video_preprocessor_config.json``
    exact ``round(num_frames / temporal_factor) * temporal_factor`` budgeting (unlike
    ComfyUI's ``qwen2vl_video_smart_resize``, which uses ``math.ceil`` and diverges on
    odd 2 fps sample counts where ``beta`` can fall below ``1.0``).
    """
    if num_frames < temporal_factor:
        raise ValueError(
            f"t:{num_frames} must be larger than temporal_factor:{temporal_factor}"
        )
    if height < factor or width < factor:
        scale = max(factor / height, factor / width)
        height = int(height * scale)
        width = int(width * scale)
    if max(height, width) / min(height, width) > 200:
        raise ValueError(
            f"absolute aspect ratio must be smaller than 200, "
            f"got {max(height, width) / min(height, width)}"
        )
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    t_bar = round(num_frames / temporal_factor) * temporal_factor
    if t_bar * h_bar * w_bar > max_pixels:
        beta = math.sqrt((num_frames * height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif t_bar * h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (num_frames * height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return int(h_bar), int(w_bar)


def qwen_image_size(width: int, height: int, image_policy: str) -> tuple[int, int]:
    """Return the selected still policy's Qwen view as ``(width, height)``.

    Pre-applying this is what puts both towers on one size. Core hands ONE
    tensor to the VAE and stashes the SAME object for the conditioner, so a
    Qwen-side resize that fires after the VAE has already encoded leaves the
    DiT holding latent rows at one resolution and hidden states at another for
    a single reference, silently.

    Uses our owned ``qwen_smart_resize`` (exact ``vendor_config`` release math),
    which enforces a FLOOR as well as a ceiling: a still under the policy's
    `min_pixels` is enlarged by it. That is a real behaviour of the declared
    policy, not a bug to clamp away, and callers log it.
    """
    (min_pixels, max_pixels), geometry = qwen_image_settings(image_policy)
    factor = int(geometry["patch_size"]) * int(geometry["merge_size"])
    target_h, target_w = qwen_smart_resize(
        height=height, width=width, factor=factor,
        min_pixels=min_pixels, max_pixels=max_pixels,
    )
    return int(target_w), int(target_h)


def latent_rows(width: int, height: int) -> int:
    """Packed rows a reference of this pixel size contributes to the DiT.

    Two stages, not one. The VAE compresses space by 16, then the DiT
    patchifies that latent with `patch_size=(1, 2, 2)` before anything is
    attended (`comfy/ldm/minimax/model.py`, `patchify_video`). Counting only
    the VAE stage reports four times what the sequence actually carries.

    These are not Qwen vision tokens. The two coincide below the selected
    still-image policy's ceiling and diverge above it.
    """
    return (height // 32) * (width // 32)

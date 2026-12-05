"""MiniMax H3 Encoder Lens: draw one layer of H3's text encoder with MiniMax-H3-Image.

The node stands where core's `MiniMax H3 Image Conditioning` stands in the shipped image graph
(`workflows/image/h3_image_t2i_api.json`, node 5) and gives the same two outputs in the same order,
so a lens graph is that graph with one class changed. It owns the encode, because it has to capture a
layer the clip does not return and has to know which rows are the tail.

The method and its checks are `h3_lens.py` and `bench/check_h3_lens.py`. What was drawn with it, and
why each default is what it is, is in `docs/handoffs/2026-12-03_encoder_lens_stage_c.md`. The
defaults are an agent's read of contact sheets, on the image model, on short prose prompts.

Text only. A prompt with a picture in it is refused (`h3_lens.py::token_ids`): a picture's rows drew
nothing through this lens (`bench/picture_lens.py`).
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

_COMFY_ROOT = next(
    (p for p in Path(__file__).resolve().parents if (p / "comfy_api").is_dir()),
    None,
)
if _COMFY_ROOT is not None and str(_COMFY_ROOT) not in sys.path:
    sys.path.append(str(_COMFY_ROOT))

import comfy.model_management
from comfy.text_encoders.llama import Qwen3VL_32BConfig
from comfy_api.latest import io
from comfy_extras.nodes_minimax_h3 import CANVAS_MULTIPLE, IMAGE_SIZE, _av_latent, _empty_av_latent

try:
    from . import h3_lens
except ImportError:  # run from the repo root, as the bench tools do
    import h3_lens

#: The encoder's layer count, and so the number of the layer H3 was trained on.
TRAINED_LAYER = Qwen3VL_32BConfig.num_hidden_layers

#: The tail every described thought drew under on both seeds (stage b of `bench/encoder_lens.py`). It
#: points back at the thought; the same caption without "of it" drew nothing.
DEFAULT_TAIL = "A photograph of it."

#: Stage e's pick: rows of a lower layer brought to the size the DiT was trained on, row 0 left alone.
DEFAULT_NORM = "body_keep_first"

#: The largest side the canvas widgets take, as `h3_image_nodes.py::MiniMaxH3ImageDownscale` has it.
MAX_SIDE = 16384


def empty_image_latent(width: int, height: int) -> dict:
    """The empty MiniMax-H3-Image latent for a canvas, as core's image conditioning node makes it
    (`comfy_extras/nodes_minimax_h3.py::MiniMaxH3ImageConditioning.execute`)."""
    latent = torch.zeros([1, 24, 1, height // 16, width // 16], device=comfy.model_management.intermediate_device())
    return {"samples": latent}


class MiniMaxH3EncoderLens(io.ComfyNode):
    """Thought + tail -> the conditioning of the tail's rows at one encoder layer, and an empty latent."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3EncoderLens",
            display_name="MiniMax H3 Encoder Lens",
            category="model/conditioning/minimax",
            description=(
                "Shows what H3's text encoder made of a thought. The encoder reads the thought followed by "
                "the tail; the image model is handed only the first row and the tail's rows, so nothing it "
                "draws of the thought came from the thought's own words. Takes the place of MiniMax H3 "
                "Image Conditioning in a text-to-image graph. Text only."
            ),
            inputs=[
                io.Clip.Input("clip", tooltip="H3's text encoder, from MiniMax H3 Encoder Loader."),
                io.String.Input(
                    "thought", multiline=True,
                    tooltip=(
                        "What the encoder reads and the image model never sees, for example a sentence "
                        "that describes an object without naming it. Its rows are dropped after the encode."
                    ),
                ),
                io.String.Input(
                    "tail", default=DEFAULT_TAIL,
                    tooltip=(
                        "The words whose rows are drawn. They come after the thought, joined by one space, "
                        "so they have read it. A tail that points back at the thought draws it; a tail "
                        "that gives a word to say gets that word lettered into the picture."
                    ),
                ),
                io.Int.Input(
                    "width", default=IMAGE_SIZE, min=CANVAS_MULTIPLE, max=MAX_SIDE, step=CANVAS_MULTIPLE,
                    tooltip="Canvas width in pixels. Wire MiniMax H3 Image Size's width here.",
                ),
                io.Int.Input(
                    "height", default=IMAGE_SIZE, min=CANVAS_MULTIPLE, max=MAX_SIDE, step=CANVAS_MULTIPLE,
                    tooltip="Canvas height in pixels. Wire MiniMax H3 Image Size's height here.",
                ),
                io.Int.Input(
                    "layer", default=TRAINED_LAYER, min=1, max=TRAINED_LAYER,
                    tooltip=(
                        "Which encoder layer's rows are drawn, counted from 1. The largest value is the "
                        "layer the image model was trained on. Lower layers are for looking, and the "
                        "picture gets less reliable the lower the layer."
                    ),
                ),
                io.Combo.Input(
                    "norm", options=list(h3_lens.NORM_MODES), default=DEFAULT_NORM,
                    tooltip=(
                        "How a lower layer's rows are handed over. raw: as the layer made them, smaller "
                        "than the image model was trained on. body: every row scaled to the trained "
                        "layer's size. body_keep_first: the same, with the first row left as it is. At "
                        "the trained layer the three are the same."
                    ),
                ),
            ],
            outputs=[io.Conditioning.Output(display_name="positive"), io.Latent.Output()],
        )

    @classmethod
    def execute(cls, clip, thought, tail, width, height, layer, norm) -> io.NodeOutput:
        conditioning, _kept = h3_lens.read(clip, thought, tail, layer, norm)
        return io.NodeOutput(conditioning, empty_image_latent(width, height))


class MiniMaxH3HiddenPreamble(io.ComfyNode):
    """Prepend an invisible preamble before a real image or video prompt, then drop the preamble rows before the DiT."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3HiddenPreamble",
            display_name="MiniMax H3 Hidden Preamble",
            category="model/conditioning/minimax",
            description=(
                "Prepends an invisible art-direction, style, or object preamble before a real H3 prompt inside "
                "Qwen3-VL-32B, then drops the preamble rows before the DiT (keeping row 0 and the real prompt rows). "
                "Works with MiniMax-H3-Image, MiniMax-H3 video, and MiniMaxH3SpatialQueryRouter region_conditioning. "
                "When preamble is left blank, encodes prompt unsliced at the chosen layer and norm (composition/variant dial)."
            ),
            inputs=[
                io.Clip.Input("clip", tooltip="H3's text encoder, from MiniMax H3 Encoder Loader."),
                io.String.Input(
                    "preamble",
                    multiline=True,
                    default="",
                    tooltip=(
                        "Invisible brief read by Qwen3-VL-32B and dropped before the DiT (e.g. an artistic medium "
                        "or object description). Reference it from prompt with a pointer such as 'in that style' or 'at it'. "
                        "Leave blank to encode prompt unsliced at the chosen layer."
                    ),
                ),
                io.String.Input(
                    "prompt",
                    multiline=True,
                    tooltip="The real image or video prompt kept and handed to the DiT.",
                ),
                io.Int.Input(
                    "layer",
                    default=TRAINED_LAYER,
                    min=1,
                    max=TRAINED_LAYER,
                    tooltip=(
                        "1-based encoder layer to read (default is the trained layer). Lower layers such as 40-48 "
                        "under body_keep_first act as a clean design/framing variation dial on unsliced prompts."
                    ),
                ),
                io.Combo.Input(
                    "norm",
                    options=list(h3_lens.NORM_MODES),
                    default=DEFAULT_NORM,
                    tooltip="Row norm matching for layers below the trained layer (body_keep_first recommended).",
                ),
                io.Boolean.Input(
                    "drop_row0",
                    default=False,
                    tooltip="Remove row 0 (the opening attention sink) as a zero-seed-change composition/variant reshuffle.",
                ),
            ],
            outputs=[io.Conditioning.Output(display_name="positive")],
        )

    @classmethod
    def execute(cls, clip, preamble, prompt, layer, norm, drop_row0) -> io.NodeOutput:
        if isinstance(preamble, str) and preamble.strip():
            cond, _info = h3_lens.hidden_preamble(clip, preamble, prompt, layer=layer, mode=norm)
        else:
            cond, _info = h3_lens.read_layer(clip, prompt, layer, norm)
        if drop_row0:
            cond = h3_lens.drop_row0(cond)
        return io.NodeOutput(cond)


class MiniMaxH3LensBlend(io.ComfyNode):
    """Row-wise spherical linear interpolation (SLERP) between two matching-shape lens conditionings."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3LensBlend",
            display_name="MiniMax H3 Lens Blend (SLERP)",
            category="model/conditioning/minimax",
            description=(
                "Spherical linear interpolation (SLERP) with linearly interpolated norms across two matching-shape "
                "lens conditionings (e.g. two MiniMaxH3EncoderLens outputs using the same tail) for zero-training "
                "concept hybrids."
            ),
            inputs=[
                io.Conditioning.Input("conditioning_a", tooltip="First lens conditioning (alpha = 0.0)."),
                io.Conditioning.Input("conditioning_b", tooltip="Second lens conditioning of the same token length (alpha = 1.0)."),
                io.Float.Input(
                    "alpha",
                    default=0.5,
                    min=0.0,
                    max=1.0,
                    step=0.05,
                    tooltip="Interpolation weight from conditioning_a (0.0) to conditioning_b (1.0).",
                ),
                io.Boolean.Input(
                    "keep_row0",
                    default=True,
                    tooltip="Keep row 0 unchanged from conditioning_a while SLERPing the content/tail rows.",
                ),
            ],
            outputs=[io.Conditioning.Output(display_name="positive")],
        )

    @classmethod
    def execute(cls, conditioning_a, conditioning_b, alpha, keep_row0) -> io.NodeOutput:
        return io.NodeOutput(
            h3_lens.slerp_conditioning(conditioning_a, conditioning_b, alpha, keep_row0=keep_row0)
        )


EMPTY_LATENT_MODES = ("image", "av", "av_single_frame")


class MiniMaxH3EmptyLatent(io.ComfyNode):
    """Create an empty H3 image or joint audio-video latent without running Qwen3-VL-32B."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3EmptyLatent",
            display_name="MiniMax H3 Empty Latent",
            category="model/conditioning/minimax",
            description=(
                "Creates an empty MiniMax-H3-Image latent (24-channel) or joint MiniMax-H3 audio-video "
                "NestedTensor latent without running Qwen3-VL-32B, for pairing with MiniMaxH3HiddenPreamble "
                "or MiniMaxH3LensBlend so text encoding runs only once."
            ),
            inputs=[
                io.Combo.Input(
                    "mode",
                    options=list(EMPTY_LATENT_MODES),
                    default="image",
                    tooltip=(
                        "image: 24-ch MiniMax-H3-Image latent. av: joint video+audio NestedTensor latent "
                        "of `length` frames. av_single_frame: 1-frame AV latent with 2 audio steps."
                    ),
                ),
                io.Int.Input(
                    "width",
                    default=IMAGE_SIZE,
                    min=CANVAS_MULTIPLE,
                    max=MAX_SIDE,
                    step=CANVAS_MULTIPLE,
                    tooltip="Canvas width in pixels (multiple of 32).",
                ),
                io.Int.Input(
                    "height",
                    default=IMAGE_SIZE,
                    min=CANVAS_MULTIPLE,
                    max=MAX_SIDE,
                    step=CANVAS_MULTIPLE,
                    tooltip="Canvas height in pixels (multiple of 32).",
                ),
                io.Int.Input(
                    "length",
                    default=90,
                    min=1,
                    max=362,
                    step=1,
                    tooltip="Frame count for mode='av' (ignored when mode is 'image' or 'av_single_frame').",
                ),
            ],
            outputs=[io.Latent.Output(display_name="latent")],
        )

    @classmethod
    def execute(cls, mode: str, width: int, height: int, length: int) -> io.NodeOutput:
        if mode == "image":
            return io.NodeOutput(empty_image_latent(int(width), int(height)))
        if mode == "av_single_frame":
            return io.NodeOutput(_av_latent(int(width), int(height), 1, 2))
        if mode == "av":
            latent, _frame_count = _empty_av_latent(int(width), int(height), int(length))
            return io.NodeOutput(latent)
        raise ValueError(f"mode must be one of {EMPTY_LATENT_MODES}, got {mode!r}")

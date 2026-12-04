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
from comfy_extras.nodes_minimax_h3 import CANVAS_MULTIPLE, IMAGE_SIZE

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

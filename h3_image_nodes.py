"""MiniMax-H3-Image: canvas size (`MiniMaxH3ImageSize`) and local `heylook` prompt expander (`MiniMaxH3ImagePromptExpander`).

1. `MiniMaxH3ImageSize`:
   Core's `MiniMax H3 Image Conditioning` takes a width and a height in pixels.
   Left at 0 it uses the first picture's own size, which for most pictures is
   below the size the model card says the model works well at; set by hand it
   means working out a size of the right area at the right shape with both sides
   a multiple of 32. This node does that arithmetic: it takes megapixels and a
   shape and gives the width and height to wire into the conditioning node.

   The rule is the vendor's (`size_for` in the release's `examples/context_ir.py`,
   held as `workflows/h3_config.py::h3_image_size`). The shape is one of the ten
   ratios the vendor's prompt expander may choose, the shape of a picture wired
   in, or an optional `shape_from_expander` string (`'4:3'`, `'5:3'`,
   `'same as the picture'`, ...) emitted by `MiniMaxH3ImagePromptExpander`.

2. `MiniMaxH3ImagePromptExpander`:
   Expands a short text-to-image request or `1..16`-picture edit instruction
   against a local or LAN `heylookitsanllm` server (`POST /v1/messages` SSE)
   using the standalone prompts in `docs/system_prompts/h3_image/`:
   - Resolves model ids at runtime from `GET /v1/models` (gated on `capabilities`
     `chat` and, when pictures are wired, `vision`, preferring a resident model
     from `GET /v1/system/metrics`; never a hardcoded model id).
   - Downscales wired reference pictures client-side (longest edge <= 2048 px,
     Lanczos, EXIF-aware for file/bytes callers, PNG kept for alpha/PNG inputs
     and quality-85 JPEG for photos) and sends them on the `user` turn in exact
     `<Picture 1>..<Picture N>` order.
   - Retries HTTP 503 (`model_overloaded`) with `Retry-After` backoff, sends a
     fresh UUID `X-Request-ID` per attempt, cancels in-flight runs via stream
     close + `DELETE /v1/requests/{id}` on ComfyUI interrupt, separates
     `thinking_delta` from `text_delta`, treats in-band `event: error` as a
     terminal failure, and parses `(prompt, shape)` through `parse_expander_reply`.
"""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable, Sequence

import httpx
import numpy as np
from PIL import Image

_COMFY_ROOT = next(
    (p for p in Path(__file__).resolve().parents if (p / "comfy_api").is_dir()),
    None,
)
if _COMFY_ROOT is not None and str(_COMFY_ROOT) not in sys.path:
    sys.path.append(str(_COMFY_ROOT))

from comfy_api.latest import io

_HERE = Path(__file__).resolve().parent
if str(_HERE / "workflows") not in sys.path:
    sys.path.insert(0, str(_HERE / "workflows"))
from h3_config import (  # noqa: E402
    H3_IMAGE_ASPECT_OF_PICTURE,
    H3_IMAGE_ASPECTS,
    H3_IMAGE_DELIVER_MEGAPIXELS,
    H3_IMAGE_MEGAPIXELS,
    H3_IMAGE_MEGAPIXELS_RANGE,
    H3_IMAGE_SIZE_MULTIPLE,
    h3_image_size,
    # The size math lives in h3_config so torch-free tools (bench/preflight_transform.py) share it;
    # re-exported here for app/graph_builder.py, bench/encoder_lens.py and bench/check_h3_image.py.
    resolve_canvas_and_target_size,
    resolve_size,  # noqa: F401
)

try:
    from .heylook_client import (  # noqa: E402
        CANONICAL_PRESET_SLUGS,
        DEFAULT_HEYLOOK_MODEL,
        HEYLOOK_IMAGE_MAX_EDGE,
        HEYLOOK_JPEG_QUALITY,
        SAMPLER_MODES,
        THINKING_MODES,
        HeylookCancelToken,
        HeylookOverloadedError,
        HeylookStreamResult,
        _comfy_interrupt_check,
        _resolve_allow_key,
        _extract_inline_thinking,
        _extract_system_text,
        _fact_value,
        _http_error,
        _iter_sse,
        assistant_replay_message,
        build_heylook_provenance,
        build_heylook_repair_turn,
        settings_set_fields,
        clip_reply_note,
        split_reply_intro,
        split_reply_signoff,
        strip_leading_think,
        strip_simple_fence,
        unwrap_reply_fence,
        build_heylook_request_body,
        cancel_heylook_request,
        apply_addon_template,
        compose_preset_system_prompt,
        discover_heylook_model,
        expand_heylook_preset,
        format_heylook_report,
        make_heylook_client,
        normalize_heylook_base_url,
        parse_extend_directive,
        _prepare_heylook_tensor_with_size,
        prepare_heylook_image,
        prepare_heylook_images_for_model,
        prepare_heylook_images_with_meta,
        prepare_heylook_tensor,
        probe_heylook_catalog,
        probe_heylook_server_info,
        resolve_heylook_base_url,
        resolve_heylook_preset_stack_for_request,
        resolve_image_max_tokens,
        stream_heylook_message,
        stream_heylook_with_repair,
        try_inherit_heylook_preset,
        with_heylook_backoff,
    )
    from .auto_edit_prompt import (  # noqa: E402
        THINKING_LOOP_GUARD_OPTIONS,
        _filter_custom_sampler_widgets,
        _tensor_to_heylook_bytes,
        compute_expander_fingerprint,
        format_concept_brief_block,
        list_concept_options,
        load_concept_brief,
        parse_thinking_budget_input,
        parse_thinking_loop_guard_input,
    )
except ImportError:  # run from the repo root by a check
    from heylook_client import (  # noqa: E402
        CANONICAL_PRESET_SLUGS,
        DEFAULT_HEYLOOK_MODEL,
        HEYLOOK_IMAGE_MAX_EDGE,
        HEYLOOK_JPEG_QUALITY,
        SAMPLER_MODES,
        THINKING_MODES,
        HeylookCancelToken,
        HeylookOverloadedError,
        HeylookStreamResult,
        _comfy_interrupt_check,
        _resolve_allow_key,
        _extract_inline_thinking,
        _extract_system_text,
        _fact_value,
        _http_error,
        _iter_sse,
        assistant_replay_message,
        build_heylook_provenance,
        build_heylook_repair_turn,
        settings_set_fields,
        clip_reply_note,
        split_reply_intro,
        split_reply_signoff,
        strip_leading_think,
        strip_simple_fence,
        unwrap_reply_fence,
        build_heylook_request_body,
        cancel_heylook_request,
        apply_addon_template,
        compose_preset_system_prompt,
        discover_heylook_model,
        expand_heylook_preset,
        format_heylook_report,
        make_heylook_client,
        normalize_heylook_base_url,
        parse_extend_directive,
        _prepare_heylook_tensor_with_size,
        prepare_heylook_image,
        prepare_heylook_images_for_model,
        prepare_heylook_images_with_meta,
        prepare_heylook_tensor,
        probe_heylook_catalog,
        probe_heylook_server_info,
        resolve_heylook_base_url,
        resolve_heylook_preset_stack_for_request,
        resolve_image_max_tokens,
        stream_heylook_message,
        stream_heylook_with_repair,
        try_inherit_heylook_preset,
        with_heylook_backoff,
    )
    from auto_edit_prompt import (  # noqa: E402
        THINKING_LOOP_GUARD_OPTIONS,
        _filter_custom_sampler_widgets,
        _tensor_to_heylook_bytes,
        compute_expander_fingerprint,
        format_concept_brief_block,
        list_concept_options,
        load_concept_brief,
        parse_thinking_budget_input,
        parse_thinking_loop_guard_input,
    )


_SAME_AS_PICTURE_ALIASES = frozenset({
    H3_IMAGE_ASPECT_OF_PICTURE.lower(),
    "same",
    "source",
    "adaptive",
})
# The model's aspect-ratio line, wherever it sits; text after it is removed with a note.
_RATIO_LINE_RE = re.compile(r"(?im)^[ \t]*(?:target_)?aspect_ratio[ \t]*:[ \t]*([^\n]+?)[ \t]*$")
# A vendor JSON caption that starts after some other text.
_JSON_CAPTION_START_RE = re.compile(r'\{\s*"(?:expanded_caption|aspect_ratio|target_aspect_ratio)"\s*:')


def _normalize_aspect_ratio(raw: str) -> str:
    val = raw.strip()
    if val.lower() in _SAME_AS_PICTURE_ALIASES:
        return H3_IMAGE_ASPECT_OF_PICTURE
    parts = val.split(":")
    if len(parts) == 2 and all(p.isdigit() for p in parts):
        w, h = int(parts[0]), int(parts[1])
        if w > 0 and h > 0:
            return f"{w}:{h}"
    raise ValueError(
        f"invalid aspect_ratio {raw!r}; expected 'W:H' with positive integers or '{H3_IMAGE_ASPECT_OF_PICTURE}'"
    )


def parse_expander_reply(text: str) -> tuple[str, str | None]:
    """Split an LLM/VLM expander reply into `(clean_prompt, shape_or_none)`.

    The same parse as `tidy_expander_reply`, without its notes of what was removed.
    """
    prompt, ratio, _notes = tidy_expander_reply(text)
    return prompt, ratio


def tidy_expander_reply(text: str) -> tuple[str, str | None, list[str]]:
    """Split an expander reply into `(clean_prompt, shape_or_none, notes)`.

    Accepts:
    - Plain-text captions, optionally followed by an `aspect_ratio: <W:H | same as the picture>`
      (or `target_aspect_ratio: ...`) line (`docs/system_prompts/h3_image/`).
    - Vendor JSON objects (`{"expanded_caption": "...", "aspect_ratio" | "target_aspect_ratio": "..."}`),
      also when text comes before or after the object.
    - Replies prefixed with `<think>...</think>` blocks (or prefilled `...</think>`), or holding one
      fenced block.

    What the model wrapped around the caption is removed and named in `notes`, one per change: a
    code fence and the text around it, a one-line intro, a closing note to the user, and text after
    the JSON object or the aspect-ratio line. Nothing is removed without a note.

    Any non-`None` shape returned is either `H3_IMAGE_ASPECT_OF_PICTURE` or normalized `'W:H'`
    with positive integers, ready for `resolve_size`. Raises `ValueError` on unclosed `<think>`,
    malformed JSON, invalid ratio strings, or an empty caption.
    """
    if not isinstance(text, str):
        raise ValueError(f"expected str reply, got {type(text).__name__}")
    s = strip_leading_think(
        text,
        strict=True,
        unclosed_msg="expander reply has an unclosed <think> block",
        mid_msg="expander reply has an unclosed or mid-caption <think> tag",
        error_cls=ValueError,
    )

    notes: list[str] = []
    s, fence_notes = unwrap_reply_fence(s)
    notes += fence_notes

    ratio: str | None = None
    json_at = 0 if s.startswith("{") else -1
    if json_at < 0:
        m_json = _JSON_CAPTION_START_RE.search(s)
        json_at = m_json.start() if m_json is not None else -1
    if json_at >= 0:
        try:
            obj, json_end = json.JSONDecoder().raw_decode(s, json_at)
        except json.JSONDecodeError as exc:
            raise ValueError(f"expander reply has a JSON object that is not valid JSON: {exc}") from exc
        if not isinstance(obj, dict) or not isinstance(obj.get("expanded_caption"), str):
            raise ValueError("JSON expander reply must be an object with a string 'expanded_caption'")
        prompt = obj["expanded_caption"].strip()
        raw_ratio = obj.get("aspect_ratio") if "aspect_ratio" in obj else obj.get("target_aspect_ratio")
        if raw_ratio is not None:
            if not isinstance(raw_ratio, str):
                raise ValueError(f"JSON aspect_ratio must be a string, got {type(raw_ratio).__name__}")
            ratio = _normalize_aspect_ratio(raw_ratio)
        before, after = s[:json_at].strip(), s[json_end:].strip()
        if before:
            notes.append(f"removed text before the JSON: {clip_reply_note(before)!r}")
        if after:
            notes.append(f"removed text after the JSON: {clip_reply_note(after)!r}")
    else:
        s, signoff_notes = split_reply_signoff(s)
        s, intro_notes = split_reply_intro(s)
        notes += intro_notes + signoff_notes
        ratio_lines = list(_RATIO_LINE_RE.finditer(s))
        if ratio_lines:
            m = ratio_lines[-1]
            ratio = _normalize_aspect_ratio(m.group(1))
            prompt = s[: m.start()].strip()
            after = s[m.end():].strip()
            if after:
                notes.append(f"removed text after the aspect_ratio line: {clip_reply_note(after)!r}")
        else:
            prompt = s

    if not prompt:
        raise ValueError("expander reply has an empty caption")
    return prompt, ratio, notes


class MiniMaxH3ImageSize(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        low, high = H3_IMAGE_MEGAPIXELS_RANGE
        return io.Schema(
            node_id="MiniMaxH3ImageSize",
            display_name="MiniMax H3 Image Size",
            category="model/conditioning/minimax",
            description=(
                "Generation canvas and delivered size for MiniMax-H3-Image, from a shape and "
                "megapixels. The DiT generates at generate_megapixels (MiniMax-H3-Image is best near 16) "
                "and you get back megapixels: wire width and height into the conditioning "
                "node, and target_width / target_height into MiniMax H3 Image Downscale, which shrinks the "
                "decode with Lanczos. The canvas is never below megapixels."
            ),
            inputs=[
                io.Float.Input(
                    "megapixels", default=H3_IMAGE_DELIVER_MEGAPIXELS, min=0.25, max=24.0, step=0.25,
                    tooltip=(
                        "Size of the picture you get back, in megapixels (1024x1024 units). The picture is "
                        "generated at generate_megapixels and shrunk to this with Lanczos; set it as high as "
                        "generate_megapixels to keep the full size.")),
                io.Combo.Input(
                    "shape", options=[*H3_IMAGE_ASPECTS, H3_IMAGE_ASPECT_OF_PICTURE], default="1:1",
                    tooltip=(
                        "Width to height. Choose a ratio, or 'same as the picture' to keep the shape of "
                        "the picture wired in below, which is what an edit of that picture usually wants.")),
                io.Image.Input(
                    "picture", optional=True,
                    tooltip=(
                        "Only its shape is read, and only when shape is 'same as the picture'. "
                        "The picture is not changed.")),
                io.String.Input(
                    "shape_from_expander", optional=True, force_input=True,
                    tooltip=(
                        "Optional shape ('4:3', '5:3', 'same as the picture', ...) from "
                        "MiniMax H3 Image Prompt Expander. Overrides 'shape' when non-empty; "
                        "falls back to 'shape' when empty or unwired.")),
                io.Boolean.Input(
                    "enforce_4mp_floor", default=True, optional=True,
                    tooltip=(
                        "Match SGLang and vLLM-Omni: when megapixels < 4.0, keep the DiT generation "
                        "canvas (width, height) at >= 4.0 MP so fine detail holds together, and emit "
                        "the requested dimensions on (target_width, target_height) for Lanczos downscale.")),
                io.Float.Input(
                    "generate_megapixels", default=H3_IMAGE_MEGAPIXELS, min=0.25, max=24.0, step=0.25,
                    optional=True,
                    tooltip=(
                        f"Size the model generates at, in megapixels. MiniMax-H3-Image works from {low:g} to "
                        f"{high:g} and is best near {H3_IMAGE_MEGAPIXELS:g}. "
                        "Generating big and shrinking to megapixels keeps detail and fewer mistakes in small "
                        "text. Never below megapixels.")),
            ],
            outputs=[
                io.Int.Output(display_name="width"),
                io.Int.Output(display_name="height"),
                io.Int.Output(display_name="target_width"),
                io.Int.Output(display_name="target_height"),
            ],
        )

    @classmethod
    def execute(
        cls,
        megapixels,
        shape,
        picture=None,
        shape_from_expander=None,
        enforce_4mp_floor=True,
        generate_megapixels=H3_IMAGE_MEGAPIXELS,
    ) -> io.NodeOutput:
        picture_size = None if picture is None else (int(picture.shape[2]), int(picture.shape[1]))
        chosen_shape = (
            _normalize_aspect_ratio(shape_from_expander)
            if isinstance(shape_from_expander, str) and shape_from_expander.strip()
            else shape
        )
        width, height, target_width, target_height = resolve_canvas_and_target_size(
            megapixels,
            chosen_shape,
            picture_size,
            enforce_4mp_floor=bool(enforce_4mp_floor),
            generate_megapixels=generate_megapixels,
        )
        return io.NodeOutput(width, height, target_width, target_height)


MAX_H3_IMAGE_REFS = 16
_SYSTEM_PROMPTS_DIR = _HERE / "docs" / "system_prompts" / "h3_image"

EXPANDER_PROMPT_FILES: dict[str, str] = {
    "t2i + aspect_ratio": "t2i_aspect_ratio_system_prompt.md",
    "t2i": "t2i_system_prompt.md",
    "t2i_design + aspect_ratio": "t2i_design_aspect_ratio_system_prompt.md",
    "t2i_design": "t2i_design_system_prompt.md",
    "edit + aspect_ratio": "edit_aspect_ratio_system_prompt.md",
    "edit": "edit_system_prompt.md",
}
EXPANDER_MODES: tuple[str, ...] = (
    "auto",
    "heylook preset",
    "heylook preset + aspect_ratio",
    *EXPANDER_PROMPT_FILES.keys(),
    "custom",
)

ASPECT_RATIO_FOOTER_T2I = (
    "Output contract:\n"
    "Output ONLY the single continuous English caption paragraph (with no internal line breaks), "
    "followed by one blank line and the exact final line `aspect_ratio: <ALLOWED_RATIO>` chosen from "
    "`1:1`, `5:4`, `4:3`, `3:2`, `16:9`, `21:9`, `4:5`, `3:4`, `2:3`, or `9:16`:\n\n"
    "<single continuous English paragraph>\n\n"
    "aspect_ratio: 4:3\n\n"
    "Do not output JSON, markdown fences, headings, or any other text before or after those lines."
)
ASPECT_RATIO_FOOTER_EDIT = (
    "Output contract:\n"
    "Output ONLY the single continuous English edit paragraph (with no internal line breaks), "
    "followed by one blank line and the exact final line `aspect_ratio: <same as the picture | W:H>` "
    "(use `same as the picture` whenever the edit keeps the base picture's canvas shape, or a reduced "
    "integer `W:H` such as `16:9`, `4:3`, `1:1`, or `9:16` when the edit crops or changes the canvas shape):\n\n"
    "<single continuous English paragraph>\n\n"
    "aspect_ratio: same as the picture\n\n"
    "Do not output JSON, markdown fences, headings, or any other text before or after those lines."
)


_IMAGE_SAMPLER_WIDGET_DEFAULTS: dict[str, int | float] = {
    "temperature": 0.7,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "max_tokens": 4096,
    "repetition_penalty": 1.0,
    "presence_penalty": 0.0,
}


def _read_local_prompt(name: str) -> str:
    return (_SYSTEM_PROMPTS_DIR / EXPANDER_PROMPT_FILES[name]).read_text(encoding="utf-8").strip()


def _all_known_local_prompts() -> frozenset[str]:
    out: set[str] = set()
    for name in EXPANDER_PROMPT_FILES:
        try:
            txt = _read_local_prompt(name).replace("\r\n", "\n").replace("\r", "\n").strip()
            if txt:
                out.add(txt)
        except OSError:
            continue
    return frozenset(out)


def append_aspect_ratio_footer(
    system_prompt: str,
    *,
    has_images: bool,
    resolved_tags: Sequence[str] | None = None,
) -> str:
    """Append the `aspect_ratio:` output contract unless `resolved_tags` (or untagged text) already has it."""
    base_text = (system_prompt or "").strip()
    tags = [str(t).strip().lower() for t in (resolved_tags or ()) if str(t).strip()]
    if tags:
        if "aspect-ratio" in tags:
            return base_text
    elif "aspect_ratio:" in base_text.lower():
        return base_text
    footer = ASPECT_RATIO_FOOTER_EDIT if has_images else ASPECT_RATIO_FOOTER_T2I
    return f"{base_text}\n\n{footer}" if base_text else footer


def resolve_expander_system_prompt(
    mode: str,
    *,
    has_images: bool,
    custom_system_prompt: str = "",
    has_preset: bool = False,
) -> tuple[str, str]:
    """Return `(resolved_mode, system_prompt_text)` for `MiniMaxH3ImagePromptExpander`.

    Whenever `custom_system_prompt` is non-empty (either populated by the UI from a local mode or
    `heylook` preset, or edited directly by the user), that exact text wins as the system prompt.
    """
    if mode not in EXPANDER_MODES:
        raise ValueError(f"unknown expander mode {mode!r}; expected one of {list(EXPANDER_MODES)}")
    effective = ("edit + aspect_ratio" if has_images else "t2i + aspect_ratio") if mode == "auto" else mode
    if effective.startswith("edit") and not has_images:
        raise ValueError(
            f"mode {effective!r} requires at least one reference picture wired into 'images' "
            "(or choose 'auto', 'heylook preset*', or a 't2i*' mode for text-to-image)"
        )
    if effective.startswith("t2i") and has_images:
        raise ValueError(
            f"mode {effective!r} is text-to-image only, but reference pictures are wired into 'images'; "
            "choose 'auto', 'heylook preset*', 'edit + aspect_ratio', 'edit', or 'custom'"
        )

    override_text = (custom_system_prompt or "").strip()
    if override_text:
        if mode == "auto":
            if has_images and override_text == _read_local_prompt("t2i + aspect_ratio"):
                return effective, _read_local_prompt("edit + aspect_ratio")
            if not has_images and override_text == _read_local_prompt("edit + aspect_ratio"):
                return effective, _read_local_prompt("t2i + aspect_ratio")
        return effective, override_text

    if effective in ("heylook preset", "heylook preset + aspect_ratio"):
        return effective, ""
    if effective == "custom":
        if not has_preset:
            raise ValueError(
                "mode is 'custom', but custom_system_prompt is empty (and no heylook preset is set)"
            )
        return effective, ""
    return effective, _read_local_prompt(effective)


def lens_apply_request(image_label_template: str | None) -> str:
    """The request sent in place of a typed idea when a lens is applied to attached pictures.

    It names the pictures by `<Picture N>` only when they are sent with that label: with
    `image_label_template=None` they are unlabelled and the tag would point at nothing.
    """
    if image_label_template:
        return "Apply this concept cleanly to the attached <Picture N> reference image(s)."
    return "Apply this concept cleanly to the attached reference image(s)."


def expand_image_prompt(
    *,
    prompt: str = "",
    enabled: bool = True,
    base_url: str = "",
    mode: str = "auto",
    model: str = "",
    thinking: str = "model default",
    seed: int = 0,
    preset: str = "",
    custom_system_prompt: str = "",
    raw_images: Sequence[Any] | None = None,
    raw_image_bytes: Sequence[bytes] | None = None,
    prepared_images: list[tuple[str, str]] | None = None,
    sampler_mode: str = "heylook / preset default",
    temperature: float = 0.7,
    top_p: float = 0.95,
    top_k: int = 20,
    min_p: float = 0.0,
    max_tokens: int = 4096,
    repetition_penalty: float = 1.0,
    presence_penalty: float = 0.0,
    reasoning_effort: str = "",
    thinking_budget: int | str | None = None,
    thinking_loop_guard: str = "model default",
    fallback_models: tuple[str, ...] = (),
    on_event: Callable[[dict[str, Any]], None] | None = None,
    repair: bool = False,
    client: httpx.Client | None = None,
    interrupt_check: Callable[[], None] | None = None,
    cancel_token: HeylookCancelToken | None = None,
    prefer_preset_system: bool = True,
    custom_sampler_overrides: dict[str, Any] | None = None,
    fallback_system_prompt: str = "",
    resolved_mode_override: str = "",
    allow_plain_fallback: bool = False,
    concept: str = "none",
    addon_template: str = "",
    image_label_template: str | None = "<Picture {idx}>:",
    image_kinds: Sequence[str] | None = None,
    sent_briefs: Mapping[str, Any] | None = None,
    image_detail: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Expand a short T2I or 1..16-image edit request via local/LAN `heylook` and `parse_expander_reply`.

    `addon_template` names an `@extend` preset laid over whichever system prompt wins below.
    `image_detail` is one of `heylook_client.IMAGE_DETAILS` per picture.
    """
    if not enabled:
        raw = (prompt or "").strip()
        if not raw:
            return {
                "prompt": "",
                "shape": "",
                "thinking": "",
                "report": "expander disabled (empty prompt)",
                "resolved_mode": "",
                "model": "",
                "provenance": None,
            }
        inline_think = _extract_inline_thinking(raw)
        clean_prompt, ratio = parse_expander_reply(raw)
        return {
            "prompt": clean_prompt,
            "shape": ratio or "",
            "thinking": inline_think,
            "report": "expander disabled (passthrough)",
            "resolved_mode": "passthrough",
            "model": "",
            "provenance": None,
        }

    user_text = (prompt or "").strip()
    concept_name = (concept or "none").strip() or "none"
    concept_brief = None if concept_name.lower() == "none" else load_concept_brief(concept_name)
    if not user_text and concept_brief is None:
        raise ValueError("MiniMaxH3ImagePromptExpander: enter a 'prompt' or choose a 'concept'")

    img_tensors: list[Any] = []
    raw_blobs: list[bytes] = []
    n_input_images = 0
    if prepared_images is not None:
        if len(prepared_images) > MAX_H3_IMAGE_REFS:
            raise ValueError(
                f"MiniMaxH3ImagePromptExpander takes at most {MAX_H3_IMAGE_REFS} images, got {len(prepared_images)}"
            )
        n_input_images = len(prepared_images)
    elif raw_image_bytes is not None:
        raw_blobs = [bytes(b) for b in raw_image_bytes if b]
        if len(raw_blobs) > MAX_H3_IMAGE_REFS:
            raise ValueError(
                f"MiniMaxH3ImagePromptExpander takes at most {MAX_H3_IMAGE_REFS} images, got {len(raw_blobs)}"
            )
        n_input_images = len(raw_blobs)
    else:
        img_tensors = [img for img in (raw_images or ()) if img is not None]
        if len(img_tensors) > MAX_H3_IMAGE_REFS:
            raise ValueError(
                f"MiniMaxH3ImagePromptExpander takes at most {MAX_H3_IMAGE_REFS} images, got {len(img_tensors)}"
            )
        n_input_images = len(img_tensors)

    preset_name = (preset or "").strip()
    has_images = n_input_images > 0
    is_edit_mode = has_images and not str(resolved_mode_override or "").strip().lower().startswith(
        ("t2i", "pika_t2i")
    )
    if concept_brief is not None:
        # Pictures sent without a `<Picture N>:` label (`image_label_template=None`, the Pika guide
        # edit or T2I visual-context) go to a system prompt that forbids the tag, so the lens names them in plain words.
        reference_label = "<Picture N>" if image_label_template else "reference image"
        concept_block = format_concept_brief_block(
            concept_brief, mode="image", reference_label=reference_label
        )
        if user_text:
            eff_user_text = f"{concept_block}\n\nUser image request:\n{user_text}"
        elif is_edit_mode:
            eff_user_text = f"{concept_block}\n\nUser image request:\n{lens_apply_request(image_label_template)}"
        elif has_images:
            eff_user_text = (
                f"{concept_block}\n\nUser image request:\n"
                "Draw visual inspiration from the attached reference image(s) and create a vivid standalone "
                "single-frame visual scene embodying this concept (describe everything in plain visual prose "
                "without referencing 'the image' or using <Picture N> tags)."
            )
        else:
            eff_user_text = (
                f"{concept_block}\n\nUser image request:\n"
                "Create a vivid single-frame visual scene embodying this concept."
            )
    else:
        eff_user_text = user_text
    uses_server_preset = mode in ("heylook preset", "heylook preset + aspect_ratio")
    custom_clean = (custom_system_prompt or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    custom_extend_dir = parse_extend_directive(custom_clean)[0] if custom_clean else None
    is_untouched_local_autofill = bool(
        custom_clean
        and mode != "custom"
        and custom_clean in _all_known_local_prompts()
    )
    effective_custom_clean = "" if is_untouched_local_autofill else custom_clean
    parsed_budget = parse_thinking_budget_input(thinking_budget)
    eff_loop_guard = parse_thinking_loop_guard_input(thinking_loop_guard)
    fallback_clean = (fallback_system_prompt or "").strip()
    if fallback_clean and not custom_clean and not uses_server_preset:
        resolved_mode = (resolved_mode_override or mode or "auto").strip()
        sys_prompt = fallback_clean
    else:
        resolved_mode, sys_prompt = resolve_expander_system_prompt(
            mode,
            has_images=has_images,
            custom_system_prompt="" if is_untouched_local_autofill else custom_system_prompt,
            has_preset=bool(preset_name) or uses_server_preset,
        )
    base = resolve_heylook_base_url(base_url)
    need_caps = frozenset({"chat", "vision"} if has_images else {"chat"})
    int_cb = interrupt_check if interrupt_check is not None else _comfy_interrupt_check
    eff_fallbacks = tuple(dict.fromkeys([DEFAULT_HEYLOOK_MODEL, *fallback_models]))

    def _strip_plain_fallback_text(raw_text: str) -> str:
        return strip_simple_fence(strip_leading_think(raw_text or "", strict=False))

    # What tidying removed from the reply that was used, one note per change (`tidy_expander_reply`).
    # Each validation replaces it, so after a repair it describes the repaired reply.
    tidy_notes: list[str] = []

    def _validate_image_reply(raw_text: str, *, allow_plain: bool) -> tuple[str, str | None]:
        tidy_notes.clear()
        if allow_plain:
            try:
                prompt_out, ratio_out, notes = tidy_expander_reply(raw_text)
            except ValueError as exc:
                clean_plain = _strip_plain_fallback_text(raw_text)
                if not clean_plain:
                    raise ValueError(f"heylook returned no usable prompt ({exc})") from exc
                tidy_notes.append(f"the reply did not parse ({clip_reply_note(str(exc))}); used it whole as plain text")
                return clean_plain, ""
            tidy_notes.extend(notes)
            return prompt_out, ratio_out
        prompt_out, ratio_out, notes = tidy_expander_reply(raw_text)
        tidy_notes.extend(notes)
        return prompt_out, ratio_out

    def _run_with_client(http_client: httpx.Client):
        model_row = discover_heylook_model(
            http_client,
            base,
            model,
            need=need_caps,
            fallback_models=eff_fallbacks,
        )
        resolved_row_id = str(model_row.get("id") or "")
        model_fallback_warning = ""
        if model and model in fallback_models and resolved_row_id and resolved_row_id != model:
            model_fallback_warning = (
                f"Saved model '{model}' is unavailable on Heylook — fell back to Auto ({resolved_row_id})."
            )
        image_max_tokens = resolve_image_max_tokens(http_client, base, model_row, image_detail)
        img_meta: list[dict[str, Any]] = []
        if prepared_images is not None:
            prepared = list(prepared_images)
        elif raw_blobs:
            prepared, img_meta = prepare_heylook_images_with_meta(
                raw_blobs,
                base_url=base,
                model_row=model_row,
                client=http_client,
                image_max_tokens=image_max_tokens,
            )
        elif img_tensors:
            tensor_blobs = [
                _tensor_to_heylook_bytes(t, index=i)
                for i, t in enumerate(img_tensors, start=1)
            ]
            prepared, img_meta = prepare_heylook_images_with_meta(
                tensor_blobs,
                base_url=base,
                model_row=model_row,
                client=http_client,
                image_max_tokens=image_max_tokens,
            )
        else:
            prepared = []

        auto_slug = ""
        if not preset_name and not (uses_server_preset and not sys_prompt) and not effective_custom_clean:
            lookup_key = (resolved_mode_override or resolved_mode or "").strip()
            auto_slug = CANONICAL_PRESET_SLUGS.get(lookup_key, "")
        inherited_name = ""
        resolved_stack = None
        can_try_resolve_stack = (
            not effective_custom_clean
            and (preset_name or uses_server_preset or auto_slug or (addon_template or "").strip())
        ) or (
            bool(preset_name)
            and custom_extend_dir is None
            and mode != "custom"
        )
        if can_try_resolve_stack:
            resolved_stack = resolve_heylook_preset_stack_for_request(
                http_client,
                base,
                model_row,
                preset=preset_name,
                canonical_slug="" if (preset_name or uses_server_preset) else auto_slug,
                addon_template=addon_template,
                local_system_prompt=sys_prompt,
                refuse_first_user_media=has_images,
            )
            if resolved_stack is not None and resolved_stack[4] is not None and not (sys_prompt or "").strip():
                # An addon-only preset selected without a base prompt overlays the auto base.
                _, auto_local_base = resolve_expander_system_prompt(
                    "auto",
                    has_images=is_edit_mode,
                    custom_system_prompt="",
                    has_preset=False,
                )
                resolved_stack = resolve_heylook_preset_stack_for_request(
                    http_client,
                    base,
                    model_row,
                    preset=preset_name,
                    canonical_slug="" if (preset_name or uses_server_preset) else auto_slug,
                    addon_template=addon_template,
                    local_system_prompt=auto_local_base,
                    refuse_first_user_media=has_images,
                )

        if resolved_stack is not None:
            active_preset_fields, resolved_base_name, resolved_sys, sys_source, _ext_mode = resolved_stack
            eff_preset_name = preset_name or resolved_base_name
            eff_resolved_mode = resolved_mode
            preset_tags = active_preset_fields.get("_resolved_tags") or ()
            norm_resolved_sys = (resolved_sys or "").replace("\r\n", "\n").replace("\r", "\n").strip()
            norm_resolved_ar = (
                append_aspect_ratio_footer(
                    norm_resolved_sys,
                    has_images=is_edit_mode,
                    resolved_tags=preset_tags,
                )
                .replace("\r\n", "\n")
                .replace("\r", "\n")
                .strip()
                if norm_resolved_sys
                else ""
            )
            is_untouched_preset_autofill = bool(
                effective_custom_clean
                and effective_custom_clean in (norm_resolved_sys, norm_resolved_ar)
            )
            if effective_custom_clean and not is_untouched_preset_autofill:
                eff_sys_prompt = effective_custom_clean
                sys_source = "custom"
                preset_won = False
                active_preset_fields = {k: v for k, v in active_preset_fields.items() if k != "system"}
            else:
                if uses_server_preset and not resolved_sys:
                    raise ValueError(
                        f"mode is {mode!r}, but the resolved heylook preset has an empty system_prompt"
                    )
                eff_sys_prompt = resolved_sys
                preset_won = bool(sys_source.startswith("preset:") and (preset_name or uses_server_preset))
                if resolved_mode == "heylook preset + aspect_ratio" and eff_sys_prompt:
                    eff_sys_prompt = append_aspect_ratio_footer(
                        eff_sys_prompt, has_images=is_edit_mode, resolved_tags=preset_tags
                    )
                elif prefer_preset_system and sys_source.startswith("preset:"):
                    if preset_name:
                        preset_won = True
                        if mode == "auto":
                            eff_resolved_mode = f"preset:{preset_name}"
                    elif "aspect_ratio" in resolved_mode and eff_sys_prompt:
                        eff_sys_prompt = append_aspect_ratio_footer(
                            eff_sys_prompt, has_images=is_edit_mode, resolved_tags=preset_tags
                        )
            int_cb()
            if cancel_token is not None:
                cancel_token.check()
        else:
            if preset_name or (uses_server_preset and not sys_prompt):
                preset_fields = expand_heylook_preset(http_client, base, preset_name, model_row)
            elif auto_slug:
                preset_fields, inherited_name = try_inherit_heylook_preset(
                    http_client, base, auto_slug, model_row
                )
            else:
                preset_fields = None
            eff_preset_name = preset_name or inherited_name
            int_cb()
            if cancel_token is not None:
                cancel_token.check()
            eff_sys_prompt = sys_prompt
            eff_resolved_mode = resolved_mode
            sys_source = "custom" if effective_custom_clean else "local"
            preset_won = False
            active_preset_fields = preset_fields
            preset_tags = (preset_fields or {}).get("_resolved_tags") or ()
            preset_sys = str((preset_fields or {}).get("system") or "").strip()
            preset_mode = str((preset_fields or {}).get("_prompt_mode") or "").strip().lower()
            extend_mode = (
                preset_mode
                if preset_mode in ("prepend", "append")
                else (parse_extend_directive(preset_sys)[0] if preset_sys else None)
            )
            custom_extend_mode = custom_extend_dir
            if custom_clean and custom_extend_mode is not None:
                local_mode = (
                    mode
                    if mode in ("t2i", "edit", "t2i + aspect_ratio", "edit + aspect_ratio")
                    else "auto"
                )
                _, local_base = resolve_expander_system_prompt(
                    local_mode,
                    has_images=is_edit_mode,
                    custom_system_prompt="",
                    has_preset=False,
                )
                if not local_base:
                    local_base = fallback_clean
                eff_sys_prompt, sys_source, _ = compose_preset_system_prompt(
                    local_base,
                    custom_clean,
                    preset_name=eff_preset_name or "custom",
                )
                if resolved_mode == "heylook preset + aspect_ratio":
                    eff_sys_prompt = append_aspect_ratio_footer(
                        eff_sys_prompt, has_images=is_edit_mode, resolved_tags=preset_tags
                    )
                if preset_fields:
                    active_preset_fields = {k: v for k, v in preset_fields.items() if k != "system"}
            elif not effective_custom_clean and preset_fields and preset_sys and extend_mode is not None:
                local_base = eff_sys_prompt
                if not local_base:
                    _, local_base = resolve_expander_system_prompt(
                        "auto",
                        has_images=is_edit_mode,
                        custom_system_prompt="",
                        has_preset=False,
                    )
                eff_sys_prompt, sys_source, _ = compose_preset_system_prompt(
                    local_base,
                    preset_sys,
                    preset_name=eff_preset_name,
                    prompt_mode=preset_mode,
                )
                if resolved_mode == "heylook preset + aspect_ratio":
                    eff_sys_prompt = append_aspect_ratio_footer(
                        eff_sys_prompt, has_images=is_edit_mode, resolved_tags=preset_tags
                    )
                active_preset_fields = {k: v for k, v in preset_fields.items() if k != "system"}
            elif not eff_sys_prompt and preset_fields:
                if uses_server_preset and not preset_sys:
                    raise ValueError(
                        f"mode is {mode!r}, but the resolved heylook preset has an empty system_prompt"
                    )
                if resolved_mode == "heylook preset + aspect_ratio" and preset_sys:
                    eff_sys_prompt = append_aspect_ratio_footer(
                        preset_sys, has_images=is_edit_mode, resolved_tags=preset_tags
                    )
                else:
                    eff_sys_prompt = preset_sys
                if preset_sys:
                    sys_source = f"preset:{eff_preset_name}" if eff_preset_name else "preset"
                    preset_won = True
            elif prefer_preset_system and not effective_custom_clean and preset_fields:
                if preset_sys:
                    eff_sys_prompt = ""
                    sys_source = f"preset:{eff_preset_name}" if eff_preset_name else "preset"
                    if preset_name:
                        preset_won = True
                        if mode == "auto":
                            eff_resolved_mode = f"preset:{preset_name}"
                    elif "aspect_ratio" in resolved_mode:
                        eff_with_ar = append_aspect_ratio_footer(
                            preset_sys, has_images=is_edit_mode, resolved_tags=preset_tags
                        )
                        if eff_with_ar != preset_sys:
                            active_preset_fields = {**preset_fields, "system": eff_with_ar}

            if (addon_template or "").strip():
                eff_sys_prompt, sys_source = apply_addon_template(
                    http_client,
                    base,
                    addon_template,
                    model_row,
                    eff_sys_prompt or str((active_preset_fields or {}).get("system") or ""),
                    sys_source,
                )

        if custom_sampler_overrides is not None:
            sampler_overrides: dict[str, Any] | None = dict(custom_sampler_overrides)
        elif sampler_mode == "custom":
            sampler_overrides = (
                _filter_custom_sampler_widgets(
                    {
                        "temperature": float(temperature),
                        "top_p": float(top_p),
                        "top_k": int(top_k),
                        "min_p": float(min_p),
                        "max_tokens": int(max_tokens),
                        "repetition_penalty": float(repetition_penalty),
                        "presence_penalty": float(presence_penalty),
                    },
                    widget_defaults=_IMAGE_SAMPLER_WIDGET_DEFAULTS,
                    model_row=model_row,
                    preset_fields=active_preset_fields,
                )
                or None
            )
        else:
            sampler_overrides = None
        req_preset_fields = dict(active_preset_fields) if isinstance(active_preset_fields, Mapping) else None
        if eff_loop_guard is not None and not (sampler_overrides and "thinking_loop_guard" in sampler_overrides):
            req_preset_fields = {**(req_preset_fields or {}), "thinking_loop_guard": eff_loop_guard}
        req_effort = "" if thinking == "off" else (reasoning_effort or "").strip()
        eff_budget = parsed_budget if (parsed_budget is not None and thinking != "off") else None
        allow_plain = bool(allow_plain_fallback or preset_won)
        msg_kind = "producing a prompt" if allow_plain else "completing a valid caption"
        res, final_body, thinking_parts, prior_usages, repair_used, repair_reason, validated_pair = stream_heylook_with_repair(
            base_url=base,
            client=http_client,
            model_row=model_row,
            system_prompt=eff_sys_prompt,
            user_prompt=eff_user_text,
            prepared_images=prepared,
            thinking=thinking,
            request_seed=int(seed) & 0x7FFFFFFF,
            preset_fields=req_preset_fields,
            sampler_mode=sampler_mode,
            sampler_overrides=sampler_overrides,
            reasoning_effort_override=req_effort,
            default_reasoning_effort=req_effort,
            thinking_budget=eff_budget,
            image_label_template=image_label_template,
            image_max_tokens=image_max_tokens,
            interrupt_check=int_cb,
            cancel_token=cancel_token,
            on_event=on_event,
            validator=lambda raw_text: _validate_image_reply(raw_text, allow_plain=allow_plain),
            repair_prompt_builder=lambda exc, _r: (
                f"Your output failed validation: {exc}\n"
                "Fix ONLY this validation error and output ONLY the final still-image caption "
                "(plus `aspect_ratio:` on the last line if requested), with no Markdown headings, "
                "no unclosed thinking tags, and no extra commentary."
            ),
            repair_on_error=repair,
            max_tokens_msg=(
                f"heylook stopped at max_tokens before {msg_kind}. "
                "Raise max_tokens in your heylook model/preset config or set thinking='off'."
            ),
        )
        clean_prompt, ratio = validated_pair

        eff_sys_txt, _ = _extract_system_text(final_body.get("system"))
        eff_sys_for_hash = eff_sys_txt or eff_sys_prompt or ""
        prov_settings = settings_set_fields(
            sampler_overrides,
            thinking=thinking,
            reasoning_effort=req_effort,
            thinking_budget=eff_budget,
        )
        if eff_loop_guard is not None:
            prov_settings["thinking_loop_guard"] = True
        provenance = build_heylook_provenance(
            requested_model=model,
            res=res,
            model_row=model_row,
            preset=eff_preset_name,
            system_source=sys_source,
            system_prompt=eff_sys_for_hash,
            request_body=final_body,
            thinking=thinking,
            reasoning_effort=req_effort,
            repair_used=repair_used,
            extra_usage=prior_usages,
            template_fields=active_preset_fields,
            settings_fields=prov_settings,
            repair_reason=repair_reason,
            thinking_text="\n\n---\n\n".join(thinking_parts),
            image_meta=img_meta or None,
            image_kinds=image_kinds,
            sent_briefs=sent_briefs,
        )
        return (
            res,
            model_row,
            eff_resolved_mode,
            sys_source,
            clean_prompt,
            ratio,
            "\n\n---\n\n".join(thinking_parts),
            repair_used,
            provenance,
            model_fallback_warning,
        )

    try:
        if client is not None:
            res, model_row, eff_resolved_mode, sys_source, clean_prompt, ratio, think_trace, repair_used, provenance, model_fallback_warning = _run_with_client(client)
        else:
            with make_heylook_client(base, allow_key=_resolve_allow_key(base)) as own_client:
                attached_own = cancel_token.attach_client(own_client) if cancel_token is not None else False
                try:
                    res, model_row, eff_resolved_mode, sys_source, clean_prompt, ratio, think_trace, repair_used, provenance, model_fallback_warning = _run_with_client(own_client)
                finally:
                    if cancel_token is not None and attached_own:
                        cancel_token.detach_client(own_client)
    except BaseException:
        if cancel_token is not None and cancel_token.is_cancelled:
            cancel_token.check()
        raise

    report_str = format_heylook_report(
        res,
        resolved_mode=eff_resolved_mode,
        shape=ratio,
        system_source=sys_source,
        concept=concept_brief.stem if concept_brief is not None else None,
    ) + (" [repaired]" if repair_used else "") + (f" [tidied: {'; '.join(tidy_notes)}]" if tidy_notes else "")
    out: dict[str, Any] = {
        "prompt": clean_prompt,
        "shape": ratio or "",
        "thinking": think_trace,
        "report": report_str,
        "resolved_mode": eff_resolved_mode,
        "model": res.model or model_row.get("id", ""),
        "provenance": provenance,
        "repair_used": repair_used,
    }
    if tidy_notes:
        out["tidy_notes"] = list(tidy_notes)
    if model_fallback_warning:
        out["model_fallback_warning"] = model_fallback_warning
    return out


class MiniMaxH3ImagePromptExpander(io.ComfyNode):
    """Expand a short T2I request or `1..16`-picture edit instruction via a local/LAN `heylookitsanllm` server."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3ImagePromptExpander",
            display_name="MiniMax H3 Image Prompt Expander (heylook)",
            category="model/conditioning/minimax",
            description=(
                "Expands a short request or 1..16-picture edit instruction into a finished "
                "MiniMax-H3-Image caption and canvas shape using a local or LAN heylookitsanllm "
                "server (/v1/messages). Resolves model ids at runtime from /v1/models and "
                "downscales wired reference pictures client-side before sending."
            ),
            inputs=[
                io.String.Input(
                    "prompt",
                    multiline=True,
                    dynamic_prompts=True,
                    default="",
                    tooltip=(
                        "Short scene request or edit instruction (referring to wired pictures in order, "
                        "or <Picture 1>..<Picture 16>). When 'enabled' is False, passed through offline "
                        "via parse_expander_reply without calling the server."
                    ),
                ),
                io.Boolean.Input(
                    "enabled",
                    default=True,
                    tooltip=(
                        "Call heylook to expand 'prompt'. Turn off to pass a finished caption "
                        "(or a pasted offline expander reply) straight through without network I/O."
                    ),
                ),
                io.String.Input(
                    "base_url",
                    default="",
                    tooltip=(
                        "Optional heylookitsanllm server URL override. Leave blank to read H3_HEYLOOK_URL "
                        "from your environment or gitignored h3.env, falling back to http://127.0.0.1:8000 "
                        "(or http://<lan-or-tailscale-ip>:<port> on another machine)."
                    ),
                ),
                io.Combo.Input(
                    "mode",
                    options=list(EXPANDER_MODES),
                    default="auto",
                    tooltip=(
                        "System prompt source: 'auto' picks repo 't2i + aspect_ratio' (no pictures) or "
                        "'edit + aspect_ratio' (with pictures); 'heylook preset' and "
                        "'heylook preset + aspect_ratio' pull the preset's system_prompt from "
                        "GET /v1/presets on the heylook server; the named t2i*/edit* modes use "
                        "docs/system_prompts/h3_image/*.md. Selecting a mode or preset in the UI "
                        "populates the editable system_prompt box below."
                    ),
                ),
                io.String.Input(
                    "model",
                    default="",
                    tooltip=(
                        "Optional model id from GET /v1/models. Leave blank to auto-select a served "
                        "'chat' model (and 'vision' when pictures are wired), preferring one already "
                        "resident in memory."
                    ),
                ),
                io.Combo.Input(
                    "thinking",
                    options=list(THINKING_MODES),
                    default="model default",
                    tooltip=(
                        "Thinking switch on models that advertise 'thinking' (or depth 'off' words). "
                        "Reasoning blocks are separated onto the 'thinking' output and never reach "
                        "MiniMax H3 Image Conditioning."
                    ),
                ),
                io.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=0xFFFFFFFFFFFFFFFF,
                    control_after_generate=True,
                    tooltip="Seed forwarded to heylook (and used by ComfyUI's cache/randomize control).",
                ),
                io.String.Input(
                    "preset",
                    default="",
                    tooltip=(
                        "Optional preset name or id from GET /v1/presets on the heylook server. "
                        "Selecting a preset in the UI populates system_prompt and sampler fields below "
                        "for manual adjustment."
                    ),
                ),
                io.String.Input(
                    "custom_system_prompt",
                    multiline=True,
                    default="",
                    tooltip=(
                        "Editable system prompt sent as top-level 'system' on POST /v1/messages when "
                        "non-empty (auto-populated in the UI when you pick a mode or heylook preset). "
                        "Leave blank to resolve dynamically from 'mode' / 'preset'."
                    ),
                ),
                io.Autogrow.Input(
                    "images",
                    optional=True,
                    template=io.Autogrow.TemplateNames(
                        io.Image.Input("image"),
                        names=[f"image_{i}" for i in range(1, MAX_H3_IMAGE_REFS + 1)],
                        min=0,
                    ),
                    tooltip=(
                        "Optional reference pictures for editing (<Picture 1>..<Picture 16>). "
                        "Downscaled client-side to <= 2048 px on the longest edge for the vision LLM; "
                        "wire the full-size LoadImage outputs into MiniMax H3 Image Conditioning as usual."
                    ),
                ),
                # Appended after 'images' to preserve existing positional widget/socket slots (docs/ops/comfy_notes.md).
                io.Combo.Input(
                    "sampler_mode",
                    options=list(SAMPLER_MODES),
                    default="heylook / preset default",
                    tooltip=(
                        "'heylook / preset default' omits sampler overrides so heylook's publisher/model "
                        "cascade (or 'preset') decides. 'custom' sends the editable sampler fields below "
                        "(auto-populated in the UI from the selected model/preset)."
                    ),
                ),
                io.Float.Input(
                    "temperature",
                    default=0.7,
                    min=0.0,
                    max=2.0,
                    step=0.05,
                    tooltip="Sampling temperature sent when sampler_mode is 'custom' (0.0 .. 2.0).",
                ),
                io.Float.Input(
                    "top_p",
                    default=0.95,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    tooltip="Nucleus sampling cutoff sent when sampler_mode is 'custom' (0.0 .. 1.0).",
                ),
                io.Int.Input(
                    "top_k",
                    default=20,
                    min=0,
                    max=1000,
                    step=1,
                    tooltip="Top-k cutoff sent when sampler_mode is 'custom' (0 = disabled in heylook).",
                ),
                io.Float.Input(
                    "min_p",
                    default=0.0,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    tooltip="Min-p cutoff sent when sampler_mode is 'custom' (0.0 .. 1.0).",
                ),
                io.Int.Input(
                    "max_tokens",
                    default=4096,
                    min=1,
                    max=131072,
                    step=64,
                    tooltip="Maximum output tokens (thinking + caption) sent when sampler_mode is 'custom'.",
                ),
                io.Float.Input(
                    "repetition_penalty",
                    default=1.0,
                    min=0.1,
                    max=2.0,
                    step=0.01,
                    tooltip="Repetition penalty sent when sampler_mode is 'custom' (1.0 = neutral).",
                ),
                io.Float.Input(
                    "presence_penalty",
                    default=0.0,
                    min=0.0,
                    max=2.0,
                    step=0.01,
                    tooltip="Presence penalty sent when sampler_mode is 'custom' (0.0 .. 2.0).",
                ),
                io.String.Input(
                    "reasoning_effort",
                    default="",
                    tooltip=(
                        "Optional model-specific reasoning depth word (from the model's engine.thinking.depth.values). "
                        "Sent whenever non-blank and thinking is not 'off' (independent of sampler_mode), "
                        "capability-gated and omitted on models without depth support. "
                        "Leave blank for model/preset default."
                    ),
                ),
                # Appended 2026-11-21: optional concept preset dropdown (positional widget compatibility).
                io.Combo.Input(
                    "concept",
                    options=list_concept_options(),
                    default="none",
                    optional=True,
                    tooltip=(
                        "Optional preset card (.toml under data/edit_concepts/, data/control_vectors/, "
                        "or prompt_bank/control_vectors/) woven into the still-image request. Leave 'none' "
                        "to expand purely from 'prompt'."
                    ),
                ),
                io.String.Input(
                    "thinking_budget",
                    default="",
                    optional=True,
                    tooltip=(
                        "Blank = model/preset default; 'uncapped' (or '0') = clear server token cap; "
                        "positive integer = token cap."
                    ),
                ),
                io.Combo.Input(
                    "thinking_loop_guard",
                    options=list(THINKING_LOOP_GUARD_OPTIONS),
                    default="model default",
                    optional=True,
                    tooltip="Loop guard for MLX thinking loops ('model default' inherits server/preset).",
                ),
            ],
            outputs=[
                io.String.Output(
                    display_name="prompt",
                    tooltip="Expanded caption ready for MiniMax H3 Image Conditioning.",
                ),
                io.String.Output(
                    display_name="shape",
                    tooltip="Recommended aspect ratio ('4:3', 'same as the picture', ...), or empty if none. Wire into MiniMax H3 Image Size's shape_from_expander.",
                ),
                io.String.Output(
                    display_name="thinking",
                    tooltip="Reasoning trace emitted by the model, if any.",
                ),
                io.String.Output(
                    display_name="report",
                    tooltip="Resolved model id, mode, shape, token counts, and throughput.",
                ),
            ],
        )

    @classmethod
    def fingerprint_inputs(
        cls,
        prompt: str = "",
        enabled: bool = True,
        base_url: str = "",
        mode: str = "auto",
        model: str = "",
        thinking: str = "model default",
        seed: int = 0,
        preset: str = "",
        custom_system_prompt: str = "",
        images: Any = None,
        sampler_mode: str = "heylook / preset default",
        temperature: float = 0.7,
        top_p: float = 0.95,
        top_k: int = 20,
        min_p: float = 0.0,
        max_tokens: int = 4096,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        reasoning_effort: str = "",
        concept: str = "none",
        thinking_budget: str = "",
        thinking_loop_guard: str = "model default",
        **kwargs: Any,
    ) -> str:
        custom_clean = (custom_system_prompt or "").replace("\r\n", "\n").replace("\r", "\n").strip()
        is_untouched_local = bool(custom_clean and mode != "custom" and custom_clean in _all_known_local_prompts())
        need_presets = bool(
            (preset or "").strip()
            or mode in ("heylook preset", "heylook preset + aspect_ratio")
            or not custom_clean
            or is_untouched_local
        )
        return compute_expander_fingerprint(
            node_id="MiniMaxH3ImagePromptExpander",
            enabled=bool(enabled),
            base_url=base_url,
            model=model,
            preset=preset,
            concept=concept,
            custom_system_prompt=custom_system_prompt,
            need_presets=need_presets,
            local_prompt_dirs=(_SYSTEM_PROMPTS_DIR,),
            settings={
                "mode": mode,
                "model": model,
                "thinking": thinking,
                "seed": seed,
                "preset": preset,
                "sampler_mode": sampler_mode,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "min_p": min_p,
                "max_tokens": max_tokens,
                "repetition_penalty": repetition_penalty,
                "presence_penalty": presence_penalty,
                "reasoning_effort": reasoning_effort,
                "concept": concept,
                "thinking_budget": thinking_budget,
                "thinking_loop_guard": thinking_loop_guard,
            },
        )

    @classmethod
    def execute(
        cls,
        prompt: str = "",
        enabled: bool = True,
        base_url: str = "",
        mode: str = "auto",
        model: str = "",
        thinking: str = "model default",
        seed: int = 0,
        preset: str = "",
        custom_system_prompt: str = "",
        images: io.Autogrow.Type = None,
        sampler_mode: str = "heylook / preset default",
        temperature: float = 0.7,
        top_p: float = 0.95,
        top_k: int = 20,
        min_p: float = 0.0,
        max_tokens: int = 4096,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        reasoning_effort: str = "",
        concept: str = "none",
        thinking_budget: str = "",
        thinking_loop_guard: str = "model default",
    ) -> io.NodeOutput:
        names = sorted(images or {}, key=lambda name: int(name.rsplit("_", 1)[-1]))
        raw_images = [images[name] for name in names if images[name] is not None]
        res = expand_image_prompt(
            prompt=prompt,
            enabled=enabled,
            base_url=base_url,
            mode=mode,
            model=model,
            thinking=thinking,
            seed=seed,
            preset=preset,
            custom_system_prompt=custom_system_prompt,
            raw_images=raw_images,
            sampler_mode=sampler_mode,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            max_tokens=max_tokens,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            reasoning_effort=reasoning_effort,
            concept=concept,
            thinking_budget=thinking_budget,
            thinking_loop_guard=thinking_loop_guard,
        )
        return io.NodeOutput(res["prompt"], res["shape"], res["thinking"], res["report"])


def build_expander_catalog(base_url: str = "") -> dict:
    """Return local system prompts plus best-effort live `heylook` models & presets for UI autofill."""
    local_prompts = {name: _read_local_prompt(name) for name in EXPANDER_PROMPT_FILES}
    heylook_info = probe_heylook_server_info(base_url, fallback_env=True)
    try:
        try:
            from . import heylook_presets as _hp
        except ImportError:
            import heylook_presets as _hp
        canonical_presets = _hp.build_canonical_presets_map(base_url, heylook_info)
    except Exception:
        canonical_presets = {}
    return {
        "local_prompts": local_prompts,
        "canonical_presets": canonical_presets,
        "concepts": list_concept_options(),
        "aspect_ratio_footers": {
            "t2i": ASPECT_RATIO_FOOTER_T2I,
            "edit": ASPECT_RATIO_FOOTER_EDIT,
        },
        "heylook": heylook_info,
    }


def register_expander_routes() -> None:
    """Register `GET /h3_image/expander_catalog` and shared `/h3_heylook/presets/*` routes on ComfyUI."""
    try:
        try:
            from . import heylook_presets as _hp
        except ImportError:
            import heylook_presets as _hp
        _hp.register_heylook_preset_routes()
    except Exception:
        pass
    try:
        import asyncio
        from aiohttp import web
        from server import PromptServer
    except Exception:
        return
    instance = getattr(PromptServer, "instance", None)
    if instance is None:
        return

    async def expander_catalog(request: web.Request) -> web.Response:
        base_url = request.query.get("base_url", "")
        payload = await asyncio.to_thread(build_expander_catalog, base_url)
        return web.json_response(payload)

    instance.routes.get("/h3_image/expander_catalog")(expander_catalog)


def delivered_size(
    decoded_w: int,
    decoded_h: int,
    target_width: int,
    target_height: int,
) -> tuple[int, int]:
    """Resolve the delivered `(width, height)` for a decoded image without cropping or upscaling.

    - If `(target_width, target_height)` matches `(decoded_w, decoded_h)` in aspect within the 32-px grid's
      half-step tolerance (`±16 px` on scaled axes: ``abs(dw * th - dh * tw) * 2 <= 32 * (tw + th)``),
      use `(target_width, target_height)`.
    - Otherwise, keep the decoded image's own shape at the target's pixel count on the 32-px grid via
      `h3_image_size` (so mismatched aspect decodes downscale without stretching).
    - In both branches, never enlarge either side: if `out_w > dw` or `out_h > dh`, return `(dw, dh)`.
    """
    dw, dh = int(decoded_w), int(decoded_h)
    tw, th = int(target_width), int(target_height)
    if min(dw, dh) < 1:
        raise ValueError(f"decoded_w and decoded_h must be >= 1; got ({dw}, {dh})")
    if min(tw, th) < 1:
        raise ValueError(f"target_width and target_height must be >= 1; got ({tw}, {th})")
    # Exact integer equivalent of ∃ scale > 0 with |dw - scale*tw| <= M/2 and |dh - scale*th| <= M/2.
    if abs(dw * th - dh * tw) * 2 <= H3_IMAGE_SIZE_MULTIPLE * (tw + th):
        out_w, out_h = tw, th
    else:
        out_w, out_h = h3_image_size((tw * th) / (1024 * 1024), dw, dh)
    if out_w > dw or out_h > dh:
        return dw, dh
    return out_w, out_h


def downscale_h3_image_output(images, target_width: int, target_height: int, enabled: bool = True):
    """Resize decoded `[B, H, W, C]` images in `[0, 1]` toward `(target_width, target_height)` via 8-bit PIL Lanczos.

    Resolves the output size with `delivered_size` so aspect ratios differing beyond `±16 px` keep the decoded
    shape at the target pixel count and neither side is ever enlarged. When `enabled` is False or the resolved
    output size equals `(W, H)`, returns `images` untouched (zero-copy passthrough). Otherwise quantizes to `uint8`
    (`(x * 255).clamp(0, 255).to(uint8)`), resizes with `Image.Resampling.LANCZOS`, and returns `uint8 / 255.0`.
    """
    import torch

    if not enabled or images is None:
        return images
    cur_h, cur_w = int(images.shape[1]), int(images.shape[2])
    out_w, out_h = delivered_size(cur_w, cur_h, target_width, target_height)
    if (cur_w, cur_h) == (out_w, out_h):
        return images
    channels = int(images.shape[3])
    if channels not in (3, 4):
        raise ValueError(f"expected [B, H, W, 3|4] image tensor, got {tuple(images.shape)}")
    mode = "RGBA" if channels == 4 else "RGB"
    out_frames = []
    for frame in images.detach().cpu():
        arr = (frame * 255.0).clamp(0.0, 255.0).to(torch.uint8).numpy()
        pil = Image.fromarray(arr, mode=mode).resize((out_w, out_h), Image.Resampling.LANCZOS)
        out_frames.append(torch.from_numpy(np.array(pil, copy=True)))
    return torch.stack(out_frames, dim=0).to(dtype=images.dtype, device=images.device).div_(255.0)


class MiniMaxH3ImageDownscale(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3ImageDownscale",
            display_name="MiniMax H3 Image Downscale",
            category="model/conditioning/minimax",
            description=(
                "Post-decode 8-bit PIL Lanczos downscale toward MiniMax H3 Image Size's target_width / "
                "target_height. Preserves the decoded image's aspect ratio (at the target pixel count) when "
                "shapes differ beyond ±16 px, and never enlarges either side "
                "(zero-copy passthrough when no shrink is needed or enabled is False)."
            ),
            inputs=[
                io.Image.Input("images"),
                io.Int.Input(
                    "target_width", default=2048, min=1, max=16384, step=1,
                    tooltip=(
                        "Target delivered width from MiniMax H3 Image Size; used directly when the decoded "
                        "aspect matches within ±16 px, else supplies target pixel budget. Never enlarges."
                    ),
                ),
                io.Int.Input(
                    "target_height", default=2048, min=1, max=16384, step=1,
                    tooltip=(
                        "Target delivered height from MiniMax H3 Image Size; used directly when the decoded "
                        "aspect matches within ±16 px, else supplies target pixel budget. Never enlarges."
                    ),
                ),
                io.Boolean.Input(
                    "enabled", default=True, optional=True,
                    tooltip="When False, passes decoded images through untouched without resizing.",
                ),
            ],
            outputs=[
                io.Image.Output(display_name="images"),
            ],
        )

    @classmethod
    def execute(cls, images, target_width=2048, target_height=2048, enabled=True) -> io.NodeOutput:
        return io.NodeOutput(downscale_h3_image_output(images, target_width, target_height, enabled=bool(enabled)))

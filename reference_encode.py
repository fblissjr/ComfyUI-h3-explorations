"""Encode an H3 reference list once, and write prompts on top of it.

`MiniMaxH3ReferenceConditioning` (`reference_conditioning.py`) presents the
references and the prompt to Qwen3-VL as one sequence and encodes it whole, so
a prompt edit pays for the references again. Nearly all of that is the encoder
reading the stills (`data/results/2026-10-03_prompt_edit_conditioning_cost.json`).

Core places every reference ahead of the prompt
(`comfy/text_encoders/minimax.py::MiniMaxH3Tokenizer`) and the language
model's attention is causal (`comfy/text_encoders/llama.py::Llama2_.forward`),
so what the encoder computes for the references cannot depend on the prompt.
The two nodes here split the work along that line:

  MiniMaxH3EncodeReferences   the references alone: the vision tower, the
                              language model over each reference's span, the
                              VAE rows. Its inputs do not include the prompt,
                              so ComfyUI's node cache keeps its output across
                              prompt edits.
  MiniMaxH3PromptOnReferences the prompt tokens alone, attending to the
                              references' kept keys and values.

## What is the same as the one-node path, and what is not

Measured on the shipped encoder with one 2048 still
(`bench/results/2026-10-03_encoder_prefix_reuse.json`): the references' rows
are the same bytes as the one-node path's at that shape; the prompt's rows
differ in the last bits (relative difference of a few millionths, where the
int8 encoder sits a few thousandths from bf16). The owner accepted that
difference on 2026-10-03. At other shapes the references' rows may also differ
in the last bits. Nothing here is the default: every shipped graph still wires
the one-node path.

## Nothing is kept between runs

Until 2026-10-10 each reference's span was kept in host memory under a
chained hash of what the language model was handed for it, and handed back
on a later run when the hash matched (and `keep_references` on the one-node
path reached that store without rewiring). The owner's rule of that day
removed it: nothing an earlier run made is reused by a key; a result is made
again, or handed in explicitly as a named file or a wired input
(`AGENTS.md`, "Operative rules"; `docs/decisions.md`). What is left is
the explicit form. `MiniMaxH3EncodeReferences` hands its result out on an
output and `MiniMaxH3PromptOnReferences` takes it on an input, so a prompt
edit that leaves the references' node untouched pays for the prompt alone,
through ComfyUI's own node cache and nothing of this pack's.

Within one encode a reference still continues on the references before it:
a span depends on everything ahead of it and on nothing after it. Nothing
kept stays on the card: a pass hands each layer its keys and values as the
loop reaches it and drops them after.

## The loop below is a copy of core's

`Llama2_.forward` cannot continue more than a few tokens from kept keys and
values: its causal mask is square over past plus new, and its list path
collects no keys when handed an empty list. `_lm_pass` is that loop with the
mask cut to the new tokens' rows. `bench/check_reference_encode.py` pins
`Attention.forward` / `TransformerBlock.forward` and verifies `_lm_pass`
against live `Llama2_.forward`, while `bench/comfy_capture_nodes/h3_bench_prefix_reuse`
holds it to core's output on the real encoder.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import contextlib
import logging
import time
from dataclasses import dataclass, field
from typing import Any

import node_helpers
import torch
from comfy_api.latest import io, ui
from comfy_extras.nodes_minimax_h3 import _av_latent, _empty_av_latent

from .codec_prune import (
    PruneRefEntry,
    attach_text_rows_to_refs,
    codec_pruning_schema_input,
    compute_prune_masks,
    parse_codec_pruning,
    submit_prune,
    vision_tokens_for_item,
)
from .h3_rules import normalize_prompt
from .reference_conditioning import (
    AUDIO_VAE_TOOLTIP,
    CLIP_TOOLTIP,
    HEIGHT_TOOLTIP,
    IMAGE_POLICIES,
    IMAGE_POLICY_TOOLTIP,
    LENGTH_TOOLTIP,
    PROMPT_TOOLTIP,
    REFERENCES_LIST_TOOLTIP,
    VIDEO_POLICIES,
    VIDEO_POLICY_TOOLTIP,
    VIDEO_VAE_TOOLTIP,
    WIDTH_TOOLTIP,
    H3References,
    RuntimeImageReference,
    _compile_reference_records,
    _fit_dit_keep_grid,
    _order_records,
    _reference_tuple,
)
from .reference_geometry import release_qwen_grid_bounds
from .reference_order import assign_labels

logger = logging.getLogger(__name__)

H3EncodedReferences = io.Custom("MINIMAX_H3_ENCODED_REFERENCES")

@dataclass
class Span:
    """One reference's stretch of the encoder's sequence."""

    length: int
    rows: torch.Tensor                      # [1, length, hidden], float32, host
    keys: list[torch.Tensor]                # per layer [1, kv heads, length, head dim], host
    values: list[torch.Tensor]
    images: list[dict]                      # vision blocks, indexed from this span's start
    nbytes: int = 0
    full_length: int | None = None          # unpruned span length when vlm_drop pruned vision rows
    row_keep: torch.Tensor | None = None    # [full_length] bool mask on host when vlm_drop was active

    def __post_init__(self):
        self.nbytes = (self.rows.numel() * self.rows.element_size()
                       + sum(t.numel() * t.element_size() for t in self.keys)
                       + sum(t.numel() * t.element_size() for t in self.values))


@dataclass
class EncodedReferences:
    """What `MiniMaxH3EncodeReferences` hands on. Holds its spans itself, so
    it stays whole if the store evicts them."""

    spans: list[Span]
    ref_blocks: list[dict]
    ref_items: list[dict]
    clip: Any                               # the CLIP that encoded them; the prompt node uses it
    patches: Any
    labels: list[str] | None = None
    report: list[str] = field(default_factory=list)
    picture_label: str | None = None        # None -> minimax_ref_items; "Picture %d: " -> H3-Image images=...
    canvas_latent_hw: tuple[int, int] | None = None   # H3-Image: the output's latent grid, for the release draw order
    vlm_keeps: list[tuple[torch.Tensor, int] | None] | None = None

    @property
    def length(self) -> int:
        return sum(s.length for s in self.spans)

    @property
    def full_length(self) -> int:
        return sum(s.full_length if s.full_length is not None else s.length for s in self.spans)

    def get_models(self):
        """For core's `PromptModelTracker`: the encoder is in use by a prompt
        that uses these references, also on a run where the encode node is
        served from cache and only the prompt node executes."""
        return [self.clip.patcher]

    def _comfy_cache_tensors(self):
        """For core's RAM-pressure cache, which sizes an entry by its tensors."""
        out = []
        for span in self.spans:
            out += [span.rows, *span.keys, *span.values]
        return out

    def images(self) -> list[dict]:
        """Every vision block, indexed from the start of the sequence, in the
        shape core's position and tag builders read."""
        out, start = [], 0
        for span in self.spans:
            out += [dict(e, index=e["index"] + start) for e in span.images]
            start += span.length
        return out

    def full_images(self) -> list[dict]:
        """Every vision block indexed by unpruned positions for MM-RoPE."""
        out, start = [], 0
        for span in self.spans:
            out += [dict(e, index=e["index"] + start) for e in span.images]
            start += span.full_length if span.full_length is not None else span.length
        return out

    def text_rows_with_prompt(self, prompt_len: int) -> torch.Tensor | None:
        """Full kept-row boolean mask `[full_ref_len + prompt_len]` when VLM pruning occurred."""
        if not any(s.row_keep is not None for s in self.spans):
            return None
        parts = [
            s.row_keep if s.row_keep is not None else torch.ones(s.length, dtype=torch.bool)
            for s in self.spans
        ]
        parts.append(torch.ones(int(prompt_len), dtype=torch.bool))
        return torch.cat(parts)



def _kept_layer(spans, i: int, device):
    """Layer `i`'s kept keys and values for a chain of spans, on the device."""
    if len(spans) == 1:
        return spans[0].keys[i].to(device), spans[0].values[i].to(device)
    return (torch.cat([s.keys[i].to(device) for s in spans], dim=2),
            torch.cat([s.values[i].to(device) for s in spans], dim=2))


def _parts(clip):
    """(text encoder model, its Qwen3-VL clip model, the language model), or a
    refusal when this is not core's H3 encoder."""
    te = clip.cond_stage_model
    sdclip = getattr(te, getattr(te, "clip", ""), None)
    lm = getattr(getattr(sdclip, "transformer", None), "model", None)
    if getattr(te, "clip_name", None) != "qwen3vl_32b" or lm is None or not hasattr(lm, "layers"):
        raise ValueError(
            "these nodes take the MiniMax H3 text encoder (Qwen3-VL); this CLIP is "
            f"{type(te).__name__}. Wire MiniMax H3 Encoder Loader's output.")
    return te, sdclip, lm


def unsupported(clip):
    """Why this CLIP cannot be split, or None. A clip-skip or scheduled hooks
    change what core's own encode does in ways the copied loop does not
    reproduce."""
    if clip.layer_idx is not None:
        return "a clip layer is selected on this encoder"
    if clip.patcher.forced_hooks is not None and clip.use_clip_schedule:
        return "this encoder carries scheduled hooks"
    return None


def span_groups(ref_items):
    """Which presentation items share a span, as lists of item indices.

    One span per item that carries vision tokens. An item that is only a label
    (an audio reference, a video's soundtrack) joins the item after it, since
    a language-model pass has a fixed cost and a few label tokens do not earn
    one; trailing label-only items form a last span. The rule reads the list
    and nothing else, so a chain is cut the same way whatever is in the store,
    and a chain's kept values do not depend on the order things were encoded."""
    groups, pending = [], []
    for i, item in enumerate(ref_items):
        pending.append(i)
        if item.get("type") != "audio":
            groups.append(pending)
            pending = []
    if pending:
        groups.append(pending)
    return groups


def _tokenize_refs(clip, ref_items, text: str = "", *, picture_label: str | None = None):
    if picture_label is not None:
        return clip.tokenize(
            text,
            images=[it["data"] for it in ref_items],
            picture_label=picture_label,
        )
    return clip.tokenize(text, minimax_ref_items=ref_items)


def span_entries(clip, ref_items, groups=None, *, picture_label: str | None = None):
    """The tokenizer's entries for the reference list, one list per span.

    Core appends each reference's label and vision blocks in order and numbers
    labels by what came before, so the entries for the first i references are
    a prefix of the entries for the first i + 1, and the cut points are the
    lengths."""
    name = clip.cond_stage_model.clip_name
    groups = span_groups(ref_items) if groups is None else groups
    cuts, entries = [0], []
    for group in groups:
        entries = _tokenize_refs(
            clip, ref_items[:group[-1] + 1], "", picture_label=picture_label
        )[name][0]
        cuts.append(len(entries))
    return [entries[a:b] for a, b in zip(cuts, cuts[1:])]


def _positions(images, start: int, count: int, device):
    """Core's position ids for `count` tokens from `start`, given every vision
    block up to there: `qwen2vl_mrope_position_ids` when there is one, a plain
    count when there is none (what `Llama2_.forward` builds itself)."""
    from comfy.text_encoders.qwen_vl import qwen2vl_mrope_position_ids
    if not images:
        return torch.arange(start, start + count, device=device).unsqueeze(0)
    return qwen2vl_mrope_position_ids(images, start + count, device)[:, start:]


def _causal_rows(seq: int, past_len: int, dtype, device):
    """The new tokens' rows of core's causal mask over past plus new: rows
    `past_len` onward of `Llama2_.forward`'s `triu_(1)` square, built without
    the square."""
    return torch.full((seq, past_len + seq), torch.finfo(dtype).min / 4,
                      dtype=dtype, device=device).triu_(past_len + 1)


def _lm_pass(lm, x, position_ids, visual=None, deepstack=None, past=None, past_len=0,
             keep=True):
    """`Llama2_.forward`'s layer loop for the conditioning path, continued on
    kept keys and values.

    `past(i)` returns layer i's kept (keys, values) on x's device, covering
    `past_len` tokens; None for a pass from the start. Two differences from
    core's loop, neither in the arithmetic: the causal mask holds only the new
    tokens' rows (core's is square over past plus new, which is why its own
    forward cannot continue more than a few tokens), and each layer's kept
    pair is fetched when the loop reaches it and dropped after.

    Returns (hidden states, per-layer (keys, values) of the NEW tokens on the
    host) with `keep`, else (hidden states, None)."""
    import comfy.model_management as mm
    import comfy.model_prefetch
    from comfy.ldm.modules.attention import optimized_attention_for_device

    # A layer writes its output into its input, so `x` is consumed. Both
    # callers hand over embeddings nothing else reads.
    seq = x.shape[1]
    freqs_cis = lm.compute_freqs_cis(position_ids, x.device)
    total = past_len + seq
    mask = _causal_rows(seq, past_len, x.dtype, x.device) if total > 1 else None
    attention = optimized_attention_for_device(x.device, mask=mask is not None, small_input=True)
    # Core passes `prefetch_dynamic_vbars` only when it is generating from a
    # cache; the conditioning pass runs without it, and so does this, so the
    # continued pass stays on the path that was measured against core.
    queue = comfy.model_prefetch.make_prefetch_queue(
        list(lm.layers), x.device, {"prefetch_dynamic_vbars": False})
    host = mm.intermediate_device()
    new = [] if keep else None
    for i, layer in enumerate(lm.layers):
        mm.throw_exception_if_processing_interrupted()

        def core():
            nonlocal x
            kept = [] if past is None else (*past(i), past_len)
            x, kv = layer(x=x, attention_mask=mask, freqs_cis=freqs_cis,
                          optimized_attention=attention, past_key_value=kept)
            if keep:
                # copy=True: when the encoder runs on the host, `.to` alone would
                # return a view that keeps the whole past-plus-new tensor alive.
                new.append((kv[0][:, :, past_len:].to(host, copy=True),
                            kv[1][:, :, past_len:].to(host, copy=True)))
        comfy.model_prefetch.prefetch_queue_pop(
            queue, x.device, layer, x.dtype, core=core, enable_graph=False, malloc_scope="block")
        if deepstack is not None and i < len(deepstack):
            x[visual] = x[visual] + deepstack[i].to(x)
    comfy.model_prefetch.prefetch_queue_pop(queue, x.device, None, malloc_scope="block")
    if lm.norm is not None:
        x = lm.norm(x)
    return x, new


class _Loaded:
    """The encoder on its device for a pass, as `comfy.sd.CLIP.encode_from_tokens`
    prepares it."""

    def __init__(self, clip, tokens):
        self.clip, self.tokens = clip, tokens

    def __enter__(self):
        import comfy.model_management as mm
        clip, te = self.clip, self.clip.cond_stage_model
        te.reset_clip_options()
        memory = 0
        if hasattr(te, "memory_estimation_function"):
            memory = te.memory_estimation_function(self.tokens, device=clip.patcher.load_device)
        mm.load_models_gpu([clip.patcher], memory_required=memory)
        device = clip.patcher.load_device
        te.set_clip_options({"execution_device": device})
        self.context = mm.cuda_device_context(device)
        self.context.__enter__()
        return device

    def __exit__(self, *exc):
        return self.context.__exit__(*exc)


def _encode_span(
    sdclip,
    lm,
    entries,
    start,
    images_before,
    before,
    device,
    *,
    full_start: int | None = None,
    span_vlm_keep: tuple[torch.Tensor, int] | None = None,
    span_kind: str = "image",
):
    """One reference's span, continued on the spans `before` it."""
    import comfy.model_management as mm
    embeds, _mask, _n, info = sdclip.process_tokens([[e[0] for e in entries]], device)
    count = int(embeds.shape[1])
    pos_start = start if full_start is None else int(full_start)
    local = sorted((e for e in info if e.get("type") == "image"), key=lambda e: e["index"])
    images = [{"type": "image", "index": int(e["index"]), "size": int(e["size"]),
               "extra": {"grid": e["extra"]["grid"].cpu()}} for e in local]
    everything = images_before + [dict(e, index=e["index"] + pos_start) for e in images]
    position_ids = _positions(everything, pos_start, count, device)
    visual = deepstack = None
    if local:
        # As `Qwen3VL.build_image_inputs`: where the vision tokens sit, and the
        # per-layer features core adds there in the first layers.
        visual = torch.zeros((1, count), dtype=torch.bool, device=device)
        for e in local:
            visual[0, e["index"]:e["index"] + e["size"]] = True
            ds = e["extra"]["deepstack"]
            deepstack = list(ds) if deepstack is None else [
                torch.cat([deepstack[i], ds[i]], dim=0) for i in range(len(ds))]
    row_keep_cpu: torch.Tensor | None = None
    if span_vlm_keep is not None and local:
        vlm_keep_tensor, num_frames = span_vlm_keep
        block_grids = [
            (int(e["extra"]["grid"][0, 1]), int(e["extra"]["grid"][0, 2]))
            for e in local
        ]
        v_mask = vision_tokens_for_item(span_kind, vlm_keep_tensor, block_grids, num_frames=int(num_frames))
        row_keep_cpu = torch.ones(count, dtype=torch.bool)
        off = 0
        for e in local:
            sz = int(e["size"])
            row_keep_cpu[int(e["index"]):int(e["index"]) + sz] = v_mask[off:off + sz]
            off += sz
        rk_dev = row_keep_cpu.to(device)
        embeds = embeds[:, rk_dev]
        position_ids = position_ids[:, rk_dev]
        if visual is not None:
            visual = visual[:, rk_dev]
        if deepstack is not None:
            deepstack = [ds_i[v_mask.to(ds_i.device)] for ds_i in deepstack]
    past = (lambda i: _kept_layer(before, i, device)) if before else None
    x, new = _lm_pass(lm, embeds, position_ids, visual, deepstack, past, start)
    return Span(
        length=int(embeds.shape[1]),
        rows=x.float().to(mm.intermediate_device()),
        keys=[k for k, _v in new],
        values=[v for _k, v in new],
        images=images,
        full_length=count if row_keep_cpu is not None else None,
        row_keep=row_keep_cpu,
    )


def _described(ref_items, labels):
    """One name per presentation item for the report: its label, and a still's
    size as the encoder sees it."""
    out = []
    for i, item in enumerate(ref_items):
        name = labels[i] if labels and i < len(labels) else f"reference {i + 1}"
        data = item.get("data")
        if item.get("type") == "image" and torch.is_tensor(data) and data.ndim == 4:
            name += f" ({data.shape[2]}x{data.shape[1]} to the encoder)"
        out.append(name)
    return out


def encode_references(
    clip,
    ref_items,
    labels=None,
    *,
    picture_label: str | None = None,
    vlm_keeps: list[tuple[torch.Tensor, int] | None] | None = None,
) -> EncodedReferences:
    """Each reference's span, encoded now, each continued on the ones before it.
    `labels` are the prompt's names for the items, in order, for the report."""
    reason = unsupported(clip)
    if reason is not None:
        raise ValueError(
            f"this encoder's pass cannot be split: {reason}. Use MiniMax H3 Reference "
            "Conditioning, which encodes in one pass.")
    te, sdclip, lm = _parts(clip)
    patches = clip.patcher.patches_uuid
    groups = span_groups(ref_items)
    per_reference = span_entries(clip, ref_items, groups, picture_label=picture_label)
    described = _described(ref_items, labels)
    names = [" and ".join(described[i] for i in group) for group in groups]
    spans, report = [], []
    with _Loaded(clip, _tokenize_refs(clip, ref_items, "", picture_label=picture_label)) as device:
        start, full_start, images_full = 0, 0, []
        for i, entries in enumerate(per_reference):
            t0 = time.perf_counter()
            how = "encoded" if not spans else "continued on the references before it"
            group = groups[i]
            vis_idx = next((idx for idx in reversed(group) if ref_items[idx].get("type") != "audio"), None)
            span_vk = (
                vlm_keeps[vis_idx]
                if vlm_keeps is not None and vis_idx is not None and vis_idx < len(vlm_keeps)
                else None
            )
            span_kind = str(ref_items[vis_idx].get("type", "image")) if vis_idx is not None else "image"
            span = _encode_span(
                sdclip,
                lm,
                entries,
                start,
                images_full,
                list(spans),
                device,
                full_start=full_start,
                span_vlm_keep=span_vk,
                span_kind=span_kind,
            )
            if span.full_length is not None and span.full_length != span.length:
                tok_desc = f"{span.length}/{span.full_length} tokens"
            else:
                tok_desc = f"{span.length} tokens"
            report.append(f"{names[i]}: {how} ({tok_desc}, {time.perf_counter() - t0:.1f} s)")
            spans.append(span)
            images_full += [dict(e, index=e["index"] + full_start) for e in span.images]
            start += span.length
            full_start += span.full_length if span.full_length is not None else span.length
    chain = sum(s.nbytes for s in spans)
    report.append(f"this encode holds {chain / 2 ** 30:.1f} GiB on the host for as long as its output is wired "
                  "(nothing is kept between runs, on the card or on disk)")
    for line in report:
        logger.info("[h3-ref] %s", line)
    return EncodedReferences(
        spans=list(spans),
        ref_blocks=[],
        ref_items=list(ref_items),
        clip=clip,
        patches=patches,
        labels=list(labels) if labels else None,
        report=report,
        picture_label=picture_label,
        vlm_keeps=list(vlm_keeps) if vlm_keeps is not None else None,
    )


def condition_prompt(encoded: EncodedReferences, text: str, *, clip: Any = None):
    """The conditioning list for `text` on top of `encoded`, in the shape
    `CLIP.encode_from_tokens_scheduled` returns. Runs on the supplied `clip` override
    when provided (e.g. a branch steered by `MiniMaxH3SteerEncoder`), otherwise on the
    CLIP that encoded the references."""
    import comfy.model_management as mm
    from comfy.text_encoders.minimax import token_tags_from_embeds_info

    clip = clip if clip is not None else encoded.clip
    if unsupported(clip) is not None or encoded.patches != clip.patcher.patches_uuid:
        # The encoder changed under the kept references (a layer selected on
        # it, new patches). They hold what they were made from, so make them
        # again; `encode_references` refuses what cannot be split.
        logger.info("[h3-ref] the encoder changed since these references were encoded; encoding them again")
        fresh = encode_references(
            clip,
            encoded.ref_items,
            encoded.labels,
            picture_label=encoded.picture_label,
            vlm_keeps=encoded.vlm_keeps,
        )
        fresh.ref_blocks = encoded.ref_blocks
        encoded = fresh
    te, sdclip, lm = _parts(clip)
    tokens = clip.tokenize(text)
    kept_start, full_start, spans = encoded.length, encoded.full_length, encoded.spans
    full_tokens = None
    with _Loaded(clip, tokens) as device:
        entries = [pair[0] for pair in tokens[te.clip_name][0]]
        embeds, _mask, _n, _info = sdclip.process_tokens([entries], device)
        count = int(embeds.shape[1])
        full_images = encoded.full_images()
        position_ids = _positions(full_images, full_start, count, device)
        past = (lambda i: _kept_layer(spans, i, device)) if spans else None
        mid_ctx = contextlib.nullcontext()
        full_tags = token_tags_from_embeds_info(full_start + count, full_images)
        if getattr(clip, "_h3_midlayer_specs", None):
            from steering.midlayer import condition_prompt_midlayer_context

            full_tokens = _tokenize_refs(
                clip,
                getattr(encoded, "ref_items", None) or [],
                text,
                picture_label=getattr(encoded, "picture_label", None),
            )
            mid_ctx = condition_prompt_midlayer_context(clip, full_tokens, full_tags, full_start, count)
        with mid_ctx:
            x, _new = _lm_pass(lm, embeds, position_ids, past=past, past_len=kept_start, keep=False)
        rows = x.float().to(mm.intermediate_device())
    cond = torch.cat([s.rows for s in spans] + [rows], dim=1)
    text_rows = encoded.text_rows_with_prompt(count)
    tags = full_tags[text_rows] if text_rows is not None else full_tags
    extra = {"pooled_output": None, "minimax_token_tags": tags}
    if text_rows is not None:
        extra["minimax_codec_text_rows"] = text_rows
    clip.add_hooks_to_dict(extra)
    out_cond = [[cond, extra]]
    try:
        from .h3_spans import attach_span_masks
        if full_tokens is None:
            full_tokens = _tokenize_refs(
                clip,
                getattr(encoded, "ref_items", None) or [],
                text,
                picture_label=getattr(encoded, "picture_label", None),
            )
        attach_span_masks(out_cond, clip, full_tokens)
    except Exception:
        pass
    return out_cond


class MiniMaxH3EncodeReferences(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3EncodeReferences",
            display_name="MiniMax H3 Encode References",
            category="MiniMaxH3/references",
            is_experimental=True,
            description=(
                "Encode a reference chain once, separately from the prompt, and "
                "output an empty latent of the right size. Wire the result into "
                "MiniMax H3 Prompt On References. Editing the prompt then re-runs "
                "only that node, which is fast.\n\n"
                "Every reference is encoded each time this node runs, and "
                "nothing is kept afterwards. After a run, the preview says "
                "how long each reference took."
            ),
            # The tooltips are `reference_conditioning.py`'s own, one copy each:
            # the inputs mean the same thing on both nodes.
            inputs=[
                io.Clip.Input("clip", tooltip=CLIP_TOOLTIP),
                io.Vae.Input("vae", optional=True, tooltip=VIDEO_VAE_TOOLTIP),
                io.Vae.Input("audio_vae", optional=True, tooltip=AUDIO_VAE_TOOLTIP),
                H3References.Input("references", tooltip=REFERENCES_LIST_TOOLTIP),
                io.Int.Input("width", default=1344, min=32, max=16384, step=32, tooltip=WIDTH_TOOLTIP),
                io.Int.Input("height", default=768, min=32, max=16384, step=32, tooltip=HEIGHT_TOOLTIP),
                io.Int.Input("length", default=124, min=5, max=3600, step=17, tooltip=LENGTH_TOOLTIP),
                io.Combo.Input("video_policy", options=list(VIDEO_POLICIES), default="comfy",
                               optional=True, tooltip=VIDEO_POLICY_TOOLTIP),
                io.Combo.Input("image_policy", options=list(IMAGE_POLICIES), default="comfy",
                               optional=True, tooltip=IMAGE_POLICY_TOOLTIP),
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
                H3EncodedReferences.Output(display_name="encoded references"),
                io.Latent.Output(),
            ],
        )

    @classmethod
    def execute(cls, clip, references, width=1344, height=768, length=124,
                video_policy="comfy", image_policy="comfy", vae=None, audio_vae=None,
                single_frame=False, codec_pruning="off"):
        records = _reference_tuple(references)
        if not records:
            raise ValueError("MiniMaxH3EncodeReferences needs at least one appended reference")
        if single_frame:
            if any(not isinstance(r, RuntimeImageReference) for r in records):
                raise ValueError(
                    "MiniMaxH3EncodeReferences: single_frame takes still "
                    "references only. A reference video or audio has no "
                    "duration to land in on a one-frame target; remove it, or "
                    "turn single_frame off."
                )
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
        encoded = encode_references(
            clip,
            ref_items,
            assign_labels(_order_records(records)),
            vlm_keeps=vlm_keeps if any(k is not None for k in vlm_keeps) else None,
        )
        encoded.ref_blocks = ref_blocks
        pruned_entries = [b["codec_prune"] for b in ref_blocks if isinstance(b.get("codec_prune"), PruneRefEntry)]
        if pruned_entries:
            kept_t = sum(e.n_kept for e in pruned_entries)
            tot_t = sum(e.n_total for e in pruned_entries)
            encoded.report.append(
                f"codec_pruning ({prune_mode}/{prune_backend}): DiT ref tokens {kept_t}/{tot_t}"
            )
        return io.NodeOutput(encoded, latent, ui=ui.PreviewText("\n".join(encoded.report)))


class MiniMaxH3PromptOnReferences(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3PromptOnReferences",
            display_name="MiniMax H3 Prompt On References",
            category="MiniMaxH3/references",
            is_experimental=True,
            # "To within rounding": the prompt's rows come from a second pass, so
            # they differ from the one-node result in the last bits, not more
            # (`data/results/2026-10-03_reference_split.json`).
            description=(
                "Encode the prompt on top of references from MiniMax H3 Encode "
                "References, and output the conditioning for the sampler. There "
                "is no text encoder to wire: it uses the one that encoded the "
                "references. The result matches MiniMax H3 Reference "
                "Conditioning to within rounding."
            ),
            inputs=[
                H3EncodedReferences.Input(
                    "encoded_references", tooltip="From MiniMax H3 Encode References."),
                io.String.Input(
                    "prompt", multiline=True, dynamic_prompts=True,
                    tooltip=PROMPT_TOOLTIP),
                io.Clip.Input(
                    "clip", optional=True,
                    tooltip=(
                        "Optional steered CLIP (from MiniMaxH3SteerEncoder) overriding the "
                        "cached reference encoder's CLIP for this prompt branch only."
                    ),
                ),
            ],
            outputs=[io.Conditioning.Output(display_name="positive")],
        )

    @classmethod
    def execute(cls, encoded_references, prompt, clip=None):
        if not isinstance(encoded_references, EncodedReferences):
            raise TypeError("encoded_references must come from MiniMax H3 Encode References")
        if not prompt or not prompt.strip():
            raise ValueError(
                "MiniMaxH3PromptOnReferences needs a prompt; empty prompts condition "
                "on a pad token in core and are refused here")
        t0 = time.perf_counter()
        conditioning = condition_prompt(encoded_references, normalize_prompt(prompt), clip=clip)
        text_rows = conditioning[0][1].pop("minimax_codec_text_rows", None)
        blocks = attach_text_rows_to_refs(encoded_references.ref_blocks, text_rows)
        if blocks:
            # Absent, not []: see MiniMaxH3ReferenceConditioning.
            conditioning = node_helpers.conditioning_set_values(
                conditioning, {"minimax_refs": blocks})
        logger.info("[h3-ref] prompt on %d kept reference span(s), %d tokens ahead of it: %.1f s",
                    len(encoded_references.spans), encoded_references.length,
                    time.perf_counter() - t0)
        return io.NodeOutput(conditioning)


H3_IMAGE_PICTURE_LABEL = "Picture %d: "
H3_IMAGE_MAX_REFS = 16
H3_IMAGE_DEFAULT_SIZE = 2048
H3_IMAGE_QWEN_SHORT_EDGE = 1024
H3_IMAGE_VAE_MIN_SHORT_EDGE = 1024
H3_IMAGE_VAE_MAX_SHORT_EDGE = 2048
H3_IMAGE_ALIGN_CHOICES = ("resize_32", "crop_32")
#: How a reference's latent is drawn from the VAE's posterior. "core" is `vae.encode`: a fixed seed,
#: not rounded. "release" is what sglang and vllm-omni do (`docs/image/h3_image.md`, "Edit
#: references, point by point"): drawn from the render's seed after the target and anchor draws, and
#: rounded to fp16 before it is normalized.
H3_IMAGE_REFERENCE_LATENT_CHOICES = ("core", "release")
#: The nodes' defaults are the release's (owner, 2026-11-13: these nodes exist to do what the
#: release's servers do). Core's ways stay one choice away, for a comparison.
H3_IMAGE_ALIGN_DEFAULT = "crop_32"
H3_IMAGE_REFERENCE_LATENT_DEFAULT = "release"
#: The image VAE's cell in pixels. A cropped reference is cut to this grid, as the servers cut it, and
#: its latent to an even count of cells afterwards (the DiT patches two by two).
H3_IMAGE_VAE_CELL = 16
H3_IMAGE_LATENT_CHANNELS = 24
#: Qwen3-VL image processor grid and pixel bounds (`vendor_config/preprocessor_config.json`:
#: `patch_size=16 * merge_size=2`, `size.shortest_edge`, `size.longest_edge`).
H3_IMAGE_QWEN_GRID, H3_IMAGE_QWEN_MIN_PIXELS, H3_IMAGE_QWEN_MAX_PIXELS = release_qwen_grid_bounds()


@contextlib.contextmanager
def _vae_returns_moments(vae):
    """While open, `vae.encode` returns the image VAE's posterior moments instead of a sample.

    Core's `H3ImageVAE.encode` computes the moments and samples them at a fixed seed in one call, so
    a sample at another seed needs the moments themselves. Only the model's `encode` is swapped, on
    the instance and for the length of the call: loading, placement, batching and the cast to the
    encoder's dtype stay core's `VAE.encode`. What was there before (the class's method, or
    `MiniMaxH3VAEPrecision`'s wrapper) is put back on the way out.
    """
    model = vae.first_stage_model
    if not (hasattr(model, "_adaptive_encode") and hasattr(model, "_normalize_pixels")):
        raise ValueError(
            "reference_latent='release' needs the MiniMax-H3-Image or P-H3-Image VAE; "
            f"{type(model).__name__} does not expose its posterior moments")
    absent = object()
    before = model.__dict__.get("encode", absent)

    def moments(x, device=None, **_kwargs):
        target = next(model.encoder.parameters(), None) if hasattr(model, "encoder") else None
        x = x.to(device=device) if target is None else x.to(device=device, dtype=target.dtype)
        return model._adaptive_encode(model._normalize_pixels(x)).float()

    model.encode = moments
    try:
        yield
    finally:
        if before is absent:
            del model.encode
        else:
            model.encode = before


def _even_cells(z: torch.Tensor) -> torch.Tensor:
    return z[..., : z.shape[-2] // 2 * 2, : z.shape[-1] // 2 * 2]


def sample_release_references(blocks: list[dict], seed: int, canvas_latent_hw: tuple[int, int]) -> list[dict]:
    """Reference latents drawn from kept moments as the release's servers draw them.

    One CPU generator at the render's seed, used in their order: the target noise, each reference's
    anchor noise, then each reference's posterior sample. The first two are drawn here only to move
    the stream; this graph's own target and anchor noise come from `RandomNoise` and the model. Each
    sample is rounded to fp16, cut to an even count of cells and normalized.
    """
    generator = torch.Generator("cpu").manual_seed(int(seed))
    channels = H3_IMAGE_LATENT_CHANNELS
    torch.randn(1, channels, 1, int(canvas_latent_hw[0]), int(canvas_latent_hw[1]), generator=generator)
    for block in blocks:
        torch.randn(1, channels, 1, int(block["latent_h"]), int(block["latent_w"]), generator=generator)
    out = []
    for block in blocks:
        mean, logvar = block["moments"].float().chunk(2, dim=1)
        noise = torch.randn(mean.shape, generator=generator, dtype=torch.float32).to(mean.device)
        z = torch.addcmul(mean, torch.exp(0.5 * logvar.clamp(-30.0, 20.0)), noise)
        z = _even_cells(z.to(torch.float16).to(torch.float32))
        shape = (1, -1, 1, 1, 1)
        z = (z - block["latents_mean"].view(shape).to(z)) / block["latents_std"].view(shape).to(z)
        item = {"kind": "image", "latent_h": z.shape[-2], "latent_w": z.shape[-1], "latent": z}
        if "codec_prune" in block:
            item["codec_prune"] = block["codec_prune"]
        if "codec_prune_text_rows" in block:
            item["codec_prune_text_rows"] = block["codec_prune_text_rows"]
        out.append(item)
    return out


def _h3_image_ref_size(width: int, height: int, low: int, high: int, *, in_bounds_align: str, crop_grid_32: bool) -> tuple[int, int]:
    short = min(width, height)
    if in_bounds_align == "crop_32" and low <= short <= high:
        if crop_grid_32:
            return max(32, (width // 32) * 32), max(32, (height // 32) * 32)
        return width, height
    scale = min(max(short, low), high) / short
    return (
        max(32, round(width * scale / 32) * 32),
        max(32, round(height * scale / 32) * 32),
    )


def _prepare_h3_image_ref(
    image: torch.Tensor,
    low: int,
    high: int,
    *,
    in_bounds_align: str = "resize_32",
    crop_grid_32: bool = False,
    crop_grid: int | None = None,
) -> torch.Tensor:
    """`image` as one consumer sees it. A cropped picture is cut from the top left to `crop_grid`
    pixels (`crop_grid_32` is that at 32), or left whole when neither is given."""
    import comfy.utils

    img = image[:1, ..., :3]
    h, w = int(img.shape[1]), int(img.shape[2])
    short = min(w, h)
    grid = crop_grid if crop_grid is not None else (32 if crop_grid_32 else None)
    if in_bounds_align == "crop_32" and low <= short <= high:
        if grid is not None:
            cw, ch = max(grid, (w // grid) * grid), max(grid, (h // grid) * grid)
            return img[:, :ch, :cw, :]
        return img
    tw, th = _h3_image_ref_size(w, h, low, high, in_bounds_align=in_bounds_align, crop_grid_32=crop_grid_32)
    if (w, h) == (tw, th):
        return img
    return comfy.utils.common_upscale(img.movedim(-1, 1), tw, th, "lanczos", "disabled").movedim(1, -1)


def _snap_h3_image_qwen_grid(image: torch.Tensor) -> torch.Tensor:
    """Snap a Qwen copy onto the release processor's 32-px grid with 8-bit bicubic when off-grid.

    `_prepare_h3_image_ref` leaves a picture whose short edge already equals `qwen_short_edge`
    untouched even when its long edge is off the 32-px grid; core's `process_qwen2vl_images`
    would otherwise resize it with float32 bilinear instead of the release processor's 8-bit
    bicubic (`vendor_config/preprocessor_config.json`, `comfy/text_encoders/qwen_vl.py::resize_8bit`).
    """
    from comfy.text_encoders.qwen_vl import resize_8bit, smart_resize

    img = image[:1, ..., :3]
    h, w = int(img.shape[1]), int(img.shape[2])
    h_bar, w_bar = smart_resize(
        h, w, H3_IMAGE_QWEN_GRID, H3_IMAGE_QWEN_MIN_PIXELS, H3_IMAGE_QWEN_MAX_PIXELS
    )
    if (h, w) == (h_bar, w_bar):
        return img
    return resize_8bit(img, h_bar, w_bar).to(device=img.device, dtype=img.dtype)


class MiniMaxH3EncodeImageReferences(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3EncodeImageReferences",
            display_name="MiniMax H3 Encode Image References",
            category="MiniMaxH3/references",
            is_experimental=True,
            description=(
                "Encode <Picture 1..16> once for MiniMax-H3-Image (using 'Picture N: ' "
                "labels and 1-stream posterior-sampled image VAE latents), separately "
                "from the prompt, and output an empty 1-frame image latent. Wire into "
                "MiniMax H3 Prompt On Image References (or two copies for MiniMax H3 "
                "Edit Guider) so prompt edits reuse the Qwen3-VL prefix and FP32 VAE "
                "latents without re-encoding pictures."
            ),
            inputs=[
                io.Clip.Input("clip", tooltip=CLIP_TOOLTIP),
                io.Vae.Input(
                    "vae",
                    optional=True,
                    tooltip=(
                        "MiniMax-H3-Image or P-H3-Image VAE (fp32 encoder via "
                        "MiniMaxH3VAEPrecision recommended). When wired and use_vae=True, "
                        "each picture is anchored as a DiT reference latent."
                    ),
                ),
                io.Int.Input(
                    "width",
                    default=H3_IMAGE_DEFAULT_SIZE,
                    min=32,
                    max=16384,
                    step=32,
                    tooltip="Target canvas width in pixels when canvas = 'explicit' (ignored when canvas = 'from_image_1').",
                ),
                io.Int.Input(
                    "height",
                    default=H3_IMAGE_DEFAULT_SIZE,
                    min=32,
                    max=16384,
                    step=32,
                    tooltip="Target canvas height in pixels when canvas = 'explicit' (ignored when canvas = 'from_image_1').",
                ),
                io.Autogrow.Input(
                    "images",
                    optional=True,
                    template=io.Autogrow.TemplateNames(
                        io.Image.Input(
                            "image",
                            tooltip="Reference picture, <Picture n> in the prompt; image_1 is the picture to edit.",
                        ),
                        names=[f"image_{i}" for i in range(1, H3_IMAGE_MAX_REFS + 1)],
                        min=1,
                    ),
                ),
                io.Int.Input(
                    "qwen_short_edge",
                    default=H3_IMAGE_QWEN_SHORT_EDGE,
                    min=256,
                    max=4096,
                    step=32,
                    optional=True,
                    tooltip="Short edge in pixels handed to Qwen3-VL (vendor default 1024).",
                ),
                io.Int.Input(
                    "vae_min_short_edge",
                    default=H3_IMAGE_VAE_MIN_SHORT_EDGE,
                    min=256,
                    max=4096,
                    step=32,
                    optional=True,
                    tooltip="Minimum short edge in pixels handed to the image VAE encoder (vendor default 1024; smaller pictures upscale).",
                ),
                io.Int.Input(
                    "vae_max_short_edge",
                    default=H3_IMAGE_VAE_MAX_SHORT_EDGE,
                    min=256,
                    max=8192,
                    step=32,
                    optional=True,
                    tooltip="Maximum short edge in pixels handed to the image VAE encoder (vendor default 2048; raise to 4096 to match 16 MP patch density).",
                ),
                io.Combo.Input(
                    "in_bounds_align",
                    options=list(H3_IMAGE_ALIGN_CHOICES),
                    default=H3_IMAGE_ALIGN_DEFAULT,
                    optional=True,
                    tooltip=(
                        "What happens to a picture whose size is already inside the bounds but not on the grid. "
                        "'crop_32' keeps its pixels as they are and trims the right and bottom edges, as "
                        "MiniMax's servers do. 'resize_32' resamples the whole picture to the grid, as "
                        "ComfyUI's own node does."
                    ),
                ),
                io.Boolean.Input(
                    "use_vae",
                    default=True,
                    optional=True,
                    tooltip="Encode pictures into DiT reference latents (minimax_refs). Turn off for Qwen-only visual conditioning.",
                ),
                io.Combo.Input(
                    "canvas",
                    options=["from_image_1", "explicit"],
                    default="from_image_1",
                    optional=True,
                    tooltip=(
                        "'from_image_1' derives the empty latent canvas from image_1's VAE-bounded dimensions; "
                        "'explicit' uses width and height directly."
                    ),
                ),
                io.Combo.Input(
                    "reference_latent",
                    options=list(H3_IMAGE_REFERENCE_LATENT_CHOICES),
                    default=H3_IMAGE_REFERENCE_LATENT_DEFAULT,
                    optional=True,
                    tooltip=(
                        "How each picture's latent is drawn from the VAE. 'release' is what MiniMax's servers do: "
                        "the draw follows the render's seed and is rounded to fp16; wire the sampler's noise into "
                        "MiniMax H3 Prompt On Image References so it knows the seed. 'core' is ComfyUI's own: a "
                        "fixed seed."
                    ),
                ),
                codec_pruning_schema_input(include_keep_slots=True),
            ],
            outputs=[
                H3EncodedReferences.Output(display_name="encoded references"),
                io.Latent.Output(),
            ],
        )

    @classmethod
    def execute(
        cls,
        clip,
        vae=None,
        width=H3_IMAGE_DEFAULT_SIZE,
        height=H3_IMAGE_DEFAULT_SIZE,
        images=None,
        qwen_short_edge=H3_IMAGE_QWEN_SHORT_EDGE,
        vae_min_short_edge=H3_IMAGE_VAE_MIN_SHORT_EDGE,
        vae_max_short_edge=H3_IMAGE_VAE_MAX_SHORT_EDGE,
        in_bounds_align=H3_IMAGE_ALIGN_DEFAULT,
        use_vae=True,
        canvas="from_image_1",
        reference_latent=H3_IMAGE_REFERENCE_LATENT_DEFAULT,
        codec_pruning="off",
    ):
        import comfy.model_management as mm

        if vae_min_short_edge > vae_max_short_edge:
            raise ValueError(
                f"vae_min_short_edge ({vae_min_short_edge}) must not exceed vae_max_short_edge ({vae_max_short_edge})"
            )
        if in_bounds_align not in H3_IMAGE_ALIGN_CHOICES:
            raise ValueError(f"in_bounds_align must be one of {H3_IMAGE_ALIGN_CHOICES}, got {in_bounds_align!r}")
        if canvas not in ("from_image_1", "explicit"):
            raise ValueError(f"canvas must be 'from_image_1' or 'explicit', got {canvas!r}")
        if reference_latent not in H3_IMAGE_REFERENCE_LATENT_CHOICES:
            raise ValueError(
                f"reference_latent must be one of {H3_IMAGE_REFERENCE_LATENT_CHOICES}, got {reference_latent!r}")
        names = sorted(images or {}, key=lambda name: int(name.rsplit("_", 1)[-1]))
        raw_images = [images[name][:1] for name in names if images[name] is not None]
        if not raw_images:
            raise ValueError("MiniMaxH3EncodeImageReferences needs at least one reference picture")
        if len(raw_images) > H3_IMAGE_MAX_REFS:
            raise ValueError(
                f"MiniMaxH3EncodeImageReferences takes at most {H3_IMAGE_MAX_REFS} pictures, got {len(raw_images)}"
            )

        if canvas == "from_image_1":
            first_w, first_h = int(raw_images[0].shape[2]), int(raw_images[0].shape[1])
            out_w, out_h = _h3_image_ref_size(
                first_w,
                first_h,
                vae_min_short_edge,
                vae_max_short_edge,
                in_bounds_align=in_bounds_align,
                crop_grid_32=True,
            )
        else:
            out_w, out_h = int(width), int(height)
            if min(out_w, out_h) < 32:
                raise ValueError(f"explicit width and height must be >= 32; got ({out_w}, {out_h})")

        prune_mode, drop_rate, vlm_drop, prune_backend, keep_slots = parse_codec_pruning(codec_pruning)
        vision_images = []
        refs = []
        vlm_keeps: list[tuple[torch.Tensor, int] | None] = []
        with (ThreadPoolExecutor(max_workers=2) if prune_mode != "off" else contextlib.nullcontext(None)) as executor:
            for slot_idx, img in enumerate(raw_images, start=1):
                do_prune = prune_mode != "off" and slot_idx not in keep_slots
                v_img = _snap_h3_image_qwen_grid(
                    _prepare_h3_image_ref(
                        img, qwen_short_edge, qwen_short_edge, in_bounds_align=in_bounds_align, crop_grid_32=False
                    )
                )
                vision_images.append(v_img)
                if use_vae and vae is not None:
                    # A cropped picture is cut to the VAE's cell and its latent to an even count of cells, the
                    # servers' order: the encoder sees the last odd cell, the model does not.
                    z_img = _prepare_h3_image_ref(
                        img, vae_min_short_edge, vae_max_short_edge, in_bounds_align=in_bounds_align,
                        crop_grid=H3_IMAGE_VAE_CELL,
                    )
                    prune_fut = (
                        submit_prune(
                            executor, z_img, kind="image", mode=prune_mode, drop_rate=drop_rate,
                            vlm_drop=vlm_drop, backend=prune_backend, out_height=out_h, out_width=out_w,
                        )
                        if do_prune else None
                    )
                    if reference_latent == "release":
                        with _vae_returns_moments(vae):
                            moments = vae.encode(z_img)
                        if moments.shape[1] == 2 * H3_IMAGE_LATENT_CHANNELS:
                            model = vae.first_stage_model
                            blk = {
                                "kind": "image", "moments": moments,
                                "latent_h": moments.shape[-2] // 2 * 2, "latent_w": moments.shape[-1] // 2 * 2,
                                "latents_mean": model.latents_mean.detach().float().cpu(),
                                "latents_std": model.latents_std.detach().float().cpu(),
                            }
                        else:
                            # Core retried the encode tiled, through its own sampler: this picture is core's draw.
                            logger.warning("[h3-ref] the VAE encode fell back to tiles; this reference keeps core's fixed-seed latent")
                            z = _even_cells(moments)
                            blk = {"kind": "image", "latent_h": z.shape[-2], "latent_w": z.shape[-1], "latent": z}
                    else:
                        z = _even_cells(vae.encode(z_img))
                        blk = {"kind": "image", "latent_h": z.shape[-2], "latent_w": z.shape[-1], "latent": z}
                    if prune_fut is not None:
                        masks = prune_fut.result()
                        if masks is not None:
                            k_grid = _fit_dit_keep_grid(
                                masks.dit_keep, 1, int(blk["latent_h"]) // 2, int(blk["latent_w"]) // 2
                            )
                            blk["codec_prune"] = PruneRefEntry(k_grid)
                            vlm_keeps.append((masks.vlm_keep, 1) if masks.vlm_keep is not None else None)
                        else:
                            vlm_keeps.append(None)
                    else:
                        vlm_keeps.append(None)
                    refs.append(blk)
                else:
                    if do_prune and vlm_drop:
                        masks = compute_prune_masks(
                            v_img, kind="image", mode=prune_mode, drop_rate=drop_rate,
                            vlm_drop=True, backend=prune_backend, out_height=out_h, out_width=out_w,
                        )
                        vlm_keeps.append(
                            (masks.vlm_keep, 1) if masks is not None and masks.vlm_keep is not None else None
                        )
                    else:
                        vlm_keeps.append(None)

        ref_items = [{"type": "image", "data": v_img} for v_img in vision_images]
        labels = [f"<Picture {i + 1}>" for i in range(len(vision_images))]
        encoded = encode_references(
            clip,
            ref_items,
            labels=labels,
            picture_label=H3_IMAGE_PICTURE_LABEL,
            vlm_keeps=vlm_keeps if any(k is not None for k in vlm_keeps) else None,
        )
        encoded.ref_blocks = refs

        latent = torch.zeros([1, 24, 1, out_h // 16, out_w // 16], device=mm.intermediate_device())
        encoded.canvas_latent_hw = (out_h // 16, out_w // 16)
        pruned_entries = [b["codec_prune"] for b in refs if isinstance(b.get("codec_prune"), PruneRefEntry)]
        if pruned_entries:
            kept_t = sum(e.n_kept for e in pruned_entries)
            tot_t = sum(e.n_total for e in pruned_entries)
            encoded.report.append(
                f"codec_pruning ({prune_mode}/{prune_backend}): DiT ref tokens {kept_t}/{tot_t}"
            )
        if any("moments" in block for block in refs):
            encoded.report.append(
                "reference latents: kept as posterior moments; the prompt node draws them from the render's seed")
        return io.NodeOutput(encoded, {"samples": latent}, ui=ui.PreviewText("\n".join(encoded.report)))


class MiniMaxH3PromptOnImageReferences(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3PromptOnImageReferences",
            display_name="MiniMax H3 Prompt On Image References",
            category="MiniMaxH3/references",
            is_experimental=True,
            description=(
                "Encode a MiniMax-H3-Image caption on top of kept reference spans from "
                "MiniMax H3 Encode Image References, using the same text encoder and "
                "attaching minimax_refs and h3_span_masks."
            ),
            inputs=[
                H3EncodedReferences.Input(
                    "encoded_references",
                    tooltip="From MiniMax H3 Encode Image References.",
                ),
                io.String.Input(
                    "prompt",
                    multiline=True,
                    dynamic_prompts=True,
                    tooltip="Finished MiniMax-H3-Image edit description referencing <Picture 1>, <Picture 2>, ...",
                ),
                io.Noise.Input(
                    "noise",
                    optional=True,
                    tooltip=(
                        "The sampler's noise (Random Noise). Only its seed is read, and only when the pictures "
                        "were encoded with reference_latent = 'release': their latents are then drawn from this "
                        "seed, as MiniMax's servers draw them. Left unwired, they are drawn from ComfyUI's fixed seed."
                    ),
                ),
                io.Clip.Input(
                    "clip",
                    optional=True,
                    tooltip=(
                        "Optional steered CLIP (from MiniMaxH3SteerEncoder) overriding the "
                        "cached reference encoder's CLIP for this prompt branch only."
                    ),
                ),
            ],
            outputs=[io.Conditioning.Output(display_name="positive")],
        )

    @classmethod
    def execute(cls, encoded_references, prompt, noise=None, clip=None):
        if not isinstance(encoded_references, EncodedReferences):
            raise TypeError("encoded_references must come from MiniMax H3 Encode Image References")
        if not prompt or not prompt.strip():
            raise ValueError("MiniMaxH3PromptOnImageReferences needs a non-empty prompt")
        t0 = time.perf_counter()
        conditioning = condition_prompt(encoded_references, normalize_prompt(prompt), clip=clip)
        text_rows = conditioning[0][1].pop("minimax_codec_text_rows", None)
        blocks = encoded_references.ref_blocks
        if any("moments" in block for block in blocks):
            from comfy.ldm.minimax.vae import IMAGE_ENCODE_SEED

            seed = getattr(noise, "seed", None)
            if seed is None:
                logger.info("[h3-ref] no noise wired: reference latents drawn from core's fixed seed")
                seed = IMAGE_ENCODE_SEED
            kept = [block for block in blocks if "moments" in block]
            canvas = encoded_references.canvas_latent_hw or (kept[0]["latent_h"], kept[0]["latent_w"])
            drawn = iter(sample_release_references(kept, seed, canvas))
            blocks = [next(drawn) if "moments" in block else block for block in blocks]
        blocks = attach_text_rows_to_refs(blocks, text_rows)
        if blocks:
            conditioning = node_helpers.conditioning_set_values(conditioning, {"minimax_refs": blocks})
        logger.info(
            "[h3-ref] image prompt on %d kept picture span(s), %d tokens ahead of it: %.1f s",
            len(encoded_references.spans),
            encoded_references.length,
            time.perf_counter() - t0,
        )
        return io.NodeOutput(conditioning)

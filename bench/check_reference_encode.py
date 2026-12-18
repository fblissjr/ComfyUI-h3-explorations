#!/usr/bin/env python3
"""Hold the split reference path's pieces that need no encoder.

`reference_encode.py` encodes an H3 reference list apart from the prompt and
continues the prompt on kept keys and values, with a copy of core's language
model loop. The real comparison with core's one pass needs the encoder and is
`bench/measure_reference_split.py`. This file holds what can drift without
one:

  the copied loop's source   `_lm_pass` copies `Llama2_.forward`'s layer loop
    is held + pinned          and relies on `Attention.forward`'s list path for
                             kept keys and on `TransformerBlock.forward`
                             writing into its input. `Attention.forward` and
                             `TransformerBlock.forward` stay hashed in `PINNED`;
                             `Llama2_.forward` is shared with ComfyUI LLM
                             generation/DFlash decode paths and is held by
                             `small_model_cases` behavioral parity plus a
                             `comfy.model_prefetch` call-contract spy directly
                             against live `Llama2_.forward`.
  the loop against core      a small random `Llama2_` at the 32B config's
    on a small model         shape of things (deepstack, mrope, grouped key
                             heads): spans encoded one on another and a prompt
                             continued on them, against `Llama2_.forward` on
                             the whole sequence. Two vision spans; a
                             label-only span ahead of a vision span; a
                             one-token prompt; a still's span ahead of a span
                             shaped like a video reference, which core
                             tokenizes as several vision blocks with a
                             timestamp's text between them
                             (`MiniMaxH3Tokenizer.tokenize_with_weights`).
                             Not bit-equal at these sizes
                             (the last bits move with the shape, as on the
                             real encoder), so the bound is `SMALL_MODEL_TOL`
                             on the largest difference over the largest value.
                             RED CONTROL: positions off by one are far
                             outside it. From a peer session's review
                             (refdude, 2026-10-03).
  positions                  `_positions` against core's own
                             `qwen2vl_mrope_position_ids` on a layout with a
                             vision block in the first span and one in the
                             second, cut where the spans are cut, and a plain
                             count when no vision block precedes.
  the causal mask            `_causal_rows` is the new tokens' rows of the
                             square mask core builds, for a pass from the
                             start and for continued ones.
  the span cut               one span per item that carries vision tokens; a
                             label-only item joins the one after it; the cut
                             reads the list alone.
  nothing is kept            the module holds no store and no key function,
                             and the one-node path has no `keep_references`:
                             nothing an earlier run made is reused by a key
                             (2026-10-10; until then this item held the
                             store's budget, eviction and chained key).
  the report's labels        `reference_report.price_references` labels each
                             record with its own label when a sounded video
                             (two labels) comes first.
  the two nodes are          both are in the pack's node list, experimental,
    registered               and the prompt node takes the encode node's type.
                             RED CONTROL: off, neither function is called.

    PYTHONPATH=<ComfyUI root> python bench/check_reference_encode.py
"""
from __future__ import annotations

import asyncio
import hashlib
import importlib
import importlib.util
import inspect
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

#: sha256 of the core layer/block methods `_lm_pass` invokes directly.
#: `Attention.forward` and `TransformerBlock.forward` stay pinned here so any
#: change to list-mode KV handling or in-place layer return fails loudly.
#: `Llama2_.forward` is intentionally NOT source-hashed: core shares it with LLM
#: chat and speculative decoding (`FixedKVState`, DFlash `605df6276`,
#: `graph_owners`), which churn outside conditioning; `small_model_cases` below
#: tests `_lm_pass` directly against live `Llama2_.forward` behavior instead.
PINNED = {
    "Attention.forward": "44cf4bc54bc750b9",
    "TransformerBlock.forward": "71b138c2606ad2a3",
}


#: Largest difference over largest value allowed between the split loop and
#: core's forward on the small model. Reasoned: about twenty times what the
#: review measured (5e-7), and a thousand times under the red control.
SMALL_MODEL_TOL = 1e-5


def small_model_cases(enc, check):
    """The pack's `_encode_span`, `_kept_layer` and `_lm_pass` against core's
    `Llama2_.forward`, on a random model small enough for the CPU."""
    import comfy.ops
    import torch
    from comfy.text_encoders.llama import Llama2_, Qwen3VL_32BConfig
    from comfy.text_encoders.qwen3vl import Qwen3VL

    torch.manual_seed(0)
    hidden, device = 64, torch.device("cpu")
    cfg = Qwen3VL_32BConfig(vocab_size=64, hidden_size=hidden, intermediate_size=96,
                            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2)
    lm = Llama2_(cfg, device="cpu", dtype=torch.float32, ops=comfy.ops.manual_cast).eval()
    for param in lm.parameters():
        if param.ndim > 1:
            torch.nn.init.normal_(param, std=0.2)
        else:
            torch.nn.init.ones_(param)

    class Embedded:                                    # stands in for the clip model's process_tokens
        def __init__(self, embeds, info):
            self.embeds, self.info = embeds, info

        def process_tokens(self, tokens, device):
            return self.embeds, None, None, self.info

    def vision(index, grid_h, grid_w):
        size = (grid_h // 2) * (grid_w // 2)
        return {"type": "image", "index": index, "size": size,
                "extra": {"grid": torch.tensor([[1, grid_h, grid_w]]),
                          "deepstack": [torch.randn(size, hidden) for _ in range(3)]}}

    def run(span_lengths, blocks, prompt, shift=0):
        """`blocks[i]` is span i's vision block as (index in the span, grid h,
        grid w), a list of them for a span that holds several, or None.
        Returns (largest difference over largest value per part, tags
        equal)."""
        starts = [sum(span_lengths[:i]) for i in range(len(span_lengths))]
        total = sum(span_lengths) + prompt
        embeds = torch.randn(1, total, hidden)
        local = [[vision(*one) for one in (b if isinstance(b, list) else [b])] if b else [] for b in blocks]
        whole = [dict(v, index=v["index"] + st) for per_span, st in zip(local, starts) for v in per_span]
        with torch.inference_mode():
            if whole:
                position_ids, visual, deepstack = Qwen3VL.build_image_inputs(None, embeds, whole)
            else:
                position_ids = visual = deepstack = None
            core = lm(None, embeds=embeds.clone(), position_ids=position_ids, embeds_info=whole,
                      visual_pos_masks=visual, deepstack_embeds=deepstack, dtype=torch.float32)[0]
            spans, images = [], []
            for st, n, v in zip(starts, span_lengths, local):
                span = enc._encode_span(Embedded(embeds[:, st:st + n].clone(), v),
                                        lm, [(0, 1.0)], st, images, list(spans), device)
                spans.append(span)
                images = images + [dict(e, index=e["index"] + st) for e in span.images]
            encoded = enc.EncodedReferences(spans=spans, ref_blocks=[], ref_items=[], clip=None, patches=None)
            start = encoded.length
            positions = enc._positions(encoded.images(), start, prompt + shift, device)[:, shift:]
            x, _ = enc._lm_pass(lm, embeds[:, start:].clone(), positions,
                                past=lambda i: enc._kept_layer(spans, i, device), past_len=start, keep=False)
        split = torch.cat([sp.rows for sp in spans] + [x], dim=1)
        cuts = starts + [start, total]
        ratios = [float((core[:, a:b] - split[:, a:b]).abs().max() / core[:, a:b].abs().max())
                  for a, b in zip(cuts, cuts[1:])]
        from comfy.text_encoders.minimax import token_tags_from_embeds_info
        tags = torch.equal(token_tags_from_embeds_info(total, whole),
                           token_tags_from_embeds_info(total, encoded.images()))
        return ratios, tags

    for name, args in (
            ("two vision spans and a prompt", ([11, 11], [(4, 4, 6), (4, 6, 4)], 9)),
            ("a label-only span ahead of a vision span", ([5, 13], [None, (4, 4, 8)], 7)),
            ("a one-token prompt", ([5, 13], [None, (4, 4, 8)], 1)),
            # the second span is a video reference's shape: label and timestamp text, then
            # three vision blocks with text between them
            ("a still's span, then a span of three vision blocks with text between, and a prompt",
             ([11, 26], [(4, 4, 6), [(3, 4, 6), (11, 4, 6), (19, 4, 6)]], 9))):
        ratios, tags = run(*args)
        check(f"{name}: every span and the prompt within the bound, tags equal",
              max(ratios) < SMALL_MODEL_TOL and tags, f"largest {max(ratios):.1e}")
    ratios, _tags = run([11, 11], [(4, 4, 6), (4, 6, 4)], 9, shift=1)
    check("RED CONTROL: prompt positions off by one are far outside the bound",
          ratios[-1] > 100 * SMALL_MODEL_TOL, f"prompt rows {ratios[-1]:.1e}")

    import comfy.model_prefetch as _mp

    def _trace_prefetch(fn):
        orig_make = _mp.make_prefetch_queue
        orig_pop = _mp.prefetch_queue_pop
        trace = {"make": [], "pops": []}

        def spy_make(queue, dev, transformer_options):
            trace["make"].append(dict(transformer_options))
            return orig_make(queue, dev, transformer_options)

        def spy_pop(queue, dev, module, dtype=None, core=None, enable_graph=False,
                    generator=None, malloc_scope=None, malloc_close_scope=False):
            trace["pops"].append((module is not None, bool(enable_graph), malloc_scope, core is not None))
            return orig_pop(queue, dev, module, dtype=dtype, core=core, enable_graph=enable_graph,
                            generator=generator, malloc_scope=malloc_scope,
                            malloc_close_scope=malloc_close_scope)

        _mp.make_prefetch_queue = spy_make
        _mp.prefetch_queue_pop = spy_pop
        try:
            with torch.inference_mode():
                fn()
        finally:
            _mp.make_prefetch_queue = orig_make
            _mp.prefetch_queue_pop = orig_pop
        return trace

    probe_embeds = torch.randn(1, 12, hidden)
    probe_pos = enc._positions([], 0, 12, device)
    core_trace = _trace_prefetch(lambda: lm(None, embeds=probe_embeds.clone(), dtype=torch.float32))
    split_trace = _trace_prefetch(lambda: enc._lm_pass(lm, probe_embeds.clone(), probe_pos, keep=True))
    check("comfy.model_prefetch contract matches Llama2_.forward on conditioning path",
          core_trace == split_trace
          and len(core_trace["make"]) == 1
          and len(core_trace["pops"]) == len(lm.layers) + 1,
          f"core={core_trace} split={split_trace}")
    orig_prefetch_vbars = lm.prefetch_dynamic_vbars
    lm.prefetch_dynamic_vbars = True
    try:
        bad_opts_trace = _trace_prefetch(
            lambda: lm(None, embeds=probe_embeds.clone(), past_key_values=[], dtype=torch.float32)
        )
    finally:
        lm.prefetch_dynamic_vbars = orig_prefetch_vbars

    def _drifted_scope_call():
        q = _mp.make_prefetch_queue(list(lm.layers), torch.device("cpu"), {"prefetch_dynamic_vbars": False})
        _mp.prefetch_queue_pop(q, torch.device("cpu"), lm.layers[0], malloc_scope="step")

    bad_scope_trace = _trace_prefetch(_drifted_scope_call)
    check("RED CONTROL: changed prefetch options or malloc_scope is detected by _trace_prefetch",
          bad_opts_trace["make"] == [{"prefetch_dynamic_vbars": True}]
          and bad_opts_trace != core_trace
          and bad_scope_trace != core_trace)


def release_draw(enc, check, torch) -> None:
    """The release draw and the crop, on a stand-in for the image VAE (no weights: the arithmetic and
    the order of the draws are what is held; the real VAE is `bench/measure`-side work)."""

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = torch.nn.Linear(1, 1)
            self.register_buffer("latents_mean", torch.linspace(-1.0, 1.0, 24))
            self.register_buffer("latents_std", torch.linspace(0.5, 2.0, 24))

        def _normalize_pixels(self, x):
            return x

        def _adaptive_encode(self, x):          # [B, 3, 1, H, W] -> moments on H/16 x W/16 cells
            cells = torch.nn.functional.avg_pool2d(x[:, :, 0], 16).mean(1, keepdim=True)
            mean = cells.repeat(1, 24, 1, 1) + torch.arange(24.0).view(1, 24, 1, 1)
            return torch.cat([mean, torch.full_like(mean, -2.0)], dim=1).unsqueeze(2)

        def encode(self, x, device=None):
            return "the sample"

    class VAE:
        def __init__(self):
            self.first_stage_model = Model()

        def encode(self, pixels):                # core's call shape: [B, H, W, C] in, the model's encode out
            return self.first_stage_model.encode(pixels.movedim(-1, 1).unsqueeze(2))

    vae = VAE()
    model = vae.first_stage_model
    wrapper = lambda x, device=None: "the wrapper"   # noqa: E731  (what MiniMaxH3VAEPrecision leaves on the instance)
    model.encode = wrapper
    picture = torch.rand(1, 1083, 1050, 3)
    low, high = enc.H3_IMAGE_VAE_MIN_SHORT_EDGE, enc.H3_IMAGE_VAE_MAX_SHORT_EDGE
    cut = enc._prepare_h3_image_ref(picture, low, high, in_bounds_align="crop_32", crop_grid=enc.H3_IMAGE_VAE_CELL)
    check("crop_32 cuts the VAE's copy to its 16-pixel cell from the top left and resamples nothing",
          torch.equal(cut, picture[:, :1072, :1040, :]), f"{tuple(cut.shape)}")
    whole = enc._prepare_h3_image_ref(picture, low, high, in_bounds_align="crop_32")
    check("the text encoder's copy of an in-bounds picture is left whole", torch.equal(whole, picture))
    outside = enc._prepare_h3_image_ref(torch.rand(1, 600, 900, 3), low, high, in_bounds_align="crop_32",
                                        crop_grid=enc.H3_IMAGE_VAE_CELL)
    check("a picture under the bound is scaled up to it on the 32 grid, crop or not",
          tuple(outside.shape) == (1, 1024, 1536, 3), f"{tuple(outside.shape)}")

    with enc._vae_returns_moments(vae):
        moments = vae.encode(cut)
    check("moments come back on the uncropped cells, and the instance's own encode is put back",
          tuple(moments.shape) == (1, 48, 1, 67, 65) and model.__dict__.get("encode") is wrapper,
          f"{tuple(moments.shape)}")
    del model.encode
    with enc._vae_returns_moments(vae):
        pass
    check("with nothing on the instance, the class's encode is what is left", "encode" not in model.__dict__)
    try:
        with enc._vae_returns_moments(type("V", (), {"first_stage_model": torch.nn.Linear(1, 1)})()):
            pass
        refused = False
    except ValueError:
        refused = True
    check("RED CONTROL: a VAE that does not expose its moments is refused", refused)

    block = {"kind": "image", "moments": moments, "latent_h": 66, "latent_w": 64,
             "latents_mean": model.latents_mean, "latents_std": model.latents_std}
    canvas = (128, 96)
    a = enc.sample_release_references([block], 1234, canvas)[0]
    gen = torch.Generator("cpu").manual_seed(1234)
    torch.randn(1, 24, 1, *canvas, generator=gen)
    torch.randn(1, 24, 1, 66, 64, generator=gen)
    mean, logvar = moments.chunk(2, dim=1)
    raw = torch.addcmul(mean, torch.exp(0.5 * logvar), torch.randn(mean.shape, generator=gen))
    shape = (1, -1, 1, 1, 1)
    want = (raw.to(torch.float16).to(torch.float32)[..., :66, :64] - model.latents_mean.view(shape)) / model.latents_std.view(shape)
    check("the release draw is the third draw at the seed (after target and anchor), fp16-rounded, cut even, normalized",
          torch.equal(a["latent"], want) and (a["latent_h"], a["latent_w"]) == (66, 64))
    unrounded = (raw[..., :66, :64] - model.latents_mean.view(shape)) / model.latents_std.view(shape)
    check("RED CONTROL: without the fp16 rounding the latent is a different one", not torch.equal(a["latent"], unrounded))
    check("another seed, another latent; another canvas moves the stream too",
          not torch.equal(a["latent"], enc.sample_release_references([block], 1235, canvas)[0]["latent"])
          and not torch.equal(a["latent"], enc.sample_release_references([block], 1234, (128, 128))[0]["latent"]))
    two = enc.sample_release_references([block, block], 1234, canvas)
    check("two references of one shape do not share a draw", not torch.equal(two[0]["latent"], two[1]["latent"]))


def qwen_copy_grid(enc, check, torch) -> None:
    """Off-grid Qwen copies snap with 8-bit bicubic to match Qwen2VLImageProcessorFast."""
    from comfy.text_encoders.qwen_vl import process_qwen2vl_images
    from PIL import Image
    from transformers import AutoImageProcessor

    cfg = json.loads((REPO / "vendor_config" / "preprocessor_config.json").read_text())
    check("Qwen preprocessor grid and pixel bounds match vendor_config/preprocessor_config.json",
          enc.H3_IMAGE_QWEN_GRID == cfg["patch_size"] * cfg["merge_size"]
          and enc.H3_IMAGE_QWEN_MIN_PIXELS == cfg["size"]["shortest_edge"]
          and enc.H3_IMAGE_QWEN_MAX_PIXELS == cfg["size"]["longest_edge"])

    on_grid = torch.rand(1, 1024, 1536, 3)
    check("already on the 32-px grid: _snap_h3_image_qwen_grid leaves float32 pixels bitwise untouched",
          torch.equal(enc._snap_h3_image_qwen_grid(on_grid), on_grid))

    arr = torch.randint(0, 256, (1024, 1500, 3), generator=torch.Generator("cpu").manual_seed(7), dtype=torch.uint8)
    pil_img = Image.fromarray(arr.numpy())
    off_grid = arr.float().div(255.0).unsqueeze(0)
    raw_qwen = enc._prepare_h3_image_ref(off_grid, 1024, 1024, in_bounds_align="crop_32", crop_grid_32=False)
    snapped = enc._snap_h3_image_qwen_grid(raw_qwen)
    check("an off-grid 1024x1500 Qwen copy stays untouched in _prepare_h3_image_ref and snaps to 1024x1504",
          tuple(raw_qwen.shape) == (1, 1024, 1500, 3) and tuple(snapped.shape) == (1, 1024, 1504, 3),
          f"raw={tuple(raw_qwen.shape)} snapped={tuple(snapped.shape)}")

    mean, std = cfg["image_mean"], cfg["image_std"]
    kw = dict(
        min_pixels=cfg["size"]["shortest_edge"],
        max_pixels=cfg["size"]["longest_edge"],
        patch_size=cfg["patch_size"],
        temporal_patch_size=cfg["temporal_patch_size"],
        merge_size=cfg["merge_size"],
        image_mean=mean,
        image_std=std,
    )
    hf_out = AutoImageProcessor.from_pretrained(
        str(REPO / "vendor_config"), local_files_only=True
    )(images=pil_img, return_tensors="pt")
    hf, hf_grid = hf_out["pixel_values"], hf_out["image_grid_thw"]
    got, got_grid = process_qwen2vl_images(snapped, **kw)
    diff = (got - hf).abs().max().item()
    check("snapped Qwen copy matches Qwen2VLImageProcessorFast within 1e-6",
          tuple(got.shape) == tuple(hf.shape) and torch.equal(got_grid, hf_grid) and diff < 1e-6,
          f"max_abs={diff:.2e}")

    bilinear, _ = process_qwen2vl_images(raw_qwen, **kw)
    bilinear_diff = (bilinear - hf).abs().max().item()
    check("RED CONTROL: without _snap_h3_image_qwen_grid, core bilinear drifts from HF processor by > 0.1",
          bilinear_diff > 0.1, f"max_abs={bilinear_diff:.4f}")


def load_pack():
    from _lib import bootstrap
    # The ComfyUI root, which this check used to need from PYTHONPATH, and
    # core's CPU path when no card is visible (unchanged: the same rule).
    bootstrap(front=False)
    spec = importlib.util.spec_from_file_location(
        "h3x", REPO / "__init__.py", submodule_search_locations=[str(REPO)])
    module = importlib.util.module_from_spec(spec)
    sys.modules["h3x"] = module
    spec.loader.exec_module(module)
    return importlib.import_module("h3x.reference_encode")


def main() -> int:
    import torch
    enc = load_pack()
    failures = []

    def check(name, ok, detail=""):
        print(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f"   {detail}" if detail else ""))
        if not ok:
            failures.append(name)

    print("the copied loop's source:")
    import comfy.text_encoders.llama as llama
    for name, pinned in PINNED.items():
        cls, fn = name.split(".")
        got = hashlib.sha256(inspect.getsource(getattr(getattr(llama, cls), fn)).encode()).hexdigest()[:16]
        check(f"{name} is the source the copy was made from", got == pinned,
              "" if got == pinned else f"now {got}, pinned {pinned}: re-read it, re-run "
              "bench/measure_reference_split.py, then move the pin")

    print("\nthe loop against core on a small random model:")
    small_model_cases(enc, check)

    print("\npositions:")
    from comfy.text_encoders.qwen_vl import qwen2vl_mrope_position_ids
    grid_a, grid_b = torch.tensor([[1, 8, 12]]), torch.tensor([[1, 6, 4]])
    images = [{"type": "image", "index": 5, "size": 24, "extra": {"grid": grid_a}},
              {"type": "image", "index": 37, "size": 6, "extra": {"grid": grid_b}}]
    total, cut_a, cut_b = 60, 30, 44                   # span one, span two, then the prompt
    whole = qwen2vl_mrope_position_ids(images, total, "cpu")
    first = enc._positions(images[:1], 0, cut_a, "cpu")
    second = enc._positions(images, cut_a, cut_b - cut_a, "cpu")
    prompt = enc._positions(images, cut_b, total - cut_b, "cpu")
    check("three cuts of the sequence carry core's positions",
          torch.equal(torch.cat([first, second, prompt], dim=1), whole),
          f"{tuple(whole.shape)}")
    plain = enc._positions([], 7, 5, "cpu")
    check("no vision block ahead: a plain count from the start offset",
          torch.equal(plain, torch.arange(7, 12).unsqueeze(0)))

    print("\nthe causal mask:")
    for seq, past in ((7, 0), (5, 11), (1, 9)):
        total = past + seq
        square = torch.empty(total, total).fill_(torch.finfo(torch.float32).min / 4).triu_(1)
        check(f"{seq} new tokens on {past} kept: the rows of core's square mask",
              torch.equal(enc._causal_rows(seq, past, torch.float32, "cpu"), square[past:]))

    print("\nthe span cut:")
    kinds = lambda *k: [{"type": t} for t in k]        # noqa: E731
    check("a still, a sounded video, a still: three spans, the soundtrack's label with its video",
          enc.span_groups(kinds("image", "audio", "video", "image")) == [[0], [1, 2], [3]])
    check("trailing audio references form a last span of their own",
          enc.span_groups(kinds("image", "audio", "audio")) == [[0], [1, 2]])

    print("\nnothing is kept between runs:")
    rc = importlib.import_module("h3x.reference_conditioning")
    check("the module holds no store and no key function",
          not any(hasattr(enc, name) for name in ("STORE", "_Store", "span_key", "STORE_BYTES")))
    check("the one-node path has no keep_references",
          all(i.id != "keep_references" for i in rc.MiniMaxH3ReferenceConditioning.define_schema().inputs))

    print("\nthe report's labels:")
    rc_ = importlib.import_module("h3x.reference_conditioning")
    report = importlib.import_module("h3x.reference_report")
    sound = {"waveform": torch.zeros(1, 2, 48000), "sample_rate": 48000}
    records = (rc_.RuntimeVideoReference(frames=torch.rand(24, 64, 96, 3), loaded_fps=24.0, soundtrack=sound),
               rc_.RuntimeImageReference(image=torch.rand(1, 64, 96, 3), size_policy="match"))
    priced = report.price_references(records, 96, 64, 5)
    got = [getattr(item, "label", None) for item in getattr(priced, "items", [])]
    check("a still after a sounded video is <Picture 1>, not the video's label",
          got == ["<Video 1>", "<Picture 1>"], f"{got}")

    print("\nthe two nodes:")
    nodes = importlib.import_module("h3x.nodes")
    # the list get_node_list() returns, not nodes.py's text: the import line names them too,
    # and a text match broke when the list was regrouped one node per line (2026-12)
    node_list = asyncio.run(nodes.H3ExplorationsExtension().get_node_list())
    check("both are in the pack's node list",
          enc.MiniMaxH3EncodeReferences in node_list and enc.MiniMaxH3PromptOnReferences in node_list)
    a, b = enc.MiniMaxH3EncodeReferences.define_schema(), enc.MiniMaxH3PromptOnReferences.define_schema()
    check("both are marked experimental", bool(a.is_experimental and b.is_experimental))
    out_type = a.outputs[0].io_type if hasattr(a.outputs[0], "io_type") else getattr(a.outputs[0], "get_io_type", lambda: None)()
    in_types = [getattr(i, "io_type", None) or getattr(i, "get_io_type", lambda: None)() for i in b.inputs]
    check("the prompt node takes the encode node's output type",
          out_type is not None and out_type in in_types, f"{out_type}")

    print("\nthe two H3-Image reference nodes:")
    check("both H3-Image reference nodes are in the pack's node list",
          enc.MiniMaxH3EncodeImageReferences in node_list and enc.MiniMaxH3PromptOnImageReferences in node_list)
    ia, ib = enc.MiniMaxH3EncodeImageReferences.define_schema(), enc.MiniMaxH3PromptOnImageReferences.define_schema()
    check("both H3-Image reference nodes are marked experimental", bool(ia.is_experimental and ib.is_experimental))
    i_out_type = ia.outputs[0].io_type if hasattr(ia.outputs[0], "io_type") else getattr(ia.outputs[0], "get_io_type", lambda: None)()
    i_in_types = [getattr(i, "io_type", None) or getattr(i, "get_io_type", lambda: None)() for i in ib.inputs]
    check("MiniMaxH3PromptOnImageReferences takes MiniMaxH3EncodeImageReferences's output type",
          i_out_type is not None and i_out_type in i_in_types, f"{i_out_type}")
    ia_inputs = {i.id: i for i in ia.inputs}
    check("MiniMaxH3EncodeImageReferences exposes qwen/vae short-edge bounds (up to 8192), in_bounds_align, and use_vae",
          {"qwen_short_edge", "vae_min_short_edge", "vae_max_short_edge", "in_bounds_align", "use_vae"} <= set(ia_inputs)
          and getattr(ia_inputs["vae_max_short_edge"], "max", None) == 8192
          and list(getattr(ia_inputs["in_bounds_align"], "options", ())) == ["resize_32", "crop_32"])
    check("reference_latent precedes only codec_pruning, prompt node ends with optional noise + clip, and the defaults are the release's",
          [i.id for i in ia.inputs[-2:]] == ["reference_latent", "codec_pruning"]
          and getattr(ia_inputs["reference_latent"], "default", None) == "release"
          and getattr(ia_inputs["in_bounds_align"], "default", None) == "crop_32"
          and list(getattr(ia_inputs["reference_latent"], "options", ())) == ["core", "release"]
          and [i.id for i in ib.inputs] == ["encoded_references", "prompt", "noise", "clip"]
          and bool(getattr(ib.inputs[-2], "optional", False))
          and bool(getattr(ib.inputs[-1], "optional", False)),
          f"{[i.id for i in ia.inputs][-2:]}, {[i.id for i in ib.inputs]}")
    release_draw(enc, check, torch)
    qwen_copy_grid(enc, check, torch)

    print()
    if failures:
        print(f"FAILED: {len(failures)} case(s): {', '.join(failures)}")
        return 1
    print("all cases passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())

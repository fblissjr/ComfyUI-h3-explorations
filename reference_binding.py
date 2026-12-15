"""How strongly the prompt's words read one reference (`MiniMaxH3ReferenceBinding`).

H3 packs every reference into the one sequence twice: as VAE rows
(`ref_img`), and as the vision tokens the text encoder put inside the prompt.
Nothing in the model weighs one reference against another. This node sets how
much of their attention the **prompt's word rows** give one reference, on
either body or both.

**Where the idea comes from.** RAMP (`WASasquatch/ramp-comfyui`, MIT;
`coderef/ramp-comfyui`, `anchors.py::build_bias`). Its claim is that a
reference gets in through the words that name it as well as through the
generated rows' own attention to it: with the generated rows' attention turned
well down and the word link kept, its README says the character still comes in
nearly whole. RAMP calls the knob `binding` and the body choice `body`. The row
bookkeeping here follows its `reference_groups`, and the share rule its
`merge_weights`; the attention itself is this pack's
`steering/lse_surgery.py::lse_attention_bhnd`.

**What is not here.** RAMP's `strength`, the generated rows' own attention to
a reference. That needs every target row's attention with its log-sum-exp on
every block, which is a second full attention; this node touches the prompt's
rows only, a few percent of the sequence. So this node is RAMP's second knob
without its first, and with the generated rows still reading a reference at
full strength the word link is not the only way in. The renders and what they
showed are in `docs/upstream/sweeps/2026-12-15.md`. **Owner, 2026-12-15:** no
difference seen with the link to any of three references cut.

**How it is applied.** A model wrapper keeps the call's token tags and puts an
`optimized_attention_override` around whatever attention the model runs. On a
block's attention the override reads Q, K and V, and for the prompt's word
rows alone computes attention over each key group apart: the other keys, in
runs of `KEY_CHUNK`, and each bound reference's keys. A group's log-sum-exp gives the share the rows
would have given it; `merge_weights` turns the shares into weights; the
weighted sum replaces those rows of the main attention's output. Nothing is
masked and nothing is subtracted, so 0.0 is exact.

**Which rows.** Prompt word rows are the text rows the encoder did not tag as
vision (`text_token_tags`, 0 on vision tokens). A reference's VAE rows are a
`ref_img` segment of the packed layout, pictures and videos told apart by
`h3_layout.video_reference_spans`. Its vision tokens are runs of vision-tagged
text rows, in reference order: one run for a picture, and for a video one per
pair of the frames the encoder samples
(`comfy/text_encoders/minimax.py::MiniMaxH3Tokenizer`).

**Limits.** References are counted among those with VAE rows, so a reference
whose append node has `use_vae` off shifts the numbering; when the vision runs
do not add up to what the rows imply, the vision tokens are left alone and the
node says so once. It acts through ComfyUI's attention hook, so it does
nothing under an attention that never calls the hook (core's
`BlockSparseAttention`). Wired after `MiniMaxH3Sol` over core's
`ModelAttentionBackend` it ran on every block of the model call it reports
(the server's `[h3] reference binding:` line). That line is written once, for
the first call it acts on; that later calls go the same way is read from the
code, since the override sits outside whatever Sol does with a call.
"""

from __future__ import annotations

import functools
import logging
import math

import torch
from comfy_api.latest import io

import comfy.patcher_extension

try:
    from . import h3_layout as _h3layout
    from .steering import hooks as _steer_hooks
    from .steering import lse_surgery as _lse
except ImportError:
    import h3_layout as _h3layout
    from steering import hooks as _steer_hooks
    from steering import lse_surgery as _lse

log = logging.getLogger(__name__)

WRAPPER_KEY = "minimax_h3_reference_binding"
RT_KEY = "_h3_reference_binding_rt"
SPECS_KEY = "h3_reference_binding"
REFERENCES = ("Picture", "Video")
BODIES = ("both", "latent", "vision")
#: Pixel frames one latent step of the video VAE holds, by its place in a
#: 17-frame clip (`docs/core/h3_fundamentals.md` section 2).
FRAMES_PER_LATENT_STEP = (1, 4, 4, 4, 4)
#: The encoder samples a reference video every this many frames and feeds the
#: samples in pairs, one vision block a pair.
QWEN_FRAME_STRIDE = 12
#: Most keys one side-attention call reads. The keys outside the bound
#: references are nearly the whole sequence; read as one group they would be
#: copied whole, K and V, on every block. Read in runs of this many they are
#: views, and the partition is as exact with ten groups as with one.
KEY_CHUNK = 16384
#: Where the side attention cannot use the flash kernel (not CUDA half
#: precision), the most bytes one call's score matrix may take.
EXACT_SCORE_BYTES = 256 << 20


def video_vision_runs(latent_t):
    """Vision blocks the encoder writes for a reference video of `latent_t` steps."""
    frames = sum(FRAMES_PER_LATENT_STEP[k % 5] for k in range(int(latent_t)))
    sampled = -(-frames // QWEN_FRAME_STRIDE)
    return -(-sampled // 2)


def vision_runs(tags, text_len):
    """[(start, stop)] of each run of vision-tagged rows in the text span."""
    if tags is None:
        return []
    values = tags.reshape(-1)[:text_len].tolist()
    runs, start = [], None
    for i, value in enumerate(values):
        if value == 0 and start is None:
            start = i
        elif value != 0 and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(values)))
    return runs


def word_rows(tags, text_len):
    """The text rows that are prompt words: every one not tagged as vision."""
    if tags is None:
        return torch.arange(text_len)
    flat = tags.reshape(-1)[:text_len]
    keep = torch.ones(text_len, dtype=torch.bool)
    keep[:flat.shape[0]] = flat.cpu() != 0
    return keep.nonzero().flatten()


def reference_groups(segments, video_spans, position_ids, tags):
    """`{(kind, n): {"latent": [(a, b)], "vision": [(a, b)]}}` in the numbering
    of `<Picture n>` and `<Video n>`, and whether the vision runs added up."""
    text = next(((a, b) for a, b, kind in segments if kind == "text"), None)
    text_len = (text[1] - text[0]) if text else 0
    groups, expected = {}, []
    counts = {"Picture": 0, "Video": 0}
    for a, b, kind in segments:
        if kind != "ref_img":
            continue
        if (a, b) in video_spans:
            counts["Video"] += 1
            key = ("Video", counts["Video"])
            latent_t = int(position_ids[a:b, 0].unique().numel()) if position_ids is not None else 0
            expected.append((key, video_vision_runs(latent_t)))
        else:
            counts["Picture"] += 1
            key = ("Picture", counts["Picture"])
            expected.append((key, 1))
        groups[key] = {"latent": [(a, b)], "vision": []}
    runs = vision_runs(tags, text_len)
    vision_ok = bool(expected) and len(runs) == sum(n for _, n in expected)
    if vision_ok:
        i = 0
        for key, n in expected:
            groups[key]["vision"] = runs[i:i + n]
            i += n
    return groups, vision_ok


def merge_weights(lse, log_m):
    """Mixing weights `[G, ...]` from each group's log-sum-exp and log gain.

    The keys outside the bound references are groups at gain 1. A group at a
    gain below 1 gets that gain times the share it would have had, and the
    rest of the mass goes to the others in proportion to gain times share; a
    gain above 1 acts as a logit bias. With every gain at 1 the weights are
    the shares, which is plain attention."""
    lse = lse.to(torch.float32)
    log_m = log_m.to(device=lse.device, dtype=torch.float32).view(-1, *([1] * (lse.ndim - 1)))
    weighted = torch.softmax(lse, dim=0) * log_m.exp()
    held = torch.where(log_m < 0, weighted, torch.zeros_like(weighted))
    free = weighted - held
    free_total = free.sum(0, keepdim=True)
    room = (1.0 - held.sum(0, keepdim=True)).clamp_min(0.0)
    tiny = torch.finfo(torch.float32).tiny
    spread = held + free * (room / free_total.clamp_min(tiny))
    only_held = held / held.sum(0, keepdim=True).clamp_min(tiny)
    return torch.where(free_total > 0, spread, only_held)


def free_spans(taken, chunk=KEY_CHUNK):
    """[(a, b)] covering every row `taken` leaves out, no span over `chunk` rows."""
    flat = (~taken).to(torch.int8)
    edges = torch.diff(flat, prepend=flat.new_zeros(1), append=flat.new_zeros(1))
    starts = (edges == 1).nonzero().flatten().tolist()
    stops = (edges == -1).nonzero().flatten().tolist()
    spans = []
    for a, b in zip(starts, stops):
        for c in range(a, b, chunk):
            spans.append((c, min(b, c + chunk)))
    return spans


def build_plan(segments, video_spans, position_ids, tags, specs, say=None):
    """What one layout needs: the word rows, each bound group's key rows and
    log gain, and the spans of every other key. None when nothing applies."""
    say = say or (lambda *a: None)
    text = next(((a, b) for a, b, kind in segments if kind == "text"), None)
    if text is None:
        return None
    seq_len = segments[-1][1]
    groups, vision_ok = reference_groups(segments, video_spans, position_ids, tags)
    bound, said = [], []
    taken = torch.zeros(seq_len, dtype=torch.bool)
    for spec in specs:
        if spec["binding"] == 1.0:
            continue
        group = groups.get((spec["reference"], spec["index"]))
        if group is None:
            say(("missing", spec["reference"], spec["index"]),
                "[h3] reference binding: no <%s %d> with VAE rows in this render; left alone",
                spec["reference"], spec["index"])
            continue
        spans = []
        if spec["body"] in ("both", "latent"):
            spans += group["latent"]
        if spec["body"] in ("both", "vision"):
            if vision_ok:
                spans += [(text[0] + a, text[0] + b) for a, b in group["vision"]]
            else:
                say("vision", "[h3] reference binding: the prompt's vision runs do not add up to "
                              "the references with VAE rows, so vision tokens are left alone")
        mask = torch.zeros(seq_len, dtype=torch.bool)
        for a, b in spans:
            mask[a:b] = True
        mask &= ~taken
        if not bool(mask.any()):
            continue
        taken |= mask
        log_m = -math.inf if spec["binding"] <= 0.0 else math.log(spec["binding"])
        bound.append((mask.nonzero().flatten(), log_m))
        said.append(f"<{spec['reference']} {spec['index']}> {spec['body']} at {spec['binding']:g} "
                    f"({int(mask.sum())} key rows)")
    if not bound:
        return None
    rows = word_rows(tags, text[1] - text[0]) + text[0]
    if rows.numel() == 0:
        return None
    return {"rows": rows, "other": free_spans(taken), "bound": bound, "seq_len": seq_len,
            "what": f"{', '.join(said)}; {int(rows.numel())} word rows of {seq_len}"}


def bound_attention(q, k, v, plan, scale=None, backend="flash"):
    """Attention of the plan's word rows, `[B, H, rows, D]`, with each bound
    group at its gain. `q`, `k`, `v` are `[B, H, S, D]`."""
    dev = q.device
    q_rows = q.index_select(2, plan["rows"].to(dev))
    outs, lses, gains = [], [], []
    spans = plan["other"]
    if not (dev.type == "cuda" and q.dtype in (torch.bfloat16, torch.float16)):
        # `lse_attention_bhnd` has no flash kernel here and builds the score
        # matrix whole, rows by keys in float32 for every head: keep it small.
        per_key = 4 * int(q_rows.shape[0]) * int(q_rows.shape[1]) * int(q_rows.shape[2])
        limit = max(1, EXACT_SCORE_BYTES // max(per_key, 1))
        spans = [(c, min(b, c + limit)) for a, b in spans for c in range(a, b, limit)]
    for a, b in spans:                  # every key outside the bound references, at gain 1
        o, lse = _lse.lse_attention_bhnd(q_rows, k[:, :, a:b], v[:, :, a:b],
                                         backend=backend, scale=scale, allow_sage=False)
        outs.append(o)
        lses.append(lse)
        gains.append(0.0)
    for idx, log_m in plan["bound"]:
        if log_m == -math.inf:
            continue                    # a cut group takes no mass: its keys are never read
        idx = idx.to(dev)
        o, lse = _lse.lse_attention_bhnd(q_rows, k.index_select(2, idx), v.index_select(2, idx),
                                         backend=backend, scale=scale, allow_sage=False)
        outs.append(o)
        lses.append(lse)
        gains.append(log_m)
    if not outs:
        return None                     # every key is a cut reference: leave the rows alone
    if len(outs) == 1:
        return outs[0]
    w = merge_weights(torch.stack(lses), torch.tensor(gains))
    out = torch.zeros_like(outs[0], dtype=torch.float32)
    for g, o in enumerate(outs):
        out.addcmul_(o.to(torch.float32), w[g].unsqueeze(-1))
    return out.to(outs[0].dtype)


def splice(out_main, rows, side, heads, skip_output_reshape):
    """Write `side` (`[B, H, rows, D]`) over `rows` of the main attention's output."""
    rows = rows.to(out_main.device)
    if skip_output_reshape:             # [B, H, S, D]
        out_main.index_copy_(2, rows, side.to(out_main.dtype))
    else:                               # [B, S, H * D]
        b, _, n, d = side.shape
        out_main.index_copy_(1, rows, side.transpose(1, 2).reshape(b, n, heads * d).to(out_main.dtype))
    return out_main


class _Runtime:
    """One model call's state: the specs, the call's token tags, a plan per layout."""

    def __init__(self, specs, tags, said):
        self.specs = specs
        self.blocks = 0
        self.what = ""
        self._plans = {}
        self._said = said
        if tags is not None and tags.ndim > 1:
            if tags.shape[0] > 1 and not bool((tags == tags[:1]).all()):
                self.say("batch", "[h3] reference binding: this call batches prompts whose vision "
                                  "tokens sit in different places; the first prompt's are used")
            tags = tags[0]
        self.tags = tags

    def say(self, key, msg, *args):
        if key not in self._said:
            self._said.add(key)
            log.info(msg, *args)

    def side(self, q, k, v, options):
        """`(rows, output)` for this block's word rows, or None."""
        seq_len = int(q.shape[2])
        if int(k.shape[2]) != seq_len or _h3layout.block_index(options, seq_len) is None:
            return None
        layout = _h3layout.layout_for(options, seq_len)
        key = id(layout)
        if key not in self._plans:
            self._plans[key] = build_plan(
                _h3layout.segments(options, seq_len),
                _h3layout.video_reference_spans(options, seq_len),
                getattr(layout, "position_ids", None), self.tags, self.specs, self.say)
        plan = self._plans[key]
        if plan is None:
            return None
        out = bound_attention(q, k, v, plan)
        if out is None:
            return None
        self.blocks += 1
        self.what = plan["what"]
        return plan["rows"], out


def make_override(previous=None):
    """An `optimized_attention_override` that hands the call to `previous` and
    then rewrites the prompt's word rows."""

    def override(func, q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False,
                 skip_output_reshape=False, **kwargs):
        options = kwargs.get("transformer_options")

        def passthrough(q_u, k_u, v_u):
            if not torch.is_tensor(q_u):
                if previous is not None and getattr(previous, "container_function", None) is not None:
                    return previous.container_function(
                        q_u, k_u, v_u, heads, mask=mask, attn_precision=attn_precision,
                        skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)
                q_u, k_u, v_u = q_u.take(), k_u.take(), v_u.take()
            target = func if previous is None else functools.partial(previous, func)
            return target(q_u, k_u, v_u, heads, mask=mask, attn_precision=attn_precision,
                          skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)

        rt = options.get(RT_KEY) if isinstance(options, dict) else None
        if rt is None or not skip_reshape or mask is not None:
            return passthrough(q, k, v)
        q_p = q if torch.is_tensor(q) else q.peek()
        k_p = k if torch.is_tensor(k) else k.peek()
        v_p = v if torch.is_tensor(v) else v.peek()
        if q_p.ndim != 4 or k_p.ndim != 4 or v_p.ndim != 4:
            del q_p, k_p, v_p
            return passthrough(q, k, v)
        with _steer_hooks.pause_malloc_graph_ctx(), torch.no_grad():
            side = rt.side(q_p, k_p, v_p, options)
        del q_p, k_p, v_p
        out_main = passthrough(q, k, v)
        if side is not None:
            with _steer_hooks.pause_malloc_graph_ctx(), torch.no_grad():
                splice(out_main, side[0], side[1], heads, bool(skip_output_reshape))
        return out_main

    if getattr(previous, "container_function", None) is not None:
        override.container_function = functools.partial(override, None)
    override.h3_reference_binding_override = True
    override.h3_previous = previous
    return override


def make_wrapper(specs):
    """One wrapper for every chained node: each spec keeps its own step window."""
    said = set()

    def wrapper(executor, x, timestep, context, transformer_options={}, **kwargs):
        active = tuple(s for s in specs if _steer_hooks.step_in_window(
            transformer_options, timestep, s["start"], s["end"]))
        if not active:
            return executor(x, timestep, context, transformer_options, **kwargs)
        payload = kwargs.get("minimax_payload") or {}
        rt = _Runtime(active, payload.get("text_token_tags"), said)
        call_to = dict(transformer_options)
        call_to[RT_KEY] = rt
        previous = call_to.get("optimized_attention_override")
        if not getattr(previous, "h3_reference_binding_override", False):
            call_to["optimized_attention_override"] = make_override(previous)
        out = executor(x, timestep, context, call_to, **kwargs)
        if rt.blocks and "ran" not in said:
            said.add("ran")
            log.info("[h3] reference binding: %s, on %d block call(s) of this model call",
                     rt.what, rt.blocks)
        return out

    return wrapper


class MiniMaxH3ReferenceBinding(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3ReferenceBinding",
            display_name="MiniMax H3 Reference Binding",
            category="MiniMax H3/steering",
            is_experimental=True,
            description=(
                "Sets how much of their attention the prompt's words give one reference: the "
                "binding knob of RAMP (WASasquatch/ramp-comfyui) on this pack's attention, without "
                "RAMP's strength on the generated rows. Chain one node per reference. Wire it after "
                "MiniMaxH3Sol; it does nothing under core's BlockSparseAttention. First test, one scene: at 0.0 "
                "on each of three references the render did not visibly change "
                "(docs/upstream/sweeps/2026-12-15.md), and the owner saw no difference either."),
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input("reference", options=list(REFERENCES), default="Picture",
                               tooltip="The kind of reference, as the prompt tags it: <Picture N> or "
                                       "<Video N>."),
                io.Int.Input("index", default=1, min=1, max=16,
                             tooltip="N in <Picture N> or <Video N>. Counted among the references "
                                     "that carry VAE rows."),
                io.Float.Input("binding", default=1.0, min=0.0, max=4.0, step=0.05,
                               tooltip="How strongly the prompt's words read this reference. 1.0 "
                                       "leaves the model as it is. 0.0 cuts the link. Below 1.0 the "
                                       "words give it that fraction of the attention they would "
                                       "have; above 1.0 it is a boost."),
                io.Combo.Input("body", options=list(BODIES), default="both",
                               tooltip="Which copy of the reference the binding applies to: its VAE "
                                       "rows (latent), the vision tokens the text encoder put in the "
                                       "prompt (vision), or both."),
                io.Float.Input("start_percent", default=0.0, min=0.0, max=1.0, step=0.01,
                               tooltip="Applies from this fraction of the sampler's steps."),
                io.Float.Input("end_percent", default=1.0, min=0.0, max=1.0, step=0.01,
                               tooltip="Applies until this fraction of the sampler's steps."),
            ],
            outputs=[io.Model.Output(display_name="model")],
        )

    @classmethod
    def execute(cls, model, reference, index, binding, body, start_percent, end_percent) -> io.NodeOutput:
        if reference not in REFERENCES:
            raise ValueError(f"reference must be one of {REFERENCES}, got {reference!r}")
        if body not in BODIES:
            raise ValueError(f"body must be one of {BODIES}, got {body!r}")
        if not start_percent < end_percent:
            raise ValueError(f"start_percent {start_percent} must be below end_percent {end_percent}")
        spec = {"reference": str(reference), "index": int(index), "binding": float(binding),
                "body": str(body), "start": float(start_percent), "end": float(end_percent)}
        m = model.clone()
        to = m.model_options["transformer_options"] = m.model_options.get("transformer_options", {}).copy()
        # Chained nodes add up: one wrapper carries every spec. Two specs that
        # name the same rows do not stack; the earlier node keeps them.
        to[SPECS_KEY] = tuple(to.get(SPECS_KEY, ())) + (spec,)
        m.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY)
        m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY,
                               make_wrapper(to[SPECS_KEY]))
        return io.NodeOutput(m)

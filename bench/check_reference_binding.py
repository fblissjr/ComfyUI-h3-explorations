#!/usr/bin/env python3
"""`MiniMaxH3ReferenceBinding` scales exactly the attention it says it scales.

`reference_binding.py` rewrites the attention output of the prompt's word rows
so that one reference's keys take a set share. Each claim is checked against
attention written out here with an explicit softmax, on random Q, K and V:

    1.0   the partition into key groups is the plain attention
    0.0   the reference's keys are gone: attention over the other keys alone
    0.5   the rows give the reference half the mass they would have given it,
          and the other keys keep their own proportions
    2.0   a logit bias of log 2 on the reference's keys

The mass a row gives a key group is read by running the same attention with V
replaced by the group's indicator. **Control:** at 0.5 a plain logit bias, the
obvious wrong rule, must leave a different mass, or the 0.5 case is not telling
the two rules apart.

The row bookkeeping runs on core's real `PackedLayout` with two pictures and a
sounded video: `<Picture N>` and `<Video N>` must land on the layout's own
`ref_img` segments, the vision runs must be dealt out in reference order, and
a prompt whose vision runs do not add up must leave the vision tokens alone.
The override is run over a stand-in attention: the word rows change and no
other row does. **And the whole node runs through core's own forward**, on a
small real `MiniMaxH3Model` with two picture references: the wrapper has to
reach the hook on every block, 0.0 has to equal a model whose attention has
those row and key pairs masked out by an explicit softmax, and 1.0 has to be
the unpatched model bit for bit. The stand-in case cannot see a hook that
core never calls; this one can. The keys outside the reference are read in short runs
here (`free_spans(chunk=7)`), so every case above is also the case that the
partition does not depend on how those keys are cut up.

No card, no model file, no server.

    <comfy venv python> bench/check_reference_binding.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parent
REPO = BENCH.parent
for p in (str(BENCH), str(REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

from _lib import bootstrap, case, finish  # noqa: E402

bootstrap(cpu=True)

import torch  # noqa: E402

import comfy.ldm.minimax.model as mm_h3  # noqa: E402
import comfy.model_patcher  # noqa: E402
import comfy.ops  # noqa: E402
import comfy.patcher_extension  # noqa: E402
import h3_layout  # noqa: E402
import reference_binding as rb  # noqa: E402

H, D = 3, 16


def attention(q, k, v, bias=None):
    """Explicit softmax attention, `[B, H, Q, D]`. `bias` is per key."""
    scores = (q @ k.transpose(-2, -1)) * (q.shape[-1] ** -0.5)
    if bias is not None:
        scores = scores + bias
    return torch.softmax(scores, dim=-1) @ v


def qkv(seq_len, seed=0):
    g = torch.Generator().manual_seed(seed)
    return tuple(torch.randn(1, H, seq_len, D, generator=g) for _ in range(3))


def plan_for(seq_len, rows, group, binding):
    taken = torch.zeros(seq_len, dtype=torch.bool)
    taken[group] = True
    log_m = -math.inf if binding <= 0 else math.log(binding)
    return {"rows": rows, "other": rb.free_spans(taken, chunk=7),      # several groups, one cut short
            "bound": [(taken.nonzero().flatten(), log_m)], "seq_len": seq_len}


SEQ = 40
ROWS = torch.tensor([0, 1, 2, 5, 6, 7])
GROUP = torch.tensor([3, 4, 20, 21, 22, 23])


def mass(q, k, group, plan=None):
    """Share of each word row's attention that lands on `group`, `[B, H, rows]`."""
    ind = torch.zeros(1, H, k.shape[2], 1)
    ind[:, :, group] = 1.0
    if plan is None:
        return attention(q.index_select(2, ROWS), k, ind)[..., 0]
    return rb.bound_attention(q, k, ind, plan, backend="exact")[..., 0]


def test_one_is_plain_attention():
    q, k, v = qkv(SEQ)
    got = rb.bound_attention(q, k, v, plan_for(SEQ, ROWS, GROUP, 1.0), backend="exact")
    want = attention(q.index_select(2, ROWS), k, v)
    err = float((got - want).abs().max())
    assert err < 1e-5, f"max abs {err:.3g}"
    return f"max abs {err:.3g}"


def test_zero_removes_the_keys():
    q, k, v = qkv(SEQ, 1)
    got = rb.bound_attention(q, k, v, plan_for(SEQ, ROWS, GROUP, 0.0), backend="exact")
    keep = torch.ones(SEQ, dtype=torch.bool)
    keep[GROUP] = False
    want = attention(q.index_select(2, ROWS), k[:, :, keep], v[:, :, keep])
    err = float((got - want).abs().max())
    plain = float((attention(q.index_select(2, ROWS), k, v) - want).abs().max())
    assert err < 1e-5 and plain > 1e-2, f"max abs {err:.3g}, plain attention is {plain:.3g} away"
    return f"max abs {err:.3g}, plain attention is {plain:.3g} away"


def test_half_is_half_the_mass():
    q, k, v = qkv(SEQ, 2)
    natural = mass(q, k, GROUP)
    got = mass(q, k, GROUP, plan_for(SEQ, ROWS, GROUP, 0.5))
    err = float((got - 0.5 * natural).abs().max())
    # the other keys keep their proportions: one of them against all of them
    other = torch.tensor([10])
    rest = torch.ones(SEQ, dtype=torch.bool)
    rest[GROUP] = False
    rest = rest.nonzero().flatten()
    before = mass(q, k, other) / mass(q, k, rest)
    plan = plan_for(SEQ, ROWS, GROUP, 0.5)
    after = mass(q, k, other, plan) / mass(q, k, rest, plan)
    drift = float((before - after).abs().max())
    # control: the logit-bias rule leaves a different mass
    bias = torch.zeros(SEQ)
    bias[GROUP] = math.log(0.5)
    ind = torch.zeros(1, H, SEQ, 1)
    ind[:, :, GROUP] = 1.0
    biased = attention(q.index_select(2, ROWS), k, ind, bias)[..., 0]
    control = float((biased - 0.5 * natural).abs().max())
    assert err < 1e-5 and drift < 1e-5, f"mass off by {err:.3g}, proportions drift {drift:.3g}"
    assert control > 100 * max(err, 1e-7), f"control: a logit bias is only {control:.3g} away"
    return f"mass off by {err:.3g}; a logit bias would be {control:.3g} away"


def test_two_is_a_logit_bias():
    q, k, v = qkv(SEQ, 3)
    got = rb.bound_attention(q, k, v, plan_for(SEQ, ROWS, GROUP, 2.0), backend="exact")
    bias = torch.zeros(SEQ)
    bias[GROUP] = math.log(2.0)
    want = attention(q.index_select(2, ROWS), k, v, bias)
    err = float((got - want).abs().max())
    assert err < 1e-5, f"max abs {err:.3g}"
    return f"max abs {err:.3g}"


TEXT_LEN, LATENT, AUDIO_T = 30, (2, 4, 4), 6
#: 13 latent steps of video is 43 frames, which the encoder reads as two vision blocks.
REFS = [
    {"kind": "image", "latent_h": 4, "latent_w": 4},
    {"kind": "video_audio", "latent_t": 13, "latent_h": 4, "latent_w": 4, "ref_audio_t": 4},
    {"kind": "image", "latent_h": 4, "latent_w": 4},
]


def layout_and_tags(video_runs=None):
    layout = mm_h3.PackedLayout(TEXT_LEN, *LATENT, AUDIO_T, refs=REFS)
    n_video = rb.video_vision_runs(13) if video_runs is None else video_runs
    tags = torch.ones(TEXT_LEN, dtype=torch.long)
    cursor = 2
    runs = []
    for n in (1, n_video, 1):               # picture, video, picture: reference order
        for _ in range(n):
            tags[cursor:cursor + 2] = 0
            runs.append((cursor, cursor + 2))
            cursor += 3
    return layout, tags, runs


def groups_of(layout, tags):
    options = {"minimax_h3_layout": layout}
    return rb.reference_groups(h3_layout.segments(options), h3_layout.video_reference_spans(options),
                               layout.position_ids, tags)


def test_rows_follow_the_layout():
    layout, tags, runs = layout_and_tags()
    ref_img = [(a, b) for a, b, kind in layout.segments if kind == "ref_img"]
    assert len(ref_img) == 3, layout.segments
    groups, vision_ok = groups_of(layout, tags)
    assert vision_ok, "vision runs should add up"
    assert set(groups) == {("Picture", 1), ("Video", 1), ("Picture", 2)}, sorted(groups)
    assert groups[("Picture", 1)]["latent"] == [ref_img[0]]
    assert groups[("Video", 1)]["latent"] == [ref_img[1]]
    assert groups[("Picture", 2)]["latent"] == [ref_img[2]]
    n = rb.video_vision_runs(13)
    assert groups[("Picture", 1)]["vision"] == runs[:1]
    assert groups[("Video", 1)]["vision"] == runs[1:1 + n]
    assert groups[("Picture", 2)]["vision"] == runs[1 + n:]
    words = rb.word_rows(tags, TEXT_LEN)
    assert int(words.numel()) == int((tags != 0).sum()) and not bool((tags[words] == 0).any())
    return f"3 references, {1 + n + 1} vision runs, {int(words.numel())} word rows of {TEXT_LEN}"


def test_plan_takes_the_named_rows():
    layout, tags, runs = layout_and_tags()
    options = {"minimax_h3_layout": layout}
    segs = h3_layout.segments(options)
    spans = h3_layout.video_reference_spans(options)
    spec = {"reference": "Picture", "index": 2, "binding": 0.0, "body": "both"}
    plan = rb.build_plan(segs, spans, layout.position_ids, tags, [spec])
    ref_img = [(a, b) for a, b, kind in layout.segments if kind == "ref_img"]
    text = next((a, b) for a, b, kind in layout.segments if kind == "text")
    want = set(range(*ref_img[2])) | {text[0] + i for i in range(*runs[-1])}
    got = set(plan["bound"][0][0].tolist())
    assert got == want, f"{sorted(got ^ want)[:8]} differ"
    other = {i for a, b in plan["other"] for i in range(a, b)}
    assert other == set(range(layout.seq_len)) - want
    assert all(0 < b - a <= rb.KEY_CHUNK for a, b in plan["other"])
    cut = rb.free_spans(torch.tensor([False, True, False, False, False, True, False]), chunk=2)
    assert cut == [(0, 1), (2, 4), (4, 5), (6, 7)], cut
    for body, expect in (("latent", set(range(*ref_img[2]))),
                         ("vision", {text[0] + i for i in range(*runs[-1])})):
        p = rb.build_plan(segs, spans, layout.position_ids, tags, [dict(spec, body=body)])
        assert set(p["bound"][0][0].tolist()) == expect, body
    assert rb.build_plan(segs, spans, layout.position_ids, tags, [dict(spec, binding=1.0)]) is None
    assert rb.build_plan(segs, spans, layout.position_ids, tags, [dict(spec, index=5)]) is None
    return f"<Picture 2> both = {len(want)} key rows"


def test_vision_left_alone_when_runs_do_not_add_up():
    layout, tags, _ = layout_and_tags(video_runs=rb.video_vision_runs(13) + 1)
    groups, vision_ok = groups_of(layout, tags)
    assert not vision_ok and all(not g["vision"] for g in groups.values())
    options = {"minimax_h3_layout": layout}
    said = []
    plan = rb.build_plan(h3_layout.segments(options), h3_layout.video_reference_spans(options),
                         layout.position_ids, tags,
                         [{"reference": "Picture", "index": 1, "binding": 0.0, "body": "both"}],
                         say=lambda key, *a: said.append(key))
    ref_img = [(a, b) for a, b, kind in layout.segments if kind == "ref_img"]
    assert set(plan["bound"][0][0].tolist()) == set(range(*ref_img[0])), "latent rows only"
    assert "vision" in said, "it has to say so"
    return "latent rows only, and it says so"


def test_override_rewrites_only_the_word_rows():
    layout, tags, _ = layout_and_tags()
    seq = layout.seq_len
    q, k, v = qkv(seq, 4)
    spec = {"reference": "Video", "index": 1, "binding": 0.0, "body": "both"}
    rt = rb._Runtime((spec,), tags, set())
    options = {"minimax_h3_layout": layout, "block_index": 0, rb.RT_KEY: rt}

    def main(q_, k_, v_, heads, mask=None, attn_precision=None, skip_reshape=False,
             skip_output_reshape=False, **kw):
        out = attention(q_, k_, v_)
        return out if skip_output_reshape else out.transpose(1, 2).reshape(1, seq, heads * D)

    plain = main(q, k, v, H)
    for flat in (False, True):
        got = rb.make_override(None)(main, q, k, v, H, skip_reshape=True,
                                     skip_output_reshape=not flat, transformer_options=options)
        if not flat:
            got = got.transpose(1, 2).reshape(1, seq, H * D)
        plan = rt._plans[id(layout)]
        rows = plan["rows"]
        side = rb.bound_attention(q, k, v, plan, backend="exact")
        want = side.transpose(1, 2).reshape(1, rows.numel(), H * D)
        others = torch.ones(seq, dtype=torch.bool)
        others[rows] = False
        assert float((got[:, rows] - want).abs().max()) < 1e-6, "word rows"
        assert torch.equal(got[:, others], plain[:, others]), "another row moved"
        assert float((got[:, rows] - plain[:, rows]).abs().max()) > 1e-3, "word rows did not move"
    assert rt.blocks == 2
    # no runtime in the options: the call passes through untouched
    untouched = rb.make_override(None)(main, q, k, v, H, skip_reshape=True,
                                       transformer_options={"minimax_h3_layout": layout, "block_index": 0})
    assert torch.equal(untouched, plain)
    return f"{int(rows.numel())} word rows rewritten, {seq - int(rows.numel())} rows untouched"


def test_node_chains_into_one_wrapper():
    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.diffusion_model = torch.nn.Linear(2, 2)

    patcher = comfy.model_patcher.ModelPatcher(_Model(), load_device=torch.device("cpu"),
                                               offload_device=torch.device("cpu"))
    a = rb.MiniMaxH3ReferenceBinding.execute(patcher, "Picture", 1, 0.0, "both", 0.0, 1.0)[0]
    b = rb.MiniMaxH3ReferenceBinding.execute(a, "Video", 1, 0.5, "latent", 0.0, 0.5)[0]
    key = comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL

    def n_wrappers(mp):
        return len(mp.wrappers.get(key, {}).get(rb.WRAPPER_KEY, []))

    specs = b.model_options["transformer_options"][rb.SPECS_KEY]
    assert n_wrappers(patcher) == 0 and n_wrappers(a) == 1 and n_wrappers(b) == 1
    assert [(s["reference"], s["index"], s["binding"]) for s in specs] == [("Picture", 1, 0.0), ("Video", 1, 0.5)]
    assert len(a.model_options["transformer_options"][rb.SPECS_KEY]) == 1, "the first node's model changed"
    try:
        rb.MiniMaxH3ReferenceBinding.execute(patcher, "Picture", 1, 0.5, "both", 0.5, 0.5)
    except ValueError:
        pass
    else:
        raise AssertionError("an empty step window was accepted")
    return "two nodes, one wrapper, two specs"


E2E_HIDDEN, E2E_LATENT = 256, (2, 4, 4)
E2E_REFS = [{"kind": "image", "latent_h": 4, "latent_w": 4}, {"kind": "image", "latent_h": 4, "latent_w": 4}]


def e2e_model():
    torch.manual_seed(0)
    dm = mm_h3.MiniMaxH3Model(
        hidden_size=E2E_HIDDEN, num_layers=2, token_refiner_num_layers=2, num_attention_heads=2,
        attention_head_dim=128, ffn_hidden_size=384, text_dim=E2E_HIDDEN, timestep_input_dim=32,
        time_embed_hidden_size=64, time_embed_dim=64, dtype=torch.float32, device="cpu",
        operations=comfy.ops.manual_cast)
    with torch.no_grad():
        for name, p in dm.named_parameters():
            p.fill_(1.0) if "norm" in name else p.normal_(0.0, 0.3)
    dm.requires_grad_(False)
    return dm


def e2e_run(dm, transformer_options):
    g = torch.Generator().manual_seed(3)
    video = torch.randn((1, 24) + E2E_LATENT, generator=g)
    audio = torch.randn((1, 32, 2, AUDIO_T), generator=g)
    context = torch.randn((1, TEXT_LEN, E2E_HIDDEN), generator=g)
    tags = torch.ones(1, TEXT_LEN, dtype=torch.long)
    tags[0, 2:4] = 0                        # <Picture 1>'s vision tokens
    tags[0, 6:8] = 0                        # <Picture 2>'s
    layout = mm_h3.PackedLayout(TEXT_LEN, *E2E_LATENT, AUDIO_T, refs=E2E_REFS)
    payload = {"layout": layout, "refs": E2E_REFS, "text_token_tags": tags,
               "cond_video_latents": [torch.randn((1, 24, 1, 4, 4), generator=g) for _ in E2E_REFS]}
    with torch.inference_mode():            # how the server runs a prompt
        out = dm.forward([video, audio], torch.tensor([700.0]), context,
                         transformer_options=transformer_options, minimax_payload=payload)
    return torch.cat([o.flatten() for o in out]).double().clone(), layout, tags


def test_node_on_core_forward():
    dm = e2e_model()
    plain, layout, tags = e2e_run(dm, {})
    spec = {"reference": "Picture", "index": 1, "binding": 0.0, "body": "both", "start": 0.0, "end": 1.0}
    seen = {"blocks": 0}
    real_side = rb._Runtime.side

    def counting(self, q, k, v, options):
        out = real_side(self, q, k, v, options)
        seen["blocks"] += out is not None
        return out

    rb._Runtime.side = counting
    try:
        wrappers = {comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL: {rb.WRAPPER_KEY: [rb.make_wrapper((spec,))]}}
        node, _, _ = e2e_run(dm, {"wrappers": wrappers})
        same = {comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL: {
            rb.WRAPPER_KEY: [rb.make_wrapper((dict(spec, binding=1.0),))]}}
        untouched, _, _ = e2e_run(dm, {"wrappers": same})
    finally:
        rb._Runtime.side = real_side
    assert seen["blocks"] == len(dm.blocks), f"the hook acted on {seen['blocks']} of {len(dm.blocks)} blocks"
    assert torch.equal(untouched, plain), "1.0 is not the unpatched model"

    # the literal reading: the same model, those (word row, reference key) pairs masked out
    text = next((a, b) for a, b, kind in layout.segments if kind == "text")
    ref_img = [(a, b) for a, b, kind in layout.segments if kind == "ref_img"]
    rows = (tags[0] != 0).nonzero().flatten() + text[0]
    keys = torch.tensor(list(range(*ref_img[0])) + [text[0] + 2, text[0] + 3])

    def masked(func, q, k, v, heads, skip_output_reshape=False, **kw):
        scores = (q.float() @ k.float().transpose(-2, -1)) * (q.shape[-1] ** -0.5)
        block = scores[:, :, rows]
        block[:, :, :, keys] = float("-inf")
        scores[:, :, rows] = block
        out = (torch.softmax(scores, dim=-1) @ v.float()).to(v.dtype)
        return out if skip_output_reshape else out.transpose(1, 2).reshape(q.shape[0], q.shape[2], -1)

    want, _, _ = e2e_run(dm, {"optimized_attention_override": masked})
    err = float((node - want).abs().max())
    moved = float((want - plain).abs().max())
    assert moved > 1e-3, f"the masked model is only {moved:.3g} from the plain one: the case tests nothing"
    assert err < 1e-4 * max(moved, 1.0) or err < 1e-5, f"node against the masked model: {err:.3g} (masking moves it {moved:.3g})"
    return f"node against the masked model {err:.3g}; masking moves the output {moved:.3g}; {seen['blocks']} blocks"


def test_forces_optimized_attention_under_sage():
    """NH-10: active ReferenceBinding sets `_h3_force_optimized_attention=True` so Sage delegates to it."""
    import attention as att

    spec = {"reference": "Picture", "index": 1, "binding": 0.0, "body": "both", "start": 0.0, "end": 0.5}
    wrapper = rb.make_wrapper((spec,))
    sched = torch.tensor([1.0, 0.7, 0.3, 0.0], dtype=torch.float32)

    seen_active = {}
    wrapper(
        lambda x, t, c, to, **kw: (seen_active.update(to), None)[1],
        None,
        torch.tensor([1000.0]),
        None,
        {"sample_sigmas": sched, "sigmas": sched[0:1]},
        minimax_payload={},
    )
    assert seen_active.get("_h3_force_optimized_attention") is True, (
        "NH-10: active ReferenceBinding must set _h3_force_optimized_attention=True"
    )
    assert getattr(seen_active.get("optimized_attention_override"), "h3_reference_binding_override", False) is True

    # Outside step window: must NOT set _h3_force_optimized_attention.
    seen_inactive = {}
    wrapper(
        lambda x, t, c, to, **kw: (seen_inactive.update(to), None)[1],
        None,
        torch.tensor([300.0]),
        None,
        {"sample_sigmas": sched, "sigmas": sched[2:3]},
        minimax_payload={},
    )
    assert "_h3_force_optimized_attention" not in seen_inactive, (
        "inactive ReferenceBinding must not force optimized_attention"
    )

    # End-to-end check with `attention.make_minimax_attn_forward` (Sage forward patch):
    # direct Sage kernel must be bypassed via `_h3_force_optimized_attention=True` so the
    # ReferenceBinding override runs on every DiT block!
    dm = e2e_model()
    plain, layout, tags = e2e_run(dm, {})
    sage_direct_calls = {"n": 0}
    sage_override_calls = {"n": 0}

    def _fake_sage_direct(qkv, **kw):
        sage_direct_calls["n"] += 1
        q_, k_, v_ = qkv
        qkv.clear()
        return attention(q_.transpose(1, 2), k_.transpose(1, 2), v_.transpose(1, 2)).transpose(1, 2)

    def _fake_sage_override(func, q, k, v, heads, mask=None, skip_reshape=False, skip_output_reshape=False, **kw):
        sage_override_calls["n"] += 1
        out = attention(q, k, v)
        return out if skip_output_reshape else out.transpose(1, 2).reshape(q.shape[0], q.shape[2], -1)

    saved_fwds = []
    fwd = att.make_minimax_attn_forward(_fake_sage_direct, {}, head_chunks=1, clone_v=False, via_optimized_attention=False)
    for blk in dm.blocks:
        saved_fwds.append((blk.attn, blk.attn.__dict__.get("forward")))
        blk.attn.forward = fwd.__get__(blk.attn, blk.attn.__class__)
    try:
        full_spec = dict(spec, end=1.0)
        wrappers = {comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL: {rb.WRAPPER_KEY: [rb.make_wrapper((full_spec,))]}}
        out_sage_rb, _, _ = e2e_run(
            dm,
            {"wrappers": wrappers, "optimized_attention_override": _fake_sage_override},
        )
    finally:
        for attn_mod, old in saved_fwds:
            if old is None:
                attn_mod.__dict__.pop("forward", None)
            else:
                attn_mod.forward = old

    assert sage_direct_calls["n"] == 0, f"Sage direct path bypassed ReferenceBinding ({sage_direct_calls['n']} calls)"
    assert sage_override_calls["n"] == len(dm.blocks), (
        f"expected {len(dm.blocks)} delegated calls through ReferenceBinding->Sage override, got {sage_override_calls['n']}"
    )
    moved = float((out_sage_rb - plain).abs().max())
    assert moved > 1e-3, f"ReferenceBinding under Sage did not move output (max diff {moved:.3g})"
    return f"0 direct Sage bypasses, {sage_override_calls['n']} delegated blocks, max diff {moved:.3g}"


def main() -> int:
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            case(name, fn)
    return finish()


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""CPU verification suite for `codec_prune.py` and end-to-end CodecOPSD composition.

Verifies without CUDA or weights:
  1. Pure-PyTorch signal extractor & mask policies on synthetic flat+detail stills
     and flat+moving-box 22-frame videos (`default`, `priority`, `threshold`, `keep_mask`, `keep_slots`).
  2. `vision_tokens_for_item` non-empty invariant (`>= 1` kept token per block).
  3. `pruned_layout` & `DropWrapper` on both 2-stream AV `MiniMaxH3Model` and 1-stream
     `MiniMaxH3ImageModel`:
       - Passthrough when no `codec_prune` entries exist.
       - Shrunk `seq_len` + exact unshifted 3D MM-RoPE `position_ids` (including VLM `text_rows` offset).
       - `prefetch_dynamic_vbars` stays enabled (`False` is NEVER injected).
       - Full compatibility with `h3_layout.{layout_for, segments, video_reference_spans}` and
         `sol_attn_h3.spark_reference_plan` (`exact` & `sparse` reference rows).
  4. Composition with `MiniMaxH3ReleaseReferences` in BOTH wrapper orders (`release -> prune`
     and `prune -> release`) and `MiniMaxH3LoRABranch(row_scope="ref_img")`.
  5. Refusal when step-windowing (`start_percent`/`end_percent`) meets `vlm_drop=True`.
  6. WeakKeyDictionary `_LAYOUT_CACHE` GC release + `finally:` restoration of `model._cond_video_rows`
     even if `executor` raises.

    CUDA_VISIBLE_DEVICES= <comfy venv python> bench/check_codec_prune.py
"""

from __future__ import annotations

import copy
import gc
import importlib
import importlib.util
import sys
import weakref
from pathlib import Path

from _lib import bootstrap, case, finish

bootstrap(cpu=True)

REPO = Path(__file__).resolve().parent.parent


def _load_h3x():
    spec = importlib.util.spec_from_file_location(
        "h3x", REPO / "__init__.py", submodule_search_locations=[str(REPO)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["h3x"] = module
    spec.loader.exec_module(module)


_load_h3x()

import torch  # noqa: E402
import comfy.ldm.minimax.model as mm_h3  # noqa: E402
import comfy.model_patcher  # noqa: E402
import comfy.ops  # noqa: E402

import comfy.patcher_extension as _pe  # noqa: E402
cp = importlib.import_module("h3x.codec_prune")  # noqa: E402
h3_layout = importlib.import_module("h3x.h3_layout")  # noqa: E402
lb = importlib.import_module("h3x.lora_branch")  # noqa: E402
ref_enc = importlib.import_module("h3x.reference_encode")  # noqa: E402
rel_refs = importlib.import_module("h3x.release_references")  # noqa: E402
sol_attn_h3 = importlib.import_module("h3x.sol_attn_h3")  # noqa: E402


HIDDEN, TEXT_DIM, TEXT_LEN = 256, 64, 10
LATENT_AV = (2, 4, 4)
AUDIO_T = 4
LATENT_IMG = (1, 4, 4)
OPS = comfy.ops.mixed_precision_ops({}, torch.float32)


class _Cfg:
    unet_config = {}


class _AvWrap(torch.nn.Module):
    model_config = _Cfg()

    def __init__(self, dm):
        super().__init__()
        self.diffusion_model = dm


class _ImgWrap(torch.nn.Module):
    model_config = _Cfg()

    def __init__(self, dm):
        super().__init__()
        self.diffusion_model = dm


def _build_av_dm():
    torch.manual_seed(0)
    src = mm_h3.MiniMaxH3Model(
        hidden_size=HIDDEN, num_layers=2, token_refiner_num_layers=1,
        num_attention_heads=2, attention_head_dim=128, ffn_hidden_size=384,
        text_dim=TEXT_DIM, timestep_input_dim=32, time_embed_hidden_size=64,
        time_embed_dim=64, dtype=torch.float32, device="cpu", operations=comfy.ops.manual_cast,
    )
    with torch.no_grad():
        for n, p in src.named_parameters():
            p.fill_(1.0) if "norm" in n else p.normal_(0.0, 0.05)
        n_inv = src.rope.inv_freq.numel()
        src.rope.inv_freq.copy_(1.0 / (10000.0 ** (torch.arange(n_inv, dtype=torch.float32) / n_inv)))
    dm = mm_h3.MiniMaxH3Model(
        hidden_size=HIDDEN, num_layers=2, token_refiner_num_layers=1,
        num_attention_heads=2, attention_head_dim=128, ffn_hidden_size=384,
        text_dim=TEXT_DIM, timestep_input_dim=32, time_embed_hidden_size=64,
        time_embed_dim=64, dtype=torch.float32, device="cpu", operations=OPS,
    )
    dm.load_state_dict(src.state_dict(), strict=False)
    dm.requires_grad_(False)
    return dm


def _build_img_dm():
    torch.manual_seed(1)
    pdd_sigmas = [1.0, 0.8, 0.6, 0.4, 0.2, 0.1, 0.0]
    src = mm_h3.MiniMaxH3ImageModel(
        pdd_sigmas=pdd_sigmas, pdd_steps=6, latents_dim=24, patch_size=(1, 2, 2),
        hidden_size=HIDDEN, num_layers=2, token_refiner_num_layers=1,
        num_attention_heads=2, attention_head_dim=128, ffn_hidden_size=384,
        text_dim=TEXT_DIM, timestep_input_dim=32, time_embed_hidden_size=64,
        time_embed_dim=8, dtype=torch.float32, device="cpu", operations=comfy.ops.manual_cast,
    )
    with torch.no_grad():
        for n, p in src.named_parameters():
            p.fill_(1.0) if "norm" in n else p.normal_(0.0, 0.05)
        src.adaln_t_table = torch.nn.Parameter(torch.randn(1000, 8) * 0.05, requires_grad=False)
        n_inv = src.rope.inv_freq.numel()
        src.rope.inv_freq.copy_(1.0 / (10000.0 ** (torch.arange(n_inv, dtype=torch.float32) / n_inv)))
    dm = mm_h3.MiniMaxH3ImageModel(
        pdd_sigmas=pdd_sigmas, pdd_steps=6, latents_dim=24, patch_size=(1, 2, 2),
        hidden_size=HIDDEN, num_layers=2, token_refiner_num_layers=1,
        num_attention_heads=2, attention_head_dim=128, ffn_hidden_size=384,
        text_dim=TEXT_DIM, timestep_input_dim=32, time_embed_hidden_size=64,
        time_embed_dim=8, dtype=torch.float32, device="cpu", operations=OPS,
    )
    dm.adaln_t_table = torch.nn.Parameter(torch.empty(1000, 8), requires_grad=False)
    dm.load_state_dict(src.state_dict(), strict=False)
    dm.requires_grad_(False)
    return dm


def _synthetic_image(h=256, w=256):
    """Flat background with a crisp textured high-detail square in the bottom-right quadrant."""
    img = torch.full((1, h, w, 3), 0.25, dtype=torch.float32)
    g = torch.Generator().manual_seed(42)
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    checker = ((yy // 4 + xx // 4) % 2).float().unsqueeze(-1) * 0.7
    noise = torch.rand((h, w, 3), generator=g) * 0.25
    mask = (yy >= h // 2) & (xx >= w // 2)
    img[0, mask] = (checker[mask] + noise[mask]).clamp(0.0, 1.0)
    return img


def _synthetic_video(t=22, h=192, w=256):
    """Flat static scene with a high-contrast square moving horizontally near the center."""
    vid = torch.full((t, h, w, 3), 0.2, dtype=torch.float32)
    g = torch.Generator().manual_seed(99)
    tex = torch.rand((40, 40, 3), generator=g)
    for f in range(t):
        x0 = 32 + f * 6
        vid[f, 64:104, x0 : x0 + 40] = tex
    return vid


def case_signals_and_masks():
    img = _synthetic_image(256, 256)
    m_def = cp.compute_prune_masks(img, kind="image", mode="default", backend="pytorch")
    assert m_def is not None
    assert m_def.dit_keep.shape == (1, 8, 8)
    # Top-left flat background must mostly drop; bottom-right checkerboard must mostly keep.
    flat_keep = float(m_def.dit_keep[0, :4, :4].float().mean())
    detail_keep = float(m_def.dit_keep[0, 4:, 4:].float().mean())
    assert detail_keep > flat_keep, f"expected detail_keep ({detail_keep}) > flat_keep ({flat_keep})"
    assert detail_keep >= 0.75 and flat_keep < 0.5, (detail_keep, flat_keep)

    # keep_mask protects flat top-left tokens unconditionally.
    km = torch.zeros(1, 256, 256, dtype=torch.float32)
    km[:, :128, :128] = 1.0
    m_km = cp.compute_prune_masks(img, kind="image", mode="threshold", backend="pytorch", keep_mask=km)
    assert bool(m_km.dit_keep[0, :4, :4].all()), "keep_mask should force 100% retention in covered region"

    # Moving-box video: drops static flat background while keeping active motion band.
    vid = _synthetic_video(t=22, h=192, w=256)
    m_vid = cp.compute_prune_masks(vid, kind="video", mode="default", backend="pytorch", out_height=768, out_width=1344)
    assert m_vid is not None and m_vid.dit_keep.shape[1:] == (6, 8)
    assert float(m_vid.dit_keep.float().mean()) < 0.75
    assert bool(m_vid.dit_keep[:, 2:4, :].any())

    assert cp.parse_keep_slots("1, 3") == frozenset({1, 3})
    assert cp.parse_keep_slots("") == frozenset()


def case_vision_tokens_non_empty():
    # Even an all-False vlm_keep per video block must retain >= 1 token per block.
    # 56 frames @ 2 fps -> 5 sampled frames -> 3 temporal pair blocks; frame_groups(56, (4, 17)) -> 16 steps.
    t_steps = len(cp.frame_groups(56, cp.MINIMAX_H3_GRID))
    all_false = torch.zeros(t_steps, 4, 4, dtype=torch.bool)
    out = cp.vision_tokens_for_item("video", all_false, [(8, 8), (8, 8), (8, 8)], num_frames=56)
    assert out.numel() == 3 * 16
    for b in range(3):
        blk = out[b * 16 : (b + 1) * 16]
        assert int(blk.sum().item()) >= 1, f"video block {b} kept 0 tokens"
    img_out = cp.vision_tokens_for_item("image", torch.zeros(1, 4, 4, dtype=torch.bool), [(8, 8)])
    assert int(img_out.sum().item()) == 1


def _as_executor(fn, obj):
    """Wrap a callable with `.class_obj = obj` matching ComfyUI `WrapperExecutor`."""
    class _Exec:
        def __init__(self):
            self.class_obj = obj

        def __call__(self, *a, **kw):
            return fn(*a, **kw)

    return _Exec()


def case_av_and_image_drop_wrapper():
    av_dm = _build_av_dm()
    img_dm = _build_img_dm()

    g = torch.Generator().manual_seed(7)
    vid = torch.randn((1, 24) + LATENT_AV, generator=g)
    aud = torch.randn((1, 32, 2, AUDIO_T), generator=g)
    ctx_full = torch.randn(1, TEXT_LEN, TEXT_DIM, generator=g)

    ref_lat1 = torch.randn(1, 24, 1, 4, 4, generator=g)  # 4 ref_img rows
    keep1 = torch.tensor([True, False, True, False], dtype=torch.bool)
    entry1 = cp.PruneRefEntry(keep1)
    blk_unpruned = {"kind": "image", "latent_h": 4, "latent_w": 4, "latent": ref_lat1}
    blk_pruned = {"kind": "image", "latent_h": 4, "latent_w": 4, "latent": ref_lat1, "codec_prune": entry1}

    # 1. No codec_prune entries -> passthrough bitwise equal.
    plain_payload = {"refs": [blk_unpruned], "cond_video_latents": [ref_lat1]}
    wrap = cp.DropWrapper(0.0, 1.0)
    with torch.inference_mode():
        y_base = av_dm.forward([vid, aud], torch.tensor([500.0]), ctx_full, transformer_options={}, minimax_payload=plain_payload)
        y_pass = wrap(_as_executor(av_dm.forward, av_dm), [vid, aud], torch.tensor([500.0]), ctx_full, {}, minimax_payload=plain_payload)
    assert all(torch.equal(a, b) for a, b in zip(y_base, y_pass)), "unpruned passthrough must be bitwise identical"

    # 2. Pruned AV layout + text_rows offset: check exact MM-RoPE positions, segments, prefetch flag.
    text_rows = torch.tensor([True, False, True, True, False, True, True, True, True, True], dtype=torch.bool)
    refs_pruned = cp.attach_text_rows_to_refs([blk_pruned], text_rows)
    assert "codec_prune" in refs_pruned[0] and "codec_prune" in blk_pruned
    assert blk_pruned["codec_prune"].text_rows is None, "attach_text_rows_to_refs must not mutate input block"

    ctx_kept = ctx_full[:, text_rows]
    pruned_payload = {"refs": refs_pruned, "cond_video_latents": [ref_lat1]}
    seen_opts = {}

    def spy_exec(x, t, c, to, minimax_payload=None, **kw):
        seen_opts["to"] = to
        seen_opts["payload"] = minimax_payload
        return av_dm.forward(x, t, c, to, minimax_payload=minimax_payload, **kw)

    with torch.inference_mode():
        y_pruned = wrap(_as_executor(spy_exec, av_dm), [vid, aud], torch.tensor([500.0]), ctx_kept, {}, minimax_payload=pruned_payload)
    assert len(y_pruned) == 2 and y_pruned[0].shape == vid.shape and y_pruned[1].shape == aud.shape

    to_after = seen_opts["to"]
    assert to_after.get("prefetch_dynamic_vbars", True) is not False, "prefetch_dynamic_vbars must remain enabled"
    lay = h3_layout.layout_for(to_after)
    assert isinstance(lay, cp._PrunedLayout)
    full_base = mm_h3.PackedLayout(TEXT_LEN, *LATENT_AV, AUDIO_T, refs=[blk_unpruned])
    assert lay.seq_len == full_base.seq_len - 2 - 2
    segs = h3_layout.segments(to_after, lay.seq_len)
    assert segs is not None and segs[-1][1] == lay.seq_len
    ref_seg = next(s for s in segs if s[2] == "ref_img")
    assert ref_seg[1] - ref_seg[0] == 2
    # Exact unshifted RoPE coordinates on kept rows:
    expected_mask = torch.cat([text_rows, keep1, torch.ones(full_base.seq_len - TEXT_LEN - 4, dtype=torch.bool)])
    assert torch.equal(lay.position_ids, full_base.position_ids[expected_mask]), "RoPE position_ids drifted"

    # Spark-Attn sparse plan + h3_layout.video_reference_spans work on _PrunedLayout.
    plan = sol_attn_h3.spark_reference_plan(segs, lay.seq_len)
    assert plan is not None and plan["n_exact"] == (int(text_rows.sum()) + AUDIO_T * 2)
    assert h3_layout.video_reference_spans(to_after, lay.seq_len) == frozenset()

    # 3. 1-stream MiniMaxH3ImageModel works with DropWrapper.
    img_x = torch.randn((1, 24) + LATENT_IMG, generator=g)
    img_payload = {"refs": refs_pruned, "cond_video_latents": [ref_lat1]}
    img_sched = torch.tensor([1.0, 0.8, 0.6, 0.4, 0.2, 0.1, 0.0], dtype=torch.float32)
    with torch.inference_mode():
        y_img = wrap(
            _as_executor(img_dm.forward, img_dm),
            img_x,
            torch.tensor([500.0]),
            ctx_kept,
            {"sample_sigmas": img_sched},
            minimax_payload=img_payload,
        )
    assert y_img.shape == img_x.shape
    assert y_img.shape == img_x.shape


def case_composes_with_release_and_lora():
    av_dm = _build_av_dm()
    g = torch.Generator().manual_seed(11)
    vid = torch.randn((1, 24) + LATENT_AV, generator=g)
    aud = torch.randn((1, 32, 2, AUDIO_T), generator=g)
    ctx = torch.randn(1, TEXT_LEN, TEXT_DIM, generator=g)
    sched = torch.tensor([1.0, 0.6, 0.3, 0.0], dtype=torch.float32)

    pic_lat = torch.randn(1, 24, 1, 4, 4, generator=g)
    vid_lat = torch.randn(1, 24, 2, 4, 4, generator=g)
    pic_keep = torch.tensor([True, False, True, False])
    vid_keep = torch.tensor([True, True, False, False, False, True, False, True])
    pic_blk = {"kind": "image", "latent_h": 4, "latent_w": 4, "latent": pic_lat, "codec_prune": cp.PruneRefEntry(pic_keep)}
    vid_blk = {"kind": "video", "latent_t": 2, "latent_h": 4, "latent_w": 4, "ref_audio_t": 0,
               "latent": vid_lat, "codec_prune": cp.PruneRefEntry(vid_keep)}
    payload = {"refs": [pic_blk, vid_blk], "cond_video_latents": [pic_lat, vid_lat]}

    # Build MiniMaxH3ReleaseReferences releasing video_end_percent=0.5 (active at step 2 -> dropped).
    p_base = comfy.model_patcher.ModelPatcher(_AvWrap(av_dm), torch.device("cpu"), torch.device("cpu"))
    (p_rel,) = rel_refs.MiniMaxH3ReleaseReferences.execute(p_base, end_percent=1.0, video_end_percent=0.5)
    rel_wraps = p_rel.wrappers[_pe.WrappersMP.DIFFUSION_MODEL]
    rel_fn = next(iter(rel_wraps.values()))[0]
    prune_fn = cp.DropWrapper(0.0, 1.0)

    # Order A: release (outer) -> prune (inner)
    to_a = {"sample_sigmas": sched, "sigmas": sched[2].reshape(1)}
    # Order B: prune (outer) -> release (inner)
    to_b = {"sample_sigmas": sched, "sigmas": sched[2].reshape(1)}

    av_exec = _as_executor(av_dm.forward, av_dm)

    def call_a(x, t, c, to, minimax_payload=None, **kw):
        return rel_fn(
            _as_executor(lambda x2, t2, c2, to2, **kw2: prune_fn(av_exec, x2, t2, c2, to2, **kw2), av_dm),
            x, t, c, to, minimax_payload=minimax_payload, **kw,
        )

    def call_b(x, t, c, to, minimax_payload=None, **kw):
        return prune_fn(
            _as_executor(lambda x2, t2, c2, to2, **kw2: rel_fn(av_exec, x2, t2, c2, to2, **kw2), av_dm),
            x, t, c, to, minimax_payload=minimax_payload, **kw,
        )

    with torch.inference_mode():
        ya = call_a([vid, aud], torch.tensor([float(sched[2]) * 1000.0]), ctx, to_a, minimax_payload=payload)
        yb = call_b([vid, aud], torch.tensor([float(sched[2]) * 1000.0]), ctx, to_b, minimax_payload=payload)
    assert torch.allclose(ya[0], yb[0], atol=1e-5) and torch.allclose(ya[1], yb[1], atol=1e-5)
    segs_a = h3_layout.segments(to_a, to_a["minimax_h3_layout"].seq_len)
    # Only the 2 kept rows of <Picture 1> should remain; <Video 1> was released.
    assert [(k, b - a) for a, b, k in segs_a if k == "ref_img"] == [("ref_img", 2)], segs_a

    # Now compose DropWrapper + MiniMaxH3LoRABranch(row_scope='ref_img').
    scope = lb._RowScope("ref_img")
    sd = {}
    for i in range(2):
        for kind in ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"):
            path = f"blocks.{i}.{kind}"
            w = av_dm.get_submodule(path).weight
            sd[f"diffusion_model.{path}.lora_A.weight"] = torch.randn(4, w.shape[1], generator=g) * 0.05
            sd[f"diffusion_model.{path}.lora_B.weight"] = torch.randn(w.shape[0], 4, generator=g) * 0.05
            sd[f"diffusion_model.{path}.alpha"] = torch.tensor(4.0)
    branches = lb.parse_lora(sd, 0.7)
    for b in branches.values():
        b.row_scope = scope
    m_lora = lb.attach(p_base, branches)
    lora_wrap = lb._row_scope_wrapper(scope)
    saved = {}
    for key, fn in m_lora.object_patches.items():
        owner, attr = key[len("diffusion_model."):].rsplit(".", 1)
        mod = av_dm.get_submodule(owner)
        saved[(owner, attr)] = mod.__dict__.get(attr)
        setattr(mod, attr, fn)
    try:
        with torch.inference_mode():
            y_lora = lora_wrap(
                lambda x2, t2, c2, to2, **kw2: prune_fn(av_exec, x2, t2, c2, to2, **kw2),
                [vid, aud], torch.tensor([500.0]), ctx, {}, minimax_payload=payload,
            )
            y_nolora = prune_fn(av_exec, [vid, aud], torch.tensor([500.0]), ctx, {}, minimax_payload=payload)
        assert not torch.equal(y_lora[0], y_nolora[0])
    finally:
        for (owner, attr), old in saved.items():
            mod = av_dm.get_submodule(owner)
            if old is None:
                delattr(mod, attr)
            else:
                setattr(mod, attr, old)


def case_step_window_vlm_refusal():
    av_dm = _build_av_dm()
    g = torch.Generator().manual_seed(3)
    vid = torch.randn((1, 24) + LATENT_AV, generator=g)
    aud = torch.randn((1, 32, 2, AUDIO_T), generator=g)
    ctx = torch.randn(1, TEXT_LEN - 1, TEXT_DIM, generator=g)
    ref_lat = torch.randn(1, 24, 1, 4, 4, generator=g)
    text_rows = torch.tensor([True, False] + [True] * (TEXT_LEN - 2))
    entry = cp.PruneRefEntry(torch.tensor([True, False, True, False]), text_rows=text_rows)
    payload = {"refs": [{"kind": "image", "latent_h": 4, "latent_w": 4, "latent": ref_lat, "codec_prune": entry}]}
    sched = torch.tensor([1.0, 0.5, 0.0], dtype=torch.float32)
    wrap = cp.DropWrapper(start_percent=0.0, end_percent=0.5)
    raised = False
    try:
        wrap(
            _as_executor(av_dm.forward, av_dm), [vid, aud], torch.tensor([1000.0]), ctx,
            {"sample_sigmas": sched, "sigmas": sched[0].reshape(1)}, minimax_payload=payload,
        )
    except ValueError as exc:
        raised = "vlm_drop=False" in str(exc)
    assert raised, "step-windowed DropWrapper with text_rows must raise ValueError immediately at Step 0"


def case_weak_cache_and_exception_restore():
    av_dm = _build_av_dm()
    g = torch.Generator().manual_seed(5)
    vid = torch.randn((1, 24) + LATENT_AV, generator=g)
    aud = torch.randn((1, 32, 2, AUDIO_T), generator=g)
    ctx = torch.randn(1, TEXT_LEN, TEXT_DIM, generator=g)
    ref_lat = torch.randn(1, 24, 1, 4, 4, generator=g)

    entry = cp.PruneRefEntry(torch.tensor([True, False, True, False]))
    wref = weakref.ref(entry)
    payload = {
        "refs": [{"kind": "image", "latent_h": 4, "latent_w": 4, "latent": ref_lat, "codec_prune": entry}],
        "cond_video_latents": [ref_lat],
    }
    wrap = cp.DropWrapper(0.0, 1.0)

    # Confirm exception inside executor cleanly restores `av_dm._cond_video_rows`.
    def boom(*_a, **_kw):
        raise RuntimeError("injected")

    boom.class_obj = av_dm
    assert "_cond_video_rows" not in av_dm.__dict__
    try:
        wrap(boom, [vid, aud], torch.tensor([500.0]), ctx, {}, minimax_payload=payload)
    except RuntimeError:
        pass
    assert "_cond_video_rows" not in av_dm.__dict__, "_cond_video_rows leaked onto model after exception"

    # Run once to populate WeakKeyDictionary `_LAYOUT_CACHE`, then release and check GC.
    with torch.inference_mode():
        wrap(_as_executor(av_dm.forward, av_dm), [vid, aud], torch.tensor([500.0]), ctx, {}, minimax_payload=payload)
    assert len(cp._LAYOUT_CACHE) >= 1
    del payload, entry
    gc.collect()
    assert wref() is None, "PruneRefEntry remained alive in _LAYOUT_CACHE after dropping conditioning"


def case_vlm_span_and_release_draw():
    """Verify `_encode_span` with `span_vlm_keep` preserves deepstack/KV/RoPE alignment,
    `EncodedReferences.text_rows_with_prompt`, and `sample_release_references` carrying `codec_prune`."""
    from comfy.text_encoders.llama import Llama2_, Qwen3VL_32BConfig
    from comfy.text_encoders.minimax import token_tags_from_embeds_info

    torch.manual_seed(0)
    hidden, device = 64, torch.device("cpu")
    cfg = Qwen3VL_32BConfig(
        vocab_size=64, hidden_size=hidden, intermediate_size=96,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
    )
    lm = Llama2_(cfg, device="cpu", dtype=torch.float32, ops=comfy.ops.manual_cast).eval()
    for p in lm.parameters():
        with torch.no_grad():
            p.normal_(0.0, 0.2) if p.ndim > 1 else p.fill_(1.0)

    class _Emb:
        def __init__(self, embeds, info):
            self.embeds, self.info = embeds, info

        def process_tokens(self, _tokens, _dev):
            return self.embeds, None, None, self.info

    # Span: [2 prefix text] + [VIS_START] + [6 IMAGE_PAD (grid 4x6 -> 2x3)] + [VIS_END] + [1 sep] = 11 tokens
    span_len = 11
    grid_h, grid_w = 4, 6
    vis_size = (grid_h // 2) * (grid_w // 2)
    info = [{"type": "image", "index": 3, "size": vis_size,
             "extra": {"grid": torch.tensor([[1, grid_h, grid_w]]),
                       "deepstack": [torch.randn(vis_size, hidden) for _ in range(2)]}}]
    span_emb = torch.randn(1, span_len, hidden)
    vlm_keep = torch.tensor([[[True, False, False], [False, True, True]]], dtype=torch.bool)
    with torch.inference_mode():
        sp = ref_enc._encode_span(
            _Emb(span_emb, info), lm, [(0, 1.0)], 0, [], [], device,
            full_start=0, span_vlm_keep=(vlm_keep, 1), span_kind="image",
        )
        assert sp.full_length == span_len
        assert sp.length == span_len - 3  # 3 False vision tokens dropped
        assert sp.row_keep is not None and sp.row_keep.shape == (span_len,)
        enc = ref_enc.EncodedReferences(
            spans=[sp], ref_blocks=[], ref_items=[], clip=None, patches=None, vlm_keeps=[(vlm_keep, 1)],
        )
        assert enc.full_length == span_len and enc.length == sp.length
        full_imgs = enc.full_images()
        assert full_imgs[0]["index"] == 3 and full_imgs[0]["size"] == vis_size
        prompt_len = 5
        text_rows = enc.text_rows_with_prompt(prompt_len)
        assert text_rows is not None and text_rows.shape == (span_len + prompt_len,)
        assert int(text_rows.sum().item()) == sp.length + prompt_len
        pos = ref_enc._positions(full_imgs, enc.full_length, prompt_len, device)
        prompt_x, _ = ref_enc._lm_pass(
            lm, torch.randn(1, prompt_len, hidden), pos,
            past=lambda i: ref_enc._kept_layer([sp], i, device), past_len=sp.length, keep=False,
        )
        assert prompt_x.shape == (1, prompt_len, hidden)
        full_tags = token_tags_from_embeds_info(span_len + prompt_len, full_imgs)
        sliced_tags = full_tags[text_rows]
        assert sliced_tags.shape == (sp.length + prompt_len,)
        # Contiguous tag==0 run has length >= 3 (VISION_START + kept IMAGE_PADs + VISION_END).
        assert int((sliced_tags == 0).sum().item()) == 2 + 3

    # Verify sample_release_references preserves `codec_prune` and `codec_prune_text_rows`.
    moments = torch.zeros(1, 2 * ref_enc.H3_IMAGE_LATENT_CHANNELS, 1, 4, 4)
    blk = {
        "kind": "image", "moments": moments, "latent_h": 4, "latent_w": 4,
        "latents_mean": torch.zeros(ref_enc.H3_IMAGE_LATENT_CHANNELS),
        "latents_std": torch.ones(ref_enc.H3_IMAGE_LATENT_CHANNELS),
        "codec_prune": cp.PruneRefEntry(torch.tensor([True, False, True, True])),
    }
    drawn = ref_enc.sample_release_references([blk], seed=123, canvas_latent_hw=(4, 4))
    assert len(drawn) == 1 and "codec_prune" in drawn[0]
    assert drawn[0]["codec_prune"] is blk["codec_prune"]


def case_valid_mask_and_preflight() -> None:
    """Verify `valid_mask` intersection (with `keep_mask` override) and `MiniMaxH3Preflight` pricing."""
    import comfy.nested_tensor

    preflight_mod = importlib.import_module("h3x.preflight")
    h, w = 256, 256
    still = torch.rand((1, h, w, 3))
    valid_left = torch.zeros((1, h, w), dtype=torch.float32)
    valid_left[:, :, : w // 2] = 1.0
    keep_top_right = torch.zeros((1, h, w), dtype=torch.float32)
    keep_top_right[:, :32, -32:] = 1.0

    # Still: `valid_mask` drops right half; explicit `keep_mask` overrides top-right corner cleanly.
    m_still = cp.compute_prune_masks(
        still, kind="image", mode="priority", drop_rate=0.25, vlm_drop=True,
        valid_mask=valid_left, keep_mask=keep_top_right,
    )
    assert m_still is not None and m_still.vlm_keep is not None
    w_tok = m_still.dit_keep.shape[-1]
    assert not bool(m_still.dit_keep[0, 1:, w_tok // 2 :].any()), "right-half outside valid_mask must drop"
    assert bool(m_still.dit_keep[0, 0, -1]), "keep_mask must override valid_mask on top-right token"
    assert not bool(m_still.vlm_keep[0, 1:, w_tok // 2 :].any()), "VLM keep must honor valid_mask too"

    # Video (`t=22`): `valid_mask` excludes outside tokens across all latent groups; all-False keeps 1 token.
    vid = torch.rand((22, 128, 128, 3))
    valid_vid = torch.zeros((22, 128, 128), dtype=torch.float32)
    valid_vid[:, :, :64] = 1.0
    m_vid = cp.compute_prune_masks(
        vid, kind="video", mode="priority", drop_rate=0.25, vlm_drop=True, valid_mask=valid_vid,
    )
    assert m_vid is not None and m_vid.vlm_keep is not None
    assert not bool(m_vid.dit_keep[:, :, m_vid.dit_keep.shape[-1] // 2 :].any())
    m_empty = cp.compute_prune_masks(
        still, kind="image", mode="priority", drop_rate=0.5, vlm_drop=True,
        valid_mask=torch.zeros((1, h, w), dtype=torch.float32),
    )
    assert m_empty is not None and int(m_empty.dit_keep.sum().item()) == 1
    assert m_empty.vlm_keep is not None and int(m_empty.vlm_keep.sum().item()) == 1

    # `MiniMaxH3Preflight` prices `codec_prune` kept rows accurately while leaving unpruned graphs unchanged.
    keep_rows = torch.zeros(16, dtype=torch.bool)
    keep_rows[:6] = True
    entry = cp.PruneRefEntry(keep_rows)
    refs_pruned = [{"kind": "image", "latent_h": 8, "latent_w": 8, "codec_prune": entry}]
    refs_plain = [{"kind": "image", "latent_h": 8, "latent_w": 8}]
    samples = {
        "samples": comfy.nested_tensor.NestedTensor((
            torch.zeros(1, 24, 2, 16, 16),
            torch.zeros(1, 32, 2, 8),
        ))
    }
    cond_pruned = [[torch.zeros(1, 10, 5376), {"minimax_refs": refs_pruned}]]
    cond_plain = [[torch.zeros(1, 10, 5376), {"minimax_refs": refs_plain}]]
    out_pruned = preflight_mod.MiniMaxH3Preflight.execute(conditioning=cond_pruned, samples=samples)
    out_plain = preflight_mod.MiniMaxH3Preflight.execute(conditioning=cond_plain, samples=samples)
    expected_pruned = cp.pruned_layout(10, 2, 16, 16, 8, None, refs_pruned, None, [entry]).seq_len
    assert out_pruned.args[2] == expected_pruned, (out_pruned.args[2], expected_pruned)
    assert out_plain.args[2] - out_pruned.args[2] == 10
    assert "codec_prune: 6/16 kept" in out_pruned.args[3]
    assert "codec_prune" not in out_plain.args[3]


def main() -> int:
    case("signals & keep masks (image/video/keep_mask/keep_slots)", case_signals_and_masks)
    case("vision_tokens_for_item retains >= 1 token per block", case_vision_tokens_non_empty)
    case("DropWrapper AV & 1-stream H3-Image + RoPE + spark-attn", case_av_and_image_drop_wrapper)
    case("composes with ReleaseReferences (both orders) & LoRA ref_img", case_composes_with_release_and_lora)
    case("step-windowed DropWrapper refuses vlm_drop=True on Step 0", case_step_window_vlm_refusal)
    case("WeakKeyDictionary GC release & exception safety on _cond_video_rows", case_weak_cache_and_exception_restore)
    case("VLM _encode_span pruning & sample_release_references carry codec_prune", case_vlm_span_and_release_draw)
    case("valid_mask intersection & MiniMaxH3Preflight pruned token pricing", case_valid_mask_and_preflight)
    return finish()


if __name__ == "__main__":
    sys.exit(main())

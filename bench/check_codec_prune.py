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


def case_valid_mask_budget_fallback_and_4d() -> None:
    """Verify Bug 1 & Bug 2: priority budget stays in valid tokens, valid-token fallback on empty
    intersection (no corner resurrection or disjoint VLM), 4D video masks, submit_prune CPU detach,
    and temporal alignment of resampled/truncated reference video masks."""
    rc = importlib.import_module("h3x.reference_conditioning")

    # 1. 4D mask layouts (`[T,H,W,1]`, `[T,1,H,W]`, `[1,T,H,W]`) must preserve per-frame masks identically.
    m3 = torch.zeros((22, 128, 128), dtype=torch.float32)
    m3[0, :64, :64] = 1.0        # step 0: top-left only
    m3[21, 64:, 64:] = 1.0       # last step (step 6): bottom-right only
    ref_tok = cp.pool_keep_mask_to_tokens(m3, (7, 4, 4))
    assert bool(ref_tok[0, :2, :2].all()) and not bool(ref_tok[0, 2:, 2:].any())
    assert bool(ref_tok[6, 2:, 2:].all()) and not bool(ref_tok[6, :2, :2].any())
    for label, m4 in (
        ("[T,H,W,1]", m3.unsqueeze(-1)),
        ("[T,1,H,W]", m3.unsqueeze(1)),
        ("[1,T,H,W]", m3.unsqueeze(0)),
    ):
        got = cp.pool_keep_mask_to_tokens(m4, (7, 4, 4))
        assert torch.equal(got, ref_tok), f"4D layout {label} corrupted video mask"
    bad_raised = False
    try:
        cp.pool_keep_mask_to_tokens(torch.zeros((2, 22, 128, 128)), (7, 4, 4))
    except ValueError:
        bad_raised = True
    assert bad_raised, "non-singleton 4D mask must raise ValueError"

    # 2. submit_prune detaches/moves keep_mask and valid_mask on main thread before executor.submit.
    submitted = {}

    class _FakeExec:
        def submit(self, fn, *a, **kw):
            submitted["fn"] = fn
            submitted["args"] = a
            submitted["kwargs"] = kw
            return None

    km_grad = torch.ones((1, 64, 64), dtype=torch.float32, requires_grad=True)
    vm_grad = torch.ones((1, 64, 64), dtype=torch.float32, requires_grad=True)
    cp.submit_prune(_FakeExec(), torch.zeros((1, 64, 64, 3)), keep_mask=km_grad, valid_mask=vm_grad)
    assert not submitted["kwargs"]["keep_mask"].requires_grad and submitted["kwargs"]["keep_mask"].device.type == "cpu"
    assert not submitted["kwargs"]["valid_mask"].requires_grad and submitted["kwargs"]["valid_mask"].device.type == "cpu"

    # 3. Priority budget preservation: high-residual invalid right half must NOT evict valid left half!
    h, w = 256, 256
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    # Valid left half has subtle texture; invalid right half has extreme high-contrast checkerboard.
    img = torch.full((1, h, w, 3), 0.3, dtype=torch.float32)
    subtle = (((yy // 8 + xx // 8) % 2).float() * 0.06).unsqueeze(-1)
    loud = (((yy // 2 + xx // 2) % 2).float() * 0.95).unsqueeze(-1)
    img[0, :, : w // 2] = 0.3 + subtle[:, : w // 2]
    img[0, :, w // 2 :] = loud[:, w // 2 :]
    valid_left = torch.zeros((1, h, w), dtype=torch.float32)
    valid_left[:, :, : w // 2] = 1.0

    # 8x8 = 64 tokens total; 32 valid on left; drop_rate=0.5 -> budget = 32 tokens (all 32 valid tokens!).
    m_pri = cp.compute_prune_masks(
        img, kind="image", mode="priority", drop_rate=0.5, vlm_drop=True, valid_mask=valid_left,
    )
    assert m_pri is not None and m_pri.vlm_keep is not None
    assert not bool(m_pri.dit_keep[0, :, 4:].any()), "invalid right half must be 100% dropped"
    assert int(m_pri.dit_keep[0, :, :4].sum().item()) == 32, (
        f"invalid tokens starved valid priority budget: kept {int(m_pri.dit_keep.sum().item())}/32"
    )
    # Tighter budget (drop_rate=0.75 -> 16 tokens): all 16 must come from valid left half.
    m_pri75 = cp.compute_prune_masks(
        img, kind="image", mode="priority", drop_rate=0.75, vlm_drop=True, valid_mask=valid_left,
    )
    assert m_pri75 is not None
    assert not bool(m_pri75.dit_keep[0, :, 4:].any())
    assert int(m_pri75.dit_keep[0, :, :4].sum().item()) == 16, int(m_pri75.dit_keep.sum().item())

    # Same check on video (`t=22`, 4x4=16 spatial tokens/step * 7 steps = 112 tokens; 56 valid left).
    vid_hi = torch.full((22, 128, 128, 3), 0.3, dtype=torch.float32)
    g_vid = torch.Generator().manual_seed(17)
    vid_hi[:, :, :64] = 0.3 + torch.rand((22, 128, 64, 3), generator=g_vid) * 0.05
    vid_hi[:, :, 64:] = torch.rand((22, 128, 64, 3), generator=g_vid)  # noisy invalid right half
    valid_vid_left = torch.zeros((22, 128, 128), dtype=torch.float32)
    valid_vid_left[:, :, :64] = 1.0
    m_vpri = cp.compute_prune_masks(
        vid_hi, kind="video", mode="priority", drop_rate=0.5, vlm_drop=True, valid_mask=valid_vid_left,
    )
    assert m_vpri is not None
    assert not bool(m_vpri.dit_keep[:, :, 2:].any()), "invalid right half must drop on video"
    assert int(m_vpri.dit_keep[:, :, :2].sum().item()) == 56, int(m_vpri.dit_keep.sum().item())

    # 4. Empty intersection fallback when corner (0,0,0) is INVALID: must keep a VALID token, and
    #    dit_keep & vlm_keep must NEVER be disjoint on stills!
    flat_img = torch.full((1, 256, 256, 3), 0.25, dtype=torch.float32)
    valid_br = torch.zeros((1, 256, 256), dtype=torch.float32)
    valid_br[:, 128:, 128:] = 1.0  # tokens [4:, 4:] valid; (0,0,0) is INVALID
    m_flat = cp.compute_prune_masks(
        flat_img, kind="image", mode="threshold", vlm_drop=True, valid_mask=valid_br,
    )
    assert m_flat is not None and m_flat.vlm_keep is not None
    valid_br_tok = cp.pool_keep_mask_to_tokens(valid_br, tuple(m_flat.dit_keep.shape))
    assert not bool(m_flat.dit_keep[0, 0, 0]), "empty fallback resurrected invalid corner (0,0,0)"
    assert not bool((m_flat.dit_keep & ~valid_br_tok).any()), "dit_keep fallback picked an invalid token"
    assert int(m_flat.dit_keep.sum().item()) == 1
    assert not bool((m_flat.vlm_keep & ~valid_br_tok).any()), "vlm_keep fallback picked an invalid token"
    assert bool((m_flat.dit_keep & m_flat.vlm_keep).any()), "dit_keep and vlm_keep became disjoint"

    # 5. Temporal alignment of resampled (30 fps -> 24 fps) & truncated video `valid_mask` / `keep_mask`.
    # 50 frames at 30 fps -> 40 frames at 24 fps -> truncated to frame_count=39 -> snapped 39 frames (12 steps).
    # Source frames 0..24 have ONLY left half valid; source frames 25..49 have ONLY right half valid.
    # At 30->24 fps, output frame 20 maps to round(20 * 30 / 24) = 25, which falls in latent step 6 (frames 18..21)!
    # Without resampling alignment, raw frame 25 would fall in latent step 8 (frames 22..25) — off by 2 steps!
    raw_frames = torch.rand((50, 128, 128, 3), generator=torch.Generator().manual_seed(3))
    raw_valid = torch.zeros((50, 128, 128), dtype=torch.float32)
    raw_valid[:25, :, :64] = 1.0
    raw_valid[25:, :, 64:] = 1.0

    class _FakeVideoVAE:
        def encode(self, frames):
            t_lat = len(cp.frame_groups(int(frames.shape[0]), cp.MINIMAX_H3_GRID))
            h_lat = int(frames.shape[1]) // 16
            w_lat = int(frames.shape[2]) // 16
            return torch.zeros((1, 24, t_lat, h_lat, w_lat), dtype=torch.float32)

    rec = rc.RuntimeVideoReference(
        frames=raw_frames, loaded_fps=30.0, soundtrack=None, use_vae=True,
        allow_upscale=False, valid_mask=raw_valid,
    )
    vlm_keeps_out: list = []
    _items, blocks = rc._compile_reference_records(
        (rec,), _FakeVideoVAE(), None, 128, 128, 39,
        video_policy="comfy", codec_pruning="priority", drop_rate=50, vlm_drop=True,
        out_vlm_keeps=vlm_keeps_out,
    )
    assert len(blocks) == 1 and "codec_prune" in blocks[0]
    k3d = blocks[0]["codec_prune"].keep.reshape(12, 4, 4)
    # Step 0..4 (output frames 0..16 -> source frames 0..20 < 25): strictly left half valid!
    assert not bool(k3d[:5, :, 2:].any()), "early resampled steps leaked right-half invalid tokens"
    # Step 7..11 (output frames 22..38 -> source frames 28..48 >= 25): strictly right half valid!
    assert not bool(k3d[7:, :, :2].any()), (
        "late resampled steps (including step 7 = out frames 22..25 -> src 28..31) did not align 30fps mask!"
    )
    assert bool(k3d[7:, :, 2:].any())
    # Static 2D `[H, W]` valid_mask on a truncated 24fps video works cleanly too (encoder-only branch as well).
    static_valid = torch.zeros((128, 128), dtype=torch.float32)
    static_valid[:, :64] = 1.0
    rec_static = rc.RuntimeVideoReference(
        frames=raw_frames[:30], loaded_fps=24.0, soundtrack=None, use_vae=False,
        allow_upscale=False, valid_mask=static_valid,
    )
    vlm_only: list = []
    rc._compile_reference_records(
        (rec_static,), None, None, 128, 128, 22,
        video_policy="comfy", codec_pruning="priority", drop_rate=50, vlm_drop=True,
        out_vlm_keeps=vlm_only,
    )
    assert len(vlm_only) == 1 and vlm_only[0] is not None
    assert vlm_only[0][1] == 22 and not bool(vlm_only[0][0][:, :, 2:].any())


def case_preflight_edit_sage_and_surfel_integration() -> None:
    """Verify Bug 3 (Preflight edit_summary, peak branch, malformed mask safety, video_audio UX,
    Sage unpruned ceiling check) and Bug 5 (reference_order, preflight_transform, preflight_graph
    integration for MiniMaxH3SurfelStage)."""
    import comfy.nested_tensor

    preflight_mod = importlib.import_module("h3x.preflight")
    ref_order = importlib.import_module("h3x.reference_order")
    sys.path.insert(0, str(REPO / "bench"))
    import preflight_graph as pg  # noqa: E402
    import preflight_transform as pt  # noqa: E402

    samples = {
        "samples": comfy.nested_tensor.NestedTensor((
            torch.zeros(1, 24, 2, 16, 16),
            torch.zeros(1, 32, 2, 8),
        ))
    }

    # 1. Edit guidance: orig pruned heavily (16->4, -12) with 12 text tokens vs edit unpruned (16) with 10 text tokens.
    #    Unpruned orig is LARGER (by +2 text), but pruned edit is LARGER (by +10 rows)!
    keep_4 = torch.zeros(16, dtype=torch.bool)
    keep_4[:4] = True
    refs_orig = [{"kind": "image", "latent_h": 8, "latent_w": 8, "codec_prune": cp.PruneRefEntry(keep_4)}]
    refs_edit = [{"kind": "image", "latent_h": 8, "latent_w": 8}]
    cond_orig = [[torch.zeros(1, 12, 5376), {"minimax_refs": refs_orig}]]
    cond_edit = [[torch.zeros(1, 10, 5376), {"minimax_refs": refs_edit}]]
    pf_ed = preflight_mod.MiniMaxH3Preflight.execute(
        conditioning=cond_orig, samples=samples, edited_conditioning=cond_edit,
    )
    rep_ed = pf_ed.args[3]
    # Active peak branch must be `edit` (unpruned 16 ref rows + 10 text > pruned 4 ref rows + 12 text).
    orig_unpruned = mm_h3.PackedLayout(12, 2, 16, 16, 8, refs=refs_orig).seq_len
    orig_pruned = orig_unpruned - 12
    edit_seq = mm_h3.PackedLayout(10, 2, 16, 16, 8, refs=refs_edit).seq_len
    assert pf_ed.args[2] == edit_seq, (pf_ed.args[2], edit_seq)
    assert f"original {orig_pruned:,} (unpruned {orig_unpruned:,}, 12 text)" in rep_ed, rep_ed
    assert f"edited {edit_seq:,} (10 text)" in rep_ed, rep_ed

    # 2. Malformed/mismatched codec_prune entry is safely ignored so `sum(by_kind.values()) == total` holds.
    wrong_len_entry = cp.PruneRefEntry(torch.tensor([True, False, False]))  # 3 != 16 rows
    refs_bad = [{"kind": "image", "latent_h": 8, "latent_w": 8, "codec_prune": wrong_len_entry}]
    pf_bad = preflight_mod.MiniMaxH3Preflight.execute(
        conditioning=[[torch.zeros(1, 10, 5376), {"minimax_refs": refs_bad}]],
        samples=samples,
    )
    assert pf_bad.args[2] == edit_seq, "mismatched codec_prune entry must be ignored"
    assert "codec_prune:" not in pf_bad.args[3]

    # 3. video_audio UX: `[codec_prune: ... kept]` sits right after video rows, BEFORE `+ N audio rows`.
    vid_keep = torch.zeros(32, dtype=torch.bool)
    vid_keep[:10] = True
    refs_va = [{
        "kind": "video_audio", "latent_t": 2, "latent_h": 8, "latent_w": 8,
        "ref_audio_t": 12, "codec_prune": cp.PruneRefEntry(vid_keep),
    }]
    pf_va = preflight_mod.MiniMaxH3Preflight.execute(
        conditioning=[[torch.zeros(1, 10, 5376), {"minimax_refs": refs_va}]],
        samples=samples,
    )
    assert "32 rows (128x128, 2 latent frames) [codec_prune: 10/32 kept] + 24 audio rows" in pf_va.args[3], pf_va.args[3]

    # 4. Sage ceiling check runs against peak UNPRUNED length and reports both unpruned & pruned counts.
    #    Build a ref_img block pushing unpruned past `_INT32_FUSED` (99,864) while pruned drops well below it!
    #    latent_t=200, latent_h=32, latent_w=32 -> 200 * 16 * 16 = 51,200 rows per ref; 2 refs -> 102,400 > 99,864.
    big_keep = torch.zeros(51200, dtype=torch.bool)
    big_keep[:1000] = True
    big_entry = cp.PruneRefEntry(big_keep)
    refs_big = [
        {"kind": "video", "latent_t": 200, "latent_h": 32, "latent_w": 32, "ref_audio_t": 0, "codec_prune": big_entry},
        {"kind": "video", "latent_t": 200, "latent_h": 32, "latent_w": 32, "ref_audio_t": 0, "codec_prune": big_entry},
    ]
    orig_bits_fn = preflight_mod._csrc_offset_bits
    preflight_mod._csrc_offset_bits = lambda: 32
    try:
        pf_big = preflight_mod.MiniMaxH3Preflight.execute(
            conditioning=[[torch.zeros(1, 10, 5376), {"minimax_refs": refs_big}]],
            samples=samples,
        )
    finally:
        preflight_mod._csrc_offset_bits = orig_bits_fn
    assert pf_big.args[2] < preflight_mod._INT32_FUSED, pf_big.args[2]
    assert "past the fused int32 crossing" in pf_big.args[3], pf_big.args[3]
    assert "checked against unpruned peak" in pf_big.args[3], pf_big.args[3]
    assert f"pruned {pf_big.args[2]:,}" in pf_big.args[3], pf_big.args[3]

    # 5. Bug 5: MiniMaxH3SurfelStage integration in reference_order, preflight_transform, and preflight_graph.
    surfel_graph = {
        "1": {"class_type": "LoadImage", "inputs": {"image": "bg.png"}},
        "2": {"class_type": "LoadImage", "inputs": {"image": "actor.png"}},
        "3": {"class_type": "LoadImageMask", "inputs": {"image": "actor_mask.png"}},
        "4": {"class_type": "LoadImageMask", "inputs": {"image": "carve.png"}},
        "5": {"class_type": "LoadAudio", "inputs": {"audio": "beat.wav"}},
        "6": {
            "class_type": "MiniMaxH3SurfelStage",
            "inputs": {
                "image": ["1", 0],
                "length": 56,
                "render_mode": "dof_rgb",
                "use_vae": False,
                "actor_image": ["2", 0],
                "actor_mask": ["3", 0],
                "carve_mask": ["4", 0],
                "audio": ["5", 0],
                "beat_speed_gain": 0.5,
            },
        },
        "7": {
            "class_type": "MiniMaxH3AppendCameraTrajectory",
            "inputs": {
                "image": ["1", 0],
                "length": 141,
                "render_mode": "clay",
                "references": ["6", 0],
            },
        },
        "8": {
            "class_type": "MiniMaxH3ReferenceConditioning",
            "inputs": {"references": ["7", 0], "prompt": "test", "width": 1344, "height": 768, "length": 141},
        },
    }
    recs = ref_order.resolve_chain(surfel_graph, "7")
    assert len(recs) == 2

    # Missing image on MiniMaxH3SurfelStage must say "surfel stage node", NOT "sprite trajectory append node".
    bad_no_img = copy.deepcopy(surfel_graph)
    del bad_no_img["6"]["inputs"]["image"]
    try:
        ref_order.resolve_chain(bad_no_img, "6")
        raise AssertionError("MiniMaxH3SurfelStage without image should fail")
    except ref_order.ChainError as exc:
        assert "surfel stage node" in str(exc) and "sprite trajectory" not in str(exc), str(exc)

    # Broken optional link on MiniMaxH3SurfelStage (actor_image / actor_mask / carve_mask / audio) must raise ChainError.
    for opt_field in ("actor_image", "actor_mask", "carve_mask", "audio"):
        bad_opt = copy.deepcopy(surfel_graph)
        bad_opt["6"]["inputs"][opt_field] = ["404", 0]
        try:
            ref_order.resolve_chain(bad_opt, "6")
            raise AssertionError(f"broken {opt_field} should raise ChainError")
        except ref_order.ChainError as exc:
            assert "surfel stage node" in str(exc) and opt_field in str(exc), str(exc)

    # Wrong-slot audio (VHS IMAGE slot 0) on MiniMaxH3SurfelStage must raise ChainError.
    bad_aud_slot = copy.deepcopy(surfel_graph)
    bad_aud_slot["9"] = {"class_type": "VHS_LoadVideo", "inputs": {"video": "v.mp4"}}
    bad_aud_slot["6"]["inputs"]["audio"] = ["9", 0]
    try:
        ref_order.resolve_chain(bad_aud_slot, "6")
        raise AssertionError("VHS slot 0 as SurfelStage audio must raise ChainError")
    except ref_order.ChainError:
        pass

    # preflight_transform: tags surfel_stage (not camera_splat), shows render_mode, traces optional links.
    tr_op = pt._trace_visual_source(surfel_graph, ["6", 1])
    assert tr_op["resize_ops"] == ["surfel_stage"], tr_op
    rep_pt = pt.inspect_graph(surfel_graph, label="surfel_test")
    vrows = {r["role"]: r for r in rep_pt["visual_inputs"]}
    assert "<Video 1> surfel_stage" in vrows, vrows
    assert "mode=dof_rgb" in vrows["<Video 1> surfel_stage"]["h3_transform"], vrows["<Video 1> surfel_stage"]
    assert "use_vae=off" in vrows["<Video 1> surfel_stage"]["h3_transform"], vrows["<Video 1> surfel_stage"]
    assert "<Video 2> camera_splat" in vrows and "mode=clay" in vrows["<Video 2> camera_splat"]["h3_transform"], vrows
    for opt_role in ("<Video 1> actor", "<Video 1> actor_mask", "<Video 1> carve_mask", "<Video 1> beat_audio"):
        assert opt_role in vrows, f"missing optional SurfelStage row {opt_role}: {list(vrows)}"

    # Orphan actor_mask without actor_image triggers WARN.
    orphan_graph = copy.deepcopy(surfel_graph)
    del orphan_graph["6"]["inputs"]["actor_image"]
    rep_orphan = pt.inspect_graph(orphan_graph, label="orphan_actor_mask")
    assert any(f["code"] == "surfel_stage_orphan_actor_mask" for f in rep_orphan["video_findings"]), rep_orphan["video_findings"]

    # preflight_graph.reference_video_report: shows render_mode, handles SurfelStage.length (56 < 141), and use_vae=False.
    media_ins, _pols, _typed = pg._reference_media(surfel_graph["8"]["inputs"], surfel_graph)
    vid_rep = "\n".join(pg.reference_video_report(media_ins, surfel_graph, 141, video_policy="comfy"))
    assert "render_mode=dof_rgb" in vid_rep, vid_rep
    assert "render_mode=clay" in vid_rep, vid_rep
    assert "56f (target 141f -> 56f prepared)" in vid_rep, vid_rep
    assert "SKIPPED (use_vae=False" in vid_rep, vid_rep


def case_release_upstream_with_vlm_drop_and_rebase() -> None:
    """Verify NH-8 (`ReleaseReferences -> PruneReferences` preserves `vlm_drop` 3D MM-RoPE)
    and NH-1 (`rebase_layout_text` works cleanly on `_PrunedLayout` and refuses `vlm_drop` mismatch)."""
    av_dm = _build_av_dm()
    g = torch.Generator().manual_seed(47)
    vid = torch.randn((1, 24) + LATENT_AV, generator=g)
    aud = torch.randn((1, 32, 2, AUDIO_T), generator=g)
    ctx_full = torch.randn(1, TEXT_LEN, TEXT_DIM, generator=g)
    text_rows = torch.tensor([True, False, True, True, False, True, True, True, True, True], dtype=torch.bool)
    ctx_kept = ctx_full[:, text_rows]
    sched = torch.tensor([1.0, 0.6, 0.3, 0.0], dtype=torch.float32)

    pic_lat = torch.randn(1, 24, 1, 4, 4, generator=g)
    vid_lat = torch.randn(1, 24, 2, 4, 4, generator=g)
    pic_keep = torch.tensor([True, False, True, False])
    vid_keep = torch.tensor([True, True, False, False, False, True, False, True])
    # Put `text_rows` ONLY on the visual ref block (the exact NH-8 trigger when Release strips visual refs).
    pic_blk = {"kind": "image", "latent_h": 4, "latent_w": 4, "latent": pic_lat, "codec_prune": cp.PruneRefEntry(pic_keep)}
    vid_blk = {"kind": "video", "latent_t": 2, "latent_h": 4, "latent_w": 4, "ref_audio_t": 0,
               "latent": vid_lat, "codec_prune": cp.PruneRefEntry(vid_keep)}
    refs_vlm = cp.attach_text_rows_to_refs([pic_blk, vid_blk], text_rows)
    payload = {"refs": refs_vlm, "cond_video_latents": [pic_lat, vid_lat]}

    p_base = comfy.model_patcher.ModelPatcher(_AvWrap(av_dm), torch.device("cpu"), torch.device("cpu"))
    prune_fn = cp.DropWrapper(0.0, 1.0)
    av_exec = _as_executor(av_dm.forward, av_dm)

    # Test BOTH full visual release (drops ALL refs -> refs popped) and video-only release (keeps <Picture 1>).
    for end_pct, vid_end_pct, want_ref_segs in ((0.5, 1.0, []), (1.0, 0.5, [("ref_img", 2)])):
        (p_rel,) = rel_refs.MiniMaxH3ReleaseReferences.execute(p_base, end_percent=end_pct, video_end_percent=vid_end_pct)
        rel_fn = next(iter(p_rel.wrappers[_pe.WrappersMP.DIFFUSION_MODEL].values()))[0]
        to_a = {"sample_sigmas": sched, "sigmas": sched[2].reshape(1)}  # release -> prune
        to_b = {"sample_sigmas": sched, "sigmas": sched[2].reshape(1)}  # prune -> release
        to_pre = {"sample_sigmas": sched, "sigmas": sched[0].reshape(1)}  # step 0 before release

        def call_a(to_d, step_idx):
            return rel_fn(
                _as_executor(lambda x2, t2, c2, to2, **kw2: prune_fn(av_exec, x2, t2, c2, to2, **kw2), av_dm),
                [vid, aud], torch.tensor([float(sched[step_idx]) * 1000.0]), ctx_kept, to_d, minimax_payload=payload,
            )

        def call_b(to_d, step_idx):
            return prune_fn(
                _as_executor(lambda x2, t2, c2, to2, **kw2: rel_fn(av_exec, x2, t2, c2, to2, **kw2), av_dm),
                [vid, aud], torch.tensor([float(sched[step_idx]) * 1000.0]), ctx_kept, to_d, minimax_payload=payload,
            )

        with torch.inference_mode():
            call_a(to_pre, 0)
            ya = call_a(to_a, 2)
            yb = call_b(to_b, 2)

        lay_pre = to_pre["minimax_h3_layout"]
        lay_a = to_a["minimax_h3_layout"]
        lay_b = to_b["minimax_h3_layout"]
        assert torch.equal(lay_a.position_ids, lay_b.position_ids), (
            f"NH-8 RoPE mismatch between Release->Prune and Prune->Release (end={end_pct}, vid_end={vid_end_pct})"
        )
        # Target audio/video `t` coordinates MUST NOT jump backward on release!
        t_vid_pre = lay_pre.position_ids[lay_pre.segments[-1][0], 0]
        t_vid_a = lay_a.position_ids[lay_a.segments[-1][0], 0]
        assert float(t_vid_a) == float(t_vid_pre), (
            f"NH-8: target video t shifted from {float(t_vid_pre)} to {float(t_vid_a)} after release"
        )
        assert torch.allclose(ya[0], yb[0], atol=1e-5) and torch.allclose(ya[1], yb[1], atol=1e-5)
        segs_a = h3_layout.segments(to_a, lay_a.seq_len)
        assert [(k, b - a) for a, b, k in segs_a if k == "ref_img"] == want_ref_segs, segs_a

    # NH-1 prune compatibility: rebase_layout_text works cleanly on _PrunedLayout (vlm_drop=False)
    # and runs through av_dm.forward with DropWrapper's _cond_video_rows without shape crash.
    lay_pruned_no_vlm = cp.pruned_layout(
        TEXT_LEN, *LATENT_AV, AUDIO_T, None, [pic_blk], None, [pic_blk["codec_prune"]]
    )
    new_text_len = TEXT_LEN - 3
    rebased = cp.rebase_layout_text(lay_pruned_no_vlm, new_text_len)
    assert rebased.signature[0] == new_text_len
    assert rebased.seq_len == lay_pruned_no_vlm.seq_len - 3
    assert torch.equal(rebased.cond_keep, lay_pruned_no_vlm.cond_keep)
    assert torch.equal(rebased.img_update, lay_pruned_no_vlm.img_update)
    assert float(rebased.position_ids[rebased.segments[-1][0], 0]) == float(
        lay_pruned_no_vlm.position_ids[lay_pruned_no_vlm.segments[-1][0], 0]
    ) - 3.0

    # End-to-end PruneReferences (outer) -> simulated QueryRouter text-rebase (inner):
    ctx_short = ctx_full[:, :new_text_len]
    payload_no_vlm = {"refs": [pic_blk], "cond_video_latents": [pic_lat]}

    def inner_qr_rebase(x2, t2, c2, to2, minimax_payload=None, **kw2):
        p2 = dict(minimax_payload or {})
        p2["layout"] = cp.rebase_layout_text(p2["layout"], int(ctx_short.shape[1]))
        return av_dm.forward(x2, t2, ctx_short, to2, minimax_payload=p2, **kw2)

    with torch.inference_mode():
        y_rebased = prune_fn(
            _as_executor(inner_qr_rebase, av_dm),
            [vid, aud], torch.tensor([500.0]), ctx_full, {}, minimax_payload=payload_no_vlm,
        )
    assert len(y_rebased) == 2 and y_rebased[0].shape == vid.shape

    # vlm_drop=True layout MUST refuse re-basing to a different text length.
    lay_vlm = cp.pruned_layout(
        int(text_rows.sum().item()), *LATENT_AV, AUDIO_T, None, [pic_blk], text_rows, [pic_blk["codec_prune"]]
    )
    try:
        cp.rebase_layout_text(lay_vlm, int(text_rows.sum().item()) - 1)
        raise AssertionError("rebase_layout_text should refuse vlm_drop=True length change")
    except ValueError as exc:
        assert "vlm_drop" in str(exc), str(exc)


def main() -> int:
    case("signals & keep masks (image/video/keep_mask/keep_slots)", case_signals_and_masks)
    case("vision_tokens_for_item retains >= 1 token per block", case_vision_tokens_non_empty)
    case("DropWrapper AV & 1-stream H3-Image + RoPE + spark-attn", case_av_and_image_drop_wrapper)
    case("composes with ReleaseReferences (both orders) & LoRA ref_img", case_composes_with_release_and_lora)
    case("step-windowed DropWrapper refuses vlm_drop=True on Step 0", case_step_window_vlm_refusal)
    case("WeakKeyDictionary GC release & exception safety on _cond_video_rows", case_weak_cache_and_exception_restore)
    case("VLM _encode_span pruning & sample_release_references carry codec_prune", case_vlm_span_and_release_draw)
    case("valid_mask intersection & MiniMaxH3Preflight pruned token pricing", case_valid_mask_and_preflight)
    case("valid_mask priority budget, valid fallback, 4D masks & video mask alignment", case_valid_mask_budget_fallback_and_4d)
    case("Preflight edit/Sage unpruned ceiling & SurfelStage preflight/order integration", case_preflight_edit_sage_and_surfel_integration)
    case("NH-8 Release->Prune vlm_drop RoPE preservation & NH-1 _PrunedLayout rebase", case_release_upstream_with_vlm_drop_and_rebase)
    return finish()


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""The SAM 3.1 Corrections node on the real model, on the patcher class the server uses, with a stock pair in the same process.

`bench/check_sam31_corrections.py` shows the patch arithmetic on stand-ins through the plain `ModelPatcher`. This one
answers what that cannot: with dynamic VRAM set up the way `main.py` sets it up (so the loader returns the dynamic
patcher class), does ComfyUI's own loading give each of two patchers that share ONE model the right first layer? A stock
model and its corrected clone share an instance, and `ModelPatcher.clone_has_same_weights` does not compare object
patches, so if ComfyUI ever treats the two as one loaded model the wrong patch state would be served silently.

It loads one SAM 3.1 pair with ComfyUI's loader, makes the corrected clones with the node's own `corrected`, and then
calls ComfyUI's own nodes on each pair in turn, in both orders, reading the range of what reaches the trunk's first
convolution with a hook on that layer, and which activation the text encoder runs while it encodes:

  the_patcher_is_the_servers      the loaded patcher is the dynamic class; otherwise nothing below is about the server.
  detect_in_turn                  `SAM3_Detect` on stock, corrected, stock, corrected, corrected, stock: 0..1 for the
                                  stock pair and exactly -1..1 for the corrected one, every time, and the range patch
                                  live on the first layer for the corrected pair only. Where ComfyUI's trunk maps the
                                  range itself (core `3f83bfff4` on; `STOCK_MAPS`) the stock pair reads about -1..1
                                  too, and which patch is live is what tells the two apart.
  track_in_turn                   the same through `SAM3_VideoTrack` started from a mask (its resize overshoots, so
                                  stock is about 0..1, or about -1..1 where the trunk maps, and corrected still
                                  exactly -1..1: the clamp is the corrected pair's).
  trunk_call_in_turn              the same through a direct call of the trunk after `load_model_gpu`, the way the
                                  pack's Subject Track signs a person.
  text_in_turn                    the text encoder runs exact GELU when the corrected clip encodes and the shipped
                                  activation when the stock one does, in turn. Where ComfyUI builds the encoder exact
                                  already (core `fb1f86977` on; `STOCK_EXACT`) both run exact GELU and the corrected
                                  clip carries no activation patch.
  memory_in_turn                  `SAM3_VideoTrack` on each pair in turn: the corrected pair's memory selection is
                                  called by ComfyUI's own track node and is what its loader left on the tracker; the
                                  stock pair's run calls it not at all and leaves the stock method there; after every
                                  track the patch holds no tensor on the card and no earlier track's record, and each
                                  corrected track scores its frames with no reset between tracks (2026-10-17).
  multimask_ptr_in_turn           `SAM3_VideoTrack` alternating stock vs `multimask_ptr=True`: transformer tap and
                                  `_forward_propagation` wrapper swap on/off with the active patcher and `last_hs`
                                  and `armed` clear immediately after each run.
  detector_presence_in_turn       `SAM3_Detect` alternating stock vs `detector_presence=True` on `"person:4"` /
                                  `"astronaut:4"`: `SAM3Detector._detect` swaps on/off in turn, and isolates presence
                                  gating by comparing `FIXED` vs `FIXED_ALL`.
  survives_an_offload             each pair read, everything unloaded (`unload_all_models`), all live model patches
                                  seen unpatched on the underlying model, then each pair read again: still its own range
                                  and patches. A full unload in one process; not the partial eviction a long H3 render
                                  provokes on the server.

The frames are made here (a ramp with a block of exact black and one of exact white): nothing depends on what a picture
shows, only on what range reaches the model.

This is NOT the same as a graph on the server's queue, where the executor's cache and its own loading order also take
part; that run is the node's last acceptance. Needs the card and a SAM 3.1 checkpoint; exits 2 without them.

    <comfy venv python> bench/check_sam31_corrections_on_card.py
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "workflows"))

from _lib import card_visible, case, finish, needs  # noqa: E402

needs("a CUDA device (the check is about the server's patcher class on the card)", card_visible())

from h3_config import SEGMENTER  # noqa: E402
from sam3_precision_arms import COMFY, load_model, setup_core  # noqa: E402  (the server-like setup, this folder's own)

torch, mm, comfy, DYNAMIC = setup_core(False, 0)

import torch.nn.functional as F  # noqa: E402

import comfy.clip_model  # noqa: E402
import comfy.model_patcher  # noqa: E402
import comfy.utils  # noqa: E402
import folder_paths  # noqa: E402
from comfy_extras.nodes_sam3 import SAM3_Detect, SAM3_VideoTrack  # noqa: E402

import sam31_corrections as L  # noqa: E402

PATH = folder_paths.get_full_path("checkpoints", SEGMENTER)
needs(f"the segmenter `{SEGMENTER}` under models/checkpoints", PATH is not None)

STOCK, STOCK_CLIP, _ = load_model(torch, comfy, PATH, None, keep_text_projection=True)
FIXED, FIXED_CLIP = L.corrected(STOCK, STOCK_CLIP)
FIXED_ALL, FIXED_ALL_CLIP = L.corrected(STOCK, STOCK_CLIP, multimask_ptr=True, detector_presence=True)
ORDER = ("stock", "corrected", "stock", "corrected", "corrected", "stock")
PAIRS = {"stock": (STOCK, STOCK_CLIP), "corrected": (FIXED, FIXED_CLIP)}
PAIRS_ALL = {"stock": (STOCK, STOCK_CLIP), "corrected": (FIXED_ALL, FIXED_ALL_CLIP)}
#: What ComfyUI's own code does for the stock pair, read here before anything is loaded or patched: from core `3f83bfff4`
#: its trunk maps the range itself, and from `fb1f86977` it builds the text encoder with exact GELU. The cases judge the
#: stock pair by these two, so a fix upstream changes what the check reports and does not turn it red.
STOCK_MAPS = bool(L.core_maps_range(STOCK))
STOCK_EXACT = next(m for m in STOCK_CLIP.cond_stage_model.modules() if isinstance(m, comfy.clip_model.CLIPMLP)).activation is F.gelu

# A smooth ramp with one block of exact black and one of exact white, so "0..1" and "-1..1" are exact at the first layer
# whatever the resize does between samples; four frames, each shifted a little so the tracker has something to follow.
_ramp = torch.linspace(0.2, 0.8, 128)[None, :, None].expand(96, 128, 3).clone()
_ramp[8:40, 8:40] = 0.0
_ramp[56:88, 88:120] = 1.0
FRAMES = torch.stack([torch.roll(_ramp, shifts=2 * k, dims=1) for k in range(4)])
SEED = torch.zeros((1, 96, 128))
SEED[:, 24:72, 40:88] = 1.0


def _first_layer(model):
    return comfy.utils.get_attr(model.model, L.PATCH_EMBED).proj


def _watch(model, call) -> tuple[float, float, bool, bool]:
    """The lowest and highest value that reached the trunk's first convolution during `call`, and whether the range
    patch was live on that layer's module for every frame, and for any."""
    seen = []
    embed = comfy.utils.get_attr(model.model, L.PATCH_EMBED)
    hook = _first_layer(model).register_forward_pre_hook(
        lambda m, i: seen.append((float(i[0].amin()), float(i[0].amax()), isinstance(vars(embed).get("forward"), L.CorrectedRange))))
    try:
        with torch.inference_mode():
            call()
    finally:
        hook.remove()
    assert seen, "nothing reached the first layer"
    return min(s[0] for s in seen), max(s[1] for s in seen), all(s[2] for s in seen), any(s[2] for s in seen)


def _judge(name: str, got: tuple[float, float, bool, bool], slack: float) -> None:
    low, high, live_all, live_any = got
    assert live_all == live_any == (name == "corrected"), f"the {name} pair ran with the range patch live on all/any frames: {live_all}/{live_any}"
    if name == "corrected":
        assert abs(low + 1.0) < 1e-3 and abs(high - 1.0) < 1e-3, f"the corrected pair's first layer saw {low:.3f}..{high:.3f}, not -1..1"
    elif STOCK_MAPS:      # ComfyUI's trunk maps the range itself and does not clamp: the 0..1 slack, doubled by the map
        assert -1.0 - 2 * slack <= low <= -1.0 + 2 * slack and 1.0 - 2 * slack <= high <= 1.0 + 2 * slack, (
            f"the stock pair's first layer saw {low:.3f}..{high:.3f}, not about -1..1 (ComfyUI's trunk maps the range itself)")
    else:
        assert -slack <= low <= slack and 1.0 - slack <= high <= 1.0 + slack, f"the stock pair's first layer saw {low:.3f}..{high:.3f}, not about 0..1"


def _in_turn(run, slack: float) -> str:
    got = []
    for name in ORDER:
        model, clip = PAIRS[name]
        seen = _watch(model, lambda: run(model, clip))
        _judge(name, seen, slack)
        got.append(f"{name} {seen[0]:.2f}..{seen[1]:.2f}")
    return "; ".join(got)


def the_patcher_is_the_servers():
    assert DYNAMIC, "dynamic VRAM could not be set up in this process, so the loader returned the plain patcher class"
    assert isinstance(STOCK, comfy.model_patcher.ModelPatcherDynamic), f"the loaded patcher is {type(STOCK).__name__}"
    assert isinstance(FIXED, comfy.model_patcher.ModelPatcherDynamic), f"the corrected clone is {type(FIXED).__name__}"
    assert FIXED.model is STOCK.model, "the corrected clone has another model instance, so this check is not the shared-instance case"
    stock = L.corrections(STOCK, STOCK_CLIP)       # `text_activation_already_exact` is how ComfyUI built the encoder, not a patch
    assert not any(v for k, v in stock.items() if k != "text_activation_already_exact"), f"the stock pair was patched: {stock}"
    assert bool(stock["text_activation_already_exact"]) == STOCK_EXACT, f"the stock encoder is exact: {STOCK_EXACT}; corrections reads {stock}"
    assert L.corrections(FIXED, FIXED_CLIP)["frames_arrive_mapped"] == STOCK_MAPS, "the corrected pair's range patch does not start as the trunk maps"
    return (f"{type(STOCK).__name__}; the two patchers share one model; ComfyUI's trunk maps the range itself: {STOCK_MAPS}; "
            f"builds the text encoder exact: {STOCK_EXACT}; corrected: {L.corrections(FIXED, FIXED_CLIP)}")


def detect_in_turn():
    def run(model, clip):
        cond = clip.encode_from_tokens_scheduled(clip.tokenize("person:4"))
        SAM3_Detect.execute(model, FRAMES[:1], conditioning=cond, threshold=0.5, individual_masks=True)
    return _in_turn(run, slack=0.02)


def track_in_turn():
    def run(model, clip):
        SAM3_VideoTrack.execute(FRAMES, model, initial_mask=SEED, conditioning=None, detection_threshold=0.5, max_objects=0, detect_interval=1)
    return _in_turn(run, slack=0.3)       # reasoned: the track node's bicubic resize overshoots a hard edge by a tenth or two; a mapped frame would read -1


def trunk_call_in_turn():
    def run(model, clip):
        mm.load_model_gpu(model)
        x = comfy.utils.common_upscale(FRAMES[:1].movedim(-1, 1), 1008, 1008, "bilinear", crop="disabled")
        model.model.diffusion_model.detector.backbone["vision_backbone"].trunk(x.to(device=mm.get_torch_device(), dtype=model.model.get_dtype()))
    return _in_turn(run, slack=0.02)


def text_in_turn():
    got = []
    mlp = next(m for m in STOCK_CLIP.cond_stage_model.modules() if isinstance(m, comfy.clip_model.CLIPMLP))
    for name in ORDER:
        clip = PAIRS[name][1]
        ran = []
        hook = mlp.fc1.register_forward_hook(lambda m, i, o: ran.append(mlp.activation is F.gelu))
        try:
            clip.encode_from_tokens_scheduled(clip.tokenize("person"))
        finally:
            hook.remove()
        assert ran, "the text encoder's MLP did not run"
        want = STOCK_EXACT or name == "corrected"
        assert all(ran) == want and any(ran) == want, f"the {name} text encoder ran exact GELU: {ran}"
        got.append(f"{name} {'exact' if ran[0] else 'shipped'}")
    patched = L.corrections(FIXED, FIXED_CLIP)["text_activation_layers"]
    assert bool(patched) == (not STOCK_EXACT), f"the corrected clip carries {patched} activation patches; ComfyUI builds the encoder exact: {STOCK_EXACT}"
    return "; ".join(got) + ("; ComfyUI builds the encoder exact, so the corrected clip carries no activation patch" if STOCK_EXACT else "")


def memory_in_turn():
    """The memory patch rides the same patcher as the range: ComfyUI's loader puts it on for the corrected pair only."""
    step = L.get_memory_selection_state(FIXED)
    assert isinstance(step, L.MemorySelectionStep) and L.get_memory_selection_state(STOCK) is None, "the pairs do not carry what the node attached"
    tracker = STOCK.model.diffusion_model.tracker
    got = []
    for name in ORDER:
        model, _ = PAIRS[name]
        before = step.selected_history       # no reset between tracks: a pass that runs starts a record of its own
        with torch.inference_mode():
            SAM3_VideoTrack.execute(FRAMES, model, initial_mask=SEED, conditioning=None, detection_threshold=0.5, max_objects=0, detect_interval=1)
        called = step.selected_history is not before and bool(step.selected_history)
        assert not called or step.frame_scores, f"the {name} pair's track ran the patch and scored no frame: its memory was gutted"
        live = isinstance(vars(tracker).get("_prepare_memory_conditioned_features"), L.MemorySelectionStep)
        assert called == live == (name == "corrected"), f"the {name} pair's track: memory selection called {called}, on the tracker after it {live}"
        held = [k for k, v in (("memory tensors", step.retained_bank), ("the decoder's output", step.iou_tap.last_iou_pred),
                               ("earlier tracks' records", step._completed_runs)) if v is not None and len(v)]
        assert not held, f"after the {name} pair's track the patch still holds {held}"
        assert all(t.device.type == "cpu" for t in step.frame_scores.values()), "a kept score is on the card"
        got.append(f"{name} {'selected' if called else 'stock'}")
    return "; ".join(got)


def multimask_ptr_in_turn():
    """`multimask_ptr=True` dynamically patches `_forward_propagation` + decoder transformer and releases refs cleanly."""
    prop_patch = FIXED_ALL.object_patches.get(L.PROPAGATION_PATCH)
    tap_patch = FIXED_ALL.object_patches.get(L.MULTIMASK_TAP_PATCH)
    assert isinstance(prop_patch, L.CorrectedPropagationPtr) and isinstance(tap_patch, L.MultimaskTokenTap), "FIXED_ALL missing multimask ptr patches"
    assert L.PROPAGATION_PATCH not in STOCK.object_patches and L.MULTIMASK_TAP_PATCH not in STOCK.object_patches, "STOCK polluted"
    assert L.PROPAGATION_PATCH not in FIXED.object_patches and L.MULTIMASK_TAP_PATCH not in FIXED.object_patches, "default FIXED enabled optional multimask_ptr"
    tracker = STOCK.model.diffusion_model.tracker
    decoder_xfmr = tracker.sam_mask_decoder.transformer
    got = []
    for name in ORDER:
        model, _ = PAIRS_ALL[name]
        seen = []
        hook = decoder_xfmr.register_forward_pre_hook(
            lambda m, i: seen.append((
                isinstance(vars(tracker).get("_forward_propagation"), L.CorrectedPropagationPtr),
                isinstance(vars(decoder_xfmr).get("forward"), L.MultimaskTokenTap),
                tap_patch.armed,
            ))
        )
        try:
            with torch.inference_mode():
                SAM3_VideoTrack.execute(FRAMES, model, initial_mask=SEED, conditioning=None, detection_threshold=0.5, max_objects=0, detect_interval=1)
        finally:
            hook.remove()
        assert seen, "decoder transformer never ran during track"
        assert all(p == t == (name == "corrected") for p, t, _ in seen), f"{name}: hook saw mismatched patch state {seen}"
        assert any(a for _, _, a in seen) == (name == "corrected"), f"{name}: armed state wrong across track ({seen})"
        assert tap_patch.last_hs is None and not tap_patch.armed, f"{name}: multimask tap retained state after run"
        live_prop = isinstance(vars(tracker).get("_forward_propagation"), L.CorrectedPropagationPtr)
        live_tap = isinstance(vars(decoder_xfmr).get("forward"), L.MultimaskTokenTap)
        assert live_prop == live_tap == (name == "corrected"), f"{name}: live patch state {live_prop}/{live_tap}"
        got.append(f"{name} {'ptr' if live_prop else 'stock'}")
    return "; ".join(got)


def detector_presence_in_turn():
    """`detector_presence=True` swaps `SAM3Detector._detect` in turn and multiplies `sigmoid(presence)` into logits."""
    pres_patch = FIXED_ALL.object_patches.get(L.PRESENCE_PATCH)
    assert isinstance(pres_patch, L.CorrectedDetectorPresence), "FIXED_ALL missing presence patch"
    assert L.PRESENCE_PATCH not in STOCK.object_patches and L.PRESENCE_PATCH not in FIXED.object_patches, "STOCK/FIXED polluted"
    detector = STOCK.model.diffusion_model.detector
    got = []
    for name in ORDER:
        model, clip = PAIRS_ALL[name]
        for prompt in ("person:4", "astronaut:4"):
            cond = clip.encode_from_tokens_scheduled(clip.tokenize(prompt))
            with torch.inference_mode():
                SAM3_Detect.execute(model, FRAMES[:1], conditioning=cond, threshold=0.0, individual_masks=True)
            live = isinstance(vars(detector).get("_detect"), L.CorrectedDetectorPresence)
            assert live == (name == "corrected"), f"{name}/{prompt}: _detect live patched={live}"
        got.append(f"{name} {'presence' if live else 'stock'}")

    diffs = []
    for prompt in ("astronaut:4", "person:4"):
        scores_base = []
        scores_pres = []
        for model, clip, bucket in ((FIXED, FIXED_CLIP, scores_base), (FIXED_ALL, FIXED_ALL_CLIP, scores_pres)):
            cond = clip.encode_from_tokens_scheduled(clip.tokenize(prompt))
            with torch.inference_mode():
                _, bbox_dicts = SAM3_Detect.execute(model, FRAMES[:1], conditioning=cond, threshold=0.0, individual_masks=True)
            bucket.extend(d["score"] for d in bbox_dicts[0])
        assert scores_base and scores_pres, f"no scores returned at threshold=0.0 for {prompt}"
        max_b, max_p = max(scores_base), max(scores_pres)
        assert max_p <= max_b + 1e-6, f"{prompt}: presence gating increased max score {max_b:.5f} -> {max_p:.5f}"
        diffs.append((prompt, max_b, max_p))
    assert any(b - p > 1e-5 for _, b, p in diffs), f"presence gating produced zero score delta across prompts: {diffs}"
    summary = ", ".join(f"{p}:{b:.4f}->{g:.4f}" for p, b, g in diffs)
    return "; ".join(got) + f" ({summary})"


def survives_an_offload():
    """Each pair read, everything unloaded, all model patches gone cleanly, then reloaded intact."""
    def run_detect(model, clip):
        cond = clip.encode_from_tokens_scheduled(clip.tokenize("person:4"))
        SAM3_Detect.execute(model, FRAMES[:1], conditioning=cond, threshold=0.5, individual_masks=True)

    tracker = STOCK.model.diffusion_model.tracker
    decoder_xfmr = tracker.sam_mask_decoder.transformer
    detector = STOCK.model.diffusion_model.detector

    got = []
    for name in ("corrected", "stock", "corrected"):
        model, clip = PAIRS[name]
        _judge(name, _watch(model, lambda: run_detect(model, clip)), 0.02)
        mm.unload_all_models()
        mm.soft_empty_cache()
        layer = comfy.utils.get_attr(STOCK.model, L.PATCH_EMBED)
        assert not isinstance(getattr(layer, "forward"), L.CorrectedRange), "the patch was still on the model after everything was unloaded"
        assert not isinstance(vars(tracker).get("_prepare_memory_conditioned_features"), L.MemorySelectionStep), "memory patch left after unload"
        assert not isinstance(vars(tracker).get("_forward_propagation"), L.CorrectedPropagationPtr), "prop patch left after unload"
        assert not isinstance(vars(decoder_xfmr).get("forward"), L.MultimaskTokenTap), "multimask tap left after unload"
        assert not isinstance(vars(detector).get("_detect"), L.CorrectedDetectorPresence), "presence patch left after unload"
        seen = _watch(model, lambda: run_detect(model, clip))
        _judge(name, seen, 0.02)
        got.append(f"{name} after a reload {seen[0]:.2f}..{seen[1]:.2f}")

    # Full-stack FIXED_ALL offload + track + detect + unload unpatch check.
    with torch.inference_mode():
        cond = FIXED_ALL_CLIP.encode_from_tokens_scheduled(FIXED_ALL_CLIP.tokenize("person:4"))
        SAM3_Detect.execute(FIXED_ALL, FRAMES[:1], conditioning=cond, threshold=0.0, individual_masks=True)
        SAM3_VideoTrack.execute(FRAMES, FIXED_ALL, initial_mask=SEED, conditioning=None, detection_threshold=0.5, max_objects=0, detect_interval=1)
    assert isinstance(vars(tracker).get("_prepare_memory_conditioned_features"), L.MemorySelectionStep)
    assert isinstance(vars(tracker).get("_forward_propagation"), L.CorrectedPropagationPtr)
    assert isinstance(vars(decoder_xfmr).get("forward"), L.MultimaskTokenTap)
    assert isinstance(vars(detector).get("_detect"), L.CorrectedDetectorPresence)
    mm.unload_all_models()
    mm.soft_empty_cache()
    assert not isinstance(vars(tracker).get("_prepare_memory_conditioned_features"), L.MemorySelectionStep), "FIXED_ALL memory leaked after unload"
    assert not isinstance(vars(tracker).get("_forward_propagation"), L.CorrectedPropagationPtr), "FIXED_ALL prop leaked after unload"
    assert not isinstance(vars(decoder_xfmr).get("forward"), L.MultimaskTokenTap), "FIXED_ALL tap leaked after unload"
    assert not isinstance(vars(detector).get("_detect"), L.CorrectedDetectorPresence), "FIXED_ALL presence leaked after unload"
    with torch.inference_mode():
        SAM3_VideoTrack.execute(FRAMES, FIXED_ALL, initial_mask=SEED, conditioning=None, detection_threshold=0.5, max_objects=0, detect_interval=1)
    assert isinstance(vars(tracker).get("_forward_propagation"), L.CorrectedPropagationPtr), "FIXED_ALL prop did not reattach after reload"
    return "; ".join(got) + "; FIXED_ALL clean unpatch+reload ok"


def main() -> int:
    print(f"ComfyUI at {COMFY.name}, dynamic VRAM {'on' if DYNAMIC else 'OFF'}, patcher {type(STOCK).__name__}")
    for fn in (the_patcher_is_the_servers, detect_in_turn, track_in_turn, trunk_call_in_turn, text_in_turn, memory_in_turn,
               multimask_ptr_in_turn, detector_presence_in_turn, survives_an_offload):
        case(fn.__name__, fn)
    return finish()


if __name__ == "__main__":
    sys.exit(main())

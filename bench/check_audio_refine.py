#!/usr/bin/env python3
"""Offline unit tests for `MiniMaxH3AudioRefineMask` (including lossless audio tail chaining)."""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from bench._lib import bootstrap  # noqa: E402

bootstrap()

import torch  # noqa: E402
import comfy.nested_tensor  # noqa: E402
import audio_refine  # noqa: E402


def _make_av_latent(video_t: int = 72, audio_t: int = 405, fill_v: float = 0.25, fill_a: float = 0.0):
    v = torch.full((1, 24, video_t, 48, 64), fill_v, dtype=torch.float32)
    a = torch.full((1, 32, 2, audio_t), fill_a, dtype=torch.float32)
    return {"samples": comfy.nested_tensor.NestedTensor((v, a))}


def check_default_uniform_masks() -> None:
    lat = _make_av_latent(video_t=12, audio_t=65)
    out = audio_refine.MiniMaxH3AudioRefineMask.execute(lat, video_mask=0.0, audio_mask=1.0)
    res = getattr(out, "args", out)[0]
    vm, am = res["noise_mask"].unbind()
    assert tuple(vm.shape) == (1, 1, 12, 48, 64), vm.shape
    assert tuple(am.shape) == (1, 1, 2, 65), am.shape
    assert float(vm.max()) == 0.0 and float(vm.min()) == 0.0
    assert float(am.max()) == 1.0 and float(am.min()) == 1.0


def check_plain_4d_previous_audio_chaining() -> None:
    lat = _make_av_latent(video_t=72, audio_t=405, fill_v=1.5, fill_a=-3.0)
    orig_v, orig_a = lat["samples"].unbind()
    orig_a_copy = orig_a.clone()

    prev_a = torch.arange(32 * 2 * 405, dtype=torch.float32).reshape(1, 32, 2, 405)
    prev_lat = {"samples": prev_a}

    out = audio_refine.MiniMaxH3AudioRefineMask.execute(
        lat,
        video_mask=0.0,
        audio_mask=1.0,
        previous_audio=prev_lat,
        context_audio_steps=65,
    )
    res = getattr(out, "args", out)[0]
    out_v, out_a = res["samples"].unbind()
    vm, am = res["noise_mask"].unbind()

    # Input audio tensor must not be mutated in-place
    assert torch.equal(orig_a, orig_a_copy)
    # Video unchanged and frozen
    assert torch.equal(out_v, orig_v)
    assert float(vm.max()) == 0.0
    # Audio head matches previous tail identically; suffix preserved from target
    assert torch.equal(out_a[..., :65], prev_a[..., -65:])
    assert torch.equal(out_a[..., 65:], orig_a_copy[..., 65:])
    # Audio mask: exact 0.0 on all 65 overlap steps (including seam edge 63, 64), 1.0 on suffix
    assert float(am[..., :65].max()) == 0.0 and float(am[..., :65].min()) == 0.0
    assert float(am[..., 65:].min()) == 1.0 and float(am[..., 65:].max()) == 1.0

    # Channel-major pack_audio alignment check: am[0, 0].reshape(-1) has zeros at [0..64] and [405..469]
    flat = am[0, 0].reshape(-1)
    assert flat.numel() == 2 * 405
    assert bool((flat[:65] == 0.0).all())
    assert bool((flat[65:405] == 1.0).all())
    assert bool((flat[405 : 405 + 65] == 0.0).all())
    assert bool((flat[405 + 65 :] == 1.0).all())


def check_nested_previous_audio_chaining() -> None:
    lat = _make_av_latent(video_t=12, audio_t=120, fill_a=0.0)
    prev_v = torch.zeros((1, 24, 12, 48, 64), dtype=torch.float32)
    prev_a = torch.randn((1, 32, 2, 120), dtype=torch.float32)
    prev_av = {"samples": comfy.nested_tensor.NestedTensor((prev_v, prev_a))}

    out = audio_refine.MiniMaxH3AudioRefineMask.execute(
        lat,
        video_mask=0.0,
        audio_mask=1.0,
        previous_audio=prev_av,
        context_audio_steps=65,
    )
    res = getattr(out, "args", out)[0]
    _, out_a = res["samples"].unbind()
    _, am = res["noise_mask"].unbind()
    assert torch.equal(out_a[..., :65], prev_a[..., -65:])
    assert float(am[..., :65].max()) == 0.0
    assert float(am[..., 65:].min()) == 1.0


def check_error_guards() -> None:
    lat = _make_av_latent(video_t=12, audio_t=100)
    bad_shape = {"samples": torch.zeros((1, 16, 2, 100))}
    for prev, ctx in [
        (bad_shape, 65),
        ({"samples": torch.zeros((1, 32, 2, 100))}, 0),
        ({"samples": torch.zeros((1, 32, 2, 100))}, 100),
        ({"samples": torch.zeros((1, 32, 2, 40))}, 65),
        ({"samples": torch.zeros((1, 32, 100))}, 65),
    ]:
        try:
            audio_refine.MiniMaxH3AudioRefineMask.execute(
                lat, video_mask=0.0, audio_mask=1.0, previous_audio=prev, context_audio_steps=ctx
            )
            raise AssertionError(f"Expected ValueError for ctx={ctx}, shape={prev['samples'].shape}")
        except ValueError:
            pass


def main() -> int:
    for fn in (
        check_default_uniform_masks,
        check_plain_4d_previous_audio_chaining,
        check_nested_previous_audio_chaining,
        check_error_guards,
    ):
        fn()
        print(f"PASS {fn.__name__}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

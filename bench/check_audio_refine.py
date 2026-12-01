#!/usr/bin/env python3
"""Offline unit tests for `MiniMaxH3AudioRefineMask`."""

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


def check_error_guards() -> None:
    non_nested = {"samples": torch.zeros((1, 24, 12, 48, 64), dtype=torch.float32)}
    try:
        audio_refine.MiniMaxH3AudioRefineMask.execute(non_nested, video_mask=0.0, audio_mask=1.0)
        raise AssertionError("Expected ValueError for non-nested latent")
    except ValueError:
        pass


def main() -> int:
    for fn in (
        check_default_uniform_masks,
        check_error_guards,
    ):
        fn()
        print(f"PASS {fn.__name__}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

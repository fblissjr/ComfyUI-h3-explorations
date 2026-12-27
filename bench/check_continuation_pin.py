#!/usr/bin/env python3
"""CPU-only verification for `continuation_pin.py` (`MiniMaxH3ContinuationPin` & `Splice`).

Checks:
1. `overlap_geometry` enforces `17n + 5` and computes the `#12628` `pinned_audio_t` clamp
   (`5 -> (2, 8, 8)`, `22 -> (7, 37, 36)`, `39 -> (12, 65, 65)`).
2. `latent_t_to_frames` round-trips H3 video latent counts (`27 -> 90`, `47 -> 158`, `67 -> 226`).
3. `MiniMaxH3ContinuationPin` attaches `minimax_keyframes` at `0` and `68`, keeps
   `disable_cfg1_optimization=False`, and pins `denoised` (`x0`) bit-exactly (`0.0` max_abs)
   under `audio_scale=4.0` for both head-only (`continue_from`) and dual-edge (`continue_into`),
   leaving target audio token `149` unpinned on `90f / 22f`.
4. `MiniMaxH3ContinuationPin` handles `overlap_frames=5` (`overlap_audio_t == pinned_audio_t == 8`)
   without empty negative-slice indexing.
5. `MiniMaxH3ContinuationSplice` returns `(47, 263)` for 2×90f and `(67, 376)` for 3×90f.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

from _lib import bootstrap, case, finish, refused  # noqa: E402
bootstrap(cpu=True)

import torch  # noqa: E402

import comfy.nested_tensor  # noqa: E402
import comfy.utils  # noqa: E402
import continuation_pin as cp  # noqa: E402


class _FakeModelPatcher:
    def __init__(self):
        self.calls: list[tuple[object, bool]] = []

    def clone(self):
        c = _FakeModelPatcher()
        c.calls = list(self.calls)
        return c

    def set_model_sampler_post_cfg_function(self, fn, disable_cfg1_optimization=False):
        self.calls.append((fn, disable_cfg1_optimization))


def _make_av(seed: int, t_lat: int = 27, h: int = 4, w: int = 4, audio_t: int = 150) -> dict:
    g = torch.Generator().manual_seed(seed)
    v = torch.randn((1, 24, t_lat, h, w), generator=g, dtype=torch.float32)
    a = torch.randn((1, 32, 2, audio_t), generator=g, dtype=torch.float32)
    return {"samples": comfy.nested_tensor.NestedTensor([v, a])}


def main() -> int:
    def _geometry():
        assert cp.overlap_geometry(5) == (2, 8, 8)
        assert cp.overlap_geometry(22) == (7, 37, 36)
        assert cp.overlap_geometry(39) == (12, 65, 65)
        assert cp.latent_t_to_frames(27) == 90
        assert cp.latent_t_to_frames(47) == 158
        assert cp.latent_t_to_frames(67) == 226
        refused(lambda: cp.overlap_geometry(20), "17n+5")
        refused(lambda: cp.latent_t_to_frames(26), "5n+2")

    def _head_only_and_dual_pin():
        fake_inner = SimpleNamespace(model_sampling=SimpleNamespace(audio_scale=4.0))
        target = _make_av(10)
        head = _make_av(20)
        tail = _make_av(30)
        pos_in = [[torch.zeros((1, 4, 8)), {"minimax_keyframes": [{"resolved_frame_index": 42}]}]]

        # 1) Head-only (continue_from)
        m1, p1, rep1 = cp.MiniMaxH3ContinuationPin.execute(
            _FakeModelPatcher(), pos_in, target, overlap_frames=22, head_latent=head
        ).result
        assert len(m1.calls) == 1
        fn1, dis1 = m1.calls[0]
        assert dis1 is False
        kfs1 = p1[0][1]["minimax_keyframes"]
        assert [k["resolved_frame_index"] for k in kfs1] == [42, 0]
        assert len(pos_in[0][1]["minimax_keyframes"]) == 1  # original conditioning untouched
        assert "head@f0" in rep1

        tv, ta = target["samples"].unbind()
        hv, ha = head["samples"].unbind()
        packed, shapes = comfy.utils.pack_latents([tv, ta * 4.0])
        out1 = fn1({"denoised": packed, "model": fake_inner})
        ov1, oa1 = comfy.utils.unpack_latents(out1, shapes)
        assert float((ov1[:, :, :7] - hv[:, :, 20:27]).abs().max().item()) == 0.0
        assert float((oa1[:, :, :, :36] / 4.0 - ha[:, :, :, 113:149]).abs().max().item()) == 0.0
        assert float((oa1[:, :, :, 36:] / 4.0 - ta[:, :, :, 36:]).abs().max().item()) == 0.0
        assert float((ov1[:, :, 7:] - tv[:, :, 7:]).abs().max().item()) == 0.0

        # 2) Dual-edge (continue_into)
        m2, p2, rep2 = cp.MiniMaxH3ContinuationPin.execute(
            _FakeModelPatcher(), pos_in, target, overlap_frames=22, head_latent=head, tail_latent=tail
        ).result
        fn2, dis2 = m2.calls[0]
        assert dis2 is False
        kfs2 = p2[0][1]["minimax_keyframes"]
        assert [k["resolved_frame_index"] for k in kfs2] == [42, 0, 68]
        assert "tail@f68" in rep2

        nv, na = tail["samples"].unbind()
        out2 = fn2({"denoised": packed, "model": fake_inner})
        ov2, oa2 = comfy.utils.unpack_latents(out2, shapes)
        assert float((ov2[:, :, :7] - hv[:, :, 20:27]).abs().max().item()) == 0.0
        assert float((ov2[:, :, 20:27] - nv[:, :, :7]).abs().max().item()) == 0.0
        assert float((ov2[:, :, 7:20] - tv[:, :, 7:20]).abs().max().item()) == 0.0
        assert float((oa2[:, :, :, :36] / 4.0 - ha[:, :, :, 113:149]).abs().max().item()) == 0.0
        assert float((oa2[:, :, :, 113:149] / 4.0 - na[:, :, :, :36]).abs().max().item()) == 0.0
        # Token 149 stays free (#12628)!
        assert float((oa2[:, :, :, 149:] / 4.0 - ta[:, :, :, 149:]).abs().max().item()) == 0.0

    def _overlap5_no_empty_slice():
        fake_inner = SimpleNamespace(model_sampling=SimpleNamespace(audio_scale=4.0))
        target = _make_av(1)
        head = _make_av(2)
        pos_in = [[torch.zeros((1, 4, 8)), {}]]
        m, _p, _r = cp.MiniMaxH3ContinuationPin.execute(
            _FakeModelPatcher(), pos_in, target, overlap_frames=5, head_latent=head
        ).result
        fn, _ = m.calls[0]
        tv, ta = target["samples"].unbind()
        hv, ha = head["samples"].unbind()
        packed, shapes = comfy.utils.pack_latents([tv, ta * 4.0])
        ov, oa = comfy.utils.unpack_latents(fn({"denoised": packed, "model": fake_inner}), shapes)
        assert float((ov[:, :, :2] - hv[:, :, 25:27]).abs().max().item()) == 0.0
        assert float((oa[:, :, :, :8] / 4.0 - ha[:, :, :, 142:150]).abs().max().item()) == 0.0

    def _passthrough_and_splice():
        target = _make_av(10)
        pos_in = [[torch.zeros((1, 4, 8)), {}]]
        mp = _FakeModelPatcher()
        m_out, p_out, rep = cp.MiniMaxH3ContinuationPin.execute(mp, pos_in, target).result
        assert m_out is mp and p_out is pos_in and "none wired" in rep

        c1, c2, c3 = _make_av(1), _make_av(2), _make_av(3)
        s2, r2 = cp.MiniMaxH3ContinuationSplice.execute(c1, c2, overlap_frames=22).result
        v2, a2 = s2["samples"].unbind()
        assert v2.shape[2] == 47 and a2.shape[3] == 263 and "158f" in r2

        s3, r3 = cp.MiniMaxH3ContinuationSplice.execute(
            c1, c2, overlap_frames=22, third_latent=c3
        ).result
        v3, a3 = s3["samples"].unbind()
        assert v3.shape[2] == 67 and a3.shape[3] == 376 and "226f" in r3

    def _refusals():
        c1 = _make_av(1)
        c_short = _make_av(2, t_lat=7, audio_t=37)
        c_bad_hw = _make_av(3, h=6, w=4)
        pos_in = [[torch.zeros((1, 4, 8)), {}]]
        refused(
            lambda: cp.MiniMaxH3ContinuationPin.execute(
                _FakeModelPatcher(), pos_in, c_short, overlap_frames=22, head_latent=c1
            ),
            "smaller than",
        )
        refused(
            lambda: cp.MiniMaxH3ContinuationPin.execute(
                _FakeModelPatcher(), pos_in, c1, overlap_frames=22, head_latent=c_bad_hw
            ),
            "does not match",
        )
        refused(
            lambda: cp.MiniMaxH3ContinuationSplice.execute(c_short, c1, overlap_frames=22),
            "too short",
        )

    case("overlap_geometry_and_frame_conversion", _geometry)
    case("head_only_and_dual_pin_bit_exact_x0", _head_only_and_dual_pin)
    case("overlap5_exact_slice_no_empty_range", _overlap5_no_empty_slice)
    case("passthrough_and_splice_shapes", _passthrough_and_splice)
    case("continuation_pin_refusals", _refusals)
    return finish()


if __name__ == "__main__":
    raise SystemExit(main())

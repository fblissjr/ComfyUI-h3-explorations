#!/usr/bin/env python3
"""`MiniMaxH3FreezeAudio`'s `frozen_rows = noised`, held to core's own sampler.

`audio_freeze.py` has two ways to show the DiT a frozen track. `clean` is
core's inpaint path. `noised` is a diffusion-model wrapper that rests on three
readings of core, and each is run here, not trusted:

- a hard-frozen audio row reaches the wrapper holding the clean track, in the
  stream's own scale (`comfy/model_base.py::MiniMaxH3.scale_latent_inpaint`,
  then the carry undone in `comfy/ldm/minimax/model.py::MiniMaxH3Model.forward`);
- the wrapper runs inside that `forward`, with the audio mask as a keyword;
- the sampler writes the track back over a masked row after every step
  (`comfy/samplers.py::KSamplerX0Inpaint`), whatever the DiT was shown.

So the stand-in DiT here is core's real `MiniMaxH3Model.forward` over a
`_forward` that records what it is handed, under core's real model base, model
patcher, sigmas and `SamplerCustomAdvanced`. Nothing of the DiT's blocks runs.

Cases:

1. `rows_function`: `noise_frozen_rows` on one tensor, with a half-frozen and a
   partly masked row as its controls.
2. `clean_is_cores_path`: the control. With no wrapper every step sees the
   track clean and a zero mask, and the sampler returns the track.
3. `noised_on_the_real_sampler`: with the wrapper every step sees
   `lerp(track, noise, sigma_a)` on one draw and no mask, the first step sees
   noise alone, the sampler still returns the track, and the picture differs
   from the control's because the stand-in's video reads the audio it is shown.
4. `one_channel_and_partial_masks`: a single frozen channel is the only one
   shown noised; a partly masked stream is left exactly as core hands it.
5. `the_node`: its refusals, its pass-through, and that `noised` hands back a
   clone carrying the wrapper while the model it was given is untouched.

CPU only. Run: `"$COMFY/.venv/bin/python" bench/check_freeze_audio_noised_rows.py`
"""

from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from bench._lib import bootstrap, case, finish, refused  # noqa: E402

bootstrap(cpu=True)

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import comfy.conds  # noqa: E402
import comfy.ldm.minimax.model as mm_model  # noqa: E402
import comfy.model_base as mb  # noqa: E402
import comfy.model_patcher as mp  # noqa: E402
import comfy.nested_tensor  # noqa: E402
import comfy.patcher_extension as pe  # noqa: E402
import comfy.samplers as cs  # noqa: E402
import comfy.supported_models as sm  # noqa: E402
from comfy_extras import nodes_custom_sampler as ncs  # noqa: E402


def _load_audio_freeze():
    """`audio_freeze` under a stand-in package, as `check_audio_freeze.py` loads it."""
    pkg = types.ModuleType("_h3pack")
    pkg.__path__ = [str(REPO)]
    sys.modules.setdefault("_h3pack", pkg)
    spec = importlib.util.spec_from_file_location("_h3pack.audio_freeze", REPO / "audio_freeze.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["_h3pack.audio_freeze"] = module
    spec.loader.exec_module(module)
    return module


af = _load_audio_freeze()

VIDEO_SHAPE = (1, 24, 2, 4, 4)
AUDIO_SHAPE = (1, 32, 2, 6)
STEPS = 6
TOL = 2e-5


class _StubModelConfig(sm.MiniMaxH3):
    def __init__(self) -> None:
        super().__init__({"image_model": "minimax_h3"})
        self.unet_config = {}
        self.manual_cast_dtype = None
        self.custom_operations = None

    @staticmethod
    def get_dtype():
        return torch.float32


class _RecordingDiT(nn.Module):
    """Core's own `MiniMaxH3Model.forward` over a `_forward` that records what it is handed.

    `forward` is core's function, unedited: the carry undone, the wrappers
    run, the mask applied to the velocity, the carry put back. `_forward`
    stands in for the blocks. Its video velocity reads the audio it is shown,
    so two presentations of one track give two pictures.
    """

    forward = mm_model.MiniMaxH3Model.forward

    def __init__(self) -> None:
        super().__init__()
        self.dtype = torch.float32
        self.patch_size = (1, 2, 2)
        self.sigma_shift_video = 12.0
        self.sigma_shift_audio = 3.0
        self.calls: list[dict] = []

    def preprocess_text_embeds(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def _forward(self, x, timestep, context, transformer_options={}, minimax_payload=None, denoise_mask=None,
                 audio_denoise_mask=None, **kwargs):
        sigma_v = float((timestep.flatten()[0] / 1000.0).float().clamp(min=1e-6))
        self.calls.append({
            "sigma_v": sigma_v,
            "sigma_a": float(mm_model.time_shift_sigma(sigma_v, self.sigma_shift_video, self.sigma_shift_audio)),
            "audio": x[1].detach().clone(),
            "mask": None if audio_denoise_mask is None else audio_denoise_mask.detach().clone(),
        })
        heard = x[1].mean(dim=(1, 2, 3)).reshape(-1, 1, 1, 1, 1)
        return [x[0] * 0.5 + heard, x[1] * 0.5]


class _StubH3Model(mb.MiniMaxH3):
    def extra_conds(self, **kwargs):
        out = super(mb.MiniMaxH3, self).extra_conds(**kwargs)
        latent_shapes = kwargs.get("latent_shapes")
        if latent_shapes is not None and len(latent_shapes) > 1:
            out["latent_shapes"] = comfy.conds.CONDConstant(latent_shapes)
        out["minimax_payload"] = comfy.conds.CONDConstant({"audio_scale": self.audio_scale()})
        denoise_mask = kwargs.get("denoise_mask")
        if denoise_mask is not None:
            out.update(self.denoise_mask_conds(denoise_mask, latent_shapes))
        return out


def _rig():
    dit = _RecordingDiT()
    base = _StubH3Model(_StubModelConfig(), model_type=mb.ModelType.FLOW_AV, device=torch.device("cpu"),
                        unet_model=lambda **_: dit)
    base.diffusion_model = dit
    patcher = mp.ModelPatcher(base, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
    return dit, base, patcher


def _track() -> torch.Tensor:
    return torch.randn(AUDIO_SHAPE, generator=torch.Generator().manual_seed(11), dtype=torch.float32) * 0.4


def _latent(audio_mask: torch.Tensor):
    video = torch.zeros(VIDEO_SHAPE, dtype=torch.float32)
    video_mask = torch.ones((1, 1) + VIDEO_SHAPE[2:], dtype=torch.float32)
    return {"samples": comfy.nested_tensor.NestedTensor((video, _track())),
            "noise_mask": comfy.nested_tensor.NestedTensor((video_mask, audio_mask))}


def _sample(patcher, base, latent):
    sigmas = cs.calculate_sigmas(base.model_sampling, "simple", STEPS).cpu()
    noise = ncs.RandomNoise.execute(noise_seed=42)[0]
    guider = ncs.BasicGuider.execute(model=patcher, conditioning=[[torch.zeros((1, 2, 8)), {}]])[0]
    out, _ = ncs.SamplerCustomAdvanced.execute(noise, guider, cs.ksampler("euler"), sigmas, latent)
    return out["samples"].unbind()


def _with_wrapper(patcher):
    patched = patcher.clone()
    patched.add_wrapper_with_key(pe.WrappersMP.DIFFUSION_MODEL, af.NOISED_ROWS_WRAPPER_KEY, af.noised_rows_wrapper())
    return patched


def _full_mask(value: float) -> torch.Tensor:
    return torch.full((1, 1) + AUDIO_SHAPE[2:], value, dtype=torch.float32)


def check_rows_function() -> str:
    audio = _track()
    noise = af.noised_rows_noise(audio)
    assert torch.equal(noise, af.noised_rows_noise(audio)), "the draw is not fixed"
    assert abs(float(noise.std()) - 1.0) < 0.2, f"the draw is not unit noise: std {float(noise.std()):.3f}"

    shown, mask, rows = af.noise_frozen_rows(audio, _full_mask(0.0), 0.25, noise)
    assert rows == AUDIO_SHAPE[2] * AUDIO_SHAPE[3], rows
    assert mask is None, "a fully frozen stream should come back with no mask to label by"
    assert torch.allclose(shown, 0.75 * audio + 0.25 * noise, atol=1e-6), "not lerp(track, noise, sigma_a)"
    at_one = af.noise_frozen_rows(audio, _full_mask(0.0), 1.0, noise)[0]
    at_zero = af.noise_frozen_rows(audio, _full_mask(0.0), 0.0, noise)[0]
    assert torch.equal(at_one, noise) and torch.equal(at_zero, audio), "the two ends are not noise and the track"

    # controls: an open stream and a partly masked one are returned as they came
    for value in (1.0, 0.5):
        same, kept, none = af.noise_frozen_rows(audio, _full_mask(value), 0.25, noise)
        assert none == 0 and same is audio and torch.equal(kept, _full_mask(value)), f"mask {value} was touched"

    # one channel frozen, the other partly masked: the mask survives with the frozen channel at one
    mixed = _full_mask(0.5)
    mixed[:, :, 0, :] = 0.0
    shown, mask, rows = af.noise_frozen_rows(audio, mixed, 0.25, noise)
    assert rows == AUDIO_SHAPE[3]
    assert torch.equal(shown[:, :, 1], audio[:, :, 1]), "the partly masked channel was changed"
    assert torch.allclose(shown[:, :, 0], (0.75 * audio + 0.25 * noise)[:, :, 0], atol=1e-6)
    assert mask is not None and bool((mask[:, :, 0] == 1.0).all()) and bool((mask[:, :, 1] == 0.5).all())
    return "lerp on the frozen rows only, on one draw"


def check_clean_is_cores_path() -> str:
    dit, base, patcher = _rig()
    video, audio = _sample(patcher, base, _latent(_full_mask(0.0)))
    assert len(dit.calls) == STEPS, f"{len(dit.calls)} model calls for {STEPS} steps"
    first = dit.calls[0]["audio"]
    for call in dit.calls:
        assert call["mask"] is not None and float(call["mask"].abs().max()) == 0.0, "the zero mask did not arrive"
        assert torch.allclose(call["audio"], first, atol=TOL), "the clean rows changed between steps"
    assert torch.allclose(first, _track(), atol=TOL), \
        f"a frozen row does not reach the DiT as the track: off by {float((first - _track()).abs().max()):.2e}"
    assert torch.allclose(audio / base.audio_scale(), _track(), atol=TOL) or torch.allclose(audio, _track(), atol=TOL), \
        "the sampler did not return the track"
    return "every step sees the track clean under a zero mask"


def check_noised_on_the_real_sampler() -> str:
    dit_c, base_c, patcher_c = _rig()
    video_c, audio_c = _sample(patcher_c, base_c, _latent(_full_mask(0.0)))

    dit, base, patcher = _rig()
    video, audio = _sample(_with_wrapper(patcher), base, _latent(_full_mask(0.0)))
    assert len(dit.calls) == STEPS
    track = _track()
    noise = af.noised_rows_noise(track)
    for i, call in enumerate(dit.calls):
        assert call["mask"] is None, f"step {i}: the DiT was still handed a mask, so the rows are labelled as a condition"
        want = torch.lerp(track, noise, call["sigma_a"])
        off = float((call["audio"] - want).abs().max())
        assert off < TOL, f"step {i} (audio sigma {call['sigma_a']:.4f}): shown rows are {off:.2e} from lerp(track, noise, sigma_a)"
    assert dit.calls[0]["sigma_a"] == 1.0 and torch.allclose(dit.calls[0]["audio"], noise, atol=TOL), \
        "the first step should show noise alone"
    levels = [c["sigma_a"] for c in dit.calls]
    assert levels == sorted(levels, reverse=True) and levels[-1] < levels[0], f"audio levels do not fall: {levels}"
    video_levels = [c["sigma_v"] for c in dit.calls]
    assert all(a < v for a, v in zip(levels[1:], video_levels[1:])), \
        "the rows should ride the audio schedule, which sits under the video one after the first step"

    assert torch.equal(audio, audio_c), "the two presentations returned different audio; both should return the track"
    assert not torch.allclose(video, video_c, atol=1e-3), \
        "the picture is the same under both presentations, so the stand-in never saw the difference"
    # the model the wrapper was cloned from is untouched: a second clean run matches the control
    dit.calls.clear()
    video_again, _ = _sample(patcher, base, _latent(_full_mask(0.0)))
    assert torch.equal(video_again, video_c), "the unwrapped patcher no longer gives the clean presentation"
    return (f"{STEPS} steps on audio sigma {levels[0]:.2f} to {levels[-1]:.2f}; the track comes back; "
            "the picture differs from the clean presentation's")


def check_one_channel_and_partial_masks() -> str:
    one = _full_mask(1.0)
    one[:, :, 0, :] = 0.0
    dit, base, patcher = _rig()
    _sample(_with_wrapper(patcher), base, _latent(one))
    track = _track()
    noise = af.noised_rows_noise(track)
    for i, call in enumerate(dit.calls[1:], start=1):
        want = torch.lerp(track, noise, call["sigma_a"])[:, :, 0]
        assert torch.allclose(call["audio"][:, :, 0], want, atol=TOL), f"step {i}: the frozen channel is not shown noised"
        assert call["mask"] is None, f"step {i}: a mask of ones and zeros should leave nothing to label by"
        assert not torch.allclose(call["audio"][:, :, 1], want, atol=1e-3) or i == 0
    # control: a partly masked stream is core's own business, with or without the wrapper
    seen = []
    for wrap in (False, True):
        dit, base, patcher = _rig()
        _sample(_with_wrapper(patcher) if wrap else patcher, base, _latent(_full_mask(0.5)))
        seen.append(dit.calls)
    for a, b in zip(*seen):
        assert torch.equal(a["audio"], b["audio"]), "the wrapper changed a partly masked stream"
        assert a["mask"] is not None and b["mask"] is not None and torch.equal(a["mask"], b["mask"])
    return "one frozen channel alone is shown noised; a partial mask is left to core"


class _FakeAudioVAE:
    audio_sample_rate = 32000

    @staticmethod
    def spacial_compression_encode() -> int:
        return 800

    @staticmethod
    def encode(samples_last: torch.Tensor) -> torch.Tensor:
        return torch.zeros(1, 32, 2, samples_last.shape[1] // 800)


def check_the_node() -> str:
    latent = {"samples": comfy.nested_tensor.NestedTensor((torch.zeros(VIDEO_SHAPE), torch.zeros(1, 32, 2, 40)))}
    song = {"waveform": torch.randn(1, 2, 32000 * 2), "sample_rate": 32000}
    node = af.MiniMaxH3FreezeAudio
    _, _, patcher = _rig()

    def run(**kw):
        out = node.execute(latent, _FakeAudioVAE(), song, 0.0, kw.pop("audio_mask", 0.0), **kw)
        return getattr(out, "args", out)

    refused(lambda: run(frozen_rows="noised"), "wire the model")
    refused(lambda: run(frozen_rows="noised", model=patcher, audio_mask=0.3), "hard freeze")
    refused(lambda: run(frozen_rows="sideways", model=patcher), "clean", "noised")

    plain = run()
    assert len(plain) == 4 and plain[3] is None, "with no model wired the model output should be empty"
    assert "frozen rows shown clean" in plain[2], plain[2]
    through = run(frozen_rows="clean", model=patcher)
    assert through[3] is patcher, "clean should hand the model on as it came"

    pinned = run(frozen_rows="noised", model=patcher)
    assert pinned[3] is not patcher, "noised should hand back a clone"
    key = af.NOISED_ROWS_WRAPPER_KEY

    def carries(p) -> bool:
        return bool(p.get_wrappers(pe.WrappersMP.DIFFUSION_MODEL, key))

    assert carries(pinned[3]), f"the returned model carries no diffusion-model wrapper under {key}"
    assert not carries(patcher), "the model that was wired in was patched in place"
    assert "frozen rows shown noised" in pinned[2], pinned[2]
    for a, b in zip(plain[0]["noise_mask"].unbind(), pinned[0]["noise_mask"].unbind()):
        assert torch.equal(a, b), "the two presentations wrote different masks; the latent should not change"

    schema = node.define_schema()
    names = [i.id for i in schema.inputs]
    assert names[6:8] == ["frozen_rows", "model"] and names[8:] == ["freeze_spans"], (
        f"unexpected append-only input order: {names}"
    )
    assert names[:6] == ["latent", "audio_vae", "audio", "start_seconds", "audio_mask", "level"], names
    assert len(schema.outputs) == 4, "the model output should be the fourth, after latent, clip_audio and report"
    return "refuses without a model or with a soft mask; clean passes the model through; noised returns a patched clone"


def main() -> int:
    for fn in (
        check_rows_function,
        check_clean_is_cores_path,
        check_noised_on_the_real_sampler,
        check_one_channel_and_partial_masks,
        check_the_node,
    ):
        case(fn.__name__.removeprefix("check_"), fn)
    return finish()


if __name__ == "__main__":
    raise SystemExit(main())

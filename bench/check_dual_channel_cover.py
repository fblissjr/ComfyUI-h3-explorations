#!/usr/bin/env python3
"""Offline CPU tests for `dual_channel_cover.py` (`MiniMaxH3FreezeAudioChannel`, `MiniMaxH3UnfreezeAudioChannel`)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from bench._lib import bootstrap, case, finish  # noqa: E402

bootstrap(cpu=True)
if str(REPO.parent) not in sys.path:
    sys.path.append(str(REPO.parent))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import comfy.latent_formats as lf  # noqa: E402
import comfy.ldm.minimax.model as mm_model  # noqa: E402
import comfy.model_base as mb  # noqa: E402
import comfy.model_patcher as mp  # noqa: E402
import comfy.nested_tensor  # noqa: E402
import comfy.samplers as cs  # noqa: E402
import comfy.supported_models as sm  # noqa: E402
from comfy_extras import nodes_custom_sampler as ncs  # noqa: E402

dc = __import__(f"{REPO.name}.dual_channel_cover", fromlist=["MiniMaxH3FreezeAudioChannel", "MiniMaxH3UnfreezeAudioChannel"])
MiniMaxH3FreezeAudioChannel = dc.MiniMaxH3FreezeAudioChannel
MiniMaxH3UnfreezeAudioChannel = dc.MiniMaxH3UnfreezeAudioChannel


class _FakeAudioVAE:
    audio_sample_rate = 32000

    @staticmethod
    def spacial_compression_encode() -> int:
        return 800

    @staticmethod
    def encode(waveform_btc: torch.Tensor) -> torch.Tensor:
        # [B, N, 2] -> [B, 32, 2, T] deterministic summary for unit checks.
        b, n, c = waveform_btc.shape
        t = n // 800
        blocks = waveform_btc[:, : t * 800, :].reshape(b, t, 800, c).mean(dim=2)  # [B, T, 2]
        out = blocks.permute(0, 2, 1).unsqueeze(1).repeat(1, 32, 1, 1)  # [B, 32, 2, T]
        return out.to(torch.float32)


def _make_av_latent(video_t: int = 3, audio_t: int = 10):
    v = torch.zeros((1, 24, video_t, 4, 4), dtype=torch.float32)
    a = torch.zeros((1, 32, 2, audio_t), dtype=torch.float32)
    return {"samples": comfy.nested_tensor.NestedTensor((v, a))}


def _assert_raises(fn, *args, **kwargs) -> None:
    try:
        fn(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError(f"Expected ValueError from {fn}")


def check_freeze_channel_mask_and_gain() -> None:
    lat = _make_av_latent(video_t=3, audio_t=10)
    t = torch.arange(10 * 800, dtype=torch.float32) / 32000.0
    left_sig = 0.8 * torch.sin(2.0 * torch.pi * 440.0 * t)
    right_sig = torch.zeros_like(left_sig)
    audio = {"waveform": torch.stack([left_sig, right_sig], dim=0).unsqueeze(0), "sample_rate": 32000}

    out, clip_audio, report = MiniMaxH3FreezeAudioChannel.execute(
        lat,
        _FakeAudioVAE(),
        audio,
        start_seconds=0.0,
        frozen_channel="left",
        gain_db=-10.0,
        mono_mix=True,
        level="clip_guard",
    )
    v, a = out["samples"].unbind()
    assert tuple(v.shape) == (1, 24, 3, 4, 4)
    assert tuple(a.shape) == (1, 32, 2, 10)
    # Channel 0 received non-zero encoded data; channel 1 stayed untouched zeros.
    assert float(a[:, :, 0, :].abs().max()) > 0.0
    assert float(a[:, :, 1, :].abs().max()) == 0.0
    # Nested mask has video=1.0, audio ch0=0.0, ch1=1.0.
    vm, am = out["noise_mask"].unbind()
    assert float(vm.min()) == 1.0 and float(vm.max()) == 1.0
    assert float(am[:, :, 0, :].max()) == 0.0 and float(am[:, :, 1, :].min()) == 1.0
    # Mono-mixed balanced clip_audio matches L == R and gain = -10 dB over 0.4 mean.
    w_clip = clip_audio["waveform"]
    assert torch.allclose(w_clip[:, 0], w_clip[:, 1], atol=1e-6)
    expected_peak = 0.4 * (10.0 ** (-10.0 / 20.0))
    assert abs(float(w_clip.abs().max()) - expected_peak) < 2e-3
    assert "channel=left" in report

    # Right-channel freeze leaves left open.
    out_r, _, _ = MiniMaxH3FreezeAudioChannel.execute(
        lat, _FakeAudioVAE(), audio, start_seconds=0.0, frozen_channel="right", gain_db=-6.0, mono_mix=True, level="clip_guard"
    )
    _, a_r = out_r["samples"].unbind()
    _, am_r = out_r["noise_mask"].unbind()
    assert float(a_r[:, :, 0, :].abs().max()) == 0.0
    assert float(a_r[:, :, 1, :].abs().max()) > 0.0
    assert float(am_r[:, :, 0, :].min()) == 1.0 and float(am_r[:, :, 1, :].max()) == 0.0

    # Flat incoming noise_mask is refused explicitly.
    flat = dict(lat, noise_mask=torch.ones((1, 1, 3, 4, 4), dtype=torch.float32))
    _assert_raises(MiniMaxH3FreezeAudioChannel.execute, flat, _FakeAudioVAE(), audio)


def check_unfreeze_detection_and_refusals() -> None:
    lat = _make_av_latent(video_t=3, audio_t=10)
    v_s1 = torch.full((1, 24, 3, 4, 4), 2.0, dtype=torch.float32)
    a_s1 = torch.zeros((1, 32, 2, 10), dtype=torch.float32)
    a_s1[:, :, 0, :] = 1.25  # frozen left leftover
    a_s1[:, :, 1, :] = 3.50  # carried open right state
    v_x0 = torch.zeros_like(v_s1)
    a_x0 = torch.zeros_like(a_s1)
    a_x0[:, :, 1, :] = 0.75  # clean unscaled open right x0

    vm = torch.ones((1, 1, 3, 4, 4), dtype=torch.float32)
    am = torch.ones((1, 1, 2, 10), dtype=torch.float32)
    am[:, :, 0, :] = 0.0
    samples = {"samples": comfy.nested_tensor.NestedTensor((v_s1, a_s1)), "noise_mask": comfy.nested_tensor.NestedTensor((vm, am))}
    denoised = {"samples": comfy.nested_tensor.NestedTensor((v_x0, a_x0))}

    out_lat, noise_obj, rep = MiniMaxH3UnfreezeAudioChannel.execute(samples, denoised, noise_seed=1234, channel="from_mask")
    assert "noise_mask" not in out_lat
    out_v, out_a = out_lat["samples"].unbind()
    assert torch.allclose(out_v, v_s1)
    assert torch.allclose(out_a[:, :, 0, :], torch.full((1, 32, 10), 0.75))
    assert torch.allclose(out_a[:, :, 1, :], torch.full((1, 32, 10), 3.50))
    assert noise_obj.seed == 1234
    nv, na = noise_obj.generate_noise(lat).unbind()
    assert float(nv.abs().max()) == 0.0
    assert float(na[:, :, 1, :].abs().max()) == 0.0
    assert float(na[:, :, 0, :].abs().max()) > 0.0
    assert "channel=left" in rep

    # Invalid masks are refused under channel="from_mask".
    no_mask = {"samples": samples["samples"]}
    _assert_raises(MiniMaxH3UnfreezeAudioChannel.execute, no_mask, denoised, 1234, "from_mask")
    both_frozen = {"samples": samples["samples"], "noise_mask": comfy.nested_tensor.NestedTensor((vm, torch.zeros_like(am)))}
    _assert_raises(MiniMaxH3UnfreezeAudioChannel.execute, both_frozen, denoised, 1234, "from_mask")
    both_open = {"samples": samples["samples"], "noise_mask": comfy.nested_tensor.NestedTensor((vm, torch.ones_like(am)))}
    _assert_raises(MiniMaxH3UnfreezeAudioChannel.execute, both_open, denoised, 1234, "from_mask")


class _StubModelConfig(sm.MiniMaxH3):
    def __init__(self) -> None:
        super().__init__({"image_model": "minimax_h3"})
        self.unet_config = {}
        self.manual_cast_dtype = None
        self.custom_operations = None

    @staticmethod
    def get_dtype():
        return torch.float32


class _StubH3DiffModel(nn.Module):
    """Minimal H3-compatible DiT stub reproducing ModelSamplingAV's forward carry conversion."""

    def __init__(self, target_v: torch.Tensor, target_a: torch.Tensor) -> None:
        super().__init__()
        self.dtype = torch.float32
        self.patch_size = (1, 2, 2)
        self.register_buffer("target_v", target_v.clone())
        self.register_buffer("target_a", target_a.clone())

    def preprocess_text_embeds(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def forward(self, x, timestep, context=None, transformer_options=None, minimax_payload=None, denoise_mask=None, audio_denoise_mask=None, **kwargs):
        transformer_options = transformer_options or {}
        scale = float((minimax_payload or {}).get("audio_scale", 1.0))
        audio_src = x[1]
        sigma_v = (timestep.flatten()[0] / 1000.0).float().clamp(min=1e-6)
        sigma_a = mm_model.time_shift_sigma(sigma_v, 12.0, 3.0)
        carry = (sigma_a / sigma_v).to(audio_src.dtype)
        ax = audio_src * carry

        # Non-trivial velocity predicting shifted target from current noisy state + cross-ear coupling.
        other_mean = ax.flip(dims=[2]) * 0.25
        v_v = (x[0] - self.target_v) / sigma_v.clamp(min=0.05) * 0.5
        v_a = (ax - (self.target_a + other_mean)) / sigma_a.clamp(min=0.05) * 0.5
        out = [v_v, v_a]
        if denoise_mask is not None:
            out[0] = out[0] * denoise_mask
        if audio_denoise_mask is not None:
            out[1] = out[1] * audio_denoise_mask
        if scale != 1.0:
            out[1] = (1.0 - scale) * ax + (1.0 + (scale - 1.0) * sigma_a) * out[1]
        return out


class _StubH3Model(mb.MiniMaxH3):
    def extra_conds(self, **kwargs):
        out = super(mb.MiniMaxH3, self).extra_conds(**kwargs)
        latent_shapes = kwargs.get("latent_shapes")
        if latent_shapes is not None and len(latent_shapes) > 1:
            out["latent_shapes"] = comfy.conds.CONDConstant(latent_shapes)
        out["minimax_payload"] = comfy.conds.CONDConstant({"audio_scale": self.audio_scale()})
        denoise_mask = kwargs.get("denoise_mask")
        if denoise_mask is not None:
            out.update(self._denoise_mask_conds(denoise_mask, latent_shapes))
        return out


def check_carried_flow_sampler_parity() -> None:
    torch.manual_seed(7)
    target_v = torch.randn((1, 24, 2, 4, 4), dtype=torch.float32) * 0.5
    target_a = torch.randn((1, 32, 2, 6), dtype=torch.float32) * 0.5
    cfg = _StubModelConfig()
    diff = _StubH3DiffModel(target_v, target_a)
    base = _StubH3Model(cfg, model_type=mb.ModelType.FLOW_AV, device=torch.device("cpu"), unet_model=lambda **_: diff)
    base.diffusion_model = diff
    patcher = mp.ModelPatcher(base, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))

    sigmas = cs.calculate_sigmas(base.model_sampling, "simple", 6).cpu()
    high_sig, low_sig = ncs.SplitSigmas.execute(sigmas, step=3)
    sampler = cs.ksampler("euler")
    cond = [[torch.zeros((1, 2, 8), dtype=torch.float32), {}]]

    v_init = torch.zeros_like(target_v)
    a_init = torch.zeros_like(target_a)
    a_init[:, :, 0, :] = 0.35
    vm = torch.ones((1, 1, 2, 4, 4), dtype=torch.float32)
    am = torch.ones((1, 1, 2, 6), dtype=torch.float32)
    am[:, :, 0, :] = 0.0
    lat1 = {"samples": comfy.nested_tensor.NestedTensor((v_init, a_init)), "noise_mask": comfy.nested_tensor.NestedTensor((vm, am))}

    # Path A: Actual ComfyUI nodes (SamplerCustomAdvanced -> MiniMaxH3UnfreezeAudioChannel -> SamplerCustomAdvanced).
    noise1 = ncs.RandomNoise.execute(noise_seed=42)[0]
    guider1 = ncs.BasicGuider.execute(model=patcher, conditioning=cond)[0]
    s1_out, s1_den = ncs.SamplerCustomAdvanced.execute(noise1, guider1, sampler, high_sig, lat1)
    u_lat, u_noise, _ = MiniMaxH3UnfreezeAudioChannel.execute(s1_out, s1_den, noise_seed=999, channel="from_mask")
    guider2 = ncs.BasicGuider.execute(model=patcher, conditioning=cond)[0]
    node_final, _ = ncs.SamplerCustomAdvanced.execute(u_noise, guider2, sampler, low_sig, u_lat)

    # Path B: Explicit manual Stage-1 -> Stage-2 probe logic (matching run_dual_channel_cover_probe.py).
    n_stage1 = cs.prepare_noise if hasattr(cs, "prepare_noise") else None
    del n_stage1
    noise_t1 = noise1.generate_noise(lat1)
    captured = {}

    def _cb(step, x0, x, total_steps):
        if step == total_steps - 1:
            captured["x0_R"] = x0.unbind()[1][:, :, 1:2, :].detach().cpu() / float(base.audio_scale())

    g1 = cs.CFGGuider(patcher)
    g1.set_conds(cond, [])
    g1.set_cfg(1.0)
    m_s1 = g1.sample(noise_t1, lat1["samples"], sampler, sigmas[:4], denoise_mask=lat1["noise_mask"], callback=_cb, disable_pbar=True, seed=42)
    mv, ma = m_s1.unbind()
    m_lat2 = comfy.nested_tensor.NestedTensor((mv, torch.cat([captured["x0_R"], ma[:, :, 1:2, :]], dim=2)))
    gen_m = torch.Generator(device="cpu").manual_seed(999)
    eps_m = torch.randn((1, 32, 1, 6), generator=gen_m, dtype=torch.float32)
    m_noise2 = comfy.nested_tensor.NestedTensor((torch.zeros_like(mv), torch.cat([eps_m, torch.zeros_like(eps_m)], dim=2)))
    g2 = cs.CFGGuider(patcher)
    g2.set_conds(cond, [])
    g2.set_cfg(1.0)
    manual_final = g2.sample(m_noise2, m_lat2, sampler, sigmas[3:], denoise_mask=None, callback=None, disable_pbar=True, seed=42)

    nv, na = node_final["samples"].unbind()
    mv_f, ma_f = manual_final.unbind()
    err_v = float((nv - mv_f).abs().max())
    err_a = float((na - ma_f).abs().max())
    assert err_v < 1e-6, f"video carry mismatch: max_abs_err={err_v}"
    assert err_a < 1e-6, f"audio carry mismatch: max_abs_err={err_a}"


def main() -> int:
    for fn in (
        check_freeze_channel_mask_and_gain,
        check_unfreeze_detection_and_refusals,
        check_carried_flow_sampler_parity,
    ):
        case(fn.__name__, fn)
    return finish()


if __name__ == "__main__":
    raise SystemExit(main())

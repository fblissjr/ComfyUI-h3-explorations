"""Synthesize `Qwen3-VL-32B` vision-tower feature-map ("talisman") PNGs from H3 control vectors or J-Lens words.

Implements `bench/control_vectors.py talisman`:
- Pulls a control vector (`.safetensors` / bank stem) or J-Lens word direction (`--words` / `--against-words`)
  into `5120`-D `Qwen3-VL` space alongside its QR-orthonormalized Pole-A erasure basis `V_r` (`J_wiener`).
- Materializes a standalone VBAR-free `fp32` `Qwen3VLVisionModel` (`ops=torch.nn`, `~2.4 GB` VRAM) with an
  out-of-place pure-PyTorch split-half RoPE context manager (`< 1e-5` parity vs `comfy_kitchen`) to bypass
  ComfyUI's VBAR shared-cast-buffer recycle and non-differentiable custom CUDA RoPE.
- Optimizes `fp32` `1/f^alpha` 2D Fourier + Lucid RGB decorrelation + spatial jitter (`--mode smooth`, Row 2)
  or direct pixel logits (`--mode rawpx`, Row 1) to maximize DeepStack ViT cosine while penalizing Pole-A `V_r`
  energy, writing PNGs under `$H3_OUTPUT_DIR/talismans` (never inside `data/` or the repo).
- Supports `--dry-run` (`0 GB` VRAM, pure CPU) to resolve targets and self-test Fourier/RoPE/phase-scramble math
  safely even while the GPU is busy.
"""

from __future__ import annotations

import argparse
import contextlib
import inspect
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

import control_vector_nodes as cv_nodes
import control_vectors as cv
import j_lens
from workflows import h3_config, h3_env

from . import helpers as _h

# Empirical ImageNet RGB color correlation sqrt matrix (Olah, Mordvintsev & Schubert 2017, Lucid)
LUCID_COLOR_CORR_SVD_SQRT = np.asarray(
    [
        [0.26, 0.09, 0.02],
        [0.27, 0.00, -0.05],
        [0.27, -0.09, 0.03],
    ],
    dtype=np.float32,
)


def _check_gpu_free_of_peers(limit_mb: float = 1500.0) -> None:
    """Refuse to start GPU synthesis if another non-ComfyUI CUDA process holds > `limit_mb` MiB VRAM."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except Exception:
        return
    if not out:
        return
    my_pid = os.getpid()
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        pid, pname, mem_mb = int(parts[0]), parts[1], float(parts[2])
        if pid == my_pid:
            continue
        try:
            cmdline = Path(f"/proc/{pid}/cmdline").read_text(errors="ignore").replace("\x00", " ")
        except Exception:
            cmdline = pname
        if "main.py" in cmdline and "ComfyUI" in cmdline:
            continue
        if mem_mb > limit_mb:
            raise RuntimeError(
                f"Another CUDA job is active on the GPU (pid={pid}, mem={mem_mb:.0f} MiB); "
                "refusing to collide (pass --allow-shared-gpu only if intentional)."
            )


def phase_scramble_rgb(img_u8: np.ndarray, seed: int = 20261201) -> np.ndarray:
    """2D-FFT phase-scrambled control with matched spatial amplitude spectrum and per-channel histogram."""
    rng = np.random.default_rng(seed)
    h, w, _ = img_u8.shape
    rand_phase = rng.uniform(-math.pi, math.pi, size=(h, w))
    rand_phase = 0.5 * (rand_phase - np.flipud(np.fliplr(rand_phase)))
    rand_phase[0, 0] = 0.0
    out = np.zeros_like(img_u8, dtype=np.float32)
    for c in range(3):
        ch = img_u8[:, :, c].astype(np.float64)
        f_spec = np.fft.fft2(ch)
        mag = np.abs(f_spec)
        orig_phase = np.angle(f_spec)
        new_phase = rand_phase.copy()
        new_phase[0, 0] = orig_phase[0, 0]
        rec = np.fft.ifft2(mag * np.exp(1j * new_phase)).real
        order_rec = np.argsort(rec.ravel())
        sorted_orig = np.sort(ch.ravel())
        matched = np.empty_like(sorted_orig)
        matched[order_rec] = sorted_orig
        out[:, :, c] = matched.reshape(h, w)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def make_pt_apply_rope(rope_matrix_fn: Any):
    """Out-of-place pure-PyTorch split-half RoPE matching `comfy_kitchen.apply_rope_split_half`."""

    def _pt_apply_rope(xq: torch.Tensor, xk: torch.Tensor, freqs_cis: Any):
        matrix = rope_matrix_fn(freqs_cis)
        if matrix.ndim == 5:
            matrix = matrix.unsqueeze(0)
        q_ndim, k_ndim = xq.ndim, xk.ndim
        if q_ndim == 3:
            xq = xq.unsqueeze(0)
        if k_ndim == 3:
            xk = xk.unsqueeze(0)
        half = xq.shape[-1] // 2
        m00 = matrix[..., 0, 0]
        m01 = matrix[..., 0, 1]
        m10 = matrix[..., 1, 0]
        m11 = matrix[..., 1, 1]

        def _rot(t: torch.Tensor) -> torch.Tensor:
            tf = t.float()
            t1, t2 = tf[..., :half], tf[..., half:]
            o1 = t1 * m00 + t2 * m01
            o2 = t1 * m10 + t2 * m11
            return torch.cat((o1, o2), dim=-1).to(dtype=t.dtype)

        q_out, k_out = _rot(xq), _rot(xk)
        if q_ndim == 3:
            q_out = q_out.squeeze(0)
        if k_ndim == 3:
            k_out = k_out.squeeze(0)
        return q_out, k_out

    return _pt_apply_rope


@contextlib.contextmanager
def patch_qwen35_rope_differentiable():
    """Temporarily replace `comfy.text_encoders.qwen35.apply_rope` with autograd-safe pure-PyTorch RoPE."""
    import comfy.text_encoders.llama as llama_mod
    import comfy.text_encoders.qwen35 as qwen35_mod

    orig_fn = qwen35_mod.apply_rope
    qwen35_mod.apply_rope = make_pt_apply_rope(llama_mod.rope_matrix)
    try:
        yield
    finally:
        qwen35_mod.apply_rope = orig_fn


def build_fourier_scale(h: int, w: int, alpha: float, device: torch.device | str) -> torch.Tensor:
    """Normalized 2D `rfft2` power-law decay `1 / (fx^2 + fy^2 + f0^2)^(alpha/2)` with unit RMS."""
    fy = torch.fft.fftfreq(h, d=1.0, device=device, dtype=torch.float32)
    fx = torch.fft.rfftfreq(w, d=1.0, device=device, dtype=torch.float32)
    freq_sq = fy[:, None] ** 2 + fx[None, :] ** 2
    f0 = 1.0 / float(max(h, w))
    raw_scale = 1.0 / torch.pow(freq_sq + f0 * f0, float(alpha) / 2.0)
    rms = torch.sqrt(torch.mean(raw_scale * raw_scale)).clamp_min(1e-12)
    return raw_scale / rms


def lucid_color_matrix(device: torch.device | str) -> torch.Tensor:
    col_norms = np.linalg.norm(LUCID_COLOR_CORR_SVD_SQRT, axis=0)
    m_norm = LUCID_COLOR_CORR_SVD_SQRT / float(np.max(col_norms))
    return torch.from_numpy(m_norm.astype(np.float32)).to(device=device)


def _apply_jitter(img_bchw: torch.Tensor, gen: torch.Generator, roll_px: int = 16, pad_px: int = 12) -> torch.Tensor:
    _, _, h, w = img_bchw.shape
    shifts = torch.randint(-roll_px, roll_px + 1, (2,), generator=gen, device="cpu").tolist()
    x = torch.roll(img_bchw, shifts=(int(shifts[0]), int(shifts[1])), dims=(2, 3))
    x_pad = F.pad(x, (pad_px, pad_px, pad_px, pad_px), mode="reflect")
    hp, wp = int(x_pad.shape[2]), int(x_pad.shape[3])
    min_crop = max(64, h - 16)
    crop_sz = int(torch.randint(min_crop, hp + 1, (1,), generator=gen, device="cpu").item())
    y0 = int(torch.randint(0, max(0, hp - crop_sz) + 1, (1,), generator=gen, device="cpu").item())
    x0 = int(torch.randint(0, max(0, wp - crop_sz) + 1, (1,), generator=gen, device="cpu").item())
    cropped = x_pad[:, :, y0 : y0 + crop_sz, x0 : x0 + crop_sz]
    return F.interpolate(cropped, size=(h, w), mode="bilinear", align_corners=False)


class DifferentiableQwenVisionWrapper:
    """Differentiable `Qwen3VL.preprocess_embed` -> `visual(flatten, grid)` wrapper."""

    def __init__(
        self,
        visual_module: Any,
        *,
        patch_size: int = 16,
        temporal_patch_size: int = 2,
        merge_size: int = 2,
        min_pixels: int = 3136,
        max_pixels: int = 12845056,
        image_mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
        image_std: tuple[float, float, float] = (0.5, 0.5, 0.5),
        device: torch.device | str = "cuda",
    ) -> None:
        self.visual = visual_module
        self.patch_size = int(patch_size)
        self.temporal_patch_size = int(temporal_patch_size)
        self.merge_size = int(merge_size)
        self.min_pixels = int(min_pixels)
        self.max_pixels = int(max_pixels)
        self.device = torch.device(device)
        self.mean = torch.tensor(image_mean, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(image_std, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)

    def forward(self, img_bchw: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        from comfy.text_encoders.qwen_vl import qwen2vl_patchify, smart_resize

        if img_bchw.ndim != 4 or int(img_bchw.shape[0]) != 1 or int(img_bchw.shape[1]) != 3:
            raise ValueError(f"Expected [1, 3, H, W] RGB tensor, got {tuple(img_bchw.shape)}")
        _, _, h, w = img_bchw.shape
        h_bar, w_bar = smart_resize(
            int(h), int(w), self.patch_size * self.merge_size, self.min_pixels, self.max_pixels
        )
        img_rs = F.interpolate(img_bchw, size=(h_bar, w_bar), mode="bilinear", align_corners=False)
        normed = (img_rs - self.mean) / self.std
        rep = normed.repeat(self.temporal_patch_size, 1, 1, 1)
        flatten_patches, _ = qwen2vl_patchify(rep, self.patch_size, self.temporal_patch_size, self.merge_size)
        grid_cpu = torch.tensor(
            [[1, int(h_bar) // self.patch_size, int(w_bar) // self.patch_size]],
            dtype=torch.long,
            device="cpu",
        )
        with patch_qwen35_rope_differentiable():
            out = self.visual(flatten_patches.to(device=self.device, dtype=torch.float32), grid_cpu)
        if isinstance(out, tuple) and len(out) == 2:
            return out[0], list(out[1])
        return out, []


def _build_resident_vision_tower(clip: Any, enc_ckpt_path: Path, device: torch.device) -> tuple[Any, Any, str]:
    from comfy.text_encoders.qwen3vl import (
        QWEN3VL_CONFIGS,
        QWEN3VL_VISION,
        QWEN3VL_VISION_COMMON,
        Qwen3VLVisionModel,
    )

    te = clip.cond_stage_model
    sdclip = getattr(te, getattr(te, "clip", ""), None)
    qwen_model = getattr(sdclip, "transformer", sdclip)
    orig_visual = getattr(sdclip, "visual", None) or getattr(qwen_model, "visual", None)
    if orig_visual is None:
        raise RuntimeError(f"Could not locate .visual on {type(sdclip).__name__}")
    sig_str = str(inspect.signature(orig_visual.forward))
    model_type = getattr(qwen_model, "model_type", "qwen3vl_32b")
    llm_cfg = QWEN3VL_CONFIGS[model_type]()
    vis_cfg = {
        **QWEN3VL_VISION_COMMON,
        **QWEN3VL_VISION[model_type],
        "out_hidden_size": int(llm_cfg.hidden_size),
    }
    vis_mod = Qwen3VLVisionModel(vis_cfg, device="cpu", dtype=torch.float32, ops=nn)
    vis_sd: dict[str, torch.Tensor] = {}
    with safe_open(str(enc_ckpt_path), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            if k.startswith("visual."):
                vis_sd[k[len("visual.") :]] = sf.get_tensor(k).to(dtype=torch.float32)
            elif k.startswith("transformer.visual."):
                vis_sd[k[len("transformer.visual.") :]] = sf.get_tensor(k).to(dtype=torch.float32)
    missing, unexpected = vis_mod.load_state_dict(vis_sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"Vision tower state_dict mismatch from {enc_ckpt_path.name}: "
            f"missing={missing[:5]} unexpected={unexpected[:5]}"
        )
    vis_mod = vis_mod.to(device=device, dtype=torch.float32)
    vis_mod.eval()
    vis_mod.requires_grad_(False)
    return vis_mod, qwen_model, sig_str


def _vision_objective(
    v_out: torch.Tensor,
    deepstack: list[torch.Tensor],
    u_target: torch.Tensor,
    v_r_5120: torch.Tensor | None,
    deepstack_weight: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    def _term(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_norm = F.normalize(x.float(), dim=-1, eps=1e-8)
        cos_u = (x_norm @ u_target).mean()
        if v_r_5120 is not None and int(v_r_5120.shape[0]) > 0:
            proj_vr = x_norm @ v_r_5120.T
            erase_pen = 0.5 * (proj_vr * proj_vr).sum(dim=-1).mean()
        else:
            erase_pen = cos_u.new_zeros(())
        return cos_u - erase_pen, cos_u, erase_pen

    sc_main, cos_main, pen_main = _term(v_out)
    if deepstack and float(deepstack_weight) > 0.0:
        v_sum = v_out
        for ds in deepstack:
            v_sum = v_sum + ds
        sc_sum, cos_sum, _ = _term(v_sum)
        w = float(deepstack_weight)
        total = (sc_main + w * sc_sum) / (1.0 + w)
        cos_sum_val = float(cos_sum.detach().item())
    else:
        total = sc_main
        cos_sum_val = float(cos_main.detach().item())
    return total, {
        "score": round(float(total.detach().item()), 5),
        "cos_u_target": round(float(cos_main.detach().item()), 5),
        "vsum_cos_u_target": round(cos_sum_val, 5),
        "pole_a_half_sq": round(float(pen_main.detach().item()), 5),
    }


def resolve_talisman_target_5120(
    *,
    vector_spec: str | None = None,
    words: str | None = None,
    against_words: str | None = None,
    hold_words: str | None = None,
    hold_alpha: float = 1.0,
    target_mode: str = "blend",
    family: str = "fl2va",
) -> dict[str, Any]:
    """Resolve `(u_target_5120, v_r_5120)` on CPU from either a control vector or J-Lens `--words`."""
    has_jlens = bool(j_lens.bundle_available())
    b = j_lens.load_j_lens_bundle() if has_jlens else None

    if words and str(words).strip():
        if b is None:
            raise ValueError("--words requires models/j_lens/j_lens_h3.safetensors")
        synth = j_lens.synthesize_from_words(
            str(words).strip(),
            str(against_words).strip() if against_words and str(against_words).strip() else None,
            family=family,
            hold_words=str(hold_words).strip() if hold_words and str(hold_words).strip() else None,
            alpha=float(hold_alpha),
            bundle=b,
        )
        raw_slug = "_".join(synth.get("pos_words_matched") or ["words"])[:32]
        slug = re.sub(r"[^a-z0-9_]+", "_", raw_slug.lower()).strip("_") or "words"
        v_enc_cpu = synth["vector.encoder"].detach().float().flatten()
        mu_d_cpu = synth.get("erasure.mu_d", synth["vector.post_refiner"]).detach().float().flatten()
        vr_cpu = synth.get("erasure.vr")
        vec_fam = j_lens._canonical_synth_family(family)
        meta: dict[str, Any] = {"family": vec_fam, "recipe": j_lens._DEFAULT_RECIPES.get(vec_fam, {})}
        source_label = f"words:{words.strip()}"
    elif vector_spec and str(vector_spec).strip():
        vpath = cv_nodes.resolve_vector_file_path(str(vector_spec).strip(), preferred_family=family, prefer_lora=True)
        tensors, meta = cv.load_vector(vpath)
        slug = re.sub(r"[^a-z0-9_]+", "_", str(meta.get("name") or vpath.stem.split("__")[0]).lower()).strip("_")
        v_pr_cpu = tensors["vector.post_refiner"].detach().float().flatten()
        mu_d_cpu = tensors.get("erasure.mu_d", v_pr_cpu).detach().float().flatten()
        vr_cpu = tensors.get("erasure.vr")
        vec_fam = str(meta.get("family", family))
        if "vector.encoder" in tensors:
            v_enc_cpu = tensors["vector.encoder"].detach().float().flatten()
        elif b is not None:
            jw_k = j_lens.select_source_j_wiener_key(b, vec_fam, meta)
            j_w = b[jw_k] if jw_k is not None else j_lens._select_j_wiener(b, vec_fam)
            v_enc_cpu = F.normalize(j_w.float() @ mu_d_cpu, dim=0)
        else:
            raise ValueError(f"{vpath.name} has no 'vector.encoder' tensor and j_lens_h3 is unavailable")
        source_label = vpath.name
    else:
        raise ValueError("talisman requires either a control vector stem/path or --words")

    u_enc = F.normalize(v_enc_cpu, dim=0)
    j_wiener = None
    if b is not None:
        jw_key = j_lens.select_source_j_wiener_key(b, vec_fam, meta)
        j_wiener = b[jw_key] if jw_key is not None else j_lens._select_j_wiener(b, vec_fam)

    cos_enc_wiener: float | None = None
    if j_wiener is not None and mu_d_cpu is not None:
        u_wiener = F.normalize(j_wiener.float() @ mu_d_cpu, dim=0)
        cos_enc_wiener = round(float(torch.dot(u_enc, u_wiener).item()), 4)
        if target_mode == "wiener":
            u_target = u_wiener
        elif target_mode == "encoder":
            u_target = u_enc
        else:
            u_target = F.normalize(0.5 * u_enc + 0.5 * u_wiener, dim=0)
    else:
        u_target = u_enc

    v_r_5120: torch.Tensor | None = None
    vr_overlap: float | None = None
    if j_wiener is not None and vr_cpu is not None and vr_cpu.ndim == 2 and int(vr_cpu.shape[0]) > 0:
        raw_pull64 = (j_wiener.double() @ vr_cpu.detach().double().T).T
        u64 = u_target.double()
        ov = raw_pull64 @ u64
        vr_overlap = round(float(torch.linalg.vector_norm(ov).item()), 4)
        perp64 = raw_pull64 - ov.unsqueeze(1) * u64.unsqueeze(0)
        q64, r64 = torch.linalg.qr(perp64.T, mode="reduced")
        keep = torch.abs(torch.diagonal(r64)) > 1e-7
        if bool(keep.any()):
            signs = torch.where(torch.diagonal(r64)[keep] < 0.0, -1.0, 1.0)
            v_r_5120 = (q64[:, keep] * signs.unsqueeze(0)).T.to(dtype=torch.float32).contiguous()

    return {
        "slug": slug,
        "source": source_label,
        "family": vec_fam,
        "u_target_5120": u_target.contiguous(),
        "v_r_5120": v_r_5120,
        "vr_rank_5120": int(v_r_5120.shape[0]) if v_r_5120 is not None else 0,
        "cos_enc_wiener": cos_enc_wiener,
        "vr_u_overlap_l2": vr_overlap,
    }


def _synthesize_one(
    wrapper: DifferentiableQwenVisionWrapper,
    u_target: torch.Tensor,
    v_r_5120: torch.Tensor | None,
    *,
    mode: str,
    size: int,
    steps: int,
    lr: float,
    alpha: float,
    deepstack_weight: float,
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    dev = wrapper.device
    gen_dev = torch.Generator(device=dev).manual_seed(int(seed))
    gen_cpu = torch.Generator(device="cpu").manual_seed(int(seed) + 7919)

    if mode == "smooth":
        scale = build_fourier_scale(size, size, alpha=alpha, device=dev)
        m_col = lucid_color_matrix(dev)
        param = nn.Parameter(
            torch.randn((3, size, size // 2 + 1, 2), generator=gen_dev, device=dev, dtype=torch.float32) * 0.05
        )

        def render_rgb() -> torch.Tensor:
            spec_c = torch.complex(param[..., 0], param[..., 1]) * scale.unsqueeze(0)
            spatial = torch.fft.irfft2(spec_c, s=(size, size), norm="ortho")
            rgb_lin = torch.einsum("dc,chw->dhw", m_col, spatial).unsqueeze(0)
            return torch.sigmoid(rgb_lin)

        use_jitter = True
    elif mode == "rawpx":
        param = nn.Parameter(torch.randn((1, 3, size, size), generator=gen_dev, device=dev, dtype=torch.float32) * 0.05)

        def render_rgb() -> torch.Tensor:
            return torch.sigmoid(param)

        use_jitter = False
    else:
        raise ValueError(f"mode must be 'smooth' or 'rawpx', got {mode!r}")

    opt = torch.optim.Adam([param], lr=float(lr))
    t0 = time.monotonic()
    history: list[dict[str, Any]] = []
    for step_idx in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        img = render_rgb()
        img_in = _apply_jitter(img, gen_cpu) if use_jitter else img
        v_out, ds = wrapper.forward(img_in)
        score, info = _vision_objective(v_out, ds, u_target, v_r_5120, deepstack_weight=deepstack_weight)
        (-score).backward()
        opt.step()
        if step_idx in (0, max(0, steps // 2), max(0, steps - 1)):
            history.append({"step": int(step_idx), **info})

    with torch.no_grad():
        final_img = render_rgb()
        v_clean, ds_clean = wrapper.forward(final_img)
        _, clean_info = _vision_objective(v_clean, ds_clean, u_target, v_r_5120, deepstack_weight=deepstack_weight)
        u8 = (
            final_img[0]
            .permute(1, 2, 0)
            .clamp(0.0, 1.0)
            .mul(255.0)
            .round()
            .to(dtype=torch.uint8)
            .cpu()
            .numpy()
        )
    return u8, {
        "mode": mode,
        "size": int(size),
        "steps": int(steps),
        "lr": float(lr),
        "alpha": float(alpha) if mode == "smooth" else None,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "clean_pre_u8": clean_info,
        "trajectory": history,
    }


def _cpu_self_test(size: int = 64, alpha: float = 1.1, seed: int = 20261201) -> dict[str, Any]:
    """Fast `0 GB` VRAM CPU self-test of Fourier parameterization, phase scramble, and split-half RoPE."""
    import comfy.text_encoders.llama as llama_mod

    g = torch.Generator(device="cpu").manual_seed(int(seed))
    scale = build_fourier_scale(size, size, alpha=alpha, device="cpu")
    m_col = lucid_color_matrix("cpu")
    param = nn.Parameter(torch.randn((3, size, size // 2 + 1, 2), generator=g, dtype=torch.float32) * 0.05)
    spec_c = torch.complex(param[..., 0], param[..., 1]) * scale.unsqueeze(0)
    rgb = torch.sigmoid(torch.einsum("dc,chw->dhw", m_col, torch.fft.irfft2(spec_c, s=(size, size), norm="ortho")))
    rgb.mean().backward()
    if param.grad is None or not bool(torch.isfinite(param.grad).all().item()):
        raise RuntimeError("Fourier parameterization CPU backward failed")

    u8 = (rgb.detach().permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    scram = phase_scramble_rgb(u8, seed=seed)
    if scram.shape != u8.shape or not np.array_equal(np.sort(scram[:, :, 0].ravel()), np.sort(u8[:, :, 0].ravel())):
        raise RuntimeError("phase_scramble_rgb failed exact histogram preservation")

    xq = torch.randn((16, 4, 72), generator=g, dtype=torch.float32, requires_grad=True)
    xk = torch.randn((16, 4, 72), generator=g, dtype=torch.float32, requires_grad=True)
    ang = torch.randn((16, 36), generator=g, dtype=torch.float32)
    emb = torch.cat((ang, ang), dim=-1)
    pos_emb = (emb.cos().unsqueeze(-2), emb.sin().unsqueeze(-2)[..., :36], -emb.sin().unsqueeze(-2)[..., 36:])
    pt_q, pt_k = make_pt_apply_rope(llama_mod.rope_matrix)(xq, xk, pos_emb)
    with torch.no_grad():
        ref_q, ref_k = llama_mod.apply_rope(xq.detach(), xk.detach(), pos_emb)
    rope_err = float(max((pt_q.detach() - ref_q).abs().max().item(), (pt_k.detach() - ref_k).abs().max().item()))
    (pt_q.sum() + pt_k.sum()).backward()
    if rope_err >= 1e-5 or xq.grad is None or float(xq.grad.abs().max().item()) <= 0.0:
        raise RuntimeError(f"Differentiable split-half RoPE CPU parity/grad failed: err={rope_err:.3e}")
    return {"fourier_grad_ok": True, "phase_scramble_hist_exact": True, "rope_max_abs_err": rope_err}


def _default_out_dir() -> Path:
    h3_env.load()
    out_root = os.environ.get("H3_OUTPUT_DIR", "").strip()
    if out_root:
        return Path(out_root) / "talismans"
    return Path(_h.folder_paths.get_output_directory()) / "talismans"


def cmd_talisman(args: argparse.Namespace) -> int:
    vectors = [str(v).strip() for v in (getattr(args, "vectors", None) or ()) if str(v).strip()]
    words = str(getattr(args, "words", "") or "").strip() or None
    if not vectors and not words:
        raise ValueError("pass at least one control vector stem/path or --words")
    if vectors and words:
        raise ValueError("pass either control vector stem(s) OR --words, not both")

    size = int(getattr(args, "size", 512))
    if size < 64 or size % 32 != 0:
        raise ValueError(f"--size must be a multiple of 32 >= 64 (32-px Qwen M-RoPE grid), got {size}")
    steps = int(getattr(args, "steps", 120))
    if steps < 1:
        raise ValueError(f"--steps must be >= 1, got {steps}")

    out_dir = Path(args.out_dir).resolve() if getattr(args, "out_dir", None) else _default_out_dir().resolve()
    targets: list[dict[str, Any]] = []
    if words:
        t_spec = resolve_talisman_target_5120(
            words=words,
            against_words=getattr(args, "against_words", None),
            hold_words=getattr(args, "hold_words", None),
            hold_alpha=float(getattr(args, "hold_alpha", 1.0)),
            target_mode=str(getattr(args, "target_mode", "blend")),
            family=str(getattr(args, "family", "fl2va")),
        )
        if getattr(args, "name", None) and str(args.name).strip():
            t_spec["slug"] = re.sub(r"[^a-z0-9_]+", "_", str(args.name).strip().lower()).strip("_") or t_spec["slug"]
        targets.append(t_spec)
    else:
        for idx, v_item in enumerate(vectors):
            t_spec = resolve_talisman_target_5120(
                vector_spec=v_item,
                target_mode=str(getattr(args, "target_mode", "blend")),
                family=str(getattr(args, "family", "fl2va")),
            )
            if len(vectors) == 1 and getattr(args, "name", None) and str(args.name).strip():
                t_spec["slug"] = re.sub(r"[^a-z0-9_]+", "_", str(args.name).strip().lower()).strip("_") or t_spec["slug"]
            targets.append(t_spec)
            _ = idx

    mode_arg = str(getattr(args, "mode", "smooth"))
    modes = ("smooth", "rawpx") if mode_arg == "both" else (mode_arg,)

    if getattr(args, "dry_run", False):
        st_info = _cpu_self_test(size=64, alpha=float(getattr(args, "alpha", 1.1)), seed=int(getattr(args, "seed", 20261201)))
        report = {
            "dry_run": True,
            "out_dir_leaf": out_dir.name,
            "modes": list(modes),
            "size": size,
            "steps": steps,
            "cpu_self_test": st_info,
            "targets": [
                {
                    "slug": t["slug"],
                    "source": t["source"],
                    "family": t["family"],
                    "vr_rank_5120": t["vr_rank_5120"],
                    "cos_enc_wiener": t["cos_enc_wiener"],
                    "vr_u_overlap_l2": t["vr_u_overlap_l2"],
                }
                for t in targets
            ],
        }
        if getattr(args, "json_out", None):
            jp = Path(args.json_out)
            jp.parent.mkdir(parents=True, exist_ok=True)
            jp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"=== Talisman Dry-Run OK (0 GB VRAM, rope_err={st_info['rope_max_abs_err']:.2e}) ===")
        for t in report["targets"]:
            print(
                f"  * {t['slug']} <- {t['source']} (family={t['family']}, "
                f"vr_rank_5120={t['vr_rank_5120']}, cos_enc_wiener={t['cos_enc_wiener']})"
            )
        return 0

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; pass --dry-run for CPU verification")
    if not getattr(args, "allow_shared_gpu", False):
        _check_gpu_free_of_peers()
    _h._free_idle_comfy_vram(min_free_gib=6.0)

    import comfy.model_management as mm
    import h3_encoder_loader as enc_mod

    out_dir.mkdir(parents=True, exist_ok=True)
    enc_name = getattr(args, "encoder", None) or h3_config.MODELS["clip"]
    enc_ckpt_path = Path(_h.folder_paths.get_full_path_or_raise("text_encoders", enc_name))
    clip = enc_mod.MiniMaxH3EncoderLoader.execute(enc_name, device="default").args[0]
    contract = enc_mod.native_encoder_contract()
    geom = contract["image_geometry"]
    img_lo, img_hi = contract["image_bounds"]
    cuda_dev = mm.get_torch_device()

    vis_mod, _qwen_model, vis_sig = _build_resident_vision_tower(clip, enc_ckpt_path, cuda_dev)
    wrapper = DifferentiableQwenVisionWrapper(
        vis_mod,
        patch_size=int(geom["patch_size"]),
        temporal_patch_size=int(geom["temporal_patch_size"]),
        merge_size=int(geom["merge_size"]),
        min_pixels=int(img_lo),
        max_pixels=int(img_hi),
        image_mean=tuple(float(x) for x in geom["image_mean"]),
        image_std=tuple(float(x) for x in geom["image_std"]),
        device=cuda_dev,
    )

    results_out: list[dict[str, Any]] = []
    base_seed = int(getattr(args, "seed", 20261201))
    for idx, t in enumerate(targets):
        u_dev = t["u_target_5120"].to(device=cuda_dev, dtype=torch.float32)
        vr_dev = t["v_r_5120"].to(device=cuda_dev, dtype=torch.float32) if t["v_r_5120"] is not None else None
        for m_name in modes:
            u8, meta_run = _synthesize_one(
                wrapper,
                u_dev,
                vr_dev,
                mode=m_name,
                size=size,
                steps=steps,
                lr=float(getattr(args, "lr", 0.05)),
                alpha=float(getattr(args, "alpha", 1.1)),
                deepstack_weight=float(getattr(args, "deepstack_weight", 0.5)),
                seed=base_seed + idx * 101,
            )
            fname = f"talisman_{t['slug']}_{m_name}.png"
            Image.fromarray(u8).save(out_dir / fname)
            scram_fname = None
            if m_name == "smooth" and bool(getattr(args, "save_scrambled", False)):
                scram_u8 = phase_scramble_rgb(u8, seed=base_seed + idx * 101 + 17)
                scram_fname = f"talisman_{t['slug']}_scram.png"
                Image.fromarray(scram_u8).save(out_dir / scram_fname)
            print(
                f"  saved {fname} ({meta_run['elapsed_s']:.2f}s, "
                f"vis_cos={meta_run['clean_pre_u8']['cos_u_target']:+.4f}, "
                f"poleA={meta_run['clean_pre_u8']['pole_a_half_sq']:.4f})"
            )
            results_out.append(
                {
                    "slug": t["slug"],
                    "source": t["source"],
                    "file": fname,
                    "scrambled_file": scram_fname,
                    **meta_run,
                }
            )

    del wrapper, vis_mod, clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    torch.cuda.empty_cache()

    if getattr(args, "json_out", None):
        jp = Path(args.json_out)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(
            json.dumps({"visual_signature": vis_sig, "results": results_out}, indent=2) + "\n",
            encoding="utf-8",
        )
    return 0

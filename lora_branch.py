"""Apply an H3 LoRA as a separate low-rank branch, so none of it is lost to the int8 grid.

`LoraLoaderModelOnly` merges a LoRA into the weight. On the int8 convrot
checkpoints, ComfyUI does that per layer in
`comfy/ops.py::resolve_cast_module_with_vbar`: dequantize, add the delta,
requantize at a recalculated per-row scale with stochastic rounding, and keep
the result resident. A delta smaller than one int8 step survives only in
expectation, under rounding noise several times its own size.
`bench/results/2026-09-26_int8_lora_requant.json` measures it on real layers:

- FlashGen's delta is about a hundredth of a step, and LightX2V Turbo's about
  a thousandth, in the middle blocks, so the merge keeps almost none of either.
- PDD's and TaoMate's deltas are ten times FlashGen's, and survive in part.

This node leaves the quantized weight alone and adds the LoRA at the call:
`y = W x + s * B (A x)`, exact in the compute dtype. It is `pdd_lora.py`'s
`unmerged_blocks` mechanism (`_make_unmerged_forward`), generalized to any
LoRA and to every module an H3 LoRA targets:

- **A plain Linear** (`qkv_proj`, `out_proj`, `fc1`, `adaln_proj.linear`) takes
  a `forward` object patch.
- **`mlp.fc2` cannot**, because `MLP.forward` calls
  `comfy.ops.linear_input_act(self.fc2, ...)`, which on the int8 path does the
  matmul without calling the module (`pdd_lora.py`, `UNMERGED_KINDS`). So the
  MLP's own `forward` is patched: the stock call, plus `fc2`'s branch applied
  to `swiglu(fc1(x))`.

**Costs.** Two small matmuls per targeted module per call, added into the
base output in place. The A and B matrices stay in pinned host RAM and are
copied to the device per call, `pdd_lora.py`'s reasoning: a rank-64 file
resident on a 24 GB card is about a gigabyte ComfyUI does not account for.

**Formats.** `<prefix>.lora_A.weight` / `.lora_B.weight` (or
`lora_down` / `lora_up`), an optional `.alpha`, and an optional `.diff_b`, under
`diffusion_model.`. Scale is ComfyUI's: `strength * alpha / rank`, or
`strength` with no alpha. Any other key is refused, not skipped.

**Other key names** (owner, 2026-10-05). A Kohya export names a module
`lora_unet_blocks_0_attn_qkv_proj`, and some files drop the `diffusion_model.`
prefix. `native_keys` renames both through core's own table for the loaded
model, so this node places exactly the names `LoraLoaderModelOnly` would and
keeps no module list of its own. **Not verified:** that a Kohya trainer's
`qkv_proj` rows are in core's order. The stock loader assumes the same, and no
Kohya-trained H3 file has been run here.

**First-step mean scale** (owner, 2026-12-15; `_FirstStepMean`). On the first
sampling step, what a block's `attn.qkv_proj` and `mlp.fc1` are handed on the
target video rows is `shift + mean + deviation`: the AdaLN shift of that step,
the part of the rest that is the same on every video token, and what is left
per token. `first_step_mean_scale` scales the middle part **for this LoRA's
branch only**; the base weight still sees the whole input. The branch is
linear, so the change is one vector per module, `-(1 - scale) * B (A mean)`,
added to the video rows of the output: no extra model call and no second
matmul over the rows. What it does cost is one mean over the video rows per
norm on that one step, taken by an object patch on `norm1` and `norm2`. The idea is ComfyUI-MAINodes' `experimental` branch
(`dials/turbo_unclamp.py`, GPL: the idea is taken, no code), whose claim is
that a few-step distill LoRA's first-step answer to that mean is what makes
its seeds look alike. **Not verified here** beyond the algebra
(`bench/check_lora_branch.py`): no owner has judged a render with it.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import struct

import torch
from comfy_api.latest import io

import comfy.lora
import comfy.ops
import comfy.utils
import comfy.ldm.minimax.model as mm_h3
import folder_paths
from comfy.patcher_extension import WrappersMP

try:
    from . import h3_layout as _h3layout
except ImportError:
    import h3_layout as _h3layout

log = logging.getLogger(__name__)

PREFIX = "diffusion_model."
_A = (".lora_A.weight", ".lora_down.weight")
_B = (".lora_B.weight", ".lora_up.weight")


def _host(t):
    """Contiguous, and pinned when there is a card to copy to, so the per-call
    copy can run without blocking. Pinned host memory is page-locked RAM, not
    VRAM: a rank-64 file pins about a gigabyte of the host's RAM."""
    if t is None:
        return None
    t = t.contiguous()
    if torch.cuda.is_available():
        try:
            t = t.pin_memory()
        except RuntimeError:     # pinning refused (limits): pageable still works
            pass
    return t


def _pack_3band_block_diag(a, b):
    """Compact a 3-band block-diagonal `b` (`[3 * D, R]`, e.g. fused `qkv_proj`)
    into `[D, R]` with column counts `(r_0, r_1, r_2)` whenever every column has
    non-zero entries in at most one `D`-row band (`0:D`, `D:2*D`, `2*D:3*D`).

    Supports both equal-rank full adapters (`r_0 = r_1 = r_2 = 128`) and
    per-component SVD-truncated adapters (`svd995` / `svd99`, where `r_q`, `r_k`,
    `r_v` differ per block). Returns `(a, b, None)` unchanged for dense matrices."""
    if a is None or b is None or b.ndim != 2 or a.ndim != 2:
        return a, b, None
    out_dim, rank = b.shape
    if rank < 1 or out_dim < 3 or (out_dim % 3) != 0 or a.shape[0] != rank:
        return a, b, None
    band_dim = out_dim // 3
    band_nz = (b.reshape(3, band_dim, rank) != 0).any(dim=1)
    touched = band_nz.sum(dim=0)
    if not bool((touched <= 1).all()) or not bool((touched > 0).any()):
        return a, b, None
    band_of_col = band_nz.to(torch.int64).argmax(dim=0)
    idx_0 = torch.nonzero(band_of_col == 0, as_tuple=False).flatten()
    idx_1 = torch.nonzero(band_of_col == 1, as_tuple=False).flatten()
    idx_2 = torch.nonzero(band_of_col == 2, as_tuple=False).flatten()
    splits = (int(idx_0.numel()), int(idx_1.numel()), int(idx_2.numel()))
    perm = torch.cat((idx_0, idx_1, idx_2), dim=0)
    if not torch.equal(perm, torch.arange(rank, device=perm.device)):
        a = a.index_select(0, perm)
    b_packed = torch.cat(
        (
            b[0:band_dim].index_select(1, idx_0),
            b[band_dim : 2 * band_dim].index_select(1, idx_1),
            b[2 * band_dim : 3 * band_dim].index_select(1, idx_2),
        ),
        dim=1,
    )
    return a, b_packed, splits


class _Branch:
    """One module's low-rank delta, `scale * B (A x) + diff_b`, added into the base output.

    Added in place with `addmm_`: the delta never exists as its own
    output-sized tensor. On a 24 GB card under dynamic VRAM an extra
    `[tokens, 21504]` temporary per qkv call is room ComfyUI then evicts
    weights to find. When `B` is 3-band block-diagonal (`qkv_proj` fused from
    `to_q`, `to_k`, `to_v`), only the `[D, R]` diagonal blocks are stored in
    pinned host RAM (`-66.7%` bytes) and accumulated via three slice `addmm_`
    calls (`3x` fewer `B` FLOPs). The matrices live in host RAM and are copied
    once per module call.
    """

    def __init__(self, a, b, scale, diff_b, gate=None, row_scope=None):
        self.gate = gate
        self.row_scope = row_scope
        self.in_dim = int(a.shape[1]) if a is not None else None
        b_out = int(b.shape[0]) if b is not None else None
        db_out = int(diff_b.shape[0]) if diff_b is not None else None
        if b_out is not None and db_out is not None and b_out != db_out:
            raise ValueError(f"lora_B out_features ({b_out}) != diff_b length ({db_out})")
        self.out_dim = b_out if b_out is not None else db_out
        b_scaled = b * scale if (b is not None and scale != 1.0) else b
        a_opt, b_opt, splits = _pack_3band_block_diag(a, b_scaled)
        self.a = _host(a_opt)
        self.b = _host(b_opt)
        self._b_splits = splits
        self.diff_b = _host(diff_b)
        #: `(state, block index, norm name)` when `first_step_mean_scale` covers
        #: this module (`_FirstStepMean`), else None.
        self.first_step = None

    @staticmethod
    def _dev(t, like):
        return t.to(like.device, non_blocking=True).to(like.dtype)

    def device_factors(self, like):
        """`(a, b, diff_b)` on `like`'s device and dtype, `None` where absent.

        A caller that adds into several slices of one output fetches these
        once and hands them to each `add_into`, so the host copy is made once
        per call and not once per slice."""
        return tuple(None if t is None else self._dev(t, like)
                     for t in (self.a, self.b, self.diff_b))

    def lowrank(self, x, factors):
        """`B (A x)` for a few rows as a new tensor: the delta without `diff_b`.
        `x` is in the factors' dtype."""
        a, b, _ = factors
        h = x @ a.T
        if self._b_splits is None:
            return h @ b.T
        d = b.shape[0]
        out = x.new_zeros(x.shape[0], len(self._b_splits) * d)
        c0 = 0
        for i, r_i in enumerate(self._b_splits):
            if r_i:
                c1 = c0 + r_i
                out[:, i * d : (i + 1) * d] = h[:, c0:c1] @ b[:, c0:c1].T
                c0 = c1
        return out

    def add_into(self, x, out, factors=None):
        """`out += branch(x)`, in place; `out` is the base forward's fresh output.
        `factors` is `device_factors(out)` when the caller already holds it."""
        if self.gate is not None and not self.gate.active:
            return out
        a, b, diff_b = self.device_factors(out) if factors is None else factors
        flat_out = out.view(-1, out.shape[-1])
        if a is not None:
            flat_x = x.reshape(-1, x.shape[-1]).to(out.dtype)
            if self._b_splits is None:
                flat_out.addmm_(flat_x @ a.T, b.T)
            else:
                h = flat_x @ a.T
                d = b.shape[0]
                c0 = 0
                for i, r_i in enumerate(self._b_splits):
                    if r_i:
                        c1 = c0 + r_i
                        flat_out[:, i * d : (i + 1) * d].addmm_(h[:, c0:c1], b[:, c0:c1].T)
                        c0 = c1
        if diff_b is not None:
            flat_out.add_(diff_b)
        return out


_SUFFIXES = _A + _B + (".alpha", ".diff_b")


_AUDIO_STREAM_MODULES = {
    "audio_patch_proj": "diffusion_model.audio_patch_proj.weight",
    "lora_unet_audio_patch_proj": "diffusion_model.audio_patch_proj.weight",
    "final_layer.audio_out": "diffusion_model.final_layer.audio_out.weight",
    "lora_unet_final_layer_audio_out": "diffusion_model.final_layer.audio_out.weight",
}


def _is_audio_stream_path(path: str) -> bool:
    return (
        path == "audio_patch_proj"
        or path.startswith("audio_patch_proj.")
        or path == "final_layer.audio_out"
        or path.startswith("final_layer.audio_out.")
    )


_DIFFUSERS_H3_RE = re.compile(
    r"^(?:diffusion_model\.)?transformer_blocks\.(\d+)\."
    r"(attn\.to_q|attn\.to_k|attn\.to_v|attn\.to_out\.0|ff\.net\.0\.proj|ff\.net\.2)"
    r"(\.(?:lora_A\.weight|lora_B\.weight|lora_down\.weight|lora_up\.weight|alpha))$"
)
_DIFFUSERS_QKV = ("attn.to_q", "attn.to_k", "attn.to_v")
_DIFFUSERS_DIRECT = {
    "attn.to_out.0": "attn.out_proj",
    "ff.net.0.proj": "mlp.fc1",
    "ff.net.2": "mlp.fc2",
}


def _read_safetensors_lora_alpha(path: str) -> float | None:
    """Read optional `lora_alpha` from safetensors `__metadata__` without extra dependencies."""
    if not str(path).lower().endswith(".safetensors"):
        return None
    try:
        with open(path, "rb") as f:
            raw_len = f.read(8)
            if len(raw_len) < 8:
                return None
            header_len = struct.unpack("<Q", raw_len)[0]
            if header_len <= 0 or header_len > 64 * 1024 * 1024:
                return None
            header = json.loads(f.read(header_len).decode("utf-8"))
        meta = header.get("__metadata__") if isinstance(header, dict) else None
        if isinstance(meta, dict) and meta.get("lora_alpha") is not None:
            alpha = float(meta["lora_alpha"])
            return alpha if alpha > 0.0 else None
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    return None


def _translate_diffusers_h3_lora(sd: dict, header_alpha: float | None = None) -> dict:
    """Convert diffusers MiniMax-H3 LoRA keys (`transformer_blocks.i.*`) to `diffusion_model.blocks.i.*`.

    Fuses `attn.to_{q,k,v}` into block-diagonal `attn.qkv_proj` (pre-scaling each component by
    `alpha / rank` so uneven Q/K/V ranks keep exact per-band scales) and swaps `ff.net.0.proj`
    `lora_B` output halves from `[value; gate]` to ComfyUI's `[gate; value]`.
    """
    matched_blocks: dict[int, dict[str, dict[str, torch.Tensor]]] = {}
    passthrough: dict[str, torch.Tensor] = {}
    for key, tensor in sd.items():
        m = _DIFFUSERS_H3_RE.match(key)
        if m is None:
            passthrough[key] = tensor
            continue
        blk_idx = int(m.group(1))
        mod_name = m.group(2)
        suf = m.group(3)
        slot = (
            "a"
            if suf in _A
            else ("b" if suf in _B else "alpha")
        )
        matched_blocks.setdefault(blk_idx, {}).setdefault(mod_name, {})[slot] = tensor

    if not matched_blocks:
        return sd

    out = dict(passthrough)
    for blk_idx in sorted(matched_blocks):
        mods = matched_blocks[blk_idx]
        qkv_present = [(band, mods[name]) for band, name in enumerate(_DIFFUSERS_QKV) if name in mods]
        if qkv_present:
            a_list, b_list, band_list = [], [], []
            d_in = None
            d_out = None
            for band, comp in qkv_present:
                a_t = comp.get("a")
                b_t = comp.get("b")
                if a_t is None or b_t is None:
                    raise ValueError(
                        f"transformer_blocks.{blk_idx}.{_DIFFUSERS_QKV[band]}: lora_A and lora_B must come together"
                    )
                if d_in is None:
                    d_in, d_out = int(a_t.shape[1]), int(b_t.shape[0])
                elif int(a_t.shape[1]) != d_in or int(b_t.shape[0]) != d_out:
                    raise ValueError(
                        f"transformer_blocks.{blk_idx}: mismatched Q/K/V LoRA dimensions"
                    )
                rank_j = max(1, int(a_t.shape[0]))
                comp_alpha = float(comp["alpha"]) if "alpha" in comp else header_alpha
                scale_j = (comp_alpha / float(rank_j)) if comp_alpha is not None else 1.0
                b_scaled = b_t if scale_j == 1.0 else (b_t.float() * scale_j).to(b_t.dtype)
                a_list.append(a_t)
                b_list.append(b_scaled)
                band_list.append(band)
            r_tot = sum(int(a_t.shape[0]) for a_t in a_list)
            fused_a = torch.cat(a_list, dim=0)
            fused_b = torch.zeros(3 * d_out, r_tot, dtype=b_list[0].dtype)
            col = 0
            for band, b_scaled in zip(band_list, b_list):
                r_j = int(b_scaled.shape[1])
                fused_b[band * d_out : (band + 1) * d_out, col : col + r_j] = b_scaled
                col += r_j
            base = f"{PREFIX}blocks.{blk_idx}.attn.qkv_proj"
            out[f"{base}.lora_A.weight"] = fused_a
            out[f"{base}.lora_B.weight"] = fused_b

        for diff_name, comfy_name in _DIFFUSERS_DIRECT.items():
            comp = mods.get(diff_name)
            if not comp:
                continue
            base = f"{PREFIX}blocks.{blk_idx}.{comfy_name}"
            if "a" in comp:
                out[f"{base}.lora_A.weight"] = comp["a"]
            if "b" in comp:
                b_t = comp["b"]
                if diff_name == "ff.net.0.proj":
                    half = b_t.shape[0] // 2
                    b_t = torch.cat([b_t[half:], b_t[:half]], dim=0)
                out[f"{base}.lora_B.weight"] = b_t
            if "alpha" in comp:
                out[f"{base}.alpha"] = comp["alpha"]
            elif header_alpha is not None:
                out[f"{base}.alpha"] = torch.tensor(float(header_alpha), dtype=torch.float32)
    return out


def native_keys(sd, model, *, header_alpha: float | None = None):
    """`sd` with every key core's loader can place renamed under `diffusion_model.`.

    `comfy.lora.model_lora_keys_unet` is the table `LoraLoaderModelOnly`
    resolves names through, built from the loaded model's own weights: a
    Kohya-style `lora_unet_<module path with underscores>` and, on H3, the
    bare module path. Diffusers H3 keys (`transformer_blocks.i.*`) are also
    translated with `header_alpha` fallback and `ff.net.0.proj` half-swapped.
    A key whose name is in that table is renamed to the weight's module path,
    keeping its suffix; one already under `diffusion_model.` passes through;
    anything else is left as it is, for `parse_lora` to refuse. On 1-stream
    audio-free models (`MiniMaxH3ImageModel`), known 2-stream audio module
    aliases are also recognized so `install()` can skip them cleanly instead of
    failing as unknown keys. A file that is all native costs nothing.
    """
    if all(k.startswith(PREFIX) for k in sd):
        return sd
    sd = _translate_diffusers_h3_lora(sd, header_alpha=header_alpha)
    if all(k.startswith(PREFIX) for k in sd):
        return sd
    key_map = comfy.lora.model_lora_keys_unet(model.model, {})
    dm = getattr(model.model, "diffusion_model", None)
    if dm is not None and getattr(dm, "audio_patch_proj", None) is None:
        for alias, target in _AUDIO_STREAM_MODULES.items():
            key_map.setdefault(alias, target)
    out = {}
    for key, t in sd.items():
        new = key
        if not key.startswith(PREFIX):
            for suf in _SUFFIXES:
                if not key.endswith(suf):
                    continue
                target = key_map.get(key[:-len(suf)])
                target_key = target[0] if isinstance(target, tuple) and target else target
                if isinstance(target_key, str) and target_key.startswith(PREFIX) and target_key.endswith(".weight"):
                    new = target_key[:-len(".weight")] + suf
                break
        if new in out:
            raise ValueError(f"LoRA key {key} names the same tensor as another key in the file ({new})")
        out[new] = t
    return out


def parse_lora(sd, strength):
    """{module path under the diffusion model: _Branch}. Refuses keys it cannot place."""
    groups = {}
    unknown = []
    for key, t in sd.items():
        if not key.startswith(PREFIX):
            unknown.append(key)
            continue
        body = key[len(PREFIX):]
        for suf, slot in [(s, "a") for s in _A] + [(s, "b") for s in _B] + \
                         [(".alpha", "alpha"), (".diff_b", "diff_b")]:
            if body.endswith(suf):
                groups.setdefault(body[:-len(suf)], {})[slot] = t
                break
        else:
            unknown.append(key)
    if unknown:
        raise ValueError(f"LoRA keys this node cannot place ({len(unknown)}), e.g. "
                         f"{unknown[:3]}. Use LoraLoaderModelOnly for this file.")
    branches = {}
    for path, g in groups.items():
        a, b = g.get("a"), g.get("b")
        if (a is None) != (b is None):
            raise ValueError(f"{path}: lora_A and lora_B must come together")
        rank = a.shape[0] if a is not None else 1
        alpha = float(g["alpha"]) if "alpha" in g else None
        scale = strength * (alpha / rank if alpha is not None else 1.0)
        diff_b = g["diff_b"] * strength if "diff_b" in g else None
        branches[path] = _Branch(a, b, scale, diff_b)
    return branches


#: Rows per chunk of a linear branch (`qkv_proj`, `out_proj`, `fc1`, `adaln_proj`).
#: Factors are copied to the device once per module call, while `[chunk, rank]`
#: intermediates (`32k x 384` bf16 = `24 MB`) stay bounded on `95k+`-token renders.
LINEAR_CHUNK_ROWS = 32768


def _linear_forward(base_forward, branches):
    branch_tuple = (branches,) if isinstance(branches, _Branch) else tuple(branches)

    def forward(x):
        out = base_forward(x)
        active = [br for br in branch_tuple if br.gate is None or br.gate.active]
        if not active:
            return out
        if not out.is_contiguous():
            out = out.contiguous()
        flat_x = x.reshape(-1, x.shape[-1])
        flat_out = out.view(-1, out.shape[-1])
        full = [br for br in active if br.row_scope is None]
        scoped = [br for br in active if br.row_scope is not None]
        full_factors = [(br, br.device_factors(out)) for br in full]
        if full_factors:
            for a in range(0, flat_x.shape[0], LINEAR_CHUNK_ROWS):
                b = min(a + LINEAR_CHUNK_ROWS, flat_x.shape[0])
                for br, factors in full_factors:
                    br.add_into(flat_x[a:b], flat_out[a:b], factors)
        if scoped:
            call_key = id(forward)
            n_rows = int(flat_x.shape[0])
            for br in scoped:
                spans = br.row_scope.spans_for(n_rows, call_key)
                if not spans:
                    continue
                factors = br.device_factors(out)
                for s_lo, s_hi in spans:
                    for a in range(s_lo, s_hi, LINEAR_CHUNK_ROWS):
                        b = min(a + LINEAR_CHUNK_ROWS, s_hi)
                        br.add_into(flat_x[a:b], flat_out[a:b], factors)
        for br, factors in full_factors:
            fs = br.first_step
            if fs is not None and fs[0].active:
                fs[0].correct(br, fs[1], fs[2], flat_out, factors)
        return out

    forward._h3_lora_linear = (base_forward, branch_tuple)
    return forward


#: Rows per chunk of `fc2`'s branch. The int8 path fuses swiglu into the
#: matmul so the activation is never written out; the branch needs it, so it
#: is materialized a chunk at a time. **Reasoned**: 16k rows of a 14336-wide
#: activation is under half a gigabyte in bf16.
FC2_CHUNK_ROWS = 16384


def _mlp_forward(mlp, fc1_forward, fc2_branches):
    """Core's `MLP.forward` plus `fc2`'s branch(es) on the activation it consumes."""
    swiglu = comfy.ops.INPUT_ACT_EAGER["swiglu"]
    branch_tuple = (fc2_branches,) if isinstance(fc2_branches, _Branch) else tuple(fc2_branches)

    def forward(x, residual=None, gate=None, segments=None):
        h = fc1_forward(x)
        out = comfy.ops.linear_input_act(mlp.fc2, h, "swiglu")
        flat_h = h.reshape(-1, h.shape[-1])
        if not out.is_contiguous():
            out = out.contiguous()
        flat_out = out.view(-1, out.shape[-1])
        active = [br for br in branch_tuple if br.gate is None or br.gate.active]
        if active:
            full = [br for br in active if br.row_scope is None]
            scoped = [br for br in active if br.row_scope is not None]
            if full:
                # One host copy of each active fc2 branch's factors for every chunk,
                # and no activation written out on a step the window excludes.
                active_factors = [(br, br.device_factors(out)) for br in full]
                for a in range(0, flat_h.shape[0], FC2_CHUNK_ROWS):
                    b = min(a + FC2_CHUNK_ROWS, flat_h.shape[0])
                    act = swiglu(flat_h[a:b])
                    for br, factors in active_factors:
                        br.add_into(act, flat_out[a:b], factors)
            if scoped:
                call_key = id(forward)
                n_rows = int(flat_h.shape[0])
                for br in scoped:
                    spans = br.row_scope.spans_for(n_rows, call_key)
                    if not spans:
                        continue
                    factors = br.device_factors(out)
                    for s_lo, s_hi in spans:
                        for a in range(s_lo, s_hi, FC2_CHUNK_ROWS):
                            b = min(a + FC2_CHUNK_ROWS, s_hi)
                            act = swiglu(flat_h[a:b])
                            br.add_into(act, flat_out[a:b], factors)
        if residual is None:
            return out
        # Core PR 16681's convention (open as of 2026-10-02): the block hands
        # the MLP its residual add, `residual + gate * mlp(h)`, which is
        # `_mod_gate`. Accepting it keeps fc2's branch when that PR merges;
        # `bench/check_lora_branch.py` runs both conventions.
        return mm_h3._mod_gate(residual, gate, out, segments)

    forward._h3_lora_mlp = (mlp, fc1_forward, branch_tuple)
    return forward


#: `modules` choices: which LoRA modules the branch applies. **Reasoned** from
#: how an H3 LoRA targets the model: attention is `attn.*`, the MLP is `mlp.*`,
#: and the timestep modulation is `adaln_proj.linear` (every block and the
#: final layer). The owner, 2026-09-26: vary "what's running for each adapter
#: and what it runs or skips or whatever and when at granular levels".
MODULE_CHOICES = {
    "all": lambda p: True,
    "no adaln": lambda p: "adaln_proj" not in p,
    "adaln only": lambda p: "adaln_proj" in p,
    "attention only": lambda p: ".attn." in p,
    "mlp only": lambda p: ".mlp." in p,
    "attention + mlp": lambda p: ".attn." in p or ".mlp." in p,
}


def parse_blocks(spec: str) -> set[int | str] | None:
    """`all`, or a list of DiT block indices/ranges (`0-24,40`) and/or `refiner`, `final_layer`. None means all.

    A numeric block list (`0-24,40`) keeps only those DiT blocks; include
    `refiner` (or `token_refiner`) and/or `final_layer` (or `final`) to keep
    the token refiner or the final layer alongside or without DiT blocks.
    """
    spec = str(spec).strip().lower()
    if spec == "all":
        return None
    out: set[int | str] = set()
    for part in spec.replace(" ", "").split(","):
        if not part:
            continue
        if part in ("refiner", "token_refiner"):
            out.add("refiner")
        elif part in ("final_layer", "final"):
            out.add("final_layer")
        elif "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    if not out:
        raise ValueError(f"blocks {spec!r} names no block; write 'all' for every module")
    return out


def select(branches, modules="all", blocks=None):
    """The branches a `modules` choice and a block set keep."""
    keep = MODULE_CHOICES[modules]
    out = {}
    for path, br in branches.items():
        if not keep(path):
            continue
        if blocks is not None:
            if path.startswith("blocks."):
                if int(path.split(".")[1]) not in blocks:
                    continue
            elif path.startswith("token_refiner."):
                if "refiner" not in blocks:
                    continue
            elif path.startswith("final_layer."):
                if "final_layer" not in blocks:
                    continue
            else:
                continue
        out[path] = br
    return out


class _Window:
    """Whether the branches apply at the current step: a step-index fraction
    `i / (len(sched) - 1)` over the sampler's schedule `sample_sigmas` (unlike
    `MiniMaxH3Sol`, which maps `start_percent` / `end_percent` through
    `percent_to_sigma`). Updated by a model wrapper each call from
    `transformer_options`."""

    def __init__(self, start: float, end: float):
        self.start, self.end = float(start), float(end)
        self.active = True

    def update(self, transformer_options):
        sched = transformer_options.get("sample_sigmas")
        cur = transformer_options.get("sigmas")
        if sched is None or cur is None or len(sched) < 2:
            self.active = True
            return
        i = int((sched - float(cur.flatten()[0])).abs().argmin())
        frac = i / (len(sched) - 1)
        self.active = self.start <= frac < self.end


ROW_SCOPE_CHOICES = ("all", "ref_img")


class _RowScope:
    """Restricts a LoRA branch to `ref_img` rows from `transformer_options['minimax_h3_layout']`.

    Holds no tensor references. Handles both full-sequence calls (`attention`, `norm`) and
    `DiTBlock`'s `tensor_split(2)` MLP chunks (`seq_len > MLP_CHUNK_TOKENS`).
    """

    def __init__(self, target_kind: str = "ref_img"):
        self.target_kind = str(target_kind)
        self._to = None
        self._cached_layout_id: int | None = None
        self._cached_seq_len: int = 0
        self._cached_spans: tuple[tuple[int, int], ...] = ()
        self._split_phase: dict[int, int] = {}

    def _full_spans(self) -> tuple[int, tuple[tuple[int, int], ...]]:
        if not isinstance(self._to, dict):
            return 0, ()
        layout = self._to.get("minimax_h3_layout")
        if layout is None:
            return 0, ()
        lid = id(layout)
        if lid == self._cached_layout_id:
            return self._cached_seq_len, self._cached_spans
        seq_len = int(getattr(layout, "seq_len", 0) or 0)
        segs = _h3layout.segments(self._to, seq_len) if seq_len > 0 else None
        spans: list[tuple[int, int]] = []
        for a, b, kind in segs or ():
            if kind != self.target_kind or b <= a:
                continue
            if spans and spans[-1][1] == a:
                spans[-1] = (spans[-1][0], b)
            else:
                spans.append((a, b))
        self._cached_layout_id = lid
        self._cached_seq_len = seq_len
        self._cached_spans = tuple(spans)
        return seq_len, self._cached_spans

    def spans_for(self, n_rows: int, call_key: int) -> tuple[tuple[int, int], ...]:
        seq_len, full_spans = self._full_spans()
        if not full_spans or seq_len <= 0:
            return ()
        if n_rows == seq_len:
            return full_spans
        half0 = (seq_len + 1) // 2
        half1 = seq_len // 2
        phase = self._split_phase.get(call_key, 0)
        expected = half0 if phase == 0 else half1
        if n_rows != expected:
            return ()
        chunk_lo = 0 if phase == 0 else half0
        chunk_hi = chunk_lo + n_rows
        self._split_phase[call_key] = 1 - phase
        sliced: list[tuple[int, int]] = []
        for a, b in full_spans:
            lo = max(a, chunk_lo)
            hi = min(b, chunk_hi)
            if hi > lo:
                sliced.append((lo - chunk_lo, hi - chunk_lo))
        return tuple(sliced)

    def clear(self) -> None:
        self._to = None
        self._cached_layout_id = None
        self._cached_seq_len = 0
        self._cached_spans = ()
        self._split_phase.clear()


def _row_scope_wrapper(scope: _RowScope):
    def wrapper(executor, x, timestep, context, transformer_options={}, **kwargs):
        scope._to = transformer_options
        scope._cached_layout_id = None
        scope._cached_seq_len = 0
        scope._cached_spans = ()
        scope._split_phase.clear()
        handle = None
        dm = getattr(executor, "class_obj", None)
        blocks = getattr(dm, "blocks", None) if dm is not None else None
        first_block = blocks[0] if blocks is not None and len(blocks) > 0 else None
        reg = getattr(first_block, "register_forward_pre_hook", None)
        if callable(reg):
            def _capture_inner_to(_module, hook_args, hook_kwargs):
                inner_to = hook_kwargs.get("transformer_options")
                if not (isinstance(inner_to, dict) and inner_to.get("minimax_h3_layout") is not None):
                    inner_to = None
                    for a in hook_args:
                        if isinstance(a, dict) and a.get("minimax_h3_layout") is not None:
                            inner_to = a
                            break
                if isinstance(inner_to, dict):
                    scope._to = inner_to

            try:
                handle = reg(_capture_inner_to, prepend=True, with_kwargs=True)
            except TypeError:
                handle = reg(_capture_inner_to, with_kwargs=True)
        try:
            return executor(x, timestep, context, transformer_options, **kwargs)
        finally:
            if handle is not None:
                handle.remove()
            scope.clear()
    return wrapper


def _window_wrapper(window):
    def wrapper(executor, x, timestep, context, transformer_options={}, **kwargs):
        window.update(transformer_options)
        try:
            return executor(x, timestep, context, transformer_options, **kwargs)
        finally:
            window.active = True
    return wrapper


#: The two modules whose input is an AdaLN-modulated stream, the norm that
#: makes that stream, and which of `AdalnProj`'s six outputs is its scale
#: (`DiTBlock.forward`: `shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp,
#: gate_mlp`).
FIRST_STEP_MODULES = {"attn.qkv_proj": ("norm1", 1), "mlp.fc1": ("norm2", 4)}
FIRST_STEP_WRAPPER_KEY = "h3_lora_branch_first_step"


def _pause_malloc_graph():
    """Core replays its allocation pattern from step to step; what happens on
    one step only stays out of that record."""
    pause = getattr(getattr(comfy, "model_prefetch", None), "pause_malloc_graph", None)
    return pause() if callable(pause) else contextlib.nullcontext()


class _FirstStepMean:
    """`first_step_mean_scale` for one node's branches (module docstring).

    A block makes each stream as `h = norm(x) * (1 + scale) + shift`, with one
    `(shift, scale)` pair for the target video rows, so on those rows
    `mean(h) - shift = mean(norm(x)) * (1 + scale)`. That is the part this
    scales, and it is taken at the norm.

    **Why at the norm and not at the module.** Core splits the MLP over the
    sequence above `MLP_CHUNK_TOKENS` and writes each half's output back over
    its input, so `fc1` never sees the video rows whole; and ComfyUI runs under
    `torch.inference_mode()`, where a slice does not know the tensor it was cut
    from. The norm's output is the last place the stream is one tensor.

    **Which rows.** The target video is the last segment of the packed
    sequence (`PackedLayout`; core's own `_run_blocks` reads it as
    `segments[-1]`), so the video rows are the last `n_video`, counted from
    the latent the model was handed. A module that is handed the stream in
    pieces is taken to get them in order, which is what `DiTBlock.forward`
    does; a call that runs past the stream's length is left alone and counted.

    **The scale** is the block's own `adaln_proj` on the video stream's
    timestep, row `SEG_TAG["video"]`, computed here from the timestep and so
    independent of how core orders its timestep table.

    **Skipped**, and logged once: a call with a video `denoise_mask` (masked
    rows carry their own timestep, so one pair does not describe them), and a
    model whose input is not the audio-video pair.
    """

    def __init__(self, scale):
        self.scale = float(scale)
        self.active = False
        self.applied = 0
        self.skipped = 0
        self.n_video = 0
        self._dm = None
        self._t_v = 0.0
        self._like = None
        self._t_emb = None
        self._adaln = {}
        self._mean = {}       # (block, norm) -> [mean, stream rows, rows already handed over]
        self._said = set()

    def _say(self, key, msg, *args):
        if key not in self._said:
            self._said.add(key)
            log.info(msg, *args)

    def arm(self, dm, x, timestep, context, transformer_options, denoise_mask):
        self.disarm()
        sched = transformer_options.get("sample_sigmas")
        cur = transformer_options.get("sigmas")
        if sched is None or cur is None or len(sched) < 2:
            return
        if int((sched - float(cur.flatten()[0])).abs().argmin()) != 0:
            self._said.discard("applied")      # a later step: the next first step reports again
            return
        try:
            video = x[0]
        except (TypeError, IndexError, KeyError):
            video = None
        if getattr(video, "ndim", 0) != 5 or not hasattr(dm, "blocks") or not hasattr(dm, "_time_embedding"):
            self._say("model", "[h3] LoRA branch: first_step_mean_scale applies to the "
                               "audio-video model only; left off for %s", type(dm).__name__)
            return
        if denoise_mask is not None:
            self._say("mask", "[h3] LoRA branch: first_step_mean_scale left off, a video "
                              "denoise mask gives masked rows their own timestep")
            return
        pt, ph, pw = dm.patch_size
        self.n_video = (-(-video.shape[2] // pt)) * (-(-video.shape[3] // ph)) * (-(-video.shape[4] // pw))
        sigma_v = (timestep.flatten()[0] / 1000.0).float().clamp(min=1e-6)
        self._t_v = float(1.0 - sigma_v)
        self._like = (video.device, context.dtype)
        self._dm = dm
        self.applied = self.skipped = 0
        self.active = True

    def disarm(self):
        if self.active:
            self._say("applied", "[h3] LoRA branch: first_step_mean_scale %g on the first step, "
                                 "%d module call(s) over %d video rows, %d left alone",
                      self.scale, self.applied, self.n_video, self.skipped)
        self.active = False
        self._dm = self._t_emb = self._like = None
        self._adaln = {}
        self._mean = {}

    def _video_scale(self, block, slot):
        outs = self._adaln.get(block)
        if outs is None:
            if self._t_emb is None:
                self._t_emb = self._dm._time_embedding([self._t_v], *self._like)
            # one timestep in the table, so its three rows are the three modality tags
            row = mm_h3.SEG_TAG["video"]
            outs = self._dm.blocks[block].adaln_proj(self._t_emb)
            outs = {1: outs[1][row].float(), 4: outs[4][row].float()}
            self._adaln[block] = outs
        return outs[slot]

    def record(self, block, norm, slot, out):
        """The norm's output for the whole stream: keep the video rows' mean."""
        key = (block, norm)
        rows = out.shape[0]
        if out.ndim != 2 or rows < self.n_video:
            self._mean.pop(key, None)
            return
        with _pause_malloc_graph():
            acc = None
            for a in range(rows - self.n_video, rows, LINEAR_CHUNK_ROWS):
                s = out[a:a + LINEAR_CHUNK_ROWS].sum(dim=0, dtype=torch.float32)
                acc = s if acc is None else acc.add_(s)
            acc.div_(self.n_video).mul_(1.0 + self._video_scale(block, slot).to(acc.device))
        self._mean[key] = [acc, rows, 0]

    def correct(self, br, block, norm, flat_out, factors):
        """Add `-(1 - scale) * B (A mean)` to the video rows among the rows
        `flat_out` holds, the branch's output for the module's next rows."""
        rec = self._mean.get((block, norm))
        n = flat_out.shape[0]
        if rec is None or factors[0] is None or rec[2] + n > rec[1]:
            self._mean.pop((block, norm), None)
            self.skipped += 1
            return
        mean, rows, done = rec
        rec[2] = done + n
        lo = max(rows - self.n_video - done, 0)
        if lo >= n:
            return                      # these rows hold no video row
        with _pause_malloc_graph():
            delta = br.lowrank(mean.to(flat_out.dtype).unsqueeze(0), factors)
            flat_out[lo:n].add_(delta, alpha=-(1.0 - self.scale))
        self.applied += 1


def mark_first_step(branches, state):
    """Point each `blocks.N.attn.qkv_proj` / `blocks.N.mlp.fc1` branch at `state`.
    Returns the `(block, norm, slot)` it now needs recorded."""
    marked = set()
    for path, br in branches.items():
        parts = path.split(".", 2)
        if len(parts) == 3 and parts[0] == "blocks" and parts[1].isdigit() and parts[2] in FIRST_STEP_MODULES:
            if br.a is not None:
                norm, slot = FIRST_STEP_MODULES[parts[2]]
                br.first_step = (state, int(parts[1]), norm)
                marked.add((int(parts[1]), norm, slot))
    return marked


def _norm_forward(base_forward, block, norm, slot, states):
    def forward(x, *args, **kwargs):
        out = base_forward(x, *args, **kwargs)
        for st in states:
            if st.active:
                st.record(block, norm, slot, out)
        return out

    forward._h3_first_step_norm = (base_forward, states)
    return forward


def install_first_step(m, state, marked):
    """Object-patch, on the ModelPatcher `m` itself, the norm ahead of every
    marked module so `state` is handed its output. A second node's state joins
    the first's patch."""
    for block, norm, slot in sorted(marked):
        key = f"{PREFIX}blocks.{block}.{norm}.forward"
        existing = m.object_patches.get(key)
        if existing is None:
            m.add_object_patch(key, _norm_forward(m.get_model_object(key), block, norm, slot, (state,)))
            continue
        chain = getattr(existing, "_h3_first_step_norm", None)
        if chain is None:
            raise ValueError(f"{key} is already patched by another node; first_step_mean_scale "
                             f"needs that norm's output, and the last writer would silently win")
        m.add_object_patch(key, _norm_forward(chain[0], block, norm, slot, (*chain[1], state)))
    return m


def _first_step_wrapper(state):
    def wrapper(executor, x, timestep, context, transformer_options={}, **kwargs):
        state.arm(executor.class_obj, x, timestep, context, transformer_options,
                  kwargs.get("denoise_mask"))
        try:
            return executor(x, timestep, context, transformer_options, **kwargs)
        finally:
            state.disarm()
    return wrapper


def attach(model, branches):
    """Clone `model` with every branch installed as an object patch."""
    m = model.clone()
    install(m, branches)
    return m


def _check_branch_shape(path: str, branch: _Branch, mod, *, pdd_steps: int = 1) -> None:
    w_out, w_in = int(mod.weight.shape[0]), int(mod.weight.shape[1])
    out_mismatch = branch.out_dim is not None and branch.out_dim != w_out
    in_mismatch = branch.in_dim is not None and branch.in_dim != w_in
    if not out_mismatch and not in_mismatch:
        return
    if path in ("final_layer.video_out", "final_layer.audio_out") and pdd_steps > 1:
        raise ValueError(
            f"{path} has stacked PDD heads of shape ({w_out}, {w_in}) (pdd_steps={pdd_steps}), "
            f"while the LoRA branch has ({branch.out_dim}, {branch.in_dim}); "
            f"exclude 'final_layer' (e.g. blocks='0-49,refiner') or use modules='attention + mlp'"
        )
    if "adaln_proj" in path and in_mismatch:
        raise ValueError(
            f"{path}: LoRA expects in_features={branch.in_dim}, but loaded model has "
            f"({w_out}, {w_in}) (pruned t_dim={w_in}); set modules='no adaln' or 'attention + mlp'"
        )
    raise ValueError(
        f"{path}: LoRA shape ({branch.out_dim}, {branch.in_dim}) does not match "
        f"model weight ({w_out}, {w_in})"
    )


def _pdd_head_delta(h, branches, grid, start, stop, out_base):
    active = [br for br in branches if br.gate is None or br.gate.active]
    if not active:
        return out_base
    if not out_base.is_contiguous():
        out_base = out_base.contiguous()
    pdd_steps = len(grid) - 1
    dim = out_base.shape[-1]
    flat_h = h.reshape(-1, h.shape[-1])
    delta = torch.zeros(flat_h.shape[0], pdd_steps * dim, dtype=out_base.dtype, device=out_base.device)
    active_factors = [(br, br.device_factors(delta)) for br in active]
    for a in range(0, flat_h.shape[0], LINEAR_CHUNK_ROWS):
        b = min(a + LINEAR_CHUNK_ROWS, flat_h.shape[0])
        for br, factors in active_factors:
            br.add_into(flat_h[a:b], delta[a:b], factors)
    drows = delta.view(flat_h.shape[0], pdd_steps, dim)
    dt = [grid[k] - grid[k + 1] for k in range(start, stop)]
    w = torch.tensor(dt, dtype=out_base.dtype, device=out_base.device) / sum(dt)
    first = max(start, 1)
    combined = drows[:, 0, :]
    if first < stop:
        combined = combined + torch.einsum("k,nkd->nd", w[first - start:], drows[:, first:stop, :])
    out_base.view(-1, dim).add_(combined)
    return out_base


def _pdd_final_layer_forward(final_layer, video_branches, audio_branches):
    """`FinalLayer.forward` when `pdd_steps > 1`, where `_pdd_head` reads
    `head.weight` directly without calling `head.forward`."""
    v_tuple = tuple(video_branches)
    a_tuple = tuple(audio_branches)

    def forward(x, t_emb, video_seg, audio_seg, sigma, sample_sigmas, grids):
        shift, scale = final_layer.adaln_proj(t_emb)
        n = final_layer.pdd_steps
        if sample_sigmas is None:
            raise ValueError("MiniMax H3 PDD heads need the sampler's sigma schedule")
        i = int((sample_sigmas - sigma).abs().argmin())
        sigma_next = sample_sigmas[min(i + 1, sample_sigmas.shape[0] - 1)]
        start, stop = (
            min(range(n + 1), key=lambda k: abs(grids[0][k] - float(s)))
            for s in (sigma, sigma_next)
        )
        start = min(start, n - 1)
        stop = max(stop, start + 1)
        out = []
        for head, seg, grid, h_branches in zip(
            (final_layer.video_out, final_layer.audio_out),
            (video_seg, audio_seg),
            grids,
            (v_tuple, a_tuple),
        ):
            h = final_layer._modulate(x, shift, scale, seg)
            base_out = mm_h3._pdd_head(head, h, grid, start, stop)
            if h_branches:
                base_out = _pdd_head_delta(h, h_branches, grid, start, stop, base_out)
            out.append(base_out)
        return out

    forward._h3_lora_final_pdd = (final_layer, v_tuple, a_tuple)
    return forward


def install(m, branches):
    """Install every branch on the ModelPatcher `m` itself, as object patches.

    `attach` is this on a clone. Chained `MiniMaxH3LoRABranch` calls accumulate
    immutable branch tuples on `m.object_patches` while refusing any foreign
    non-`lora_branch` forward patch."""
    dm = m.get_model_object("diffusion_model")
    has_audio = (
        getattr(dm, "audio_patch_proj", None) is not None
        or getattr(getattr(dm, "final_layer", None), "audio_out", None) is not None
    )
    skipped_audio = []
    if not has_audio:
        filtered = {}
        for path, branch in branches.items():
            if _is_audio_stream_path(path):
                skipped_audio.append(path)
            else:
                filtered[path] = branch
        if skipped_audio:
            log.info(
                "[h3] LoRA branch: skipped %d audio stream module(s) on audio-free model (%s)",
                len(skipped_audio),
                ", ".join(skipped_audio),
            )
        if not filtered and branches:
            raise ValueError(
                f"LoRA targets only audio stream modules ({skipped_audio}), "
                f"which this audio-free model lacks"
            )
        branches = filtered

    final_layer = getattr(dm, "final_layer", None)
    pdd_steps = int(getattr(final_layer, "pdd_steps", 1)) if final_layer is not None else 1

    taken = []
    patches = {}
    fc2 = {p for p in branches if p.endswith("mlp.fc2")}
    pdd_heads = (
        {p for p in branches if p in ("final_layer.video_out", "final_layer.audio_out")}
        if pdd_steps > 1
        else set()
    )
    for path, branch in branches.items():
        if path in fc2:
            continue
        mod = m.get_model_object(PREFIX + path)
        # Duck-typed: the int8 checkpoints load through
        # `comfy.ops.mixed_precision_ops`, whose Linear is not a torch.nn.Linear.
        if getattr(getattr(mod, "weight", None), "ndim", 0) != 2:
            raise ValueError(f"{path} is a {type(mod).__name__} with no 2-D weight; this "
                             f"node only branches linear modules and MLP.fc2")
        _check_branch_shape(path, branch, mod, pdd_steps=pdd_steps)
        if path in pdd_heads:
            continue
        # The ORIGINAL forward, through `get_model_object` on the `.forward` key,
        # which reads the backup the clones of one checkpoint share. `mod.forward`
        # is whatever is applied right now: another model's branch, if it is
        # still loaded, which this one would then wrap (2026-09-26: FlashGen ran
        # base + Turbo + PDD + FlashGen; `check_lora_branch.py` reproduces it).
        key = f"{PREFIX}{path}.forward"
        if key in m.object_patches:
            existing = m.object_patches[key]
            chain = getattr(existing, "_h3_lora_linear", None)
            if chain is None:
                taken.append(key)
            else:
                base_fwd, prev_branches = chain
                patches[key] = _linear_forward(base_fwd, (*prev_branches, branch))
        else:
            patches[key] = _linear_forward(m.get_model_object(key), (branch,))
    if pdd_heads:
        fl_key = f"{PREFIX}final_layer.forward"
        new_v = (branches["final_layer.video_out"],) if "final_layer.video_out" in pdd_heads else ()
        new_a = (branches["final_layer.audio_out"],) if "final_layer.audio_out" in pdd_heads else ()
        if fl_key in m.object_patches:
            existing_fl = m.object_patches[fl_key]
            chain_fl = getattr(existing_fl, "_h3_lora_final_pdd", None)
            if chain_fl is None:
                taken.append(fl_key)
            else:
                _, prev_v, prev_a = chain_fl
                patches[fl_key] = _pdd_final_layer_forward(
                    final_layer, (*prev_v, *new_v), (*prev_a, *new_a)
                )
        else:
            patches[fl_key] = _pdd_final_layer_forward(final_layer, new_v, new_a)
    for path in fc2:
        fc2_mod = m.get_model_object(PREFIX + path)
        if getattr(getattr(fc2_mod, "weight", None), "ndim", 0) != 2:
            raise ValueError(f"{path} is a {type(fc2_mod).__name__} with no 2-D weight")
        _check_branch_shape(path, branches[path], fc2_mod, pdd_steps=pdd_steps)
        parent = path[:-len(".fc2")]
        mlp = m.get_model_object(PREFIX + parent)
        fc1_key = f"{PREFIX}{parent}.fc1.forward"
        fc1_forward = patches.get(fc1_key, m.object_patches.get(fc1_key, m.get_model_object(fc1_key)))
        mlp_key = f"{PREFIX}{parent}.forward"
        if mlp_key in m.object_patches:
            existing_mlp = m.object_patches[mlp_key]
            chain_mlp = getattr(existing_mlp, "_h3_lora_mlp", None)
            if chain_mlp is None:
                taken.append(mlp_key)
            else:
                _, _, prev_fc2 = chain_mlp
                patches[mlp_key] = _mlp_forward(mlp, fc1_forward, (*prev_fc2, branches[path]))
        else:
            patches[mlp_key] = _mlp_forward(mlp, fc1_forward, (branches[path],))
    for mlp_key, existing_mlp in m.object_patches.items():
        if mlp_key in patches:
            continue
        chain_mlp = getattr(existing_mlp, "_h3_lora_mlp", None)
        if chain_mlp is None:
            continue
        mlp_obj, _, prev_fc2 = chain_mlp
        fc1_key = f"{mlp_key[:-len('.forward')]}.fc1.forward"
        if fc1_key in patches:
            patches[mlp_key] = _mlp_forward(mlp_obj, patches[fc1_key], prev_fc2)
    if taken:
        raise ValueError(f"object patches already taken ({len(taken)}), e.g. {taken[:3]}: "
                         f"another node patches these forwards, and the last writer "
                         f"would silently win")
    for key, fn in patches.items():
        m.add_object_patch(key, fn)
    return m


class MiniMaxH3LoRABranch(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3LoRABranch",
            display_name="MiniMax H3 LoRA (exact branch)",
            category="MiniMax H3/loaders",
            description=(
                "Loads a LoRA for MiniMax H3 and applies it at the call, y = W x + B (A x), "
                "instead of merging it into the weight. On the int8 checkpoints a merged "
                "LoRA is requantized, and a delta below one int8 step (FlashGen, LightX2V "
                "Turbo) survives only as rounding noise. Replaces LoraLoaderModelOnly; "
                "do not use both for one file."),
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input("lora_name", options=folder_paths.get_filename_list("loras")),
                io.Float.Input("strength", default=1.0, min=-10.0, max=10.0, step=0.01,
                               tooltip="ComfyUI's LoRA strength: the delta is strength * alpha / rank * B A."),
                io.Combo.Input("modules", options=list(MODULE_CHOICES), default="all", optional=True,
                               tooltip="Which of the LoRA's modules apply: all, everything but the "
                                       "timestep modulation (adaln), adaln alone, attention alone, "
                                       "the MLP alone, or attention + mlp."),
                io.String.Input("blocks", default="all", optional=True,
                                tooltip="'all', or DiT block indices/ranges such as '0-24,40' and/or "
                                        "'refiner', 'final_layer'. A numeric list keeps only those DiT "
                                        "blocks; add 'refiner' or 'final_layer' to include the token "
                                        "refiner or the final layer."),
                io.Float.Input("start_percent", default=0.0, min=0.0, max=1.0, step=0.01,
                               optional=True,
                               tooltip="The DiT branch applies from this fraction of the sampler's steps "
                                       "(token_refiner runs once before step 0 and is not step-gated)."),
                io.Float.Input("end_percent", default=1.0, min=0.0, max=1.0, step=0.01,
                               optional=True,
                               tooltip="The DiT branch applies until this fraction of the sampler's steps. "
                                       "A few-step distill usually needs its LoRA on every step."),
                io.Float.Input("first_step_mean_scale", default=1.0, min=0.0, max=1.0, step=0.05,
                               optional=True,
                               tooltip="On the first sampling step only: scales the part of this LoRA's "
                                       "input that is the same on every target video token (the token "
                                       "mean, once that step's timestep shift is taken out), on "
                                       "attn.qkv_proj and mlp.fc1. 1.0 leaves the LoRA as it is.\n\n"
                                       "0.25 is the value its source uses (ComfyUI-MAINodes, "
                                       "experimental branch), which claims it brings back seed-to-seed "
                                       "variety on a few-step distill LoRA. Not judged here yet. It adds "
                                       "no model call.\n\n"
                                       "Left off, and logged, when a video denoise mask is wired or the "
                                       "model is not the audio-video one."),
                io.Combo.Input("row_scope", options=list(ROW_SCOPE_CHOICES), default="all", optional=True,
                               tooltip="Which packed sequence rows this LoRA branch applies to. "
                                       "'all' (default) applies to every row; 'ref_img' applies only to "
                                       "visual reference rows (`ref_img`, e.g. CodecOPSD reference-row LoRAs) "
                                       "so it stacks cleanly under whole-sequence LoRAs like Pika."),
            ],
            outputs=[io.Model.Output(display_name="model")],
        )

    @classmethod
    def execute(cls, model, lora_name, strength=1.0, modules="all", blocks="all",
                start_percent=0.0, end_percent=1.0, first_step_mean_scale=1.0,
                row_scope="all") -> io.NodeOutput:
        if not start_percent < end_percent:
            raise ValueError(f"start_percent {start_percent} must be below end_percent {end_percent}")
        if row_scope not in ROW_SCOPE_CHOICES:
            raise ValueError(f"row_scope must be one of {ROW_SCOPE_CHOICES}, got {row_scope!r}")
        first_step_mean_scale = float(first_step_mean_scale)
        if not 0.0 <= first_step_mean_scale <= 1.0:
            raise ValueError(f"first_step_mean_scale {first_step_mean_scale} must be within 0.0 and 1.0")
        if row_scope != "all" and first_step_mean_scale != 1.0:
            raise ValueError(
                "first_step_mean_scale scales target video rows and cannot be combined with "
                f"row_scope={row_scope!r}; set first_step_mean_scale back to 1.0."
            )
        path = folder_paths.get_full_path_or_raise("loras", lora_name)
        header_alpha = _read_safetensors_lora_alpha(path)
        sd = native_keys(comfy.utils.load_torch_file(path, safe_load=True), model,
                         header_alpha=header_alpha)
        branches = parse_lora(sd, strength)
        branches = select(branches, modules, parse_blocks(blocks))
        if not branches:
            raise ValueError(f"modules={modules!r}, blocks={blocks!r} keep no module of {lora_name}")
        scope_obj = None
        if row_scope == "ref_img":
            dit_branches = {
                bpath: br for bpath, br in branches.items()
                if not bpath.startswith("token_refiner.") and not bpath.startswith("final_layer.")
            }
            if not dit_branches:
                raise ValueError(
                    f"row_scope='ref_img' needs DiT block modules, but {lora_name} under "
                    f"modules={modules!r}, blocks={blocks!r} kept none."
                )
            branches = dit_branches
            scope_obj = _RowScope("ref_img")
            for br in branches.values():
                br.row_scope = scope_obj
        windowed = (start_percent, end_percent) != (0.0, 1.0)
        if windowed:
            window = _Window(start_percent, end_percent)
            for bpath, br in branches.items():
                if not bpath.startswith("token_refiner."):
                    br.gate = window
        first_step = None
        if first_step_mean_scale != 1.0:
            first_step = _FirstStepMean(first_step_mean_scale)
            marked = mark_first_step(branches, first_step)
            if not marked:
                raise ValueError(
                    f"first_step_mean_scale {first_step_mean_scale}: modules={modules!r}, "
                    f"blocks={blocks!r} keep no attn.qkv_proj or mlp.fc1 of a DiT block from "
                    f"{lora_name}, so there is nothing for it to scale. Set it back to 1.0.")
        m = attach(model, branches)
        to = m.model_options["transformer_options"] = m.model_options.get(
            "transformer_options", {}
        ).copy()
        prev_branches = tuple(to.get("h3_lora_branches", ()))
        to["h3_lora_branches"] = prev_branches + (
            {
                "path": str(path),
                "file": os.path.basename(path),
                "strength": float(strength),
                "modules": str(modules),
                "blocks": str(blocks),
                "start_percent": float(start_percent),
                "end_percent": float(end_percent),
                "first_step_mean_scale": first_step_mean_scale,
                "row_scope": str(row_scope),
            },
        )
        if scope_obj is not None:
            m.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, f"h3_lora_row_scope_{id(scope_obj)}",
                                   _row_scope_wrapper(scope_obj))
        if windowed:
            m.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "h3_lora_branch_window",
                                   _window_wrapper(window))
        if first_step is not None:
            install_first_step(m, first_step, marked)
            m.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, FIRST_STEP_WRAPPER_KEY,
                                   _first_step_wrapper(first_step))
        log.info("[h3] LoRA branch: %s at strength %g, %d module(s) applied at the call "
                 "(modules %s, blocks %s, steps %g-%g, first-step mean scale %g, row_scope %s)", lora_name,
                 strength, len(branches), modules, blocks, start_percent, end_percent,
                 first_step_mean_scale, row_scope)
        return io.NodeOutput(m)

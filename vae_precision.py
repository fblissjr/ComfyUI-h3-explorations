"""Split the H3 video VAE's encode precision from its decode precision.

ComfyUI carries ONE dtype per VAE object. `comfy/sd.py` picks it once
(`vae_dtype`), casts the whole model to it, and both the encode and the decode
paths cast their input to the same thing. On this card that resolves to fp16
unless `--fp32-vae` is passed, and that flag moves both halves together.

The released pipeline does not treat the two halves the same. It keeps the
video VAE resident in fp32 *because the same module also encodes keyframes and
references*, and decodes under fp16 autocast. So the vendor configuration is
not expressible through the flag: `--fp32-vae` buys the encode side by paying
for a decode nobody asked for.

The prices are not symmetric either, which is the whole reason this node is
worth having. Read out of the shipped fp16 checkpoint on 2026-08-21, the
decoder is 93% of the file and the encoder is 7% -- 4.51 GiB against 0.34 GiB.
Promoting the encoder to fp32 costs about a third of a gigabyte. Promoting the
decoder costs four and a half, plus the 2-3x decode time that got `--fp32-vae`
reverted on 2026-08-10 (the reasoning is in `<comfy>/start.sh`, and it still
stands for the decoder).

**Nothing here says fp32 encode looks better.** That is unmeasured. This node
exists so the question can be asked at its own price instead of bundled with a
decode regression, and the arms it enables are a reference render with the
encoder at fp16 against the same render with it at fp32.

How the dtypes are kept consistent. `vae_dtype` becomes the ENCODER's dtype,
because that is what `VAE.encode` casts pixels to. The decoder is left alone,
and `first_stage_model.decode` is wrapped so the latent is cast back to
whatever the decoder actually holds. Both boundaries therefore agree no matter
which combination is selected, including the do-nothing one.

The cast happens on the loaded module, which the VAE wrapper shares. That is
deliberate: a graph has one H3 video VAE, and the decode wrapper normalises the
latent at entry, so a second consumer of the same object still decodes
correctly. It is idempotent -- the marker below means re-running does not
re-wrap.
"""

from __future__ import annotations

import copy
import logging

import torch
from comfy_api.latest import io

logger = logging.getLogger(__name__)

_WRAPPED = "_h3_dtype_wrappers"

DTYPES = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}
# The video VAE declares working_dtypes [float16, float32] in comfy/sd.py, so
# bf16 is offered for the encoder only on the same terms as any other
# unsupported-but-runnable choice: it is not a dtype the release uses.
CHOICES = ["unchanged", "fp32", "fp16", "bf16"]


def _module_dtype(module):
    for sub in module.modules():
        for name, param in sub.named_parameters(recurse=False):
            if param.is_floating_point():
                archived = getattr(sub, f"{name}_comfy_model_dtype", None)
                return archived if isinstance(archived, torch.dtype) else param.dtype
    for p in module.parameters():
        return p.dtype
    return None


def _needs_dtype_change(module, target_dtype) -> bool:
    """True when any floating-point param/buffer or its archived model dtype differs from `target_dtype`."""
    for sub in module.modules():
        for name, param in sub.named_parameters(recurse=False):
            if param.is_floating_point():
                archived = getattr(sub, f"{name}_comfy_model_dtype", None)
                if param.dtype != target_dtype or (archived is not None and archived != target_dtype):
                    return True
        for name, buf in sub.named_buffers(recurse=False):
            if buf.is_floating_point():
                archived = getattr(sub, f"{name}_comfy_model_dtype", None)
                if buf.dtype != target_dtype or (archived is not None and archived != target_dtype):
                    return True
    return False


def _reset_patcher_for_dtype_change(vae, model) -> None:
    """Release cached VBAR allocations, pinned host buffers, and loaded backups before an in-place cast.

    `ModelPatcherDynamic.load()` reuses existing `m._v` allocations (`if not hasattr(m, "_v")`) and
    restores `patcher.backup` on reload. Promoting e.g. an fp16-staged encoder to fp32 without
    clearing those leaves fp16-sized VBAR slots (`22528` bytes vs `41472` needed for `conv_in`) and
    triggers `ValueError: Buffer too small` on the next forward pass.
    """
    try:
        import comfy.model_management as _mm
        _mm.synchronize()
    except Exception:
        _mm = None
    try:
        import comfy.model_prefetch as _mprefetch
        _mprefetch.cleanup_prefetch_queues()
    except Exception:
        pass

    patcher = getattr(vae, "patcher", None)
    if patcher is not None:
        if _mm is not None and hasattr(_mm, "unload_model_and_clones") and hasattr(patcher, "clone_base_uuid"):
            try:
                _mm.unload_model_and_clones(patcher)
            except Exception:
                pass
        if hasattr(patcher, "unpatch_model"):
            patcher.unpatch_model(getattr(patcher, "offload_device", None), unpatch_weights=True)
        if hasattr(patcher, "size"):
            patcher.size = 0

    for sub in model.modules():
        for attr in ("_v", "_v_block", "_v_signature", "_v_weight", "_v_bias"):
            sub.__dict__.pop(attr, None)
        group = getattr(sub, "_combined_linear", None)
        if group is not None:
            group._v = None
            group._v_weight = None

    dynamic_vbars = getattr(model, "dynamic_vbars", None)
    if isinstance(dynamic_vbars, dict):
        for dev in list(dynamic_vbars.keys()):
            vb = dynamic_vbars.pop(dev)
            if vb is not None and hasattr(vb, "close"):
                vb.close()


def _is_quantized(module) -> bool:
    """True when any parameter is core's QuantizedTensor (comfy/quant_ops.py),
    which reports its logical dtype, so `_module_dtype` cannot tell."""
    return any(type(p.data).__name__ == "QuantizedTensor" for p in module.parameters())


def _sync_archived_dtypes(module, dtype):
    """Update ComfyUI's `*_comfy_model_dtype` markers so dynamic-VRAM reloads preserve our cast."""
    for sub in module.modules():
        for param_name, param in sub.named_parameters(recurse=False):
            if param.is_floating_point():
                setattr(sub, f"{param_name}_comfy_model_dtype", dtype)
        for buf_name, buf in sub.named_buffers(recurse=False):
            if buf.is_floating_point():
                setattr(sub, f"{buf_name}_comfy_model_dtype", dtype)


def _wrap_boundaries(first_stage_model):
    """Cast at both module boundaries to whatever that half actually holds.

    BOTH halves are wrapped, not just the one being promoted, and that is the
    point rather than symmetry for its own sake. The wrapper object this node
    returns is a copy; the module underneath is shared. So a graph can wire the
    ORIGINAL wrapper -- still advertising its old `vae_dtype` -- into a plain
    encode or decode alongside ours. Normalising at the module entry means that
    path stays correct instead of hitting a dtype mismatch that depends on
    which node ran first.

    Idempotent: the marker means a second pass does not wrap a wrapper.
    """
    if getattr(first_stage_model, _WRAPPED, False):
        return
    original_decode = first_stage_model.decode
    original_encode = first_stage_model.encode

    def decode(z, *args, **kwargs):
        target = _module_dtype(first_stage_model.decoder)
        if target is not None and torch.is_tensor(z) and z.dtype != target:
            z = z.to(target)
        return original_decode(z, *args, **kwargs)

    def encode(x, *args, **kwargs):
        target = _module_dtype(first_stage_model.encoder)
        if target is not None and torch.is_tensor(x) and x.dtype != target:
            x = x.to(target)
        return original_encode(x, *args, **kwargs)

    first_stage_model.decode = decode
    first_stage_model.encode = encode
    setattr(first_stage_model, _WRAPPED, True)


class MiniMaxH3VAEPrecision(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3VAEPrecision",
            display_name="MiniMax H3 VAE Precision (encode/decode split)",
            category="MiniMaxH3/experimental",
            description=(
                "Set the H3 video or image VAE's encoder and decoder precision "
                "independently. The released pipelines run reference encoding in "
                "fp32 and decode under fp16, which ComfyUI's single --fp32-vae "
                "flag cannot express. The encoder is ~7% of the weights, so "
                "fp32 encode is cheap; fp32 decode is not, and on "
                "MiniMaxH3ImageVAE fp16 decode already measures 52.26 dB PSNR "
                "against fp32 (vs 44.14 dB in bf16)."
            ),
            inputs=[
                io.Vae.Input("vae"),
                io.Combo.Input(
                    "encoder", options=CHOICES, default="fp32",
                    tooltip=(
                        "Precision for the half that encodes references, "
                        "keyframes and any input frames. fp32 matches the "
                        "released pipeline's residency and costs about 0.34 "
                        "GiB more than fp16 on the shipped checkpoint. "
                        "Whether it changes the output is UNMEASURED."
                    ),
                ),
                io.Combo.Input(
                    "decoder", options=CHOICES, default="unchanged",
                    tooltip=(
                        "Precision for the half that turns latents into "
                        "frames. Leave unchanged. fp32 here costs ~4.5 GiB "
                        "and 2-3x decode time, and the release does not do "
                        "it -- it decodes under fp16."
                    ),
                ),
            ],
            outputs=[io.Vae.Output()],
        )

    @classmethod
    def fingerprint_inputs(cls, encoder="fp32", decoder="unchanged", **kwargs):
        # The cast lands on a module the loader caches, so a byte-identical
        # resubmission would otherwise be served from the node cache with
        # whatever dtype the PREVIOUS run left behind. Returning the pair
        # makes a changed selection re-execute. Same reasoning as
        # `reference_fit.py`'s guard on its clamp-lifting arm.
        return f"{encoder}/{decoder}"

    @classmethod
    def execute(cls, vae, encoder="fp32", decoder="unchanged") -> io.NodeOutput:
        model = getattr(vae, "first_stage_model", None)
        if model is None or not hasattr(model, "encoder") or not hasattr(model, "decoder"):
            raise ValueError(
                "MiniMaxH3VAEPrecision needs a VAE whose module exposes "
                "`encoder` and `decoder`; got "
                f"{type(model).__name__}. The H3 video VAE does. The H3 "
                "AUDIO VAE does not go through this node -- it is fp32 in "
                "ComfyUI already, which is what the release uses."
            )

        for half, choice in (("encoder", encoder), ("decoder", decoder)):
            if choice != "unchanged" and _is_quantized(getattr(model, half)):
                # The INT8 ConvRot video VAE (h3_config.MODELS["video_vae"] since
                # 0.151.0) quantizes its decoder: `.to(dtype)` on those weights
                # is untested, and a silent dequantize or a corrupted decode
                # are both worse than a refusal.
                raise ValueError(
                    f"MiniMaxH3VAEPrecision: this VAE's {half} holds quantized "
                    f"weights, so {half}={choice!r} is refused. Leave it "
                    f"'unchanged', or load the fp16 file "
                    f"(h3_config.VIDEO_VAE_FP16) to change its precision.")

        out = copy.copy(vae)
        enc_dt = DTYPES[encoder] if encoder != "unchanged" else None
        dec_dt = DTYPES[decoder] if decoder != "unchanged" else None
        enc_changed = enc_dt is not None and (
            _needs_dtype_change(model.encoder, enc_dt)
            or (hasattr(model, "quant_conv") and _needs_dtype_change(model.quant_conv, enc_dt))
        )
        dec_changed = dec_dt is not None and (
            _needs_dtype_change(model.decoder, dec_dt)
            or (hasattr(model, "post_quant_conv") and _needs_dtype_change(model.post_quant_conv, dec_dt))
        )
        if enc_changed or dec_changed:
            _reset_patcher_for_dtype_change(vae, model)
        if enc_dt is not None:
            model.encoder.to(enc_dt)
            _sync_archived_dtypes(model.encoder, enc_dt)
            if hasattr(model, "quant_conv"):
                model.quant_conv.to(enc_dt)
                _sync_archived_dtypes(model.quant_conv, enc_dt)
        if dec_dt is not None:
            model.decoder.to(dec_dt)
            _sync_archived_dtypes(model.decoder, dec_dt)
            if hasattr(model, "post_quant_conv"):
                model.post_quant_conv.to(dec_dt)
                _sync_archived_dtypes(model.post_quant_conv, dec_dt)
        if encoder != "unchanged" or decoder != "unchanged":
            # comfy/sd.py::VAE.model_size caches `self.size` on first call and
            # copies `n.size = self.size` on clone. Promoting the encoder to
            # fp32 adds ~0.34 GiB on the shared module; clearing both caches
            # makes model_management recompute the live footprint.
            vae.size = None
            out.size = None

        enc_dtype = _module_dtype(model.encoder)
        dec_dtype = _module_dtype(model.decoder)
        if enc_dtype is not None:
            # VAE.encode casts pixels to vae_dtype, so it has to be the
            # encoder's. The decode side is handled by the wrapper instead.
            out.vae_dtype = enc_dtype
        if dec_dtype is not None and callable(getattr(vae, "memory_used_decode", None)):
            # `comfy/sd.py` calls `self.memory_used_decode(shape, self.vae_dtype)`.
            # Without overriding it, `vae_dtype=fp32` causes fp16 decodes to
            # reserve 2x VRAM and trigger unnecessary evictions / tiled fallback.
            orig_mem_dec = vae.memory_used_decode
            base_mem_dec = getattr(orig_mem_dec, "_h3_orig_mem_dec", orig_mem_dec)

            def _mem_dec(shape, _dtype, _base=base_mem_dec, _dt=dec_dtype):
                return _base(shape, _dt)

            _mem_dec._h3_orig_mem_dec = base_mem_dec
            out.memory_used_decode = _mem_dec
        _wrap_boundaries(model)

        logger.info(
            "[h3] VAE precision: encoder=%s decoder=%s (vae_dtype=%s)",
            enc_dtype, dec_dtype, out.vae_dtype,
        )
        return io.NodeOutput(out)

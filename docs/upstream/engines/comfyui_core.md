# ComfyUI core: what the pack runs on (trusted least as evidence)

last updated: 2026-12-19 (verified `bench/check_reference_encode.py`, `bench/check_h3_encoder_loader.py`, `bench/check_sam31_corrections.py`, and `bench/check_lora_branch.py` at `HEAD`; core removed `transformers` in favor of `ComfyUI/comfy/text_encoders/tokenizer.py`, added `MiniMaxH3ImageVAE` whole-row tile batching, gated H3/attention inference paths on `in_training`, added DFlash `M8`/`M16` + `graph_owners` in `Llama2_.forward`, and prioritized cuDNN SDPA on Windows SM90/SM10X, [`../sweeps/2026-12-19.md`](../sweeps/2026-12-19.md)); 2026-12-15 (the encoder-loop pin moved after two inactive edits to `Llama2_.forward`; core fixed three SAM 3.1 departures; a two-half MLP split and sequential window sampling merged, [`../sweeps/2026-12-15.md`](../sweeps/2026-12-15.md)); 2026-12-02 (no change in the H3 model, nodes or attention; `bench/check_reference_encode.py` passes at HEAD after `3b161463`; horizon rows corrected, [`../sweeps/2026-12-02.md`](../sweeps/2026-12-02.md)); 2026-11-22 (no change in the H3 model, nodes or encoder; `ModelMergeMiniMaxH3`, a dynamic-VRAM schedule fix and the comfy-kitchen `0.2.42` pin, [`../sweeps/2026-11-22.md`](../sweeps/2026-11-22.md); `bench/check_reference_encode.py` passed at HEAD); 2026-11-17 (MiniMax-H3-Image path read against the engines, [`../sweeps/2026-11-17_h3_image.md`](../sweeps/2026-11-17_h3_image.md); `bench/check_reference_encode.py` passed at HEAD); 2026-11-15 (page created; state as of [`../sweeps/2026-11-15.md`](../sweeps/2026-11-15.md))

**The owner trusts core least as evidence of how H3 should work (2026-11-15).** It is watched more closely than
anything else, though, because the pack runs on it, copies parts of it and patches it at runtime. A change in a
function the pack copies or pins is the most urgent kind of finding here. Where core and sglang differ, sglang is the
reference. The GitHub repo is `Comfy-Org/ComfyUI`, and the checkout is `../..`.

## Where its H3 code lives (ComfyUI root)

| area | path |
|---|---|
| DiT, packing, sampling, VAEs | `comfy/ldm/minimax/` (`model.py`, `sampling.py`, `vae.py`) |
| nodes | `comfy_extras/nodes_minimax_h3.py` |
| encoder and tokenizer | `comfy/text_encoders/minimax.py`, `llama.py`, `qwen_vl.py`, `qwen35.py` |
| model detection and VAE choice | `comfy/model_detection.py`, `comfy/sd.py` |
| quantized ops and dynamic VRAM | `comfy/ops.py`, `comfy/model_patcher.py`, `comfy/model_management.py` |

## What the pack depends on, and what holds it

- `bench/check_reference_encode.py::PINNED` hashes `Attention.forward` and `TransformerBlock.forward` from `ComfyUI/comfy/text_encoders/llama.py`; `Llama2_.forward` is held by `bench/check_reference_encode.py::small_model_cases` behavioral parity and the `comfy.model_prefetch` call-contract trace rather than a source hash (`605df6276` added `graph_owners`, `SPEC_ROWS`, and `pause_malloc_graph` around `all_intermediate` outside the conditioning path). Passed at core `HEAD` on 2026-12-19. `MLP.forward` changed (`48b090cb6`) and is not pinned.
- `h3_encoder_loader.py` (`MiniMaxH3EncoderLoader`, `validate_tokenizer`, `validate_inventory`, `native_encoder_contract`) and `ComfyUI/comfy/text_encoders/minimax.py::MiniMaxQwenSDTokenizer` now run on `ComfyUI/comfy/text_encoders/tokenizer.py::FastTokenizer` and `ComfyUI/comfy/text_encoders/tokenizer.py::Qwen2Tokenizer` after `62656ab3b` (#18481) removed `transformers` imports from core's text encoders. `bench/check_h3_encoder_loader.py` passed at `HEAD` on 2026-12-19 (`special-token arithmetic` and both local encoders verified). Four pack runtime modules (`reference_geometry.py`, `reference_report.py`, `reference_conditioning.py`, `sapiens2_parts.py`) plus bench scripts still import `transformers` directly (`ComfyUI/requirements.txt` still keeps `transformers>=4.50.3` today).
- `lora_branch.py` follows core's `FinalLayer` / `_pdd_head` signatures, which changed in `ede4e5fe8` and are already followed, and `bench/check_lora_branch.py` passed at `HEAD` on 2026-12-19 after `3345662d7` (#18576). Re-checked on 2026-12-19: `ComfyUI/comfy/ops.py::resolve_cast_module_with_vbar` still performs `requantize_from_float` in `post_cast` (`lora_branch.py`'s line-5 docstring reference remains accurate; `_v_relayout` lives in `ComfyUI/comfy/model_prefetch.py::pin_modules`).
- `sol_attn_h3.py` uses the `("double_block", i)` patch contract (`ComfyUI/comfy/ldm/minimax/model.py:685`), unchanged. In `ComfyUI/comfy/ldm/modules/attention.py::wrap_attn`, `optimized_attention_override` remains ahead of `preferred_attention` (which `3345662d7` now gates off when `model_management.in_training` is true).
- `reference_encode.py` imports `IMAGE_ENCODE_SEED` (`ComfyUI/comfy/ldm/minimax/vae.py:1027`), renamed from `PH3_IMAGE_ENCODE_SEED` in `ede4e5fe8`.
- `vae_precision.py::MiniMaxH3VAEPrecision` overrides `memory_used_decode` and wraps `first_stage_model.decode`/`encode` around `ComfyUI/comfy/sd.py::VAE.decode`. Core `677c36e22` (#18572) now batches up to a full tile row (`10 MiB * element_size` per tile) for `z_row.shape[2] == 1` inside `ComfyUI/comfy/ldm/minimax/vae.py::MiniMaxH3VideoVAE._decode_tile_row`, inherited by `ComfyUI/comfy/ldm/minimax/vae.py::MiniMaxH3ImageVAE` (deprecated `ph3_image_nodes.py` was removed from this pack in `a7ca356f`).
- `sam31_corrections.py` (`core_maps_range`, `core_selects_ptr_token`, `memory_selection`, `correct_detector_presence`) passed `bench/check_sam31_corrections.py` (`25/25`) at `HEAD` on 2026-12-19; core made no edits to `ComfyUI/comfy/ldm/sam3/` or `ComfyUI/comfy_extras/nodes_sam3.py` since 2026-12-15.

## State as of 2026-12-19

- **Since 2026-12-15** (checked by hand against `../..` at `3345662d7a`):
  - **LoRA training guards on H3 and attention (`3345662d7`, #18576):** `ComfyUI/comfy/ldm/minimax/model.py::Attention.forward` imports `comfy_kitchen.backends.eager` and routes `rms_rope_split_half` through `eager` with `cast_weight` when `comfy.model_management.in_training` is true (keeping `comfy.quant_ops.ck.rms_rope_split_half_` at inference); `_mod_gate` clones `x` before in-place `addcmul_` when `in_training`; `DiTBlock.forward` skips the `MLP_CHUNK_TOKENS` two-half split when `in_training`; `ComfyUI/comfy/model_base.py::MiniMaxH3.extra_conds` skips pre-running `preprocess_text_embeds` (`condition_proj` + `token_refiner`) when `in_training`; and `ComfyUI/comfy/ldm/modules/attention.py::wrap_attn` skips checkpoint-selected `preferred_attention` during training. Inference paths are unchanged.
  - **Whole-row VAE tile batching for H3 stills (`677c36e22`, #18572):** `ComfyUI/comfy/ldm/minimax/vae.py::MiniMaxH3VideoVAE._decode_tile_row` changes `z_row.shape[2] == 1` stills from the 4-tile / `128 MiB` cap to `(len(x_idx), 10 * 2**20 * z_row.element_size())`, batching up to an entire tile row per `_decode_pixels` call for `MiniMaxH3ImageVAE` and single-frame `MiniMaxH3VideoVAE` decodes (multi-frame video clips keep `(4, 128 * 2**20)`).
  - **Transformers removal from core tokenizers (`62656ab3b`, #18481; `c6350a836`, #18556; `19c1535e5`, #18480):** Core replaced `transformers` tokenizer imports across `ComfyUI/comfy/sd1_clip.py` and `ComfyUI/comfy/text_encoders/` (including `ComfyUI/comfy/text_encoders/qwen3vl.py` and `ComfyUI/comfy/text_encoders/qwen35.py`) with `ComfyUI/comfy/text_encoders/tokenizer.py::FastTokenizer` and `Qwen2Tokenizer`, and bumped `tokenizers>=0.22.2` in `ComfyUI/requirements.txt` (`transformers>=4.50.3` remains listed there). `MiniMaxQwenSDTokenizer.add_special_tokens` and `h3_encoder_loader.py::validate_tokenizer` still match `vendor_config/` IDs.
  - **DFlash `M8`/`M16` Qwen speculative decoding (`605df6276`, #18078):** Adds `ComfyUI/comfy/text_encoders/dflash.py`, `get_graph_owner` + `graph_owners=None` + `pause_malloc_graph` around `all_intermediate` in `ComfyUI/comfy/text_encoders/llama.py::Llama2_.forward`, `SPEC_ROWS = comfy_kitchen.gated_delta_slot_max`, and `get_dynamic_vram__modules` scoping in `ComfyUI/comfy/model_patcher.py::ModelPatcherDynamic.partially_load` (used by `ComfyUI/comfy/text_encoders/qwen35.py::Qwen35`; not used by `Qwen3VL` / `MiniMaxQwen3VL`, and `Qwen35VisionModel` was untouched).
  - **Windows SM90/SM10X SDPA priority (`de699d5f3`, #18527):** `ComfyUI/comfy/ops.py` sets `SDPA_PRIORITY_OVERRIDES` to try `CUDNN_ATTENTION` before `FLASH_ATTENTION` on Windows Hopper (`9.0`) and Blackwell (`10.x`) GPUs; Linux and SM89 (`SDPA_BACKEND_PRIORITY` starting with `FLASH_ATTENTION`) are unchanged.
  - **`comfy-kitchen` pin (`eb65f84b8`, #18436, 2026-12-13):** `ComfyUI/requirements.txt` pins `comfy-kitchen==0.2.44` (with `comfy-aimdo==0.6.2`).
  - **Read, no H3 effect:** `8c2306cc2` (#18511, Kandinsky ImageSR 2.0), `3a2141a7e` (#18535, ACE Music codes to Yue2), `7f9c8c807` (#17581, HIP mesh ops), `1447f82dc` (#18506, mesh remesh VRAM), and Partner Nodes / template bumps.
- **Since 2026-12-02** ([`../sweeps/2026-12-15.md`](../sweeps/2026-12-15.md), "ComfyUI core"):
  - `comfy/text_encoders/llama.py::Llama2_` changed twice in its `forward` (`84cae5763`, `7f20a415b`), both under
    flags the conditioning path does not set. The pin in `bench/check_reference_encode.py` moved (`dab3a422`).
  - The block MLP runs in two halves above `comfy/ldm/minimax/model.py::MLP_CHUNK_TOKENS` (`fb589eb51`, #18298).
    `lora_branch.py::_mlp_forward` is row-wise and takes either call.
  - The H3 context-window node has `sequential_steps` and `carry_frames` (`4fecde519`, #17993), and a reference
    video as long as the target is sliced per window (`6905872e3`, #17989). `MiniMaxH3._denoise_mask_conds` is
    now `denoise_mask_conds`.
  - **SAM 3.1** (`3f83bfff4`, #18453; `fb1f86977`, #18394): the trunk maps the image range, the text encoder is
    exact GELU and the propagation pointer projects the selected mask's token. No memory selection, and the
    detector's presence score is returned unused. `sam31_corrections.py::core_maps_range` reads the first of
    these off core's code, and the report says which corrections a current core makes moot.
  - Core's sparse attention has a `text_and_audio` sink mode (`84bf9a7b6`, #18317).
- **Its own MiniMax-H3-Image path** (`ede4e5fe8`, #17655): `MiniMaxH3ImageModel`, `MiniMaxH3ImageModelSampling` on
  the PDD grid, `H3ImageVAE`, and the node `MiniMaxH3ImageConditioning`.
- **References.** Never enlarged ([`../topics/reference_sizing.md`](../topics/reference_sizing.md)).
- **Time embedding.** The non-curve branch casts before SiLU. That is the cause release issue #85 traces brightness
  dips to on unpruned files. The pack's shipped graphs load pruned files (curve branch)
  ([`../topics/h3_image_sampling_step.md`](../topics/h3_image_sampling_step.md)).
- **Encoder.** `CombinedLinear` fusion and video input for Qwen 3.x
  ([`../topics/qwen3vl_encoder.md`](../topics/qwen3vl_encoder.md)).
- **Through 2026-11-22** nothing changed in `comfy/ldm/minimax/`, `comfy/text_encoders/minimax.py`, `qwen*`,
  `comfy/ldm/modules/attention.py`, `comfy/lora.py` or `comfy/samplers.py`.
  - `ModelMergeMiniMaxH3` (`a286ac2fb`, #17843) mixes two models by prefix ratio. On pruned files it keeps the
    first model's `adaln_t_table` while mixing `blocks.N.adaln_proj`.
  - A dynamic-VRAM fix stops a backed-up buffer, such as a `model_sampling` object patch from
    `MiniMaxH3SigmaShift`, being restored onto the wrong clone (`a308f3f1d`, #16491).
  - `ComfyUI/requirements.txt` pinned `comfy-kitchen==0.2.42` in `cdbb7ff51` (bumped to `0.2.43`, then `0.2.44` in `eb65f84b8`).
- **Through 2026-12-02** still nothing in `comfy/ldm/minimax/`, `comfy_extras/nodes_minimax_h3.py`, attention or the
  samplers. `ef507153a` touches `llama.py` and `qwen35.py` generation only, outside the pinned functions.
  `8b0f10715` releases VBAR pins when a cast fails part way.
- **H3 audio VAE** runs in fp32 (`comfy/sd.py`, `working_dtypes = [torch.float32]`), and the shipped fp32 file's
  filter buffers load as F32 over the built ones (checked 2026-12-02).
- **Sampling carry.** Core carries audio through the samplers as `(sigma_v / sigma_a) * x_audio` on the video
  schedule (`comfy/model_base.py`). Euler matches a per-stream update; Heun does not (2026-11-22 sweep, item 7).

## MiniMax-H3-Image against the engines, 2026-11-17

Read by hand at HEAD on 2026-11-17. Every implementation is compared on
[`../topics/h3_image_pipeline.md`](../topics/h3_image_pipeline.md). `bench/check_reference_encode.py` passed at that
HEAD.

**Core agrees with the engines on everything the model is shown:**
- **The tokens.** Text to image sends the prompt alone (`comfy/text_encoders/minimax.py`). An edit sends
  `Picture N: ` and a vision block per picture, then the prompt.
- **The tags.** A vision block is tagged as image, its markers included (`token_tags_from_embeds_info`).
- **The packed layout and its positions** (`comfy/ldm/minimax/model.py::PackedLayout`).
- **The reference level** (`VISUAL_COND_TIMESTEP`).
- **The grid and the heads.** The grid is read from the checkpoint (`MiniMaxH3ImageModelSampling`), and the heads
  run in float32 after the final norm and AdaLN (`FinalLayer._modulate`).
- **The VAE tiles,** at the release's tile settings.

**Where core is the outlier:**
- **An in-bounds reference is resampled to the 32 px grid;** the engines crop it (`comfy_extras/nodes_minimax_h3.py::_image_refs`).
- **The reference posterior is drawn at a fixed seed and not rounded to fp16** (`comfy/ldm/minimax/vae.py::H3ImageVAE.encode`,
  `IMAGE_ENCODE_SEED`).
- **The reference encode runs at whatever dtype the VAE was loaded at.** `comfy/sd.py` casts the image VAE to its
  working dtype on load; the engines encode in fp32.
- **The anchor noise restarts one stream at the sampler's seed for every reference** (`_cond_video_rows`). The
  engines take one draw per reference from the request's generator.
- **The edit canvas defaults to image_1's VAE-copy size, with no floor and no resize back.** The engines take the
  size from the request, raise it to a minimum generation area, and resize the decode back.
- **The step is stock `euler`** (the denoised form); the engines use the velocity form. Tested and kept in this pack
  ([`../topics/h3_image_sampling_step.md`](../topics/h3_image_sampling_step.md)).
- **An empty prompt is encoded as one pad token, and the run goes ahead.** Every engine refuses one. No text segment
  is cut; the engines cut each at a fixed token count.
- **A text-encoder copy whose short edge is already `IMAGE_REF_SHORT_EDGE` is resampled to the grid anyway.** When
  the copy is off the grid, core's own preprocessor resizes with bilinear (`comfy/text_encoders/qwen_vl.py::process_qwen2vl_images`),
  where the engines' HF processor resizes with bicubic.

**What this pack takes from core and what it replaces:**
- **Text to image** runs core's `MiniMaxH3ImageConditioning`.
- **An edit** replaces core's node with `MiniMaxH3EncodeImageReferences` and `MiniMaxH3PromptOnImageReferences`.
  These match the engines on the crop, the draw, the fp16 rounding, the fp32 encode, and (since 2026-11-17,
  `reference_encode.py::_snap_h3_image_qwen_grid`) 8-bit bicubic snapping of off-grid Qwen copies
  ([`../../image/h3_image.md`](../../image/h3_image.md), "Edit references, point by point").
- **The anchor stream and the step** stay core's.

## Open upstream work

On [`../horizon.md`](../horizon.md) (plus new H3/infrastructure items from `2026-12-15..2026-12-19`, **title-only** unless marked):
- **Landed since 2026-12-15:** #18572 (batch a whole tile row per decoder call for MiniMax H3 stills) merged as `677c36e22` (checked by hand). (#17993 / #17989 already merged in `4fecde519` / `6905872e3`).
- **New H3 / H3-Image items:**
  - #18583 (open PR): unwrap single-element list latent in `MiniMaxH3ImageModel.forward` (by title; `ComfyUI/comfy/ldm/minimax/model.py::MiniMaxH3ImageModel.forward` calls `x.device` and `torch.empty_like(x)` directly, which would fail if `x` arrives as `[tensor]`).
  - #18495 (open issue): default MiniMax H3 Image Edit does not run — possible bug in `model.py`.
  - #18492 (open issue): MiniMax H3 + EasyCache produces corrupted video from frame 1 on `v0.49.1` (not seen on `v0.48.2`).
  - #18571 (open issue) / #18578 (open PR): ROCm MiniMax H3 still runs out of open files on `v0.49.0`; #18578 raises `RLIMIT_NOFILE` soft limit to `4096` on ROCm.
  - #18032 (open PR): multi-GPU temporal chunk execution in `MiniMaxH3VideoVAE`.
  - #17906 (open PR): speed up MiniMax and Wan VAE convs on ROCm.
  - #18585 (open PR): slow Qwen Image 2.1 VAE decode on GTX 16 series with `Conv2d`.
- **New ops / memory / quantization items:**
  - #18499 (open issue): `TorchCompileModelAdvanced(dynamic=True)` fails on `MixedPrecisionOps` (FP8) with `SymInt AssertionError` in `ComfyUI/comfy/ops.py`.
  - #18509 (open PR): skip reloading dynamic models that are already prepared.
  - #17732 (open issue): RAM pressure cache evicts running workflow's loaded models when not dynamic (e.g. `--highvram`).
  - #18002 (open PR): fix VBAR pin leak when repeating a module in a CUDA-graphed prefetch queue.
  - #18040 (open PR): fix saving int8 quantized models.
  - #15734 (open PR): fix `"Cannot set version_counter for inference tensor"` for quantized weights.
  - #18494 (open PR, MPS) / #17853 (open PR, AMD RDNA3+) / #18524 (open issue, MPS `/free`) / #18500 (open issue, `ImageUpscaleWithModel` FP32 + 512x512 tiling).
- **Carried open items:**
  - #17775 / #17703, the token-chunked MLP. `lora_branch.py::_mlp_forward` would be called per chunk. Still open; core keeps the two-half split above `MLP_CHUNK_TOKENS` (`fb589eb51`, gated off during `in_training` in `3345662d7`).
  - #18455, a dot grid over 243-frame renders after a core update (issue, not reproduced).
  - #17715, the token refiner run on every step. If it merges for inference, `steering/hooks.py::refine_text_context`, `lora_branch.py`, and the control-vector seam need a re-read (`3345662d7` already defers `preprocess_text_embeds` to per-step `_embed_and_pack` when `in_training` is true).
  - #17705 / #17692, the full time-embedder layout warning.
  - #17649, the encoder reference cycle (approved, still open).
  - #17701, the malloc-graph arena.
  - #16712, contiguous packing in place of boolean-mask writes (row order and layout masks unchanged, by its body).
  - #17991 (block 49 nondeterministic under core's sparse attention; kitchen `token_aug`), #18086 (the encoder pinned to the GPU under dynamic VRAM on 24 GB), #18060 (H3 VAE layers follow the passed operations).

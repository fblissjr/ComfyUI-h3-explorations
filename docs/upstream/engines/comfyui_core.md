# ComfyUI core: what the pack runs on (trusted least as evidence)

last updated: 2026-12-15 (the encoder-loop pin moved after two inactive edits to `Llama2_.forward`; core fixed three SAM 3.1 departures; a two-half MLP split and sequential window sampling merged, [`../sweeps/2026-12-15.md`](../sweeps/2026-12-15.md)); 2026-12-02 (no change in the H3 model, nodes or attention; `bench/check_reference_encode.py` passes at HEAD after `3b161463`; horizon rows corrected, [`../sweeps/2026-12-02.md`](../sweeps/2026-12-02.md)); 2026-11-22 (no change in the H3 model, nodes or encoder; `ModelMergeMiniMaxH3`, a dynamic-VRAM schedule fix and the comfy-kitchen `0.2.42` pin, [`../sweeps/2026-11-22.md`](../sweeps/2026-11-22.md); `bench/check_reference_encode.py` passed at HEAD); 2026-11-17 (MiniMax-H3-Image path read against the engines, [`../sweeps/2026-11-17_h3_image.md`](../sweeps/2026-11-17_h3_image.md); `bench/check_reference_encode.py` passed at HEAD); 2026-11-15 (page created; state as of [`../sweeps/2026-11-15.md`](../sweeps/2026-11-15.md))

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

- `bench/check_reference_encode.py` pins core's encoder functions that `reference_encode.py` copies. It passed at
  HEAD on 2026-11-15. `MLP.forward` changed (`48b090cb6`) and is not pinned.
- `lora_branch.py` follows core's `FinalLayer` / `_pdd_head` signatures, which changed in `ede4e5fe8` and are already
  followed. Re-read on 2026-11-17: `comfy/ops.py::resolve_cast_module_with_vbar` still performs `requantize_from_float`
  in `post_cast` (so `lora_branch.py`'s line-5 docstring reference remains accurate; only `_v_relayout` moved into
  `comfy/model_prefetch.py::pin_modules`).
- `sol_attn_h3.py` uses the `("double_block", i)` patch contract, unchanged.
- `reference_encode.py` imports `IMAGE_ENCODE_SEED`, renamed from `PH3_IMAGE_ENCODE_SEED` in `ede4e5fe8`, and already
  uses the new name.
- `ph3_image_nodes.py` citations (`lines 87, 290, 344` for `comfy_extras/nodes_minimax_h3.py`,
  `comfy/text_encoders/qwen35.py`, and `comfy/ldm/minimax/vae.py::H3ImageVAE.encode`) were checked at HEAD on 2026-11-17
  and are already current.

## State as of 2026-12-15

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
  - comfy-kitchen is pinned at `0.2.42` (`cdbb7ff51`).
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

On [`../horizon.md`](../horizon.md):
- #17775 / #17703, the token-chunked MLP. `lora_branch.py::_mlp_forward` would be called per chunk. Still open on
  2026-12-15; core merged a two-half split instead (`fb589eb51`).
- #18455, a dot grid over 243-frame renders after a core update (issue, not reproduced).
- #17715, the token refiner run on every step. If it merges, `steering/hooks.py::refine_text_context`, the refiner
  calls in `steering/nodes.py`, `lora_branch.py` and the control-vector seam need a re-read.
- #17705 / #17692, the full time-embedder layout warning.
- #17649, the encoder reference cycle.
- #17701, the malloc-graph arena.
- #16712, contiguous packing in place of boolean-mask writes (row order and layout masks unchanged, by its body).
- #17991 (block 49 nondeterministic under core's sparse attention; kitchen `token_aug`), #18086 (the encoder pinned
  to the GPU under dynamic VRAM on 24 GB), #17993 / #17989 (sequential window sampling; per-window reference
  slices with audio), #18060 (H3 VAE layers follow the passed operations).

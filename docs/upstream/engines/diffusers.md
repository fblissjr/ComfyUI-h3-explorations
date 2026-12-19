# diffusers: the library port (rank 3)

last updated: 2026-12-19 (no H3 default moved; single-file loader now keeps `_keep_in_fp32_modules` in fp32 under `bf16` and skips non-persistent RoPE buffers; combined TP+CP `ParallelConfig` tested on H3 and H3-Image; Ideogram 4.6 ComfyUI `from_single_file` landed; CodecOPSD H3/H3-Image, Comfy Kitchen kernels, and Comfy metadata follow-ups open, [`../sweeps/2026-12-19.md`](../sweeps/2026-12-19.md)); 2026-12-15 (the Comfy Kitchen int8 attention backend merged; AnyFlow 2.0 for H3 open, [`../sweeps/2026-12-15.md`](../sweeps/2026-12-15.md)); 2026-12-02 (P-Image-OSS rename and Comfy int8 ConvRot loading merged; pruned-checkpoint PR closed, [`../sweeps/2026-12-02.md`](../sweeps/2026-12-02.md)); 2026-11-22 (no H3 numerics moved; P-Image-OSS rename and the pruned-checkpoint PRs re-read, [`../sweeps/2026-11-22.md`](../sweeps/2026-11-22.md)); 2026-11-17 (MiniMax-H3-Image path read stage by stage, [`../sweeps/2026-11-17_h3_image.md`](../sweeps/2026-11-17_h3_image.md)); 2026-11-15 (page created; state as of [`../sweeps/2026-11-15.md`](../sweeps/2026-11-15.md))

**Rank 3.** Its modular pipelines are the clearest statement of each model's tensor namespace and sampler, and the
release's Hugging Face layout follows it. Where it disagrees with sglang or vllm-omni, they win.

## Where its H3 code lives (`coderef/diffusers/src/diffusers/`)

| area | path |
|---|---|
| H3 video | `modular_pipelines/minimax_h3/` |
| MiniMax-H3-Image | `modular_pipelines/minimax_h3_image/`, `models/transformers/transformer_minimax_h3_image.py`, `models/autoencoders/autoencoder_kl_minimax_h3_image.py` |
| P-Image-OSS (was P-H3-Image) | `modular_pipelines/p_image_oss/` (deprecated aliases remain under `p_h3_image/`) |
| Pika H3 Flex | `modular_pipelines/pika_h3_flex/` |
| scheduler | `schedulers/scheduling_minimax_h3.py` |
| converter | `scripts/convert_minimax_h3_to_diffusers.py` (repo root) |

## Deep pages in this wiki

- [`../../core/h3_audio_architecture.md`](../../core/h3_audio_architecture.md): `MiniMaxH3Scheduler` (`12.0`/`3.0` shift), `AutoencoderKLMiniMaxH3Audio`, and `MiniMaxMusic3Vocoder` comparison.
- `P-H3-Image` was retired from this repo on 2026-12-06 (its 32-head still-image VAE stayed as `IMAGE_GRAPH_VAE` until 2026-12-12, when the owner moved the image graphs to the release's fp32 VAE).
- [`../../image/h3_image.md`](../../image/h3_image.md): MiniMax-H3-Image.
- `../../references.md`, "Pika H3 Flex".

## State as of 2026-12-19

- **Since 2026-12-15:**
  - **No H3, H3-Image, Pika, or encoder default moved** (`modular_pipelines/minimax_h3/`, `modular_pipelines/minimax_h3_image/`, `encoders.py`, `scheduling_minimax_h3.py` unchanged).
  - **Single-file loading keeps `_keep_in_fp32_modules` in fp32 for `bf16` too and preserves RoPE buffers** (`425127b36`, #15647, `Checked by hand`): `coderef/diffusers/src/diffusers/loaders/single_file_model.py::FromOriginalModelMixin.from_single_file` now enables `keep_in_fp32_modules` whenever `hf_quantizer is None` (previously `bf16` was skipped because only `torch.float16` triggered it) and casts `model.state_dict(keep_vars=True)` tensors selectively instead of calling `model.to(torch_dtype)`, keeping non-persistent RoPE buffers in fp32.
    - *Re-verified on `coderef/diffusers/src/diffusers/models/autoencoders/autoencoder_kl_minimax_h3_image.py::AutoencoderKLMiniMaxH3Image`:* `_keep_in_fp32_modules` lists `"norm_out"` (which matches `decoder.norm_out` via dotted split) but still omits `"proj_in"` despite `MiniMaxH3ImageViTDecoder2d.forward:467` stating `proj_in` is pinned to float32.
  - **Combined TP + CP `ParallelConfig`** (`e871e10f6`, #14725, `Checked by hand`): `coderef/diffusers/src/diffusers/models/modeling_utils.py` allows tensor parallelism and context parallelism simultaneously, with tests added in `coderef/diffusers/tests/models/transformers/test_models_transformer_minimax_h3.py::TestMiniMaxH3TransformerContextAndTensorParallel` and `coderef/diffusers/tests/models/transformers/test_models_transformer_minimax_h3_image.py::TestMiniMaxH3ImageTransformerContextAndTensorParallel`.
  - **Ideogram 4.6 ComfyUI single-file support** (`8c080c561`, #15607, `Checked by hand`): `coderef/diffusers/src/diffusers/loaders/single_file_utils.py::convert_ideogram4_6_transformer_checkpoint_to_diffusers` adds `ideogram-4.6` ComfyUI checkpoint mapping (`ref_latent_proj.weight`).
- **Since 2026-12-02** ([`../sweeps/2026-12-15.md`](../sweeps/2026-12-15.md), "diffusers"): the Comfy Kitchen int8 attention backend merged
  (`ebda33e68`, #15448), per-block hints deferred; the encoder call gained `logits_to_keep=1` with the tap
  unchanged (`7978fbb86`); H3-Image tiled decode gained a batch size whose default keeps the output
  (`94af227f2`). AnyFlow 2.0 for H3 t2va and ref2va is open (#15512).
- **References.** Stills are scaled to a 2048 short edge, "2048 for the released checkpoint"
  (`modular_pipelines/minimax_h3/before_encoder.py`); see [`../topics/reference_sizing.md`](../topics/reference_sizing.md).
- **MiniMax-H3-Image** (`875373ac7`, #15230).
  - Modular only, with no CFG, and an empty prompt is refused.
  - Uses the velocity Euler form ([`../topics/h3_image_sampling_step.md`](../topics/h3_image_sampling_step.md)).
  - The reference noise draws are in an order of their own, listed on the same page.
- **Prompt enhancement.** Custom Hub blocks run `MiniMaxAI/MiniMax-H3-Image-PE` and return `prompt` and
  `aspect_ratio`. Their code is on the Hub and was not read.
- **Encoder.** `hidden_states[50]` of a full stack ([`../topics/qwen3vl_encoder.md`](../topics/qwen3vl_encoder.md)).
- **Tensor parallelism** for the H3 transformer (`7e46c94ca`): multi-GPU only.
- **Unchanged through 2026-11-22.** The only H3-path commit since is `d9586a3dc` (#14900), which lets cache hooks
  see the timestep and changes nothing with no hook on.
- **Renaming.** P-H3-Image is P-Image-OSS (`2e09bbcf1`, #15362): the code lives in `modular_pipelines/p_image_oss/`,
  with deprecated aliases under `p_h3_image/`. The Hub redirects `PrunaAI/P-H3-Image`.
- **Comfy files.** `fdb167da1` (#15209) loads Comfy int8 ConvRot checkpoints through comfy-kitchen, the unpruned H3
  file included. The single-file converter still refuses `adaln_t_table`, so the owner's pruned files do not load,
  and the pruned-checkpoint PR (#15299) closed unmerged on 2026-11-25.

## MiniMax-H3-Image as of 2026-11-17

Read stage by stage at the tip on 2026-11-17. Every implementation is compared on
[`../topics/h3_image_pipeline.md`](../topics/h3_image_pipeline.md). "By hand" marks a line checked against the file
this session. Paths are under `modular_pipelines/minimax_h3_image/` unless given in full.

- **It agrees with sglang and vllm-omni on every stage read except the order of the random draws.** It draws every
  posterior, then the target, then every anchor; the ranked two draw target, anchors, posteriors. LightX2V copies
  diffusers' order.
- **Text to image** (by hand, `encoders.py`):
  - the prompt's tokens only, verbatim and not stripped, cut at `max_sequence_length`, with no padding;
  - every row tagged text;
  - an empty prompt refused, though a blank one passes.
- **Edit references** (by hand for the encode, `encoders.py`):
  - **The Qwen copy** is bounded in `coderef/diffusers/src/diffusers/modular_pipelines/minimax_h3_image/before_encoder.py::bound_short_edge`, Lanczos through `VaeImageProcessor`.
  - **The VAE copy** keeps its pixels inside its bounds. It is cropped top left to the 16 px cell, the posterior is
    sampled from the request's generator and rounded to fp16, and then it is cut to an even grid.
  - **The VAE encoder is pinned to fp32** (`_keep_in_fp32_modules` in
    `models/autoencoders/autoencoder_kl_minimax_h3_image.py`).
  - **The mix at the reference level** uses a float32 tensor so that `1 - t` is taken in float32.
- **Canvas** (by hand, `before_denoise.py`): the request (default 2048x2048), raised to `min_generation_area`. The
  edit size comes from the request, never a picture.
- **Decode** (by hand, `decoders.py`): the decode is cut to 8 bits by truncation, "the released pipeline quantizes
  its images to 8 bits by truncation", then resized back with PIL Lanczos when the canvas was raised.
  - Tiles blend against their neighbours' raw decodes (agent; the 2026-11-14 VAE inspection read the same).
- **Step:** velocity, from the converter's `euler_update_form: "velocity"`. The class default is `blend`, so a
  scheduler config without that key would step differently (agent).
- **Agent's inference, not run:** under a bf16 load `decoder.proj_in` is not kept in fp32, despite a comment saying
  `proj_in` is pinned. The loader matches whole dotted name parts.

## Open upstream work

On [`../horizon.md`](../horizon.md): AnyFlow 2.0 (#15512). Added 2026-12-19 (`title-only`): CodecOPSD for MiniMax-H3 and
MiniMax-H3-Image (#15673); Comfy Kitchen kernels in Diffusers (#15616); Comfy quantization follow-ups
(`_quantization_metadata` header, group offload fix, #15527); MiniMax-H3 4-bit `device_map="auto"` multi-GPU issue
(#15630). Merged since 2026-12-02: the Comfy Kitchen int8 attention backend (#15448, `ebda33e68`), #15395, #15392
(`94af227f2`), and #14725 (`e871e10f6`). Closed or merged since 2026-11-22: #15299 (pruned checkpoints, closed
unmerged), #15209 and #15362 (merged). Open, no horizon row: key-padding masks (#14868).

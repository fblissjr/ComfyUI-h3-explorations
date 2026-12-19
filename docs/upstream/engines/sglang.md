# sglang: the vendor's serving path (rank 1)

last updated: 2026-12-19 (no base/Pika/Image default moved; NPU-only polyphase AudioVAE decode and vision attention autotuner merged; `row_logsumexp_topk` NaN fix, block INT8 fp32-bias fusion, and NVML no-context free-VRAM query merged; Qwen3-VL video GPU preprocessing/chunking bounds landed in `srt`; RES multistep, fused Snake/SnakeBeta, SM120 ClusterVSA, and `convrot_fp8` open, [`../sweeps/2026-12-19.md`](../sweeps/2026-12-19.md)); 2026-12-15 (no default moved; the encoder's vision tower moved onto srt, one commit changing image-reference outputs on one GPU family; light decoders merged; `pin_reference_audio` and picture references on first-last-frame weights open, [`../sweeps/2026-12-15.md`](../sweeps/2026-12-15.md)); 2026-12-02 (no default moved; pi-H3 merged; mid-video keyframes and the srt encoder open, [`../sweeps/2026-12-02.md`](../sweeps/2026-12-02.md)); 2026-11-22 (state moved to [`../sweeps/2026-11-22.md`](../sweeps/2026-11-22.md): Pika follows its release on references, keyframes and audio length); 2026-11-17 (MiniMax-H3-Image path read stage by stage, [`../sweeps/2026-11-17_h3_image.md`](../sweeps/2026-11-17_h3_image.md)); 2026-11-15 (page created; state as of [`../sweeps/2026-11-15.md`](../sweeps/2026-11-15.md))

**Rank 1** ([`../README.md`](../README.md), "When upstreams disagree"). sglang is the closest thing to ground truth for
what MiniMax intends at each stage. A sglang default can still move for reasons other than fidelity: the
2026-11-05 reference-sizing change was a speed PR ([`../topics/reference_sizing.md`](../topics/reference_sizing.md)).
Read the PR's motive before treating a moved default as the vendor's word.

## Where its H3 code lives (`coderef/sglang/python/sglang/multimodal_gen/`)

| area | path |
|---|---|
| stages (references, keyframes, packing, noise, denoise loops, canvas, presentation) | `runtime/pipelines_core/stages/model_specific_stages/minimax_h3/` and its `stages/` |
| constants and defaults | `.../minimax_h3/constants.py`, `configs/sample/minimax_h3.py`, `configs/sample/minimax_h3_image.py`, `.../minimax_h3/task_profiles.py` |
| pipelines (video, Pika, FastH3, image) | `runtime/pipelines/minimax_h3_pipeline.py`, `configs/pipeline_configs/minimax_h3*.py` |
| DiT, VAEs, encoder | `runtime/models/dits/minimax_h3*.py`, `runtime/models/vaes/minimax_h3_*`, `runtime/models/encoders/minimax_h3_qwen3vl.py` |
| Sol attention | `runtime/layers/attention/backends/sol_attn.py` |
| ComfyUI checkpoint loading, ComfyUI app | `runtime/loader/comfyui_checkpoints/`, `apps/ComfyUI_SGLDiffusion/` |
| docs | `docs/cookbook/diffusion/MiniMax/MiniMax-H3.mdx` (repo root) |

## Deep pages in this wiki

- [`../../core/h3_audio_architecture.md`](../../core/h3_audio_architecture.md): `H3-AudioVAE`, dual-shift scheduler, MM-RoPE stereo, `audio_cond_noise_aug`, and `VDN-H3`.
- [`../../research/sglang_h3_pipeline.md`](../../research/sglang_h3_pipeline.md): what it does, stage by stage.
- [`../../research/sglang_comparison.md`](../../research/sglang_comparison.md): what it does that we do not. Reads one
  to eleven, plus the owner's 2026-09-11 adopt-upstream decision.
- [`../../attention/sol_upstream.md`](../../attention/sol_upstream.md): Sol.
- [`../../image/h3_image.md`](../../image/h3_image.md): MiniMax-H3-Image, "What the vendor's servers do".

## State as of 2026-12-19

- **Since 2026-12-15:**
  - **No base H3, Pika, or H3-Image default moved** (`Checked by hand` on `coderef/sglang/python/sglang/multimodal_gen/configs/sample/minimax_h3.py`, `coderef/sglang/python/sglang/multimodal_gen/configs/pipeline_configs/minimax_h3.py`, `coderef/sglang/python/sglang/multimodal_gen/configs/pipeline_configs/minimax_h3_image.py`, and `coderef/sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/constants.py`).
  - **Audio VAE decode optimization (NPU-only)** (`baffaeffdf`, #58724, `Checked by hand`): `coderef/sglang/python/sglang/multimodal_gen/runtime/models/vaes/minimax_h3_audio_vae/bigvgan.py::CustomConvTranspose1d` and `coderef/sglang/python/sglang/multimodal_gen/runtime/models/vaes/alias_free.py::UpSample1d` rewrite `ConvTranspose1d` and `ratio=2, kernel_size=12` Kaiser `UpSample1d` into polyphase `Conv1d` on `npu` `fp32`; CUDA keeps `forward_native`.
  - **Vision & diffusion attention autotune** (`49ec63e7cd`, #57371, `Checked by hand`): `coderef/sglang/python/sglang/multimodal_gen/runtime/layers/attention/autotune.py::_choose` now shares `coderef/sglang/python/sglang/srt/layers/attention/measured_choice.py::choose_fastest` (multi-round timing + output agreement check) with the vision towers, and `coderef/sglang/python/sglang/srt/models/qwen3_vl.py::Qwen3VLMoeVisionModel` prepares `actual_seq_lengths_cpu` for `mm_attention_backend="auto"` alongside `"sdpa"`.
  - **Kernel & residency fixes** (`Checked by hand`): `coderef/sglang/python/sglang/srt/layers/logsumexp.py::row_logsumexp_topk` (`8e2335388c`, #57561) fixes Triton NaN hangs/propagation via bitmask NaN checks (`_isnan_fp32_bits`), `-0.0 -> +0.0` tie normalization, and a `k <= 2` scalar fast path; `coderef/sglang/python/sglang/srt/layers/quantization/int8_utils.py::apply_w8a8_block_int8_linear` (`e9b985f047`, #55880) fuses bias in `fp32` inside block INT8 matmul before casting to `bf16`/`fp16` and avoids `.data_ptr()` while compiling; `coderef/sglang/python/sglang/multimodal_gen/runtime/platforms/cuda.py::NvmlCudaPlatform.get_available_gpu_memory_without_context` (`5353895514`, #59237) queries NVML free GPU memory without creating a CUDA context; `7863207599` (#58560) and `d140bb7b79` (#59203) restore host tensors on failed `.to(device)` moves.
  - **Qwen3-VL video preprocessing & chunking in `srt`** (`Checked by hand`): `coderef/sglang/python/sglang/srt/multimodal/qwen_vl_media_processing.py::qwen3_vl_video_gpu_chunk_frames` (`bccb72ee16`, #57288) bounds video GPU resize/normalize to a `512 MiB` chunk budget with async host copies; `coderef/sglang/python/sglang/srt/models/qwen3_vl.py::Qwen3VLForConditionalGeneration` (`002735cb4d`, #57313) sets `video_frame_group_temporal_patches = 1` so long videos encode one temporal patch per frame group when the feature cache cannot hold the full video. `coderef/sglang/python/sglang/multimodal_gen/runtime/models/encoders/minimax_h3_qwen3vl.py` itself did not change.
- **Since 2026-12-02** ([`../sweeps/2026-12-15.md`](../sweeps/2026-12-15.md), "sglang"):
  - No default moved for base H3, Pika or H3-Image.
  - The Qwen3-VL vision tower runs on srt. Four commits claim bit-identity; `c1aa17786d` (#55584) changes
    image-reference outputs on one GPU family by its own body. Tap layer and precision are untouched.
  - An opt-in tiny decoder and step previews merged (`70a304dcfd`, `a3564f7209`).
  - Open and new: `pin_reference_audio` (#56362), its first frame-locked audio control; picture references on a
    first-last-frame checkpoint with a `canvas` reference resize for that model (#57138); the single-file QKV
    reorder (#56467); continuation drafts (#55805, #55806).
- **Base H3 sampling.** Shifts 12/3 and the visual condition level `MINIMAX_H3_IMGVID_COND_TIMESTEP` are unchanged
  since the 2026-11-04 reads, as are Euler with one positive forward and the video VAE's fp32 encode and fp16 decode.
- **References.** Native H3 does not enlarge small stills (`max`, since `92a6910ef2`). **Pika enlarges them again**
  (`PikaH3FlexSamplingParams.reference_resize_mode = "diffusers"`, `44a391941a`, #51935, a fix to follow Pika's
  release, 2026-11-20); see [`../topics/reference_sizing.md`](../topics/reference_sizing.md). There is a per-image
  cache of reference and keyframe rows (`b7ccc7e2f9`).
- **Encoder.** Layer-50 pre-norm, bf16. The vision RoPE is rebuilt on the GPU for image releases only
  ([`../topics/qwen3vl_encoder.md`](../topics/qwen3vl_encoder.md)).
- **Pika.** TF32 matmul off, LoRA factors at bf16 unmerged, and separate seeded RNG streams. Since `44a391941a`
  it also center-crops keyframes at source resolution (`keyframe_fit="source_crop"`) and trims decoded audio to
  the video's duration (`trim_audio_to_video=True`), as Pika's release does
  ([`../topics/pika_parity.md`](../topics/pika_parity.md)). Base H3 keeps `keyframe_fit="stretch"`.
- **MiniMax-H3-Image.** One positive branch, with a float32 velocity Euler step
  ([`../topics/h3_image_sampling_step.md`](../topics/h3_image_sampling_step.md)).
- **LoRA.** Stacked dynamic adapters, each with its own rank, alpha and strength (`b966c2798e`). A full-width AdaLN
  LoRA folded into the pruned basis keeps the adapter's dtype (`8be74d4137`, #50611).
- **ComfyUI files.** The tip honours an explicit `checkpoint_qkv_layout: "native"`; open #52932 adds an offline
  converter. Open #50885 and draft #51500 handle the contiguous `[q|k|v]` layout of unquantized ComfyUI
  exports, which sglang otherwise reads as head-interleaved.
- **Comparisons.** The cookbook says `exact` and `lossless`, which differ only in in-op rounding, grow into different
  samples over a long schedule. Same-seed cross-engine A/Bs are read with that in mind.
- **Keyframes.** Open #54641 adds mid-video keyframes for fl2va and ref2va, on latent-start frames only
  (`17n + {0, 1, 5, 9, 13}` and the last frame). The pack's `MiniMaxH3GuideLatent` accepts any frame.
- **pi-H3** (`c3fb73c7f7`, #52223): 2- and 4-step adapters that replace the pruned AdaLN projections and output
  heads, with an optional decoder-free video head; t2va and fl2va only.
- **Encoder, open.** #53169 and #53493 move the language model onto srt's Qwen3 model, lossless but not exact by
  their authors; same-seed comparisons against sglang after they merge use a different encoder build.
- **LoRA memory.** Dynamic LoRA keeps no host copy of base weights (`0120567409`, #48890).
- **Not in sglang.** No edit, continuation or window path for video (the ninth to eleventh reads), and no H3 prompt
  rewriting.

## MiniMax-H3-Image as of 2026-11-17

Read stage by stage, at the tip on 2026-11-17. Every implementation is compared on
[`../topics/h3_image_pipeline.md`](../topics/h3_image_pipeline.md). "By hand" marks a line checked against the file
this session. The rest is the agent's reading. Paths are under `.../minimax_h3/` (the stages folder above) unless
given in full.

- **Precisions are enforced, not defaults** (by hand). `coderef/sglang/python/sglang/multimodal_gen/configs/pipeline_configs/minimax_h3_image.py::validate_server_args`
  refuses anything but a bf16 DiT, a bf16 text encoder, an fp32 VAE encode and a bf16 VAE decode, with no flow
  shift and no scheduler override.
- **Text to image** (by hand): the prompt's tokens and nothing else (`coderef/sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/text_encoding.py::_compute_image_conditioning`,
  `coderef/sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/presentation.py::minimax_h3_image_presentation`).
  - The prompt is used verbatim, and each segment is cut at 4096 tokens.
  - The ids are padded with id 0 to a multiple of 8, and the padded rows are dropped before the DiT (`hidden[:text_len]`).
  - An empty or blank prompt is refused (`request_validation.py`).
- **Canvas** (by hand). `min_generation_area` (in `minimax_h3_image.py`, `2048 * 2048`) is a floor: a smaller request
  is generated larger at its aspect ratio (`coderef/sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/image_canvas.py::minimax_h3_image_generation_canvas`, nearest 32, ties
  to even). Then it is decoded, cut to 8-bit by truncation and resized back to the request with PIL Lanczos
  (`minimax_h3_resize_image_output`).
  - The pipeline has no default size; its OpenAI protocol defaults to `1024x1024`.
  - The output size never comes from a reference.
- **Edit references:** unchanged since the 2026-11-13 read ([`../../image/h3_image.md`](../../image/h3_image.md),
  "Edit references, point by point"), re-read by hand.
  - **Bounds:** `edit_reference_qwen_*_short_edge` and `edit_reference_vae_*_short_edge`.
  - **Encode:** an in-bounds picture keeps its pixels, and its encode runs on fp32 weights
    (`keyframe_encoding.py`). The posterior is drawn from the request's generator over the latent before its even
    crop, with `use_fp16_latent=True`.
  - **Anchor level:** reference rows are pinned at `MINIMAX_H3_IMGVID_COND_TIMESTEP` (`pin_imgvid_cond=True` in
    `denoise_loop.py`).
- **Noise** (by hand): one generator per request, drawn in this order: target, anchors, posteriors (`image_noise.py`,
  header). It sits on the platform device unless `generator_device` is set.
- **Decode** (agent): the release's 2D ViT decoder, bf16 weights under bf16 autocast, tiled.
- **Not covered by the 2026-11-15 notes above:**
  - a Qwen conditioning cache keyed on the prompt, the raw pictures and the bounds (agent);
  - no reference cap in the edit profile (agent; vllm-omni and LightX2V cap at 16).

## Open upstream work

On [`../horizon.md`](../horizon.md): the Q4 roadmap with RTX 4090 defaults (#43313) and a measured RTX 4090 run
against ComfyUI (#51192); the host pin-budget OOM on a 24 GB card (#51188 / #52058); ComfyUI export layouts
(#50885, #51500, and the QKV converter #52932); validation fixes (#44808, #44807); Open-H3-Regenerate-2K (#47668,
tracked only); mid-video keyframes (#54641); the encoder on srt (#53169, #53493); `pin_reference_audio` (#56362);
picture references on first-last-frame weights (#57138); the single-file QKV reorder (#56467, #53278); continuation
drafts (#55805, #55806). Added 2026-12-19 (`title-only`): RES multistep sampling for `minimax_h3` (#59447); bit-exact
fused Snake/SnakeBeta Triton kernel (#59441); MiniMax-H3 LightVAE decoder (#55084); SM120 VSA-H3 via ClusterVSA
(#57430); SM120 cuDNN SDPA preference on RTX PRO 5000 Blackwell (#58610); `--quantization convrot_fp8` (#56869);
Adaptive RDT dynamic caching (#55353); ComfyUI linked model names (#54870); AMX packed varlen CPU attention
(#59293); MiniMax-M3 SwiGLU int64 row-offset overflow fixes (#58181, #58202, #59435). #37998 is superseded in
function by merged commits.

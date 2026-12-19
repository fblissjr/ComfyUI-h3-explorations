# vllm-omni: the second H3 serving engine (rank 2)

last updated: 2026-12-19 (per-request Ref2VA image resize modes and default SM90 Video VAE encoder fusion merged; Open-H3 Regenerate-2K-IC, TaoMate-R1, standalone S0 Qwen3-VL stage, mmap disk-streamed text encoder, and row-count invariant dynamic LoRA GEMMs merged; audio-VAE without TorchScript, VAE GC cycle fix, unpruned Ref2VA + Qwen3-VL INT8 ConvRot, and continuation chain edits open, [`../sweeps/2026-12-19.md`](../sweeps/2026-12-19.md)); 2026-12-15 (no default moved; an audio-length off-by-one fixed; startup LoRA fusion merged; #9777 re-scoped to a regenerate stage; adaptive latent super-resolution open, [`../sweeps/2026-12-15.md`](../sweeps/2026-12-15.md)); 2026-12-02 (reference isolation, DPM++ 2M and latent-tail continuation merged; every weight set serves guides and control, [`../sweeps/2026-12-02.md`](../sweeps/2026-12-02.md)); 2026-11-22 (state moved to [`../sweeps/2026-11-22.md`](../sweeps/2026-11-22.md): `keep_steps` and Heun merged, SM89 VAE fused ops, a ComfyUI control node); 2026-11-17 (MiniMax-H3-Image path read stage by stage, [`../sweeps/2026-11-17_h3_image.md`](../sweeps/2026-11-17_h3_image.md)); 2026-11-15 (page created; state as of [`../sweeps/2026-11-15.md`](../sweeps/2026-11-15.md))

**Rank 2.** It is the most active H3 engine and covers the most ground that sglang does not: distill contracts
(FastH3, Regenerate), long-clip machinery (timeline guides, continuation, windows), masks and edits, a ComfyUI app,
and agent skills for H3 prompting and character replacement.

## Where its H3 code lives (`coderef/vllm-omni/`)

| area | path |
|---|---|
| DiT pipeline, sampling, denoise loop, continuation, timeline guides, latent masks, Regenerate, H3-Image | `vllm_omni/diffusion/models/minimax_h3/` |
| request preprocessing, conditioning, encoder processing, reference video | `vllm_omni/model_executor/models/minimax_h3/` |
| encoder | `vllm_omni/diffusion/models/minimax_h3/encoder.py` |
| recipes | `recipes/MiniMaxAI/`, `recipes/models/MiniMaxAI/` |
| ComfyUI app | `apps/ComfyUI-vLLM-Omni/` |
| agent skills | `.agents/skills/vllm-omni-h3-character-replacement/`, `.agents/skills/h3-prompt-writing/` |
| attention schedules | `vllm_omni/diffusion/attention/schedule.py`, `docs/user_guide/diffusion/attention_backends/schedules.md` |

## Deep pages in this wiki

- `../../references.md`: "What moved by" sections through 2026-11-04, "FastH3 Omni", "Long clips upstream".
- [`../../image/h3_image.md`](../../image/h3_image.md) and
  [`../../research/image/2026-11-14_h3_image_vae_inspection.md`](../../research/image/2026-11-14_h3_image_vae_inspection.md):
  its H3-Image path.

## State as of 2026-12-19

- **Since 2026-12-15:**
  - **Ref2VA image resize modes per request** (`a45ad6af9`, #12405, `Checked by hand`): `coderef/vllm-omni/vllm_omni/model_executor/models/minimax_h3/preprocessing.py::resolve_minimax_h3_reference_image_shape` adds `reference_resize_mode` (`None` preserves native size rounded to 32; `"max"` caps short edge at `MINIMAX_H3_REFERENCE_IMAGE_SHORT_EDGE = 2048`; `"diffusers"` scales short edge to `2048`, upscaling smaller images).
  - **SM90 Video VAE encoder fusion enabled by default** (`b4a42f6fe`, #10932, `Checked by hand`): `coderef/vllm-omni/vllm_omni/diffusion/models/minimax_h3/vae.py::MiniMaxH3VideoVAE` installs `coderef/vllm-omni/vllm_omni/diffusion/models/minimax_h3/ops/vae/encoder.py::install_h3_vae_encoder_fusion` (default `VLLM_OMNI_H3_VAE_ENCODER_FUSION=1`), fusing GroupNorm + SiLU + causal/reflect padding into a bit-exact Triton kernel on SM90 after CPU probe verification.
  - **Open-H3 Regenerate-2K-IC merged** (`b84d382bc`, #9777, `Checked by hand`): `coderef/vllm-omni/vllm_omni/diffusion/models/regenerate_ic/pipeline.py::RegenerateH3Pipeline` and `coderef/vllm-omni/vllm_omni/diffusion/models/regenerate_ic/adapter.py::MiniMaxH3RegenerateICAdapter` serve 3/4/8-step HyperFlow v1.0 (`hyperflow_gate = 0.25`, `hyperflow_endpoint`, rank-384 IC LoRA, rank-64 LMS Sharp, `0.999 * ref + 0.001 * eps` anchor) for up-to-4K refinement while preserving source audio in windowed MP4 mode.
  - **TaoMate-R1 realtime streaming Ref2VA merged** (`9697ddd0b`, #11840, `Checked by hand`): `coderef/vllm-omni/vllm_omni/diffusion/models/taomate_r1/pipeline.py` runs chunked causal Ref2VA (`39f` cold bank -> `34f` warm / `17f` tail, 3 Euler steps at `(0, 16, 33, 49)`, unbroken global RoPE, sink + 2-chunk AR-Diffusion KV history, optional `taomate_r1_condition_kv_cache`).
  - **Encoder lifecycle & offload** (`Checked by hand`): `c4f4058c0` (#10674) adds `coderef/vllm-omni/vllm_omni/model_executor/models/minimax_h3/encoder.py::MiniMaxH3StandaloneEncoder` (`MINIMAX_H3_S0_ONLY_PIPELINE`, text-only validated); `30dfba221` (#10937) adds one-shot checkpoint-mmap disk streaming for `MiniMaxH3Qwen3VLEncoder` (`coderef/vllm-omni/vllm_omni/diffusion/models/minimax_h3/encoder.py::MiniMaxH3Qwen3VLEncoder.map_checkpoint_weight_name`); `49b453de9` (#12407) adds adaptive DiT weight caching for file-backed offload.
  - **Fixes & kernel/runtime hardening** (`Checked by hand`): `81a909782` (#12322) makes dynamic LoRA GEMMs row-count invariant via `VLLM_BATCH_INVARIANT` in `coderef/vllm-omni/vllm_omni/lora/layers/base_linear.py::OmniBaseLinearLayerWithLoRA` (preventing cuBLAS tile-selection drift when cached condition rows change batch `M`); `b839226cd` (#12513) adds memory-budgeted VAE tile batch planning (`coderef/vllm-omni/vllm_omni/diffusion/vae_tile_admission.py::VaeTileBudget`); `051250786` (#12512) scopes VAE feature cache indices per forward call; `9ac9630d7` (#12526) stabilizes ROCm FP16/BF16 `AdaLayerNorm` on large-offset rows; `4eaa7d244` (#10933) keeps broadcast reference videos on-device on non-zero DiT ranks (`vae.py`, `encoder_processing.py`); `790995042` (#11945) adds NPU reference sparsity with Ulysses overlap (`reference_kv_cache.py`), `e41c77be7` (#12056) adds NPU VDN-H3 attention, `7ca5f8cc8` (#12352) skips QKV packing for Ulysses, `3890106f4` (#12596) frees cached GPU memory before growing Ulysses overlap workspaces, `9b5bff849` (#12520) closes stdin on remaining ffmpeg/ffprobe subprocesses, and `328ca0230` (#11084) integrates Invoker-Render.
  - **MiniMax-H3-Image** unchanged since 2026-12-15.
- **Since 2026-12-02** ([`../sweeps/2026-12-15.md`](../sweeps/2026-12-15.md), "vllm-omni"):
  - No base default moved; sampling, continuation and reference isolation are unchanged.
  - The canvas and the encoder counted audio tokens differently at frame counts that leave remainder two on
    division by three (#12064 issue / #12065 PR, still open as of 2026-12-19). `h3_rules.py::on_both_clocks` lengths are never such counts.
  - LoRA is fused wide at startup, before quantization (`2511ab872`, #11494); merged and runtime LoRA diverge
    under online quantization by its own table.
  - Step-phased attention layouts (`d4d7f6efc`, #8644): dense until a step, then block-sparse; off by default.
  - Open and new: adaptive latent super-resolution for ref2va (#12353). #9777 is now an in-context regenerate
    stage, and Pika parity has no PR.
- **Base H3 defaults** are unchanged since 2026-11-04 (shifts, condition level, Qwen tap). The 50-step fallback is
  the named constant `coderef/vllm-omni/vllm_omni/diffusion/models/minimax_h3/time_request.py::MINIMAX_H3_DEFAULT_NUM_INFERENCE_STEPS`.
- **Reference release** (`bbe6e7c85`, #9762). `keep_steps` conditions on a ref2va video reference for the first
  k steps, then moves to an image-only layout with the prompt re-encoded without the video and positions rebuilt.
  `MiniMaxH3ReleaseReferences` keeps positions and the text context instead. Off by default; refuses audio
  references and Pika ([`../sweeps/2026-11-22.md`](../sweeps/2026-11-22.md), item 6).
- **Reference isolation** (`e56a099fd`, #9689): opt-in `kv_isolate`; reference queries read only visual-reference
  K/V in every block and step. Not lossless, by its author. The nearest pack mechanism is the key-subset LSE merge
  in `steering/lse_surgery.py`; `MiniMaxH3QueryRouter`'s reference inputs are disarmed.
- **References.** A still keeps its own size rounded to 32 and is never enlarged
  (`coderef/vllm-omni/vllm_omni/model_executor/models/minimax_h3/preprocessing.py::resolve_minimax_h3_reference_image_shape`). See
  [`../topics/reference_sizing.md`](../topics/reference_sizing.md).
- **Long clips (ComfyUI app).**
  - Defaults are `continuation_window_frames=311`, step 17, with overlap 39 (`apps/ComfyUI-vLLM-Omni/comfyui_vllm_omni/nodes.py`).
  - 311 is off our `h3_rules.on_both_clocks`, so this is where their chain rule differs from ours.
- **Latent-tail continuation** (`dda822f4a`, #11167): T2VA and FL2VA behind `long_video_mode=continuation`. The
  tail's video and audio latents enter as clean timeline-guide rows; windows sit on one global AV clock and the
  whole latent is decoded once. The pack freezes the tail in the target's head rows and decodes per window.
- **Every weight set** (Turbo, native distilled, Pika Flex Turbo, PDD, FastH3 Omni) serves control, continuation,
  latent edits and timeline guides (`d27046415`, #11078; `9b753874d`, #10958).
- **Character replacement** (`b8f128171`, #9194).
  - The method is reference conditioning only, with no pixel lock, using the Character Swap LoRA and six-section
    `<Subject N>` prompts.
  - The skill claims, without measurements, that segments of about five seconds hold identity better and that a
    segment can be generated backward.
  - Read it against [`../../masked_v2v.md`](../../masked_v2v.md).
- **Attention schedules by step or by sigma window** (`62876f40a`, `e25c9682a`): Sol's dense-or-sparse choice,
  keyed on noise level.
- **Samplers.** The sampler owns the loop, and `euler`, `res_multistep` or `heun` can be chosen per request
  (`7465c0f52`; Heun `6492091b4`, #10400). Heun runs on each stream's own grid, which core's `heun` does not
  (item 7 of the 2026-11-22 sweep). DPM++ 2M per stream merged (`dc945ca8f`, #10405).
- **Video VAE on SM89.** The decoder runs fused ops by default on SM89, held to bitwise equality with their eager
  path (`f8e650153`, #10516).
- **ComfyUI app.** A control node, `VLLMOmniMiniMaxH3Control`, for canny, depth, HED, MLSD, pose and inpaint
  control, prepared on the client (`0a883471e`, #7492).
- **Encoder.** `text_encoder_cudnn_sdp` ([`../topics/qwen3vl_encoder.md`](../topics/qwen3vl_encoder.md)).
- **Fixes:** the shifted first sigma is clamped to 1.0 (`d3414a3b0`; does not arise at shifts 12/3); Regenerate's
  missing control fields (`61aef20b7`).

## MiniMax-H3-Image as of 2026-11-17

Read stage by stage, at the tip on 2026-11-17. Every implementation is compared on
[`../topics/h3_image_pipeline.md`](../topics/h3_image_pipeline.md). "By hand" marks a line checked against the file
this session. Paths are under `vllm_omni/diffusion/models/minimax_h3/`; the pipeline is
`pipeline_minimax_h3_image.py`.

- **It agrees with sglang on every stage read except the defaults at the request edge.**
- **Text to image** (by hand, `minimax_h3_image_presentation`):
  - the prompt's tokens only, verbatim;
  - each segment cut at `_TEXT_SEGMENT_MAX_TOKENS`;
  - the ids padded to a multiple of 8, with the padding dropped before the DiT;
  - an empty or blank prompt refused.
  - cuDNN SDPA is on during the encode by default (`coderef/vllm-omni/vllm_omni/diffusion/models/minimax_h3/encoder.py::cudnn_sdp`,
    [`../topics/qwen3vl_encoder.md`](../topics/qwen3vl_encoder.md)).
- **Canvas** (by hand):
  - The default request is `MINIMAX_H3_IMAGE_DEFAULT_SIZE` square.
  - `MINIMAX_H3_IMAGE_DEFAULT_MIN_GENERATION_AREA` is a floor (`minimax_h3_image_generation_canvas`). A request may
    set its own floor within `MINIMAX_H3_IMAGE_MIN_GENERATION_AREA_RANGE`.
  - The decode is quantized to 8-bit by truncation and resized back with Lanczos.
  - The output size never comes from a reference.
- **Edit references** (by hand):
  - **Bounds:** `MINIMAX_H3_IMAGE_QWEN_SHORT_EDGE` and `MINIMAX_H3_IMAGE_VAE_SHORT_EDGE`; a short edge already
    inside keeps the original pixels (`minimax_h3_image_reference_size` returns `None`).
  - **Limits:** at most `MINIMAX_H3_IMAGE_MAX_REFERENCES` pictures, each refused past
    `MINIMAX_H3_IMAGE_MAX_REFERENCE_ASPECT`.
  - **Encode:** the VAE is loaded and kept in fp32 for the encode (`coderef/vllm-omni/vllm_omni/diffusion/models/minimax_h3/image_vae.py::from_pretrained`). The picture is
    cropped to the 16 px cell and encoded tiled. The posterior is drawn from the request's generator over the full
    grid, then rounded to fp16 (`encode_image_latent`), and the latent is cut to an even grid
    (`minimax_h3_image_reference_grid`).
- **Noise** (by hand): the same order as sglang (target, anchors, posteriors; the comment at the top of `forward`),
  on the platform device unless `generator_device=cpu`.
- **Step** (by hand): velocity, float32, on the target rows only (`_euler_target_step`), on the release's
  `pdd_config.json` grid after the fp32 `1 - sigma` round trip.
- **Decode** (by hand for the cast): `prepare_decoder_weights` casts the decoder to bf16 at first decode and keeps
  its 2D RoPE bases in fp32. It decodes tiled.
- **Recipes** (agent): the H200 recipe's correctness guard and edit advice are on
  [`../../image/h3_image.md`](../../image/h3_image.md). The XPU recipe adds that an edit prompt should name
  `<Picture N>` and say what is kept and what changes, and that "a one-line instruction gives visibly worse edits".
  This pack's edit system prompts already ask for that form
  ([`../../system_prompts/h3_image/README.md`](../../system_prompts/h3_image/README.md)).
- **Not present:** an H3-Image node in `apps/ComfyUI-vLLM-Omni` (agent).

## Open upstream work

On [`../horizon.md`](../horizon.md): adaptive latent super-resolution (#12353), the Sol backend (#10513, approved),
ComfyUI single-file and int8 ConvRot checkpoints (#9721, #6894), RACE step skipping (#11138), a TAEH3 tiny
decoder (#10474), an H3-Image prompt-embedding cache (#10369), kernel-choice bimodality (#6673), VAE tile
batching bits (#10256), non-24 fps (#9398), the P-H3-Image request (#9863), and the parity RFC (#7380).
Merged in 2026-12-15..2026-12-19: Open-H3 Regenerate-2K-IC (#9777, `b84d382bc`). Added 2026-12-19 (`title-only`):
load audio VAE without TorchScript (#12612); break MiniMax-H3 VAE graph cycle & pause GC during CUDA graph capture
(#12592, #12603); load unpruned Ref2VA and Qwen3-VL Comfy INT8 ConvRot weights (#12394); continuation clip
regeneration / persistence / overlap pinning (#12546, #12562, #12557, #12556); overlap ref-video audio encode with
frame decode (#12558); WinVAE sliding-window decoder (#11896); SM90 QuACK gated BF16 `fc1` GEMM (#11903); fast
video VAE encoder path (#11704); per-request AdaLN & host Euler sigma optimizations (#11154, #11153); `video_patch_proj`
replication & FP32 `final_layer` chunking (#12544); H3-Image fixes & Triton 441-tile fusion (#12379/#12380, #12039,
#11490, #11787, #11835, #12464/#12317, #12427, #12545); ConvRot MXFP8/MXFP4 (#9365); streaming batch text
pre-encoding (#12456); regenerate silence length (#12064/#12065) & latent-edit handoff (#12048/#12050); SenseNova-Realita V1.0 offline RefA2V pipeline (#12495).

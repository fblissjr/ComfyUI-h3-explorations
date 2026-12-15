# One render, stage by stage: code, owner, guard, reference

> **Current live implementation & rules (2026-10-27):** For the masked video-to-video lane's 7-stage pipeline, AST jump index, and stage contracts, see [`../masked_v2v/CODE_MAP_INDEX.md`](masked_v2v/CODE_MAP_INDEX.md), [`../masked_v2v/code_map_stages.md`](masked_v2v/code_map_stages.md), [`../masked_v2v/code_map_contracts.md`](masked_v2v/code_map_contracts.md), and [`../masked_v2v/chain_trace_and_remakes.md`](masked_v2v/chain_trace_and_remakes.md).

last updated: 2026-12-15 (`MiniMaxH3LoRABranch.first_step_mean_scale` in the step distillation row); 2026-12-12 (`IMAGE_GRAPH_VAE` is the release's fp32 VAE); 2026-12-01 (added `h3_rules.py` video/canvas/fps audit, `h3_audio_rules.py`, `bench/preflight_transform.py`, `bench/preflight_audio.py`, automatic `comfy_client.submit_prompt` / `bench_e2e_h3.py` non-blocking banners, and `MiniMaxH3DecodeAudio` vs `VAEDecodeAudio` decode gap); 2026-11-20 (added `h3_prompt_contract.py`, `MiniMaxH3PromptExpander`, and `MiniMaxH3AutoEditPrompt` in `prompt structure`); 2026-11-15 (updated encoder default to `ENCODER_BF16`, reference still default to `allow_upscale=False`, control-vector `edit_pass` + `fl2va_base` J-Lens, `EditGuider.mask` + `MiniMaxH3SpatialDirector`/`DirectorHUD`, `SoundCues`/`SpriteTrajectory`, `MiniMax-H3-Image` `16 -> 4 MP` `IMAGE_GRAPH_VAE` + `PreviewImage`, and `upstream/README.md`); 2026-11-12 (added the `MiniMax-H3-Image` stage table and corrected the `P-H3-Image` text-encoder row for the 32B default vs. 4B `te4b` probes); 2026-11-11 (updated control-vector rows for `MiniMaxH3Steer` / `MiniMaxH3ReleaseReferences` and added `MiniMaxH3EditGuider` + `MiniMaxH3Preflight(edited_conditioning=...)`); 2026-11-07 (added the single-frame `P-H3-Image` stage table and updated the step-distillation and sigma-schedule rows); 2026-11-06 (PDD retired completely: the step-distillation, sigma-schedule, and sampler rows updated); 2026-11-04 (three owner cells point at the current divergence list, the retired vendor-gaps doc's successor; the video-decode cell corrected on diffusers; the attention, reference-sizing and sampler compare-against cells brought to sglang origin/main); 2026-10-27 (added router callout to `docs/masked_v2v/CODE_MAP_INDEX.md` and updated `CLAUDE.md` to `AGENTS.md`); 2026-10-04 (the masked video to video rows); 2026-09-11 (one reference cell renamed after the kitchen clone move; otherwise the 2026-08-28 page)

The cross-index. For each stage of a render: **our code**, the **document that
owns** it, the **check that would go red** if it broke, and the
**implementation to compare against** when you need to know what it should do.

**Written by a person. Not generated** — the generator that builds
[`README.md`](README.md) never touches this file.

**"nothing" in the guard column is the useful entry.** It is not a to-do list;
[`../../AGENTS.md`](../AGENTS.md)'s rule is that a new check needs a drift instance the existing gates
provably could not have caught. It is there so nobody mistakes an unguarded
stage for a guarded one. The standing audit is
[`../checks.md`](ops/checks.md)'s uncontrolled-requirements table, which is the
authority; this column routes to it.

Compare-against names the implementation whose reading is most useful at that
stage, not the one that is right. [`references.md`](references.md) says what each
checkout is and is not evidence of; [`upstream/README.md`](upstream/README.md) tracks live upstream drift (`diffusers`, `sglang`, `vllm-omni`, `DiffSynth`).

---

## The model branch

| stage | our code | owner | guard | compare against |
|---|---|---|---|---|
| checkpoint load | core `UNETLoader` | [`../research/sglang_comparison.md`](research/sglang_comparison.md) "Every known divergence" | `check_model_files.py` — a graph naming a file its loader cannot open goes red | LightX2V, for what the same int8 path does there |
| sigma shift | core `MiniMaxH3SigmaShift` | [`../../workflows/h3_config.py`](../workflows/h3_config.py)'s `SAMPLING` note | `check_distill_settings.py` (shift and step count) | diffusers' named H3 scheduler |
| attention patch | core's `ModelAttentionBackend` on kitchen int8, the default since 2026-09-15; `attention.py`'s `MiniMaxH3SageAttention` on the sage arms | [`../SOLATTN.md`](attention/SOLATTN.md) | `check_attention_defaults.py` — by reachability, and values not presence | sglang (dense packed-varlen attention by default: FlashAttention when its package is installed and torch SDPA when not, cuDNN SDPA on Blackwell; `coderef/sglang/python/sglang/multimodal_gen/runtime/platforms/cuda.py::CudaPlatformBase`, `get_attn_backend_cls_str`); LightX2V for the kernel choice on this card. *Corrected 2026-11-04: this cell used to say "sglang (dense FA varlen)", which leaves out sglang's Blackwell default (`ba12a16a62`, #33655).* |
| sparse attention | the vendored Sol node | [`../SOLATTN.md`](attention/SOLATTN.md) | same | `comfy-kitchen-kijai` (read-only; `comfy-kitchen-sol` until 2026-09-08), for sources that ship in no wheel |
| channel balance (off by default) | `channel_balance.py`, `MiniMaxH3ChannelBalance` | [`../h3_block49_quant_error.md`](attention/h3_block49_quant_error.md) | `check_channel_balance.py` — the fold is exact, RoPE-safe, off by default, and selects 45/48/49 on the shipped weights | the sage fork's `spike_h3_k_channel_balance.py`, the same fold graded on sage's kernel; `grade_channel_balance.py` on Sol's |
| chain order | the generator's wiring, `workflows/build_workflows.py::build_api` (`SageChainAssert` left every generated graph on 2026-09-17 and was deleted in 0.174.0) | [`../custom_node_gaps.md`](core/custom_node_gaps.md) | `check_attention_defaults.py`, by reachability and the dense floor; Sol's own composition log at render time | — |
| step distillation | `MiniMaxH3LoRABranch` (`lora_branch.py`) with `pika_h3_flex_{fl2va,ref2va}_svd995_bf16.safetensors` + `ManualSigmas` (`PIKA_MANUAL_SIGMAS`) + `lcm` for 6-step Pika H3 Flex (`MiniMaxH3PDDLoRA` and the five PDD8 graphs were retired on 2026-11-06). `first_step_mean_scale` on the node (identity at its default; `lora_branch.py::_FirstStepMean`) scales, on the first step only, the token-mean part of what the LoRA's branch is fed on the target video rows; rendered on 2026-12-15, not judged | [`../research/2026-11-04_pika_h3_flex_weights_and_loras.md`](research/2026-11-04_pika_h3_flex_weights_and_loras.md); [`../h3_pdd.md`](archive/h3_pdd.md) | `check_distill_grid.py`, `check_lora_branch.py` | `coderef/Pika-H3-Flex` |
| post-refiner control vectors & reference release | `MiniMaxH3Steer` (`edit_pass`), `MiniMaxH3WordVector`, `MiniMaxH3LoadControlVector`, `MiniMaxH3ReleaseReferences` (`end_percent`, `audio_end_percent`, `video_end_percent`, `guide_end_percent`), `MiniMaxH3MakeControlVector`, `MiniMaxH3MakeMediaControlVector` (plus legacy `MiniMaxH3ApplyControlVectors`; `control_vector_nodes.py`, `control_vectors.py`, `h3_spans.py`, `h3_pair_compiler.py`, `j_lens.py` with `fl2va`, `ref2va`, `h3_image`, `fl2va_base` operators) | [`steering.md`](steering.md); [`steering/comfyui_nodes_and_controls.md`](steering/comfyui_nodes_and_controls.md) | `check_control_vectors.py` — `diff_span` multi-span masks, shared `encode_pair_set` / `pool_pair_set`, float64 math, `mode="add_norm_matched"` / `"project_out"`, `edit_pass` targeting, `target="scene_only"` / `fields` / `non_vision` bitwise preservation, `MiniMaxH3ReleaseReferences` (`video_end_percent`, `guide_end_percent`, `clean_level`), 5D `MiniMaxH3ImageModel` guards, `prefer_lora` stem resolution | `coderef/ComfyUI-MAINodes` (`dials/core.py`) |

## The conditioning branch

| stage | our code | owner | guard | compare against |
|---|---|---|---|---|
| encoder load | `MiniMaxH3EncoderLoader` (`h3_encoder_loader.py`): core's own load plus the guards core lacks, on every generated graph. Since 2026-11-14 every graph ships `h3_config.ENCODER_BF16` (`MODELS["clip"]`, built from the release by `bench/convert_h3_bf16_encoder.py`); `ENCODER_INT8` remains as an explicit int8 arm (the AWQ adapter was deleted 2026-09-13, [`decisions.md`](decisions.md)) | [`../h3_conditioning_end_to_end.md`](core/h3_conditioning_end_to_end.md) section 0 | `check_h3_encoder_loader.py` | — |
| prompt structure | `prompt_bank/<id>.txt`, loaded by id through `workflows/prompts.py` (the generator's constants were literals until 2026-09-03); runtime `heylook` authoring/rewriting via `h3_prompt_contract.py`, `MiniMaxH3PromptExpander` (`h3_prompt_expander.py`), and `MiniMaxH3AutoEditPrompt` (`auto_edit_prompt.py`) | `vendor_guides/` | `preflight_graph.py` grades sections, markers, labels — **reports, never refuses**; `check_auto_edit_prompt.py` + `h3_prompt_contract.py` guard expanded/rewritten prompts; motion vocabulary is **nothing** | sglang's presentation stage |
| text encode | core `comfy/text_encoders/minimax.py` | [`../research/official_weights_metadata.md`](research/official_weights_metadata.md); int8 against bf16 by token type: `../../data/results/2026-08-18_to_2026-10-03/2026-09-27_encoder_int8_vs_bf16_conditioning.json`; at the DiT: `bench/measure_encoder_quant_dit.py` | — | all four; they agree here |
| keyframes | `MiniMaxH3Conditioning`, `keyframe_canvas.py` (the geometry function only; its node was retired 0.173.0) | [`../h3_conditioning_end_to_end.md`](core/h3_conditioning_end_to_end.md) | `check_conditioning_behaviour.py`, against core as reference | sglang |
| reference & procedural cue ingestion | the three `AppendRef*` nodes plus `MiniMaxH3SoundCues` (`sound_cues.py`) and `MiniMaxH3AppendSpriteTrajectory` (`sprite_trajectory.py`) | [`../h3_references.md`](core/h3_references.md); [`steering.md`](steering.md) | `check_reference_runtime.py` (order, fps, duration, mono, policy); `check_sound_and_sprite_nodes.py` | sglang, DiffSynth, diffusers |
| reference sizing | `reference_geometry.py`, `reference_report.py` (its pricing feeds `MiniMaxH3ReferenceConditioning`'s preview of both copies of every reference; the `MiniMaxH3ReferenceReport` node was deleted in 0.174.0) | [`../h3_references.md`](core/h3_references.md); [`upstream/topics/reference_sizing.md`](upstream/topics/reference_sizing.md) | `check_reference_runtime.py`; since 2026-11-15 `MiniMaxH3AppendRefImage.allow_upscale` defaults to `False` (`size_policy="max"`, `dit_short_edge=2048`) following sglang #47907, with `True` kept opt-in on pinned instruments and masked head crops; the **encoder view split is an option, unmeasured** (`bench/refview2_arms.json`) | sglang (`max` default since `92a6910ef2`, #47907), vllm-omni, and ComfyUI core (`match`/`max`) agree on not enlarging small stills; diffusers, DiffSynth, and LightX2V still upscale to 2048 (`diffusers` mode) |
| packing and positions | core `comfy/ldm/minimax/model.py` | [`../h3_geometry_and_nodes.md`](core/h3_geometry_and_nodes.md) | `check_reference_contracts.py` (all five contracts) | sglang; LightX2V matches core exactly |
| canvas and length | `MiniMaxH3Resolution`, `resolution.py`, `h3_rules.py` | [`core/h3_resolutions.md`](core/h3_resolutions.md); [`core/h3_frame_rules.md`](core/h3_frame_rules.md) | `bench/check_audio_rules.py` (`audit_video_target`, `trained_video_canvas`), `bench/preflight_transform.py` (reports, never refuses) | — |
| static pricing & AV transform preflight | `MiniMaxH3Preflight`, `bench/preflight_graph.py`, `bench/preflight_transform.py`, `bench/preflight_audio.py` | [`ops/checks.md`](ops/checks.md); [`core/h3_audio_rules.md`](core/h3_audio_rules.md) | `check_edit_guidance.py` (`max(seq_orig, seq_edit)`), `check_audio_rules.py` (`6/6`), auto non-blocking `submit_prompt` / `bench_e2e_h3.py` banners | — |

## Sampling, decode, output

| stage | our code | owner | guard | compare against |
|---|---|---|---|---|
| sigma schedule | core `BasicScheduler`, or `ManualSigmas` (`PIKA_MANUAL_SIGMAS`) on Pika H3 Flex | [`../../workflows/h3_config.py`](../workflows/h3_config.py) | `check_distill_grid.py` against the **vendor's published grid**, not a computed one | LightX2V's closed form |
| sampler, spatial director & edit guider | core `SamplerCustomAdvanced` (`BasicGuider` or `MiniMaxH3EditGuider` in `edit_guidance.py`, with `streams`, `audio_scale`, and `[F, H, W]` `.mask` spatial+temporal + 40 Hz audio gating) fed by `MiniMaxH3SpatialDirector` / `MiniMaxH3DirectorHUD` (`spatial_director.py`) | [`../../workflows/h3_config.py`](../workflows/h3_config.py); [`edit_guidance.md`](edit_guidance.md) | `check_distill_settings.py` checks `lcm` on Pika H3 Flex; `check_edit_guidance.py` checks `MiniMaxH3EditGuider` / `MiniMaxH3PromptEdit` (`streams`, `audio_scale`, `.mask`, asymmetric keyframes); `check_spatial_director.py` checks Spatial Director + HUD; **nothing** reads the sampler name off a base graph | base H3 graphs switched from `er_sde` to deterministic `euler` / `simple` on 2026-10-05 (`workflows/h3_config.py`), matching sglang/vllm-omni/diffusers (`res_multistep` in ComfyUI core's base template); for Pika H3 Flex, sglang `37fc17b8d6` (#47378) re-noises inside the loop |
| audio carry | core `comfy/model_sampling.py` | — | **nothing.** One schedule carries both streams; the other three run two | sglang, DiffSynth, diffusers |
| video decode | core `VAEDecode` | [`../research/sglang_comparison.md`](research/sglang_comparison.md) "Every known divergence" | — | diffusers decodes in the pipeline dtype with the encoder, norms and LayerScale scales kept fp32 (`coderef/diffusers/src/diffusers/models/autoencoders/autoencoder_kl_minimax_h3.py::AutoencoderKLMiniMaxH3._keep_in_fp32_modules`); sglang decodes fp16 with an fp32 residual; we ship fp16. *Corrected 2026-11-04: this cell used to say "diffusers pins fp32", untrue since diffusers `51a454be9` (#14754).* |
| VAE precision | `MiniMaxH3VAEPrecision` (`vae_precision.py`, resetting `cloned.size = None` after casting) | [`../research/sglang_comparison.md`](research/sglang_comparison.md) "Every known divergence" | wired in `h3_probe_ref_vae_encoder_fp32_api.json` and `h3_image_edit*_api.json`; **three implementations run more precisely than the shipped video default** | diffusers, DiffSynth |
| audio decode | `MiniMaxH3DecodeAudio` (`h3_audio_vae.py`) vs. core `VAEDecodeAudio` | [`core/h3_audio_rules.md`](core/h3_audio_rules.md); [`core/h3_audio_architecture.md`](core/h3_audio_architecture.md) | `bench/check_h3_audio_vae.py`, `bench/preflight_audio.py` (`core_vae_decode_crush` warning — core divides by `std * 5.0` when `std > 0.20`) | `sglang` (`audio_vae.py` / `bigvgan.py`, unity-gain dual-mono float32) |
| mux and write | `VHS_VideoCombine` | — | **nothing.** sglang re-probes the written file and fails on drift; we write and stop | sglang's output adapter |
| provenance | `MiniMaxH3ProvenanceStamp`, `substrate.py` | [`../capture_manifest_schema.md`](ops/capture_manifest_schema.md) | `check_provenance_stamp.py`, `check_capture_manifest.py` | — |

---

## Two facts that cut across every stage

**A rendered clip cannot A/B a numerical change.** The trajectory diverges
completely from any perturbation, on any sampler, at frame 0. The output of a
changed arm is a *different sample*, not a degraded one.
[`../eval_comparison.md`](ops/eval_comparison.md) owns the process; [`../../AGENTS.md`](../AGENTS.md)
owns the rule. Compare knobs at the call, not at the output.

Two riders on that were established 2026-08-28 and now live with the process
they constrain, under *What a matched seed does not match* in
[`../eval_comparison.md`](ops/eval_comparison.md): the audio stream is not
matched by a shared seed when arms differ in canvas or length, and the first
run after a state change is not the arm's settled behaviour. That file owns
them; this row exists so nobody rediscovers them from the stage table.

## Masked video to video

The lane's own page is [`masked_v2v.md`](masked_v2v.md). These rows are the
stages a masked render adds to the song chain.

| stage | our code | owner | guard | compare against |
|---|---|---|---|---|
| cuts, the pick, the match across shots | `subject_track.py` (`cut_scores`, `main_subject`, `follow`) | the module docstring; [`masked_v2v.md`](masked_v2v.md) for the limits | `check_subject_track.py`, with stand-ins for SAM 3: it cannot check that the features tell real people apart | core's `SAM3_VideoTrack` with a text prompt, for what it does across a cut; `coderef/sam3` for the caller-mask request |
| tracking inside a shot | core `SAM3_VideoTrack` on its `initial_mask` path, called from `subject_track.py` | core | nothing | `coderef/sam3` |
| the region and what is encoded | `video_mask.py` (`grow`, `token_mask`, `window`) | the module docstring; [`../h3_audio_freeze.md`](core/h3_audio_freeze.md) section 4 | `check_video_mask.py` | core's `SetLatentNoiseMask` and mask resize, which the docstring says are not enough |
| the composite | `video_mask.py` (`changed_alpha`, `composite`) | [`../h3_audio_freeze.md`](core/h3_audio_freeze.md) section 4 | `check_video_mask.py` | nothing |
| the mask through two samplers | `plate_restore.py`, in no shipped graph | the module docstring | `check_plate_restore.py`, on a stub model: not run on H3 | core's `KSamplerX0Inpaint` |

## Official `MiniMax-H3-Image` (`workflows/image/h3_image_*`)

The owning page is [`../h3_image.md`](image/h3_image.md), and its standalone prompt-expansion suite is [`system_prompts/h3_image/README.md`](system_prompts/h3_image/README.md).

| stage | our code | owner | guard | compare against |
|---|---|---|---|---|
| DiT, text encoder & optional LoRA / steering | core `UNETLoader` (`minimax_h3_image_pruned_int8_convrot.safetensors`, 1-stream `MiniMaxH3ImageModel` with 6 per-step PDD output heads) + `MiniMaxH3EncoderLoader` (`h3_encoder_loader.py`) + `ModelAttentionBackend("comfy kitchen attention")`; optional 1-stream `MiniMaxH3LoRABranch` (`lora_branch.py`) and optional `"h3_image"` `MiniMaxH3Steer` / J-Lens (`control_vector_nodes.py`, `j_lens_h3.safetensors`) | [`../h3_image.md`](image/h3_image.md); [`../../bench/results/2026-11-11_h3_image_weights.md`](../bench/results/2026-11-11_h3_image_weights.md) | `check_model_files.py`, `check_attention_defaults.py`, `check_h3_image.py`, `check_control_vectors.py` | `coderef/sglang` (`minimax_h3_image.py`), `coderef/vllm-omni` (`pipeline_minimax_h3_image.py`), `coderef/diffusers` (`modular_pipelines/minimax_h3_image/`) |
| prompt expansion (`heylook` graphs) | `MiniMaxH3ImagePromptExpander` + `parse_expander_reply` (`h3_image_nodes.py`, `workflows/image/h3_image_{t2i,edit}_heylook_api.json`) | [`system_prompts/h3_image/README.md`](system_prompts/h3_image/README.md); [`../h3_image.md`](image/h3_image.md) | `check_h3_image.py`, `check_prompt_docs_sync.py` | `vendor_guides/h3_image/` (`MiniMax-H3-Image-PE`) |
| canvas size, reference conditioning & VAE precision | `MiniMaxH3ImageSize` (`h3_image_nodes.py`, `enforce_4mp_floor = True`, `generate_megapixels = 16.0` / `megapixels = 4.0` deliver default since 2026-11-14, `+ target_width`/`target_height`) + core `MiniMaxH3ImageConditioning` (`comfy_extras/nodes_minimax_h3.py`, `"Picture %d: "`) on text to image; on every edit graph `MiniMaxH3EncodeImageReferences` + `MiniMaxH3PromptOnImageReferences` (`reference_encode.py`, `1`-based `images.image_1..16`, `workflows/h3_config.py::H3_IMAGE_REFERENCES`: the release servers' crop and seed-following draw) + `MiniMaxH3VAEPrecision(encoder="fp32", decoder="unchanged")` | [`../h3_image.md`](image/h3_image.md) | `check_h3_image.py`, `check_reference_encode.py`, `check_literal_widgets.py` | `coderef/sglang` (`image_canvas.py`), `coderef/vllm-omni`, `coderef/diffusers` |
| 6-step PDD grid, decode, downscale & preview | `ManualSigmas(H3_IMAGE_MANUAL_SIGMAS)` (`0.0` float32 error vs. `pdd_config.json`) + `BasicGuider` + `KSamplerSelect("euler")` + `IMAGE_GRAPH_VAE` (the release's `minimax_h3_image_vae_fp32.safetensors` since 2026-12-12; P-H3's `p-h3-image_vae_int8_convrot.safetensors` from 2026-11-14 to 2026-12-12; `H3_IMAGE_VAE` fp16 optional) + `MiniMaxH3ImageDownscale` (`h3_image_nodes.py::delivered_size`, 8-bit PIL Lanczos shrinking `16 -> 4 MP` / sub-generation targets) + `PreviewImage` (zero `SaveImage` nodes across shipped image graphs) | [`../../workflows/h3_config.py`](../workflows/h3_config.py) (`H3_IMAGE_MANUAL_SIGMAS`, `IMAGE_GRAPH_VAE`, `H3_IMAGE_DELIVER_MEGAPIXELS`); [`../h3_image.md`](image/h3_image.md) | `check_h3_image.py`, `check_image_studio.py`, `check_model_files.py`, `check_literal_widgets.py` | `coderef/sglang`, `coderef/vllm-omni`, `pdd_config.json` |

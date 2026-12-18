<img src="assets/banner.jpg" alt="A hawk perched at the top of a bare tree against an overcast sky" width="100%">

# ComfyUI-h3-explorations

Tinkering and research hub for the MiniMax H3 ecosystem (`MiniMax-H3`, Pika H3 Flex, `MiniMax-H3-Image`).

**Start here:** [LLM Wiki](docs/README.md) · [What Works Right Now](docs/what_works.md) · [Agent Rules](AGENTS.md) · [Vision](VISION.md) · [Pending Handoffs](docs/handoffs/README.md)

### Selected Research Findings (Plain English)
- **Asymmetric Bidirectional AV Circuits (`0.36%` forward vs. `0.32%` reverse):** Across H3's `50 × 56 = 2,800` attention heads, total **Sight → Sound** (`Q_aud → K_vid`) mass is front-loaded (`51.95%` in `B00–B14`, mostly a visual ambience sponge), while **`10` causal lip/foley heads** (`DEFAULT_LIP_SYNC_HEADS` across `B05–B36`, shipped in [`MiniMaxH3QueryRouter`](steering/query_router.py) `preserve_lip_sync`) let you seal the other `99.64%` (`-45.2 dB` ambience silence with tight lips on speech-only redubs without music `<Audio N>` refs; off on Pass-2 music covers). In reverse, total **Sound → Sight** (`Q_vid → K_aud`) mass concentrates mid-stack (`73.57%` in `B15–B34`, led by `B27–B28` global broadcasters), while **`9` causal articulation heads** (`ARTIC_9` across `B22–B41`, shipped in [`MiniMaxH3ArticulationRouter`](steering/lse_surgery.py)) carry phoneme lip-sync and drum strikes (`+1.06%` runtime overhead on Base-28 + `MiniMaxH3Sol` polyphonic covers; quality A/B open). Only **1 head (`B23 H50`)** is shared (`r = +0.031` across all `2,800` heads; [diagram](docs/assets/h3_bidirectional_av_circuits.svg) · [`docs/self_attention.md`](docs/self_attention.md)).
- **Zero-Rewrite Continuous Clause Knobs (`0× → 16×`):** Scaling attention logits by `±log(m)` on DiT `Q_vid / Q_aud → K_txt` via positive-convex LSE ([`MiniMaxH3ClauseVolume`](steering/lse_surgery.py), `2.99×` rotated SageAttention LSE kernel) turns any prompt clause from exact deletion (`0×`, `-57 dBFS` dry alley) to intense boost (`16×`, `-36 dBFS` monsoon), supports video-only deletion, and ramps intensity mid-clip in one pass.
- **Cross-Model Steering & Vision-Tower Bridge:** H3 couples a `50`-layer `Qwen3-VL-32B` encoder (`78.1%` depth) to a `50`-block joint AV DiT — enabling zero-data Procrustes steering transfer (*Plato's Key*) onto `MiniMax-H3-Image` and pure `sdclip.visual` (`use_vae=False`) concept talismans on neutral/uncontradicted prompts (explicit opposing scene prose overrides synthetic feature maps; [`docs/universal_transformation_engine.md`](docs/universal_transformation_engine.md)).

---

## Open & Active Research and Experiments

> Living front-page tracker for work currently in flight. Prune rows as tracks ship, falsify, or park; deep multi-track queues live in [`docs/next_steps.md`](docs/next_steps.md), session handoffs in [`docs/handoffs/`](docs/handoffs/README.md), long-running optimization backlogs in [`docs/ops/open_experiments.md`](docs/ops/open_experiments.md), and closed lanes in [`docs/ops/roadmap.md`](docs/ops/roadmap.md).

| Track / Experiment | Status | Current Focus & Next Decisive Test | Canonical Links |
| :--- | :--- | :--- | :--- |
| **Pure-H3 Music Covers, Audio Prep, 2-Pass (`2`/`3`-Ref) & AV Preflight** | **Parked (`2026-12-07`)** — Use `MiniMaxH3FreezeAudio` for Music Videos | **`2026-12-03`:** Shipped in-repo Pure-H3 audio prep ([`bench/prep_audio.py`](bench/prep_audio.py)), SGLang `frame_count / 24` cap parity ([`reference_conditioning.py`](reference_conditioning.py)), `MiniMaxH3DecodeAudio` 1D OOM recovery ([`h3_audio_vae.py`](h3_audio_vae.py)), `MiniMaxH3AudioRefRouter` `melody_dropped` guards ([`audio_ref_router.py`](audio_ref_router.py)), and [`h3_ref2v_3ref_cover_2pass_api.json`](workflows/h3_ref2v_3ref_cover_2pass_api.json). **`2026-12-06` Owner Ear Review of `12/4` 7-Run Suite:** `12/3` `Björk × Stay` 3-ref (`4.5/8.0@40%/2.5s`, `all gains = 1.0`) stayed best (*"Promising [Strong artist voice, Tin-can / boxy]"*), while all 7 `12/4` renders went off-key; restored `SAMPLING["steps"] = 16`. **`2026-12-07` Owner Ear Rejections:** (1) `2026-12-06` `12`-run `hold45_split38` batch rejected for leaking `<Audio 1>` background drums/instruments (*Human Behaviour* drums boosted `1.6×` in `B38..49`); (2) `2026-12-07` `dual_channel` `carry_open` (`x_L == x_R` zero-fresh-noise) rejected and reverted (`corr(eps_L, eps_R) = +1.0` collapsed stereo `S/M` by `~22 dB` and crushed `50 ms` flatness `4×`); (3) `2026-12-07` `bjork_espresso_b28_dc_stock_step20_20261207` (stock `Base-28` `fresh_noise` `step 20/28` + RoFormer vocal `<Audio 1>` + full-mix *Espresso* `Left`) rejected by owner ear as tin-can/compressed and Sabrina-dominated. **Status:** Pure-H3 internal cover-audio synthesis parked (`2026-12-07`); general-purpose audio prep ([`bench/prep_audio.py`](bench/prep_audio.py)) and [`MiniMaxH3FreezeAudio`](audio_freeze.py) music-video workflows remain active. | [`h3_ref2v_3ref_cover_2pass_api.json`](workflows/h3_ref2v_3ref_cover_2pass_api.json) · [`bench/prep_audio.py`](bench/prep_audio.py) · [`bench/audio_lineage.py`](bench/audio_lineage.py) · [`cross_modal_reinterpretation.md`](docs/cross_modal_reinterpretation.md) · [`h3-cover` skill](.claude/skills/h3-cover/SKILL.md) · [`bench/h3_cover.py`](bench/h3_cover.py) · [`next_steps.md`](docs/next_steps.md) |
| **Self-Attention Head Surgery (`50 × 56` Atlas & `Qwen3-VL` Bridge)** | Sweeps 1A–3, `q1` & `ARTIC_9` Gate Done (`2026-12-05`) | All 5 query rows mapped: shipped [`MiniMaxH3ArticulationRouter`](steering/lse_surgery.py) (`ARTIC_9`, `9/2,800` — **`2026-12-05` 2-pair gate:** `mute_articulation` **verified** on `345f` `prompt_bank/t2va_freight_elevator.txt` eliminating Shot-2 off-screen lip-flap as a whole-clip B-roll/voiceover tool, while `boost_articulation 2.5×` **parked** on `w01` Pass-1 cover inertia after null lift `MAE=10.51`), [`MiniMaxH3ClauseVolume`](steering/lse_surgery.py) (`±log(m)` `0×→16×` on `2.99×` Sage LSE, wired into H3 Studio `app/` `136d996`, **plus `2026-12-05` opt-in Sweep 3 `q1` temporal-horizon seal `seal_ramp_qtxt=False`** with clamped ramp-midpoint split, calibrated at `ramp_end_gain=8.0`: Kyoto `+18.6 dB / +249.3% d2` with zero whiteout; held-out harbor tradeoff `+70.7%` vs `+18.5%` visual `d2` with `+8.2 dB` louder early audio), `B45 H43` `SelfMaskRouter`, and `10`-head `preserve_lip_sync`; **Sweep 2** (`570×` `17n` lattice, distributed `V→V` falsification); **Sweep 3 (`Q_txt` Scratchpad)** (`B31 H17` aligner, `B00–B19` grounding wave); and **`2026-12-05` vision-token `m > 1` boosting falsified** (`m ∈ (0, 1)` parked). **Next:** optional `B31 H17` sensor ([Living Frontier](docs/self_attention.md)). | [`self_attention.md`](docs/self_attention.md) · [`lse_surgery.py`](steering/lse_surgery.py) |
| **Universal Transformation Engine: *Plato's Key*, `204`-Anchor Monitors & Vision-Tower Talismans** | Shipped QR Transport + Verified Boundaries (`2026-12-01`) | Solved the `5,172`-D `204`-anchor Procrustes nullspace trap via Union-Subspace Polar $Q$ (`cos(mu_d) = 0.8618`, `Grassmann = 0.4144`) and shipped zero-data `J_ref_h3_image @ J_wiener_<src>` + QR cross-family `erasure.vr` transport (`0.8522` / `0.4127`) in [`steering/nodes.py`](steering/nodes.py), verified Bakker `204`-D `arccos` monitors (`0.9959` AUROC) + `DiffKNN` vs. `CKA` saturation, and synthesized `sdclip.visual` feature-map talismans (`use_vae=False`: effective on neutral/uncontradicted prompts; explicit opposing scene prose and Door-1 refs override synthetic talismans, and `MiniMaxH3Steer` `.safetensors` dials remain experimental behind `PromptExpander`, `ClauseVolume`, `QueryRouter`, and `2× EditGuider`). | [`universal_transformation_engine.md`](docs/universal_transformation_engine.md) · [`steering/nodes.py`](steering/nodes.py) |
| **Step-0 Visual Critic (`step0_critic=True`) Gate** | Live Verified (`2026-12-05`): `3/3` Zero-FP + Live Rescue Pass | Ran [`bench/run_step0_critic_smoke.py`](bench/run_step0_critic_smoke.py) + `letterbox_trigger` rescue live against `:8188` + `heylook` (`gemma-4-31B-it-8bit`, `seed=730451892`): **zero-FP & speed passed `3/3`** (`0.0` RGB MAE, `0` rollbacks, `<= 0.1 s` warm overhead at `40.0–40.1 s`), and on explicit black letterbox bars (`top/bot 0.0000/0.0000`) `step0_critic=True` flagged `['border', 'bars', 'letterbox']`, triggered the `1.17×` Step-0 rollback, and **erased both bars edge-to-edge** (`0.3815 / 0.8112`, `MAE = 85.60`) (`data/results/records/2026-12-05_critic_rescue_and_artic9_gate.md`). | [`self_steering.md`](docs/self_steering.md) · [`bench/run_step0_critic_smoke.py`](bench/run_step0_critic_smoke.py) |
| **Encoder Steering v3 & 4-Channel Recipes** | Code + CPU checks landed (`2026-12-17`) | [`MiniMaxH3SteerEncoder`](steering/midlayer.py) gained per-layer weights and stratified Pole-A erasure (`575e518`); [`steering/recipes.py`](steering/recipes.py) composes `lens`/`atom`/`concept`/`rig`/`route` modules into one patch (`ba0f2b2`, `71484d7`); 16 new concept packs (`93d5673`). **Next decisive test:** the owner's eye and ear on a multi-bus panel; no render record is tracked yet. | [`encoder_steering_v3_and_recipes.md`](docs/steering/encoder_steering_v3_and_recipes.md) · [`steering.md`](docs/steering.md) |
| **Encoder Lens (`MiniMax-H3-Image` & Applied Nodes)** | Shipped & Closed (`2026-12-05`) | Shipped [`MiniMaxH3EncoderLens`](h3_lens_nodes.py) (`5cafa827`), [`MiniMaxH3HiddenPreamble`](h3_lens_nodes.py), [`MiniMaxH3LensBlend`](h3_lens_nodes.py), [`workflows/image/h3_image_lens_api.json`](workflows/image/h3_image_lens_api.json), Studio `/interpret#lens` (`app/` `0d1a6d5` / `74e4733`), and shared `gpu_gate` job lock (`524c3715`). **`2026-12-05` applied core-engine suite** verified: **Hidden Preamble** (full-bleed Hokusai fox without poster-frame hijack on image; cross-modal grand piano in both video & audio with zero `"piano"` token on `t2va`), **wordless 6-row lens regions** in `MiniMaxH3SpatialQueryRouter` (`early_0_24`), **full-tail SLERP hybrids** (`piano × jellyfish`, `giraffe × locomotive`), **unsliced `L40..L50` + `drop_row0`** variation dials, and clean `MiniMaxH3QueryRouter` `sections_by_modality` (`-54.4 dBFS`, zero fire leak). **Cleanly closed/falsified:** Picture Lens, Row-0 copies (`copy_row/`), `bench/video_lens.py` 25-clip blind audit ([postmortem](docs/research/postmortems/2026-12-05_encoder_lens_drift_postmortem.md)), pre-refiner `' it'` steering/erasure, and single-token grafting. | [`h3_lens.py`](h3_lens.py) · [`h3_lens_nodes.py`](h3_lens_nodes.py) · [`workflows/image/h3_image_lens_api.json`](workflows/image/h3_image_lens_api.json) · [`bench/check_h3_lens.py`](bench/check_h3_lens.py) · [`postmortem`](docs/research/postmortems/2026-12-05_encoder_lens_drift_postmortem.md) |
| **Spark-Attn on Sol's node** | Shipped (`2026-12-15`) | Owner: `MiniMaxH3Sol` runs Spark-Attn (`selection` spark-attn, keep 10, quantizer plain; reference pictures sparse on still-picture ref2va, [`workflows/h3_config.py::spark_recipe`](workflows/h3_config.py)) on every graph [`workflows/h3_config.py::spark_replaces_sol`](workflows/h3_config.py) admits: t2va, fl2va and still-picture ref2va, base and Pika, the daily previews, and the router and steering graphs; tau stays on untested inputs and probes. Behind it, one seed each: faster per step than tau with no visible difference except one ref2va pair split a win each; our node matches core's node in speed and look, and keeps the attention-hook nodes acting ([record](data/results/2026-12-15_spark_pika_t2v_pair.md), untracked). **Next:** watch real renders for a cross-shot character slip; the matched tau arm of the first six baselines is its `h3_probe_sol_*` twin. Spark runs unrotated (the kernel refuses rotation with key grouping), and two upstream top-k tests fail on this card ([`SOLATTN.md`](docs/attention/SOLATTN.md)). | [`workflows/h3_config.py::SOL_SPARK`](workflows/h3_config.py) · [`sol_attn_h3.py::spark_conflicts`](sol_attn_h3.py) · [`SOLATTN.md`](docs/attention/SOLATTN.md) |
| **Layout-Only Reference for `MiniMax-H3-Image` (depth picture as `<Picture N>`)** | **Shipped in Studio (`2026-12-15`, `app/` `a0be6df`)** | Shared inverse-depth renderer shipped in [`scene_geometry.py::nearness_to_grayscale_rgb`](scene_geometry.py) (`85220adc`), two-arm Expand prompt test verified `RGB -> Heylook, depth -> H3` (`data/results/2026-12-15_3d_sight_ab/depth_fill/expand_ab.json`: richer structure, zero source-photo leaks), and H3 Studio (`app/` `a0be6df`, `POST /api/layout_depth`) now adds a per-picture `Layout only` toggle that reuses Tap-to-Focus MoGe-2 depth, sends H3 the grayscale PNG (including moving `MiniMaxH3ImageSize` `"same as the picture"` to `<Picture 2+>` when marked), shows the exact depth PNG and prompt sentence before queueing, and sends Heylook the RGB photo on Expand. `+3D Sight` toggle remains untouched pending owner call. Matched pair run through the live Studio (`data/results/2026-12-15_3d_sight_ab/layout_live/`): kept, with one fault logged, the swapped-in head drawn to fill the source's head-and-hair outline. By hand at the same seed, giving the hair the wall's depth brought the head back to size and painting it black did not (`data/results/2026-12-15_3d_sight_ab/head_fix/`). **Open:** that fill in the Studio's depth picture; a second scene. | [`3d_sight.md`](docs/3d_sight.md) · [`scene_geometry.py`](scene_geometry.py) |
| **Surround & MapAnything for 2D-Gaussian Splat Stack** | **Assessed & Gate 1+2 (`A/B/C/D`) Complete (`2026-12-15`) — Surfel Fusion Parked** | Evaluated `coderef/surround` (`accf4f4`) & `coderef/map-anything` (`b9e220c`, Apache `facebook/map-anything-apache`, isolated `uniception`+Hydra side-install with zero `orjson`) against [`camera_trajectory.py`](camera_trajectory.py) & [`video_geometry.py`](video_geometry.py): keep EWA 2D surfels + `blur_inpaint` for frozen H3; use `apply_mask=True, mask_edges=True` (`use_multiview_confidence=True` + `apply_confidence_mask=True` zeros single-view pixels). On `nyc_living` (`seed=730451892`, `141f`), `<Picture 1..3>` fixed Arm A's hallucinated doors (`A` vs. `B` MAE `48.61 / 255`); `Arm B` (`MoGe-2` w/ `106.44°` confound) ≈ `Arm C` (`MapAnything 3v`, `9.71–16.68 / 255` shifted `5–7f`); and unassisted stock `cinema_50` `MoGe-2` + `<Picture 1..3>` (`Arm D`, `max_void=32.3%`) also rendered cleanly (`D` vs. `B/C` MAE `42.19–44.17 / 255` purely from `50°` tighter framing vs. `MapAnything`'s true `106.44°` FoV/pitch). **Takeaway:** wire `<Picture 1..K>` with existing `MoGe-2` first (`0 GB`); park `MapAnything` for exact wide-FoV/pose matching, `Steal Camera Move` joint solve, or `>90°` turns where Frame `0` exits `100%`. | [`2026-12-15_surround_and_mapanything_for_2d_splat.md`](docs/research/2026-12-15_surround_and_mapanything_for_2d_splat.md) · [`3d_sight.md`](docs/3d_sight.md) · [`camera_trajectory.py`](camera_trajectory.py) · [`video_geometry.py`](video_geometry.py) |
| **Queued & Parked Multi-Track Backlog** | Queued / Parked | `M3` Ref2VA `< 94 px` face-floor sweep, `F1–F3` upstream/region follow-ups, embedded image-in-video Phases 2–4, Control Vector Chain Lens §15, and parked `'fun'` masked V2V / `lane_db`. | [`next_steps.md`](docs/next_steps.md) · [`open_experiments.md`](docs/ops/open_experiments.md) · [`roadmap.md`](docs/ops/roadmap.md) |

---

## Licence

This pack is under the MIT licence in `LICENSE`, except the
`vendor/meta_sapiens2/` and `vendor/meta_moge2/` directories: those hold
Meta's code and text, under Meta's licences in
`vendor/meta_sapiens2/LICENSE.md` and `vendor/meta_moge2/LICENSE`.

---

## Repository Index

<!-- BEGIN:generated-index -->
<details>
<summary>Tracked repository index — pack modules, node IDs, root files, and directories (generated by <code>bench/build_index.py</code>)</summary>

# The repo, by tracked file

Generated by `bench/build_index.py` from `git ls-files`. Do not edit:
change the file an entry describes and run the generator.
`bench/build_index.py --check` says whether this file is current.
An entry's text is the file's own: a docstring's first sentence, a
heading, a `what` line. The top of `README.md` tracks open & active
research, and `docs/README.md` routes a question to the document that
answers it; this section only says what is here.

## The pack's modules

The node ids are the ones each module passes as `node_id=`; a module
with none is a helper the others import.

### _*

| module | nodes it defines | what it says it does |
|---|---|---|
| [`__init__.py`](__init__.py) |  | ComfyUI-h3-explorations: tinkering and research hub for the MiniMax H3 ecosystem. |
| [`_steering_shim.py`](_steering_shim.py) |  | Shared Option-B package loader for root steering compatibility shims. |

### audio_*

| module | nodes it defines | what it says it does |
|---|---|---|
| [`audio_freeze.py`](audio_freeze.py) | `MiniMaxH3FreezeAudio`, `MiniMaxH3FreezeAudioWindow`, `MiniMaxH3EncodeTrack`, `MiniMaxH3AudioAttentionGain` | Freeze a known audio track into an H3 AV latent so the video follows it. |
| [`audio_freeze_song.py`](audio_freeze_song.py) | `MiniMaxH3AudioFreezeSong` | Drop a song and a prompt; the windows come from the track. |
| [`audio_ref_router.py`](audio_ref_router.py) | `MiniMaxH3AudioRefRouter` | Single-pass (`1x` NFE) audio-reference block-depth router (`MiniMaxH3AudioRefRouter`). |
| [`audio_refine.py`](audio_refine.py) | `MiniMaxH3AudioRefineMask` | Freeze a sampled H3 latent's video and reopen its audio, for an audio-only refinement pass. |
| [`audio_resample.py`](audio_resample.py) |  | One resampler for every waveform this pack hands to H3's audio VAE. |

### control_*

| module | nodes it defines | what it says it does |
|---|---|---|
| [`control_vector_nodes.py`](control_vector_nodes.py) |  | Thin backward-compatibility shim aliasing `steering.nodes` (`Option B` Zero Manifest Change). |
| [`control_vectors.py`](control_vectors.py) |  | Thin backward-compatibility re-export shim for `steering.{constants,data,extract,runtime}`. |

### h3_*

| module | nodes it defines | what it says it does |
|---|---|---|
| [`h3_audio_rules.py`](h3_audio_rules.py) |  | Single source of truth for MiniMax H3 audio contracts, grids, and input-health thresholds. |
| [`h3_audio_vae.py`](h3_audio_vae.py) | `MiniMaxH3DecodeAudio` | Standalone unity-gain MiniMax H3 audio VAE decoder (`MiniMaxH3DecodeAudio`). |
| [`h3_capture.py`](h3_capture.py) |  | Capture real q/k/v from an H3 render, for kernel-divergence work. |
| [`h3_encoder_loader.py`](h3_encoder_loader.py) | `MiniMaxH3EncoderLoader` | Core's `CLIPLoader` for a MiniMax H3 encoder, plus the guards it does not have. |
| [`h3_image_nodes.py`](h3_image_nodes.py) | `MiniMaxH3ImageSize`, `MiniMaxH3ImagePromptExpander`, `MiniMaxH3ImageDownscale` | MiniMax-H3-Image: canvas size (`MiniMaxH3ImageSize`) and local `heylook` prompt expander (`MiniMaxH3ImagePromptExpander`). |
| [`h3_layout.py`](h3_layout.py) |  | MiniMax-H3's packed layout, read from what core publishes. |
| [`h3_lens.py`](h3_lens.py) |  | Encoder lens: draw one layer of H3's text encoder with H3's own DiT. |
| [`h3_lens_nodes.py`](h3_lens_nodes.py) | `MiniMaxH3EncoderLens`, `MiniMaxH3HiddenPreamble`, `MiniMaxH3LensBlend`, `MiniMaxH3EmptyLatent` | MiniMax H3 Encoder Lens: draw one layer of H3's text encoder with MiniMax-H3-Image. |
| [`h3_pair_compiler.py`](h3_pair_compiler.py) |  | Thin backward-compatibility shim aliasing `bench/control_vector/pair_compiler.py`. |
| [`h3_prompt_contract.py`](h3_prompt_contract.py) |  | Shared pure-stdlib H3 prompt contract for all generation modes and multimodal references. |
| [`h3_prompt_edit.py`](h3_prompt_edit.py) |  | Apply `old wording -> new wording` edits to an H3 prompt: plain text code, no model libraries. |
| [`h3_prompt_expander.py`](h3_prompt_expander.py) | `MiniMaxH3PromptExpander` | Dedicated 1x Video Prompt Expander node (`MiniMaxH3PromptExpander`) powered by `heylook` + `h3_prompt_contract`. |
| [`h3_rules.py`](h3_rules.py) |  | The reference pipeline's input rules, in one place. |
| [`h3_spans.py`](h3_spans.py) |  | Partition an H3 conditioning token sequence into mutually exclusive span masks. |
| [`h3_trace.py`](h3_trace.py) |  | Record the shape of every H3 attention call, for someone else's bench. |

### heylook_*

| module | nodes it defines | what it says it does |
|---|---|---|
| [`heylook_client.py`](heylook_client.py) |  | Shared `heylookitsanllm` (`POST /v1/messages`) HTTP/SSE client and capability-gating helpers. |
| [`heylook_presets.py`](heylook_presets.py) |  | 3-way SHA-256 preset sync engine between `docs/system_prompts/` and `heylook` `/v1/presets`. |

### loop_*

| module | nodes it defines | what it says it does |
|---|---|---|
| [`loop_output.py`](loop_output.py) |  | Where a frozen-audio loop's files go, and what they carry. |
| [`loop_plan.py`](loop_plan.py) |  | Where a loop's windows fall on its track, and which text each window renders. |
| [`loop_resume.py`](loop_resume.py) |  | The files a frozen-audio loop leaves beside its windows, and a window's stored latent. |

### masked_*

| module | nodes it defines | what it says it does |
|---|---|---|
| [`masked_prompt.py`](masked_prompt.py) | `MiniMaxH3MaskedPrompt` | The node that writes the masked video-to-video prompt. |
| [`masked_prompt_text.py`](masked_prompt_text.py) |  | The masked video-to-video prompt, assembled from a few choices. |

### reference_*

| module | nodes it defines | what it says it does |
|---|---|---|
| [`reference_binding.py`](reference_binding.py) | `MiniMaxH3ReferenceBinding` | How strongly the prompt's words read one reference (`MiniMaxH3ReferenceBinding`). |
| [`reference_conditioning.py`](reference_conditioning.py) | `MiniMaxH3AppendRefImage`, `MiniMaxH3AppendRefVideo`, `MiniMaxH3AppendRefAudio`, `MiniMaxH3ReferenceConditioning` | Typed, ordered reference conditioning for MiniMax H3. |
| [`reference_encode.py`](reference_encode.py) | `MiniMaxH3EncodeReferences`, `MiniMaxH3PromptOnReferences`, `MiniMaxH3EncodeImageReferences`, `MiniMaxH3PromptOnImageReferences` | Encode an H3 reference list once, and write prompts on top of it. |
| [`reference_geometry.py`](reference_geometry.py) |  | The one implementation of H3 reference-image sizing. |
| [`reference_noise.py`](reference_noise.py) | `MiniMaxH3ReferenceNoise` | Set how clean the model is shown its picture and video references. |
| [`reference_order.py`](reference_order.py) |  | The ordered-reference model, and the one place labels are assigned. |
| [`reference_report.py`](reference_report.py) |  | What an ordered H3 reference list costs, before anything is encoded. |

### sol_*

| module | nodes it defines | what it says it does |
|---|---|---|
| [`sol_attn_h3.py`](sol_attn_h3.py) | `MiniMaxH3Sol` | Sol-Attn for MiniMax-H3, on comfy-kitchen's CUDA kernel: `MiniMaxH3Sol`. |
| [`sol_block_probe.py`](sol_block_probe.py) |  | The Sol-versus-fallback probe: per-block, per-head, per-segment error of Sol's output against the shipped fallback on identical q/k/v, recorded as summaries, no tensors, on a live render. |
| [`sol_call_timer.py`](sol_call_timer.py) |  | Device time of every attention call the Sol override handles, inside a real render. |
| [`sol_observe.py`](sol_observe.py) |  | Record what the live Sol-Attn override actually did, one row per call. |
| [`sol_tau_sweep.py`](sol_tau_sweep.py) |  | The tau sweep: Sol at every tau of a grid against the fallback, on the same q/k/v, per head and per segment, inside a live render. The calibration instrument behind `sparse_tables/` (`bench/calibrate_sparse_table.py`). |

### subject_*

| module | nodes it defines | what it says it does |
|---|---|---|
| [`subject_boxes.py`](subject_boxes.py) | `MiniMaxH3SubjectBoxes` | A tracked subject's mask as one box a frame, for a node that takes boxes and not masks. |
| [`subject_track.py`](subject_track.py) | `MiniMaxH3SubjectTrack` | One person, followed through a clip with cuts, as one mask per frame. |
| [`subject_tracks.py`](subject_tracks.py) |  | What can be said about a tracked subject without a model: is a mask a subject at all, does anything still agree with a track, and where in the clip does a correction point. |

### video_*

| module | nodes it defines | what it says it does |
|---|---|---|
| [`video_geometry.py`](video_geometry.py) | `MiniMaxH3ExtractCameraTrajectory` | Shared metric 3D geometry & 2D-Gaussian surfel intelligence for everyday photos and videos. |
| [`video_mask.py`](video_mask.py) | `MiniMaxH3MaskedSource` | A source video and a subject mask, for masked video-to-video. |

### the rest

| module | nodes it defines | what it says it does |
|---|---|---|
| [`attention.py`](attention.py) |  | SageAttention forward for MiniMax H3's packed self-attention. |
| [`auto_edit_prompt.py`](auto_edit_prompt.py) | `MiniMaxH3AutoEditPrompt` | `heylook`-Driven Auto-Edit Guidance (`MiniMaxH3AutoEditPrompt`) and 4-Axis `EditPlan`. |
| [`block_spec.py`](block_spec.py) |  | Parsing for the block-index specs several nodes take as a string widget. |
| [`body_pose.py`](body_pose.py) | `MiniMaxH3BodyModelLoader`, `MiniMaxH3BodyPose`, `MiniMaxH3BodyMeshVideo` | A body mesh from frames and boxes, with the crop sampled the way Meta's SAM 3D Body code samples it. |
| [`camera_trajectory.py`](camera_trajectory.py) | `MiniMaxH3AppendCameraTrajectory` | Zero-file 2D-Gaussian-splat 3D camera trajectory reference (`MiniMaxH3AppendCameraTrajectory`). |
| [`channel_balance.py`](channel_balance.py) | `MiniMaxH3ChannelBalance` | Rebalance q/k channels before INT8 attention on the blocks whose K-norm is lopsided. |
| [`clip_folder.py`](clip_folder.py) |  | The analysis folder of an input video: where it is, whose it is, and whether it is still that video's. |
| [`codec_prune.py`](codec_prune.py) | `MiniMaxH3PruneReferences` | Native, composable CodecOPSD reference-token pruning for MiniMax-H3 (Ref2VA & H3-Image). |
| [`conditioning.py`](conditioning.py) | `MiniMaxH3Conditioning` | fl2va conditioning with the geometry seams measured here closed at one node. |
| [`core_sparse_capture.py`](core_sparse_capture.py) | `MiniMaxH3CoreSparseCapture` | Capture q/k/v on core's sparse producer path, and change nothing. |
| [`depth_beat_mask.py`](depth_beat_mask.py) | `MiniMaxH3DepthBeatMask` | Composable MoGe-2 Metric Depth + WAV Beat `[F, H, W]` MASK producer (`MiniMaxH3DepthBeatMask`). |
| [`dual_channel_cover.py`](dual_channel_cover.py) | `MiniMaxH3FreezeAudioChannel`, `MiniMaxH3UnfreezeAudioChannel` | Dual-channel audio freeze & Stage-2 unfreeze nodes for 1-pass H3 covers. |
| [`edit_guidance.py`](edit_guidance.py) | `MiniMaxH3PromptEdit`, `MiniMaxH3EditGuider` | Steer a render with an edited copy of its own prompt, with no control vector. |
| [`exact_blocks.py`](exact_blocks.py) | `MiniMaxH3ExactBlocks` | Run named DiT blocks on EXACT attention -- neither sage nor Sol-Attn. |
| [`guide_latent.py`](guide_latent.py) | `MiniMaxH3GuideLatent` | Guide-latent conditioning for MiniMax H3 video and single-frame editing. |
| [`j_lens.py`](j_lens.py) |  | Thin backward-compatibility shim aliasing `steering.xray` (J-Lens X-Ray & WordVector synthesizer). |
| [`keyframe_canvas.py`](keyframe_canvas.py) |  | Resolve an H3 canvas from a keyframe, the way the reference pipeline does. |
| [`lora_branch.py`](lora_branch.py) | `MiniMaxH3LoRABranch` | Apply an H3 LoRA as a separate low-rank branch, so none of it is lost to the int8 grid. |
| [`marker_arms.py`](marker_arms.py) |  | Bench-only marker-corpus arms: bind one to a CLIP, and read back what bound. |
| [`nodes.py`](nodes.py) |  | ComfyUI node registry for ComfyUI-h3-explorations (`H3ExplorationsExtension`). |
| [`part_coverage.py`](part_coverage.py) |  | How much of a tracked subject a part mask covers, frame by frame, and which frames to doubt. |
| [`pipeline_telemetry.py`](pipeline_telemetry.py) |  | What a ComfyUI prompt loaded, moved and spent, end to end, as one JSONL record. |
| [`plate_restore.py`](plate_restore.py) | `MiniMaxH3RestorePlate` | Put the kept parts of a masked latent back between two samplers. |
| [`preflight.py`](preflight.py) | `MiniMaxH3Preflight` | What this render will actually cost, before you queue it. |
| [`prompt_lists.py`](prompt_lists.py) | `MiniMaxH3PromptList`, `MiniMaxH3FillPromptLists` | Prompt lists: fill `__name__` placeholders, one value per use, no repeat before a list is used up. |
| [`provenance.py`](provenance.py) | `MiniMaxH3ProvenanceStamp` | Bench-only: stamp what a render's settings actually RESOLVED to. |
| [`release_references.py`](release_references.py) | `MiniMaxH3ReleaseReferences` | Standalone `MiniMaxH3ReleaseReferences` node and DiT PackedLayout release wrapper. |
| [`resolution.py`](resolution.py) | `MiniMaxH3Resolution` | Pick a MiniMax H3 resolution by shape, and see what it costs before you render. |
| [`sage_attention.py`](sage_attention.py) | `MiniMaxH3SageAttention` | MiniMax H3 SageAttention node. |
| [`sam31_corrections.py`](sam31_corrections.py) | `MiniMaxH3SAM31Corrections` | Corrections for ComfyUI's departures from Meta's SAM 3.1 code, attached as ComfyUI object patches. |
| [`sam3d_body_vith.py`](sam3d_body_vith.py) | `MiniMaxH3SAM3DBodyViTHLoader` | SAM 3D Body's ViT-H release behind core's heads, predictor and renderers. |
| [`sapiens2_parts.py`](sapiens2_parts.py) | `MiniMaxH3Sapiens2Loader`, `MiniMaxH3SubjectParts` | Body parts and a soft matte on one tracked person, from Sapiens2. |
| [`scene_geometry.py`](scene_geometry.py) |  | Unified metric 3D scene geometry core shared across ComfyUI nodes and H3 Studio. |
| [`shot_table.py`](shot_table.py) | `MiniMaxH3SaveShotTable` | A clip's shots as a table a person can review once: who was found in each, who was taken, and why. |
| [`sound_cues.py`](sound_cues.py) | `MiniMaxH3SoundCues` | Zero-file procedural sound-island conditioning (`MiniMaxH3SoundCues`). |
| [`sparse_table.py`](sparse_table.py) |  | Per-head tau tables for the sparse attention node: the format, the loader, the refusals. |
| [`spatial_director.py`](spatial_director.py) | `MiniMaxH3SpatialDirector`, `MiniMaxH3DirectorHUD` | Spatial World Director (`MiniMaxH3SpatialDirector`) & Director HUD Export (`MiniMaxH3DirectorHUD`). |
| [`sprite_trajectory.py`](sprite_trajectory.py) | `MiniMaxH3AppendSpriteTrajectory` | Zero-file 2D kinematic cutout trajectory reference (`MiniMaxH3AppendSpriteTrajectory`). |
| [`steer_attention_hooks.py`](steer_attention_hooks.py) |  | Thin backward-compatibility shim aliasing `steering.hooks` (`auto_1x_kv` & `block_band` hooks). |
| [`step_x0_observer.py`](step_x0_observer.py) | `MiniMaxH3StepX0Observer` | Save each sampling step's x0 prediction to disk, and change nothing. |
| [`substrate.py`](substrate.py) |  | What produced a number: the substrate block, and nothing else. |
| [`surfel_stage.py`](surfel_stage.py) |  | Unified Multi-Layer 2D-Gaussian Surfel Stage Engine (`surfel_stage.py`). |
| [`vae_precision.py`](vae_precision.py) | `MiniMaxH3VAEPrecision` | Split the H3 video VAE's encode precision from its decode precision. |
| [`vendor_config.py`](vendor_config.py) |  | The release's own configuration, vendored, and the readers for it. |

## Other files at the root

| file | what it says |
|---|---|
| [`.gitignore`](.gitignore) | (git ignore rules) |
| [`AGENTS.md`](AGENTS.md) | ComfyUI-h3-explorations |
| [`CHANGELOG.md`](CHANGELOG.md) | Changelog |
| [`CLAUDE.md`](CLAUDE.md) | @AGENTS.md |
| [`LICENSE`](LICENSE) | MIT License |
| [`VISION.md`](VISION.md) | What this repo holds itself to |
| [`body_marks.json`](body_marks.json) | which marked part each vertex of the body rig belongs to, at rest |
| [`h3.env.example`](h3.env.example) | This machine's locations, for bench/ tools, the workflow builder and shells. |
| [`pyproject.toml`](pyproject.toml) | (TOML) |
| [`uv.lock`](uv.lock) | (lock file) |

## Directories

| directory | tracked files | where its index is |
|---|---|---|
| `.claude/` | 2 | [below](#claude) |
| `.gemini/` | 8 | [below](#gemini) |
| `assets/` | 1 | [below](#assets) |
| `bench/` | 652 | [`bench/README.md`](bench/README.md) |
| `changelog.d/` | | [`changelog.d/README.md`](changelog.d/README.md), one file per changelog entry; not listed and not counted |
| `contact_sheets/` | 1 | [below](#contact_sheets) |
| `data/` | 1 | [below](#data) |
| `director/` | 23 | [below](#director) |
| `docs/` | 409 | [`docs/README.md`](docs/README.md), the hand-written LLM wiki router |
| `prompt_bank/` | 529 | [`docs/prompting/prompt_bank.md`](docs/prompting/prompt_bank.md), the prompt catalogue |
| `sparse_tables/` | 1 | [below](#sparse_tables) |
| `standalone/` | 4 | [below](#standalone) |
| `steering/` | 18 | [below](#steering) |
| `vendor/` | 15 | [below](#vendor) |
| `vendor_config/` | 8 | [below](#vendor_config) |
| `vendor_guides/` | 19 | [below](#vendor_guides) |
| `web/` | 4 | [below](#web) |
| `workflows/` | 154 | [`workflows/README.md`](workflows/README.md) |

## .claude/

| file | what it says |
|---|---|
| [`skills/h3-cover/SKILL.md`](.claude/skills/h3-cover/SKILL.md) | Route any music cover, voice/style audio reinterpretation, 1-pass dual-channel unfreeze, or 2-pass AV cover work in this repo -- "make a cover", "have <person> sing <song>", "why does this cover sound like karaoke or off-key", "how should ... |
| [`skills/h3-prompt/SKILL.md`](.claude/skills/h3-prompt/SKILL.md) | Route any work on an H3 prompt in this repo -- "write a prompt", "edit this prompt", "improve this scene", "adapt it", "convert this t2v prompt to ref2va", "why did this render badly", "is this prompt correct", "what should the speaker ... |

## .gemini/

| file | what it says |
|---|---|
| [`skills/masked-v2v-audit/SKILL.md`](.gemini/skills/masked-v2v-audit/SKILL.md) | Upstream data-dependency, statistical outlier, frame-alignment, and visual verification workflow for H3 masked V2V pipelines. Invoke when auditing upstream inputs before queuing renders or remakes, or when debugging unexpected behavior ... |
| [`skills/video-understanding/SKILL.md`](.gemini/skills/video-understanding/SKILL.md) | Route video, image, and audio inspection in this repo with a strict Native-First Gate inside the Antigravity (agy) harness — always using built-in read_file (.1fps.<first>-<last>.mp4, <100 MB 24 fps .mp4, .png/.jpg) and local $PY ... |
| [`skills/video-understanding/references/audio_and_transcription.md`](.gemini/skills/video-understanding/references/audio_and_transcription.md) | Path 4: Audio & Active-Speaker Transcription (`gemini_media.py transcribe-spans` & `gemini-api transcribe`) |
| [`skills/video-understanding/references/image_agentic_zoom.md`](.gemini/skills/video-understanding/references/image_agentic_zoom.md) | Path 3B: Agentic Vision (`code_execution` Zoom-and-Inspect) & Per-Item `media_resolution` |
| [`skills/video-understanding/references/image_boxes_and_masks.md`](.gemini/skills/video-understanding/references/image_boxes_and_masks.md) | Path 3A: Image Understanding — 2D Bounding Boxes, Polygon Segmentation & SAM 3.1 Integration |
| [`skills/video-understanding/references/video_agentic.md`](.gemini/skills/video-understanding/references/video_agentic.md) | Path 2B: Opt-In Agentic Video Understanding & Multi-Video Mixing |
| [`skills/video-understanding/references/video_static_and_slicing.md`](.gemini/skills/video-understanding/references/video_static_and_slicing.md) | Path 2A: Static Video Processing, Frame-Span Slicing, and File Input Methods |
| [`skills/video-understanding/scripts/gemini_media.py`](.gemini/skills/video-understanding/scripts/gemini_media.py) | Deterministic CLI helper for `.gemini/skills/video-understanding/`. |

## assets/

| file | what it says |
|---|---|
| [`banner.jpg`](assets/banner.jpg) | (image) |

## contact_sheets/

| file | what it says |
|---|---|
| [`AGENTS.md`](contact_sheets/AGENTS.md) | contact_sheets/: the frames of each input video, made once and kept |

## data/

| file | what it says |
|---|---|
| [`AGENTS.md`](data/AGENTS.md) | data/: untracked working data |

## director/

| file | what it says |
|---|---|
| [`AGENTS.md`](director/AGENTS.md) | director/: the Spatial Director |
| [`ROADMAP.md`](director/ROADMAP.md) | Spatial Director: Current-to-Vision Gap Analysis & Roadmap |
| [`VISION.md`](director/VISION.md) | Spatial Director Vision |
| [`__init__.py`](director/__init__.py) | Interactive Spatial Director desktop web app backend, compiler, and ComfyUI routes. |
| [`compiler.py`](director/compiler.py) | Runtime workflow compiler for Interactive Spatial Director. |
| [`graph_builder.py`](director/graph_builder.py) | Structured ComfyUI graph builder and pipeline wiring helpers for Spatial Director. |
| [`media.py`](director/media.py) | Media decoding, mask rasterization, cutout cropping, VLM reticles, and A\|B metrics. |
| [`routes.py`](director/routes.py) | ComfyUI cleanup route extension for Interactive Spatial Director (`/h3_spatial_director/forget`). |
| [`server.py`](director/server.py) | Standalone backend HTTP + WebSocket server for Interactive Spatial Director. |
| [`static/docs.css`](director/static/docs.css) | H3 Documentation & Tutorial Hub — Strict Light Mode Reader */ |
| [`static/docs.html`](director/static/docs.html) | <!doctype html> |
| [`static/icon.svg`](director/static/icon.svg) | <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 180 180"> |
| [`static/index.html`](director/static/index.html) | <!doctype html> |
| [`static/js/ab_compare.js`](director/static/js/ab_compare.js) | Same-Seed A\|B Split Wipe & Export Controller (`ab_compare.js`). |
| [`static/js/app.js`](director/static/js/app.js) | Interactive Spatial Director — Main Controller (`app.js`). |
| [`static/js/docs_viewer.js`](director/static/js/docs_viewer.js) | Interactive Documentation & Progressive Tutorial Hub (`docs_viewer.js`). |
| [`static/js/foley_synth.js`](director/static/js/foley_synth.js) | Parametric WebAudio Foley Synthesizer (`foley_synth.js`). |
| [`static/js/sequencer.js`](director/static/js/sequencer.js) | Interactive 3-Lane Keyframe Sequencer (`sequencer.js`). |
| [`static/js/stage.js`](director/static/js/stage.js) | Sliderless Interactive 7:4 Stage Canvas & Masked Latent Preview Compositor (`stage.js`). |
| [`static/js/takes_ui.js`](director/static/js/takes_ui.js) | Interactive Spatial Director — Takes Ledger, Lineage Chaining & Audio Re-Dub (`takes_ui.js`). |
| [`static/js/ws_client.js`](director/static/js/ws_client.js) | ComfyUI / Spatial Director WebSocket Client (`ws_client.js`). |
| [`static/style.css`](director/static/style.css) | Interactive Spatial Director — Strict Light Mode Scene-First Studio */ |
| [`store.py`](director/store.py) | Session storage, lineage extraction, and portable `.director.json` recipe helpers. |

## sparse_tables/

| file | what it says |
|---|---|
| [`README.md`](sparse_tables/README.md) | Sparse attention tables |

## standalone/

| file | what it says |
|---|---|
| [`h3_quant/README.md`](standalone/h3_quant/README.md) | ComfyUI-H3-Quant |
| [`h3_quant/__init__.py`](standalone/h3_quant/__init__.py) | ComfyUI custom node: MiniMax H3 channel balance for INT8 attention. Off by default. |
| [`h3_quant/channel_balance.py`](standalone/h3_quant/channel_balance.py) | Rebalance q/k channels before INT8 attention on the blocks whose K-norm is lopsided. |
| [`h3_quant/check_h3_loud_blocks.py`](standalone/h3_quant/check_h3_loud_blocks.py) | Which blocks of an H3 checkpoint have lopsided K-norm weights. No GPU, no ComfyUI. |

## steering/

| file | what it says |
|---|---|
| [`__init__.py`](steering/__init__.py) | MiniMax H3 clean-slate `steering` package (`10` focused modules + Sound-Mixer compiler). |
| [`constants.py`](steering/constants.py) | Canonical dimensions, math constants, bus/regime enums, and checkpoint tables for `steering/`. |
| [`data.py`](steering/data.py) | Contrastive pair TOML loader (`[vector]`, `[[pair]]`, `[[hold]]`, `[routing]`, `[provenance]`), differing-span validator, Markdown converter, and Gates A/B/C/D + setting-leak linter. |
| [`encode.py`](steering/encode.py) | LoRA-aware Qwen3-VL L49 + `TokenRefiner` encoding, media-pair geometry alignment, and single-pass `encode_pair_set` helpers. |
| [`extract.py`](steering/extract.py) | CPU `< 50 ms` contrastive extraction, Pole-A erasure SVD, statistical quality metrics, and `.safetensors` I/O (`unit_mean=False` default). |
| [`hooks.py`](steering/hooks.py) | Compiler-safe attention-hook runtime (`auto_1x_kv` stream split, `block_band`, and seam helpers). |
| [`legacy_nodes.py`](steering/legacy_nodes.py) | Thin Option-B compatibility wrappers for legacy & companion ComfyUI nodes (`MiniMaxH3ApplyControlVectors`, `MiniMaxH3MakeControlVector`, `MiniMaxH3LoadControlVector`, `MiniMaxH3LayerNormMatch`) preserving zero `node_id_manifest.json` diff ... |
| [`live_policy.py`](steering/live_policy.py) | Beat 3B Closed-Loop Self-Steering (`H3LivePolicy`) & Zero-Coordinate Self-Masked Routing (`MiniMaxH3SelfMaskRouter`). |
| [`lse_surgery.py`](steering/lse_surgery.py) | Shared positive-convex LSE attention surgery for MiniMax H3 DiT (`ARTIC_9` & `±log(m)` clause knobs). |
| [`math_ops.py`](steering/math_ops.py) | Pure float64/float32 tensor math helpers shared across v3 extraction, holds, and Pole-A erasure. |
| [`midlayer.py`](steering/midlayer.py) | Mid-layer Qwen3-VL (`L15..L36`) residual steering for MiniMax H3 (Image, T2VA, FL2VA, Ref2VA). |
| [`mixer.py`](steering/mixer.py) | Unified Sound-Mixer runtime compiler (`MixerCompiler`) for H3 control vectors. |
| [`nodes.py`](steering/nodes.py) | Primary ComfyUI steering nodes (`MiniMaxH3Steer`, `MiniMaxH3ReleaseReferences`, `MiniMaxH3WordVector`, `MiniMaxH3MakeMediaControlVector`) and runtime model wrapper. |
| [`query_router.py`](steering/query_router.py) | Standalone `1x` Cross-Modal Query Router (`MiniMaxH3QueryRouter`, Step 1 / v1). |
| [`recipes.py`](steering/recipes.py) | Ragged 4-channel modular steering & recipe resolver (`H3Module` -> `ResolvedH3Patch`). |
| [`runtime.py`](steering/runtime.py) | Point C post-refiner prelude math: `h_bar` centering, `peer_ros=True` orthogonalization, clamped `[0, 1]` union SVD, smooth `95.5 -> 98.5` RMS knee, and `s = 0` exact identity. |
| [`spatial_query_router.py`](steering/spatial_query_router.py) | Standalone `1x` Spatial Visual Query Router (`MiniMaxH3SpatialQueryRouter`). |
| [`xray.py`](steering/xray.py) | Compact Jacobian Lens (`X-Ray` / `J-Lens`) and `Model2Vec` lexicon readout & synthesis on CPU. |

## vendor/

| file | what it says |
|---|---|
| [`README.md`](vendor/README.md) | vendor/: third-party code and text under their own licences |
| [`mel_band_roformer/LICENSE`](vendor/mel_band_roformer/LICENSE) | MIT License (mel_band_roformer.py, bs_roformer.py — Phil Wang / lucidrains, KimberleyJensen) |
| [`mel_band_roformer/README.md`](vendor/mel_band_roformer/README.md) | vendor/mel_band_roformer: Standalone Mel-Band RoFormer & BS-RoFormer PyTorch Models |
| [`mel_band_roformer/__init__.py`](vendor/mel_band_roformer/__init__.py) | Vendored Mel-Band RoFormer and BS-RoFormer PyTorch architectures (MIT) + NumPy Mel filterbank (ISC). |
| [`mel_band_roformer/bs_roformer.py`](vendor/mel_band_roformer/bs_roformer.py) | Checkpoint-compatible BS-RoFormer inference, sharing the Mel model's layers. |
| [`mel_band_roformer/mel_band_roformer.py`](vendor/mel_band_roformer/mel_band_roformer.py) | (no docstring) |
| [`mel_band_roformer/mel_converter.py`](vendor/mel_band_roformer/mel_converter.py) | (no docstring) |
| [`meta_moge2/LICENSE`](vendor/meta_moge2/LICENSE) | FAIR Noncommercial Research License |
| [`meta_moge2/README.md`](vendor/meta_moge2/README.md) | vendor/meta_moge2: HyDen MoGe-2 metric-point loader and geometry |
| [`meta_moge2/hyden_moge2.py`](vendor/meta_moge2/hyden_moge2.py) | HyDen MoGe-2 (DINOv2 ViT-L/14 + MobileNetV2 CNN_Large) metric 3D point and depth model. |
| [`meta_sapiens2/LICENSE.md`](vendor/meta_sapiens2/LICENSE.md) | Sapiens2 License |
| [`meta_sapiens2/README.md`](vendor/meta_sapiens2/README.md) | vendor/meta_sapiens2: Meta's names for the Sapiens2 models' points and classes |
| [`meta_sapiens2/pose_keypoints308.json`](vendor/meta_sapiens2/pose_keypoints308.json) | Meta's names for the Sapiens2 pose model's points, in the checkpoint's order, with each name's left-right partner |
| [`meta_sapiens2/seg_classes29.json`](vendor/meta_sapiens2/seg_classes29.json) | Meta's names and preview colours for the Sapiens2 segmentation model's classes, by index |
| [`rebuild_kernel.sh`](vendor/rebuild_kernel.sh) | Rebuild and install comfy_kitchen's Sol-Attn kernel from a source checkout. |

## vendor_config/

| file | what it says |
|---|---|
| [`fl2va_model_index.json`](vendor_config/fl2va_model_index.json) | (JSON, an object; it carries no description) |
| [`fl2va_transformer_config.json`](vendor_config/fl2va_transformer_config.json) | (JSON, an object; it carries no description) |
| [`preprocessor_config.json`](vendor_config/preprocessor_config.json) | (JSON, an object; it carries no description) |
| [`ref2va_model_index.json`](vendor_config/ref2va_model_index.json) | (JSON, an object; it carries no description) |
| [`ref2va_transformer_config.json`](vendor_config/ref2va_transformer_config.json) | (JSON, an object; it carries no description) |
| [`sha256.json`](vendor_config/sha256.json) | (JSON, an object; it carries no description) |
| [`tokenizer_config.json`](vendor_config/tokenizer_config.json) | (JSON, an object; it carries no description) |
| [`video_preprocessor_config.json`](vendor_config/video_preprocessor_config.json) | (JSON, an object; it carries no description) |

## vendor_guides/

| file | what it says |
|---|---|
| [`README.md`](vendor_guides/README.md) | The vendor's two prompt-writing guides, verbatim |
| [`base_en.md`](vendor_guides/base_en.md) | Video Prompt Writing Guide (T2VA / I2VA / FL2VA / L2VA) |
| [`h3_image/LICENSE`](vendor_guides/h3_image/LICENSE) | MiniMax-H3-Image COMMUNITY LICENSE AGREEMENT |
| [`h3_image/README.md`](vendor_guides/h3_image/README.md) | MiniMax-H3-Image-PE |
| [`h3_image/examples/instruction.edit.txt`](vendor_guides/h3_image/examples/instruction.edit.txt) | Take the over-ear headphones off the man on the left and fill in his hair where the band flattened it. Have both hosts lean toward each other and fist-bump directly above the "MONEY TALKS" desk sign, knuckles touching, elbows lifted off ... |
| [`h3_image/examples/instruction.t2i.txt`](vendor_guides/h3_image/examples/instruction.t2i.txt) | A rustic, overhead shot of a farm-to-table feast, showcasing a variety of colorful, seasonal vegetables, artisanal cheeses, and freshly baked bread on a weathered wooden table. |
| [`h3_image/examples/prompt.edit.txt`](vendor_guides/h3_image/examples/prompt.edit.txt) | The dark, warmly lit podcast studio photograph of two hosts behind a wooden desk in <Picture 1> is <Subject 1>. <Subject 1> is mostly preserved: the large "EP. 47" title in the top right corner, the dark textured wall, the wooden shelves ... |
| [`h3_image/examples/request.t2i.json`](vendor_guides/h3_image/examples/request.t2i.json) | (JSON, an object; it carries no description) |
| [`h3_image/examples/revised_prompt.edit.txt`](vendor_guides/h3_image/examples/revised_prompt.edit.txt) | The man on the left in a dark sweater and wristwatch in <Picture 1> is <Subject 1>. The woman on the right in a beige sweater and hoop earrings in <Picture 1> is <Subject 2>. The pair of black microphones on stands in front of the hosts in ... |
| [`h3_image/examples/revised_prompt.t2i.txt`](vendor_guides/h3_image/examples/revised_prompt.t2i.txt) | The image is an overhead, top-down photograph of a rustic farm-to-table feast spread across a weathered, dark brown wooden table with visible grain, knots, and a worn finish. In the center, a large woven basket holds a freshly baked rustic ... |
| [`h3_image/examples/revised_size.edit.txt`](vendor_guides/h3_image/examples/revised_size.edit.txt) | 4096x4096 |
| [`h3_image/examples/revised_size.t2i.txt`](vendor_guides/h3_image/examples/revised_size.t2i.txt) | 4736x3552 |
| [`h3_image/prompt/edit/task_prompt.txt`](vendor_guides/h3_image/prompt/edit/task_prompt.txt) | You are an expert at enhancing a short image-editing instruction into a rich, vivid, reference-conditioned description of the intended finished target image. |
| [`h3_image/prompt/manifest.json`](vendor_guides/h3_image/prompt/manifest.json) | (JSON, an object; it carries no description) |
| [`h3_image/prompt/t2i/request_params.json`](vendor_guides/h3_image/prompt/t2i/request_params.json) | (JSON, an object; it carries no description) |
| [`h3_image/prompt/t2i/system_prompt.txt`](vendor_guides/h3_image/prompt/t2i/system_prompt.txt) | Reason in the thinking section first. The visible final content must be exactly one JSON object with exactly two keys: expanded_caption and aspect_ratio. Every ASCII double quotation mark used as caption content inside expanded_caption ... |
| [`h3_image/prompt/t2i/task_prompt.txt`](vendor_guides/h3_image/prompt/t2i/task_prompt.txt) | You are a caption-expansion and canvas-selection model for still-image |
| [`ref_en.md`](vendor_guides/ref_en.md) | Full-Reference Mode Rewrite Output Format Guide |
| [`sha256.json`](vendor_guides/sha256.json) | (JSON, an object; it carries no description) |

## web/

| file | what it says |
|---|---|
| [`h3_auto_edit_heylook.js`](web/h3_auto_edit_heylook.js) | import { app } from "../../scripts/app.js"; |
| [`h3_heylook_shared.js`](web/h3_heylook_shared.js) | Shared catalog & widget autofill helpers for H3 Heylook ComfyUI nodes. |
| [`h3_image_heylook.js`](web/h3_image_heylook.js) | import { app } from "../../scripts/app.js"; |
| [`h3_spatial_director.js`](web/h3_spatial_director.js) | MiniMax H3 Spatial World Director — Interactive ComfyUI Stage Extension |

</details>
<!-- END:generated-index -->

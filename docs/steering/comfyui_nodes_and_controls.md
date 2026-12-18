# ComfyUI Nodes, Field Masks, Step Windows, and Reference Controls

Last updated: 2026-11-21 (promoted `MiniMaxH3Steer.mode = "add_norm_matched_erasure"` to default with optional `erasure.mu_a` dataset centering for `vision_tokens` and composite `erasure.{mu_d,vr,diag}` preservation in `sculpt`/`j_lens`; `MiniMaxH3PromptExpander.ref_end_percent` wired to `ReleaseReferences`, split-cached desktop `r2v` workflows, `MiniMaxH3Steer.edit_pass`, masked `EditGuider` vector painting / Split-World, `MiniMaxH3SpatialDirector`, and `MiniMaxH3DirectorHUD`).

[`control_vector_nodes.py`](../../control_vector_nodes.py) registers the composable ComfyUI V3 steering & reference-release nodes under `model/conditioning/minimax` (plus the legacy 18-input `MiniMaxH3ApplyControlVectors` under `model/conditioning/minimax/legacy` with `is_deprecated = True` for saved PNGs and API graphs) and automatically registers `<ComfyUI>/models/control_vectors/` in `folder_paths`.

![Runtime steering, field masks, and step windows](assets/runtime_steering_and_masks.svg)

---

## 1. The node suite at a glance

### Composable canvas nodes (`model/conditioning/minimax`)

| Node | Inputs -> Outputs | Role |
|---|---|---|
| **`MiniMaxH3Steer`** | `MODEL[, custom_vector, hold_vector] -> MODEL` | **Everyday runtime steering node.** Picks a deduplicated `vector` stem (auto-resolving `fl2va` / `ref2va` and LoRA siblings at run time) or accepts a `custom_vector` wire (`MINIMAX_H3_CONTROL_VECTOR`), applies `strength` in `mode` (`add_norm_matched_erasure` default, `add_norm_matched`, `add`, or `project_out`) onto `target` or ticked `fields` across `[start_percent, end_percent)`, isolates `streams` (`both`, `video_only`, `audio_only`), targets `edit_pass` (`both`, `edited_only`, `original_only`) when paired with `MiniMaxH3EditGuider`, and scrubs side effects via `hold_words` or a wired `hold_vector`. Chain multiple `MiniMaxH3Steer` nodes to stack vectors in `float64`. |
| **`MiniMaxH3WordVector`** | `[, hold_vector] -> H3ControlVector` | **Zero-file `< 2 ms` CPU J-Lens word synthesizer.** Builds a family-agnostic word vector handle from `words`, `against_words` (including `@prompt_subject`), `hold_words`, and `hold_alpha`. Wire into `MiniMaxH3Steer.custom_vector` to steer or `MiniMaxH3Steer.hold_vector` to protect a concept. |
| **`MiniMaxH3LoadControlVector`** | `[, hold_vector] -> H3ControlVector` | **Saved vector stem loader.** Emits a family-agnostic `H3ControlVector` handle from `models/control_vectors/` (with optional `hold_words` / `hold_vector`) so a saved vector can be wired into `MiniMaxH3Steer.hold_vector` (replacing fragile 2-node `mode = "hold"` chains) or `custom_vector`. |
| **`MiniMaxH3ReleaseReferences`** | `MODEL -> MODEL` | **Standalone visual & audio guide/reference release node** (`end_percent = 1.0`, `clean_level = 0.999`, `audio_end_percent = 1.0`, `audio_clean_level = 1.0`). Controls when clean 3D Video VAE visual segments (`ref_img` / `cond`) and timeline audio-guide islands (`cond_audio`, preserving `<Audio N>` `ref_audio` speaker rows) drop from `PackedLayout`, and how cleanly they are held (`MiniMaxH3PromptExpander.ref_end_percent` on output slot 4 wires directly to `end_percent` in `h3_image_ref_plus_text_to_video_pika_prompt_expander_api.json`). Independent of control vectors: works on plain prompts, `MiniMaxH3EditGuider`, and `MiniMaxH3Steer` alike. |
| **`MiniMaxH3MakeControlVector`** | `MODEL, CLIP[, H3EncodedReferences] -> vector_name, report, control_vector` | In-graph builder. Runs the exact same [`encode_pair_set`](../../control_vector_nodes.py) + [`pool_pair_set`](../../control_vectors.py) pipeline as CLI `build` and `make` (verified bitwise `torch.equal = True` across `vector.post_refiner`, `vector.encoder`, and `holds.post_refiner`). Accepts either a `pair_file` `.toml` or inline `words = "pole_a -> pole_b"` + `target_prompt` (`words` overrides `pair_file` when non-empty), and outputs `control_vector` (`H3ControlVector`) so a newly built vector wires directly into `MiniMaxH3Steer.custom_vector` in the same run. |
| **`MiniMaxH3MakeMediaControlVector`** | `MODEL, CLIP, IMAGE_A, IMAGE_B -> vector_name, report, control_vector` | In-graph image-pair builder (`B - A` between two `<Picture 1>` image batches snapped to an identical 32-px M-RoPE grid under `scene_prompt`; defaults to `pooling = "scene_text"`, `short_edge = 512`; selecting `pooling = "vision_tokens"` emits dataset-centered `erasure.mu_a` via `build_spatial_vision_erasure`), also emitting a direct `control_vector` wire. |
| **`MiniMaxH3LayerNormMatch`** | `CONDITIONING[, reference_CONDITIONING] -> CONDITIONING` | Diagnostic utility for `CLIPSetLastLayer` probes: rescales tag-`1` text rows (excluding sink row `0`) so their median L2 norm matches layer-50 `reference_conditioning` or `target_median_row_norm`. |

### Encoder steering node (`CLIP` wire, registered in [`steering/midlayer.py`](../../steering/midlayer.py))

| Node | Inputs -> Outputs | Role |
|---|---|---|
| **`MiniMaxH3SteerEncoder`** | `CLIP -> CLIP, info` | **Universal mid-layer concept steering (Steering v3, `2026-12-17`).** Picks a `vector` stem from `models/control_vectors/midlayer/` and steers the encoder's mid-layers at `strength` on the rows chosen by `target`, inside `start_layer..end_layer`, with `protect_dialogue`. v3 appended two optional inputs at the end of the schema: `layer_weighting` and `erasure_strength`. Defaults: `h3_rules.py::MIDLAYER_STEER_DEFAULTS`. Chain several on the `CLIP` wire to stack concepts. Everything below this section (modes, field masks, step windows, streams) describes the `MODEL`-wire nodes and does not apply to this one. Page: [`encoder_steering_v3_and_recipes.md`](encoder_steering_v3_and_recipes.md). |

### Legacy all-in-one node (`model/conditioning/minimax/legacy`, `is_deprecated = True`)

| Node | Inputs -> Outputs | Role |
|---|---|---|
| **`MiniMaxH3ApplyControlVectors`** | `MODEL -> MODEL` | Kept with all 18 original inputs in exact positional order (`is_deprecated = True`) so older saved clip PNGs and historical API graphs still load and execute unchanged while hiding the 18-widget monolith from ComfyUI's search menu. All shipped `*_control_vector_api.json` workflows and `workflows/build_workflows.py` now wire `MiniMaxH3Steer` and `MiniMaxH3ReleaseReferences` (`74f0b0bf`). |

---

## 2. Modes, strength units, and hold wires (`MiniMaxH3Steer` & `MiniMaxH3ApplyControlVectors`)

All `MiniMaxH3Steer` (and legacy `MiniMaxH3ApplyControlVectors`) nodes chained on a `MODEL` share the same underlying `attach_control_vector` engine and execute inside a single `float64` loop over the active row mask `M`:

| `mode` | Availability | Formula on masked rows $\mathbf{r} \in \mathbb{R}^{5376}$ | Typical `strength` | When to use |
|---|---|---|---|---|
| `add_norm_matched` *(legacy default / 1D fallback)* | `Steer` & legacy | $\mathbf{r} \leftarrow \mathbf{r} + s \cdot 67.5 \cdot \frac{\mathbf{v}}{\|\mathbf{v}\|_2}$ | `0.75 .. 2.25` (`1.0` = `67.5` L2 shift, ~25% of median token norm `~268`) | **Default on legacy `ApplyControlVectors` and automatic 1D fallback** when a vector lacks `erasure.{mu_d,vr,diag}`, when `strength <= 0`, or across cross-family `h3_image` auto-projection. Makes `strength = 1.0` comparable across `diff_span`, `scene_text`, `make-media`, and J-Lens `words` regardless of raw pair norm. |
| `add_norm_matched_erasure` *(Steer default)* | `Steer`, `grade`, `sculpt` | $\Delta\mathbf{R} = s\hat{\mu}_d - \operatorname{clip}(s, 0, 1)\,\beta_{\text{cap}}(\mathbf{R}_{\text{base}} - \bar{\mathbf{r}}) V_r^\top \operatorname{diag}(g) V_r$, RMS-normalized to $|s|\cdot 67.5$ | `1.0 .. 1.5` (`1.5` verified across `5/5` stills, `192f` AV, `P-H3-Image`, and native `MiniMax-H3-Image` `noir`; dial subtle look utilities such as `de_llm_slop` or a third competing `scene_only` slider down to `0.6..0.8` when stacking 3+ visual vectors) | **Default on `MiniMaxH3Steer` (`h3_rules.STEER_DEFAULTS["mode"]`).** Handles both 1D-friendly and multi-facet concepts needing Pole-A removal (`noir`, `claymation_stopmotion`, `charcoal_sketch_animated`) using embedded/composed `float32` `erasure.{mu_d,vr,diag}` (plus optional `erasure.mu_a` dataset centering for `vision_tokens`, preserved through `sculpt` and `j_lens` via `compose_erasure_payload`). Uses CPU-resident tensors centered per batch item on unsteered `base_rows64`, preserves exact `s = 0` identity, falls back cleanly to 1D `add_norm_matched` for `s <= 0` or missing/incompatible payloads, guards `M <= 1`, skips cross-family `h3_image` auto-projection, and scrubs the full `[M, D]` shift cleanly for `hold_vector` / `hold_words`. *(Note from Phase 3 `Exp 1`: summing `3+` competing heavy visual sliders on `scene_only` dilutes monochrome saturation.)* |
| `add` | `Steer` & legacy | $\mathbf{r} \leftarrow \mathbf{r} + s \cdot \mathbf{v}$ | `0.5 .. 1.5` (depends on vector's `raw_norm`) | Reproducing raw mean-pair-difference units (`1.0` = exact `B - A` shift measured during build). |
| `project_out` | `Steer` & legacy | $\mathbf{r} \leftarrow \mathbf{r} - s \frac{\mathbf{r} \cdot \mathbf{v}}{\|\mathbf{v}\|_2^2} \mathbf{v}$ | `1.0` | Removes $\mathbf{v}$ directly from the **base prompt's own tokens** $\mathbf{r}$. |
| `hold` *(via `hold_vector` wire on `Steer`, or `mode = "hold"` on legacy)* | `Steer.hold_vector` & legacy | $\Delta\mathbf{r} \leftarrow \Delta\mathbf{r} - \alpha (\Delta\mathbf{r} \cdot \hat{\mathbf{u}})\hat{\mathbf{u}}$ ($\alpha \in [0, 2]$) | `hold_alpha = 1.0` (`0.5` for partial scrub) | Removes nuisance vector $\hat{\mathbf{u}}$ from the **accumulated additive steering delta** $\Delta\mathbf{r}$ on the same target rows without stripping concepts already written in the base prompt (`Arm 58`: `cursed_cctv` + `hold(chaos_panic)`). On `MiniMaxH3Steer`, wiring `hold_vector` automatically inherits the node's `target`/`fields` and `[start_percent, end_percent)` so a dangling or mismatched `hold` is impossible. |
| `amplify` | Legacy only | $\mathbf{r} \leftarrow \mathbf{r} + s \frac{\mathbf{r} \cdot \mathbf{v}}{\|\mathbf{v}\|_2^2} \mathbf{v}$ | `0.5 .. 1.5` | Boosts `v` in proportion to how strongly each token already aligns with `v`. |

- **Stem deduplication & lenient recipe defaults (`allow_recipe_mismatch = True` default)**: `fl2va` and `ref2va` post-refiner spaces are nearly parallel (`cos ≈ 0.994` on identical text on both base `loras=[]` and Pika `SVD995`; `0.980` base / `0.989` Pika median across `54` contrast vectors; `J_ref` `0.9935`), whereas `MiniMax-H3-Image` (`h3_image`) is rotated away (`cos ≈ 0.577–0.586` identical-text, `0.214` base contrast, `0.7428` `J_ref`) and LoRAs inside `TokenRefiner` rotate `vector.post_refiner`. `MiniMaxH3Steer` and `MiniMaxH3LoadControlVector` collapse `<stem>__<family>__<pooling>[__lora_<hash>].safetensors` into clean `<stem>` entries in the dropdown, resolve native `{fl2va, ref2va, h3_image}` + LoRA siblings at run time (`_vector_file_fingerprint` tracks `fl2va`, `ref2va`, and `h3_image` file stats for cache invalidation), and `check_vector_compatibility` warns and applies by default across `{fl2va, ref2va}` and checkpoint/LoRA differences — refusing mismatched recipes only when `allow_recipe_mismatch=False` is explicitly passed, while always refusing raw `h3_image` / `fasth3` post-refiner family mismatches (auto-projecting `vector.encoder` only when no native `h3_image` build exists; shipped `MiniMax-H3-Image` steering workflows live in `workflows/image/h3_image_{t2i,edit}_control_vector_api.json`).

---

## 3. Targeting parts of an H3 prompt: `target` / `mask` and `fields`

Every structured H3 prompt is parsed by [`h3_spans.py`](../../h3_spans.py) so structural tokens are **never** corrupted by default:
- Tag-`0` vision tokens (`<Picture N>`, `<Video N>`),
- Spoken dialogue inside `<d>...</d>` and speaker tags `(S1)`,
- Reference tags (`<Subject N>`, `<Picture N>`, `<Video N>`, `<Audio N>`), `[Shot N]` markers, `<0.0 seconds>` timestamps, Part One keyframe alignment lines, and section headers (`summary:`, `subject_definitions:`, etc.).

You can choose which prose sections receive the vector using either the **`target`** dropdown (`mask` on legacy `MiniMaxH3ApplyControlVectors`) or the **`fields`** multi-select (`io.MultiCombo`, placed directly below `target` on `MiniMaxH3Steer`):

### A. Lever presets (`MiniMaxH3Steer.target` / `MiniMaxH3ApplyControlVectors.mask` when `fields` is empty)

| `target` (`mask`) | Prose sections steered | Notes & fallback behavior |
|---|---|---|
| `scene_only` *(default)* | All visual scene prose (`look_only \| description_only`: `subject_definitions:`, `summary:`, and `integrated_multimodal_description:` / `detailed_description:`) | Leaves `retention_analysis:` preservation contracts, audio sections (`overall_soundscape:`, `non_diegetic_music:`), dialogue, tags, and vision rows untouched by default so high-strength vectors never scramble `fully_preserved` / `partially_preserved` instructions. On sectionless prompts routed through our conditioning nodes (`P-H3-Image` prose or 1-line guide-edit sentences), falls back cleanly to all non-tag scene prose (`_h3_steerable_scene_mask`). |
| `description_only` | Action & environment prose inside `detailed_description:` (`ref2va`) or `integrated_multimodal_description:` (`t2va`/`fl2va`) | **Best choice on `ref2va` when grading the room/lighting (`film_16mm_1974`, `noir`) while keeping `<Subject 1>` untouched.** |
| `look_only` | `subject_definitions:` and `summary:` | Leaves `retention_analysis:` preservation contracts unsteered; falls back to `description_only` on 3-field `t2va`/`fl2va` prompts that lack `ref2va` headers. |
| `soundscape_only` | `overall_soundscape:`, non-`N/A` `non_diegetic_music:`, and `<Audio N>:` lines | **Mandatory for audio/vocal vectors** (`reverb_cathedral`, `pyro_klaxon_audio`, `operatic_bellow`, `whisper_asmr`); under `scene_only`, `0` audio rows would be steered! |
| `after_dialogue` | Visual prose rows occurring after the final `</d>` | Useful when spoken lines sit early and you only want late reaction beats steered. |
| `non_vision` | Every tag-`1` text row (including headers/dialogue/`retention_analysis:`), excluding tag-`0` vision rows | **Required when conditioning comes from a ComfyUI core node that attaches no `h3_span_masks`** (such as core's `MiniMaxH3ImageConditioning` or `MiniMaxH3ReferenceToVideo` with no `prompt` override on legacy `Apply`). |
| `all_rows` *(legacy `Apply` / CLI only)* | Every row in `context`, including tag-`0` vision tokens | Diagnostic ablation only; steering vision rows degrades `<Picture 1>` likeness (omitted from `MiniMaxH3Steer.target`). |

### B. Exact single-field and multi-field targeting (`fields` multi-select)

- **One or more fields via `fields` (`io.MultiCombo` on `MiniMaxH3Steer` and legacy `Apply`)**: tick any combination of `subject_definitions`, `summary`, `retention_analysis`, `description`, `overall_soundscape`, `non_diegetic_music`.
  - Note that `retention_analysis` is **excluded** from the default preset levers (`scene_only`, `look_only`, `soundscape_only`) so preservation markers stay clean, but ticking `retention_analysis` in `fields` explicitly steers it whenever you want to test it directly.
  - When **any** item in `fields` is ticked, it overrides `target` / `mask` (`fields_mask(["description", "overall_soundscape"])` -> `"description+overall_soundscape"`) and logs the active field mask. Unlike `look_only`, ticked fields **never fall back**: if the prompt lacks that header or its value is `N/A`, `0` rows are added for that field and ComfyUI logs a warning if the total is `0`.
  - In raw ComfyUI `_api.json` workflows, `io.MultiCombo` serializes as `{"__value__": ["description", "overall_soundscape"]}` (and on the CLI `inspect` / `grade`, pass `--mask description_only+overall_soundscape` or a single field name such as `--mask subject_definitions`).
  - *(Legacy note: `MiniMaxH3ApplyControlVectors.mask` still retains the five single-field strings `subject_definitions`, `summary`, `retention_analysis`, `overall_soundscape`, `non_diegetic_music` for older graphs; `MiniMaxH3Steer` removes that duplication so `target` holds only the 6 preset levers and `fields` holds individual prompt fields.)*

### What our 2026-11-11 field-targeting renders proved on `ref2va`
On the 6-field diner `ref2va` shot (`s730451892`), we swept `film_16mm_1974` and subject/wardrobe vectors across individual fields:
1. **Putting a film/style vector on `subject_definitions` (or `look_only`) does NOT restyle `<Subject 1>`**—because `<Subject 1>`'s appearance is anchored by `<Picture 1>`'s vision tokens and reference VAE latents, while room/lighting strokes live in `detailed_description:`.
2. **Putting `film_16mm_1974` on `description_only` grades the diner, window light, and table surfaces into 1974 16mm stock while keeping `<Subject 1>` clean.**
3. **Putting a subject-clothing vector on `subject_definitions` alone** did nothing when `subject_definitions:` named no baseline clothes (`"<Subject 1>: A woman from <Picture 1>."`), and produced a cream blouse at `strength >= 2.0` once baseline clothes (`"wearing a plain black knit sweater and blue jeans"`) were written into `subject_definitions:`—whereas [`MiniMaxH3EditGuider`](../edit_guidance.md) hit the exact rust-orange blouse and flared jeans cleanly.

---

## 4. Step windows (`start_percent`, `end_percent`) and fixing high-strength face tint

`MiniMaxH3Steer` (and `MiniMaxH3ReleaseReferences` / legacy `MiniMaxH3ApplyControlVectors`) checks step progress using the exact same half-open test as `MiniMaxH3Sol`:
$$\text{start\_percent} \le \frac{\text{step\_idx}}{N_{\text{steps}}} < \text{end\_percent}$$

On **6-step Pika** (`step_idx = 0, 1, 2, 3, 4, 5`; ratios `0.000, 0.167, 0.333, 0.500, 0.667, 0.833`):

| `end_percent` (with `start_percent = 0.0`) | Active steps (`step_idx`) | Count | Typical use |
|---|---|---|---|
| `0.16` | `0` | 1 of 6 | Ultra-brief initial layout nudge (`b = 0.75` exit) |
| **`0.33`** | **`0, 1`** | **2 of 6** | **Unshifted flow-time midpoint (`b = 0.50`, $\sigma_v = 12/13$, $\sigma_a = 3/4$)**: commits coarse trajectory/beat timing on steps `0..1` while leaving the second half of base flow time (`b: 0.50 -> 0.00`, steps `2..5`) free for native limb articulation (`video_end_percent = 0.33`) and zero-bleed `BasicGuider` audio cues (`audio_end_percent = 0.33`) |
| **`0.50`** *(or `0.34`)* | **`0, 1, 2`** | **3 of 6** | **Sweet spot for strong vectors (`strength = 2.0..3.0`)**: establishes world/wardrobe/material structure in the first half, then lets unsteered steps `3..5` render clean skin tones and fine facial detail |
| `0.66` | `0, 1, 2, 3` | 4 of 6 | Extended push (`0.667` is excluded because `4/6 = 0.6667 > 0.66`) |
| `0.67` | `0, 1, 2, 3, 4` | 5 of 6 | Drops steering only on final step `5` |
| `1.00` *(default)* | `0, 1, 2, 3, 4, 5` | 6 of 6 | Full schedule; clean at moderate strengths (`0.75 .. 1.5`) |

### Verified 2026-11-11 finding: red facial tint at high strength
On `$H3_OUTPUT_DIR/Video/edit_guidance/stacked/diner16f_subject_vector_one_input_lowered_at_a_time_s730451892_stacked.mp4`, pushing a vector on `<Subject 1>`'s line to `strength = 2.5` across all 6 steps (`end_percent = 1.0`) caused a reddish color burn around her eyes and cheeks. One seed, one picture, one input lowered at a time (the arms are `render_diner16_subject_release.py` in `$H3_OUTPUT_DIR/Video/edit_guidance/diner16f_how_it_was_made/`):
- Lowering `ref_vae_end_percent` alone (to `0.34`, a three-step hold) or lowering `ref_vae_aug` alone (to `0.7`) **kept the red tint** on her face. With the weight lowered the room came out as a different draw.
- Lowering **the vector's `end_percent` to `0.5`** (stopping the vector after step `2`, while keeping `<Picture 1>` at `ref_vae_end_percent = 1.0, ref_vae_aug = 0.999`) **removed the red eye/cheek tint** while keeping the clothing change. The owner read the same on playback.
- Releasing the picture was neither what allowed the clothing change nor needed for it: the clothing changed with the picture held, and where it did not change (a prompt that names no clothing) no release made it change.

---

## 5. Stream isolation (`streams`) and `MiniMaxH3ReleaseReferences`

### Stream selection (`MiniMaxH3Steer.streams` vs. legacy `video_scale` / `audio_scale` / `split_end_percent`)
- **On `MiniMaxH3Steer`**: `streams` chooses `"both"` *(default, 1 DiT pass per step)*, `"video_only"` *(steers video and keeps audio unsteered across all active steps; 2 DiT passes per active step on 2-stream audio+video `MiniMaxH3Model`, or 1 pass on 1-stream 5D `MiniMaxH3ImageModel`)*, or `"audio_only"` *(steers audio and keeps video unsteered; 2 DiT passes per active step on 2-stream models)*. Because `MiniMaxH3Steer` fixes `split_end_percent = 1.0` internally, an unsteered stream stays genuinely unsteered for the entire run.
- **On legacy `MiniMaxH3ApplyControlVectors`**:
  - At default `(video_scale = 1.0, audio_scale = 1.0)`, the node runs **1 DiT pass per step**.
  - The two scales multiply the vector's **strength**, one for the pass that makes the video and one for the pass that makes the audio; they do not scale the model's output. When they differ, every step inside `[0.0, split_end_percent)` runs the model **twice** (the video is taken from one pass and the audio from the other), so those steps take twice as long. Equal values are one pass and only scale the strength (`control_vector_nodes.py`, `_effective_spec_strength` and the wrapper's `need_split`). `(1.0, 0.0)` = visual-only with untouched audio (`Arm 60` ran it at `split_end_percent = 0.34`); `(0.0, 1.5)` = a stronger acoustic effect with untouched video.
  - **After `split_end_percent` both streams are steered at the plain strength.** A stream scaled to `0` is steered from that step on, so `split_end_percent` below `1.0` does not keep a stream unsteered for the whole run; it only ends the two-pass cost early.
  - `mode = "hold"` on a legacy node with no additive vector before it in the chain changes nothing (it has nothing to take its direction out of) and logs a warning.
  - `ref_vae_end_percent` and `ref_vae_aug` are settings of the picture, not of one vector: across a chain the lowest value wins on every step, whatever each node's own window.

### Pass targeting under `MiniMaxH3EditGuider` (`MiniMaxH3Steer.edit_pass`)
[`control_vector_nodes.py`](../../control_vector_nodes.py) exposes `edit_pass` (`both`, `edited_only`, `original_only`; default `"both"`) on `MiniMaxH3Steer`, matching the `h3_edit_pass` marker stamped by `EditGuider._prepare` ([`edit_guidance.py`](../../edit_guidance.py)):
- **`edit_pass = "both"` *(default)***: steers both `[original]` and `[edited]` passes equally so only `MiniMaxH3PromptEdit` clause diffs scale cleanly.
- **`edit_pass = "edited_only"` *(regional / temporal vector painting & local scrubs)***: applies the vector only to the `edited` pass while leaving `original` completely unsteered, so regions/frames where `MiniMaxH3EditGuider.mask == 0` stay locked on unsteered `v_orig`. Works both with `MiniMaxH3PromptEdit` edits and zero-edit wiring (feeding the exact same `CONDITIONING` wire into both `original` and `edited`). Set `MiniMaxH3EditGuider.first_step = 0` when running regional `mode = "project_out"` scrubs or overrides of dominant Step-0 albedo/structure.
- **`edit_pass = "original_only"` + `edit_pass = "edited_only"` *(2-pass Split-World dual vectors)***: chain two `MiniMaxH3Steer` nodes onto one `MiniMaxH3EditGuider` (`scale = 1.0`) so `original_only` steers `mask = 0` and `edited_only` steers `mask = 1` in the same 2 DiT passes (`0` extra passes beyond the guider). Always keep `MiniMaxH3Steer.streams = "both"` whenever `MiniMaxH3EditGuider` handles `streams` splitting (`video_only`, `audio_only`, `independent`) so the model does not execute nested `4x` passes.

### Reference & keyframe VAE release (`MiniMaxH3ReleaseReferences`: `end_percent`, `clean_level`)
On `ref2va`, `fl2va`, and guide-latent graphs, clean 3D Video VAE latents (`ref_img` / `cond`) are packed directly into the DiT token sequence alongside noisy video/audio tokens. Use **`MiniMaxH3ReleaseReferences`** on the `MODEL` line (or `ref_vae_end_percent` / `ref_vae_aug` on legacy `MiniMaxH3ApplyControlVectors`):
- **Keep defaults (`end_percent = 1.0`, `clean_level = 0.999`)** whenever `<Subject 1>` should remain a recognizable human in the same pose/geometry (film looks, lighting grades, weather, or clothing experiments).
- **Lower `end_percent` (`ref_vae_end_percent`) to `0.16` or `0.33`** only when you intentionally **reshape 3D silhouette or relax coarse pixel pinning** (`claymation_stopmotion`, `felt_muppet`, `balloon_head_inflate`, `molten_lava_golem`). Note the **Reference Dual-Lock caveat**: `end_percent = 0.33` alone still leaves unsteered `tags == 0` vision tokens active and steps `0..1` of raw VAE latents in place (e.g., `s3_ref2va_gear2_rel033` held `<Picture 1>`'s blazer color). After `end_percent`, `_drop_visual_cond_from_layout` slices the `cond` and `ref_img` visual conditioning segments out of `PackedLayout` while preserving 3D RoPE cursor positions on generated video/audio segments, tag-`0` Qwen vision tokens, and speaker audio references (`Arm 66` lesson: rebuilding `PackedLayout` from scratch without `refs` shifts 3D RoPE cursors mid-trajectory and scrambles the clip).
- **`clean_level` (`ref_vae_aug`)** (`0.0 .. 1.0`, default `0.999`): controls how clean the reference VAE rows are mixed and labeled on the steps where they are held, clamped by `max(clean_level, stream_time)` (`dd054d6b`) so reference rows are never noisier than their timestep label. *(On 1-stream 5D `MiniMaxH3ImageModel`, `clean_level < 0.999` is refused because ComfyUI core hardcodes `seg_t["ref_img"] >= 0.999`; keep `clean_level = 0.999` and use `end_percent` to release references.)*
- **Selective `<Video N>` reference release (`video_end_percent`)** (`1af989e0`):
  - **`video_end_percent`** (`0.0 .. 1.0`, default `1.0`, `effective_video_end = min(end_percent, video_end_percent)`): slices `<Video N>` reference VAE segments (`kind == "video"` / `"video_audio"`) out of `PackedLayout` once `step_idx / total_steps >= min(end_percent, video_end_percent)` while **preserving `<Picture N>` (`kind == "image"`) through `end_percent`**, preserving `<Video N>`'s soundtrack (`ref_audio`) when present, and keeping generated video/audio 3D RoPE cursors intact. On 6-step Pika (`workflows/h3_image_ref_dpad_sound_pika_api.json`), `end_percent = 1.0` + `video_end_percent = 0.33` holds a `384x224` 2D cutout trajectory (`MiniMaxH3AppendSpriteTrajectory`) across steps `0..1` (`b: 1.00 -> 0.50`) to lock horizontal path, `-x` backward walks, and jump timing, then drops the rigid cutout at step `2` so H3 articulates limbs naturally on steps `2..5` while `<Picture 1>` holds subject identity.
- **Timeline audio-guide release (`audio_end_percent`, `audio_clean_level`)** (`d19ba65c`):
  - **`audio_end_percent`** (`0.0 .. 1.0`, default `1.0`): slices `cond_audio` islands attached by `MiniMaxH3SoundCues` or `MiniMaxH3GuideLatent` out of `PackedLayout` once `step_idx / total_steps >= audio_end_percent` while **always preserving `<Audio N>` speaker/reference segments (`ref_audio`)** and keeping generated video/audio 3D RoPE cursors unchanged. On 6-step Pika LCM, use **`audio_end_percent = 0.33`** (`2/6` steps) with `BasicGuider` (`1x` cost, zero `.wav` bleed) or **`audio_end_percent = 0.60`** (`4/6` steps) with `MiniMaxH3EditGuider(streams="video_only", last_step=3)`.
  - **`audio_clean_level`** (`0.0 .. 1.0`, default `1.0`): controls `audio_cond_noise_aug` on held steps, clamped by `max(audio_clean_level, audio_stream_time)` under `shift_video / shift_audio` so audio condition rows are never noisier than their `seg_t["cond_audio"]` label. Leave at `1.0` when `<Audio N>` speaker references are also present, since ComfyUI core applies `audio_cond_noise_aug` to both `cond_audio` and `ref_audio`.
- **Mid-clip visual guide release (`guide_end_percent`)**:
  - **`guide_end_percent`** (`0.0 .. 1.0`, default `1.0`, `effective_guide_end = min(end_percent, guide_end_percent)`): slices mid-clip `'cond'` visual guide segments from `MiniMaxH3GuideLatent` strictly between `0` and `total_frames - 1` (`FRAME_PER_TOKEN` derived from `latent_t`, including paired `guide + mask` entries) out of `PackedLayout` once `step_idx / total_steps >= min(end_percent, guide_end_percent)` while **preserving `first_frame` (`0`), `last_frame` (`total_frames - 1`), `<Picture N>` / `<Video N>` refs, `cond_audio` islands, and 3D RoPE positions** (refused on `MiniMax-H3-Image` when `< 1.0`).

---

## 6. Timeline & spatial choreography nodes (`MiniMaxH3SpatialDirector`, `MiniMaxH3SoundCues`, & `MiniMaxH3AppendSpriteTrajectory`)

Full walkthroughs and math: **[`docs/steering/research/2026-11-12_sound_cues_dpad_and_033_release_law.md`](research/2026-11-12_sound_cues_dpad_and_033_release_law.md)** (timelines & release law) and **[`docs/research/2026-11-15_spatial_world_director_and_3d_edit_guidance.md`](../research/2026-11-15_spatial_world_director_and_3d_edit_guidance.md)** (2D+time director & HUD).

- **[`MiniMaxH3SpatialDirector`](../../spatial_director.py)** & **[`MiniMaxH3DirectorHUD`](../../spatial_director.py)** (`web/h3_spatial_director.js`):
  - Interactive ComfyUI 2D+time canvas stage (`portal_path`: `circle`, `ellipse`, `vertical_split`; `point_targets`: clicked `(x, y, t)` eruptions + auto-compiled `3f` SoundCues + Genie D-pad `sprite_keyframes`) compiling feathered continuous `[F, H, W]` `MASK` tensors straight into `MiniMaxH3EditGuider.mask` (also driving `40 Hz` audio gating via `max(H, W)` envelope interpolation when `F > 1`), plus synchronized `MiniMaxH3DirectorHUD` reticle, Genie keycap, sequencer, and optional same-seed `baseline_images` wipe overlays (`workflows/h3_spatial_portal_pika_api.json`, `workflows/h3_world_targets_genie_pika_api.json`).

- **[`MiniMaxH3SoundCues`](../../sound_cues.py)** (`(CONDITIONING, LATENT, CONDITIONING)` + `PreviewText`):
  - Synthesizes `32 kHz` stereo percussive cue islands (`hop`/`thud`, `snap`/`yank`, `slam`/`impact`, `yank_slam`, `step`, `click`, optional `@gain`, `#` comments, frame or `s` timestamps) over a `-28 dBFS` low-frequency room floor (`floor_dbfs = -28.0`, preventing the `~53 dB` inter-event ambience collapse to `-90.90 dBFS` caused by `0.0` digital-zero `.wav` tails).
  - Defaults to `snap_to_3f = True` (`5/3 * 3k = 5k` exact integer `40 Hz` Audio VAE RoPE tokens) and automatically merges adjacent cues whose waveforms overlap (`< ~200 ms`, e.g. `54: snap` + `57: slam`) into a single island so 1D RoPE coordinates never collide (`guide_latent.validate_audio_keyframe_spans` and `MiniMaxH3Preflight` refuse overlapping `cond_audio` spans).
- **[`MiniMaxH3AppendSpriteTrajectory`](../../sprite_trajectory.py)** (`(H3References, IMAGE)` + `PreviewText`):
  - Cuts the subject out of `<Picture 1>` (via deterministic border-seeded OpenCV `GrabCut` or an optional `mask` input), animates cosine-eased normalized center waypoints (`0: x=0.20, y=0.70, face=right`) and parabolic `hop start..end: lift=...` arcs with a lift-attenuated ground contact shadow over a neutral `384x224` grey horizon canvas (`+3,108` DiT `ref_img` rows + `504` Qwen tokens on `124` frames with `allow_upscale=False`, `-85.4%` vs `1024x576`), and appends the clip as `<Video N>`.
  - Pair with `MiniMaxH3ReleaseReferences(end_percent=1.0, video_end_percent=0.33)` so the static 2D cutout guides coarse trajectory and facing polarity on steps `0..1` without freezing leg articulation on steps `2..5`.

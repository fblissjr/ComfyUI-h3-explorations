# ComfyUI Nodes, Field Masks, Step Windows, and Reference Controls

Last updated: 2026-12-19 (standardized on post-`34f222de` / `34e5a7c0` pure-v3 `MiniMaxH3SteerEncoder` on the `CLIP` wire and standalone `MiniMaxH3ReleaseReferences` on the `MODEL` wire; legacy 1D post-refiner nodes retired).

Concept steering lives in [`steering/midlayer.py`](../../steering/midlayer.py) (`MiniMaxH3SteerEncoder`, category `MiniMaxH3/steering`, automatically registering `<ComfyUI>/models/control_vectors/` in `folder_paths`), while standalone reference/guide release lives in [`release_references.py`](../../release_references.py) (`MiniMaxH3ReleaseReferences`, category `model/conditioning/minimax`). Attention routers live in [`steering/query_router.py`](../../steering/query_router.py) and [`steering/spatial_query_router.py`](../../steering/spatial_query_router.py).

For the full Steering v3 architecture and 4-channel recipe resolver, see [`encoder_steering_v3_and_recipes.md`](encoder_steering_v3_and_recipes.md).

---

## 1. The active node suite at a glance

| Node | Wire & Inputs -> Outputs | Module | Role |
|---|---|---|---|
| **`MiniMaxH3SteerEncoder`** | `CLIP -> CLIP, info` | [`steering/midlayer.py`](../../steering/midlayer.py) | **Universal mid-layer concept steering (Steering v3).** Picks a `vector` stem from `models/control_vectors/midlayer/` and steers `Qwen3-VL-32B` layers `start_layer..end_layer` (default `L15..L36`) at `strength` with `layer_weighting` (`snr` \| `flat`), stratified Pole-A `erasure_strength` (default `0.35`; `strength = 0.0` with `erasure_strength > 0` runs pure Pole-A erasure), `target` row mask, and `protect_dialogue = True`. One `.safetensors` file serves `video` (`t2va`, `fl2va`, `ref2va`, Base & Pika) and `h3_image` identically. Chain multiple nodes on the `CLIP` wire to stack concepts with automatic Peer-ROS and smooth knee capping. Defaults: `h3_rules.py::MIDLAYER_STEER_DEFAULTS`. |
| **`MiniMaxH3ReleaseReferences`** | `MODEL[, edit_plan] -> MODEL` | [`release_references.py`](../../release_references.py) | **Standalone visual, video, audio, and mid-clip guide release node** (`end_percent`, `clean_level`, `audio_end_percent`, `audio_clean_level`, `video_end_percent`, `guide_end_percent`, optional `edit_plan`). Controls when clean 3D Video VAE segments (`ref_img` / `cond`) and timeline audio-guide islands (`cond_audio`, preserving `<Audio N>` `ref_audio` speaker rows) drop from `PackedLayout` without shifting 3D RoPE. Independent of steering: works with plain prompts, `MiniMaxH3EditGuider`, and `MiniMaxH3SteerEncoder` alike. |
| **`MiniMaxH3ReferenceNoise`** | `MODEL -> MODEL` | [`reference_noise.py`](../../reference_noise.py) | **Visual conditioning noise augmentation** (`visual_cond_noise_aug`) for loosening `<Picture N>` reference lock cleanly on `ref2va` / `fl2va`. |
| **`MiniMaxH3QueryRouter`** | `MODEL[, audio_conditioning] -> MODEL` | [`steering/query_router.py`](../../steering/query_router.py) | **`1x` cross-modal attention router** splitting camera vs. microphone prompt routing (`soundscape_to_audio`, `sections_by_modality`, `aud_to_vid_gain`, `preserve_lip_sync`). See [`../query_routing.md`](../query_routing.md). |
| **`MiniMaxH3SpatialQueryRouter`** | `MODEL, conditioning_b -> MODEL` | [`steering/spatial_query_router.py`](../../steering/spatial_query_router.py) | **`1x` spatial dual-world visual split & portal router** routing disjoint masks/boxes to separate worlds in a single DiT pass. |
| **`MiniMaxH3SpatialDirector`** & **`MiniMaxH3DirectorHUD`** | `-> MASK, ...` | [`spatial_director.py`](../../spatial_director.py) | Interactive 2D+time portal/target/mask canvas & HUD overlay driving `MiniMaxH3EditGuider` and `MiniMaxH3SoundCues`. |
| **`MiniMaxH3SoundCues`** & **`MiniMaxH3AppendSpriteTrajectory`** | `CONDITIONING` / `H3References` | [`sound_cues.py`](../../sound_cues.py), [`sprite_trajectory.py`](../../sprite_trajectory.py) | Zero-file `3f`-snapped timeline audio cues and 2D cutout `<Video N>` trajectories paired with `MiniMaxH3ReleaseReferences` (`0.33` release law). |

*(Historical note: the 7 legacy 1D post-refiner steering nodes — `MiniMaxH3Steer`, `MiniMaxH3WordVector`, `MiniMaxH3LoadControlVector`, `MiniMaxH3MakeControlVector`, `MiniMaxH3MakeMediaControlVector`, `MiniMaxH3LayerNormMatch`, and `MiniMaxH3ApplyControlVectors` — along with `control_vector_nodes.py` and `steering/nodes.py` were retired in `34e5a7c0` in favor of universal v3 `MiniMaxH3SteerEncoder` + standalone `MiniMaxH3ReleaseReferences`.)*

---

## 2. `MiniMaxH3SteerEncoder` dials, pure Pole-A erasure, and stacking

Every `MiniMaxH3SteerEncoder` wraps the `CLIP` object's `encode_from_tokens` path via `steering/midlayer.py::apply_midlayer_to_clip` and runs inside `steering/midlayer.py::midlayer_steer_context` during Qwen3-VL prompt encoding:

| Input | Default (`MIDLAYER_STEER_DEFAULTS`) | Range / choices | Behavior |
|---|---|---|---|
| `vector` | `"none"` | Stems in `models/control_vectors/midlayer/` | Universal `h3-midlayer-vector/2` (or `/1`) file. `"none"` bypasses the node. |
| `strength` | `1.0` | `-2.5 .. 2.5` | Normalized push calibrated so `1.0` injects `0.039 * body_norm[l] * u_hat[l]` per layer (`rel_L50 ~ 0.41-0.44`). Negative values push toward Pole A. **`strength = 0.0` with `erasure_strength > 0.0` runs pure Pole-A erasure**; setting both to `0.0` bypasses the node. |
| `target` | `"auto"` | `auto`, `scene_only`, `description_only`, `look_only`, `soundscape_only`, `after_dialogue`, `all_text` | `auto` reads `[routing].target` from the vector metadata (`scene_only` for look, `description_only` for motion, `soundscape_only` for audio). |
| `start_layer`, `end_layer` | `15`, `36` | `1 .. 50` (1-based `h3_lens` numbering) | Steered Qwen3-VL band (`module indices 14..35`). Narrowing the window extracts an "atom" slice (e.g. `L15..L24` sensor/grain texture vs. `L25..L36` higher-level scene semantics). |
| `protect_dialogue` | `True` | `True` / `False` | Keeps `<d>...</d>` spoken dialogue and `(S1)` speaker tokens bitwise untouched so heavy visual steering never slurs speech. |
| `layer_weighting` | `"snr"` | `snr`, `flat` | `snr` weights each layer by its empirical PairCos SNR profile (`MIDLAYER_SNR_GAMMA = 1.5`, water-filled up to `MIDLAYER_MAX_LAYER_WEIGHT = 2.0`, mean `1.0`); `flat` uses uniform `1.0` v1 weights. |
| `erasure_strength` | `0.35` | `0.0 .. 1.0` | Soft stratified Pole-A erasure gain at the anchor layers (`MIDLAYER_ERASURE_ANCHOR_COUNT = 6`, max rank `4`, capped at `MIDLAYER_ERASURE_MAX_BODY_FRAC = 0.08`). `0.0` disables erasure (pure push); disabled automatically when `strength < 0` (Pole-A inversion). |

### Stacking multiple concepts on the `CLIP` wire
Chain multiple `MiniMaxH3SteerEncoder` nodes directly on the `CLIP` wire (see `workflows/h3_text_to_video_pika_stacked_erasure_api.json` chaining `noir` + `chaos_panic` + `reverb_cathedral` in one `1x` pass):
- **Automatic push-to-push Peer-ROS:** At every shared anchor layer, each vector's Pole-A erasure basis is projected orthogonal to peer vectors' push directions (`u_hat`) so one slider's erasure cannot wipe out another slider's push.
- **Smooth stacking knee:** Combined per-layer pushes are smoothly compressed past `MIDLAYER_STACK_KNEE_MULT = 1.6` toward `MIDLAYER_STACK_CEIL_MULT = 2.2` times single-layer budget (`steering/midlayer.py::midlayer_steer_context`), preventing late-layer norm blowout without hard clipping.
- **Zero DiT attention-hook conflicts:** Because all steering finishes inside Qwen3-VL before the `TokenRefiner` and DiT run, `MiniMaxH3SteerEncoder` composes cleanly with `MiniMaxH3QueryRouter`, `MiniMaxH3SpatialQueryRouter`, `MiniMaxH3ReleaseReferences`, and `MiniMaxH3EditGuider`.

### Regional & Split-World painting with `MiniMaxH3EditGuider`
Because `MiniMaxH3SteerEncoder` acts on the `CLIP` wire rather than patching `MODEL`:
- **Regional vector painting (`edited` branch only):** Leave `original` conditioning wired to the unsteered `CLIP`, and insert `MiniMaxH3SteerEncoder` on the `CLIP` feeding only the `edited` `MiniMaxH3Conditioning` / `MiniMaxH3PromptOnReferences` node (see `workflows/h3_spatial_portal_pika_erasure_api.json`). Regions where `MiniMaxH3EditGuider.mask == 0` stay locked to the unsteered prompt, while `mask == 1` receives the steered concept.
- **Split-World dual vectors (`2x`):** Wire one `MiniMaxH3SteerEncoder` onto the `original` `CLIP` branch and a second onto the `edited` `CLIP` branch feeding `MiniMaxH3EditGuider`.
- **Preserving split-ref KV cache on `ref2va`:** Wire `MiniMaxH3SteerEncoder` onto `MiniMaxH3PromptOnReferences` / `MiniMaxH3PromptOnImageReferences` rather than upstream of `MiniMaxH3EncodeReferences` when keeping the reference VAE/vision cache warm across vector sweeps.

---

## 3. Targeting parts of an H3 prompt (`target` and `h3_spans.py`)

Every structured H3 prompt is parsed by [`h3_spans.py`](../../h3_spans.py) and `steering/midlayer.py::resolve_midlayer_row_mask` so structural tokens are **never** corrupted by default:
- Row `0` (attention sink — held bitwise at `0.0x`),
- Tag-`0` vision tokens (`<Picture N>`, `<Video N>`),
- Spoken dialogue inside `<d>...</d>` and speaker tags `(S1)` (while `protect_dialogue = True`),
- Reference tags (`<Subject N>`, `<Picture N>`, `<Video N>`, `<Audio N>`), `[Shot N]` markers, `<0.0 seconds>` timestamps, Part One keyframe alignment lines, and section headers (`summary:`, `subject_definitions:`, etc.).

| `target` (`MIDLAYER_TARGETS`) | Prose sections steered | Notes & fallback behavior |
|---|---|---|
| `auto` *(default)* | Vector's `[routing].target` (`scene_only`, `description_only`, `look_only`, `soundscape_only`, `after_dialogue`, or `all_text`) | Recommended default: routes `look` concepts to `scene_only`, `motion` to `description_only`, and `audio` to `soundscape_only`. |
| `scene_only` | All visual scene prose (`subject_definitions:`, `summary:`, `integrated_multimodal_description:` / `detailed_description:`) | Leaves `retention_analysis:` preservation contracts, audio sections (`overall_soundscape:`, `non_diegetic_music:`), dialogue, tags, Row 0, and vision rows untouched. On sectionless prompts (`h3_image` / 1-line prompts), steers all non-tag body prose. |
| `description_only` | Action & environment prose inside `detailed_description:` (`ref2va`) or `integrated_multimodal_description:` (`t2va`/`fl2va`) | **Best choice on `ref2va` when grading the room/lighting (`film_16mm_1974`, `noir`) while keeping `<Subject 1>` untouched.** |
| `look_only` | `subject_definitions:` and `summary:` | Leaves `retention_analysis:` unsteered; falls back to `description_only` on 3-field `t2va`/`fl2va` prompts that lack `ref2va` headers. |
| `soundscape_only` | `overall_soundscape:`, non-`N/A` `non_diegetic_music:`, and `<Audio N>:` lines | **Mandatory for audio/vocal vectors** (`reverb_cathedral`, `pyro_klaxon_audio`, `operatic_bellow`, `whisper_asmr`); under `scene_only`, `0` audio rows would be steered. |
| `after_dialogue` | Visual prose rows occurring after the final `</d>` | Useful when spoken lines sit early and you only want late reaction beats steered. |
| `all_text` | All non-vision body text rows (still protecting Row `0`, vision tokens, and `<d>` dialogue when `protect_dialogue = True`) | Use on unstructured prose or when headers themselves should be steered. |

### Verified `ref2va` field-targeting findings (2026-11-11)
1. **Putting a film/style vector on `subject_definitions` (`look_only`) does NOT restyle `<Subject 1>`**—because `<Subject 1>`'s appearance is anchored by `<Picture 1>`'s vision tokens and reference VAE latents, while room/lighting strokes live in `detailed_description:`.
2. **Putting `film_16mm_1974` on `description_only` grades the diner, window light, and table surfaces into 1974 16mm stock while keeping `<Subject 1>` clean.**
3. **For exact multi-attribute clothing/prop swaps on a subject**, use [`MiniMaxH3EditGuider`](../edit_guidance.md) rather than a single global control vector.

---

## 4. Step windows and reference release (`MiniMaxH3ReleaseReferences`)

`MiniMaxH3ReleaseReferences` ([`release_references.py`](../../release_references.py)) checks step progress using the same half-open test as `MiniMaxH3Sol`:
$$\frac{\text{step\_idx}}{N_{\text{steps}}} < \text{end\_percent}$$

On **6-step Pika** (`step_idx = 0, 1, 2, 3, 4, 5`; ratios `0.000, 0.167, 0.333, 0.500, 0.667, 0.833`):

| `end_percent` | Held steps (`step_idx`) | Count | Typical use |
|---|---|---|---|
| `0.16` | `0` | 1 of 6 | Ultra-brief initial layout anchor (`b = 0.75` exit) |
| **`0.33`** | **`0, 1`** | **2 of 6** | **Unshifted flow-time midpoint (`b = 0.50`, $\sigma_v = 12/13$, $\sigma_a = 3/4$)**: commits coarse trajectory/beat timing on steps `0..1` while leaving the second half of base flow time (`b: 0.50 -> 0.00`, steps `2..5`) free for native limb articulation (`video_end_percent = 0.33`), silhouette-deforming swaps, and zero-bleed `BasicGuider` audio cues (`audio_end_percent = 0.33`) |
| **`0.50`** | **`0, 1, 2`** | **3 of 6** | Mid-schedule release (`end_percent = 0.50` on `h3_image_edit_control_vector_api.json` or `video_end_percent = 0.50` for heavier motion guidance) |
| `0.66` | `0, 1, 2, 3` | 4 of 6 | Extended hold (`0.667` is excluded because `4/6 = 0.6667 > 0.66`) |
| `1.00` *(default)* | `0, 1, 2, 3, 4, 5` | 6 of 6 | Full schedule; keep at `1.0` whenever `<Subject 1>` should remain a recognizable human in the same pose/geometry |

### Independent release channels on `MiniMaxH3ReleaseReferences`
On `ref2va`, `fl2va`, and guide-latent graphs, clean 3D Video VAE latents (`ref_img` / `cond`) and timeline audio guides (`cond_audio`) are packed directly into the DiT token sequence:
- **`end_percent` / `clean_level`** (defaults `1.0`, `0.999`): drops visual reference/keyframe segments (`ref_img` / `cond`) once `step_idx / total_steps >= end_percent` while preserving 3D RoPE cursor positions on generated video/audio segments, tag-`0` Qwen vision tokens, and `<Audio N>` speaker references. `clean_level` controls `visual_cond_noise_aug` clamped at `max(clean_level, stream_time)` *(keep `clean_level = 0.999` on `MiniMax-H3-Image`)*. Lowering `end_percent` to `0.16..0.33` loosens pixel lock for silhouette-deforming morphs (`claymation_stopmotion`, `felt_muppet`, `balloon_head_inflate`), noting the **Reference Dual-Lock** that unsteered `tags == 0` vision tokens still preserve subject identity/palette.
- **`video_end_percent`** (default `1.0`, `effective = min(end_percent, video_end_percent)`): slices `<Video N>` reference VAE segments (`kind in ("video", "video_audio")`) out of `PackedLayout` while **preserving `<Picture N>` (`kind == "image"`) through `end_percent`** and preserving `<Video N>`'s soundtrack (`ref_audio`). On 6-step Pika (`workflows/h3_image_ref_dpad_sound_pika_api.json`), `end_percent = 1.0` + `video_end_percent = 0.33` locks cutout trajectory on steps `0..1` and frees limb articulation on steps `2..5`.
- **`audio_end_percent` / `audio_clean_level`** (defaults `1.0`, `1.0`): slices `cond_audio` islands from `MiniMaxH3SoundCues` or `MiniMaxH3GuideLatent` while **always preserving `<Audio N>` speaker/reference segments (`ref_audio`)**. On 6-step Pika, use `audio_end_percent = 0.33` with `BasicGuider` (`1x`, zero `.wav` bleed) or `0.60` with `MiniMaxH3EditGuider(streams="video_only", last_step=3)`. Keep `audio_clean_level = 1.0` when `<Audio N>` speaker references are present.
- **`guide_end_percent`** (default `1.0`, `effective = min(end_percent, guide_end_percent)`): slices mid-clip `'cond'` visual guide segments from `MiniMaxH3GuideLatent` strictly between frame `0` and `total_frames - 1` while preserving `first_frame`, `last_frame`, `<Picture N>`/`<Video N>` refs, `cond_audio`, and 3D RoPE positions (refused on `MiniMax-H3-Image` when `< 1.0`).
- **`edit_plan`** (optional `H3EditPlan` from `MiniMaxH3AutoEditPrompt`): lowers `end_percent` to `min(end_percent, edit_plan.ref_end_percent)` unless `edit_plan.manual_widgets` is `True`.

---

## 5. Timeline & spatial choreography nodes (`MiniMaxH3SpatialDirector`, `MiniMaxH3SoundCues`, & `MiniMaxH3AppendSpriteTrajectory`)

Full walkthroughs and math: **[`docs/steering/research/2026-11-12_sound_cues_dpad_and_033_release_law.md`](research/2026-11-12_sound_cues_dpad_and_033_release_law.md)** (timelines & release law) and **[`docs/research/2026-11-15_spatial_world_director_and_3d_edit_guidance.md`](../research/2026-11-15_spatial_world_director_and_3d_edit_guidance.md)** (2D+time director & HUD).

- **[`MiniMaxH3SpatialDirector`](../../spatial_director.py)** & **[`MiniMaxH3DirectorHUD`](../../spatial_director.py)** (`web/h3_spatial_director.js`):
  - Interactive ComfyUI 2D+time canvas stage (`portal_path`: `circle`, `ellipse`, `vertical_split`; `point_targets`: clicked `(x, y, t)` eruptions + auto-compiled `3f` SoundCues + Genie D-pad `sprite_keyframes`) compiling feathered continuous `[F, H, W]` `MASK` tensors straight into `MiniMaxH3EditGuider.mask` (also driving `40 Hz` audio gating via `max(H, W)` envelope interpolation when `F > 1`), plus synchronized `MiniMaxH3DirectorHUD` reticle, Genie keycap, sequencer, and optional same-seed `baseline_images` wipe overlays (`workflows/h3_spatial_portal_pika_api.json`, `workflows/h3_world_targets_genie_pika_api.json`).
- **[`MiniMaxH3SoundCues`](../../sound_cues.py)** (`(CONDITIONING, LATENT, CONDITIONING)` + `PreviewText`):
  - Synthesizes `32 kHz` stereo percussive cue islands (`hop`/`thud`, `snap`/`yank`, `slam`/`impact`, `yank_slam`, `step`, `click`, optional `@gain`, `#` comments, frame or `s` timestamps) over a `-28 dBFS` low-frequency room floor (`floor_dbfs = -28.0`, preventing the `~53 dB` inter-event ambience collapse caused by `0.0` digital-zero `.wav` tails).
  - Defaults to `snap_to_3f = True` (`5/3 * 3k = 5k` exact integer `40 Hz` Audio VAE RoPE tokens) and automatically merges adjacent cues whose waveforms overlap (`< ~200 ms`) into a single island so 1D RoPE coordinates never collide (`guide_latent.validate_audio_keyframe_spans` and `MiniMaxH3Preflight` refuse overlapping `cond_audio` spans).
- **[`MiniMaxH3AppendSpriteTrajectory`](../../sprite_trajectory.py)** (`(H3References, IMAGE)` + `PreviewText`):
  - Cuts the subject out of `<Picture 1>` (via deterministic border-seeded OpenCV `GrabCut` or an optional `mask` input), animates cosine-eased normalized center waypoints (`0: x=0.20, y=0.70, face=right`) and parabolic `hop start..end: lift=...` arcs with a lift-attenuated ground contact shadow over a neutral `384x224` grey horizon canvas (`allow_upscale=False`), and appends the clip as `<Video N>`.
  - Pair with `MiniMaxH3ReleaseReferences(end_percent=1.0, video_end_percent=0.33)` so the static 2D cutout guides coarse trajectory and facing polarity on steps `0..1` without freezing leg articulation on steps `2..5`.

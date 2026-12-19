# Encoder Steering v3 and Modular Recipes

Last updated: 2026-12-19 (updated for post-`34f222de` / `34e5a7c0` pure-v3 `MiniMaxH3SteerEncoder` and standalone `release_references.py`).

This page owns two things: **Steering v3** of `MiniMaxH3SteerEncoder` ([`steering/midlayer.py`](../../steering/midlayer.py)) and the **4-channel recipe resolver** ([`steering/recipes.py`](../../steering/recipes.py)). The hub is [`../steering.md`](../steering.md). Numbers are not restated here: every default is named by the constant that holds it.

> **What is and is not shown.** Everything below is read from the code and its CPU checks (`bench/check_midlayer_steering.py`, `bench/check_steering_recipes.py`). No render record for v3 is tracked in this repository, so this page makes no claim about how v3 looks or sounds. Renders are judged by the owner's eye and ear across a multi-bus panel, never on one concept ([`../ops/eval_comparison.md`](../ops/eval_comparison.md)).

---

## 1. Where it sits in the stack

![The MiniMax H3 control stack](assets/h3_control_stack.svg)

- **Encoder steering** (`MiniMaxH3SteerEncoder`, [`steering/midlayer.py`](../../steering/midlayer.py)) changes the prompt inside the `Qwen3-VL-32B` text encoder, on the `CLIP` wire, before the `TokenRefiner` and the DiT run. It is the sole concept-steering node across all H3 checkpoints (the legacy 1D post-refiner nodes such as `MiniMaxH3Steer` and `MiniMaxH3WordVector` were retired in `34e5a7c0`). Why mid-layer, in the module's own words: the docstring at the top of [`steering/midlayer.py`](../../steering/midlayer.py).
- **Reference release** (`MiniMaxH3ReleaseReferences`, [`release_references.py`](../../release_references.py)) sits independently on the `MODEL` wire to control when visual, video, audio, and guide conditioning rows let go during sampling.
- **Recipes** sit above the nodes. One recipe sets several tools at once and resolves on CPU.

---

## 2. Steering v3 (`MiniMaxH3SteerEncoder`)

![Encoder Steering v3: build once, apply on every prompt encode](assets/encoder_steering_v3_pipeline.svg)

### What v3 added to v1

| Addition | What it does | Where it lives |
|---|---|---|
| **Layer weights** | Each steered layer gets a weight from how well the contrast pairs agree at that layer. The weights average to one and each is capped. | `steering/midlayer.py::_compute_snr_layer_weights`, `steering/midlayer.py::MIDLAYER_SNR_GAMMA`, `steering/midlayer.py::MIDLAYER_MAX_LAYER_WEIGHT` |
| **Stratified Pole-A erasure** | The steered band is cut into contiguous bands and one anchor layer is picked per band. At each anchor a low-rank baseline subspace is built by contrastive PCA, with the hold directions projected out first. | `steering/midlayer.py::_select_stratified_anchor_layers`, `steering/midlayer.py::_build_midlayer_layer_erasure`, `steering/midlayer.py::MIDLAYER_ERASURE_ANCHOR_COUNT`, `steering/midlayer.py::MIDLAYER_ERASURE_MAX_RANK` |
| **Stacking knee** | When several concepts are chained, the combined push per layer is bent smoothly instead of clipped. | `steering/midlayer.py::MIDLAYER_STACK_KNEE_MULT`, `steering/midlayer.py::MIDLAYER_STACK_CEIL_MULT`, `steering/midlayer.py::midlayer_steer_context` |
| **File format `/2`** | New tensors for the two additions above. A `/1` file still loads and runs with flat weights and no erasure. | `steering/midlayer.py::MIDLAYER_FORMAT_VERSION`, `steering/midlayer.py::MIDLAYER_SUPPORTED_FORMATS`, `steering/midlayer.py::MidLayerVector` |

### The node

`MiniMaxH3SteerEncoder` takes a `CLIP` and returns a steered `CLIP` plus an `info` string. Its schema defaults are `h3_rules.py::MIDLAYER_STEER_DEFAULTS`.

| Input | Meaning |
|---|---|
| `vector` | A stem from `models/control_vectors/midlayer/`. `none` bypasses the node. |
| `strength` | How hard to push; a negative value pushes toward Pole A. Setting `strength = 0.0` with `erasure_strength > 0` runs pure Pole-A erasure; setting both `strength = 0.0` and `erasure_strength = 0.0` (or `vector = none`) bypasses the node. |
| `target` | Which prompt rows move. `auto` reads the file's routing target. The choices are `steering/midlayer.py::MIDLAYER_TARGETS` (`auto`, `scene_only`, `description_only`, `look_only`, `soundscape_only`, `after_dialogue`, `all_text`). |
| `start_layer`, `end_layer` | The 1-based layer window. Narrowing it takes a slice of a concept. |
| `protect_dialogue` | Keeps `<d>` dialogue and speaker tags untouched. |
| `layer_weighting` | `snr` uses the stored layer weights; `flat` is the v1 behaviour. Added 2026-12-17. |
| `erasure_strength` | How much of the baseline subspace to soften before pushing. Zero disables erasure (v1 pure push); paired with `strength = 0.0` and `erasure_strength > 0` it runs pure Pole-A erasure. Added 2026-12-17. |

The two v3 inputs were appended at the end of the schema and are optional, so a graph saved before v3 still validates (AGENTS.md rule 5; `bench/check_node_ids.py`). Row 0 and vision tokens are never steered: `steering/midlayer.py::resolve_midlayer_row_mask`.

### Building a vector

```bash
"$COMFY/.venv/bin/python" bench/control_vectors.py build-midlayer <stem-or-toml> [--all]
```

- Flags and their defaults are in the `build-midlayer` parser of [`bench/control_vector/cli.py`](../../bench/control_vector/cli.py): `--layers`, `--body-frac`, `--snr-gamma`, `--max-layer-weight`, `--no-erasure`, `--erasure-anchors`, `--erasure-rank`, `--force`.
- Pair `.toml` banks are discovered across `prompt_bank/control_vectors/` (tracked), `data/control_vectors/` (local/untracked), and any `os.pathsep`-delimited directories set in `H3_EXTRA_CV_DIRS` (loaded after `h3.env` via `bench/control_vector/helpers.py::_extra_cv_toml_dirs`).
- A file is rebuilt when its `.toml` hash changed **or** its format is older than the current one ([`bench/control_vector/build_cmd.py`](../../bench/control_vector/build_cmd.py)), so every `/1` file upgrades on the next `--all`.
- The summary table prints the peak layer and the number of erasure anchors per concept.
- The build honours `[routing].default_strength` from the `.toml` instead of overwriting it, and carries the optional `[routing].default_erasure_strength` (`steering/data.py::RoutingSpec`, `steering/midlayer.py::extract_midlayer_vectors_batch`).

### Shipped graphs

All shipped control-vector, mid-layer steering, and erasure API graphs wire `MiniMaxH3SteerEncoder` with v3 defaults (generated by [`workflows/build_workflows.py`](../../workflows/build_workflows.py)):

- **Video (`T2VA`, `FL2VA`, `Ref2VA`, spatial portal, stacked multi-bus):**
  - [`h3_text_to_video_pika_control_vector_api.json`](../../workflows/h3_text_to_video_pika_control_vector_api.json)
  - [`h3_text_to_video_pika_midlayer_steer_api.json`](../../workflows/h3_text_to_video_pika_midlayer_steer_api.json)
  - [`h3_text_to_video_pika_stacked_erasure_api.json`](../../workflows/h3_text_to_video_pika_stacked_erasure_api.json)
  - [`h3_first_last_frame_pika_control_vector_api.json`](../../workflows/h3_first_last_frame_pika_control_vector_api.json)
  - [`h3_image_ref_plus_text_to_video_pika_control_vector_api.json`](../../workflows/h3_image_ref_plus_text_to_video_pika_control_vector_api.json)
  - [`h3_image_ref_plus_text_to_video_pika_midlayer_steer_api.json`](../../workflows/h3_image_ref_plus_text_to_video_pika_midlayer_steer_api.json)
  - [`h3_spatial_portal_pika_erasure_api.json`](../../workflows/h3_spatial_portal_pika_erasure_api.json)
- **Single-frame Image (`MiniMax-H3-Image` Base & Pika):**
  - [`h3_image_t2i_control_vector_api.json`](../../workflows/image/h3_image_t2i_control_vector_api.json)
  - [`h3_image_t2i_midlayer_steer_api.json`](../../workflows/image/h3_image_t2i_midlayer_steer_api.json)
  - [`h3_image_edit_control_vector_api.json`](../../workflows/image/h3_image_edit_control_vector_api.json)
  - [`h3_pika_image_t2i_control_vector_api.json`](../../workflows/image/h3_pika_image_t2i_control_vector_api.json)
  - [`h3_pika_image_edit_control_vector_api.json`](../../workflows/image/h3_pika_image_edit_control_vector_api.json)
  - [`h3_probe_pika_image_guide_edit_control_vector_api.json`](../../workflows/image/h3_probe_pika_image_guide_edit_control_vector_api.json)

### Reading a v3 file with the word readout

`steering/xray.py::decode_safetensors` now reads a mid-layer file directly. It decodes the file's `mu50` tensor in encoder space and reports the peak layer, the pair agreement and the erasure rank from the file's metadata. Before 2026-12-17 it needed the legacy `vector.post_refiner` tensor, which a mid-layer file does not have. How the readout itself works: [`how_the_word_readout_works.md`](how_the_word_readout_works.md).

---

## 3. The concept bank and pure-v3 consolidation

- `prompt_bank/control_vectors/` holds the tracked `.toml` banks (plus untracked `data/control_vectors/` and optional `H3_EXTRA_CV_DIRS`), all compiled into universal v3 files in `models/control_vectors/midlayer/` via `bench/control_vectors.py build-midlayer`. The 16 concepts added on 2026-12-17 are listed in [`preset_catalog_and_cli_reference.md`](preset_catalog_and_cli_reference.md), section 4.
- Mid-layer extraction, SNR weighting, stratified Pole-A erasure, Peer-ROS stacking, and recipe resolution are verified on CPU by `bench/check_midlayer_steering.py` and `bench/check_steering_recipes.py` (replacing the retired 1D checks `check_steering_v2.py` and `check_steering_parity.py`).
- Audio and camera-rig stems are hidden from the image model via `steering/constants.py::NON_H3_IMAGE_STEMS`.
- A third-party pack that says `bus = "acting"` loads as `motion` (`steering/data.py::parse_routing_table`). Any other unknown bus is still refused.
- Shared float64/float32 extraction, hold-basis orthogonalization, Pole-A erasure, and smooth RMS soft-cap math live in [`steering/math_ops.py`](../../steering/math_ops.py) (`mean_difference`, `hold_basis`, `project_out`, `build_pole_a_erasure`, `orthogonalize_erasure_against_holds`, `soft_cap_stacked_rms`), alongside the mid-layer engine in [`steering/midlayer.py`](../../steering/midlayer.py).
- `steering/recipes.py::BUILT_IN_MACRO_PRESETS` holds the 24 multi-bus macro presets directly in [`steering/recipes.py`](../../steering/recipes.py), and each one is registered as a `recipe/*` module (section 4).

---

## 4. Modular recipes (`steering/recipes.py`)

![Recipes: many small modules in, one patch out](assets/recipe_resolver_4_channels.svg)

### The data model

One envelope, `steering/recipes.py::H3Module`, covers every size of building block. Its `kind` is one of `steering/recipes.py::MODULE_KINDS`, and it may fill any of four channels:

| Channel | Dataclass | Drives |
|---|---|---|
| `language` | `steering/recipes.py::LanguageChannel` | `MiniMaxH3HiddenPreamble` and a prompt add-on |
| `encoder_steers` | `steering/recipes.py::EncoderSteerItem` | one `MiniMaxH3SteerEncoder` per item |
| `rig` | `steering/recipes.py::RigChannel` | `MiniMaxH3ReleaseReferences`, `MiniMaxH3ReferenceNoise` |
| `route` | `steering/recipes.py::RouteChannel` | `MiniMaxH3QueryRouter`, `MiniMaxH3SelfMaskRouter`, `MiniMaxH3ArticulationRouter` |

A `recipe` adds a `composition`: an ordered list of `steering/recipes.py::CompositionStep`, each naming another module and optionally scaling its strength or overriding its layers and erasure.

### Where modules come from

`steering/recipes.py::load_module_registry` fills the registry in this order. A later source replaces an earlier one with the same id.

1. Built-in `lens`, `atom`, `rig` and `route` modules: `steering/recipes.py::BUILT_IN_MODULES`.
2. Every file in `models/control_vectors/midlayer/`, registered as `concept/<stem>` with the strength and erasure defaults from its routing metadata.
3. Every macro preset, registered as `recipe/<name>`.
4. Built-in cross-channel recipes: `steering/recipes.py::BUILT_IN_RECIPES`.
5. `.toml` files in `prompt_bank/steering_recipes/` (tracked), `data/steering_recipes/` (user-saved, untracked), and any `os.pathsep`-delimited directories configured in `H3_EXTRA_RECIPE_DIRS` (loaded after `h3.env` via `steering/recipes.py::_extra_recipe_dirs`), followed by explicit `extra_dirs`.

### How a list of modules resolves

`steering/recipes.py::resolve_modules` takes the list and a canonical family (`steering/constants.py::CANONICAL_FAMILIES`: `video` or `h3_image`; aliases such as `t2va`, `fl2va`, and `ref2va` normalize via `steering/constants.py::normalize_family`) and returns a `steering/recipes.py::ResolvedH3Patch`.

1. **Expand.** Each recipe opens into its steps. A recipe's children are visited before its own inline settings, so the recipe's own settings win. Fixed on 2026-12-17 (`71484d7`); before that the parent was applied first and its children overrode it.
2. **Refuse runaway input.** Nesting deeper than `steering/recipes.py::MAX_COMPOSITION_DEPTH`, more modules than `steering/recipes.py::MAX_EXPANDED_MODULES`, or a cycle raises a `ValueError`.
3. **Merge left to right.** A later scalar replaces an earlier one. The same vector named twice keeps one entry, the later one. Preamble and add-on text is joined, and identical text is not repeated.
4. **Fit the family and drop conflicts.** See the table below.

The patch records `sources` (which module set each field), `shadowed` (what was replaced) and `dropped` (what was removed, with the reason).

| Dropped | When | Mirrors |
|---|---|---|
| A whole module | Its `families` does not include the requested family | |
| `rig`, `route`, audio vectors, `soundscape` and `music` add-ons | The family is `h3_image` | |
| `hidden_preamble` | Picture references are wired, or a world split, a separate audio prompt, or `2x` edit guidance is set | `app/graph_lens.py` |
| Query-router settings | A world split is also set | `app/graph_video_fx.py` |

The two `app/` files belong to the separate Studio repository; the resolver names them in its comments and the guards are asserted in `bench/check_steering_recipes.py`.

### Saving your own recipe

`steering/recipes.py::save_user_recipe_toml` writes a `recipe` `.toml` to `data/steering_recipes/` and parses it back before returning. Since `71484d7` a recipe may hold only a rig or only a route; before that it needed a steer, a composition step or a preamble. `steering/recipes.py::delete_user_recipe_toml` removes a user file and never a built-in.

### The check

`bench/check_steering_recipes.py` runs on CPU: kinds and channels, cycle and depth refusals, composition precedence, the two guards, `default_erasure_strength`, and the save and delete round trip. It is indexed in [`../ops/checks.md`](../ops/checks.md).

---

## 5. Also changed on 2026-12-17

- **Audio re-dub polish.** `director/compiler.py::compile_audio_redub` now defaults the step count by whether the distilled path is used, so the undistilled polish arm no longer inherits the short distilled count. An explicit `steps` still wins. Asserted in `bench/check_director_studio.py`. User guide: [`../spatial_director_guide.md`](../spatial_director_guide.md).
- **Checks that were red.** Optional guide LoRAs that are not installed are skipped (`bench/check_lora_alpha.py`, `bench/check_model_files.py`), and unmanifested prompt-bank text files are reported as notes (`bench/build_prompt_bank.py`, `bench/check_prompt_docs_sync.py`).

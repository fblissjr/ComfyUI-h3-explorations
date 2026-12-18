# Encoder Steering v3 and Modular Recipes

Last updated: 2026-12-18 (written from the 2026-12-17 commits `16e2dae`..`71484d7`).

This page owns two things that landed on 2026-12-17: **Steering v3** of `MiniMaxH3SteerEncoder` ([`steering/midlayer.py`](../../steering/midlayer.py)) and the **4-channel recipe resolver** ([`steering/recipes.py`](../../steering/recipes.py)). The hub is [`../steering.md`](../steering.md). Numbers are not restated here: every default is named by the constant that holds it.

> **What is and is not shown.** Everything below is read from the code and its CPU checks (`bench/check_midlayer_steering.py`, `bench/check_steering_recipes.py`). No render record for v3 is tracked in this repository, so this page makes no claim about how v3 looks or sounds. Renders are judged by the owner's eye and ear across a multi-bus panel, never on one concept ([`../ops/eval_comparison.md`](../ops/eval_comparison.md)).

---

## 1. Where it sits in the stack

![The MiniMax H3 control stack](assets/h3_control_stack.svg)

- **Encoder steering** changes the prompt inside the `Qwen3-VL-32B` text encoder, on the `CLIP` wire, before the `TokenRefiner` and the DiT run. Why mid-layer, in the module's own words: the docstring at the top of [`steering/midlayer.py`](../../steering/midlayer.py).
- **Legacy post-refiner vectors** (`MiniMaxH3Steer`, [`steering/nodes.py`](../../steering/nodes.py)) change the rows after the refiner, on the `MODEL` wire. They stay as an experimental fallback; their mechanics are in [`how_pole_a_erasure_works.md`](how_pole_a_erasure_works.md) and [`comfyui_nodes_and_controls.md`](comfyui_nodes_and_controls.md).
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
| `strength` | How hard to push. Zero bypasses; a negative value pushes toward Pole A. |
| `target` | Which prompt rows move. `auto` reads the file's routing target. The choices are `steering/midlayer.py::MIDLAYER_TARGETS`. |
| `start_layer`, `end_layer` | The 1-based layer window. Narrowing it takes a slice of a concept. |
| `protect_dialogue` | Keeps `<d>` dialogue and speaker tags untouched. |
| `layer_weighting` | `snr` uses the stored layer weights; `flat` is the v1 behaviour. Added 2026-12-17. |
| `erasure_strength` | How much of the baseline subspace to soften before pushing. Zero is the v1 pure push. Added 2026-12-17. |

The two v3 inputs were appended at the end of the schema and are optional, so a graph saved before v3 still validates (AGENTS.md rule 5; `bench/check_node_ids.py`). Row 0 and vision tokens are never steered: `steering/midlayer.py::resolve_midlayer_row_mask`.

### Building a vector

```bash
"$COMFY/.venv/bin/python" bench/control_vectors.py build-midlayer <stem-or-toml> [--all]
```

- Flags and their defaults are in the `build-midlayer` parser of [`bench/control_vector/cli.py`](../../bench/control_vector/cli.py): `--layers`, `--body-frac`, `--snr-gamma`, `--max-layer-weight`, `--no-erasure`, `--erasure-anchors`, `--erasure-rank`, `--force`.
- A file is rebuilt when its `.toml` hash changed **or** its format is older than the current one ([`bench/control_vector/build_cmd.py`](../../bench/control_vector/build_cmd.py)), so every `/1` file upgrades on the next `--all`.
- The summary table now prints the peak layer and the number of erasure anchors per concept.
- The build honours `[routing].default_strength` from the `.toml` instead of overwriting it, and carries the optional `[routing].default_erasure_strength` (`steering/data.py::RoutingSpec`, `steering/midlayer.py::extract_midlayer_vectors_batch`).

### Shipped graphs

All three carry the v3 defaults and were regenerated from `workflows/build_workflows.py` on 2026-12-17:

- [`h3_text_to_video_pika_midlayer_steer_api.json`](../../workflows/h3_text_to_video_pika_midlayer_steer_api.json)
- [`h3_image_ref_plus_text_to_video_pika_midlayer_steer_api.json`](../../workflows/h3_image_ref_plus_text_to_video_pika_midlayer_steer_api.json)
- [`h3_image_t2i_midlayer_steer_api.json`](../../workflows/image/h3_image_t2i_midlayer_steer_api.json)

### Reading a v3 file with the word readout

`steering/xray.py::decode_safetensors` now reads a mid-layer file directly. It decodes the file's `mu50` tensor in encoder space and reports the peak layer, the pair agreement and the erasure rank from the file's metadata. Before 2026-12-17 it needed the legacy `vector.post_refiner` tensor, which a mid-layer file does not have. How the readout itself works: [`how_the_word_readout_works.md`](how_the_word_readout_works.md).

---

## 3. The concept bank after 2026-12-17

- `prompt_bank/control_vectors/` now holds the active `.toml` files that `bench/check_steering_v2.py` counts. The 16 added on 2026-12-17 are listed in [`preset_catalog_and_cli_reference.md`](preset_catalog_and_cli_reference.md), section 4.
- The 16 new concepts are built for the mid-layer path. `bench/check_steering_parity.py` accepts a stem that is missing from the legacy `bank/` when a current `midlayer/` file exists for it.
- Audio and camera-rig stems are hidden from the image model: `steering/constants.py::NON_H3_IMAGE_STEMS` (one list, shared by the parity check since 2026-12-17).
- A third-party pack that says `bus = "acting"` loads as `motion` (`steering/data.py::parse_routing_table`). Any other unknown bus is still refused.
- The legacy loader accepts a paired `erasure.vr_b` and `erasure.diag_b` (a Pole-B subspace) and refuses one without the other (`steering/extract.py::_validate_vector_payload`). No builder under `steering/` writes those tensors.
- `steering/mixer.py::BUILT_IN_MACRO_PRESETS` grew to 24 multi-bus presets. Each one is also registered as a `recipe/*` module (section 4).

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
5. `.toml` files in `prompt_bank/steering_recipes/` (tracked) and then `data/steering_recipes/` (user-saved, untracked).

### How a list of modules resolves

`steering/recipes.py::resolve_modules` takes the list and a family and returns a `steering/recipes.py::ResolvedH3Patch`.

1. **Expand.** Each recipe opens into its steps. A recipe's children are visited before its own inline settings, so the recipe's own settings win. Fixed on 2026-12-17 (`71484d7`); before that the parent was applied first and its children overrode it.
2. **Refuse runaway input.** Nesting deeper than `steering/recipes.py::MAX_COMPOSITION_DEPTH`, more modules than `steering/recipes.py::MAX_EXPANDED_MODULES`, or a cycle raises a `ValueError`.
3. **Merge left to right.** A later scalar replaces an earlier one. The same vector named twice keeps one entry, the later one. Preamble and add-on text is joined, and identical text is not repeated.
4. **Fit the family and drop conflicts.** See the table below.

The patch records `sources` (which module set each field), `shadowed` (what was replaced) and `dropped` (what was removed, with the reason).

| Dropped | When | Mirrors |
|---|---|---|
| A whole module | Its `families` does not include the requested family | |
| `rig`, `route`, audio vectors, soundscape add-ons | The family is `h3_image` | |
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

# Preset Catalog, File Contract, and CLI Reference

Last updated: 2026-12-19 (updated for post-`34f222de` / `34e5a7c0` pure-v3 `MiniMaxH3SteerEncoder`, canonical `video` / `h3_image` families, `H3_EXTRA_CV_DIRS` / `H3_EXTRA_RECIPE_DIRS`, and the 5-subcommand v3 CLI in `bench/control_vector/cli.py`).

All command-line operations live in [`bench/control_vectors.py`](../../bench/control_vectors.py) (with implementation modules under `bench/control_vector/`). Always invoke it with the ComfyUI virtualenv Python directly—never `uv run`.

---

## 1. CLI subcommands (`bench/control_vectors.py`)

| Subcommand | GPU? | Purpose & key flags |
|---|---|---|
| `build-midlayer` | Yes (encoder only — no DiT needed) | Build universal `Qwen3-VL-32B` mid-layer (`L15..L36`) v3 vectors into `models/control_vectors/midlayer/` from `.toml` path(s), stem(s), or `--all` (scanning `prompt_bank/control_vectors/`, `data/control_vectors/`, and `H3_EXTRA_CV_DIRS`). Key flags (`bench/control_vector/cli.py`): `--toml-dir`, `--out-dir`, `--layers 15..36`, `--body-frac 0.039`, `--snr-gamma 1.5`, `--max-layer-weight 2.0`, `--no-erasure`, `--erasure-anchors 6`, `--erasure-rank 4`, `--encoder`, `--device`, `--force`. Rebuilds automatically whenever the `.toml` SHA-256 or vector format version changes. |
| `status` | CPU (`--rebuild-stale` uses GPU) | Check v3 mid-layer control vector staleness against `.toml` sources (including `H3_EXTRA_CV_DIRS`) and `0664` group permissions; pass `--rebuild-stale` to rebuild stale/missing vectors and fix permissions. |
| `inspect` | **No (`< 15 ms` CPU)** | Inspect a saved v3 mid-layer `.safetensors` file by stem or path (prints format, quality, layers, `[routing]`, pairs, metrics, erasure anchor layers/rank, and CPU J-Lens X-Ray readout when `models/j_lens/j_lens_h3.safetensors` is present). Key flags: `--hold <stem>` (repeatable), `--hold-words`, `--hold-alpha`, `--prompt` (Prompt Receptor Scanning). |
| `generate-pairs` | `heylook` API or local LLM | Author a Gates A–D validated 10-pair `.md` / `.toml` pack (`heylook` default provider, or local `transformers`/`exllamav3` with [`h3_control_vector_system_prompt.md`](../system_prompts/h3_control_vector_system_prompt.md)). Key flags: `--concept`, `--from-concept`, `--llm-provider`, `--name`, `--out-md`, `--out-toml`, `--save-toml`, `--a-side`, `--b-side`, `--quality`, `--repair`, `--overwrite`. |
| `talisman` | Yes (~2.4 GB VRAM; 0 GB with `--dry-run`) | Synthesize `512x512` `Qwen3-VL-32B` vision-tower feature-map ("talisman") PNGs from v3 mid-layer vector stem(s)/paths or directly from `--words` / `--against-words` / `--hold-words`. Key flags: `--target-mode {blend,wiener,encoder}`, `--mode {smooth,rawpx,both}`, `--size 512`, `--steps 120`, `--save-scrambled`, `--out-dir`, `--dry-run`. |

*(Historical migration note: legacy 1D post-refiner CLI subcommands — `build`, `from-prompt`, `make`, `make-media`, `words`, `sculpt`, `grade`, `from-md`, `rebuild`, and `build-j-lens` — were retired in `34e5a7c0` alongside `MiniMaxH3Steer` and `models/control_vectors/bank/`. Browser authoring & inspection live in `/lab` inside H3 Pocket Console — see [`studio_ui_guide.md`](studio_ui_guide.md).)*

---

## 2. Mid-layer `.safetensors` filename and metadata contract (`h3-midlayer-vector/2`)

Built vectors live in `<ComfyUI>/models/control_vectors/midlayer/` (auto-registered in `folder_paths` by `steering/midlayer.py::register_control_vectors_folder`):

```text
models/control_vectors/midlayer/<stem>__qwen3vl_l15_36.safetensors
```

Example: `film_16mm_1974__qwen3vl_l15_36.safetensors` (presented in `MiniMaxH3SteerEncoder.vector` as the bare stem `film_16mm_1974`; one ~460 KB file serves `video` (`t2va`, `fl2va`, `ref2va`, Base & Pika) and `h3_image` identically).

### Tensors stored inside each v3 `.safetensors` file (`steering/midlayer.py::MidLayerVector`)
Written by `steering/midlayer.py::save_midlayer_vector` and loaded by `steering/midlayer.py::load_midlayer_vector`:
- `u_hat` (`float32 [num_layers, 5120]`): per-layer unit direction (`L15..L36`, after per-layer `[[hold]]` SVD orthogonalization).
- `body_norm` (`float32 [num_layers]`): extraction median body-token L2 norm per layer (anchoring `strength = 1.0` at `0.039 * body_norm[l]`).
- `raw_norm` (`float32 [num_layers]`): raw mean-pair-difference norm per layer.
- `mu50` (`float32 [5120]`, optional): `layers.49` (`L50`) encoder-cut summary direction used by CPU J-Lens X-Ray (`steering/xray.py::decode_safetensors`) and `talisman`.
- `layer_weight` (`float32 [num_layers]`): empirical PairCos SNR weights (mean `1.0`, capped at `MIDLAYER_MAX_LAYER_WEIGHT = 2.0`).
- `layer_pair_cos` (`float32 [num_layers]`): mean pairwise cosine per layer.
- `erasure_layers` (`int64 [K]`): 1-based stratified anchor layer indices (`K <= MIDLAYER_ERASURE_ANCHOR_COUNT = 6`).
- `erasure_vr` (`float32 [K, r_max, 5120]`): orthonormal Pole-A Contrastive-PCA basis per anchor layer (`r_max <= MIDLAYER_ERASURE_MAX_RANK = 4`, holds projected out first).
- `erasure_diag` (`float32 [K, r_max]`): ridge weights in `[0, 1]`.

*(Backward compatibility: `/1` files (`steering/midlayer.py::MIDLAYER_LEGACY_FORMAT_VERSION`) without `layer_weight` or `erasure_*` still load and run with flat weights and no erasure; `build-midlayer --all` upgrades them to `h3-midlayer-vector/2`.)*

### JSON metadata (`h3_midlayer_json`)
Stored inside `.safetensors` metadata under `h3_midlayer_json` (`steering/midlayer.py::read_midlayer_metadata`):
- `format` (`"h3-midlayer-vector/2"`), `encoder` (`"qwen3vl_32b"`), `name`, `quality`, `layers`, `body_frac_per_layer`.
- `routing`: `{bus, target, families, default_strength, default_erasure_strength}` carried from the source `.toml` (`steering/data.py::RoutingSpec`; canonical families are `steering/constants.py::CANONICAL_FAMILIES` = `("video", "h3_image")`, and `bus = "acting"` normalizes to `"motion"` via `steering/data.py::parse_routing_table`).
- `pairs`: `{path, sha256, n_pairs, n_holds}` (used by `status` and `build-midlayer` for staleness detection).
- `metrics` (`snr_peak_layer`, `mean_pair_cos_mid`, `split_half_cos_mid`, etc.) and `erasure_config` (`anchors`, `max_rank`, `contrastive_alpha`).

### Bank & recipe discovery paths (`H3_EXTRA_CV_DIRS`, `H3_EXTRA_RECIPE_DIRS`)
- **Concept pair `.toml` banks:** discovered in `prompt_bank/control_vectors/` (tracked), `data/control_vectors/` (local untracked), and any `os.pathsep`-delimited directories set in `H3_EXTRA_CV_DIRS` (`bench/control_vector/helpers.py::_extra_cv_toml_dirs`, loaded after `h3.env`).
- **Modular 4-channel recipes (`.toml`):** discovered in `prompt_bank/steering_recipes/` (tracked), `data/steering_recipes/` (user-saved), and any `os.pathsep`-delimited directories set in `H3_EXTRA_RECIPE_DIRS` (`steering/recipes.py::_extra_recipe_dirs`, loaded after `h3.env`).

---

## 3. Concept bank overview, bus routing, and CPU checks

Run `bench/control_vectors.py status` for the live count and staleness status of all tracked (`prompt_bank/control_vectors/*.toml`) and local/extra concept banks. Every tracked pack declares a 3-bus `[routing]` block (`look`, `motion`, or `audio`) validated by `steering/data.py::parse_routing_table` and `steering/data.py::lint_pair_set`.

General operating guidance by concept family (using `MiniMaxH3SteerEncoder` with `target = "auto"`, `layer_weighting = "snr"`, `erasure_strength = 0.35`, and `MiniMaxH3ReleaseReferences` when `<Picture N>`/`<Video N>` refs are present):

| Category | Representative stems (`prompt_bank/control_vectors/<stem>.toml`) | Auto `target` | Typical `strength` | `ReleaseReferences` (`ref2va`) notes |
|---|---|---|---|---|
| **Optical, film stocks & tone utilities** (`look`) | `blacklight_uv_rave`, `cursed_cctv`, `de_llm_slop`, `film_16mm_1974`, `film_16mm_1974_neutral` *(holds `warm_colour_cast`)*, `look_amber_candlelight`, `miniature_tiltshift`, `noir`, `thermal_infrared`, `vhs_1991_camcorder`, `x_ray_fluoroscope` | `scene_only` (`t2va`); override `description_only` on `ref2va` to keep `<Subject 1>` clean | `0.8 .. 1.3` | Keep `<Picture 1>` `end_percent = 1.0` |
| **Lighting, weather & environments** (`look`) | `bioluminescent_glow`, `cyberpunk_neon_rain`, `env_torrential_rain_drench`, `golden_hour_glow`, `heavy_blizzard`, `power_outage_flashlight`, `strobe_club_pulse`, `sunken_coral_reef`, `underwater_submerged` | `scene_only` (`t2va`); `description_only` (`ref2va`) | `0.9 .. 1.4` | Keep `1.0` for lighting/weather; `0.33 .. 0.67` for full-world immersion |
| **Stop-motion, animation & material morphs** (`look`) | `charcoal_sketch_animated`, `claymation_stopmotion`, `crystallize_ice`, `felt_muppet`, `knitted_wool_world`, `mercury_liquid_chrome`, `molten_lava_golem`, `rubber_hose_1930s`, `toy_brick_world`, `watercolor_wash` | `scene_only` | `1.0 .. 1.5` | Lower `end_percent = 0.16 .. 0.33` to loosen pixel lock on `ref2va` (unsteered `tags == 0` vision tokens still preserve identity) |
| **Body morphs, physics & comedy** (`motion`) | `balloon_head_inflate`, `chaos_panic`, `elastic_neck_stretch`, `fever_melt`, `head_swell`, `infomercial_fail`, `magnetic_attraction`, `pyro_chain_explosions`, `smoke_dissolve`, `sudden_takeoff_flight`, `wind_tunnel_gale`, `youtube_overhype_influencer`, `zero_gravity` | `description_only` | `0.9 .. 1.4` | `0.16 .. 0.33` for silhouette morphs; `0.50 .. 1.0` for physics |
| **Camera rig movement** (`motion`, video only) | `handheld_documentary_zoom` | `description_only` | `0.8 .. 1.2` | Keep `1.0` (hidden on `h3_image` via `steering/constants.py::NON_H3_IMAGE_STEMS`) |
| **Acoustic space & vocal delivery** (`audio`, video only) | `auctioneer_rapid_patter`, `operatic_bellow`, `pyro_klaxon_audio`, `reverb_cathedral`, `vocal_strain`, `whisper_asmr` | `soundscape_only` (or `description_only` for vocal delivery) | `0.9 .. 1.3` | Keep `1.0` (video only; hidden on `h3_image` via `steering/constants.py::NON_H3_IMAGE_STEMS`) |

Offline CPU verification suites (run with `CUDA_VISIBLE_DEVICES=`):
```bash
CUDA_VISIBLE_DEVICES= /path/to/comfy-venv/bin/python bench/check_midlayer_steering.py
CUDA_VISIBLE_DEVICES= /path/to/comfy-venv/bin/python bench/check_steering_recipes.py
```

---

## 4. Surreal concept packs added 2026-12-17 & macro presets

Sixteen surreal packs were added to `prompt_bank/control_vectors/` in `93d5673` for `MiniMaxH3SteerEncoder` (the tracked library has since continued to grow — check `bench/control_vectors.py status` for the current count). Each pack's `bus`, `target`, `families`, and `default_strength` are read from its own `[routing]` table:

| `bus` | Stems | `[routing].target` | Families |
|---|---|---|---|
| `look` (surreal materials and renders) | `cracked_porcelain_kintsugi`, `deli_meat_world`, `gelatin_aspic_world`, `googly_eye_velvet_taxidermy`, `mycelium_fungal_overgrowth`, `prismatic_kaleidoscope_mirrors`, `ps1_lowpoly_vertex_jitter`, `vintage_anatomical_cutaway` | `scene_only` | `video`, `h3_image` |
| `motion` | `butterfly_swarm_eruption`, `marionette_string_twitch`, `polite_ragdoll_fold`, `prop_clone_cascade` | `description_only` | `video`, `h3_image` |
| `audio` | `helium_squeak_voice` (`description_only`), `modem_screech_laugh_track`, `rubber_duck_cartoon_foley`, `shortwave_numbers_radio` | `soundscape_only` unless noted | `video` only (`steering/constants.py::NON_H3_IMAGE_STEMS`) |

- The eight `look` packs carry calibrated `[routing].default_strength` values above `1.0`; `build-midlayer` preserves `[routing].default_strength` and optional `default_erasure_strength`.
- `steering/recipes.py::BUILT_IN_MACRO_PRESETS` holds the 24 built-in multi-bus presets combining these packs, and each preset is auto-registered as a `recipe/*` module in [`steering/recipes.py`](../../steering/recipes.py) (see [`encoder_steering_v3_and_recipes.md`](encoder_steering_v3_and_recipes.md), section 4).

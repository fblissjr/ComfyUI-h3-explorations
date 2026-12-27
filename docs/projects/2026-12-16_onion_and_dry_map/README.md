# Onion & DRY Architecture Map (2026-12-16)

Synthesized from three codebase audits across the Python pack, `app/` backend, and `app/web/src/` frontend.
Every symbol and file below resolves on disk (`bench/check_doc_links.py`).

## 1. Landed Today (2026-12-16 Studio & Heylook Consolidation)

1. **Unified Heylook stream/repair/provenance core (`heylook_client.py`):**
   - `heylook_client.py::stream_heylook_with_repair` and `heylook_client.py::prepare_heylook_images_with_meta` now back `heylook_client.py::run_heylook_chat`, `h3_image_nodes.py::expand_image_prompt`, `auto_edit_prompt.py::run_auto_edit_rewrite` (upgraded to `/v1/models/{id}/image-plan`), and `app/heylook_bridge.py`.
   - `heylook_client.py::build_heylook_provenance` derives `sent_images` directly from `messages[0].content` wire blocks alongside `sent_briefs`.
   - `app/prompt_templates.py::slot_wire_policy` and `app/prompt_templates.py::resolve_video_mode` replace duplicated mode/label rules.
2. **Frontend single media plan, per-task `+3D Sight`, & DRY cleanup (`app/web/src/`):**
   - `app/web/src/mediaPlan.ts` (`buildMediaPlan`, `computeGeneratorPictureWiring`, `resolveStoredPictureRefs`) unifies `MediaTray`, `PromptCard`, `request.ts`, `app/web/src/store.ts::reuseTake`, and `TakeInspector.tsx` 2× Remix (restoring original RGB refs on Layout-only takes).
   - `useSpatial3D` and `spatial3DSummary` live per-task in `app/web/src/document.ts` / `app/web/src/store.ts` (eliminating Image ↔ Video cross-tab bleed).
   - Frontend DRY Slices 1–3 (`app/` commits `4bd9afe`, `f8004d2`, `d9d57bc`, `e0cb215`): unified `effectivePromptToSend` & `selectActiveOverrides`, per-task ephemeral state parking + `setWorkflowKey` in `forkStillToVideo` / `continueNextBeat`, shared `HeylookRewritePanel`, and decomposed `TakeCompareStage` / `TakeRemixDrawer` / `replayRequest`.
3. **Studio Backend DRY Slices B1–B3 (`app/` commits `fc7ae42`, `8708574`, `0de0c1d` & root `12be5ed6`):**
   - `app/comfy_client.py` (`upload_temp_file`, `submit_prompt`, `fetch_queue`, `fetch_temp_bytes`) centralizes ComfyUI HTTP calls across `app/server.py`, `app/cv_lab.py`, and `app/heylook_bridge.py`, and `app/studio.sh` detaches uvicorn with `setsid`.
   - `app/payload_schemas.py` extracts the 9 `normalize_*` payload schemas and constants behind shared strict/lenient coercers (shrinking `app/studio_db.py` to `1,553` lines while keeping compatibility re-exports).
   - `heylook_client.py::SAMPLER_FIELD_SPECS`, `heylook_client.py::build_sampler_field_specs`, `heylook_client.py::parse_sampler_field`, and `heylook_client.py::build_sampler_overrides` form the single sampler schema & coercion source of truth for `app/heylook_bridge.py` and `app/studio_db.py::StudioDB.save_heylook_profile`.
4. **Native CodecOPSD Pruning, Spark-Attn Promotion, & Studio Wiring (`cb16c65d`, `4b61d772`, `app/` `b8da43d`):**
   - `codec_prune.py` adds composable CPU pruning (`MiniMaxH3PruneReferences`, `MiniMaxH3LoRABranch` `row_scope="ref_img"`): `3.28x` faster sampler on `MiniMax-H3-Image` (`35.385s -> 10.790s`) and `1.67x` faster on `Ref2VA` with `MiniMaxH3Sol` (`251.408s -> 150.376s`). The initial opt-in duplicate workflows (`h3_image_edit_pruned_api.json`, `h3_ref_video_motion_pruned_api.json`) were folded into [`h3_image_edit_api.json`](../../../workflows/image/h3_image_edit_api.json) and [`h3_ref_video_motion_api.json`](../../../workflows/h3_ref_video_motion_api.json) and retired on `2026-12-27`.
   - Promoted `spark-attn` (`4b61d772`, `workflows/h3_config.py::SPARK_NODES`) across video-ref and pruned `MiniMaxH3Sol` workflows.
   - Wired lean CodecOPSD + `row_scope` into Studio (`b8da43d`): `app/payload_schemas.py::normalize_codec_pruning_dict`, `app/graph_builder.py::_wire_codec_pruning` (automatically keeping `layout_only` slots from `picture_layout_sources` and splicing `MiniMaxH3PruneReferences`), `app/graph_builder.py::_wire_extra_loras`, OpenAPI + generated UI types, and `app/web/src/components/OverridesDialog.tsx`.
5. **Python Pack DRY Slices P1–P2 (root commits `7971834f`, `804ba6a7`):**
   - `h3_layout.py::ensure_packed_layout` and `h3_layout.py::drop_layout_segments` + `steering/hooks.py::step_in_window` unify `PackedLayout` reconstruction, segment-drop loops, and step-window gating across `steering/nodes.py`, `audio_ref_router.py`, `audio_freeze_song.py`, and `codec_prune.py`.
   - `steering/hooks.py::delegate_attention_override`, `steering/hooks.py::check_double_block_compatible`, and `steering/hooks.py::check_runtime_conflicts` unify container delegation, `double_block` compatibility checks, and step-time conflict guards across `steering/spatial_query_router.py`, `steering/live_policy.py`, `steering/lse_surgery.py`, `steering/query_router.py`, `steering/nodes.py`, `audio_ref_router.py`, `reference_binding.py`, and `attention.py`.
6. **Python Pack DRY Slices P3, P4, & P6 (root commits `2f3f881e`, `2a965d17`, & follow-up shim commit):**
   - `h3_spans.py::resolve_hf_tokenizer`, `h3_spans.py::lookup_span_masks`, `h3_spans.py::bind_span_masks_to_meta`, `h3_spans.py::transform_span_masks_1d`, and `h3_spans.py::match_phrases_in_pieces` unify span-mask binding/padding/slicing, lookup chains, and substring phrase matching across `h3_lens.py` (`_attach_lens_span_masks`, `_slice_span_masks_drop_row0`), `steering/encode.py`, `steering/lse_surgery.py`, and `steering/nodes.py`.
   - `h3_prompt_contract.py::ALL_SECTIONS`, `h3_prompt_contract.py::ALL_RETENTION_MARKERS`, `h3_prompt_contract.py::SECTION_HEADER_RE`, `h3_prompt_contract.py::SECTION_HEADER_PREFIXES` + `heylook_client.py::strip_leading_think` / `heylook_client.py::strip_simple_fence` unify H3 section/retention grammar and `<think>`/fence stripping across `h3_spans.py`, `h3_prompt_edit.py`, `auto_edit_prompt.py`, `h3_image_nodes.py`, and `steering/constants.py`.
   - `_steering_shim.py::ensure_steering_pkg` replaces the four duplicated Option-B package shims (`control_vector_nodes.py`, `steer_attention_hooks.py`, `j_lens.py`, `control_vectors.py`), `steering/nodes.py` imports `STEER_*` from `steering/constants.py`, and dead `_extract_vision_tensors_from_references` was removed from `auto_edit_prompt.py`.
7. **Studio Backend DRY Slice B4 & Graph-Builder Split (`app/` commits `f50460f`, `d1aae50`):**
   - Extracted `app/graph_inspect.py` (`app/graph_inspect.py::find_audio_vae_wire`, `app/graph_inspect.py::alloc_node_id`), `app/recipes.py::parse_sigmas_list`, and `app/recipes.py::sigmas_step_count`; switched `app/graph_lens.py` to top-level imports from `app/graph_inspect.py` (breaking the `graph_builder` ↔ `graph_lens` cycle).
   - Split steering/Mixer helpers into `app/graph_steering.py` and video/image FX/pruning/camera helpers into `app/graph_video_fx.py` while keeping compatibility re-exports on `app/graph_builder.py` (`3,796` -> `1,282` lines), and mapped `MiniMaxH3PruneReferences` in `app/web/src/steps.ts`.
8. **Studio Backend Slice B1 `heylook_bridge.py` Split (`app/` commit `52d232a`):**
   - Split `app/heylook_bridge.py` (`2,424` -> `120`-line compatibility facade) into cycle-free `app/heylook_settings.py` (`514` lines), `app/heylook_expanders.py` (`1,037` lines), and `app/heylook_flight.py` (`947` lines) while preserving `monkeypatch` hooks on `heylook_bridge` (`HEYLOOK_STREAM_TIMEOUT`, `fetch_temp_upload_bytes`, `DEFAULT_HEYLOOK_SETTINGS_PATH`, `_pt`, `_hc`).
9. **Studio Backend Slice B2 `server.py` Route Split (`app/` commit `782e23c`):**
   - Split `app/server.py` (`3,684` -> `386`-line entrypoint, SPA static routes, app factory, and compatibility facade) into cycle-free `app/routes_studio.py` (`1,300` lines), `app/routes_heylook.py` (`566` lines), and `app/routes_media.py` (`1,683` lines) while preserving dynamic test `monkeypatch` hooks via `app/routes_studio.py::_server_attr`.
10. **Python Pack DRY Slice P5 (root commit `b4028541`):**
    - Unified audio VAE encode prep (`h3_audio_vae.py::condition_audio_level`, `h3_audio_vae.py::right_pad_to_hop`, `h3_audio_vae.py::prepare_audio_for_vae_encode`) across `guide_latent.py::_encode_guide_audio_aligned`, `reference_conditioning.py::_encode_ref_audio_aligned`, and `audio_freeze.py::condition_level` / `MiniMaxH3EncodeAudioTrack.execute`.
    - Read `H3-Image` Qwen3-VL grid bounds (`H3_IMAGE_QWEN_GRID`, `H3_IMAGE_QWEN_MIN_PIXELS`, `H3_IMAGE_QWEN_MAX_PIXELS`) from `reference_geometry.py::release_qwen_grid_bounds` inside `reference_encode.py`.
    - Delegated `attention.py::_flash_or_exact_lse_bhnd` to `steering/lse_surgery.py::lse_attention_bhnd`.
11. **Encoder Gate Hardening, Sage Deprecation, & Pure-PyTorch `steering` (root commit `a74d6ce8`):**
    - Removed the brittle raw `Llama2_.forward` source-hash pin in `bench/check_reference_encode.py` / `reference_encode.py` (which churned on unrelated ComfyUI LLM generation changes) while keeping `Attention.forward` and `TransformerBlock.forward` pinned and keeping live `small_model_cases` behavioral parity (`< 1e-5`).
    - Deprecated `sage_attention.py::MiniMaxH3SageAttention` (`is_deprecated=True`, preserving `node_id` and inputs), retired Sage-only checks (`bench/check_override_routing.py`, `bench/check_lowvram_handoff.py`, `bench/check_correctness.py`), updated `docs/ops/checks.md`, and moved `lse_surgery` / `query_router` imports inside `steering/__init__.py::__getattr__` so pure-PyTorch `steering` callers never pull in `comfy_api`.
12. **Studio Backend Slice B5 `cv_lab.py` Split & Registry/Camera DRY (`app/` commit `091c531`):**
    - Split `app/cv_lab.py` (`2,635` -> `141`-line compatibility facade) into cycle-free `app/lab_store.py` (`343` lines), `app/lab_xray.py` (`454` lines), `app/lab_pairs_and_search.py` (`531` lines), `app/lab_jobs.py` (`401` lines), and `app/routes_lab.py` (`1,056` lines) with dynamic `app/lab_store.py::_cv_lab_attr` monkeypatch hooks and shared locks/caches.
    - Consolidated the three identical module loaders in `app/camera_preview.py` behind `app/camera_preview.py::_load_pack_module`, and replaced private `h3_studio.cv_lab` cache poking in `app/registry.py::invalidate_all` with `app/registry.py::register_cache_invalidator` (using non-recursive `app/lab_store.py::_clear_local_bank_caches`).
    - Closed Backend B3 (`app/studio_db.py`) as already satisfied: all `9` normalizers already live in `app/payload_schemas.py` (`app/` commit `8708574`), leaving only thin SQLite/JSON persistence in `app/studio_db.py`.

---

## 2. Remaining High-Leverage DRY Targets (By Layer)

### A. Python Pack Root & `steering/`

*All Pack Priorities #1–#6 are complete.*

---

### B. Studio Backend (`app/*.py`)

*All Studio Backend Priorities B1–B5 are complete.*

---

### C. Studio Frontend (`app/web/src/`) — Paused Pending Replanning

| Priority | Duplicated Onion / Drift | Canonical Target & Clean Component Split |
| :--- | :--- | :--- |
| **1** | **Numeric input standardization** *(`effectivePromptToSend`, `selectActiveOverrides`, and frame clamping landed in `4bd9afe`)* | Standardize `SpecField.tsx` onto `BufferedNumberInput` |
| **2** | **`TASK_LEVEL_OVERRIDES` normalization** *(per-task ephemeral parking, `setWorkflowKey` in fork/continue, and `HeylookRewritePanel` landed in `f8004d2`–`d9d57bc`)* | Move remaining `TASK_LEVEL_OVERRIDES` fields onto `TaskDocument` |
| **3** | **Remaining oversized components** *(`TakeCompareStage` / `TakeRemixDrawer` / `replayRequest` landed in `e0cb215`)* | Split `SpatialSplitCard.tsx` (`SpatialBoxStage` / `SpatialSelfMaskPanel`) and `CameraTrajectorySheet.tsx` (`CameraSplatViewport` / `CameraTopDownPad` / `CameraBeatCurvePanel`) |

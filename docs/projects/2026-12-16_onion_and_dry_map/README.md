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
   - `codec_prune.py` adds composable CPU pruning (`MiniMaxH3PruneReferences`, `MiniMaxH3LoRABranch` `row_scope="ref_img"`): `3.28x` faster sampler on `MiniMax-H3-Image` (`35.385s -> 10.790s`) and `1.67x` faster on `Ref2VA` with `MiniMaxH3Sol` (`251.408s -> 150.376s`), plus opt-in workflows ([`h3_image_edit_pruned_api.json`](../../../workflows/image/h3_image_edit_pruned_api.json), [`h3_ref_video_motion_pruned_api.json`](../../../workflows/h3_ref_video_motion_pruned_api.json)).
   - Promoted `spark-attn` (`4b61d772`, `workflows/h3_config.py::SPARK_NODES`) across video-ref and pruned `MiniMaxH3Sol` workflows.
   - Wired lean CodecOPSD + `row_scope` into Studio (`b8da43d`): `app/payload_schemas.py::normalize_codec_pruning_dict`, `app/graph_builder.py::_wire_codec_pruning` (automatically keeping `layout_only` slots from `picture_layout_sources` and splicing `MiniMaxH3PruneReferences`), `app/graph_builder.py::_wire_extra_loras`, OpenAPI + generated UI types, and `app/web/src/components/OverridesDialog.tsx`.
5. **Python Pack DRY Slices P1–P2 (root commits `7971834f`, `804ba6a7`):**
   - `h3_layout.py::ensure_packed_layout` and `h3_layout.py::drop_layout_segments` + `steering/hooks.py::step_in_window` unify `PackedLayout` reconstruction, segment-drop loops, and step-window gating across `steering/nodes.py`, `audio_ref_router.py`, `audio_freeze_song.py`, and `codec_prune.py`.
   - `steering/hooks.py::delegate_attention_override`, `steering/hooks.py::check_double_block_compatible`, and `steering/hooks.py::check_runtime_conflicts` unify container delegation, `double_block` compatibility checks, and step-time conflict guards across `steering/spatial_query_router.py`, `steering/live_policy.py`, `steering/lse_surgery.py`, `steering/query_router.py`, `steering/nodes.py`, `audio_ref_router.py`, `reference_binding.py`, and `attention.py`.

---

## 2. Remaining High-Leverage DRY Targets (By Layer)

### A. Python Pack Root & `steering/`

| Priority | Duplicated Onion / Drift | Canonical Target | Est. Deletable |
| :--- | :--- | :--- | :--- |
| **3** | **Span-mask attachment/lookup & CPU phrase tokenization:** `h3_spans.py::attach_span_masks` vs manual attachment in `steering/encode.py::encode_conditioning_for_vector` and `h3_lens.py` + 3 token-piece alignment copies (`h3_spans.py::phrase_token_mask`, `steering/lse_surgery.py::locate_clause_token_span`, `steering/live_policy.py::resolve_phrase_token_indices`) | `h3_spans.py` (configurable word-boundary vs substring predicate) | ~180–220 lines |
| **4** | **H3 prompt section/tag grammar & `<think>`/fence strippers:** `h3_prompt_contract.py` regexes/sections duplicated in `h3_prompt_edit.py`, `auto_edit_prompt.py`, `steering/constants.py`; 3 `<think>`/fence loops (`heylook_client.py::unwrap_reply_fence`, `auto_edit_prompt.py`, `h3_image_nodes.py::tidy_expander_reply`) | `h3_prompt_contract.py` + `heylook_client.py` | ~155–185 lines |
| **5** | **Audio conditioning prep, `H3-Image` grid bounds, & LSE kernels:** `reference_conditioning.py`, `guide_latent.py`, `audio_freeze.py` hop-pad/clip/DC guards (`audio_freeze.py` downmixes `>2` ch while the other two reject); `reference_encode.py` hardcoding Qwen grid bounds instead of `reference_geometry.py`; LSE attention/merge split between `attention.py` and `steering/lse_surgery.py` | `h3_audio_vae.py`, `reference_geometry.py`, `steering/lse_surgery.py` / `attention.py` | ~250–340 lines |
| **6** | **Option-B `_ensure_steering_pkg()` shims & dead code:** 4 identical shims (`control_vector_nodes.py`, `steer_attention_hooks.py`, `j_lens.py`, `control_vectors.py`); `STEER_*` constants duplicated between `steering/nodes.py` and `steering/constants.py`; unused `auto_edit_prompt.py::_extract_vision_tensors_from_references` | `steering/constants.py` + small shared loader | ~110 lines |

---

### B. Studio Backend (`app/*.py`)

| Priority | Duplicated Onion / Drift | Canonical Target & Clean File Split |
| :--- | :--- | :--- |
| **1** | **`app/heylook_bridge.py` file split** *(single `SAMPLER_FIELD_SPECS` / `heylook_client.py::build_sampler_field_specs` / coercion source landed in `12be5ed6` + `0de0c1d`)* | Split `app/heylook_bridge.py` into `heylook_settings.py`, `heylook_flight.py`, `heylook_expanders.py` |
| **2** | **`app/server.py` route split** *(ComfyUI HTTP calls now centralized in `app/comfy_client.py` via `fc7ae42`)* | Split `app/server.py` into `routes_media.py`, `routes_studio.py`, `routes_heylook.py`, and thin entrypoint |
| **3** | **DB-only `app/studio_db.py` cleanup** *(`9` normalizers extracted to `app/payload_schemas.py` via `8708574`)* | Keep schema normalization in `app/payload_schemas.py`; keep `app/studio_db.py` purely SQLite |
| **4** | **`app/graph_builder.py` ↔ `app/recipes.py` ↔ `app/graph_lens.py`:** 5 `ManualSigmas` step parsers, 4 size/length inspectors, 3 parallel control-vector wiring paths, 2 verbatim AudioVAE lookups, and circular `graph_builder` ↔ `graph_lens` import | `app/graph_inspect.py`, `app/graph_steering.py`, `app/graph_video_fx.py`, `app/comfy_schema.py` |
| **5** | **`app/cv_lab.py` & `app/camera_preview.py`:** 3-hop vector/TOML indirection (`cv_lab` → `heylook_bridge` → `registry`), duplicated `LensRun`/`LensBlend` routes, `registry.py` clearing private caches by name (`_LAB_STATE_LOCK`), 3 identical module loaders in `app/camera_preview.py` | Shared `CacheRegistry` in `app/registry.py`; split `cv_lab.py` into `lab_xray.py`, `lab_pairs_and_search.py`, `lab_jobs.py` |

---

### C. Studio Frontend (`app/web/src/`)

| Priority | Duplicated Onion / Drift | Canonical Target & Clean Component Split |
| :--- | :--- | :--- |
| **1** | **Numeric input standardization** *(`effectivePromptToSend`, `selectActiveOverrides`, and frame clamping landed in `4bd9afe`)* | Standardize `SpecField.tsx` onto `BufferedNumberInput` |
| **2** | **`TASK_LEVEL_OVERRIDES` normalization** *(per-task ephemeral parking, `setWorkflowKey` in fork/continue, and `HeylookRewritePanel` landed in `f8004d2`–`d9d57bc`)* | Move remaining `TASK_LEVEL_OVERRIDES` fields onto `TaskDocument` |
| **3** | **Remaining oversized components** *(`TakeCompareStage` / `TakeRemixDrawer` / `replayRequest` landed in `e0cb215`)* | Split `SpatialSplitCard.tsx` (`SpatialBoxStage` / `SpatialSelfMaskPanel`) and `CameraTrajectorySheet.tsx` (`CameraSplatViewport` / `CameraTopDownPad` / `CameraBeatCurvePanel`) |

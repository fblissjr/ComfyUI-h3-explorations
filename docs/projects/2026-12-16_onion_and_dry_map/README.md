# Onion & DRY Architecture Map (2026-12-16)

Synthesized from three codebase audits across the Python pack, `app/` backend, and `app/web/src/` frontend.
Every symbol and file below resolves on disk (`bench/check_doc_links.py`).

## 1. Landed Today (2026-12-16 Studio & Heylook Consolidation)

1. **Unified Heylook stream/repair/provenance core (`heylook_client.py`):**
   - `heylook_client.py::stream_heylook_with_repair` and `heylook_client.py::prepare_heylook_images_with_meta` now back `heylook_client.py::run_heylook_chat`, `h3_image_nodes.py::expand_image_prompt`, `auto_edit_prompt.py::run_auto_edit_rewrite` (upgraded to `/v1/models/{id}/image-plan`), and `app/heylook_bridge.py`.
   - `heylook_client.py::build_heylook_provenance` derives `sent_images` directly from `messages[0].content` wire blocks alongside `sent_briefs`.
   - `app/prompt_templates.py::slot_wire_policy` and `app/prompt_templates.py::resolve_video_mode` replace duplicated mode/label rules.
2. **Frontend single media plan & per-task `+3D Sight` state (`app/web/src/`):**
   - `app/web/src/mediaPlan.ts` (`buildMediaPlan`, `computeGeneratorPictureWiring`, `resolveStoredPictureRefs`) unifies `MediaTray`, `PromptCard`, `request.ts`, `app/web/src/store.ts::reuseTake`, and `TakeInspector.tsx` 2× Remix (restoring original RGB refs on Layout-only takes).
   - `useSpatial3D` and `spatial3DSummary` live per-task in `app/web/src/document.ts` / `app/web/src/store.ts` (eliminating Image ↔ Video cross-tab bleed).

---

## 2. Remaining High-Leverage DRY Targets (By Layer)

### A. Python Pack Root & `steering/`

| Priority | Duplicated Onion / Drift | Canonical Target | Est. Deletable |
| :--- | :--- | :--- | :--- |
| **1** | **DiT attention override passthrough, `double_block` adapters & asymmetric conflict guards:** 7 `optimized_attention_override` wrappers (`steering/hooks.py::make_steer_attention_override`, `steering/spatial_query_router.py`, `steering/live_policy.py`, `audio_ref_router.py::make_audio_ref_router_override`, `steering/lse_surgery.py`, `reference_binding.py::make_override`, `attention.py::make_lse_balance_override`) + 3 `double_block` compatibility checks + 6 disagreeing `_h3_*_rt` conflict checks | `steering/hooks.py` (`delegate_attention_override`, shared `double_block` compatibility check, single runtime-conflict table) | ~350–450 lines |
| **2** | **`PackedLayout` segment-drop & `step_in_window` copies:** 3 verbatim `copy.copy(orig_layout)` + `PackedLayout(*target_sig)` loops (`steering/nodes.py`, `audio_ref_router.py`, `audio_freeze_song.py`) + 3 copies of `steering/hooks.py::step_in_window` (`steering/nodes.py`, `audio_freeze_song.py`) | `h3_layout.py` (`ensure_packed_layout`, `drop_layout_segments`) + `steering/hooks.py::step_in_window` + `block_spec.py::parse_blocks` | ~295–325 lines |
| **3** | **Span-mask attachment/lookup & CPU phrase tokenization:** `h3_spans.py::attach_span_masks` vs manual attachment in `steering/encode.py::encode_conditioning_for_vector` and `h3_lens.py` + 3 token-piece alignment copies (`h3_spans.py::phrase_token_mask`, `steering/lse_surgery.py::locate_clause_token_span`, `steering/live_policy.py::resolve_phrase_token_indices`) | `h3_spans.py` (configurable word-boundary vs substring predicate) | ~180–220 lines |
| **4** | **H3 prompt section/tag grammar & `<think>`/fence strippers:** `h3_prompt_contract.py` regexes/sections duplicated in `h3_prompt_edit.py`, `auto_edit_prompt.py`, `steering/constants.py`; 3 `<think>`/fence loops (`heylook_client.py::unwrap_reply_fence`, `auto_edit_prompt.py`, `h3_image_nodes.py::tidy_expander_reply`) | `h3_prompt_contract.py` + `heylook_client.py` | ~155–185 lines |
| **5** | **Audio conditioning prep, `H3-Image` grid bounds, & LSE kernels:** `reference_conditioning.py`, `guide_latent.py`, `audio_freeze.py` hop-pad/clip/DC guards (`audio_freeze.py` downmixes `>2` ch while the other two reject); `reference_encode.py` hardcoding Qwen grid bounds instead of `reference_geometry.py`; LSE attention/merge split between `attention.py` and `steering/lse_surgery.py` | `h3_audio_vae.py`, `reference_geometry.py`, `steering/lse_surgery.py` / `attention.py` | ~250–340 lines |
| **6** | **Option-B `_ensure_steering_pkg()` shims & dead code:** 4 identical shims (`control_vector_nodes.py`, `steer_attention_hooks.py`, `j_lens.py`, `control_vectors.py`); `STEER_*` constants duplicated between `steering/nodes.py` and `steering/constants.py`; unused `auto_edit_prompt.py::_extract_vision_tensors_from_references` | `steering/constants.py` + small shared loader | ~110 lines |

---

### B. Studio Backend (`app/*.py`)

| Priority | Duplicated Onion / Drift | Canonical Target & Clean File Split |
| :--- | :--- | :--- |
| **1** | **Sampler schema, bounds, & capability gating (4×):** `heylook_client.py::STANDARD_SAMPLER_KEYS`, `app/heylook_bridge.py::build_sampler_field_specs`, `app/studio_db.py::StudioDB.save_heylook_profile`, `app/server.py` + redundant `app/heylook_bridge.py::_build_sampler_overrides` vs `heylook_client.py::build_heylook_request_body` | Single sampler spec/coercion in `heylook_client.py`; split `app/heylook_bridge.py` into `heylook_settings.py`, `heylook_flight.py`, `heylook_expanders.py` |
| **2** | **ComfyUI HTTP boilerplate & inline `/view` fetches:** 6 verbatim `POST /upload/image` + `record_upload` copies, 4 `/queue` pollers, 4 `/prompt` submitters, and 6+ inline `/view` fetches bypassing `app/security.py::fetch_temp_upload_bytes` | `app/comfy_client.py` + `app/http_helpers.py`; split `app/server.py` into `routes_media.py`, `routes_studio.py`, `routes_heylook.py`, and thin entrypoint |
| **3** | **944 lines of non-DB normalizers in `app/studio_db.py`:** 7 payload normalizers (`normalize_query_router_dict`, `normalize_spatial_router_dict`, etc.) with 7 copies of field coercers (`4` of which are never persisted to SQLite) | `app/payload_schemas.py` backed by shared declarative coercers; keep `app/studio_db.py` purely SQLite |
| **4** | **`app/graph_builder.py` ↔ `app/recipes.py` ↔ `app/graph_lens.py`:** 5 `ManualSigmas` step parsers, 4 size/length inspectors, 3 parallel control-vector wiring paths, 2 verbatim AudioVAE lookups, and circular `graph_builder` ↔ `graph_lens` import | `app/graph_inspect.py`, `app/graph_steering.py`, `app/graph_video_fx.py`, `app/comfy_schema.py` |
| **5** | **`app/cv_lab.py` & `app/camera_preview.py`:** 3-hop vector/TOML indirection (`cv_lab` → `heylook_bridge` → `registry`), duplicated `LensRun`/`LensBlend` routes, `registry.py` clearing private caches by name (`_LAB_STATE_LOCK`), 3 identical module loaders in `app/camera_preview.py` | Shared `CacheRegistry` in `app/registry.py`; split `cv_lab.py` into `lab_xray.py`, `lab_pairs_and_search.py`, `lab_jobs.py` |

---

### C. Studio Frontend (`app/web/src/`)

| Priority | Duplicated Onion / Drift | Canonical Target & Clean Component Split |
| :--- | :--- | :--- |
| **1** | **Prompt-wrapper & override/frame-clamp sprawl:** `promptToSend` → `promptWithFocus` → `promptWithLayoutOnly` chained separately across `PromptCard.tsx`, `ComposePane.tsx`, `QueryRouterCard.tsx`, `SpatialSplitCard.tsx`; `activeOverrides` & frame clamping (`39..362` vs `>=5`) repeated in 6 components; buffered numeric inputs re-implemented in `SpecField.tsx` | Single prompt pipeline in `app/web/src/lint.ts`; `selectActiveOverrides` / `selectActiveFrames` in `app/web/src/store.ts` / `app/web/src/studioHelpers.ts`; standardize on `BufferedNumberInput` |
| **2** | **`TASK_LEVEL_OVERRIDES` & component-local state leaks:** `forkStillToVideo` / `continueNextBeat` bypass `setWorkflowKey` leaving `batchCount` / `editGuidanceEdits` behind; `heylookReport` / `tapFocus` / `expandFocus` / `expandLayoutOnly` sit outside `parkedDocs`; `SplitStudioSheet` + `DialogShell` unmount tab/sheet state (`lastRewriteProv`, `extractedMeta`) on switch/close | Park per-task ephemeral state alongside `parkedDocs`; move `TASK_LEVEL_OVERRIDES` onto `TaskDocument`; share `<HeylookRewritePanel>` between `QueryRouterCard.tsx` and `SpatialSplitCard.tsx` |
| **3** | **Oversized components & stale copies:** `TakeInspector.tsx` (17 hardcoded `nonGenKey` deletes, repeated `shot.media.find`, hardcoded `"6-step"` fallback), `SpatialSplitCard.tsx`, `CameraTrajectorySheet.tsx` | Split into `TakeCompareStage` / `TakeRemixDrawer` / `TakeActionsOverflow`; `SpatialBoxStage` / `SpatialSelfMaskPanel`; `CameraSplatViewport` / `CameraTopDownPad` / `CameraBeatCurvePanel` |

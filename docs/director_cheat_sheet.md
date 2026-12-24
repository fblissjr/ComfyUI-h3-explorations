# H3 Director's 1-Page Cheat Sheet

Plain-English map of the active H3 creative tools: **which workflow file to open, the 2–3 knobs that actually move the needle, 5 ready-to-run recipes, and what composes vs. collides.** For deep technical specs, see [`docs/README.md`](README.md) and [`docs/core/h3_fundamentals.md`](core/h3_fundamentals.md).

---

## 1. Pick Your Tool by Intent (and Which File to Open)

| What You Want to Do | Workflow File to Open (`workflows/`) | Node & The 2–3 Knobs That Matter | Cost |
| :--- | :--- | :--- | :-: |
| **Turn a 1-line idea into an H3 prompt** | [`h3_text_to_video_pika_prompt_expander_api.json`](../workflows/h3_text_to_video_pika_prompt_expander_api.json) (video) · [`image/h3_image_t2i_heylook_api.json`](../workflows/image/h3_image_t2i_heylook_api.json) (image) | `MiniMaxH3PromptExpander` (video) / `MiniMaxH3ImagePromptExpander` (image): `prompt`, `concept`, wired media + `length` (`mode="auto"`) | 1× + `heylook` |
| **Split Camera vs. Microphone** (dub, swap score, silence fire/rain while keeping lip-sync) | [`h3_text_to_video_pika_query_router_api.json`](../workflows/h3_text_to_video_pika_query_router_api.json) · [`h3_text_to_video_pika_query_router_lipsync_api.json`](../workflows/h3_text_to_video_pika_query_router_lipsync_api.json) | `MiniMaxH3QueryRouter`: `audio_conditioning` (or `section_split`), `aud_to_vid_gain` (`0.0` mutes visual sound bleed), `aud_to_vid_mode` (`preserve_lip_sync` on speech redubs only) | `1.0×` |
| **Two Worlds in One Shot / `17*m` Beat Cut / 4 MP Split Still** | [`h3_text_to_video_pika_spatial_query_router_api.json`](../workflows/h3_text_to_video_pika_spatial_query_router_api.json) · [`h3_text_to_video_pika_multishot_spatial_cut_api.json`](../workflows/h3_text_to_video_pika_multishot_spatial_cut_api.json) · [`image/h3_image_t2i_spatial_query_router_api.json`](../workflows/image/h3_image_t2i_spatial_query_router_api.json) | `MiniMaxH3SpatialQueryRouter`: `region_conditioning`, `mask` (or `x/y` box), `audio_zone`, `isolation` (`early_0_24` halves, `early_0_24_shield` ≤32% masks, `all_0_49` for `17*m` hard beat cuts) | `1.1–1.3×` |
| **Type-a-Noun Edit (Zero SAM)** or Emergent Audio Triggers | [`h3_text_to_video_pika_self_mask_contrastive_edit_guider_api.json`](../workflows/h3_text_to_video_pika_self_mask_contrastive_edit_guider_api.json) · [`h3_text_to_video_pika_self_mask_audio_transients_api.json`](../workflows/h3_text_to_video_pika_self_mask_audio_transients_api.json) · [`image/h3_image_t2i_self_mask_router_api.json`](../workflows/image/h3_image_t2i_self_mask_router_api.json) | `MiniMaxH3SelfMaskRouter`: `mask_source`, comma-separated prompt words in `target_phrase` (+ `contrast_phrase` to lock bystanders), `region_conditioning` — keep each graph's shipped `threshold_z` / `head_preset` | `1.0–1.17×` (`2×` w/ EditGuider) |
| **Dial Any Prompt Phrase `0×` Delete → `16×` Boost, or Ramp Mid-Clip** | [`h3_text_to_video_pika_clause_volume_api.json`](../workflows/h3_text_to_video_pika_clause_volume_api.json) | `MiniMaxH3ClauseVolume`: `target_phrases`, `video_gain`, `audio_gain` (single-shot ramps: `enable_temporal_ramp=True`, `ramp_end_gain=8.0`, `seal_ramp_qtxt=True`; keep `seal_ramp_qtxt=False` on multi-shot/`<d>`) | `1.02–1.13×` |
| **Stop Off-Screen / B-Roll Lip-Flapping** | [`h3_text_to_video_pika_audio_freeze_articulation_api.json`](../workflows/h3_text_to_video_pika_audio_freeze_articulation_api.json) | `MiniMaxH3ArticulationRouter`: `mode="mute_articulation"` (whole-clip mute; use on B-roll / off-screen voiceover) | `1.01×` |
| **Surgical Locked-Seed Edit or Smooth Moving Portal** | [`h3_text_to_video_pika_edit_guidance_api.json`](../workflows/h3_text_to_video_pika_edit_guidance_api.json) · [`h3_spatial_portal_pika_api.json`](../workflows/h3_spatial_portal_pika_api.json) | `MiniMaxH3EditGuider`: `original`, `edited`, `scale`, optional `mask` / `streams` (keep graph's shipped step window) | `2.0×` |
| **Direct Stills → Video (First / Mid-Beat `17*m` / Last Frame)** | [`h3_still_to_video_fl2va_midguide_pika_api.json`](../workflows/h3_still_to_video_fl2va_midguide_pika_api.json) · [`h3_first_last_frame_pika_api.json`](../workflows/h3_first_last_frame_pika_api.json) | `MiniMaxH3Conditioning` (`first_frame`, `last_frame`) + `MiniMaxH3GuideLatent` (`frame_idx` on `17*m`) + `MiniMaxH3ReleaseReferences` (`guide_end_percent=0.33`) | `1.0×` |
| **Drive Video From a Real Song / Track (Music Video)** | [`h3_text_to_video_pika_audio_freeze_beat_cut_api.json`](../workflows/h3_text_to_video_pika_audio_freeze_beat_cut_api.json) · [`h3_r2v_pika_audio_freeze_beat_cut_api.json`](../workflows/h3_r2v_pika_audio_freeze_beat_cut_api.json) *(face-locked across `17*m` cuts; Beat 1 face lock owner-verified, full 4-beat `32 s` rendered at `+1.5–3.0 s` / `+1.3–2.5%` warm over FL2VA)* · [`h3_text_to_video_pika_audio_freeze_spatial_portal_api.json`](../workflows/h3_text_to_video_pika_audio_freeze_spatial_portal_api.json) | `LoadAudio` + `MiniMaxH3FreezeAudio` (`start_seconds`, `audio_mask=0.0`; mux `clip_audio`) + `MiniMaxH3DepthBeatMask` (`cut_frame` on `17*m`) · multi-beat chain via [`bench/run_multibeat_mv.py`](../bench/run_multibeat_mv.py) | `1.0–1.03×` |
| **Release `<Picture>` / `<Video>` / Mid-Guides Mid-Denoise** | [`h3_r2v_dual_ref_spatial_split_pika_api.json`](../workflows/h3_r2v_dual_ref_spatial_split_pika_api.json) · [`h3_image_ref_dpad_sound_pika_api.json`](../workflows/h3_image_ref_dpad_sound_pika_api.json) | `MiniMaxH3ReleaseReferences`: `end_percent` (`<Picture N>`), `video_end_percent` (`<Video N>`), `guide_end_percent` (`17*m` mid stills) | `1.0×` (faster) |
| **Orbit a Camera Around a Moving Full-Body Subject** | [`h3_ref_video_4d_orbit_api.json`](../workflows/h3_ref_video_4d_orbit_api.json) | `bench/actionmesh_4d.py lift` (`~58 s`, mesh-only) + `render --preset orbit_right_60` (`az_start=0°`, radial floor plinth) + `MiniMaxH3ReleaseReferences(video_end_percent=0.33)` | `~58 s` lift + `1.0×` |
| **Zero-LLM Invisible Briefing / Design Spin / SLERP Blend** | [`h3_text_to_video_pika_hidden_preamble_api.json`](../workflows/h3_text_to_video_pika_hidden_preamble_api.json) · [`image/h3_image_hidden_preamble_api.json`](../workflows/image/h3_image_hidden_preamble_api.json) · [`image/h3_image_lens_blend_api.json`](../workflows/image/h3_image_lens_blend_api.json) | `MiniMaxH3HiddenPreamble` + `MiniMaxH3LensBlend`: `preamble`, `prompt`, `layer` (`50` trained max; `40–48` design spin), `drop_row0`, `alpha` (`0..1` SLERP) | `1.0×` (0 LLM) |

---

## 2. Five Ready-to-Run Starter Recipes

1. **1× Dub or Score Swap (plus optional Phrase Dial):** Open [`h3_text_to_video_pika_query_router_api.json`](../workflows/h3_text_to_video_pika_query_router_api.json). Put your visual scene in the main prompt and your replacement dialogue/score in `audio_conditioning`. Set `aud_to_vid_gain = 0.0` if visual action (fire, traffic, rain) is bleeding into the new audio (or `aud_to_vid_mode = "preserve_lip_sync"` on frozen-video speech redubs). *Bonus:* you can stack `MiniMaxH3ClauseVolume` on the same pass to dial a visual or audio clause up/down at the same time (see composition note below).
2. **Two Worlds in One Shot (or `17*m` Hard Beat Cut):** Open [`h3_text_to_video_pika_spatial_query_router_api.json`](../workflows/h3_text_to_video_pika_spatial_query_router_api.json) (split) or [`h3_text_to_video_pika_multishot_spatial_cut_api.json`](../workflows/h3_text_to_video_pika_multishot_spatial_cut_api.json) (hard beat cut, ships `isolation="all_0_49"` + `MiniMaxH3DepthBeatMask.cut_frame`). Put World A in the base prompt, World B in `region_conditioning`, and keep the graph's shipped `isolation` (`early_0_24` for halves, `early_0_24_shield` for small ≤32% masks, `all_0_49` for hard cuts) and `audio_zone`.
3. **Type-a-Noun Subject Swap Without SAM (Locked Bystanders):** Open [`h3_text_to_video_pika_self_mask_contrastive_edit_guider_api.json`](../workflows/h3_text_to_video_pika_self_mask_contrastive_edit_guider_api.json). Keep the graph's shipped `MiniMaxH3SelfMaskRouter` (`threshold_z`, `head_preset`, `dilation_passes`) and `MiniMaxH3EditGuider` settings; touch only `target_phrase` (comma-separated prompt words for the subject, e.g. `woman, crimson, coat`), `contrast_phrase` (comma-separated words for bystanders to lock, e.g. `man, yellow, raincoat`), and the edited prompt.
4. **Dial One Detail Out (`0×`) or Build a Storm Mid-Clip (`0× → 8×`):** Open [`h3_text_to_video_pika_clause_volume_api.json`](../workflows/h3_text_to_video_pika_clause_volume_api.json). Paste the exact phrase(s) from your prompt into `target_phrases`. Set `video_gain=0.0, audio_gain=1.0` to delete visuals while keeping sound (or `0.0 / 0.0` to erase both). For a single-shot mid-clip build, enable `enable_temporal_ramp=True`, `ramp_end_gain=8.0`, `seal_ramp_qtxt=True` (leave `seal_ramp_qtxt=False` if the prompt has `[Shot 2]` or `<d>`).
5. **Music Video Synced to Your Own Song (Single Beat or Multi-Beat Chain):** Open [`h3_text_to_video_pika_audio_freeze_beat_cut_api.json`](../workflows/h3_text_to_video_pika_audio_freeze_beat_cut_api.json) (or face-locked [`h3_r2v_pika_audio_freeze_beat_cut_api.json`](../workflows/h3_r2v_pika_audio_freeze_beat_cut_api.json) — *Beat 1 face lock owner-verified `2026-12-08`, plus full 4-beat `32 s` chain rendered at `+1.5–3.0 s` / `+1.3–2.5%` per warm beat over FL2VA; 4-beat owner watch pending* — with `<Picture 1>` cast ref + `MiniMaxH3GuideLatent(frame_idx=0)` for `f191 → f0` carry). Replace the shipped track on `LoadAudio`, set `MiniMaxH3FreezeAudio.start_seconds` (keeping `audio_mask=0.0` and a dual-clock `39 + 51m` length), set the beat-drop frame on `MiniMaxH3DepthBeatMask.cut_frame` (must be `17*m`; ships at `85`, with `SpatialQueryRouter.isolation="all_0_49"`), and keep `clip_audio` wired to `VHS_VideoCombine`. For full 30–60 s multi-beat edits with seamless `f191 → f0` chaining and untouched `48 kHz` master audio muxing, run [`bench/run_multibeat_mv.py`](../bench/run_multibeat_mv.py) (`--analyze-audio` to find `17*m` hits, then `--storyboard <plan.json>` in `fl2va` or `ref2va` mode).

---

## 3. What Composes Cleanly vs. What Actually Collides (Verified in Code)

- **Stack freely with almost anything:**
  - `MiniMaxH3ReleaseReferences` (payload mutation only; multiple nodes compose via `min`)
  - `MiniMaxH3FreezeAudio` (latent-only; note `audio_mask=0.0` makes audio-side text routing inert)
  - `MiniMaxH3HiddenPreamble` / `MiniMaxH3LensBlend` (text-only conditioning; pairs with `MiniMaxH3EmptyLatent`)
  - `MiniMaxH3SelfMaskRouter(mask_source="thermostat_only")` (advisory bus; feeds `QueryRouter`, `SpatialQR`, `EditGuider`, `ReleaseReferences`)
  - **`MiniMaxH3QueryRouter` × `MiniMaxH3ClauseVolume`** (`steering/hooks.py:544,646` — composes! Caveat: if `audio_conditioning` has a different token length than the base prompt, `ClauseVolume.audio_gain` is skipped on `Q_aud`)
  - **`MiniMaxH3QueryRouter` × `MiniMaxH3ArticulationRouter`** and **`MiniMaxH3ClauseVolume` × `MiniMaxH3AudioRefRouter`**
- **Actual mutual exclusions (raises `ValueError` on the same sampler step):**
  - **`MiniMaxH3SpatialQueryRouter`** or non-thermostat **`MiniMaxH3SelfMaskRouter`** cannot share a step with **`QueryRouter`**, **`ClauseVolume`**, **`ArticulationRouter`**, **`AudioRefRouter`**, hook-mode **`MiniMaxH3Steer`**, or each other (`steering/spatial_query_router.py:1324,1372-1387`, `steering/query_router.py:402`).
  - **`MiniMaxH3ClauseVolume`** cannot share a step with **`MiniMaxH3ArticulationRouter`** (`lse_surgery.py:829-833,1060-1064`).
  - Do **not** stack two `QueryRouter`s or two `ClauseVolume`s on the same model wire (second overwrites the first).
  - Do **not** stack `SpatialQueryRouter` / `SelfMask` / `QueryRouter` with core `BlockSparseAttention` or `MiniMaxH3SageAttention` — use `ModelAttentionBackend("comfy kitchen attention")` + `MiniMaxH3Sol`.

---

## 4. Reference Image Sizing & Zero-LLM Roulette

| Setting (`MiniMaxH3AppendRefImage`) | When to Use It | Measured Speed vs. `2048` (`90f` Pika, 1 seed)* |
| :--- | :--- | :--- |
| **`size_policy="max"`, `dit_short_edge=1024`** *(pack default since `2026-12-08`; Pika sets `allow_upscale=True`, Base sets `False`)* | Everyday `ref2va` subject & cast lock (4× fewer DiT ref tokens than `2048` on high-res portraits; Pika enlarges `<1024` stills to `1024`). | **`1.36×–1.60×` faster** (`32s` vs `51s`; `29s` vs `39s`) |
| **`dit_short_edge=512`, `allow_upscale=False`** | Fast motion/staging drafts with tight VAE geometry. | **`1.49×–1.84×` faster** (`26–28s`) |
| **`use_vae=False`** (`qwen_short_edge=512`) | **Style-only reference** (`weak_reference` + matching style prose) or loose likeness with zero reference-background bleed. | **`1.53×–1.94×` faster** (`26s`; `+1s` over plain `t2va`) |
| **`dit_short_edge=2048`** | Fine print/logos or small `<1024` stills where `1024` softens detail. | `1.00×` baseline (`39–51s`) |

*\*Single-seed `90f` `1344×768` Pika timing on two `>1024` portraits (`seed=730451892`); Base `ref2va` and `<1024` stills untested — see [`upstream/topics/reference_sizing.md`](upstream/topics/reference_sizing.md).*

- **Instant 0-LLM "Roulette" Dials:** Studio Genre Roulette (9 offline audio twists + *"Surprise Me"* in `QueryRouter`, `app/web/src/queryRouterPresets.ts`), `MiniMaxH3ClauseVolume` (`0×–16×`), and single-brief `MiniMaxH3HiddenPreamble` at `layer=50, drop_row0=False` for global medium flips (avoid `L44`/`drop_row0` on speech video and `LensBlend` SLERP on long video prompts).
- **Experimental / Parked (skip for daily work):** 1D `.safetensors` control vectors (`Lab Sliders [Experimental]`, quarantined `66a6c0c0`); Pure-H3 cover-audio synthesis (parked `ac784028` — use `MiniMaxH3FreezeAudio` over external tracks for music videos).

---

## 5. Four Hard H3 Laws (Never Break These)

1. **Lengths on `39 + 51m` (`39, 90, 141, 192, 243, 294, 345` frames):** Aligns both `24 fps` (`17n+5`) and `40 Hz` audio clocks. Place mid-clip `MiniMaxH3GuideLatent` stills and beat-drop cuts on **`17*m`** (`17, 34, 51, 68, 85, 102...`).
2. **Dual-VAE Split:** `IMAGE_GRAPH_VAE` (`minimax_h3_image_vae_fp32`) is strictly for single-frame stills (`t=1`); `minimax_h3_video_vae_int8_convrot` is strictly for video. Hand off stills → video as RGB pixels, never raw latents.
3. **Unity Audio Decode & Masks:** Always decode with `MiniMaxH3DecodeAudio` (never stock `VAEDecodeAudio`), and never wire stock `SetLatentNoiseMask` onto H3 AV latents (use `MiniMaxH3FreezeAudio` / `MiniMaxH3MaskedSource`).
4. **Preflight before long runs:** `bench/grade_prompt_text.py` (0 FAIL) + `bench/preflight_transform.py` on the graph.

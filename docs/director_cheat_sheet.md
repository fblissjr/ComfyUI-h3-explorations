# H3 Director's 1-Page Cheat Sheet

Plain-English map of the active H3 creative tools: **which workflow file to open, the 2–3 knobs that actually move the needle, 5 ready-to-run recipes, and what composes vs. collides.** For deep technical specs, see [`docs/README.md`](README.md) and [`docs/core/h3_fundamentals.md`](core/h3_fundamentals.md).

---

## 1. Pick Your Tool by Intent (and Which File to Open)

| What You Want to Do | Workflow File to Open (`workflows/`) | Node & The 2–3 Knobs That Matter | Cost |
| :--- | :--- | :--- | :-: |
| **Turn a 1-line idea into an H3 prompt** | [`h3_text_to_video_pika_prompt_expander_api.json`](../workflows/h3_text_to_video_pika_prompt_expander_api.json) · [`image/h3_image_t2i_heylook_api.json`](../workflows/image/h3_image_t2i_heylook_api.json) | `MiniMaxH3PromptExpander`: `prompt`, `concept`, wired media + `length` (`mode="auto"`) | 1× + `heylook` |
| **Split Camera vs. Microphone** (dub, swap score, silence fire/rain while keeping lip-sync) | [`h3_text_to_video_pika_query_router_api.json`](../workflows/h3_text_to_video_pika_query_router_api.json) · [`h3_text_to_video_pika_query_router_lipsync_api.json`](../workflows/h3_text_to_video_pika_query_router_lipsync_api.json) | `MiniMaxH3QueryRouter`: `audio_conditioning` (or `section_split`), `aud_to_vid_gain` (`0.0` mutes visual sound bleed), `aud_to_vid_mode` (`preserve_lip_sync` on speech redubs only) | `1.0×` |
| **Two Worlds in One Shot / `17*m` Beat Cut / 4 MP Split Still** | [`h3_text_to_video_pika_spatial_query_router_api.json`](../workflows/h3_text_to_video_pika_spatial_query_router_api.json) · [`image/h3_image_t2i_spatial_query_router_api.json`](../workflows/image/h3_image_t2i_spatial_query_router_api.json) | `MiniMaxH3SpatialQueryRouter`: `region_conditioning`, `mask` (or `x/y` box), `audio_zone` (`isolation`: `early_0_24` for halves, `early_0_24_shield` for small ≤32% masks) | `1.1–1.3×` |
| **Type-a-Noun Edit (Zero SAM)** or Emergent Audio Triggers | [`h3_text_to_video_pika_self_mask_contrastive_edit_guider_api.json`](../workflows/h3_text_to_video_pika_self_mask_contrastive_edit_guider_api.json) · [`h3_text_to_video_pika_self_mask_audio_transients_api.json`](../workflows/h3_text_to_video_pika_self_mask_audio_transients_api.json) · [`image/h3_image_t2i_self_mask_router_api.json`](../workflows/image/h3_image_t2i_self_mask_router_api.json) | `MiniMaxH3SelfMaskRouter`: `mask_source`, `target_phrase` (+ `contrast_phrase` to lock bystanders), `region_conditioning` (`head_preset="auto"`, `threshold_z`: `1.35` spatial / `2.2` audio) | `1.0–1.17×` (`2×` w/ EditGuider) |
| **Dial Any Prompt Phrase `0×` Delete → `16×` Boost, or Ramp Mid-Clip** | [`h3_text_to_video_pika_clause_volume_api.json`](../workflows/h3_text_to_video_pika_clause_volume_api.json) | `MiniMaxH3ClauseVolume`: `target_phrases`, `video_gain`, `audio_gain` (single-shot ramps: `enable_temporal_ramp=True`, `ramp_end_gain=8.0`, `seal_ramp_qtxt=True`; keep `seal_ramp_qtxt=False` on multi-shot/`<d>`) | `1.02–1.13×` |
| **Stop Off-Screen / B-Roll Lip-Flapping** | [`h3_text_to_video_pika_audio_freeze_articulation_api.json`](../workflows/h3_text_to_video_pika_audio_freeze_articulation_api.json) | `MiniMaxH3ArticulationRouter`: `mode="mute_articulation"` (whole-clip mute; use on B-roll / off-screen voiceover) | `1.01×` |
| **Surgical Locked-Seed Edit or Smooth Moving Portal** | [`h3_text_to_video_pika_edit_guidance_api.json`](../workflows/h3_text_to_video_pika_edit_guidance_api.json) · [`h3_spatial_portal_pika_api.json`](../workflows/h3_spatial_portal_pika_api.json) | `MiniMaxH3EditGuider`: `original`, `edited`, `scale` (`1.5–1.95`), optional `mask` / `streams` (`video_only` when audio is frozen) | `2.0×` |
| **Drive Video From a Real Song / Track (Music Video)** | [`h3_text_to_video_pika_audio_freeze_beat_cut_api.json`](../workflows/h3_text_to_video_pika_audio_freeze_beat_cut_api.json) · [`h3_text_to_video_pika_audio_freeze_spatial_portal_api.json`](../workflows/h3_text_to_video_pika_audio_freeze_spatial_portal_api.json) | `MiniMaxH3FreezeAudio`: `audio` (mono duplicated; >2 ch downmixed), `start_seconds`, `audio_mask=0.0` — mux `clip_audio` directly | `1.0×` |
| **Release `<Picture>` / `<Video>` / Mid-Guides Mid-Denoise** | [`h3_r2v_dual_ref_spatial_split_pika_api.json`](../workflows/h3_r2v_dual_ref_spatial_split_pika_api.json) · [`h3_image_ref_dpad_sound_pika_api.json`](../workflows/h3_image_ref_dpad_sound_pika_api.json) | `MiniMaxH3ReleaseReferences`: `end_percent` (`0.35–0.50` frees `<Picture 1>` pose), `video_end_percent=0.33` (synthetic sprites), `guide_end_percent=0.33` (`17*m` mid stills) | `1.0×` (faster) |
| **Zero-LLM Invisible Briefing / Design Spin / SLERP Blend** | [`h3_text_to_video_pika_hidden_preamble_api.json`](../workflows/h3_text_to_video_pika_hidden_preamble_api.json) · [`image/h3_image_hidden_preamble_api.json`](../workflows/image/h3_image_hidden_preamble_api.json) · [`image/h3_image_lens_blend_api.json`](../workflows/image/h3_image_lens_blend_api.json) | `MiniMaxH3HiddenPreamble` + `MiniMaxH3LensBlend`: `preamble`, `prompt`, `layer` (`64` trained; `40–48` design spin), `drop_row0`, `alpha` (`0..1` SLERP) | `1.0×` (0 LLM) |

---

## 2. Five Ready-to-Run Starter Recipes

1. **1× Dub or Score Swap (plus optional Phrase Dial):** Open [`h3_text_to_video_pika_query_router_api.json`](../workflows/h3_text_to_video_pika_query_router_api.json). Put your visual scene in the main prompt and your replacement dialogue/score in `audio_conditioning`. Set `aud_to_vid_gain = 0.0` if visual action (fire, traffic, rain) is bleeding into the new audio (or `aud_to_vid_mode = "preserve_lip_sync"` on frozen-video speech redubs). *Bonus:* you can stack `MiniMaxH3ClauseVolume` on the same pass to dial a visual or audio clause up/down at the same time (see composition note below).
2. **Two Worlds in One Shot (or `17*m` Hard Beat Cut):** Open [`h3_text_to_video_pika_spatial_query_router_api.json`](../workflows/h3_text_to_video_pika_spatial_query_router_api.json) (or [`h3_text_to_video_pika_multishot_spatial_cut_api.json`](../workflows/h3_text_to_video_pika_multishot_spatial_cut_api.json)). Put World A in the base prompt, World B in `region_conditioning`, and wire a box (`x_start=0.5, x_end=1.0`, `isolation="early_0_24"`) or a small ≤32% subject mask (`isolation="early_0_24_shield"`). Pick `audio_zone`: `base`, `region`, `binaural_split`, or `follow_mask`.
3. **Type-a-Noun Subject Swap Without SAM (Locked Bystanders):** Open [`h3_text_to_video_pika_self_mask_contrastive_edit_guider_api.json`](../workflows/h3_text_to_video_pika_self_mask_contrastive_edit_guider_api.json). Type the subject you want to change in `target_phrase` (e.g. `"woman in red coat"`), type bystanders/background to protect in `contrast_phrase` (e.g. `"man in dark jacket"`), leave `head_preset="auto"` and `threshold_z=1.35`, and put the edited prompt into `MiniMaxH3EditGuider(scale=1.5..1.85)`.
4. **Dial One Detail Out (`0×`) or Build a Storm Mid-Clip (`0× → 8×`):** Open [`h3_text_to_video_pika_clause_volume_api.json`](../workflows/h3_text_to_video_pika_clause_volume_api.json). Paste the exact phrase(s) from your prompt into `target_phrases`. Set `video_gain=0.0, audio_gain=1.0` to delete visuals while keeping sound (or `0.0 / 0.0` to erase both). For a single-shot mid-clip build, enable `enable_temporal_ramp=True`, `ramp_end_gain=8.0`, `seal_ramp_qtxt=True` (leave `seal_ramp_qtxt=False` if the prompt has `[Shot 2]` or `<d>`).
5. **Music Video Synced to Your Own Song:** Open [`h3_text_to_video_pika_audio_freeze_beat_cut_api.json`](../workflows/h3_text_to_video_pika_audio_freeze_beat_cut_api.json). Load your WAV into `MiniMaxH3FreezeAudio(start_seconds=..., audio_mask=0.0)` with a dual-clock length (`141`, `192`, `243`, `294`, or `345` frames), snap beat-drop cuts to `17*m` frames, and mux `clip_audio` directly into `VHS_VideoCombine` (never decode frozen music through AudioVAE).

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
  - **`MiniMaxH3SpatialQueryRouter`** or non-thermostat **`MiniMaxH3SelfMaskRouter`** cannot share a step with **`QueryRouter`**, **`ClauseVolume`**, **`ArticulationRouter`**, **`AudioRefRouter`**, hook-mode **`MiniMaxH3Steer`**, or each other (`spatial_query_router.py:1322,1351-1370`, `query_router.py:400`).
  - **`MiniMaxH3ClauseVolume`** cannot share a step with **`MiniMaxH3ArticulationRouter`** (`lse_surgery.py:831,1062`).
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

- **Instant 0-LLM "Roulette" Dials:** Studio Genre Roulette (9 offline audio twists + *"Surprise Me"* in `QueryRouter`, `app/web/src/queryRouterPresets.ts`), `MiniMaxH3ClauseVolume` (`0×–16×`), and `MiniMaxH3HiddenPreamble` (`L40..L50` + `drop_row0`) + `MiniMaxH3LensBlend` (`alpha ∈ [0..1]`).
- **Experimental / Parked (skip for daily work):** 1D `.safetensors` control vectors (`Lab Sliders [Experimental]`, quarantined `66a6c0c0`); Pure-H3 cover-audio synthesis (parked `ac784028` — use `MiniMaxH3FreezeAudio` over external tracks for music videos).

---

## 5. Four Hard H3 Laws (Never Break These)

1. **Lengths on `39 + 51m` (`39, 90, 141, 192, 243, 294, 345` frames):** Aligns both `24 fps` (`17n+5`) and `40 Hz` audio clocks. Place mid-clip `MiniMaxH3GuideLatent` stills and beat-drop cuts on **`17*m`** (`17, 34, 51, 68, 85, 102...`).
2. **Dual-VAE Split:** `p-h3-image_vae_int8_convrot` is strictly for single-frame stills (`t=1`); `minimax_h3_video_vae_int8_convrot` is strictly for video. Hand off stills → video as RGB pixels, never raw latents.
3. **Unity Audio Decode & Masks:** Always decode with `MiniMaxH3DecodeAudio` (never stock `VAEDecodeAudio`), and never wire stock `SetLatentNoiseMask` onto H3 AV latents (use `MiniMaxH3FreezeAudio` / `MiniMaxH3MaskedSource`).
4. **Preflight before long runs:** `bench/grade_prompt_text.py` (0 FAIL) + `bench/preflight_transform.py` on the graph.

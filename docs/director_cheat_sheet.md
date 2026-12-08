# H3 Director's 1-Page Cheat Sheet

Plain-English map of the active H3 creative tools: **what to pick, the 2–3 knobs that actually move the needle, and what composes vs. collides.** For deep technical specs, see [`docs/README.md`](README.md) and [`docs/core/h3_fundamentals.md`](core/h3_fundamentals.md).

---

## 1. Pick Your Tool by Intent

| What You Want to Do | Node | The 2–3 Knobs That Matter | Cost |
| :--- | :--- | :--- | :-: |
| **Turn a 1-line idea into an H3 prompt** | `MiniMaxH3PromptExpander` | `prompt`, `concept`, wired media + `length` (`mode="auto"` handles all 6 modes) | 1× + `heylook` |
| **Split Camera vs. Microphone** (dub, swap score, silence fire/rain while keeping lip-sync) | `MiniMaxH3QueryRouter` | `audio_conditioning` (or `section_split`), `aud_to_vid_gain` (`0.0` = mute visual sound bleed), `aud_to_vid_mode` (`preserve_lip_sync` on speech redubs only) | `1.0×` |
| **Put Two Worlds in One Shot / Beat Cut / Wipe** (stills or video) | `MiniMaxH3SpatialQueryRouter` | `region_conditioning`, `mask` (or `x/y` box), `audio_zone` (`isolation`: `early_0_24` for halves, `early_0_24_shield` for small ≤32% masks) | `1.1–1.3×` |
| **Type-a-Noun Edit (Zero SAM)** or Emergent Audio Triggers | `MiniMaxH3SelfMaskRouter` | `mask_source` (`text_phrase` / `active_speaker` / `audio_transients`), `target_phrase` (+ `contrast_phrase` to lock bystanders), optional `region_conditioning` (`head_preset="auto"`, `threshold_z`: `1.35` spatial / `2.2` audio) | `1.0–1.17×` |
| **Dial Any Prompt Phrase Up/Down (`0×` Delete → `16×` Boost) or Ramp Mid-Clip** | `MiniMaxH3ClauseVolume` | `target_phrases`, `video_gain`, `audio_gain` (for single-shot ramps: `enable_temporal_ramp=True`, `ramp_end_gain=8.0`, `seal_ramp_qtxt=True` — leave `seal_ramp_qtxt=False` on multi-shot/`<d>`) | `1.02–1.13×` |
| **Stop Off-Screen / B-Roll Lip-Flapping** | `MiniMaxH3ArticulationRouter` | `mode="mute_articulation"` (seals lips across the whole clip; use on B-roll / voiceover) | `1.01×` |
| **Surgical Locked-Seed Edit or Smooth Moving Portal** | `MiniMaxH3EditGuider` | `original`, `edited`, `scale` (`1.5–1.95`), optional `mask` / `streams` (`video_only` when audio is frozen) | `2.0×` |
| **Drive Video From a Real Song / Track (Music Video)** | `MiniMaxH3FreezeAudio` | `audio` (mono duplicated; >2 ch downmixed), `start_seconds`, `audio_mask=0.0` — mux `clip_audio` directly, not decoded audio | `1.0×` |
| **Release `<Picture>` / `<Video>` / Mid-Guides Mid-Denoise** | `MiniMaxH3ReleaseReferences` | `end_percent` (`0.35–0.50` frees `<Picture 1>` pose/wardrobe), `video_end_percent=0.33` (synthetic sprites), `guide_end_percent=0.33` (mid-clip `17*m` stills) | `1.0×` (faster) |
| **Zero-LLM Invisible Briefing / Design Spin / SLERP Concept Blend** | `MiniMaxH3HiddenPreamble` + `MiniMaxH3LensBlend` | `preamble`, `prompt`, `layer` (`64` trained; `40–48` design spin), `drop_row0` (same-seed reshuffle), `alpha` (`0..1` SLERP between 2 same-prompt preambles) | `1.0×` (0 LLM) |

---

## 2. What Composes Cleanly vs. What Collides

- **Stack freely with almost anything:**
  - `MiniMaxH3ReleaseReferences` (payload mutation only; multiple nodes compose via `min`)
  - `MiniMaxH3FreezeAudio` (latent-only; note `audio_mask=0.0` makes audio-side text routing inert)
  - `MiniMaxH3HiddenPreamble` / `MiniMaxH3LensBlend` (text-only conditioning; pairs with `MiniMaxH3EmptyLatent`)
  - `MiniMaxH3SelfMaskRouter(mask_source="thermostat_only")` (advisory bus; feeds `QueryRouter`, `SpatialQR`, `EditGuider`, `ReleaseReferences`)
  - `MiniMaxH3QueryRouter` × `MiniMaxH3ArticulationRouter` and `MiniMaxH3ClauseVolume` × `MiniMaxH3AudioRefRouter`
- **Pick ONE primary DiT attention router per pass (mutually exclusive — raises `ValueError`):**
  - **`QueryRouter`** **OR** **`SpatialQueryRouter` / `SelfMask(non-thermostat)`** **OR** **`ClauseVolume`**
  - Also do **not** stack two `QueryRouter`s or two `ClauseVolume`s on the same model wire (second overwrites the first).
  - Do **not** stack `SpatialQueryRouter` / `SelfMask` / `QueryRouter` with core `BlockSparseAttention` or `MiniMaxH3SageAttention` — use `ModelAttentionBackend("comfy kitchen attention")` + `MiniMaxH3Sol`.

---

## 3. Reference Image Sizing & Speed Knobs (`MiniMaxH3AppendRefImage`)

| Setting | When to Use It | Measured Speed vs. `2048` (`90f` Pika, 1 seed)* |
| :--- | :--- | :--- |
| **`size_policy="max"`, `dit_short_edge=1024`, `allow_upscale=False`** *(shipped default since `2026-12-08`)* | Everyday `ref2va` subject & cast lock (4× fewer DiT ref tokens than `2048` on high-res portraits). | **`1.36×–1.60×` faster** (`32s` vs `51s`; `29s` vs `39s`) |
| **`dit_short_edge=512`, `allow_upscale=False`** | Fast motion/staging drafts with tight VAE geometry. | **`1.49×–1.84×` faster** (`26–28s`) |
| **`use_vae=False`** (`qwen_short_edge=512`) | **Style-only reference** (`weak_reference` + matching style prose) or loose likeness with zero reference-background bleed. | **`1.53×–1.94×` faster** (`26s`; `+1s` over plain `t2va`) |
| **`dit_short_edge=2048`** | Only when a still carries tiny readable fine print/logos that visibly soften at `1024`. | `1.00×` baseline (`39–51s`) |

*\*Single-seed `90f` `1344×768` timing (`seed=730451892`, `old_man.jpg` + `woman_blonde.jpg` + claymation still); owner eye check sets any final per-project override.*

---

## 4. Zero-LLM "Roulette" Dials vs. `heylook`

- **Instant, 0 LLM wait:**
  - **Studio Genre Roulette:** 9 offline audio twists + *"Surprise Me"* in `QueryRouter` (`app/web/src/queryRouterPresets.ts`) — 0 ms regex swaps.
  - **Phrase Dial:** `MiniMaxH3ClauseVolume` (`0×–16×`) on cached text conditioning.
  - **Design & Concept Roulette:** `MiniMaxH3HiddenPreamble` (`L40..L50` + `drop_row0`) + `MiniMaxH3LensBlend` (`alpha ∈ [0..1]`).
- **Worth `heylook` latency:** 1-line → full prompt (`Expand ✦`), `<d>` translation (`DUB`), vocal delivery rewrites (`VOICE`), and full visual world reskins (`RESKIN` / `AutoEditPrompt`).
- **Experimental / Parked (skip for daily work):** 1D `.safetensors` control vectors (`Lab Sliders [Experimental]`, quarantined `66a6c0c0`); Pure-H3 cover-audio synthesis (parked `ac784028` — use `MiniMaxH3FreezeAudio` over external tracks for music videos instead).

---

## 5. Four Hard H3 Laws (Never Break These)

1. **Lengths on `39 + 51m` (`39, 90, 141, 192, 243, 294, 345` frames):** Aligns both `24 fps` (`17n+5`) and `40 Hz` audio clocks. Place mid-clip `MiniMaxH3GuideLatent` stills and beat-drop cuts on **`17*m`** (`17, 34, 51, 68, 85, 102...`).
2. **Dual-VAE Split:** `p-h3-image_vae_int8_convrot` is strictly for single-frame stills (`t=1`); `minimax_h3_video_vae_int8_convrot` is strictly for video. Hand off stills → video as RGB pixels, never raw latents.
3. **Unity Audio Decode & Masks:** Always decode with `MiniMaxH3DecodeAudio` (never stock `VAEDecodeAudio`), and never wire stock `SetLatentNoiseMask` onto H3 AV latents (use `MiniMaxH3FreezeAudio` / `MiniMaxH3MaskedSource`).
4. **Preflight before long runs:** `bench/grade_prompt_text.py` (0 FAIL) + `bench/preflight_transform.py` on the graph.

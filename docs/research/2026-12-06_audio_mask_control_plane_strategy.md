# Audio as a Programmable Spatio-Temporal Control Plane in MiniMax H3

- **Date:** 2026-12-06
- **Status:** **Strategic design note (`[UNTESTED]` beyond cited prior measurements).** Captures the long-term architectural unlocks of treating MiniMax H3's native `[2, T]` (`L/R × 40 Hz`) `audio_denoise_mask` as a general joint-AV control canvas — decoupled from cover-song constraints — alongside verified ComfyUI core mask mechanics, mathematical traps, and two cheap 1-render crux gates (`Crux A` and `Crux B`) required before building any new node or workflow surface.
- **Evidence discipline:** Core mask equations and shape contracts in §1 are **verified directly in source** (`comfy/model_base.py`, `comfy/ldm/minimax/model.py`, `comfy/samplers.py`, and this repo). Prior empirical anchors cite their existing docs/records. Every new paradigm in §2–§4 is explicitly **`[HYPOTHESIS / UNTESTED]`** until the §5 crux renders run and receive owner eye/ear verdicts.

---

## 0. Executive Summary & Strategic Map

Almost every video-generation stack treats video as the primary canvas and audio as either a post-hoc dub or an all-or-nothing lip-sync track (`audio_mask = 0.0` everywhere or `1.0` everywhere). MiniMax H3 is structurally different: it is a **single-stream 50-block bidirectional AV DiT** whose native inpainting path already assigns every `(channel, 25 ms)` target audio token its own AdaLN timestep and blend weight.

Viewed strategically — without constraining to music covers — three seemingly separate mask ideas (**per-channel `L/R` splits**, **partial-time freeze/unfreeze intervals**, and **continuous decaying freeze curves**) collapse into **one unified primitive**: a **`[1, 1, 2, T]` Audio Mask Canvas** feeding core's existing `audio_denoise_mask`.

| Strategic Tier | Core Mask Pattern | Long-Term Paradigm Unlocked | Strategic Ceiling (Honest Read) | Current Evidence |
|---|---|---|---|---|
| **1. Infinite Seamless AV Continuation** | **Temporal prefix** (`0..t0` frozen `0.0` → `t0..T` open `1.0`) | True multi-window **original AV storytelling** (voices, ongoing sentences, room reverb, and score carry continuously across window boundaries, not just music videos over pre-made MP3s). | **Highest architectural leverage** — closes the biggest seam in long-form native AV generation; main unknown is multi-hop audio latent drift. | `[UNTESTED]` (core native) |
| **2. Audio-Keyframed Directing ("Sound-First NLE")** | **Sparse temporal islands** (`m = 0` at hits/lines) & **First-and-Last-Audio (`FLA2VA`)** | Pin only key sound moments (a hero dialogue line, door slam, cymbal drop, or intro + outro tracks); bidirectional DiT attention invents visual wind-up/anticipation *before* the hit, room tone between hits, and aftermath after. | **High workflow leverage** — uses H3's native target-stream inpainting path rather than untrained `cond_audio` (`MiniMaxH3SoundCues`). | `[UNTESTED]` (core native) |
| **3. Performance-Driven World Completion & Multi-Actor Direction** | **Stereo `L/R` split** (`L = 0, R = 1` companion; or `L = A, R = B` both `0`, video open) | **(a) One-mic creation:** freeze dry speech/solo instrument in `L`, let open `R` synthesize millisecond-locked room reverb, foley, or band accompaniment + video in 1 pass; **(b) Multi-actor choreography:** hard-pan Speaker A Left / Speaker B Right to drive two simultaneous overlapping performers with zero masks. | **High differentiation, 2-bus ceiling** — `R` companion is mono (1 ch) and spatial panning caps at 2 independent channels (`L/R`). | `L`-frozen / `R`-open mechanics observed once (`arm_a_naked_bare`); reverse binaural lip-sync `[UNTESTED]` |
| **4. Expressive Sync-Authority Curves & Scratch-Foley Capture** | **Continuous `m(t)` curves** (audio muxed or decoded) & **step-decay** (non-vocal foley) | **(a)** DAW-style sync tension curves over long music videos (tight `0.0` lip/beat lock ↔ free `0.5..1.0` camera breathing); **(b)** scratch-foley / beatbox to photorealistic sound-world + video; **(c)** surreal BigVGAN latent dream-dissolves. | **Expressive directorial multiplier** layered on top of Tiers 1–3; not a standalone hi-fi vocal pillar due to latent-blend / SDEdit walls (§1.2). | Constant `audio_mask = 0.25` dancer verified ([`h3_audio_freeze.md`](../core/h3_audio_freeze.md#L168-L176)); time-varying curves `[UNTESTED]` |

---

## 1. Verified Core Mechanics & Mathematical Boundaries

Everything below is read directly from ComfyUI core and this repo's audio-freeze nodes (zero core patches required for static-per-run `[1, 1, 2, T]` masks):

### 1.1 What Core Already Supports Natively

1. **Per-`(channel, 25 ms step)` mask granularity:**
   - `comfy/model_base.py::MiniMaxH3._pool_masks_to_token_grid` reduces the channel dimension `C = 32` via `amax(dim=1, keepdim=True)` while preserving the full **`[B, 1, 2, T]`** `(stereo channel × 40 Hz audio frame)` layout (`25 ms` per latent step; [`h3_audio_rules.py`](../../h3_audio_rules.py)).
   - `comfy/model_base.py::MiniMaxH3._token_grid_masks` quantizes mask values onto a `1/256` grid (`ceil(m * 256) / 256`), and `comfy/model_base.py::MiniMaxH3._denoise_mask_values` passes `audio_denoise_mask` to the DiT whenever `amin(audio_mask) < 1.0 - 1e-3`.
   - `comfy/ldm/minimax/model.py::pack_audio` and `unpack_audio` pack audio in **channel-major order** (`ch0 t0..T-1`, then `ch1 t0..T-1`), matching `audio_denoise_mask[0, 0].reshape(-1)` in `comfy/ldm/minimax/model.py::MiniMaxH3Model._forward`.
2. **Per-token AdaLN timestep & velocity scaling:**
   - Inside `comfy/ldm/minimax/model.py::MiniMaxH3Model._forward`, every flattened `(ch, t)` token receives its own timestep `rows_t = (1.0 - m * sigma_a).clamp(max=t_pin_a)` (`t_pin_a = max(t_a, AUDIO_COND_TIMESTEP)` where `AUDIO_COND_TIMESTEP = 1.0`). When `rows_t` has multiple unique values (intervals, stereo splits, or ramps), `_time_embedding` embeds `unique_t` and `rows_to_mod_index` indexes per-token AdaLN rows across all `50` DiT blocks and `FinalLayer`.
   - After `_forward`, `comfy/ldm/minimax/model.py::MiniMaxH3Model.forward` scales predicted audio velocity by `out[1] = out[1] * audio_denoise_mask` before applying the `AUDIO_CARRY_SCALE` (`4.0`) dual-shift carry derivative.
3. **Full bidirectional DiT attention + mixed-causality AudioVAE:**
   - Across all `50` DiT blocks, target audio, target video, text, and conditioning tokens attend **bidirectionally across the entire clip `[0, T]`** (including both causal `t = 0` anchors and future-looking heads mapped in [`self_attention.md`](../self_attention.md)). Therefore, clean frozen audio at `t = 5.0 s` is visible to video and audio queries at `t = 0.0..4.9 s` from Step `0`.
   - Meanwhile, in `comfy/ldm/minimax/audio_vae.py` (`32 kHz`, `hop = 800`, dual-mono L/R; [`h3_fundamentals.md`](../core/h3_fundamentals.md)), **only the encoder's `pre_block` (`CausalAttention`) is causal**; both the DAC encoder convs and the **entire BigVGAN decoder** (`conv_pre`, `ups`, `resblocks`, `UpSample1d`/`DownSample1d`) are **non-causal (centered)**. Practically, the centered BigVGAN decoder helps smooth a `t0` prefix seam on decode (though `0..t0` will not decode bit-identically to a prior window), while the encoder's `CausalAttention` means a mid-clip frozen island (`t = 4.0..4.5 s`) should be padded with matching room tone — not digital zeros — before encoding so `0..4.0 s` digital silence is not baked into the island's latent context.
4. **Current repo coverage:**
   - [`audio_freeze.py`](../../audio_freeze.py) (`MiniMaxH3FreezeAudio`, `MiniMaxH3FreezeAudioWindow`) currently exposes only a single scalar `audio_mask` across all `(ch, t)`, though `context_noise_schedule` already implements temporal mask ramping (`"seam_taper"`) on the *video* context stream.
   - [`audio_refine.py`](../../audio_refine.py) (`MiniMaxH3AudioRefineMask`) writes scalar `video_mask` / `audio_mask` pairs.
   - [`dual_channel_cover.py`](../../dual_channel_cover.py) (`MiniMaxH3FreezeAudioChannel`, `MiniMaxH3UnfreezeAudioChannel`) proves channel-major per-channel `[0, 1]` masking (`left = 0.0`, `right = 1.0`) and bit-exact `SplitSigmas` handoff (`bench/check_dual_channel_cover.py`).

### 1.2 Hard Mathematical & Plumbing Traps (Do Not Rediscover)

1. **`KSamplerX0Inpaint` final-step latent blend (why slow clip-time ramps are NOT clean crossfades):**
   - `comfy/samplers.py::KSamplerX0Inpaint.__call__` executes `out = out * denoise_mask + self.latent_image * (1 - denoise_mask)` **on every step all the way through `sigma = 0`**.
   - Consequently, any audio token with a static fractional mask `0 < m(t) < 1` finishes sampling as a **permanent linear blend `(1 - m) * z_orig + m * z_gen`** in 32-channel `H3-AudioVAE` (DAC/BigVGAN) latent space. Across intermediate `m` (`~0.25..0.75`), blending two unrelated sounds produces phasey/watery double-exposure artifacts rather than a clean mix. For clean acoustic transitions, use a hard `0 -> 1` boundary (or a minimal 1–2 token seam feather); reserve long `0 -> 1` ramps for intentional surreal morphs or discarded-audio video-steering curves (§4).
2. **`denoise_mask_function` leaves `audio_denoise_mask` stale in `conds`:**
   - `comfy/samplers.py::process_conds` calls `model.extra_conds(..., denoise_mask=denoise_mask)` **once before the sampling loop**, baking `audio_denoise_mask` into `conds` via `MiniMaxH3._denoise_mask_conds`.
   - Dynamically mutating `denoise_mask` per step via `model_options["denoise_mask_function"]` updates `KSamplerX0Inpaint`'s latent blend while leaving the DiT's per-token AdaLN timesteps and `out[1] * audio_denoise_mask` velocity scaling stuck on the step-0 mask. Any step-varying mask schedule must therefore use `SplitSigmas` stage boundaries (as in [`dual_channel_cover.py`](../../dual_channel_cover.py)) or a model wrapper that synchronizes `audio_denoise_mask` alongside `denoise_mask`.
3. **Step-decay on singing vocals collapses back into Audio SDEdit:**
   - Under `shift_v = 12.0` vs. `shift_a = 3.0`, by the flow midpoint where video motion locks (`b = 0.50`, `sigma_v = 0.923`), audio is already down to `sigma_a = 0.750` (and `0.546` by step `20/28`). Re-injecting a source vocal latent during early steps and releasing it mid-schedule lands directly on the Audio SDEdit wall falsified in [`cross_modal_reinterpretation.md`](../cross_modal_reinterpretation.md) §1 (losing melody above `sigma_a ≈ 0.63` or trapping phase-vocoder vocal formants below `sigma_a ≈ 0.55`). Step-decay is therefore **off-limits for clean singing covers**, and strictly scoped to non-vocal rhythmic foley / sound-world re-texturing (§4.2).
4. **Dual-clock and `1/256` mask hygiene:**
   - Any multi-window continuation or cross-stream seam must stay on the `39 + 51m` dual-clock frame grid ([`h3_rules.py`](../../h3_rules.py), [`h3_audio_rules.py`](../../h3_audio_rules.py)).
   - Mask values `>= 0.999` are dropped by core (`_denoise_mask_values`), and every unique quantized `1/256` value on a ramp creates an extra `unique_t` row in `_time_embedding` (valid in core, minor AdaLN overhead if all `256` levels appear simultaneously).

---

## 2. Pillar A: Temporal Audio Masking (`m(t)` Intervals) — Highest Strategic Leverage

Freezing selected time spans (`m = 0.0`) while leaving the rest of the clip fully open (`m = 1.0`, zero latent blending on generated audio) unlocks three category-level capabilities:

### 2.1 Infinite Native AV Continuation (`0..t0` Frozen → `t0..T` Open) `[UNTESTED]`
- **Mechanism:** Extend [`MiniMaxH3FreezeAudioWindow`](../../audio_freeze.py)'s chained-window pattern from external MP3s to **original generated scenes**: copy the previous window's `39f` (`1.625 s = 65` audio tokens at `40 Hz`) tail for **both** video *and* generated audio latents, pin `0..1.625 s` at `m_v = 0, m_a = 0`, and leave `1.625..T` open (`m_v = 1, m_a = 1`).
- **Strategic unlock:** Solves the fundamental discontinuity of long-form native AV generation — speaker voice timbre, mid-sentence cadence, room acoustics, ambient beds, and musical tempo carry smoothly across window joins instead of resetting at every cut.
- **Primary risk to watch:** Multi-hop spectral/room-tone accumulation across 3–5 chained hops (distinct from the retired `fp8` `MiniMaxH3FrozenVideoCache` failure documented in [`cross_modal_reinterpretation.md`](../cross_modal_reinterpretation.md) §1, because native latent pinning uses full-precision uncached attention, but still requires a multi-hop ear check).

### 2.2 Audio-Keyframed Directing ("Sound-First NLE") & First-and-Last-Audio (`FLA2VA`) `[UNTESTED]`
- **Sparse acoustic keyframes (`m = 0` islands inside `m = 1` open space):** Pin only the moments whose timing actually matters — e.g., a `0.5 s` door slam at `4.0..4.5 s`, a hero spoken line at `1.0..2.5 s`, or a musical drop at `6.0..6.5 s` — directly inside the target audio stream.
  - Because Step-0 attention is bidirectional across `[0, T]`, video and audio during `0..4.0 s` can **anticipate** the `4.0 s` hit (head turn, hammer wind-up, breath intake, musical riser) and synthesize the natural reverb tail and reaction during `4.5..8.0 s`.
  - Compared to [`sound_cues.py`](../../sound_cues.py) (`MiniMaxH3SoundCues`, which injects untrained `cond_audio` rows at `t >= 0`), target-stream masking uses H3's native inpainting pathway and avoids duplicate-`t` RoPE competition.
- **First-and-Last-Audio (`FLA2VA`):** Pin `0..1.5 s` of Recording A and `6.5..8.0 s` of Recording B (`m = 0`), leaving `1.5..6.5 s` open (`m = 1`). H3 must synthesize both a coherent acoustic/musical transition and a matching visual bridge connecting two separate worlds — the exact acoustic dual of `fl2va`.
- **Edge-click hygiene:** Pinning an abrupt loud transient island inside open audio risks a step discontinuity at the `25 ms` mask boundary; test short ambient-tail padding around the island (or a 1–2 step `25–50 ms` transition) if clicks appear.

### 2.3 Human ↔ AI Takeover & Conversational Turn-Taking `[UNTESTED]`
- **Mechanism:** Freeze `0..2.0 s` of a real human recording (speech, laughter, guitar riff) at `m = 0` and open `2.0..8.0 s` at `m = 1` with `<d>` continuation or reply text. Works even on plain `t2va` / `fl2va` with **no `<Audio N>` reference prefix**.
- **Strategic unlock:** Zero-shot **voice takeover** (human starts a line, H3 finishes it in the same voice and room), **call-and-response dialogue** (human asks a question at `0..3 s`, on-camera character answers in the same acoustic space at `3..8 s`), and **solo riff → full-band expansion**.
- **Cover-lane tangent (secondary, parked behind 3-ref review):** Pinning a `39f` (`1.625 s`) clean **target-artist** room/band/vocal clip as a trimmable acoustic primer ahead of an unfrozen cover span (`1.625..10.125 s`, trimmed afterward) could anchor target-artist acoustics in-stream without consuming the `15.0 s` Ref2VA `<Audio>` prefix budget — only worth testing if 3-ref `<Audio 3>` ([`cross_modal_reinterpretation.md`](../cross_modal_reinterpretation.md) §4.6) leaves an artist/room-lock gap.

---

## 3. Pillar B: Per-Channel Stereo Masking (`L` vs. `R`) — 2-Bus Control Protocol

Rather than forcing wide-stereo music mastering through single-channel unfreezing, treat `H3-AudioVAE`'s dual-mono `[2, T]` pair as a **2-bus real-time control protocol**:

### 3.1 Single-Pass "Dry Stem → Finished World" (`L = 0` Frozen, `R = 1` Open, No Unfreeze) `[HYPOTHESIS]`
- **Mechanism:** Freeze a dry voiceover, monologue, vocal take, or solo instrument in `L` (`m_L = 0.0`) and leave `R` (`m_R = 1.0`) and video (`m_v = 1.0`) open — **without** running a Stage-2 unfreeze.
- **Prior anchor:** `arm_a_naked_bare` (`unfreeze = none`, `data/results/records/2026-12-02_dual_channel_cover_unfreeze.md`) already showed that `L` preserves the frozen guide while `R` synthesizes millisecond-aligned companion audio in the same pass.
- **Strategic unlock:** **One-mic world completion.** A creator records dry speech or one acoustic instrument and gets synchronized video *plus* a room-matched, millisecond-locked companion track (`R`: room reverb, footsteps, rain, crowd, backing instruments, or an answering voice) in a single forward pass — mixable afterward at any wet/dry balance against the untouched dry mic recording.
- **Honest ceiling:** `R` is **mono** (1 channel), making this a strong solo-creator accompaniment/foley/ambience bus rather than a native wide-stereo music master.

### 3.2 Zero-Mask Multi-Actor Binaural Choreography (`L = Actor A`, `R = Actor B`, Both `0.0`, Video `1.0`) `[UNTESTED]`
- **Mechanism:** Freeze two separate performances hard-panned into `L` and `R` (`m_L = 0, m_R = 0`) strictly to drive video (`m_v = 1`), muxing a clean stereo mix afterward.
- **Prior anchor:** Forward spatial L/R sensitivity is already verified in H3 (`h3_text_to_video_pika_binaural_dialogue_split`, [`spatial_query_routing.md`](../spatial_query_routing.md)). What is untested is the **reverse** direction: whether H3's `Q_vid -> K_aud` articulation heads (`ARTIC_9`, [`self_attention.md`](../self_attention.md)) route `L`-channel phonemes/rhythms to a left-frame performer and `R`-channel phonemes/rhythms to a right-frame performer.
- **Strategic unlock:** Solves **overlapping two-speaker dialogue and dual-instrument band choreography** in one pass using nothing but stereo panning in the input WAV — zero face masks, zero crops, zero multi-pass compositing.
- **Honest ceiling:** Hard-capped at 2 independent spatial buses (`L` and `R`).

---

## 4. Pillar C: Continuous / Decaying Freeze (`m: 0.0 → 1.0`) — Expressive Directorial Layer

Because of the §1.2 latent-blend and SDEdit boundaries, continuous freeze curves work best as an **expressive directorial layer on top of Pillars A and B**, not as a standalone hi-fi vocal generator:

1. **DAW-Style "Sync-Authority Automation" Curves (`m(t)` over clip time, original audio muxed) `[UNTESTED]`:**
   - Constant `audio_mask = 0.25` already demonstrated looser, more natural dancer motion than hard `0.0` ([`h3_audio_freeze.md`](../core/h3_audio_freeze.md#L168-L176)).
   - Generalizing `audio_mask` to a smooth temporal curve `m(t)` while discarding H3's audio and muxing the master lets a director automate **sync tension** across long music videos or performances: lock razor-tight lip/beat articulation (`0.0`) on vocal phrases and hits, smoothly relax (`0.25 → 0.8`) during instrumental bridges so camera and acting breathe naturally, then pull back to `0.0` on the drop with zero hard seam.
2. **Scratch-Foley / Acoustic Motion-Capture (`m(step)` decay on non-vocal rhythms) `[UNTESTED]`:**
   - While human singing formants expose partial-sigma SDEdit artifacts immediately, **percussive and ambient foley** is far more forgiving.
   - Pinning a rough human scratch track (beatboxing, table-tapping, hand claps, vocalized whooshes) during early steps locks the video's exact kinetic cadence; releasing the clamp mid-sample (via `SplitSigmas` or an AdaLN-synced wrapper per §1.2) lets H3 re-texture those transients into photorealistic explosions, steam pistons, ocean surf, or sci-fi machinery synchronized 1:1 with the visuals.
3. **Intentional Surreal / Dream-Dissolve AV Morphs (`m(t): 0.0 → 1.0`, H3 audio decoded) `[UNTESTED]`:**
   - Intentionally exploiting `KSamplerX0Inpaint`'s `(1 - m) * z_orig + m * z_gen` BigVGAN latent blend to dissolve real speech or music into an alien/dream soundscape while visuals morph in lockstep, exiting cleanly into native `m = 1.0` H3 audio at the end of the ramp.

---

## 5. Decision-Gated Crux Plan (No Premature Nodes)

Per [`AGENTS.md`](../../AGENTS.md) anti-drift rules, **do not build separate nodes** (`PrefixFreeze`, `IslandFreeze`, `RampFreeze`, `BinauralFreeze`) up front. If this thesis proves out, all three pillars share one clean abstraction: a `[1, 1, 2, T]` mask tensor feeding core's existing `audio_denoise_mask`.

Before designing any node schema or workflow, run **two cheap 1-clip crux tests** using real scenes and owner eye/ear review (**Crux A1 directly on undistilled Base-16** so Pika-6's coarser audio does not trigger a false-negative timbre cliff at `t = 2.0 s`; fast 6-step Pika is fine for **Crux A2** and **Crux B1** where video response is the primary check):

### Crux Test A — Temporal Prefix Continuation & Bidirectional Impact Anticipation (Gates Pillars A1 + A2)
- **Test A1 (Prefix continuation, Base-16):** One `192f` (`8.0 s`) undistilled Base-16 clip with `0..2.0 s` (`80` audio tokens) frozen (`m = 0.0`) from a clean real voice or solo acoustic guitar recording and `2.0..8.0 s` open (`m = 1.0`), video open (`1.0`) everywhere, `<d>` continuation text in the prompt, decoded via [`MiniMaxH3DecodeAudio`](../../h3_audio_vae.py).
  - **Ship signal:** Voice/instrument timbre, key, and room tone cross `t = 2.0 s` smoothly without an obvious click, timbre reset, or pitch cliff, and video tracks seamlessly across the seam.
  - **Kill / narrow signal:** Severe timbre/room reset or audible pop at `2.0 s` on Base-16 -> investigate 1–2 token seam feather or restrict Pillar A1.
- **Test A2 (Bidirectional anticipation island, Pika-6):** One `192f` (`8.0 s`) clip with a single real `0.5 s` loud physical transient (door slam, clap, or thunderclap) frozen at `4.0..4.5 s` (`m = 0.0`) — padded ahead of `4.0 s` with matching room tone before encoding so encoder `CausalAttention` does not bake digital silence into the island — with `0..4.0 s` and `4.5..8.0 s` open (`m = 1.0`), paired with a plain scene prompt (no explicit timestamp prose).
  - **Ship signal:** Visual motion during `3.0..4.0 s` physically winds up toward the `4.0 s` impact and the sound at `4.0..4.5 s` blends into natural room decay during `4.5..5.5 s`.
  - **Kill / narrow signal:** Video ignores the future frozen audio until `t >= 4.0 s` (purely reactive) or hard-clicks at both edges -> keep sparse timing on explicit prompts / `MiniMaxH3SoundCues` instead.

### Crux Test B — Reverse Binaural Multi-Actor Choreography (Gates Pillar B2)
- **Test B1 (Hard-panned overlapping two-speaker freeze, Pika-6):** One `141f` (`5.875 s`) two-person scene (`<Subject 1>` standing left, `<Subject 2>` standing right) with Speaker A's dry voice hard-panned `100% Left` and Speaker B's voice hard-panned `100% Right` **overlapping simultaneously** (not alternating turns that `<d>` prose or vocal timbre alone could separate) inside `MiniMaxH3FreezeAudio` (`audio_mask = 0.0`, video open `1.0`). If the first clip looks promising, run one **L/R-swapped control** at the matched seed to verify stereo panning — not voice timbre — drives which performer tracks which channel.
  - **Ship signal:** Left performer's lips cleanly track Left-channel syllables and right performer's lips cleanly track Right-channel syllables even during overlapping speech.
  - **Kill / narrow signal:** Both mouths flap to both channels or ignore L/R panning -> close Pillar B2 immediately (`0` wasted node code) and focus Pillar B strictly on `L = 0 / R = 1` single-pass companion audio (Test B2, if desired after Crux A).

### What Happens Only After Crux A/B Pass
- **If Crux A passes:** Design **one** minimal composable mask-canvas extension (either optional temporal span/curve inputs appended to [`MiniMaxH3FreezeAudio`](../../audio_freeze.py) / [`MiniMaxH3FreezeAudioWindow`](../../audio_freeze.py) or one small `MiniMaxH3AudioMask` utility node) + run a 3-window AV continuation drift check (Pillar A1).
- **If Crux A fails and Crux B fails:** Log the null verdicts in `data/results/records/`, keep the current `MiniMaxH3FreezeAudio` / 2-pass cover stack untouched, and move on.

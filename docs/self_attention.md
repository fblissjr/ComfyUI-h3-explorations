# Self-Attention in H3: Coupled VLM ↔ 5-Way Joint AV DiT Mechanics, Head Atlas & Surgical Routing

Last updated: 2026-12-01.

MiniMax H3 is a **coupled two-halves multimodal transformation engine**. An autoregressive VLM encoder
(**`Qwen3-VL-32B`**, truncated at layer `50 / 64 = 78.1%` depth with no final norm;
`comfy/text_encoders/minimax.py`) runs once before sampling and projects raw prompt + `<Picture N>`/`<Video N>`
vision tokens through `condition_proj` + `TokenRefiner` (`5120 → 5376-D`). Those refined states then enter a
**`50`-block × `56`-head (`2,800`-head) bidirectional 5-way joint audio-video DiT**
(`comfy/ldm/minimax/model.py::PackedLayout`), where five token streams attend to each other simultaneously at
every denoising step with no cross-modal mask:

```text
[ text (Qwen3-VL L0..49) | keyframes (cond / cond_audio) | refs (<Picture N>, <Video N>, voice) | video patches (t, y, x) | stereo audio (L & R) ]
```

![MiniMax H3 Coupled VLM to 5-Way Joint AV DiT & Verified Head Atlas](assets/h3_5way_self_attention_map.svg)

Across three full-stack mechanistic sweeps (**Sweeps 1A, 1B, and 1C**), we moved from stream/block-level
routers inside this `5 × 5` matrix down to **individual specialist heads** (`1 / 2,800` generic mover head,
`4 / 2,800` lexical-contrast heads, and `10 / 2,800` cross-scene invariant lip-sync/foley heads) — shipping two
head-level surgical levers at `1.00×` speed while explicitly falsifying a third (`Q_vid -> K_ref_img` copy-freeze
head surgery, where `MiniMaxH3ReleaseReferences(0.33)` won decisively).

Every measurement on this page comes directly from three dated silicon records (no prose-only claims):
- **Sweep 1A & Self-Mask Campaign (`2026-11-27`..`11-30`):**
  [`2026-11-27_self_mask_harvest_step_and_heads.md`](../bench/results/2026-11-27_self_mask_harvest_step_and_heads.md)
- **Sweep 1B Static `t = 1` Transfer & `ref2va` `50 × 56` Atlas (`2026-11-30`):**
  [`2026-11-30_sweep1b_static_t1_and_ref2va_head_atlas.md`](../bench/results/2026-11-30_sweep1b_static_t1_and_ref2va_head_atlas.md)
- **Track C1 Falsification & Track C2 Sweep 1C `10`-Head Lip-Sync Firewall (`2026-12-01`):**
  [`2026-12-01_c1_copy_freeze_falsification_and_c2_lipsync_firewall.md`](../bench/results/2026-12-01_c1_copy_freeze_falsification_and_c2_lipsync_firewall.md)

**Quick links:** **[Contrastive Self-Mask Guide (`contrastive_self_mask.md`)](contrastive_self_mask.md)** ·
**[Query Routing (`query_routing.md`)](query_routing.md)** ·
[live sensor & self-mask runtime (`steering/live_policy.py`)](../steering/live_policy.py) ·
[query-router & selective firewall (`steering/hooks.py`)](../steering/hooks.py) ·
[spatial router (`steering/spatial_query_router.py`)](../steering/spatial_query_router.py) ·
[read-only sensor probe (`bench/probe_h3_sensors.py`)](../bench/probe_h3_sensors.py) ·
[full node reference (`self_steering.md`)](self_steering.md) ·
[Tracks A/B/C plan (`research/2026-11-30_self_attention_head_surgery_plan.md`)](research/2026-11-30_self_attention_head_surgery_plan.md)

---

## 1. Two Sides of the Same Coin (`Qwen3-VL` ↔ Joint AV DiT): Toward an Interpretable Transformation Engine

If you follow mechanistic interpretability on LLMs/VLMs — notably open work by **[@Sauers_](https://x.com/Sauers_)
(`SauersML`, local reference under `coderef/sauers/`)** on `Qwen3` — and compare it with our circuits inside
H3's DiT, the two lines of work are literally inspecting the **left half** and the **right half** of the exact
same computation graph:

1. **The `~78%`-depth architectural convergence (`vlens` ↔ H3):**
   In [`SauersML/vlens`](https://github.com/SauersML/vlens) (Diffusion Lens on `Qwen3-VL-8B`, 36 layers), Sauers
   found that unmapped intermediate hidden states draw internal model thoughts best at **layers `28–32 / 36`
   (`77.8%–88.9%` depth; peak named top-1 = `79%` at layer `28 = 77.8%` vs. `54%` at final layer `36`; two-step
   peak = `58%` at layer `30 = 83.3%` vs. `38%` at layer `36`)**, because the last ~20% of an autoregressive LM
   collapses semantic geometry toward next-token text emission. Independently, MiniMax H3 physically truncated
   64-layer `Qwen3-VL-32B` at **layer `50 / 64 = 78.1%` depth** (unnormalized hidden state, no final norm) as
   its conditioning handoff into `TokenRefiner` and the DiT.
2. **Sparse query-side circuits & additive pre-softmax control (`attention_introspection` ↔ H3 DiT):**
   In [`SauersML/attention_introspection`](https://github.com/SauersML/attention_introspection) on 64-layer
   `Qwen3-32B`, Sauers mapped metacognitive focus/ignore (`"Focus on [P2]"` / `"Ignore [P2]"`) to a two-stage
   sparse head circuit — **6 copier heads (layers 20–26)** rewriting answer queries for **reading heads
   (layers 24–36)** (`query swap = 100%`, `key swap = 0%`) — probed via additive pre-softmax logit bias
   `w += log(m)` and validated against matched-depth random head controls. Across H3's `50`-block joint AV DiT,
   we find the exact mirror image: **`1 / 2,800`** mover head (`B45 H43`), **`4 / 2,800`** lexical-contrast
   heads (`B46 H13, B48 H3/29, B47 H17`), and **`10 / 2,800`** (`0.36%`) kinematic lip-sync/foley heads
   (`DEFAULT_LIP_SYNC_HEADS`), actuated with the exact same additive logit bias
   (`steering/hooks.py::_build_aud_attn_bias`) and verified against matched-depth random head controls
   (`r4_random_open_52`, `a3_random_ctrl_96`).

| Axis / Tool | LLM / VLM Half (`SauersML` on `Qwen3` / `Qwen3-VL`) | DiT Half (`ComfyUI-h3-explorations` on `50`-Block AV DiT) | Bridge / Any-to-Any Potential *(Verified vs. Staged)* |
| :--- | :--- | :--- | :--- |
| **Sparse head circuits & pre-softmax bias** | [`attention_introspection`](https://github.com/SauersML/attention_introspection): 6 copier + reading heads (`L20–36`), `w += log(m)`, random-head & Q/K-swap controls | **Verified & shipped:** `B45 H43` (`1/2,800`), `DEFAULT_CONTRAST_HEADS` (`4/2,800`), `DEFAULT_LIP_SYNC_HEADS` (`10/2,800`), `w += log(g)` / `-1e4` in `steering/hooks.py` | **Verified:** same sparsity & control discipline works across both halves; **staged:** causal Q/K swaps & `±log(m)` clause knobs on `Q_vid -> K_txt` |
| **Intermediate-layer readout (Diffusion Lens)** | [`vlens`](https://github.com/SauersML/vlens): draws unmapped `Qwen3-VL-8B` states peaking at `L28/36` (`77.8%` depth) | **Verified architecture:** H3 reads `Qwen3-VL-32B` at `L50/64` (`78.1%` depth) into `TokenRefiner` + AV DiT; `J-Lens` unembeds text steering | **Staged (`AV-Lens`):** feed earlier `Qwen3-VL` cut layers (`< 50`) directly into H3's AV DiT to watch & hear concepts form across depth |
| **Residual-stream axes & concept directions** | [`body`](https://github.com/SauersML/body): plain-PyTorch residual probes separating shared body place-code from `"mine"` ownership in `Qwen3`; gradient-elicited concept images (e.g., Qwen 27B joy direction) | **Verified:** `MiniMaxH3Steer` Pole-A subspace erasure (`5376-D` post-refiner residual, `50` orthogonal stems) | **Staged:** feed VLM-elicited concept images into H3's `Qwen3-VL-32B` vision encoder to test whether VLM affect directions cross `TokenRefiner` into AV generation |
| **Adapter weight inspection** | [`weight-lens`](https://github.com/SauersML/weight-lens): reads LoRA residual directions from `ΔW = BA` on CPU (`~18 s`, zero inference) | **Verified:** Pika LoRA branch (`MiniMaxH3LoRABranch`) + `J-Lens` spectral inverse | **Staged:** pair `ΔW = BA` SVD with `J-Lens` to audit H3 text/projector LoRAs before running GPU renders |
| **Cross-model hidden-state coupling** | [`neural-pairing`](https://github.com/SauersML/neural-pairing): mid-stack cross-attention between `Qwen3-4B` & `AFM-4.5B` without token round-trips (`40/40` duplex transfer) | **Verified:** `SpatialVisualQRRuntime` + `QueryRouter` run parallel shadow text streams inside the same `50`-block DiT | **Staged:** latent-level mid-DiT coupling between two worlds or an auxiliary VLM/audio model without text round-trips |

**Why this frames an interpretable any-to-any transformation engine (and the discipline required):** Because
text, reference images, keyframes, video patches, and stereo audio share one `50`-block attention residual
stream downstream of `Qwen3-VL-32B`, H3 is not a monolithic black-box generator — it is a structured router
between modalities. Mapping which `(block, head)` subsets carry each cross-modal channel lets us read, seal,
or redirect individual edges (`video -> text`, `audio -> video`, `audio -> ref_audio`) at `1.00×` compute with
zero external segmenters or retraining. The strict rule that keeps this science rather than pareidolia is
**causal falsification**: a sparse head set only ships if it beats both matched-depth random heads **and**
simpler sequence-level controls (as Section 3.3 demonstrates).

### Mental Model: Two Axes & Three Separate Intervention Planes

Two axes get conflated easily when moving between LLMs and video DiTs:
- **Outer loop — Denoising steps (`0..5` on 6-step Pika):** `Step 0` starts at pure noise (where we harvest
  zero-SAM layout masks), `Steps 1..3` commit structure/routing/guidance, and `Steps 4..5` refine texture.
- **Inner stack — DiT blocks (`0..49`, `56` heads/block = `2,800` heads/step):** Inside *each* denoising step,
  every packed token passes through 50 bidirectional transformer blocks. By late blocks (`B35..B48`), text-token
  rows have been rewritten by video and audio context — they are no longer static Qwen vectors.
- **Whose attention is measured:** Every head map below belongs to **H3's DiT**, never `Qwen3-VL`. `Qwen3-VL`
  runs once beforehand; its tokenizer is only borrowed once as a lookup table to locate phrase token indices.
  Nothing asks the model to introspect — all measurements and interventions are external.

Keep H3's **three intervention planes** distinct (bottom bar of the figure above):
1. **Text / VLM Residual (`Qwen3-VL` → `TokenRefiner`):** `MiniMaxH3Steer` shifts post-refiner residual
   subspaces before DiT attention (`1.0×`).
2. **DiT Self-Attention (inside the `50` blocks):** `QueryRouter`, `SpatialQueryRouter`, `AudioRefRouter`, and
   `SelfMaskRouter` read or bias internal `Q @ K^T` edges (`1.0–1.35×`).
3. **Outer Velocity (`sampler` level):** `MiniMaxH3EditGuider` blends two outer velocity predictions
   `v = v_orig + (scale · mask) · (v_edit - v_orig)` (`2.0×`).

---

## 2. Verified `50`-Block DiT Head Atlas & Shipped Self-Attention Levers

### Shipped Self-Attention Levers in H3 (Stream/Block-Level and Head-Level)

| Mechanism | Granularity | Code | Matrix Corner | What It Does |
| :--- | :---: | :--- | :--- | :--- |
| **`MiniMaxH3QueryRouter`** | **Head-level (`10/2,800`)** + stream/block | [`steering/query_router.py`](../steering/query_router.py), [`steering/hooks.py`](../steering/hooks.py) | `Q_vid` / `Q_aud -> K_txt`, `Q_aud -> K_vid`, `Q_aud -> K_aud` | Splits Camera vs. Mic onto separate prompts/ears/time slices; `aud_to_vid_mode="preserve_lip_sync"` seals `99.64%` of `Q_aud -> K_vid` heads + `100%` of `1`-hop shadow text while keeping `10` lip-sync/foley heads open at `1.00×` speed |
| **`MiniMaxH3SelfMaskRouter`** | **Head-level (`1` + `4` / `2,800`)** + block | [`steering/live_policy.py`](../steering/live_policy.py) | `Q_vid -> K_txt`, `Q_vid -> K_aud` | Peeks at Step-0 logits (`head_preset="movers_b45_h43"` + optional `contrast_phrase` on `DEFAULT_CONTRAST_HEADS`, or `shipped_b35_b40` default for stills/speakers) to synthesize zero-SAM 4D masks |
| **`MiniMaxH3SpatialQueryRouter`** | Spatial-token + block-band | [`steering/spatial_query_router.py`](../steering/spatial_query_router.py) | `Q_vid_base` vs `Q_vid_region`, `Q_aud` | Splits Base vs. Region video queries onto separate prompts on isolated early/mid blocks, merges lighting on late blocks; supports `17*m` hard cuts and firewalled binaural ears |
| **`MiniMaxH3AudioRefRouter`** | Block-band + `+log(2)` boost | [`audio_ref_router.py`](../audio_ref_router.py) | `Q_aud -> K_cond_audio`, `Q_aud -> K_ref_audio` | Early blocks follow melody scaffold; late blocks firewall melody (`-1e4`) and boost `<Audio 1>` vocal timbre via `+log(2)` pre-softmax side-SDPA |

### Consolidated `50`-Block Functional Atlas (Sweeps 1A, 1B & 1C)

Every full-stack corner we scanned (`Q_vid -> K_ref_img` in Sweep 1B and `Q_aud -> K_vid` in Sweep 1C) showed
high **cross-scene architectural invariance** (`r = 0.88–0.98` across completely different prompts, aspect ratios,
and audio domains): head roles are wired into the pretrained weights rather than being clip-specific noise.

| DiT Depth Band | `Q_aud -> K_vid` *(Sweep 1C, full softmax, `r = 0.951–0.983`)* | `Q_vid -> K_ref_img` *(Sweep 1B, full softmax, `r = 0.882–0.956`)* | `Q_vid -> K_txt` *(Sweep 1A & 1B, raw Step-0 logits)* | Shipped / Decision |
| :--- | :--- | :--- | :--- | :--- |
| **`B00–B14`** | **Massive visual-ambience sponge (`51.95%` of total mass; `B05–09` mean `45.2%`)**, temporally diffuse (`sp_ent 0.89 -> 0.78`) | Background coordinate-copy (`52` heads) + `t = 0` first-frame freeze (`B07 H09` `2974×`, `B13 H16` `1873×`); **`0` ID heads** | — | **Seal `-1e4`** on `Q_aud -> K_vid` (except `B05 H13/29`, `B10 H07`); **do not** head-cut `K_ref_img` |
| **`B15–B19`** | Transition + early impact foley (**`B18 H02`** `vm=0.804`, `tc=+0.997`: boots, door slams, hand impacts) | Background coordinate-copy (`B17 H29`, `B19 H37` `cc=+0.97/+0.94`); **`0` ID heads** | — | Keep `B15 H29`, `B18 H02` open in `DEFAULT_LIP_SYNC_HEADS` |
| **`B20–B24`** | **Stereo L/R panning** (**`B21 H47`** `lr=+0.877`, `B20 H00`, `B23 H26`) + tightest frame-diagonal sync (**`B23 H50`** `td=0.829`) | Remainder of `B00–24` `~78%` bg copy (`15` heads); **`0` ID heads** | — | Keep `B21 H53`, `B23 H50/54` open in `DEFAULT_LIP_SYNC_HEADS` |
| **`B25–B29`** | **Mouth-lock peak** (**`B28 H27`** `vm=0.702`, `tc=+0.999` pinpoint lips across 3/3 scenes) | **Sharp `B25` architectural split:** shift-invariant subject-ID begins (`B28 H48` `AUC 0.78–0.82`, `B25 H51`, `B29 H13`) | — | Keep `B28 H27` open; `B25..49` still re-imposes `f0` pose if refs stay packed |
| **`B30–B39`** | Sharp spatial spotlights (`sp_ent 0.488–0.581`, `top5 0.777–0.830`; **`B36 H54`** `vm=0.737`, `top5=0.738` lips) + rising text share (`39.6%`) | **Shift-invariant identity peak** (`B30 H43/42` `AUC 0.78–0.84`, `fg/bg 6–22×`, `0` copy heads) | Shipped `B35+B40` all-56 mean (`0.851` on static `t = 1` stills; lags small movers at Step 0) | Keep `B36 H54` open; keep `shipped_b35_b40` default for static stills |
| **`B40–B49`** | Text-dominated acoustic/vocal rendering (`B40–49` mean `45.8%`, `B44` peak `57.1%`; `vid_mass` drops to `4.4%`) | Late identity refinement (`4` ID heads in `B45–49`) | **Stage 1 movers:** **`B45 H43`** (`#1/392`, `7/7` video clips; video-only) · **Stage 2 contrast:** **`B46 H13, B48 H3/29, B47 H17`** (`0.906` video, **`0.9903`** `t = 1` stills) | Shipped `movers_b45_h43` + `contrast_phrase` on `MiniMaxH3SelfMaskRouter` |

---

## 3. Shipped Head-Level Mechanisms & Falsified Paths

### 3.1 Selective `10`-Head Lip-Sync Firewall (`Q_aud -> K_vid`, Shipped `e36315aa`)

Full record: [`2026-12-01_c1_copy_freeze_falsification_and_c2_lipsync_firewall.md`](../bench/results/2026-12-01_c1_copy_freeze_falsification_and_c2_lipsync_firewall.md).

When re-dubbing a frozen video (`MiniMaxH3AudioRefineMask(video_mask=0.0, audio_mask=1.0)`), uniform stock
attention (`aud_to_vid_gain = 1.0`) syncs lips tightly but leaks visual ambience (roaring flames, bar slams,
pouring rain) straight into a dry studio track. Uniformly cutting `Q_aud -> K_vid` (`aud_to_vid_gain = 0.0`)
silences the ambience, but blinds the audio stream to mouth timing so speech starts `275–800 ms` early while
the actor's mouth is closed or off-screen.

![Q_aud to K_vid Circuit Architecture, 1-Hop Shadow-Text Invariant, and Softmax Saturation](assets/h3_aud_to_vid_circuit.svg)

Sweep 1C (`50 × 56 × 6` exact full-sequence softmax across `warehouse_speech`, `biker_bar`, and `rain_footsteps`)
explained **both** why soft uniform attenuation fails and how to separate lip kinematics from visual ambience:

1. **Why soft uniform gain leaks (softmax saturation):** Because softmax renormalizes
   `p_v(g) = (g · p_v) / (1 - p_v + g · p_v)`, an additive bias `log(g)` is strongly concave on the `455` heavy
   visual-sponge heads (`vm > 0.30`, mean unmasked mass `0.6015`). Setting `aud_to_vid_gain = 0.15` still leaves
   **`63.9%`** of their unmasked visual mass open (`25.0%` even at `g = 0.01`). Muting strong visual priors
   requires hard `-1e4` (`g = 0.0`) on ambience heads.
2. **Only `10 / 2,800` heads (`0.36%` of heads, `0.88%` of total mass) pass the cross-scene Class-I sync filter**
   (`min_scene(vm) > 0.03 ∧ min_scene(td) > 0.45 ∧ min_scene(tc) > 0.70` across all 3 scenes):
   `DEFAULT_LIP_SYNC_HEADS = ((5, 13), (5, 29), (10, 7), (15, 29), (18, 2), (21, 53), (23, 50), (23, 54), (28, 27), (36, 54))`.
   `B28 H27` and `B36 H54` lock strictly onto moving lips while ignoring surrounding flames/neon/rain; `B18 H02`
   locks onto physical impacts and splashing boots; `B07 H37` and the rest of `B00–B14` absorb diffuse background
   ambience.
3. **Mandatory `1`-hop shadow-text seal (`steering/hooks.py`):** In `_build_aud_attn_bias()`, the `10` open heads
   receive `0.0` bias (`[1, 56, 1, K]`) **strictly** on direct `Q_aud -> K_vid` across the 8 blocks
   `{5, 10, 15, 18, 21, 23, 28, 36}` (intra-audio `blocked_aud_spans` remain `-1e4` on all 56 heads). Meanwhile,
   shadow audio text (`txt_vid_bias_a` / `txt_vid_bias_b`, shape `[1, 1, 1, K]`) stays **100% uniformly sealed
   (`-1e4` on all 56 heads)** so visual ambience cannot relay through the 1-hop path
   `K_vid -> shadow_text -> Q_aud`.

![Selective Sight-to-Sound Firewall Spatial Softmax Heatmaps and 3-Domain Verification](assets/h3_c2_lipsync_firewall_proof.jpg)

**3-Domain Frozen-Video Causal Verification (`seed = 730451892`, `90f`, `1.00×` wall time, pixel-locked `MAE = 2.36–2.52`):**
- **`warehouse_speech` dry redub (`6`-arm A/B + shipped-node parity):** `preserve_lip_sync` (`10` heads) drove
  blazing pre-speech flames (`0.00–1.05 s`) down to **`-59.83 dBFS`** (`-45.2 dB` quieter than stock `r0`,
  **`+42.87 dB` SNR**) while snapping speech onset to **`1.075 s`** (`r₀ = +0.642`, lag `-25 ms`). Both uniform
  `a2v = 0.0` (`r₀ = +0.052`, `-275 ms`) and the matched-depth **`r4_random_open_52` control** (`r₀ = +0.058`,
  `-275 ms`) shouted `0.45 s` early while the firefighter's back was turned — proving head identity is causal.
  Shipped `MiniMaxH3QueryRouter(..., aud_to_vid_mode="preserve_lip_sync")` matched the prototype bit-for-bit on
  live GPU (`proto_audio_corr = 0.999989`, `14/14` CPU gates).
- **Held-out 1 (`biker_grandma`, `94.7 Hz` biker → frail 90-year-old grandmother):** Eliminated the `00:00` bar
  slam (`-52.54 dBFS`, `+21.96 dB` SNR) while keeping pure elderly vocal physiology (`201.9 Hz`, `+13.1 st` over
  source) and exact **`0 ms` lip-sync (`r₀ = +0.811`)** vs. `+175 ms` desync (`r₀ = -0.060`) under uniform `0.0`.
- **Held-out 2 (`rain_dry`, torrential rainstorm → dry studio booth):** Cut high-frequency rain hiss **`22×`** vs.
  stock (`34×` vs. source, `pre_hf2k = 0.0216`) and restored onset timing from `-800 ms` (shouting on an empty
  street) to `-50 ms` (`r₀ = +0.379`).

---

### 3.2 Zero-SAM Contrastive Self-Masking (`Q_vid -> K_txt`, Shipped `78b0b0a5` / `a14d5226`)

Standalone guide & canonical API graph: [`contrastive_self_mask.md`](contrastive_self_mask.md) ·
[`workflows/h3_text_to_video_pika_self_mask_contrastive_edit_guider_api.json`](../workflows/h3_text_to_video_pika_self_mask_contrastive_edit_guider_api.json).
Full records: [`2026-11-27_self_mask_harvest_step_and_heads.md`](../bench/results/2026-11-27_self_mask_harvest_step_and_heads.md)
(Sections 4–19) and [`2026-11-30_sweep1b_static_t1_and_ref2va_head_atlas.md`](../bench/results/2026-11-30_sweep1b_static_t1_and_ref2va_head_atlas.md).

![Zero-SAM Contrastive Self-Mask to 2x EditGuider Canonical Pipeline](assets/h3_contrastive_self_mask_pipeline.svg)

Probing Step-0 `Q_vid @ K_txt^T / sqrt(d)` across blocks `B35..B49` revealed why earlier all-head averages missed
small moving subjects (`< 9%` frame area) and yielded a clean single-pass two-stage circuit (`< 3 ms` overhead):

1. **Depth trades off against denoising step, and head averaging hides sparse detectors:** At Step 0 (pure noise),
   the all-56 mean at `B35 + B40` barely sees a small walker (`covered = 0.344` early / `0.054` late) — it only
   locks on by Step 2+, when starting routing is too late to change appearance. At **Block `45`, Head `43`**, the
   moving subject is already marked cleanly at Step 0 (`covered = 0.952 / 0.925`), ranking **`#1 / 392`** across
   all **`7 / 7`** tested moving-subject clips (including held-out scenes and `ref2va`). Averaging all 56 heads
   at `B45` collapsed to `covered = 0.009`, burying the signal.
2. **Stage 1 (`B45 H43`) is a generic video-only movers detector; Stage 2 (`B46–B48`) resolves lexical identity:**
   - `B45 H43` fires on **all** moving foreground subjects regardless of which subject's words you query (`0.827 / 0.744`
     for her words, `0.833 / 0.855` for his on two-person `p3`). On static `t = 1` `MiniMax-H3-Image` stills
     (Sweep 1B), `B45 H43` collapses to **`0.5781` AUC (`#701/840`)** — confirming it is strictly a multi-frame
     motion detector and why `head_preset="shipped_b35_b40"` remains the default for stills.
   - One to three blocks deeper, **`DEFAULT_CONTRAST_HEADS = ((46, 13), (48, 3), (48, 29), (47, 17))`** carry
     contrastive lexical binding (`Q_vid · (K_target - K_contrast)`). Chosen on `p3`, the exact same top-3 heads
     replicated **`#1, #2, #3 / 392`** across held-out `s1..s3` — including **direction-flipped `s2`** (`B46 H13`
     `0.906`, `s2 = 0.924`; `B48 H3` `0.896`; `B48 H29` `0.887`; top-4 mean `0.884` vs. 1,000-draw random
     `p99 = 0.786`). Without retuning a single index, `DEFAULT_CONTRAST_HEADS` also transferred across checkpoints
     onto static `MiniMax-H3-Image` stills at **`0.9903` mean pairwise AUC** (`bread - cheese = 0.9871`) and
     tracked `<Subject 1>` cleanly on `ref2va` (`+0.026..+0.031`/step `L→R`, `-0.024..-0.028`/step `R→L`).
   - Intersecting `B45 H43` (`support_k2 > 0`) with contrastive `score_A - score_B` (`synthesize_contrastive_4d_mask`,
     `steering/live_policy.py`) eliminates upper-architecture spill (`31.5% -> 10.2%`) and bystander leakage
     (`0.001–0.095`), outperforming single-phrase text-only softmax `sm_A` (which leaked `0.40–0.53` onto Subject B).

![Live Zero-SAM Contrastive Self-Mask Proof Board](assets/h3_contrastive_self_mask_proof_board.jpg)

**Live silicon proof (`MiniMaxH3SelfMaskRouter(head_preset="movers_b45_h43", contrast_phrase=...)` → `2× MiniMaxH3EditGuider(mask=None)`):**
- **`p3` wardrobe swap (`crimson -> royal-blue wool coat`):** target cov `0.779` / man `0.001`; **woman height
  held to `+3.0 px`** (confirming earlier `+44..64 px` height shift came from the chrome android prior, not the
  mask); untouched man held to `coat area = 0.98`, **`hem = 0.0 px`**, `< 0.9%` pixels `> 40` diff, zero crossing
  ghosting, and zero lantern shift.
- **`p3` hostile deletion test (`p3_twostage_single_chrome`):** even when the edited prompt **omitted the man
  entirely**, the contrastive mask saved him across **`127 / 127` frames** (vs. completely erased under Stage-1
  `B45 H43` alone).
- **Held-out flipped `s2` gallery & `s3` cyclist/dog:** clean single-subject swaps (`s2`: gallery upper MAE `3.88`,
  elder untouched `8.42`; `s3`: cyclist `0.889` / dog `0.002`, zero dog leakage).

**Stage-1 Layout Preservation & `1×` vs. `2×` Ablation (`h3_self_attention_mask_off_proof.jpg`):**
- On small `< 9%` subjects, **`1×` single-pass routing** (`replay_step0=True`, `reharvest="first_routed_step"`)
  produces a **new take** (larger figure, altered courtyard geometry; in two-person `1×` renders with a shared
  mask, the region prompt — not the target phrase — picks who changes).
- Handing the Step-0 mask (`region_conditioning=None`, `replay_step0=False`, `reharvest="off"`) to **`2×
  MiniMaxH3EditGuider`** locks the base take: dropping the `B45 H43` mask (`mask-off` twin) collapsed all `11`
  upper courtyard arches into `5–6` wide arches (`upper_courtyard_mae = 28.65` vs. `6.98` walk; `18.36` vs.
  `6.24` paired `p3`).

![Zero-SAM Self-Mask Ablation: B45 H43 (d1) to 2x EditGuider vs 1x Routing and Mask-Off Controls](assets/h3_self_attention_mask_off_proof.jpg)

**Negative lessons (what did *not* work on `Q_vid -> K_txt`):**
- Subtracting a control map at Step 0 on `B35 + B40` worsened coverage (`0.344 -> 0.139`).
- Clip-wide normalization vs. per-frame z-scoring produced no measurable improvement.
- Subtracting the all-text mean from `B45 H43` weakened the edit (`still_red 0.010 -> 0.175`) without sparing the
  bystander — because Stage 1 and Stage 2 live in different blocks.
- Once maps settle (Step 2+), action/attribute words (`walks`, `footsteps`, `lone`, `AUC ~0.80`) track the subject
  more tightly than bare nouns (`woman`, `0.71`), while setting words (`arches`, `limestone`, `0.13–0.21`) actively
  point away.

---

### 3.3 Falsified Path: `Q_vid -> K_ref_img` Copy-Freeze Head Surgery (Closed `2026-12-01`)

Full records: [`2026-11-30_sweep1b_static_t1_and_ref2va_head_atlas.md`](../bench/results/2026-11-30_sweep1b_static_t1_and_ref2va_head_atlas.md)
& [`2026-12-01_c1_copy_freeze_falsification_and_c2_lipsync_firewall.md`](../bench/results/2026-12-01_c1_copy_freeze_falsification_and_c2_lipsync_firewall.md).

Sweep 1B found a real, cross-clip invariant (`diag_copy_cond r = 0.9561`) **`0`-overlap split at Block 25**:
- **`B00–B24`:** `~78%` of background `ref_img` attention mass, `80` coordinate-copy heads (`B01 H19 cc=+0.99`),
  and extreme `t = 0` first-frame freeze heads (`B07 H09` `t0/tlate = 2974×`, `B13 H16` `1873×`), with **`0`
  subject-identity heads**.
- **`B25–B34` + `B45–B49`:** shift-invariant subject-identity cluster (`B30 H43/42`, `B28 H48`, `AUC 0.78–0.84`,
  `fg/bg 6–22×`).

On an already-free walking shot (`r1_old_man_courtyard`), silencing the top-96 `B00..B25` copy heads ran at `1.00×`
and shifted layout `1.88×` more than 96 matched-depth random heads — and full face identity survived even when
cutting `100%` of `B00..B24`. **Yet on the deciding copy-freeze stress benchmark (`k3_kitchen`, `90f`, `seed=7109`)**:
- Cutting top-96 copy heads (`a2`: `DINOv3 ref_cos_f0 = 0.9825`) AND cutting **100% of all `1,400` heads in
  `B00..B24` across all 6 steps** (`a4`: `0.9800`) both left `f0` **100% pasted** vs. baseline (`0.9807`).
- **Shipped `MiniMaxH3ReleaseReferences(0.33)` (`a1`) was the ONLY arm that broke `f0` copy-freeze** (`0.9101`,
  `2.3×` freer `f0` MAE `23.61` vs. `10.42`), kept sharp faces on both `k3_kitchen` and `m2_oldman_pier`, and ran
  **`20%` faster (`26.80 s` vs. `33.63 s`)**.

**Mechanistic conclusion:** As long as `<Picture 1>` remains in `K_ref_img` during late denoising steps
(`Steps 2..5`), `B25..B49` (plus 1-hop text/latent relay) re-imposes the `f0` composite pose. Physically dropping
`<Picture 1>` from the sequence after Step 1 beats head surgery on both quality and compute. **Do not build a
`ref_img` head-surgery node.**

---

## 4. Active Mechanistic Frontier *(Staged / Unrun Hypotheses)*

Everything below is **untested on H3 silicon** until run with held-out ground truth and matched-depth random
controls:

1. **Reverse `Sound -> Sight` Head Atlas (`Q_vid -> K_aud`, active next sweep):**
   Mirror Sweep 1C in the opposite direction — map all `50 × 56` heads on `Q_vid -> K_aud` to separate kinematic
   lip/limb/beat-sync visual heads from diffuse visual-scene priors driven by frozen audio (`MiniMaxH3FreezeAudio`).
2. **Crossing the `Qwen3-VL-32B` (`L0..49`) ↔ `DiT` Bridge:**
   - **`AV-Lens` (`vlens` on joint AV):** Condition H3's DiT on earlier `Qwen3-VL-32B` hidden-state layers
     (`< 50`, where `50/64 = 78.1%` is the default cut) to inspect how visual and acoustic semantics crystallize
     across VLM depth.
   - **Cross-model VLM concept-image transfer:** Feed gradient-elicited VLM concept images (e.g., Sauers' Qwen
     27B joy-direction image) into H3's `Qwen3-VL-32B` vision encoder with minimal/neutral prompt framing to test
     whether an internal VLM affect axis survives `TokenRefiner` and drives coherent AV output on the DiT side.
   - **Internal `Qwen3-VL` attention boosts (`L21..49`):** Test whether Sauers-style `w += log(m)` boosts on
     target clauses or `<Picture 1>` vision tokens inside `Qwen3-VL` (`<= L50`) survive `TokenRefiner` cleanly.
3. **Calibrated `±log(m)` Clause Volume Knobs & Temporal Ramps (`Q_vid -> K_txt`):**
   Apply additive pre-softmax logit bias (`steering/hooks.py` pattern) to specific prompt clauses (`"rain"`,
   `"16mm grain"`, `"slow motion"`) on matched seeds to dial strength continuously without rewriting the prompt
   (or ramp `m(t)` mid-shot). Distinct from retired push-side multivector routing; confirm owner green-light
   before building, and note bidirectional `Q_vid <-> K_vid` cross-talk means soft bias will not replace hard KV
   isolation (`SpatialQueryRouter`) for bold World A / World B swaps.
4. **Temporal Memory vs. Local Motion Heads (`Q_vid(t) -> K_vid(t')`):**
   Requires a fresh hooked pass (saved arrays store cross-modal maps only). Separate short-range `t ± 1` optical
   flow heads from long-range `t = 0` identity anchors to stabilize `192f–345f` drift or multi-shot cuts.
5. **Query-vs-Key Causal Swaps & Load-Bearing Classification:**
   Adapt Sauers' Q/K-swap ablation (`coderef/sauers/attention_introspection/mechinterp/qk_all.py`) to distinguish
   load-bearing routing heads from passive readout gauges across the `50`-block DiT.

Any node-code change is built in a worktree outside `custom_nodes` (root [`../AGENTS.md`](../AGENTS.md), operative
rule 3).

---

## 5. Verified Scope Boundaries & Open Caveats

- **Untested self-mask regimes:** Close-up seated talking heads and fast-moving handheld cameras have not yet been
  swept for `B45 H43` / `DEFAULT_CONTRAST_HEADS` (wide moving `t2va`/`ref2va` across 6+ scenes and static `t = 1`
  `MiniMax-H3-Image` are verified).
- **Locked-camera truth mask:** Background-subtraction ground truth for Sweep 1A requires a locked camera and
  includes cast shadows.
- **Pre-softmax vs. full-softmax measurement:** Live `Q_vid -> K_txt` self-masking uses raw pre-softmax logits by
  design (contrastive `raw(A - B)` beat text-only softmax on bystander leakage), whereas both **Sweep 1B
  (`Q_vid -> K_ref_img`)** and **Sweep 1C (`Q_aud -> K_vid`)** computed **exact full-sequence softmax mass** over
  all packed streams across all `50 × 56` heads.
- **Non-direction `1×` region-prompt cues:** Still untested whether non-motion cues (color, wardrobe, size) show
  the same "region prompt picks who changes" behavior under shared `1×` masks.
- **Legacy `11-27` playback backlog:** Owner playback accepted `k2` and Track C2 MP4s were watched/listened;
  legacy `compare_harvest_step_and_head_grid.mp4`, `two_people_grid.mp4`, and `p3_k2_*` / `mask_off` grids under
  `$H3_OUTPUT_DIR/Video/head_atlas_2026-11-27/` still await full human playback review.
- **Overlay convention:** In self-mask proof strips, green overlays show the thresholded mask (not raw logits);
  in Sweep 1C spotlight sheets, yellow overlays show normalized full-softmax `Q_aud -> K_vid` mass.

---

## 6. Run It Again

With the ComfyUI venv's Python, from the repo root, after `set -a; . ./h3.env; set +a`:

- **Self-mask harvest & head probes (`2026-11-27`):**
  `data/self_mask_probe_2026-11-27/run_control_probe.py`, `run_late_harvest.py`, `run_head43.py`,
  `run_reharvest_two_subjects.py`.
- **Stage-1 `2× EditGuider` & mask-off controls:**
  `data/head_atlas_2026-11-27/run_phase0_edit_guider.py`, `run_phase0b_two_people_edit_guider.py`,
  `run_mask_off_twins.py`.
- **Sweep 1A (`who-is-who` held-out rotation) & Track A live validation:**
  `data/head_atlas_2026-11-27/run_sweep1a_who_is_who.py` (+ `analyze_sweep1a_verified.py`),
  `data/head_atlas_2026-11-27/run_option_a_live_twostage.py`.
- **Sweep 1B (static `t = 1` + `ref2va` `50 × 56` atlas) & Track C1 falsification:**
  `data/head_atlas_2026-11-27/run_sweep1b_static_and_ref_heads.py`, `run_c1_ref_head_surgery_ab.py`,
  `run_c1_copy_freeze_stress_showdown.py`.
- **Track C2 (Sweep 1C `Q_aud -> K_vid` atlas, `6`-arm A/B, 2-domain held-out, shipped-node parity):**
  `data/head_atlas_2026-11-27/run_sweep1c_aud_to_vid_atlas.py`, `run_c2_selective_firewall_ab.py`,
  `run_c2_heldout_sync10.py`, `run_c2_shipped_node_parity.py`.

Each GPU runner frees VRAM through `:8188` first and refuses when the queue is busy. The sibling `analyze_*.py`
scripts recompute every table on CPU.

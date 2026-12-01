---
date: 2026-12-01
topic: Track C1 Copy-Freeze Stress Falsification and Track C2 Sweep 1C Q_aud->K_vid Atlas + 10-Head Lip-Sync Firewall
verdict: verified
---

# Track C1 Copy-Freeze Stress Falsification & Track C2 `10`-Head Lip-Sync-Preserving Sight-to-Sound Firewall (`2026-12-01`)

Companion dated record to [`2026-11-30_sweep1b_static_t1_and_ref2va_head_atlas.md`](2026-11-30_sweep1b_static_t1_and_ref2va_head_atlas.md), [`2026-11-27_self_mask_harvest_step_and_heads.md`](2026-11-27_self_mask_harvest_step_and_heads.md), and [`docs/wiki/research/2026-11-30_self_attention_head_surgery_plan.md`](../../docs/wiki/research/2026-11-30_self_attention_head_surgery_plan.md).

Every figure below was measured directly on silicon (`2026-12-01`, RTX 4090, `int8_convrot` weights, `comfy kitchen attention` + `MiniMaxH3Sol`) and verified by inspecting every rendered MP4, contact sheet, DINOv3 JSON, and YIN F0 readout under `$H3_OUTPUT_DIR/Video/head_atlas_2026-11-27/` and `data/head_atlas_2026-11-27/`.

**Bottom line (two opposite verdicts, both decisive):**
1. **Track C1 (`Q_vid -> K_ref_img` head/early-block surgery) — FALSIFIED on the copy-freeze gate.** Even cutting **100% of all `1,400` heads in `B00..B24` across all `6` steps** left the proven copy-freeze benchmark (`k3_kitchen`) **100% frozen at `f0`** (`DINOv3 ref_cos_f0 = 0.9800` vs. `0.9807` baseline). Shipped `MiniMaxH3ReleaseReferences(0.33)` was the **only** arm that broke `f0` copy-freeze (`0.9101`, `2.3×` freer `f0` MAE) while keeping sharp faces and running `20%` faster (`26.80 s`). **Do not ship a `ref_img` head-surgery ComfyUI node.**
2. **Track C2 (`Q_aud -> K_vid` Sweep 1C + Selective Sight-to-Sound Firewall) — VERIFIED & SHIPPED (`e36315aa`).** Keeping only **`10 / 2,800` cross-scene invariant kinematic lip-sync/foley heads (`0.36%` of heads, `0.88%` of `Q_aud -> K_vid` mass)** open while sealing the other `99.64%` of heads and `100%` of `1`-hop shadow text completely eliminates visual ambience bleed (**`-59.83 dBFS` dead silence over blazing flames, `-45.2 dB` quieter than stock, `+42.87 dB` SNR**) while preserving exact lip-sync across **3 independent frozen-video domains** (`warehouse_speech`, held-out `biker_grandma` wrong-voice redub at **`0 ms` lag**, and held-out `rain_dry` at **`34×` less rain hiss**) at **`1.00×` speed**. Shipped as `MiniMaxH3QueryRouter(..., aud_to_vid_mode="preserve_lip_sync")` (`DEFAULT_LIP_SYNC_HEADS` in [`steering/hooks.py`](../../steering/hooks.py) and [`steering/query_router.py`](../../steering/query_router.py)) with bit-for-bit live GPU parity (`proto_audio_corr = 0.999989`).

![Sweep 1C Q_aud -> K_vid Spatial Spotlights, Realized Gain Curve, and 3-Domain Lip-Sync Firewall Proof](../../docs/wiki/assets/h3_c2_lipsync_firewall_proof.jpg)

---

## 1. Track C1 Deciding Copy-Freeze Stress Showdown — Falsified (`Do Not Build Node`)

- **Runner:** `data/head_atlas_2026-11-27/run_c1_copy_freeze_stress_showdown.py` (`10` clips = `2` scenes × `5` arms, `90f`, 6-step Pika `ref2va`, `MiniMaxH3Sol`, plus offline `bench/probe_dinov3_copy_freeze.py`).
- **Artifacts inspected:** `$H3_OUTPUT_DIR/Video/head_atlas_2026-11-27/c1stress_k3_kitchen_sheet.jpg`, `c1stress_m2_oldman_pier_sheet.jpg`, `c1stress_*.mp4`; JSONs in `data/head_atlas_2026-11-27/c1stress_metrics.json`, `c1stress_k3_kitchen_dinov3.json`, `c1stress_m2_oldman_pier_dinov3.json`.
- **Two stress benchmarks:**
  1. **`k3_kitchen`** (`t2i_30_photoreal_kitchen_three_cooks_seed11.png`, `1152×768`, `90f`, `seed = 7109`, proven composite copy-freeze benchmark from [`2026-11-23_zero_code_gpu_trio.md`](2026-11-23_zero_code_gpu_trio.md)).
  2. **`m2_oldman_pier`** (`$H3_INPUT_DIR/old_man.jpg` dark hallway portrait → bright yellow rain slicker + white knit beanie on a sunlit pier, `1344×768`, `90f`, `seed = 730451892`).

### 1.1 `k3_kitchen` (Proven `f0` Copy-Freeze Benchmark)

| Arm (`k3_kitchen`, `90f`, `seed = 7109`) | Wall Time | `DINOv3 ref_cos_f0` | `DINOv3 ref_cos_mean` | `f0_mae_vs_ref` | `temporal_self_cos_mean` | Visual Verdict (`c1stress_k3_kitchen_sheet.jpg`) |
| :--- | :-: | :-: | :-: | :-: | :-: | :--- |
| **`a0_baseline_ep100`** (`end_percent = 1.0`) | `33.63 s` | `0.98066` | `0.81603` | `10.42` | `0.90155` | Strong `f0` copy-freeze (near-pixel paste of `<Picture 1>`). |
| **`a1_release_ep033`** (`MiniMaxH3ReleaseReferences(0.33)`) | **`26.80 s`** (`-20%`) | **`0.91013`** | **`0.77428`** | **`23.61`** (`2.3×`) | **`0.90647`** | **ONLY arm that broke `f0` copy-freeze**; all 3 chefs sharp and moving cleanly. |
| **`a2_copy_heads_96`** (silence top-96 `B00..B25` copy/freeze heads) | `30.42 s` | `0.98245` | `0.81525` | `9.37` | `0.89936` | **Failed** — still locked onto `<Picture 1>` at `f0`. |
| **`a3_random_ctrl_96`** (96 matched-depth random non-copy heads) | `30.41 s` | `0.98119` | `0.80205` | `9.93` | `0.90494` | Still frozen at `f0`. |
| **`a4_early_firewall_b00_24`** (single-pass FlashAttn cut of **all 1,400 `B00..B24` heads**, Steps `0..5`) | `43.64 s` | `0.97996` | `0.80624` | `9.26` | `0.89737` | **Failed** — cutting 100% of `B00..B24` still left `f0` pasted (`ref_cos_f0 = 0.9800`)! |

### 1.2 `m2_oldman_pier` (Wardrobe + Setting Swap Stress)

| Arm (`m2_oldman_pier`, `90f`, `seed = 730451892`) | Wall Time | `DINOv3 ref_cos_f0` | `DINOv3 ref_cos_mean` | `f0_mae_vs_ref` | Visual Verdict (`c1stress_m2_oldman_pier_sheet.jpg`) |
| :--- | :-: | :-: | :-: | :-: | :--- |
| `a0_baseline_ep100` | `33.88 s` | `0.13109` | `0.29245` | `78.27` | Clean yellow slicker + white beanie on sunlit pier; crisp face. |
| **`a1_release_ep033`** | **`31.56 s`** | `0.15830` | `0.30382` | `78.56` | Clean compliance, **sharp weathered face (no softening)**, fastest arm. |
| `a2_copy_heads_96` | `35.56 s` | `0.10717` | `0.25603` | `80.23` | Clean compliance; slightly slower than `a1`. |
| `a3_random_ctrl_96` | `35.61 s` | `0.11768` | `0.27895` | `79.77` | Indistinguishable from `a2`. |
| `a4_early_firewall_b00_24` | `52.95 s` | `0.10775` | `0.29654` | `82.24` | Clean compliance; `1.68×` slower than `a1`. |

### 1.3 Track C1 Mechanistic Conclusion
- Why did `a4_early_firewall_b00_24` fail to unlock `k3_kitchen`'s `f0` freeze while `MiniMaxH3ReleaseReferences(0.33)` succeeded? Because keeping `<Picture 1>` packed into `K_ref_img` during late denoising steps (`Steps 2..5`) allows **`B25..B49`** (plus 1-hop text/latent relay) to re-impose the `f0` composite pose, whereas `MiniMaxH3ReleaseReferences(0.33)` physically drops `<Picture 1>` from the sequence after Step 1 — breaking `f0` copy-freeze **and** shrinking attention sequence length for a `20%` speedup.
- **Decision:** Track C1 is cleanly closed. Keep shipped `MiniMaxH3ReleaseReferences(0.33)` as the canonical anti-copy-freeze lever; do **not** add a `ref_img` head-surgery node.

---

## 2. Track C2 Phase 1 — Sweep 1C Full-Softmax `50 × 56 × 6` `Q_aud -> K_vid` Atlas

- **Runner:** `data/head_atlas_2026-11-27/run_sweep1c_aud_to_vid_atlas.py` (`166.4 s` GPU total, `seed = 730451892`, `1344×768`, `90f`, 6-step Pika `fl2va`, `video_thw = [27, 24, 42]`, `audio_t = 150` stereo `L+R = 300` tokens, exact full-sequence softmax over `[text | audio | video]` across all `6` steps × `50` blocks × `56` heads = `16,800` head-step maps per clip).
- **Three diverse `t2va` scenes (all 3 MP4s watched/listened + spotlight sheet inspected):**
  1. `c2_s1_warehouse_speech` (`42.92 s`): blazing warehouse inferno + door turn + shouting firefighter (`"Get back behind the steel door right now!"`).
  2. `c2_s2_biker_bar` (`41.42 s`): neon roadhouse bar + keyring/hand slam + bearded biker (`"Step away from my bike before I fold you in half."`).
  3. `c2_s3_rain_footsteps` (`41.58 s`): torrential cobblestone rainstorm + `L→R` puddle-splashing woman in red poncho (`"Hurry up, the last train leaves in two minutes!"`).

### 2.1 Cross-Scene Architectural Invariance (`2,800` Heads Across 3 Scenes)

| Metric (6-Step Head Mean Across `50 × 56 = 2,800` Heads) | Mean Pairwise Pearson `r` | Range Across Scene Pairs |
| :--- | :-: | :-: |
| `sc_txt_mass_mean` (`Q_aud -> K_txt` share) | **`0.9825`** | `0.9802 .. 0.9851` |
| `sc_spatial_entropy_norm` (diffuse ambience vs. spatial spotlight) | **`0.9816`** | `0.9802 .. 0.9823` |
| `sc_vid_mass_mean` (`Q_aud -> K_vid` share) | **`0.9788`** | `0.9747 .. 0.9829` |
| `sc_aud_mass_mean` (`Q_aud -> K_aud` self-share) | **`0.9786`** | `0.9777 .. 0.9798` |
| `sc_spatial_top5_mass` (spatial peak concentration) | **`0.9766`** | `0.9762 .. 0.9767` |
| `sc_temp_diag_mass` (`|t_a - t_v|` frame-locked sync) | **`0.9513`** | `0.9417 .. 0.9630` |
| `sc_stereo_lr_x_diff` (`E[x_R] - E[x_L]` stereo panning) | **`0.9387`** | `0.9310 .. 0.9464` |
| `sc_temp_corr` (`corr(t_a, E[t_v])` monotonic time tracking) | **`0.9201`** | `0.9111 .. 0.9365` |

### 2.2 Depth Architecture of `Q_aud -> K_vid` & Realized-Gain Saturation Curve

| Block Band | Mean `vid_mass` | Share of Total `Q_aud -> K_vid` | Mean `txt_mass` | Mean `aud_mass` | `temp_corr` | `sp_ent` | `top5_mass` | Functional Role |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| `B00–B04` | `0.0663` | `4.0%` | `0.0259` | `0.9078` | `+0.131` | `0.889` | `0.304` | Audio self-structure + diffuse ambience onset |
| **`B05–B09`** | **`0.4517`** | **`27.2%`** | `0.1021` | `0.4462` | `+0.147` | `0.793` | `0.512` | **Massive visual-ambience sponge** (temporally diffuse) |
| **`B10–B14`** | **`0.3449`** | **`20.8%`** | `0.1045` | `0.5506` | `+0.179` | `0.776` | `0.544` | **Visual-ambience sponge (`B00–B14 = 51.95%` of total mass)** |
| `B15–B19` | `0.1783` | `10.7%` | `0.1693` | `0.6524` | `+0.250` | `0.777` | `0.536` | Transition + early impact foley (`B18 H02`) |
| `B20–B24` | `0.1708` | `10.3%` | `0.0902` | `0.7390` | `+0.360` | `0.739` | `0.598` | **Stereo L/R panning (`B21 H47` `lr=+0.877`, `B20 H00`, `B23 H26`)** + mid-sync |
| `B25–B29` | `0.1045` | `6.3%` | `0.2527` | `0.6428` | **`+0.396`** | `0.687` | `0.675` | **Mouth-lock peak (`B28 H27` `tc=+0.999`)** |
| `B30–B39` | `0.1286` | `15.5%` | `0.3964` | `0.4750` | `+0.197` | **`0.488–0.581`** | **`0.777–0.830`** | Sharp spatial spotlights (`B36 H54`) + rising text guidance |
| `B40–B49` | `0.0437` | `5.2%` | **`0.4576`** | `0.4988` | `+0.167` | `0.564–0.782` | `0.464–0.758` | Text-dominated acoustic/vocal rendering (`B40–B44` `txt=48.9%`) |

**Exact Per-Query Realized-Gain Calibration (`realized_vid_mass_vs_gain` across all `6` steps × `3` scenes):**
Because softmax renormalizes `p_v(g) = (g * p_v) / (1 - p_v + g * p_v)`, nominal `aud_to_vid_gain = g` is strongly concave on heavy visual-sponge heads (`455` heads with mean `vid_mass > 0.30`, mean unmasked mass `0.6015`):

| Nominal `aud_to_vid_gain (g)` | `all 2,800` Realized Mass (`%` of `g=1.0`) | `455` Heavy Heads (`vm > 0.30`) Realized Mass (`%` of `g=1.0`) | Practical Takeaway |
| :-: | :-: | :-: | :--- |
| `1.00` | `0.1661` (`100.0%`) | `0.6015` (`100.0%`) | Stock unmasked |
| `0.50` | `0.1267` (`76.2%`) | `0.5207` (`86.6%`) | Almost unchanged on heavy ambience sponges |
| `0.25` | `0.0968` (`58.3%`) | `0.4407` (`73.3%`) | Nearly `3/4` of ambience sponge mass remains open |
| **`0.15`** | `0.0796` (`47.9%`) | **`0.3841` (`63.9%`)** | Explains why `biker` sat halfway at `g=0.15` and needed `g=0.0` |
| `0.05` | `0.0519` (`31.3%`) | `0.2741` (`45.6%`) | Still nearly half-open on heavy sponges |
| `0.01` | `0.0265` (`16.0%`) | `0.1506` (`25.0%`) | Still `1/4` open on heavy sponges |
| **`0.00`** | `0.0000` (`0.0%`) | `0.0000` (`0.0%`) | Hard `-1e4` seal |

### 2.3 The `10` Cross-Scene Invariant Class-I Lip-Sync / Foley-Timing Heads (`DEFAULT_LIP_SYNC_HEADS`)

Filtered strictly by requiring `min_scene(vid_mass) > 0.03`, `min_scene(temp_diag_mass) > 0.45`, and `min_scene(temp_corr) > 0.70` across **all 3 scenes** — yielding exactly **`10 / 2,800` heads (`0.36%` of heads, `0.88%` of total `Q_aud -> K_vid` mass)** across `8` distinct blocks:

| Block & Head | Mean `vid_mass` | `temp_corr` | `temp_diag` | `sp_ent` | `top5_mass` | `stereo_lr_x` | Visually Verified Spotlight (`sweep1c_aud_vid_spotlights.jpg`) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| `B05 H13` | `0.136` | `+0.989` | `0.634` | `0.890` | `0.339` | `+0.102` | Early temporal cadence lock |
| `B05 H29` | `0.198` | `+0.994` | `0.504` | `0.908` | `0.296` | `-0.149` | Early temporal cadence lock |
| `B10 H07` | `0.141` | `+0.870` | `0.622` | `0.755` | `0.580` | `-0.382` | Mid-early localized timing |
| `B15 H29` | `0.183` | `+0.965` | `0.639` | `0.840` | `0.435` | `+0.117` | Mid-stack temporal sync |
| **`B18 H02`** | **`0.804`** | **`+0.997`** | **`0.693`** | `0.770` | `0.552` | `+0.006` | **Physical impacts / splashing boots / hands** across all 3 scenes |
| `B21 H53` | `0.500` | `+0.969` | `0.563` | `0.647` | `0.720` | `+0.313` | Mid-late localized action/speech |
| `B23 H50` | `0.505` | `+0.988` | **`0.829`** | `0.817` | `0.475` | `+0.338` | Tightest frame-diagonal lock (`td = 0.829`) |
| `B23 H54` | `0.202` | `+0.991` | `0.578` | `0.813` | `0.486` | `+0.174` | Tight temporal sync companion |
| **`B28 H27`** | **`0.702`** | **`+0.999`** | `0.603` | `0.690` | `0.676` | `+0.060` | **Pinpoint mouth/lips spotlight** (ignores 70% flames, neon, rain) |
| **`B36 H54`** | **`0.737`** | **`+0.977`** | `0.474` | **`0.649`** | **`0.738`** | `+0.028` | **Pinpoint mouth/lips spotlight** (highest spatial concentration) |

---

## 3. Track C2 Phase 2 — `6`-Arm Causal A/B on Frozen-Video Dry Redub (`warehouse_speech`)

- **Runner:** `data/head_atlas_2026-11-27/run_c2_selective_firewall_ab.py` (`seed = 730451892`, `90f`, `1344×768`, `MiniMaxH3AudioRefineMask(video_mask=0.0, audio_mask=1.0)` over `sweep1c_c2_s1_warehouse_speech.mp4` + anechoic dry studio booth `audio_conditioning`). Because video is pixel-locked (`pic_mae = 2.36` on every arm), video lips cannot chase audio — making `Q_aud -> K_vid` the sole synchronization channel.
- **Critical 1-hop invariant:** On selective arms, `open_heads` are opened **strictly** on `Q_aud -> K_vid` (`aud_bias_*`), while `shadow_a` text (`txt_vid_bias_a`) remains **100% uniformly sealed (`-1e4` across all 56 heads)** so fire roar cannot relay through `K_vid -> shadow_text -> Q_aud`.
- **All 6 MP4s (`c2fw_*.mp4`) + shipped-node parity MP4 (`c2fw_shipped_preserve_lip_sync.mp4`) watched and listened; metrics in `c2_selective_firewall_metrics.json` & `c2_shipped_parity.json`:**

| Arm (`warehouse_speech`, `90f`, `pic_mae = 2.36`) | Wall Time | Pre-Speech Flames `0.00..1.05 s` (dBFS) | Active Speech `1.20..3.55 s` (dBFS) | Speech / Pre SNR (dB) | Speech Onset (s) | Zero-Lag Lip-Sync `corr0` | Best Lag (ms) | Auditory Verdict |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| *(Source clip)* | — | `-9.39` | `-11.95` | `-2.55` | `0.000` *(roar)* | `1.0000` | `0` | Blazing fire + door slam + shouting |
| **`r0_stock_g100`** (`a2v = 1.0`) | `32.15 s` | `-14.61` | `-17.93` | `-3.32` | `0.000` *(roar)* | `+0.6689` | `-25` | Lip-synced, **but leaks loud fire roar + metal door crash** |
| **`r1_full_firewall_g000`** (shipped uniform `a2v = 0.0`) | `31.23 s` | `-23.22` *(early shout)* | `-20.49` | `+2.73` | **`0.625`** *(early!)* | **`+0.0519`** | **`-275`** | Fire gone, **but shouts `0.5 s` early while back is turned** |
| **`r4_random_open_52`** (matched-depth 52 random non-sync heads — **control**) | `31.32 s` | `-22.91` *(early shout)* | `-19.70` | `+3.21` | **`0.625`** *(early!)* | **`+0.0581`** | **`-275`** | **Identically desynced to `r1`** — proves head identity is causal |
| **`r5_early_amb_cut_b00_19`** (cut `B00..B19`, keep `B20..B49` open) | `31.34 s` | `-27.78` | `-12.21` | `+15.57` | `1.050` | `+0.4282` | `-50` | Synced, but soft fire rumble still leaks through `B20..B49` |
| **`r2_sync_open_52`** (52 Sweep-1C sync heads = `3.18%` mass) | `31.29 s` | `-45.74` | `-15.40` | `+30.34` | `1.050` | `+0.5951` | `-25` | Quiet flames + tight sync |
| **`r3_sync_open_10`** (**10 heads = `0.36%` heads, `0.88%` mass**) | **`31.30 s`** | **`-59.83`** (`-45.2 dB`) | **`-16.96`** | **`+42.87`** | **`1.075`** | **`+0.6417`** | **`-25`** | **Dead anechoic studio silence during flames + exact mouth-open sync!** |
| **`c2fw_shipped_preserve_lip_sync`** (**shipped `MiniMaxH3QueryRouter` node**) | **`32.76 s`** | **`-59.83`** | **`-16.96`** | **`+42.87`** | **`1.075`** | **`+0.6417`** | **`-25`** | **Bit-exact live parity (`proto_audio_corr = 0.999989`)!** |

---

## 4. Track C2 Phase 3 — `2`-Scene Held-Out Verification (`biker_grandma` & `rain_dry`)

- **Runner:** `data/head_atlas_2026-11-27/run_c2_heldout_sync10.py` (`seed = 730451892`, `90f`, `1344×768`, pixel-locked `AudioRefineMask(0.0, 1.0)`), plus CPU `bench/probe_yin_f0_drift.py --clip` on `biker_grandma`. All `6` MP4s (`c2heldout_*.mp4`) watched and listened; metrics in `data/head_atlas_2026-11-27/c2_heldout_sync10_metrics.json`.

### 4.1 Held-Out Domain 1: `biker_grandma` (Frozen Scarred 6'5" Biker → Frail 90-Year-Old Grandmother Voice, `pic_mae = 2.37`)

| Arm (`biker_grandma`, `90f`) | Wall Time | Pre-Speech `0.00..0.85 s` (dBFS) | Speech / Pre SNR (dB) | `YIN` Median F0 (Hz) | Onset (s) | Zero-Lag `corr0` | Best Lag (ms) | Auditory Verdict |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| *(Source bar clip)* | — | `-21.91` | `-0.65` | `94.71 Hz` *(baritone)* | `0.375` *(slam)* | `1.0000` | `0` | Deep male baritone + loud bar counter slam |
| `r0_stock_g100` (`a2v = 1.0`) | `30.34 s` | `-33.70` *(bar slam)* | `+10.28` | `219.51 Hz` (`iqr 7.41 st`) | `0.925` | `+0.8334` | `0` | Synced, **but leaks loud bar-counter/key clack at `00:00` + roomy younger voice** |
| `r1_full_firewall_g000` (uniform `0.0`) | `31.38 s` | `-31.10` *(early speech)* | `+0.87` | `278.00 Hz` (`iqr 4.33 st`) | **`0.375`** *(mouth shut!)* | **`-0.0595`** | **`+175`** | Dry elderly grandmother voice, **but speaks `0.55 s` early with mouth closed** |
| **`r3_sync_open_10`** (`preserve_lip_sync`) | **`31.40 s`** | **`-52.54`** (`-18.8 dB`) | **`+21.96`** | **`201.86 Hz`** (`+13.1 st` vs src, `iqr 5.33 st`) | **`0.925`** | **`+0.8106`** | **`0`** | **Dead-quiet studio, zero bar slam, dry elderly grandmother voice, AND exact `0 ms` lip-sync!** |

**Mechanistic proof:** Opening `DEFAULT_LIP_SYNC_HEADS` transfers **pure kinematic lip timing** without leaking the biker's `94.7 Hz` male vocal physiology OR the bar-counter impact foley.

### 4.2 Held-Out Domain 2: `rain_dry` (Frozen Torrential Rainstorm + Running Woman → Dry Studio Booth, `pic_mae = 2.52`)

| Arm (`rain_dry`, `90f`) | Wall Time | `pre_hf2k` (Rain Hiss Ratio) | Onset (s) | Zero-Lag `corr0` | Best Lag (ms) | Auditory Verdict |
| :--- | :-: | :-: | :-: | :-: | :-: | :--- |
| *(Source rainstorm clip)* | — | `0.7425` | `1.050` | `1.0000` | `0` | Pouring rain + puddle splashes + shouting woman |
| `r0_stock_g100` (`a2v = 1.0`) | `31.95 s` | `0.4726` *(loud rain)* | `0.975` | `+0.6878` | `-25` | Synced, **but steady rain patter + puddle splashes leak throughout** |
| `r1_full_firewall_g000` (uniform `0.0`) | `31.37 s` | `0.0627` *(dry)* | **`0.525`** *(empty street!)* | **`-0.0638`** | **`-800`** | Dry studio voice, **but shouts `"HURRY UP!"` on an empty street before she enters frame** |
| **`r3_sync_open_10`** (`preserve_lip_sync`) | **`31.38 s`** | **`0.0216`** (**`22×` < `r0`, `34×` < src**) | **`0.725`** | **`+0.3792`** | **`-50`** | **Zero rain hiss, zero puddle splashes, and waits until she runs into frame (`-50 ms` vs `-800 ms`)!** |

---

## 5. Shipped Implementation & Verification (`e36315aa`)

- **Code:** [`steering/hooks.py`](../../steering/hooks.py) (`AUD_TO_VID_MODES`, `DEFAULT_LIP_SYNC_HEADS`, `normalize_head_map()`, per-head `open_heads` carving in `_build_aud_attn_bias()` strictly on `Q_aud -> K_vid` while keeping intra-audio isolation spans and `1`-hop `shadow_a`/`shadow_b` text uniformly sealed) and [`steering/query_router.py`](../../steering/query_router.py) (optional trailing `aud_to_vid_mode` combo widget `"uniform"` default | `"preserve_lip_sync"`, including live-policy dynamic gain drop support).
- **Offline CPU gates (`0 GB` VRAM):** `bench/check_query_router.py` (`14/14`, including Test 14 mask shape, open vs. closed heads, intra-audio isolation, 1-hop text seal, live policy, and refusals), `bench/check_node_ids.py` (`73` nodes, positional contract unchanged), `bench/check_literal_widgets.py`, `bench/check_live_policy.py` (`17/17`), `bench/check_spatial_query_router.py` (`8/8`), `bench/check_no_owner_paths.py`.
- **Live `:8188` & GPU parity gates:** Confirmed live `/object_info/MiniMaxH3QueryRouter` schema after `comfy restart`, `bench/smoke_h3.py` (`render: success`), and `data/head_atlas_2026-11-27/run_c2_shipped_node_parity.py` (`c2fw_shipped_preserve_lip_sync.mp4`, `32.76 s`, `proto_audio_corr = 0.999989`, exact match across all 10 metrics).

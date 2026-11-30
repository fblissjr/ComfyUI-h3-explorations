---
date: 2026-11-30
topic: Sweep 1B — Static MiniMax-H3-Image t=1 Transfer, Ref2VA 50x56 Head Atlas, and C1 Causal Surgery A/B
verdict: verified
---

# Sweep 1B: Static `MiniMax-H3-Image` (`t = 1`) Transfer, `ref2va` `50 × 56` Head Atlas, and C1 Causal Surgery A/B (`2026-11-30`)

Companion dated record to [`2026-11-27_self_mask_harvest_step_and_heads.md`](2026-11-27_self_mask_harvest_step_and_heads.md) (Sections 1–19) and [`docs/wiki/research/2026-11-30_self_attention_head_surgery_plan.md`](../../docs/wiki/research/2026-11-30_self_attention_head_surgery_plan.md).

Every number below was measured directly on silicon (`2026-11-30`, RTX 4090, `int8_convrot` weights, `comfy kitchen attention` + `MiniMaxH3Sol`) and visually inspected from decoded PNGs, MP4s, and zoomed crop sheets under `$H3_OUTPUT_DIR/Video/head_atlas_2026-11-27/`. Raw arrays and JSONs live locally under `data/head_atlas_2026-11-27/`.

---

## 1. Part A — Static `MiniMax-H3-Image` (`t = 1`, `4736×3520 -> 2368×1760`) Step-0 `B35..49 × 56` Probe

- **Runner:** `data/head_atlas_2026-11-27/run_sweep1b_static_and_ref_heads.py` (`23.62 s` sampling, `seed = 42`, `euler`, `ManualSigmas`, `MiniMaxH3ImageSize(megapixels=4.0, shape="4:3", generate_megapixels=16.0)`, exact prompt from [`workflows/image/h3_image_t2i_self_mask_router_api.json`](../../workflows/image/h3_image_t2i_self_mask_router_api.json), layout `[1, 110, 148]`).
- **Artifacts inspected:** `$H3_OUTPUT_DIR/Video/head_atlas_2026-11-27/sweep1b_h3_image_feast.png` and `$H3_OUTPUT_DIR/Video/head_atlas_2026-11-27/sweep1b_static_h3_image_heads_sheet.jpg`; metrics in `data/head_atlas_2026-11-27/sweep1b_static_h3_image_analysis.json`.
- **Regions verified directly on `sweep1b_h3_image_feast.png`:** `bread` `(0.31, 0.00, 0.79, 0.56)`, `vegetables` `(0.00, 0.25, 0.39, 0.81)`, `cheese` `(0.64, 0.35, 0.99, 0.90)`, `grapes` `(0.00, 0.00, 0.30, 0.25)`.

| Head Group (Step 0, `MiniMax-H3-Image`) | `bread` | `vegetables` | `cheese` | `grapes` | **Mean 4-Noun AUC** | `bread - cheese` | `bread - veg` | `veg - cheese` | `grapes - veg` | **Mean 4-Pair AUC** |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **`shipped_b35_b40`** (default all-56 mean) | `0.8581` | `0.8120` | `0.8507` | `0.8820` | `0.8507` | `0.9811` | `0.9828` | `0.9981` | `0.8842` | `0.9615` |
| **`B45 H43` (`movers_b45_h43`)** | `0.5791` | `0.5190` | `0.6296` | `0.5846` | **`0.5781`** (`#701/840`) | `0.9463` | `0.8663` | `0.9017` | `0.6626` | `0.8442` (`#604/840`) |
| **`B46 H13`** (single top video contrast head) | `0.8427` | `0.8371` | `0.7719` | `0.7861` | `0.8095` | `0.9702` | `0.9952` | `0.9966` | `0.9626` | `0.9811` |
| **`DEFAULT_CONTRAST_HEADS`** (`B46 H13, B48 H3, B48 H29, B47 H17`) | **`0.9040`** | **`0.8939`** | **`0.8609`** | **`0.9059`** | **`0.8912`** | **`0.9871`** | **`0.9972`** | **`0.9994`** | **`0.9777`** | **`0.9903`** |
| **Top `t = 1` individual heads** (`B49 H7` single / `B49 H18` pair) | `0.961` | `0.966` | `0.952` | `0.971` | `0.9626` (`#1/840`) | `1.000` | `1.000` | `1.000` | `0.998` | `0.9994` (`#1/840`) |

### Findings (Part A)
1. **`B45 H43` (`movers_b45_h43`) is strictly video-only (multi-frame motion detector):** On static `t = 1` stills it collapses to `0.5781` single-noun AUC (`#701/840`, visually blank on the bread basket in `sweep1b_static_h3_image_heads_sheet.jpg`). Even all-56 `B45` drops to `0.6714` on `t = 1` (while `B48` all-56 reaches `0.9408` single / `0.9997` pairwise). Keeping `MiniMaxH3SelfMaskRouter.head_preset = "shipped_b35_b40"` as the default is confirmed right for stills.
2. **`DEFAULT_CONTRAST_HEADS` transfers cleanly across checkpoints onto `MiniMax-H3-Image`:** Without retuning a single head index, the video-selected 4-head set (`B46 H13, B48 H3, B48 H29, B47 H17`) beats `shipped_b35_b40` on all 4 nouns (`0.8912` vs `0.8507`) and all 4 pairwise contrasts (`0.9903` vs `0.9615`), producing a sharp, speckle-free bread silhouette on `bread - cheese` (`0.9871`).

---

## 2. Part B — Track C1 Phase 1: `90f` `ref2va` `50 × 56` Full-Softmax Head Atlas (`Q_vid -> K_ref_img` & `Q_vid -> K_txt`)

- **Runner:** `data/head_atlas_2026-11-27/run_sweep1b_static_and_ref_heads.py` (`minimax_h3_ref2va_pruned_int8_convrot.safetensors` + `h3/pika_h3_flex_ref2va_svd995_bf16.safetensors`, `shift=12/3`, `1344×768`, `90f` = `27` video latent steps, `seed = 730451892`, `MiniMaxH3AppendRefImage(max, dit_short_edge=768, allow_upscale=False, qwen_view=separate@512)`).
- **Two opposite-aspect, opposite-direction held-out portrait references:**
  1. **`r1_old_man_courtyard`** (`$H3_INPUT_DIR/old_man.jpg`, `3200×1344` `21:9` dark wooden hallway frontal close-up, `24×57 = 1,368` ref patches): `<Subject 1>` walks **left → right** across a bright sunlit Mediterranean limestone courtyard.
  2. **`r2_woman_blonde_gallery`** (`$H3_INPUT_DIR/woman_blonde.jpg`, `1792×2400` `3:4` vertical portrait against foliage bokeh, `32×24 = 768` ref patches): `<Subject 1>` walks **right → left** across a sunlit modern art museum gallery.
- **Exact full-sequence softmax measurement:** On Steps `0, 1, 2` across all `50 × 56 = 2,800` heads, computed exact full-sequence `logsumexp` over `[text, ref_img, audio, video]` on a regular `9 × 12 × 21 = 2,268` video-query grid, giving exact full-softmax `ref_mass(t, y, x)` maps alongside conditional spatial diagonal-copy mass (`dist <= 0.18`), `(x_v, y_v) <-> (E[x_r], E[y_r])` coordinate correlation, center-vs-border ref focus, entropy, and `t0 / t_late` temporal ratio.

### 2.1 Bonus `ref2va` Self-Masking Result (`Q_vid -> K_txt`, Step 0)

| Head / Band (`Q_vid -> K_txt[<Subject 1>]`, Step 0) | `r1` (`L→R`, `cx[2] -> cx[13] -> cx[24]`, slope) | `r2` (`R→L`, `cx[2] -> cx[13] -> cx[24]`, slope) |
| :--- | :--- | :--- |
| `B35` all-56 mean | `0.44 -> 0.37 -> 0.42` (`-0.0003`/step — flat) | `0.64 -> 0.56 -> 0.54` (`-0.0027`/step — weak) |
| `B40` all-56 mean | `0.33 -> 0.29 -> 0.42` (`+0.0036`/step — weak) | `0.53 -> 0.59 -> 0.52` (`-0.0047`/step — weak) |
| **`B45 H43`** (`movers_b45_h43`) | **`0.10 -> 0.33 -> 0.74` (`+0.0263`/step)** | **`0.97 -> 0.64 -> 0.28` (`-0.0242`/step)** |
| **`B46 H13`** (`DEFAULT_CONTRAST_HEADS[0]`) | **`0.16 -> 0.36 -> 0.73` (`+0.0309`/step)** | **`0.93 -> 0.66 -> 0.31` (`-0.0276`/step)** |
| `B48 H29` / `B48 H3` / `B47 H17` | `+0.0189` / `+0.0176` / `+0.0125` | `-0.0207` / `-0.0187` / `-0.0107` |

Packing `<Picture 1>` does **not** break `B45 H43` or `DEFAULT_CONTRAST_HEADS`; on `ref2va` moving-subject shots they decisively outperform `B35+B40` (which flatten when `<Picture 1>` is present).

### 2.2 Cross-Clip `Q_vid -> K_ref_img` Specialization & Sharp Block-25 Architectural Split

Across all `2,800` heads between `r1` (`21:9` wide `L→R`) and `r2` (`3:4` tall `R→L`), head roles are strongly invariant architectural specialists:
- `diag_copy_cond`: **`r = 0.9561`** (`0.961 / 0.947 / 0.945` across Steps `0, 1, 2`)
- `ref_entropy_norm`: **`r = 0.9491`** · `diag_copy_w`: **`r = 0.9100`** · `ref_mass_p95`: **`r = 0.8919`** · `ref_mass_mean`: **`r = 0.8817`** · `coord_corr_x_w`: **`r = 0.8816`** · `coord_corr_y_w`: **`r = 0.8544`**
- Step 1..2 moving-subject vs. background separation (scored against the Step-0 `B45 H43 + B46 H13` trajectory): `bg_ref_mass` **`r = 0.8188`**, `fg_ref_mass` **`r = 0.7590`**, `fg_vs_bg AUC` **`r = 0.7279`**.

| Depth Band (`Steps 1..2`) | Mean `fg_vs_bg` AUC | `fg / bg` Mass Ratio (`fg_sum / bg_sum`) | Subject-Identity Heads (`AUC > 0.75` both) | Coordinate-Copy Heads (`bg > 0.03, cc > 0.65` both) |
| :--- | :-: | :-: | :-: | :-: |
| **`B00–B04`** | `0.491` | `0.98×` (`3.87 / 3.95`) | `0` | `12` |
| **`B05–B09`** | `0.472` | `0.93×` (`6.67 / 7.19`) | `0` | `20` |
| **`B10–B14`** | `0.465` | `0.93×` (`8.13 / 8.71`) | `0` | `20` |
| **`B15–B19`** | `0.455` | `0.86×` (`6.67 / 7.72`) | `0` | `13` |
| **`B20–B24`** | `0.455` | `0.88×` (`6.04 / 6.85`) | `0` | `15` |
| **`B25–B29`** *(transition)* | `0.500` | **`1.14×`** (`4.27 / 3.73`) | **`2`** | `3` |
| **`B30–B34`** *(identity peak)* | **`0.550`** | **`1.37×`** (`2.35 / 1.71`) | **`1`** | **`0`** |
| `B35–B39` / `B40–B44` | `0.466` / `0.449` | `1.04×` / `0.95×` | `0` / `0` | `0` / `0` |
| **`B45–B49`** *(late refinement)* | **`0.552`** | **`1.20×`** (`1.53 / 1.27`) | **`4`** | `1` (`B49 H14`) |

- **Zero overlap (`0/25`):** `B00..B24` holds **`~78%` of all background `ref_img` attention mass**, **`80`** strong coordinate-copy heads (`B25 H35` Step-0 `ref_mass = 0.726/0.553`, `cc = +0.87/+0.74`; `B17 H29`, `B19 H37` `cc = +0.97/+0.94`, `B01 H19` `cc = +0.99/+0.99`, `B07 H38` `diag = 0.80/0.53`), and **`t=0` first-frame copy-freeze heads** (`B07 H09` `t0/tlate = 2974×`, `B13 H16` `1873×`, `B13 H12` `90×–211×`, `B07 H54` `18×`, `B15 H48` `17×–25×`), with **zero** subject-identity heads.
- **Disjoint shift-invariant subject-identity cluster (`B25..B34` + `B45..B49`):** `B30 H43` (`AUC = 0.780 / 0.833`, `fg/bg = 6.3×–15×`, `cc = +0.29/+0.07`, center-face focus `0.63/0.79`), `B30 H42` (`AUC = 0.723 / 0.838`, `fg/bg = 6.8×–22×`, `cen = 0.72/0.86`), `B28 H48` (`AUC = 0.784 / 0.819`, `7.0×–21×`), `B28 H29`, `B26 H18`, `B25 H51` (`fg = 0.153/0.113`, `cc = -0.17/-0.07`), `B29 H13` (`3.4×–15×`).

---

## 3. Part C — Track C1 Phase 2 Initial 5-Arm Causal A/B (`r1_old_man_courtyard`, `90f`)

- **Runner:** `data/head_atlas_2026-11-27/run_c1_ref_head_surgery_ab.py` (`seed = 730451892`, `90f`, `1344×768`, 6-step Pika `ref2va`, `MiniMaxH3Sol`).
- **Actuator prototype (`attach_ref_head_surgery`, ~55 lines, mask-free FlashAttention side-SDPA):** Drops `ref_img` spans from `K/V` for selected `(block, head)` pairs on `Q_vid` only and splices back into `out`, leaving unselected heads on full-speed `Sol` / `comfy-kitchen`.
- **Artifacts visually inspected:** `$H3_OUTPUT_DIR/Video/head_atlas_2026-11-27/c1_ref_surgery_ab_sheet.jpg`, `c1_ref_surgery_head_crops.jpg`, `c1_a2_copy_heads_96.mp4`, `c1_a4_early_firewall_b00_24.mp4`; metrics in `data/head_atlas_2026-11-27/c1_ref_surgery_ab_metrics.json`.

| Arm (`r1_old_man_courtyard`, `90f`, `seed=730451892`) | Sampling Wall Time | `all` MAE vs. `a0` | `bg` MAE vs. `a0` | `fg_region` MAE vs. `a0` | Visual Observation (`c1_ref_surgery_head_crops.jpg` + MP4s) |
| :--- | :-: | :-: | :-: | :-: | :--- |
| **`a0_baseline_ep100`** (plain `ref2va`, `end_percent=1.0`) | `35.82 s` | `0.00` | `0.00` | `0.00` | Already walked cleanly `L→R` across sunlit courtyard (no copy-freeze on this wide walk prompt); crisp elderly East Asian man, white hair, black peaked cap, buttoned dark jacket. |
| **`a1_release_ep033`** (`MiniMaxH3ReleaseReferences(0.33)`) | `31.46 s` | `5.50` | `5.32` | `11.89` | Nearly identical to `a0`; minor softening on distant facial contour. |
| **`a2_copy_heads_96`** (`ep=1.0`, silence top-96 `B00..B25` copy/freeze heads on Steps `0..5`) | **`35.57 s`** (`1.00×`) | **`26.50`** | **`26.24`** | `35.91` | **Zero wall-clock overhead (`1.00×`).** `1.88×` larger background/layout shift than matched-depth `a3_random_ctrl_96` and `4.8×` larger than `a1_release_ep033`; full face, white hair, cap, jacket, smooth stride & crisp footsteps preserved. |
| **`a3_random_ctrl_96`** (`ep=1.0`, silence 96 matched-depth random non-copy heads in `B00..B25`) | `35.56 s` | `14.11` | `14.04` | `16.86` | Significantly smaller layout shift than `a2` despite identical head count and block histogram (`26` blocks). |
| **`a4_early_firewall_b00_24`** (`ep=1.0`, silence **all 1,400** `B00..B24` heads on `Q_vid -> K_ref_img`, Steps `0..5`; keep `B25..B49` live) | `56.60 s` *(unoptimized double-pass)* | `22.36` | `22.47` | `18.34` | **Full subject identity still survives cleanly** (same elderly man, white hair, peaked cap, buttoned dark jacket, smooth gait, zero flicker) even with `100%` of `B00..B24` (`~78%` of `ref_img` mass) firewalled off on all 6 steps. |

### Honest Assessment & Next Deciding Stress Test
- **Proven today:** (1) Mask-free head-selective `ref_img` surgery runs at **`1.00×` wall-clock cost** (`35.57 s` vs `35.82 s`), (2) Sweep-1B's top-96 copy/freeze heads are **`1.88×` more causally active on background/layout** than 96 matched-depth random heads in the same `26` blocks, and (3) **full subject identity survives even when `100%` of `B00..B24` `Q_vid -> K_ref_img` is firewalled off** (confirming `B25..B49` + Qwen3-VL carry identity).
- **Not yet proven (do next before exposing any ComfyUI node):** Because `r1_old_man_courtyard` was a wide walking shot that did **not** copy-freeze at baseline (`a0`), we have not yet proved `a2` / `a4` **beats `MiniMaxH3ReleaseReferences(0.33)` on an actual copy-freeze failure** (e.g., a close-up/medium-shot wardrobe or lighting/pose swap where `a0` freezes `<Picture 1>`'s dark hallway/pose and `a1_release_ep033` softens identity). Run that 5-arm stress showdown next (plus optimize `a4` to skip `Sol` on `B00..B24` video rows instead of running both passes) before promoting to a node.

# Sweep 2: Full-Softmax Temporal Memory Atlas & Causal A/B Verification (`Q_vid(t) → K_vid(t')`, `2026-12-01`)

- **Verdict:**
  - **Part 1 (Observational Atlas): Verified on Silicon (`r = 0.86–0.99` cross-scene invariance)** — discovered four hardwired temporal head families including a **`570×` `17n` Causal-VAE clip-start lattice** (`B03 H29`), strictly-causal `t = 0` anchors (`B13 H33`, `97.3%` past / `43.3%` `t = 0`), anti-causal future horizon heads (`B08 H30`, `B03 H53`), pure optical-flow heads (`B03 H49`), and proved **`B23 H50`** is a `70.0%` (`4.24×`) instantaneous physical-present AV clock hub.
  - **Part 2 (Causal Temporal Head Surgery A/B): Honestly Falsified — Do Not Ship a Temporal Head-Surgery Node.** Just like Track C1 (`Q_vid → K_ref_img`), intra-video temporal memory (`Q_vid(t) → K_vid(t')`) is **massively distributed** across all `2,800` heads plus bidirectional audio/text relays:
    - **Exp A (Kyoto `c5` `0×→16×` rain ramp causal cut):** Cutting `t_k > t_q` on `top 28` (`1.0%` `early_to_late`) nudged `early_d2` only `-5.8%` (`1.416 → 1.334`, still visibly raining at `f04`), while widening to `top 560` (`20.0%` `e2l+fut`) **backfired** (`early_d2` jumped **`+24.4%`** to `1.761`, cutting ramp swing from `+27.1%` down to `+16.1%`) by breaking early-frame bidirectional smoothing while `80%` of heads + audio/text still leaked the late storm backward.
    - **Exp B (`141f` Greenhouse Orbit `+log(3)` `anchor_t0` boost):** Confirmed head-specificity vs. random (`a1` `0.9242` vs. `a2` `rand100` `0.8910`, `-0.0294` degradation), yet added only **`+0.0038`** noise (visually indistinguishable) over H3's already rock-solid native `141f` orbit (`a0 = 0.9204`) at `+7.5%` wall time (`72.56 s` vs. `67.52 s`).
- **Setup:**
  - **Part 1:** Exact full-softmax `(50 × 56 × 27 × 27)` temporal transition matrices via the `O(T)` LSE block-mass identity (`data/head_atlas_2026-11-27/sweep2_temporal_lib.py`, `4/4` `< 1e-12` `float64` tests) across `3` contrasting `90f @ 24 fps`, `1344×768` Pika-6 scenes on RTX 4090 (`seed = 730451892`, steps `{0, 2, 4}`, `3.9 min` GPU; `run_sweep2_temporal_memory_atlas.py`, `sweep2_temporal_atlas.npz`, `sweep2_temporal_atlas_summary.json`).
  - **Part 2:** Matched-seed (`seed = 730451892`, `1344×768`) causal verification across `4 × 90f` Kyoto `c5` arms (`MiniMaxH3ClauseVolume` Sage LSE + exact Flash LSE causal post-splice) and `3 × 141f` Greenhouse Orbit arms (`comfy kitchen` + exact Flash LSE `t_k = 0` `+log(3)` boost), `~6.5 min` total GPU (`run_sweep2_causal_temporal_ab.py`, `sweep2_causal_ab_results.json`, clips under `$H3_OUTPUT_DIR/Video/sweep2_temporal_ab/`).
- **Companion figures:** [`docs/assets/h3_sweep2_temporal_memory_atlas.jpg`](../../docs/assets/h3_sweep2_temporal_memory_atlas.jpg) · [`docs/assets/h3_sweep2_temporal_50x56_grid.jpg`](../../docs/assets/h3_sweep2_temporal_50x56_grid.jpg) · [`docs/assets/h3_sweep2_causal_temporal_ab_proof.jpg`](../../docs/assets/h3_sweep2_causal_temporal_ab_proof.jpg) · Wiki hub: [`docs/self_attention.md`](../../docs/self_attention.md) (§3.7).

![MiniMax H3 Sweep 2 Full-Softmax Temporal Memory Atlas](../../docs/assets/h3_sweep2_temporal_memory_atlas.jpg)

![MiniMax H3 Sweep 2 50x56 Temporal Role Map and 6x3 Cross-Scene Invariance](../../docs/assets/h3_sweep2_temporal_50x56_grid.jpg)

---

## 1. Cross-Scene Invariance & Global Temporal Budget (`2,800` Heads)

Across three structurally unrelated scenes (`s1_kyoto_rain` static rain alley, `s2_greenhouse_orbit` continuous dolly orbit, `s3_marble_shatter` tabletop wine-glass shatter), head temporal roles are strongly hardwired in the pretrained DiT weights:

| Temporal Archetype (`Q_vid(t) → K_vid(t')`) | Global Mean Mass | Peak Block (`Mean`) | Max Single Head (`Score`) | Cross-Scene Pairwise Pearson `r` | Concentration (`Top 28 / 100 / 280 / 560`) |
| :--- | :---: | :---: | :--- | :---: | :---: |
| **`self_t`** (`t' = t`) | `0.1652` | `B03` (`0.2447`) | **`B49 H10`** (`0.9983`) | `0.9528 – 0.9894` | `5.6% / 17.5% / 38.6% / 58.2%` |
| **`local_flow`** (`|t' - t| = 1`) | `0.1184` | `B01` (`0.1855`) | **`B03 H49`** (`0.8200`) | `0.8927 – 0.9760` | `4.7% / 12.2% / 26.3% / 42.3%` |
| **`anchor_t0`** (`t' = 0, t ≥ 5`) | `0.0284` | `B02` (`0.0517`) | **`B13 H33`** (`0.4332`, `15.3×`) | `0.8863 – 0.9709` | `6.1% / 14.7% / 28.3% / 43.9%` |
| **`future_leak`** (`t' > t + 1`) | `0.3409` | `B00` (`0.3911`) | **`B24 H01`** (`0.8742`) | `0.9201 – 0.9653` | `2.1% / 6.5% / 15.9% / 29.3%` |
| **`past_memory`** (`t' < t - 1`) | `0.3496` | `B13` (`0.3929`) | **`B13 H33`** (`0.9733`) | *(see `anchor_t0`)* | — |
| **`early_to_late`** (`t < 9, t' ≥ 18`) | `0.1733` | `B15` (`0.2139`) | **`B03 H53`** (`0.9115`) | `0.8561 – 0.9262` | `3.1% / 8.9% / 20.7% / 36.4%` |
| **`clip_starts`** (`t' ∈ {0, 5..25}, t' ≠ t`) | `0.2274` | `B02` (`0.3480`) | **`B03 H29`** (`0.9566`, **`569.8×`** mid-clip ratio) | — | — |

**Key structural takeaway:** Unlike `ARTIC_9` (`9 / 2,800` heads carrying `10.02×` cross-modal `V→A` concentration), long-range `future_leak` (`34.1%` global mean) and `early_to_late` (`17.3%`) are broadly distributed across hundreds of heads (`top 28 = 3.1%` vs. `top 560 = 36.4%` of `early_to_late` mass) — foreshadowing the Part 2 falsification below.

---

## 2. Four Specialist Temporal Head Families

1. **Hardwired `17n` Causal-VAE Clip-Start Lattice Heads (`B01–B10`):**
   - Measuring per-key mass on mid-clip standalone `1`-frame VAE starts (`t' ∈ {5, 10, 15, 20, 25}` = frames `17, 34, 51, 68, 85`) vs. non-clip-start steps reveals extreme periodic lattice heads: **`B03 H29`** (**`569.8×`**, `95.66%` clip-start mass), **`B01 H16`** (**`360.2×`**, `94.70%`), **`B10 H18`** (`98.6×`, `90.02%`), **`B02 H15`** (`68.0×`, `87.07%`), **`B03 H35`** (`59.4×`, `85.61%`), and **`B01 H02`** (`40.8×`, `88.81%`).
   - This provides the direct mechanistic explanation for why Stage 2's Beat-Drop Smash Cuts (`1× SpatialQueryRouter`) snap cleanly on `17·m` causal VAE boundaries.
2. **Strictly-Causal Past & `t = 0` Identity-Anchor Heads (`future ≈ 0%`):**
   - **`B13 H33`**: **`97.33%` past** (`43.32%` onto `t = 0` alone across all 3 scenes: `s1 = 0.43`, `s2 = 0.47`, `s3 = 0.40`), **`0.58%` future** (`fut - past = -0.9676`, `e2l = 0.0009`).
   - **`B15 H22`** (`94.39%` past / `2.11%` future), **`B13 H25`** (`85.29%` / `2.09%`), **`B08 H12`** (`84.53%` / `3.36%`), and **`B13 H16`** (`82.08%` / `2.13%` — the same `#2` `t = 0` `<Picture 1>` copy-freeze head from Sweep 1B!).
3. **Strictly-Anti-Causal Future-Only & End→Start Horizon Heads:**
   - **`B08 H30`**: **`86.53%` future** vs. `4.59%` past (`+0.8194` asymmetry); **`B24 H01`** (`87.42%` / `13.57%`); **`B19 H42`** (`80.78%` / `8.57%`); **`B04 H03`** (`77.73%` / `7.34%`).
   - **`B03 H53`**: **`91.15%` early→late** across all 3 scenes (`s1 = 0.90`, `s2 = 0.91`, `s3 = 0.92`) with `#1` terminal-frame anchor (`anchor_tend = 0.1676`); **`B04 H36`** (`79.06%` `e2l`, `77.34%` future, `0.03%` `t = 0`); **`B12 H08`** bookend head (`82.50%` `late_to_early`, `24.91%` `t = 0`, `14.51%` `t = end`).
4. **Pure Optical-Flow (`|t' - t| = 1`) vs. Pure Spatial Single-Frame (`t' = t`) Heads:**
   - Adjacent-frame motion: **`B03 H49`** (`82.00%` `|t' - t| = 1`, `2.05%` `self_t`), **`B02 H46`** (`74.12%` flow + `24.10%` `self_t` = `98.2%` strictly within `[t-1, t, t+1]`), `B03 H11` (`71.66%`), `B03 H44` (`71.06%`).
   - Spatial single-frame: **`B49 H10`** (`99.83%` `self_t`), **`B46 H53`** (`99.60%`), **`B00 H01`** (`97.95%`), **`B49 H22`** (`97.46%`).

---

## 3. Temporal Fingerprints of Already-Shipped Circuits

| Circuit | `self_t` (`vs global`) | `local_flow` | `anchor_t0` | `past_memory` | `future_leak` | `early_to_late` | Mechanistic Role |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`B23 H50`** *(sole bidir AV bridge)* | **`0.700` (`4.24×`)** | `0.055` (`0.46×`) | `0.003` (`0.09×`) | `0.075` (`0.21×`) | `0.176` (`0.52×`) | `0.082` (`0.47×`) | **Instantaneous physical-present AV clock** (`70%` `self_t` + `td=0.83/0.86` AV + `99.8%` text-blind) |
| **`MOVER_B45_H43`** *(Step-0 mover)* | **`0.376` (`2.28×`)** | **`0.138` (`1.16×`)** | `0.009` (`0.31×`) | `0.268` (`0.77×`) | `0.186` (`0.55×`) | `0.071` (`0.41×`) | Present-frame + immediate motion foreground detector |
| **`DEFAULT_LIP_SYNC_HEADS` (`10`)** | **`0.322` (`1.95×`)** | **`0.152` (`1.28×`)** | `0.021` (`0.73×`) | `0.274` (`0.78×`) | `0.273` (`0.80×`) | `0.110` (`0.63×`) | Local-present mouth kinematics |
| **`ARTIC_9` (`9`)** | `0.145` (`0.88×`) | `0.102` (`0.87×`) | `0.017` (`0.60×`) | `0.314` (`0.90×`) | `0.321` (`0.94×`) | `0.157` (`0.90×`) | Broad temporal spread matching multi-frame phoneme + lyric trajectories |
| **`DEFAULT_CONTRAST_HEADS` (`4`)** | `0.056` (`0.34×`) | `0.051` (`0.43×`) | `0.028` (`0.98×`) | `0.276` (`0.79×`) | `0.257` (`0.75×`) | `0.160` (`0.92×`) | Clip-wide lexical identity binding |
| **`B26 H37`** *(sole 4-way hub)* | `0.029` (`0.18×`) | `0.036` (`0.30×`) | **`0.075` (`2.66×`)** | `0.278` (`0.80×`) | `0.302` (`0.89×`) | `0.201` (`1.16×`) | Global scene-reference hub pulling from `t = 0`, `<Picture N>`, text, & audio |

---

## 4. Part 2 Causal Verification A/B (`run_sweep2_causal_temporal_ab.py`, `seed = 730451892`) — Falsified

![MiniMax H3 Sweep 2 Part 2 Causal Temporal A/B Falsification Proof Board](../../docs/assets/h3_sweep2_causal_temporal_ab_proof.jpg)

### 4.1 Experiment A — Kyoto `c5` (`0× → 16×` Rain Ramp) Frame-Block-Causal Future-Cut (`t_k ≤ t_q`, `4 × 90f` `1344×768`)

**Pre-registered success gate:** Drop `early_d2_0_1s` toward bone-dry Kyoto (`≤ 1.22`, vs. dry `c1_m000` `1.043` and stock ramp `1.416`) while keeping `late_d2_275_375s ≥ 1.70` (ramp swing `≥ +45%`), beating `t3_c5_causal_rand560`.

| Arm (`sweep2_<arm>.mp4`) | Heads Cut (`t_k > t_q`) | Raw `d2` (`0–1 s → 2.75–3.75 s`) | Raw `d2` Ramp | H.264 `d2` Q1..Q4 | Audio RMS (`0–1 s → 2.75–3.75 s`) | `17n` Seam Ratio | `MAE vs t0` | Wall (`s`) | Observable Visual Read (`f04` vs `f82`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `t0_c5_stock_ramp` | `0` | `1.416 → 1.800` | `+27.1%` | `0.903 → 1.506` | `-39.22 → -36.40 dBFS` (`+2.82 dB`) | `1.37×` | `0.00` | `40.99 s` | Wet cobblestones & pouring rain already active at `f04`; intensifies by `f82` |
| `t1_c5_causal_top28` | `28` (`1.0%` `e2l`) | `1.334 → 1.744` | `+30.7%` | `0.800 → 1.329` | `-41.33 → -37.69 dBFS` (`+3.64 dB`) | `1.35×` | `13.75` | `39.91 s` | Only `-5.8%` `early_d2` nudge (`-2.1 dB` quieter at `00:00`); **still visibly wet & raining at `f04`** |
| `t2_c5_causal_top560` | `560` (`20.0%` `e2l+fut`) | **`1.761 → 2.045`** | **`+16.1%`** *(worse!)* | `1.239 → 1.526` | `-39.89 → -37.63 dBFS` (`+2.26 dB`) | `1.38×` | `21.62` | `48.64 s` | **Backfired:** heavy pouring rain + bright eaves drips at `f04`; early shimmer **rose `+24.4%`** |
| `t3_c5_causal_rand560` | `560` *(matched-depth rand)* | `1.494 → 1.513` | `+1.2%` *(collapsed)* | `1.127 → 1.262` | `-41.06 → -35.09 dBFS` (`+5.98 dB`) | `1.08×` | `20.12` | `48.67 s` | Visual rain ramp flattened (`+1.2%`), `17n` cadence disrupted, audio jumped `+5.98 dB` |

**Why Exp A failed mechanistically:**
1. **Massive redundancy:** Even `top 560` (`20%` of the DiT) leaves `80%` of `Q_vid → K_vid` heads (`2,240` heads carrying `64%` of `e2l` and `72.5%` of `future_leak`) **plus** bidirectional audio (`Q_aud ↔ K_aud → Q_vid`) and `1`-hop text tokens (`K_vid → Q_txt → Q_vid`) completely open to broadcast the late `16×` rain storm backward into `t = 0`.
2. **Bidirectional denoising regularization:** Zeroing `t_k > t_q` on `20%` of future-looking heads breaks the temporal smoothing early frames rely on during `6`-step Pika flow-matching, **increasing** early pixel shimmer (`1.416 → 1.761`) and altering alley geometry (`MAE = 21.62`) without drying `f04`.

### 4.2 Experiment B — `141f` Greenhouse Orbit `anchor_t0` `+log(3)` Boost (`3 × 141f` `1344×768`)

**Pre-registered success gate:** Visibly tighten late-clip (`f110..f140`) botanist/scarf/orchid appearance similarity to `f0` without freezing motion (`motion_mae ≥ 0.85 × stock`), clearly beating both `a0_orbit_stock` and `a2_orbit_rand100_3x`.

| Arm (`sweep2_<arm>.mp4`) | Heads Boosted (`+log(3)` on `t_k = 0`) | `motion_mae` (`d1`) | `d2` Jitter | `early→late` Center Hist Cos | `dist_f0` (`f70 / f140`) | `MAE vs a0` (`early / mid / late`) | Wall (`s`) | Observable Visual Read (`f00 → f138`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `a0_orbit_stock` | `0` | `12.263` | `18.258` | `0.9204` | `54.54 / 54.47` | `0.00` | `67.52 s` | Smooth `141f` dolly arc; botanist, glasses, crimson scarf & orchid are already rock-solid natively |
| `a1_orbit_anchor100_3x` | `100` (`3.6%` `anchor_t0`) | `12.450` | `18.564` | `0.9242` *(+0.0038)* | `55.74 / 56.15` | `20.68` (`19.6 / 21.2 / 23.5`) | `72.56 s` (`+7.5%`) | Head-specific vs. random (`+0.0332` above `a2`), but **visually indistinguishable** from stock at `+7.5%` compute |
| `a2_orbit_rand100_3x` | `100` *(matched-depth rand)* | `12.807` | `19.237` | `0.8910` *(-0.0294)* | `54.46 / 54.79` | `24.60` (`22.6 / 24.7 / 27.1`) | `72.57 s` (`+7.5%`) | Mild background floral drift (`hist_cos -0.029`) & `+5.4%` higher frame jitter (`d2 = 19.24`), botanist still intact |

### 4.3 Unifying Mechanistic Law Across Sweeps 1A–1D & Sweep 2

- **Sparse cross-modal bottlenecks ARE surgically causal (Shipped):** `B45 H43` (`1 / 2,800 = 0.04%`), `DEFAULT_CONTRAST_HEADS` (`4 / 2,800 = 0.14%`), forward `DEFAULT_LIP_SYNC_HEADS` (`10 / 2,800 = 0.36%`), and reverse `ARTIC_9` (`9 / 2,800 = 0.32%`). Inter-stream bridges route through narrow bottlenecks where exact LSE surgery wins decisively at `1.00–1.05×` compute.
- **Intra-video & reference memory ARE massively distributed (Falsified — Do Not Ship):** Both Track C1 (`Q_vid → K_ref_img` copy-freeze) and Sweep 2 Part 2 (`Q_vid(t) → K_vid(t')` causal future-cut & `anchor_t0` boost) exhibit strong head-level observational specialization (`r = 0.86–0.99`) yet fail causal head-subset intervention because intra-video continuity is redundantly reinforced across all `50` blocks and cross-modal relays.
- **Practical engineering lever:** Do **not** build a temporal head-surgery node. Use **`17·m`-aligned `MiniMaxH3SpatialQueryRouter`** smash cuts (mechanistically explained by Part 1's `570×` `17n` clip-start lattice), **`MiniMaxH3GuideLatent`** keyframes, or **`MiniMaxH3ReleaseReferences(0.33)`** for sequence-level temporal boundaries.

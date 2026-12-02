# Sweep 2 Part 1: Full-Softmax Temporal Memory vs. Local Motion Atlas (`Q_vid(t) → K_vid(t')`, `2026-12-01`)

- **Verdict:** **Observational Atlas Verified on Silicon (`r = 0.86–0.99` cross-scene invariance)** — Part 2 causal A/B verification (`run_sweep2_causal_temporal_ab.py`: Kyoto `c5` future-cut ramp rescue + `141f` Orbit `anchor_t0` boost) is staged and awaiting GPU slot after peer `3cf2f52d`'s Pass-2 cover shootout.
- **Setup:** Exact full-softmax `(50 blocks × 56 heads × 27 × 27)` temporal transition matrices captured via the `O(T)` LSE block-mass identity (`data/head_atlas_2026-11-27/sweep2_temporal_lib.py`, `4/4` `< 1e-12` `float64` unit tests) across `3` contrasting `90f @ 24 fps` (`27` latent steps), `1344×768` Pika-6 scenes on RTX 4090 (`seed = 730451892`, sampled steps `{0, 2, 4}`, `3.9 min` total GPU: `20.2 s` encode + `74.69 s` / `69.57 s` / `69.67 s` sampling; `data/head_atlas_2026-11-27/run_sweep2_temporal_memory_atlas.py`, `sweep2_temporal_atlas.npz`, `sweep2_temporal_atlas_summary.json`).
- **Companion figures:** [`docs/assets/h3_sweep2_temporal_memory_atlas.jpg`](../../docs/assets/h3_sweep2_temporal_memory_atlas.jpg) · [`docs/assets/h3_sweep2_temporal_50x56_grid.jpg`](../../docs/assets/h3_sweep2_temporal_50x56_grid.jpg) · Wiki hub: [`docs/self_attention.md`](../../docs/self_attention.md) (§3.7).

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

**Key structural takeaway for Part 2 intervention design:** Unlike `ARTIC_9` (`9 / 2,800` heads carrying `10.02×` cross-modal `V→A` concentration), long-range `future_leak` (`34.1%` global mean) and `early_to_late` (`17.3%`) are broadly distributed across hundreds of heads (`top 28 = 3.1%` vs. `top 560 = 36.4%` of `early_to_late` mass). Part 2 therefore tests both sparse (`top 28`) and wide (`top 560` combined `early_to_late + future_leak`, covering `35.8%` `e2l` / `27.5%` `fut`) against a `matched-depth random 560` control.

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

## 4. Staged Part 2 Causal Verification (Pending GPU Slot)

- **Runner:** `data/head_atlas_2026-11-27/run_sweep2_causal_temporal_ab.py` (`py_compile` + `4/4` `< 1e-12` math tests green):
  - **Exp A (Kyoto `c5` `0×→16×` ramp rescue, `4 × 90f`):** stock ramp vs. frame-block-causal `t_k ≤ t_q` on `top 28` (`early_to_late`) vs. combined `top 560` (`35.8%` `e2l` / `27.5%` `fut`) vs. `matched-depth random 560`.
  - **Exp B (`141f` Greenhouse Orbit `anchor_t0` boost, `3 × 141f`):** stock vs. `+log(3)` on `t_k = 0` for `top 100` `anchor_t0` heads (`14.7%` of mass) vs. `matched-depth random 100`.

# Control Vector Hold / Neighbor-Separation CPU Study (`§15.3` Item 2, `2026-12-01`)

- **Verdict:** **Verified with nuance (CPU-only, `0` GPU runs)** — removing the bank shared direction (`hold_shared`) cuts within-group `J-Lens` logit-shift overlap more than in half (`Δz cos +0.671 -> +0.289`) and generic `-`-pole overlap `2.76×` (`1.378 -> 0.500`) without stripping core concept words; single-neighbor `project_out` (`hold_top1`) cleanly splits true sister concepts (`vhs_1991_camcorder ⊥ film_16mm_1974`, `noir ⊥ film_16mm_1974`, `balloon_head_inflate ⊥ head_swell`, `claymation_stopmotion ⊥ miniature_tiltshift`, `sunken_coral_reef ⊥ underwater_submerged`); blanket 4-neighbor `hold_group` **over-erases** whenever group members legitimately share a physical axis (`vocal_strain`, `felt_muppet`, `pyro_klaxon_audio`).
- **Scope & setup:** All `48` built `fl2va` bank vectors (`45` grouped into `9` near-concept groups of `5` via `bench/control_vector_readout_score.py::group_near`; `left_out=['film_16mm_1974_neutral']`, `leftover=['de_llm_slop', 'reverb_cathedral']`), evaluated through `steering/xray.py::decode_vector` (`apply_soft_holds(..., alpha=1.0)`) against the live `j_lens_h3.safetensors` bundle on CPU (`data/control_vectors/analyze_hold_neighbor_separation.py`, `data/control_vectors/hold_neighbor_separation_2026-12-01.json`, `12.07 s` wall time).
- **Status of `§15.3` Item 1 (whitened whole-word rows table):** Confirmed on disk that the historical row cache `data/control_vectors/rows_2026-11-09` is no longer present (archived legacy folder retained only blind-score packets/results and TOMLs). Item 1 therefore waits on one GPU pass of `bench/control_vector_rows.py` once the card is free.

---

## 1. Global Separation Across `45` Bank Vectors (`90` Within-Group Pairs)

![Control Vector Hold and Neighbor Separation Across 45 Bank Vectors](../../docs/assets/h3_control_vector_hold_separation.jpg)

The bank's shared mean direction `u_mean = normalize(mean_i unit(v_i))` carries `mean cos = 0.499` (`mean cos² = 0.263`, i.e., `26.3%` shared variance) across the `45` grouped `fl2va` vectors. Every hold mode is compared against a seeded matched-rank-4 random orthonormal subspace control (`hold_random4`, per `§15.4`):

| Hold Condition | Mean Retained Norm (`Min`) | Mean `top3_mean_gain` | Within-Group `+` Shared (`Jaccard`) | Within-Group `-` Shared (`Jaccard`) | Within-Group `Δz` Cosine | `+` Word Turnover vs. `raw` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`raw`** (baseline) | `1.0000` (`1.0000`) | `1.504` | `0.667` (`0.0493`) | `1.378` (`0.1042`) | **`+0.6713`** | `0.0000` |
| **`hold_random4`** *(rank-4 control)* | `0.9996` (`0.9982`) | `1.504` | `0.678` (`0.0503`) | `1.400` (`0.1059`) | **`+0.6710`** | `0.0395` |
| **`hold_shared`** (`⊥ u_mean`) | `0.8557` (`0.6997`) | `1.444` | `0.522` (`0.0377`) | **`0.500`** (`0.0355`) | **`+0.2885`** | `0.6782` |
| **`hold_top1`** (`⊥ nearest neighbor`) | `0.8345` (`0.5755`) | `1.389` | **`0.133`** (`0.0095`) | `0.344` (`0.0241`) | **`+0.1161`** | `0.6746` |
| **`hold_shared_plus_top1`** | `0.7819` (`0.5624`) | `1.372` | `0.122` (`0.0084`) | `0.156` (`0.0107`) | **`+0.0025`** | `0.7571` |
| **`hold_group`** (`⊥ 4 group neighbors`) | `0.7856` (`0.5244`) | `1.364` | **`0.000`** (`0.0000`) | **`0.056`** (`0.0037`) | **`-0.0971`** | `0.7709` |

**Two structural facts established before reading any words:**
1. **Zero dimensional-reduction artifact:** `hold_random4` is statistically identical to `raw` (`Δz cos +0.6710` vs. `+0.6713`, `+` shared `0.678` vs. `0.667`).
2. **No vector collapses to a collinear duplicate:** Even after projecting out all 4 nearest group members, every vector retains `>= 52.4%` norm (`78.6%` mean norm = `61.7%` energy; minimum `0.5244` on `head_swell`, which sits at `cos = 0.818` with `balloon_head_inflate`).

---

## 2. Observable Word Readouts: Where Holds Sharpen vs. Over-Erase

Inspecting the actual top-8 `J-Lens` `+` words across the tightest groups separates clean wins from over-erasure failure modes:

### A. Clean Wins — Targeted `hold_top1` on Redundant Sister Concepts

| Vector (Nearest Neighbor, `cos`) | `raw` Top-8 `+` Words | After `hold_top1` (`⊥` nearest) | Observable Effect |
| :--- | :--- | :--- | :--- |
| **`vhs_1991_camcorder`** (`film_16mm_1974`, `0.733`) | `retrod, erratic, tape, outdated, unstable, glitch, flick, faint` | **`glitch, erratic, stutter, twitch, intermittent, ominous, jittery, video`** | Drops `16mm` vintage/outdated overlap; isolates electronic tape instability |
| **`film_16mm_1974`** (`vhs_1991_camcorder`, `0.733`) | `vintage, outdated, dated, faded, original, retrod, decades, nostalgic` | **`aged, vintage, original, older, brown, decades, faded, young`** | Pure warm aged celluloid without VHS jitter |
| **`noir`** (`film_16mm_1974`, `0.465`) | `noir, film, vintage, original, stark, decades, outdated, grain` | **`noir, sharp, stark, static, cinematic, black, silent, uncompressed`** | Strips `16mm` age/grain bleed; surfaces stark high-contrast monochrome |
| **`balloon_head_inflate`** (`head_swell`, `0.818`) | `spherical, giant, panoramic, towering, dome, colossal, tether, cone` | **`blue, bounce, yellow, bubble, upbeat, bouncing, buoy, tether`** | Separates playful rubber-balloon buoyancy from generic giant scale |
| **`sunken_coral_reef`** (`underwater_submerged`, `0.747`) | `underwater, coral, mesmerism, sunset, shimmer, submerged, vibrant, buoy` | **`vibrant, coral, lush, sunset, desert, colorful, tropical, vivid`** | Isolates reef flora/color from generic submersion |
| **`claymation_stopmotion`** (`miniature_tiltshift`, `0.483`) | `sculpt, clay, handmade, miniature, crafted, craft, whimsical, tiny` | **`sculpt, clay, handmade, sculpture, squat, sphere, craft, muddy`** | Strips `miniature/whimsical/tiny`; tightens onto tactile clay sculpture |

### B. Clean Wins — Standing `hold_shared` (`⊥ u_mean`) Without Losing Core Identity

- **`whisper_asmr` (`shared_cos = 0.414`):** `raw` = `tiny, whispers, extreme, flick, underwater, glitch, floating, stealth` -> **`hold_shared`** = **`whispers, close, focus, tiny, extreme, whisper, tight, subtle`** (purges `underwater/glitch/floating` drift while boosting core ASMR closeness).
- **`felt_muppet` (`shared_cos = 0.399`):** `raw` = `puppet, capsule, embroidered, miniature, stitched, whimsical, oversized, assembled` -> **`hold_shared`** = **`puppet, cozy, upholster, embroidered, container, cottage, tidy, plush`**.

### C. Over-Erasure Failure Modes Under `hold_top1` / `hold_group`

When neighboring vectors legitimately share a primary physical axis, projecting neighbors out strips the concept's own defining words (forcing negative within-group `Δz cos = -0.097` under `hold_group`):

- **`vocal_strain` (`chaos_panic @ 0.654`):** `raw` = `screaming, intense, gritty, massive, extreme, huge, adrenaline, violently` (`hold_shared` preserves `gritty, intense, screaming, dirty, industrial, huge, grit, adrenaline`), whereas `hold_top1` collapses to `vertical, front, towering, huge, massive, exposed, samurai, full` (`top3_gain 1.38 -> 0.92`) and `hold_group` collapses to `shoulder, exposed, vertical, front, skin, close, visible, hair`.
- **`pyro_klaxon_audio` (`pyro_chain_explosions @ 0.665`):** `raw` = `explosive, epic, explosion, erupt, action, event, exploding, dramatically` -> `hold_top1` erases fire/pyro into `shot, massive, panoramic, epic, imposing, cinematic, commanding, futuristic` (`top3_gain 1.65 -> 1.13`).
- **`felt_muppet` (`⊥ 4 craft neighbors`):** `hold_group` erases `puppet` entirely (`pane, oversized, container, stern, spotlight, ominous, aboard, rusty`).

---

## 3. Ready-to-Judge Blind Packets & Operational Recommendation

- **Blind packets built (`data/control_vectors/hold_separation_packets_2026-12-01/`):** `16` packets (`720` items total) generated via `bench/control_vector_readout_score.py::build_run` comparing `raw`, `hold_shared`, `hold_top1`, `hold_group`, and `hold_random4` on matched option draws and hold-matched random twins, ready for a blind multi-judge scoring pass.
- **Recommendation:**
  1. Use **`hold_shared` (`⊥ u_mean`)** as a standing readout hygiene view and first candidate for a single-vector render hold (`§15.3` Item 6): it removes `26.3%` shared bank variance and cuts generic `-`-pole overlap `2.76×` without stripping core identity words.
  2. Use **targeted `hold_top1`** strictly when isolating the unique residual of one named sister concept from another (`vhs ⊥ 16mm`, `noir ⊥ 16mm`, `balloon ⊥ head_swell`); **do not** apply blanket multi-neighbor `hold_group`.

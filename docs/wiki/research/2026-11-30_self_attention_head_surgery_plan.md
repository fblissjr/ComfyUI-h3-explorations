# Self-Attention Head Surgery Plan: Tracks A, B, and C (`2026-11-30`)

Actionable three-track research and engineering plan extending our `2026-11-27..30` MiniMax H3 self-attention
findings ([`../self_attention.md`](../self_attention.md),
[`2026-11-27_self_mask_harvest_step_and_heads.md`](../../../bench/results/2026-11-27_self_mask_harvest_step_and_heads.md))
from proven two-stage multi-subject masking (**Track A**), through cross-shot generalization (**Track B**), to the
next untouched corners of H3's `5 × 5` joint self-attention matrix (**Track C**).

---

## 0. Current Baseline (Verified on Silicon, `2026-11-27..30`)

Every claim below rests on dated measurements in
[`2026-11-27_self_mask_harvest_step_and_heads.md`](../../../bench/results/2026-11-27_self_mask_harvest_step_and_heads.md)
(sections 1–18):

- **Stage 1 (`B45 H43`, generic movers head):** Ranks **`#1/392`** (`B43..49 × 56`) on Step 0 across **7 for 7**
  locked-off wide moving-subject clips (`c0_walk`, `s1..s3`, held-out single walkers). Paired with
  `2× MiniMaxH3EditGuider` (`scale=1.95`, `steps 1..3`, `video_only`, `d1`), it locks courtyard architecture
  (`upper_courtyard_mae = 6.98` vs. `28.65` mask-off; `p3: 6.24` vs. `18.36` mask-off) — but masks **all**
  movers together.
- **Stage 2 (`B46 H13`, `B48 H3`, `B48 H29`, `B47 H17`, contrastive word-binding heads):** The exact top-3 heads
  from `p3` replicated **`#1, #2, #3 / 392`** on held-out `s1..s3` (`raw(A - B)` means `0.906 / 0.896 / 0.887`,
  top-4 `0.884` vs. 1,000-draw random `p99 = 0.786`), including standalone on **flipped right-entry `s2`**
  (`0.924 / 0.914 / 0.878`, ruling out left/right side shortcuts).
- **Zero-man real-silicon proof on `p3` (section 18):** Intersecting `B45 H43` with `p3`'s top-4 word heads
  (`min(z_mover, mean(z_word))`, `thr=1.35`, `d1`, strictly gated by `k2` support `(k2_mask > 0)`) dropped the
  untouched man's coat hem from `+17.0 px -> 0.0 px`, area `1.31 -> 1.11`, and `man` MAE `30.92 -> 15.13` — and
  **saved him on `127/127` frames even when the edit prompt omitted him completely** (vs. erased under `k2`).
- **Why explicit `contrast_phrase` beats single-phrase softmax alone:** Even z-scored strictly inside `k2 > 0`,
  single-phrase `B46 H13` text-only softmax (`sm_A`) still leaked `0.402–0.527` onto Subject B, whereas contrastive
  `raw(A - B)` cut bystander coverage by `5×–400×` (`s1: 0.102`, `s2: 0.095`, `s3: 0.002`) with zero full-vocab
  softmax cost.

---

## Track A — Live Two-Stage Contrastive Self-Masking (`Completed 2026-11-30`, `78b0b0a5`, Section 19)

**Goal:** Turn Sweep 1A's offline `.npz` two-stage recipe into a live, single-pass Step-0 primitive inside
`steering/live_policy.py` and validate it end-to-end on unseen multi-subject scenes and a non-android wardrobe edit.

> **Result (`2026-11-30`, merged `78b0b0a5` + `71188ae4`, Section 19):** All 3 exit gates passed, and the feature
> is now shipped as a canonical workflow ([`../contrastive_self_mask.md`](../contrastive_self_mask.md),
> [`workflows/h3_text_to_video_pika_self_mask_contrastive_edit_guider_api.json`](../../../workflows/h3_text_to_video_pika_self_mask_contrastive_edit_guider_api.json))
> via optional trailing inputs `contrast_phrase` and `head_preset` (`"shipped_b35_b40"` default | `"movers_b45_h43"`)
> on `MiniMaxH3SelfMaskRouter` (`18` inputs, validated against live `:8188` across all `137` graphs). All `16` CPU
> checks in [`bench/check_live_policy.py`](../../../bench/check_live_policy.py) plus `check_node_ids.py` /
> `check_literal_widgets.py` passed; live zero-`.npz` GPU validation (`data/head_atlas_2026-11-27/run_option_a_live_twostage.py`)
> passed across all 3 arms:
> - **`s2_live_child_to_chrome` (`91.0 s`, flipped right-entry child vs. elder):** live mask `0.961 / 0.095`, elder
>   MAE `8.42`, `rest` MAE `4.72`, `upper` MAE `3.88`, audio env corr `0.748`, clean `f084` crossing.
> - **`s3_live_cyclist_to_chrome` (`88.5 s`, cyclist vs. golden retriever):** live mask `0.889 / 0.002`, dog
>   untouched across `141f`, `bystander` MAE `13.28`, audio env corr `0.634` (minor right-wall lamp added).
> - **`p3_live_wardrobe_blue_coat` (`88.3 s`, crimson → royal-blue coat):** live mask `0.779 / 0.001`, woman height
>   held to **`+3.0 px`** (`red 0.672 -> 0.022`, `blue = 0.519`), man coat area **`0.98`**, hem **`0.0 px`**, `man`
>   MAE `13.67`, `rest` MAE `6.01`, `< 0.9%` pixels `> 40` diff, audio env corr `0.745`, zero crossing ghosting, zero
>   center-arch lantern shift at `f020`.

### A1. Code Implementation (Isolated Worktree `../../h3_worktrees/self-mask-contrast-heads`)
- **Scope boundary:** Keep changes strictly on `attach_self_mask_router(...)`, `_Step0HarvestState`, and pure
  mask synthesis helpers in [`steering/live_policy.py`](../../../steering/live_policy.py). **Do not change
  `MiniMaxH3SelfMaskRouter`'s node UI schema or shipped defaults** until Track B validates across shot types
  (preserving `bench/node_id_manifest.json` and all `136` API workflows untouched).
- **New optional keyword parameters on `attach_self_mask_router(...)`:**
  - `contrast_phrase: str = ""` — bystander/exclusion phrase (`text_phrase` only; zero-token match or identical
    token span to `target_phrase` raises `ValueError`; overlapping generic tokens like `"man"` or `"coat"` are
    stripped from Stage-2 `A - B` when both residual sets remain non-empty).
  - `contrast_indices: Sequence[int] | None = None` — direct token-index override mirroring `noun_indices`.
  - `contrast_heads: Sequence[tuple[int, int]] | None = None` — `(block, head)` pairs for Stage 2; defaults to
    `DEFAULT_CONTRAST_HEADS = ((46, 13), (48, 3), (48, 29), (47, 17))` on `>= 49`-block H3 DiTs (raises clear
    `ValueError` on shorter synthetic DiTs unless explicit pairs are passed).
  - `contrast_threshold_z: float | None = None` — Stage-2 threshold; defaults to `min(float(threshold_z), 1.35)`
    so `threshold_z=1.80` uses `1.80` for Stage-1 `k2` support and `1.35` for the `min(z_mover, z_word)` fusion.
- **Single-pass Step-0 harvest (`< 3 ms` extra, `0` extra DiT steps):**
  - `_Step0HarvestState.probe_block` reads Stage-1 `harvest_blocks` / `harvest_heads` and Stage-2
    `contrast_heads_by_block` in the same Step-0 pass, computing `score_a - score_b` per contrast head.
  - Pure helper `synthesize_contrastive_4d_mask(...)` computes Stage-1 `k2` support, fuses
    `min(z_per_frame(stage1), mean(z_per_frame(diff_i)))` at `contrast_threshold_z`, multiplies strictly by
    `(support_thw > 0)` (eliminating upper-building spill), applies `invert` last, and computes exact final mask
    stats (`hard_coverage_mean`, `bbox_xyxy`, `peak_xy`, `exact_zero`). Works identically on `reharvest`.
- **Offline CPU verification (`bench/check_live_policy.py`):**
  - Synthetic 2-subject isolation test (Stage 1 marks both subjects; Stage 2 `contrast_phrase` zeroes bystander,
    preserves support gating, flips cleanly on swapped phrases, resets on `ON_CLEANUP`).
  - Refusal coverage (non-`text_phrase`, `contrast_heads` without phrase, 0-token contrast, identical spans,
    out-of-range block/head).
  - Bit-exactness check: `synthesize_contrastive_4d_mask` on saved `heads_p3_two_people_base.npz` matches
    `sweep1a_p3_twostage_mask.npz` to `< 1e-5`.

### A2. Real-Silicon End-to-End GPU Validation (~6 min GPU, 3 renders)
Runner: `data/head_atlas_2026-11-27/run_option_a_live_twostage.py` — calls live
`attach_self_mask_router(..., region_conditioning=None, harvest_blocks=[45], harvest_heads=[43], threshold_z=1.80, dilation_passes=1, contrast_phrase=...)` → `MiniMaxH3EditGuider(..., scale=1.95, first_step=1, last_step=3, streams="video_only", mask=None)` with **zero pre-saved `.npz` masks**:

1. **`s2_live_child_to_chrome`** (held-out flipped gallery scene):
   - Target: `"child, emerald, green, jacket"` (`R→L`); Contrast: `"elderly, man, charcoal, suit"` (`L→R`).
   - **Pass gate:** child transforms cleanly to chrome; elderly man stays intact in charcoal suit at base position/stride; gallery arch/statue/paintings hold.
2. **`s3_live_cyclist_to_chrome`** (held-out plaza scene, person vs. animal):
   - Target: `"cyclist, crimson, jersey, bicycle"`; Contrast: `"golden, retriever, dog"`.
   - **Pass gate:** cyclist transforms cleanly; golden retriever dog stays completely untouched; plaza balconies/arches hold.
3. **`p3_live_wardrobe_blue_coat`** (gentler wardrobe-only swap on `p3`):
   - Target: `"woman, crimson, coat"`; Contrast: `"man, yellow, raincoat"`; edited prompt swaps ONLY `"long crimson wool coat"` → `"long bright royal-blue wool coat"` (keeping human face/body).
   - **Pass gate:** answers the open question from sections 14 & 16 — whether a non-android wardrobe swap holds **both** her original human height (`top_row_minus_base ~ 0 px` instead of `-41..-72 px`) **and** the base man untouched (`hem ~ 0 px`, low `man` MAE), with clean crossing (`f084..f096`).

### A3. Exit Gate
- All offline checks (`bench/check_live_policy.py`, `bench/check_node_ids.py`, `bench/check_literal_widgets.py`,
  `bench/check_no_owner_paths.py`, `bench/check_doc_links.py`) pass.
- Visual inspection of all 3 MP4s and close-up sheets passes (documenting any warts honestly in Section 19 of
  [`2026-11-27_self_mask_harvest_step_and_heads.md`](../../../bench/results/2026-11-27_self_mask_harvest_step_and_heads.md)).
- Merge worktree to `main`, delete worktree, update this plan and [`../self_attention.md`](../self_attention.md).

---

## Track B — Fast Two-Boundary Generalization Check (`Completed 2026-11-30`, Sweep 1B)

Full dated measurements, tables, and visual contact sheets:
[`2026-11-30_sweep1b_static_t1_and_ref2va_head_atlas.md`](../../../bench/results/2026-11-30_sweep1b_static_t1_and_ref2va_head_atlas.md)
(runner `data/head_atlas_2026-11-27/run_sweep1b_static_and_ref_heads.py`).

1. **Boundary 1 — Static single-frame `MiniMax-H3-Image` (`4736×3520 -> 2368×1760`, `t = 1`, `23.6 s` GPU) — SETTLED:**
   - **`B45 H43` (`movers_b45_h43`) dies on `t = 1` stills** (`0.5781` mean single-noun AUC across `bread / vegetables / cheese / grapes`, `#701/840`, visually blank on `sweep1b_static_h3_image_heads_sheet.jpg`) — proving it is strictly a temporal motion head. Keeping `head_preset="shipped_b35_b40"` as the default is confirmed right for stills.
   - **`DEFAULT_CONTRAST_HEADS` (`B46 H13, B48 H3, B48 H29, B47 H17`) transfers cleanly across checkpoints onto `MiniMax-H3-Image`:** beats `shipped_b35_b40` on all 4 nouns (`0.8912` vs `0.8507`) and all 4 pairwise contrasts (**`0.9903`** vs `0.9615`; `bread - cheese = 0.9871`).
2. **Boundary 2 — `ref2va` (`<Picture 1>`, `90f`, piggybacked onto Track C1 Sweep 1B) — SETTLED:**
   - Across both `r1_old_man_courtyard` (`L→R`, `old_man.jpg`) and `r2_woman_blonde_gallery` (`R→L`, `woman_blonde.jpg`), Step-0 `B45 H43` (`+0.0263` / `-0.0242` per step) and `B46 H13` (`+0.0309` / `-0.0276` per step) cleanly track `<Subject 1>` on `ref2va`, decisively beating `B35` / `B40` all-head means (which flatten when `<Picture 1>` is packed).

*(Close-up seated speakers and moving cameras remain optional later checks if a specific user workflow hits a
failure mode; wide moving shots, `ref2va` moving subjects, and static `MiniMax-H3-Image` `t = 1` stills are all settled.)*

---

## Track C — Untouched Corners of the `5 × 5` Self-Attention Matrix (`C1 Phase 1 + Initial A/B Done; Stress Test Next`)

**Goal:** Apply the exact methodology proven in Sweep 1A (read-only per-head Step-0/mid-step sweeps + held-out
rotation + matched random head-set controls + **one** targeted actuator only for the corner that beats random
sets) to H3's high-leverage non-masking self-attention corners.

### C1. Sweep 1B — Reference-Image Identity vs. Pose / Background Copy-Freeze (`Q_vid -> K_ref_img`) — *Phase 1 & Initial A/B Done (`2026-11-30`), Stress Showdown Next*
- **Phase 1 Completed (`2026-11-30`, [`2026-11-30_sweep1b_static_t1_and_ref2va_head_atlas.md`](../../../bench/results/2026-11-30_sweep1b_static_t1_and_ref2va_head_atlas.md)):**
  - Full-sequence softmax sweep across **all `50 × 56 = 2,800` heads** on Steps `0, 1, 2` over two opposite-aspect,
    opposite-direction portrait refs (`r1` `old_man.jpg` `21:9` `L→R` vs. `r2` `woman_blonde.jpg` `3:4` `R→L`).
  - **Strong architectural head invariance:** `diag_copy_cond` `r = 0.9561`, `ref_entropy_norm` `r = 0.9491`,
    `diag_copy_w` `r = 0.9100`, `ref_mass_p95` `r = 0.8919`, `coord_corr_x_w` `r = 0.8816` across all `2,800` heads.
  - **Clean, `0`-overlap Block-25 architectural boundary:**
    - **`B00..B24` (`~78%` of background `ref_img` mass, `80` coordinate-copy heads, `0` identity heads, `fg/bg = 0.86–0.98×`):**
      spatial coordinate-paste monsters (`B25 H35` `72.6%` Step-0 mass `cc=+0.87`, `B17 H29`, `B19 H37` `cc=+0.97`,
      `B01 H19` `cc=+0.99`, `B07 H38` `diag=0.80`) + `t=0` first-frame freeze heads (`B07 H09` `2974×`, `B13 H16`
      `1873×`, `B13 H12` `90–211×`, `B07 H54` `18×`).
    - **`B25..B34` + `B45..B49` (`fg/bg = 1.14–1.37×`, `0` copy heads in `B30..B44`):** compact shift-invariant
      subject-identity cluster (`B30 H43` `AUC = 0.780/0.833`, `6.3×–15×` fg/bg, `cen = 0.63/0.79`; `B30 H42`
      `cen = 0.72/0.86`; `B28 H48`, `B25 H51`, `B29 H13`, `B26 H18`).
- **Phase 2 Initial 5-Arm Causal A/B Completed (`2026-11-30`, `run_c1_ref_head_surgery_ab.py`, `r1_old_man_courtyard`, `90f`):**
  - Prototype mask-free FlashAttention side-SDPA actuator (`attach_ref_head_surgery`, ~55 lines, no ComfyUI node yet)
    runs at **`1.00×` speed** (`35.57 s` vs `35.82 s` baseline) on `a2_copy_heads_96`.
  - Silencing top-96 `B00..B25` copy/freeze heads (`a2`) shifted background/layout **`1.88×` more than 96
    matched-depth random heads** (`a3`, `26.50` vs `14.11` MAE) and **`4.8×` more than `ReleaseReferences(0.33)`**
    (`a1`, `5.50` MAE), while preserving full old-man identity, cap, jacket, smooth stride, and audio.
  - Even silencing **100% of `Q_vid -> K_ref_img` across all `1,400` heads in `B00..B24` on all 6 steps** (`a4`)
    preserved full subject identity purely from `B25..B49` (+ Qwen3-VL) with zero flicker.
- **Next (Tomorrow — Deciding Copy-Freeze Failure Stress Showdown, `~2.5 min` GPU, before exposing any ComfyUI node):**
  1. Run the same 5-arm comparison (`baseline ep=1.0`, `ReleaseReferences(0.33)`, `copy_heads_96`, `random_ctrl_96`,
     and `early_firewall_b00_24`) on **1–2 genuine copy-freeze failure prompts** where `baseline ep=1.0` actually
     freezes `<Picture 1>`'s frontal pose / dark hallway / wardrobe (e.g., medium close-up of `old_man.jpg` in a bright
     yellow raincoat or silver spacesuit turning in profile on a sunny beach, or a close-up pose/setting edit) and
     `ReleaseReferences(0.33)` softens facial identity.
  2. Optimize `a4_early_firewall_b00_24` from double-pass (`56.6 s`) to **single-pass `1.0×` speed** (skip `Sol` on
     `B00..B24` video rows instead of running both) if `B00..B24` firewall beats or matches `copy_heads_96`.
  3. **Promotion gate:** Only wrap as a ComfyUI option (e.g. a `mode` / `early_ref_firewall` parameter on
     `MiniMaxH3ReleaseReferences` or a dedicated lightweight node, in an isolated worktree) if `a2` or `a4` visibly
     breaks copy-freeze **while holding sharper face identity than `ReleaseReferences(0.33)`**.

### C2. Sweep 1C — Selective Audio ↔ Video Sync vs. Ambience-Bleed Heads (`Q_aud <-> K_vid`)
- **Why second:** `MiniMaxH3QueryRouter`'s Sight-to-Sound Firewall (`steering/hooks.py::_build_aud_attn_bias`,
  `aud_to_vid_gain = 0.0`) currently blanks **all** `Q_aud -> K_vid` heads uniformly — blocking music/genre bleed
  at the cost of also cutting visual foley/lip-sync cues.
- **Read-only sweep:**
  1. Measure **realized attention mass ratio** vs. nominal `aud_to_vid_gain` (adapting
     `coderef/sauers/attention_introspection/attn_intro.py:213-215`) so firewall gain is calibrated.
  2. Sweep `Q_aud -> K_vid` across `50 × 56` heads on `3` held-out clips (talking speaker + percussive action +
     strong-atmosphere visual scene) to test whether **lip-sync / impact-foley heads** separate from
     **ambient/genre-bleed heads**.
- **Actuator gate:** If separable, add selective-head firewalling (keep lip-sync/foley heads open while zeroing
  ambience-bleed heads) and test `+log(m)` boosts on lip-sync/beat-reaction heads.

### C3. Sweep 1D — Calibrated `±log(m)` Word/Clause Volume Knobs (`Q_vid -> K_txt`) & Longer-Horizon Corners
- **Clause volume knobs (reading-side pre-softmax `w += log(m)`):** Test on `Q_vid -> K_txt` (using the `B46 H13`
  / `B48` word-binding heads vs. all heads) for smooth same-seed dimming/boosting of scene attributes (`"rain"`,
  `"fog"`, `"16mm grain"`) and temporal ramps `m(t)` — explicitly keeping hard KV isolation (`SpatialVisualQRRuntime`)
  for bold World A / World B swaps.
- **Parked later (after C1/C2):**
  - Temporal memory vs. local motion heads (`Q_vid(t) -> K_vid(t')`) for `192f–345f` drift control and same-character
    multi-shot cuts (requires a dedicated in-hook pass).
  - Crossing the `Qwen3-VL` (`layers <= 50`, `comfy/text_encoders/minimax.py`) ↔ `TokenRefiner` ↔ `DiT` bridge
    (`SauersML/vlens`-style earlier cut layers and `SauersML/attention_introspection`-style Qwen-side boosts).

---

## Execution Order & Status Tracker

| Track | Scope | GPU Budget | Status (`2026-11-30`) |
| :--- | :--- | :---: | :--- |
| **Track A** | Live `contrast_phrase` + `head_preset` on `MiniMaxH3SelfMaskRouter`, canonical workflow (`h3_text_to_video_pika_self_mask_contrastive_edit_guider_api.json`), & `s2`/`s3`/`p3` GPU validation | ~5.5 min | **Completed (`78b0b0a5`, `71188ae4`, Section 19)** |
| **Track B (slim) + C1** | 1 static `MiniMax-H3-Image` `t=1` probe (`~15–20 s`) + `90f` `ref2va` Sweep 1B (`Q_vid -> K_ref_img` identity vs. copy-freeze + `ref2va` self-mask check) | **~2.5–3 min** | **Next** (fast combined GPU pass) |
| **Track C2** | Sweep 1C (`Q_aud <-> K_vid` realized firewall calibration + lip-sync vs. ambience-bleed heads) | ~3–4 min (`90f`) | Queued |
| **Track C3** | Sweep 1D (`±log(m)` word volume knobs) + temporal memory + Qwen layer-50 bridge | TBD | Parked behind C1–C2 |

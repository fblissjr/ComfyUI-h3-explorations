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

> **Result (`2026-11-30`, merged `78b0b0a5`, Section 19):** All 3 exit gates passed. All `16` CPU checks in
> [`bench/check_live_policy.py`](../../../bench/check_live_policy.py) plus `check_node_ids.py` /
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

## Track B — Wider Shot & Modality Generalization Survey (`Queued`, Priority 2)

**Goal:** Determine whether `B45 H43` (Stage 1) and `B46 H13 / B48 H3 / B48 H29 / B47 H17` (Stage 2) are general
object/entity-binding heads across H3's operating regimes — or specific to wide locked-off moving subjects —
**before** exposing any head-index defaults on `MiniMaxH3SelfMaskRouter`.

### B1. Test Matrix (`4` New Shot Families, ~8–10 min GPU total)
Because background-median subtraction fails on static scenes and moving cameras, score every shot against **offline
`SAM 3.1` truth masks** (`SAM3_Detect` on rendered frames, CPU/GPU decoupled):

1. **Static single-frame `MiniMax-H3-Image` (`4 MP`, `t = 1`):**
   - Two-object tabletop still (e.g., `"crusty sourdough bread loaf"` vs. `"cobalt ceramic pitcher"` on linen table).
   - Measures: does `B45 H43` find static foreground objects at `t = 1` (`AUC` vs. all `56` heads across `B35..49`),
     and does `B46 H13` (`raw(bread - pitcher)`) separate static nouns without motion?
2. **Tight close-up / two-speaker portrait (`1344×768`, `90f`, 6-step Pika):**
   - Two seated speakers filling `> 30%` of frame (`"woman in green cardigan"` left vs. `"man in tweed blazer"` right).
   - Measures: Stage-1 & Stage-2 head rankings when subjects are large, mostly stationary, and talking (also compare
     `Q_vid -> K_txt` Stage-2 heads vs. `Q_vid -> K_aud` speaker-spotlight heads!).
3. **Moving tracking/dolly camera (`1344×768`, `90f`, 6-step Pika):**
   - Slow pan/dolly following two walkers on a city sidewalk (tests whether `B45 H43` tracks semantic foreground
     rather than pixel-optical-flow background difference).
4. **`ref2va` with `<Picture 1>` + `<Picture 2>` (`1344×768`, `90f`, 6-step Pika):**
   - Two identity-referenced subjects crossing; tests whether `B45 H43` and `B46 H13` still work when `<Picture N>`
     tokens occupy the `refs` segment of `PackedLayout`.

### B2. Decision Gate for Node UI Promotion
- **If `B45 H43` + `B46 H13 / B48 H3 / B48 H29` hold `AUC >= 0.80` across `>= 3/4` regimes:** promote optional
  `contrast_phrase` (and a clean `head_mode` / optional `harvest_heads` override, never silently breaking existing
  `B35 + B40` workflows) onto `MiniMaxH3SelfMaskRouter` (`nodes.py` / `steering/live_policy.py`, appending new
  inputs strictly at the **end** per Rule 5) and wire into H3 Studio.
- **If different heads win for static `t = 1` vs. moving video (e.g., `B35 + B40` wins static while `B45 H43` wins
  motion):** document the exact regime map and keep Stage-1/Stage-2 head selection explicitly scoped by regime
  rather than forcing one global default.

---

## Track C — Untouched Corners of the `5 × 5` Self-Attention Matrix (`Queued`, Priority 3)

**Goal:** Apply the exact methodology proven in Sweep 1A (read-only per-head Step-0/mid-step sweeps + held-out
rotation + 1,000-draw random head-set controls + **one** targeted actuator only for the corner that beats random
sets) to H3's high-leverage non-masking self-attention corners.

### C1. Sweep 1B — Reference-Image Identity vs. Pose / Background Copy-Freeze (`Q_vid -> K_ref_img`) — *First in Track C*
- **Why first:** Directly solves H3's biggest practical `ref2va` limitation. Today `MiniMaxH3ReleaseReferences`
  (`0.33`) drops **all 56 heads across all 50 blocks at once**, trading face/identity fidelity against pose/layout
  copy-freeze.
- **Read-only sweep (`~6–8 min` GPU, `3–4` `<Picture 1>` `ref2va` clips with distinct action prompts + DINOv3 /
  InsightFace / `SAM 3.1` truth):**
  - Record per-`(block, head)` attention mass from `Q_vid` onto `<Picture 1>` face tokens vs. `<Picture 1>`
    background/pose tokens across Steps `0..5` (starting with `B15..49` or full 50-block stride).
  - Test whether a sparse subset of heads carries **background/pose copy-freeze** while a disjoint subset carries
    **face/identity fidelity** (validated across held-out references + random head sets).
- **Actuator gate (only if disjoint head sets beat random `p99`):**
  - Build a per-head pre-softmax attenuation hook (`w += log(m)` on copy-freeze heads only, leaving identity heads
    at `1.0` through Step 5) — compare head-selective release vs. whole-model `MiniMaxH3ReleaseReferences(0.33)`
    on face identity similarity + pose freedom (`M1` DINOv3 copy-freeze score + visual inspection).
  - Secondary unlock if face vs. wardrobe/lighting heads split: `<Picture 1>` face + `<Picture 2>` wardrobe/lighting
    head-level blending.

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
| **Track A** | Live `contrast_phrase` two-stage harvest in `steering/live_policy.py` + `s2`, `s3`, `p3` wardrobe GPU validation | ~5.5 min | **Completed (`78b0b0a5`, Section 19)** |
| **Track B** | Cross-shot survey (`MiniMax-H3-Image` `t=1`, close-up dialogue, moving camera, `ref2va`) vs. `SAM 3.1` truth | ~8–10 min | **Next** (gates Node UI promotion) |
| **Track C1** | Sweep 1B (`Q_vid -> K_ref_img` identity vs. copy-freeze head surgery) | ~6–8 min | Queued |
| **Track C2** | Sweep 1C (`Q_aud <-> K_vid` realized firewall calibration + lip-sync vs. ambience-bleed heads) | ~6–8 min | Queued |
| **Track C3** | Sweep 1D (`±log(m)` word volume knobs) + temporal memory + Qwen layer-50 bridge | TBD | Parked behind C1–C2 |

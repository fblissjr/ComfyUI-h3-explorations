# Zero-SAM Contrastive Self-Masking (`MiniMaxH3SelfMaskRouter` → `2× EditGuider`)

Last updated: 2026-11-30.

**Surgical single-subject editing in multi-subject H3 video with zero SAM, zero bounding boxes, and zero extra DiT
steps.** During Step 0 of a normal 6-step Pika generation, `MiniMaxH3SelfMaskRouter` peeks at **one generic
movers head (`B45 H43`)** intersected with **four contrastive word-binding heads (`B46 H13`, `B48 H3`, `B48 H29`,
`B47 H17`)** to separate `target_phrase` from `contrast_phrase`, then hands that sparse 4D mask directly to
`2× MiniMaxH3EditGuider` (`streams="video_only"`, `steps 1..3`, `scale=1.95`) — locking architecture, background,
and passing bystanders in one shot.

![Canonical Zero-SAM Contrastive Self-Mask to 2x EditGuider Workflow](assets/h3_contrastive_self_mask_pipeline.svg)

**Quick links:**
- **Canonical API workflow:** [`workflows/h3_text_to_video_pika_self_mask_contrastive_edit_guider_api.json`](../../workflows/h3_text_to_video_pika_self_mask_contrastive_edit_guider_api.json) (`prompt_bank/edit_guidance/t2va_courtyard_contrastive_blue_coat.txt`)
- **Node & runtime code:** [`steering/live_policy.py`](../../steering/live_policy.py) (`MiniMaxH3SelfMaskRouter`, `attach_self_mask_router`, `synthesize_contrastive_4d_mask`, `DEFAULT_CONTRAST_HEADS`) · [`edit_guidance.py`](../../edit_guidance.py) (`_effective_raw_mask`)
- **Offline tests (`16/16`):** [`bench/check_live_policy.py`](../../bench/check_live_policy.py)
- **Full evidence record:** [`bench/results/2026-11-27_self_mask_harvest_step_and_heads.md`](../../bench/results/2026-11-27_self_mask_harvest_step_and_heads.md) (Sections 12–19)
- **Deep dive & A/B/C plan:** [`self_attention.md`](self_attention.md) · [`research/2026-11-30_self_attention_head_surgery_plan.md`](research/2026-11-30_self_attention_head_surgery_plan.md)

---

## 1. Visual Proofs (Live Silicon, Zero Pre-Saved Masks)

![Live Zero-SAM Contrastive Self-Mask Proof Board](assets/h3_contrastive_self_mask_proof_board.jpg)

Every row above ran **live end-to-end** through `attach_self_mask_router(..., contrast_phrase=...)` →
`MiniMaxH3EditGuider(..., mask=None)` at `1344×768`, `141f`, 6-step Pika, seed `730451892` (`~88–91 s` per clip,
[`bench/results/2026-11-27_self_mask_harvest_step_and_heads.md`](../../bench/results/2026-11-27_self_mask_harvest_step_and_heads.md)
Section 19):

| Scene | Prompt Edit | Live Mask `target / bystander` cov (`exact_zero`) | `target / bystander / rest / upper` MAE | Audio env corr vs. base | Key Observable Result |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`p3` Courtyard** *(canonical workflow)* | `long crimson wool coat -> long bright royal-blue wool coat` | **`0.779 / 0.001`** (`0.860`) | `16.26 / 12.62 / 5.03 / 5.13` | **`0.745`** | **Woman height holds to `+3.0 px`** (`red 0.672 -> 0.022`, `blue = 0.519`); man coat area **`0.98`**, hem **`0.0 px`**; **`< 0.9%` pixels differ by `> 40`** across all `141f`; zero crossing ghosting (`f088..f092`) and zero center-arch lantern shift at `f020` |
| **`s2` Flipped Gallery** *(held-out: child `R→L`, elder `L→R`)* | Child in emerald green jacket → child-sized chrome/cyan android | **`0.961 / 0.095`** (`0.844`) | `31.93 / 8.42 / 4.72 / 3.88` | **`0.748`** | Proves true lexical binding (first-named subject enters from the **right**); elder in charcoal suit, marble statue, framed paintings, and oak reflections hold pixel-tight; clean `f084` crossing |
| **`s3` Sunlit Plaza** *(held-out: cyclist `L→R`, dog `R→L`)* | Cyclist + bicycle → chrome rider + neon-cyan chrome bike | **`0.889 / 0.002`** (`0.905`) | `42.94 / 13.28 / 8.68 / 9.38` | `0.634` | Person vs. animal separation; fluffy golden retriever untouched across all `141f` including `f052` crossing (`bystander_cov = 0.002`) |
| **`p3` Unpaired Erasure Stress Test** *(Section 18, `p3_twostage_single_chrome`)* | Unpaired chrome prompt that **omits the man completely** | **`0.872 / 0.000`** (`0.859`) | `40.25 / 17.24 / 8.01 / 6.75` | `0.446` | With `B45 H43` alone (`p3_k2_single_chrome`), omitting the man **erased him completely** (`6/127` coat frames); the contrastive mask **saved him on `127/127` frames** (area `1.12`, hem `+3.0 px`) |

---

## 2. How to Run the Canonical Workflow

Load [`workflows/h3_text_to_video_pika_self_mask_contrastive_edit_guider_api.json`](../../workflows/h3_text_to_video_pika_self_mask_contrastive_edit_guider_api.json)
in ComfyUI. The base prompt lives in **one single node** (`133`, `PrimitiveStringMultiline`), wired automatically
to Original conditioning (`5`), `MiniMaxH3PromptEdit` (`130`), and `MiniMaxH3SelfMaskRouter.base_prompt` (`149`).

### Required Node Settings (`MiniMaxH3SelfMaskRouter` → `MiniMaxH3EditGuider`)

1. **`MiniMaxH3SelfMaskRouter` (`node 149`):**
   - `region_conditioning`: **leave unwired (`None`)** — this puts the router in sensor/policy mode and hands
     `policy.harvested_mask_frames` straight to `MiniMaxH3EditGuider`.
   - `mask_source`: `"text_phrase"`
   - `head_preset`: **`"movers_b45_h43"`** (selects `harvest_blocks=[45], harvest_heads=[43]`)
   - `target_phrase`: comma-separated words naming the subject to **edit** (e.g. `"woman, crimson, coat"`)
   - `contrast_phrase`: comma-separated words naming the bystander(s) to **protect** (e.g. `"man, yellow, raincoat"`)
   - `threshold_z`: **`1.80`** (builds Stage-1 `k2` foreground support; Stage-2 contrastive threshold automatically
     defaults to `min(threshold_z, 1.35) = 1.35`)
   - `dilation_passes`: **`1`** (prevents head/boot clipping when silhouettes shift slightly)
   - `replay_step0`: **`False`** (`EditGuider` starts at `first_step=1`, so Step 0 is an unmutated original pass
     that harvests the mask for free)
   - `clip` + `base_prompt`: wired to `MiniMaxH3EncoderLoader` (`2`) and `PrimitiveStringMultiline` (`133`)
2. **`MiniMaxH3PromptEdit` (`node 130`):**
   - Write the smallest replacement that describes your edit while keeping the bystander sentence verbatim:
     `long crimson wool coat -> long bright royal-blue wool coat`
3. **`MiniMaxH3EditGuider` (`node 9`):**
   - `model`: output of `MiniMaxH3SelfMaskRouter` (`149`)
   - `original` / `edited`: base (`26`) and edited (`131`) conditionings
   - `mask`: **leave unwired (`None`)** so `EditGuider._effective_raw_mask()` auto-reads the live harvested mask
   - `scale = 1.95`, `first_step = 1`, `last_step = 3`, `streams = "video_only"`

### Python API Equivalent

```python
from steering.live_policy import attach_self_mask_router

routed, policy = attach_self_mask_router(
    model,
    region_conditioning=None,
    mask_source="text_phrase",
    target_phrase="woman, crimson, coat",
    contrast_phrase="man, yellow, raincoat",  # Stage 2 auto-uses DEFAULT_CONTRAST_HEADS on 50-block H3
    clip=clip,
    base_prompt=base_prompt,
    threshold_z=1.80,
    dilation_passes=1,
    replay_step0=False,
    harvest_blocks=[45],
    harvest_heads=[43],
)
# -> MiniMaxH3EditGuider(routed, original=orig_cond, edited=edit_cond,
#                        scale=1.95, first_step=1, last_step=3, streams="video_only", mask=None)
```

---

## 3. How the Two-Stage Circuit Works (Zero Extra DiT Steps)

During Step 0 (pure noise, unmodified model), `_Step0HarvestState.probe_block` (`steering/live_policy.py`) reads
two complementary head groups in the **same forward pass** (`< 3 ms` overhead, zero full-vocab softmax):

1. **Stage 1 — Generic foreground movers (`Block 45, Head 43`):**
   - Ranked **`#1/392`** across `B43..49 × 56` heads on **7 for 7** wide moving-subject clips (Sections 6 & 18).
   - Builds the sparse `k2` foreground support mask (`threshold_z = 1.80`, `dilation_passes = 1`).
   - Alone, `B45 H43` locks architecture (`upper_courtyard_mae = 6.24` vs. `18.36` mask-off) but masks **every**
     moving person regardless of which words you query.
2. **Stage 2 — Contrastive word-binding heads (`B46 H13`, `B48 H3`, `B48 H29`, `B47 H17`):**
   - Selected on `p3`, these heads replicated **`#1, #2, #3 / 392`** in exact order across three held-out scenes
     (`s1`, flipped right-entry `s2`, and `s3`, `raw(A - B)` means `0.906 / 0.896 / 0.887`, beating 1,000-draw
     random `p99 = 0.786`).
   - Computes `Q_vid @ K_txt[target]^T - Q_vid @ K_txt[contrast]^T` per head — automatically stripping shared
     generic tokens (e.g. `"coat"` matching both `"coat"` and `"raincoat"`) when residual tokens remain.
   - Explicit `contrast_phrase` (`A - B`) is strictly stronger than single-phrase text-only softmax (`sm_A` still
     leaks `0.40..0.53` onto Subject B even when z-scored inside `k2 > 0`, whereas `A - B` drops bystander coverage
     to `0.001..0.095`).
3. **Support-gated intersection (`synthesize_contrastive_4d_mask`):**
   - Intersects per-frame z-scored Stage-1 logits with the mean of per-frame z-scored Stage-2 `(A - B)` maps via
     `min(z_mover, mean(z_word))`, thresholds at `contrast_threshold_z = 1.35`, and **multiplies strictly by
     `(support_k2 > 0)`**.
   - Without `(support_k2 > 0)`, re-z-scoring `min(...)` spills `31.5%` of mask mass onto the upper building;
     gating cuts upper spill to `10.2%` while keeping `84–91%` of cells exact `0.0`.

---

## 4. When to Use This vs. Other H3 Tools

| Need | Recommended Tool | Why |
| :--- | :--- | :--- |
| **Edit 1 moving subject in a multi-subject wide shot, keeping bystanders & layout locked** | **This canonical workflow** (`head_preset="movers_b45_h43"` + `contrast_phrase` → `2× EditGuider`) | Zero SAM, zero boxes, `84–91%` exact-zero mask, locks both architecture and bystanders (`hem 0.0 px`, `height +3.0 px` on wardrobe swaps) |
| **Edit a single moving subject (`< 9%` of frame) with no bystander** | Same workflow with `contrast_phrase=""` | Stage 1 `B45 H43` (`d1`) alone locks the building (`MAE 6.98` vs. `28.65` mask-off) |
| **Edit a static object on `4 MP` `MiniMax-H3-Image` or spotlight an active speaker** | `MiniMaxH3SelfMaskRouter` with **`head_preset="shipped_b35_b40"` (default)** + optional `contrast_phrase` ([`self_steering.md`](self_steering.md)) | **Important (`2026-11-30` Sweep 1B):** `B45 H43` is a multi-frame motion head and drops to `0.578` AUC on static `t = 1` stills (`#701/840`), whereas `shipped_b35_b40` + `DEFAULT_CONTRAST_HEADS` (`contrast_phrase`) hits **`0.9903`** pairwise AUC on `MiniMax-H3-Image` ([`2026-11-30_sweep1b_static_t1_and_ref2va_head_atlas.md`](../../bench/results/2026-11-30_sweep1b_static_t1_and_ref2va_head_atlas.md)) |
| **Split the entire frame into two contrasting worlds (1× speed, bold rewrite)** | `MiniMaxH3SpatialQueryRouter` ([`spatial_query_routing.md`](spatial_query_routing.md)) | Hard KV isolation across `0..24` blocks for large regions (`> 15%` of frame) |
| **Pixel-exact rotoscoping of an existing rendered/shot clip (`v2v`)** | `SAM 3.1` + `MiniMaxH3MaskedSource` / `EditGuider.mask` ([`edit_guidance.md`](edit_guidance.md)) | Required when editing an external input video rather than a fresh H3 generation |

---

## 5. Honest Limits & Known Warts

- **Verified regime & preset boundaries ([`2026-11-30_sweep1b_static_t1_and_ref2va_head_atlas.md`](../../bench/results/2026-11-30_sweep1b_static_t1_and_ref2va_head_atlas.md)):**
  - **Moving video (`t2va` / `fl2va` and `ref2va`):** Verified on `1344×768` wide moving-subject shots across 4 `t2va` scenes plus 2 `90f` `ref2va` clips (`old_man.jpg` `L→R`, `woman_blonde.jpg` `R→L`), where `B45 H43` and `B46 H13` cleanly track `<Subject 1>` (`+0.026..+0.031`/step on `r1`, `-0.024..-0.028`/step on `r2`) even when `B35+B40` flatten with `<Picture 1>` packed.
  - **Static `t = 1` `MiniMax-H3-Image` stills:** **Never use `head_preset="movers_b45_h43"` on stills** — `B45 H43` drops to `0.5781` single-noun AUC (`#701/840`) with no temporal motion. Keep default **`head_preset="shipped_b35_b40"`**; `contrast_phrase` (`DEFAULT_CONTRAST_HEADS`) transfers cleanly across checkpoints at **`0.9903`** mean pairwise AUC (`bread - cheese = 0.9871`).
  - Close-up seated actors and fast-moving cameras remain optional checks for later.
- **Small fixture drift can still occur outside an `86%` exact-zero mask:** Because DiT self-attention is global
  across the canvas, changing a subject alters the global context seen on unmasked pixels — e.g. a small wrought-iron
  wall lamp appeared on `s3`'s right facade (`upper_mae = 9.38`), and horizontal bars appeared in a small back-wall
  slit window on `p3` (`f020`).
- **Extreme body-type swaps vs. wardrobe swaps:** Replacing a human with a chrome android still adopts the android's
  taller body prior (`-41..-72 px` taller, and brief `f092` torso translucency on `p3_twostage_paired` during exact
  overlap), whereas a wardrobe-only swap (`p3_live_wardrobe_blue_coat`) held human height to `+3.0 px` with zero
  crossing ghosting (only dropping her small brown purse).
- **Audio follows changed stride even under `streams="video_only"`:** Wardrobe swaps preserve base stride and keep
  audio envelope correlation high (`0.745–0.748`); full-body swaps naturally re-sync footsteps to the new figure's
  stride (Section 14).

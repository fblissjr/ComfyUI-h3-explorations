# Self-Attention in H3: Coupled VLM ↔ 5-Way Joint AV DiT Mechanics, Head Atlas & Surgical Routing

Last updated: 2026-12-08.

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

Across six full-stack mechanistic sweeps (**Sweeps 1A–1D**, **Sweep 2**, and **Sweep 3**) plus two direct `Qwen3-VL-32B`
bridge probes (**`AV-Lens`** and cross-model concept-image transfer), we mapped all five query rows of this `5 × 5`
matrix — uncovering a sharp architectural split: **sparse cross-modal bottlenecks** (`1 / 2,800` mover `B45 H43`,
`4 / 2,800` lexical-contrast heads, `10 / 2,800` forward lip-sync/foley heads, `9 / 2,800` reverse `ARTIC_9`
articulation heads, `1 / 2,800` zero-ASR word aligner `B31 H17`, and exact DiT `±log(m)` clause volume knobs +
late-half `Q_txt` horizon seals) are **surgically controllable at `1.00–1.07×` speed**, whereas **intra-video
(`Q_vid(t) → K_vid(t')`, Sweep 2)** and **reference (`Q_vid → K_ref_img`, Track C1)** memory are **massively
distributed**, and **completely freezing `Q_txt → K_vid` (`Sweep 3`) decouples/erases prompt phrases** because
`B00–B19` `Q_txt → K_vid` (`79–83%` mass) is how prompt tokens ground themselves onto the canvas.

> [!IMPORTANT]
> ### Living Frontier: Next Moves & Open Questions *(as of `2026-12-08`)*
> *Maintenance rule for the next agent: **overwrite or delete entries as they resolve — never append**, so this stays a tight horizon above the fold rather than a changelog. Consumable pickup reminder lives in [`docs/handoffs/2026-12-01_self_attention_next_moves.md`](handoffs/2026-12-01_self_attention_next_moves.md) (delete when absorbed); broader multi-track backlog lives in [`docs/next_steps.md`](next_steps.md).*
>
> **Recently closed (`2026-12-05`, `data/results/records/2026-12-05_vision_gain_and_q1_ramp.md`, `data/results/records/2026-12-05_critic_rescue_and_artic9_gate.md`):**
> - **Shipped (opt-in):** Sweep 3 `q1` temporal-horizon seal (`Q_txt -> K_vid/K_aud` past the clamped ramp midpoint `0.5 * (ramp_start_frac + ramp_end_frac)`) promoted into [`MiniMaxH3ClauseVolume`](../steering/lse_surgery.py) as append-only `seal_ramp_qtxt` (`default=False` for multi-shot/late-`<d>` safety; calibrated sweet spot `ramp_end_gain = 8.0` on single-shot storm ramps: Kyoto `+18.6 dB / +249.3% d2` with `gt200 = 0.021` zero whiteout; held-out harbor storm showed a tradeoff: `+70.7%` vs `+18.5%` stock visual `d2` surge, while early audio was `+8.2 dB` louder than stock `-35.8` vs `-44.0 dBFS`).
> - **`ARTIC_9` 2-pair gate + E2 `RAND_9` control (split verdict):** **`mute_articulation` VERIFIED** on `345f` `prompt_bank/t2va_freight_elevator.txt` (`MAE = 32.64`, completely sealed the visible `(S1)` woman's lips during off-screen `(S2)` dialogue at `f72–f112` while also closing Shot-1/3 lips as a whole-clip control; matched-depth `mute_random_9` control [`MAE = 20.08`, `2026-12-08`] still moved her mouth like stock across `f82–f112` — head-specific on this test [1 seed, 1 scene, 1 random-9 draw]; keep for B-roll / off-screen narration, with optional `start_frac`/`end_frac` windowing as the only follow-up if needed for multi-shot dialogue); **`boost_articulation 2.5×` PARKED** for Pass-1 cover lip inertia (`w01` `243f`, `MAE = 10.51`, visually indistinguishable mouth aperture).
> - **Killed (`m > 1`):** Boosting `±log(m)` (`m ∈ {2, 4, 8}`) on `tag == 0` Qwen vision tokens (`use_vae=False`) is binary off/on on neutral image prompts (saturated at `1×`) and fails to break `v1` Prose-Override on opposing image/video prompts up to `8×` (`m ∈ (0, 1)` sub-unity attenuation remains untested/parked).
>
> **What we'd run next (ordered by payoff — research frontier largely settled; prioritize applied Studio/speed wins):**
> 1. **Optional `ARTIC_9` temporal window (`start_frac`/`end_frac`):** Only if multi-shot off-screen dialogue muting is needed without closing on-screen speakers' lips in adjacent shots.
> 2. **Parked / optional mechanistic probes (not active):** `B31 H17` word-timing readout (raw `sweep3_qtxt_atlas.npz[31, 17]` peaks `0.44–3.06 s` align with `s2` audio envelope/transcript — owner listened and noted `s2`'s steady speech cannot separate true word alignment from a linear clock, so a pause-separated clip is needed to settle it — and `sweep3_qtxt_atlas_meta.json::capture_steps = [0, 2, 4]` averages across steps, so Step-0-only timing is unmeasured; requires a per-step check via `data/head_atlas_2026-11-27/sweep3_qtxt_lib.py`, not `bench/probe_h3_sensors.py`); single-head `B26 H37` mute; Q/K swaps; `17n`-lattice scaling.
>
> **Open mechanistic questions (parked unless a feature decision depends on them):**
> - **Why are cross-modal bridges sparse (`0.04–0.36%`) while intra-video & reference memory are redundantly distributed?** Is extreme head sparsity specific to *inter-stream translation* (`V↔A`, `V→T`, `<d>→A`) vs. *intra-stream spatiotemporal denoising*?
> - **Is `B26 H37` causally load-bearing?** Out of `2,800` heads, `B26 H37` is the sole **5-way** cross-modal super-hub (`V→Txt`, `V→RefImg`, `V→Aud`, `A→Txt`, plus `Q_txt→K_aud 2.89×`, `Q_txt→K_ref_aud 2.65×`, and `2.66×` `anchor_t0`).
> - **Do the `570×` `17n` Causal-VAE clip-start lattice heads (`B03 H29`, `B01 H16`, `B10 H18`) causally gate shot cuts?** (`17·m` cuts already work cleanly via `MiniMaxH3SpatialQueryRouter`.)

Every measurement on this page comes directly from seven dated silicon records (no prose-only claims):
- **Sweep 1A & Self-Mask Campaign (`2026-11-27`..`11-30`):**
  [`2026-11-27_self_mask_harvest_step_and_heads.md`](../bench/results/2026-11-27_self_mask_harvest_step_and_heads.md)
- **Sweep 1B Static `t = 1` Transfer & `ref2va` `50 × 56` Atlas (`2026-11-30`):**
  [`2026-11-30_sweep1b_static_t1_and_ref2va_head_atlas.md`](../bench/results/2026-11-30_sweep1b_static_t1_and_ref2va_head_atlas.md)
- **Track C1 Falsification & Track C2 Sweep 1C `10`-Head Lip-Sync Firewall (`2026-12-01`):**
  [`2026-12-01_c1_copy_freeze_falsification_and_c2_lipsync_firewall.md`](../bench/results/2026-12-01_c1_copy_freeze_falsification_and_c2_lipsync_firewall.md)
- **Sauers Qwen-27B Joy Transfer, Zero-Training `AV-Lens` & Sweep 1D Reverse `Q_vid -> K_aud` Atlas (`2026-12-01`):**
  [`2026-12-01_sauers_joy_avlens_and_sweep1d_vid_to_aud.md`](../bench/results/2026-12-01_sauers_joy_avlens_and_sweep1d_vid_to_aud.md)
- **Causal Reverse `ARTIC_9` (`Q_vid -> K_aud`) Double Dissociation & Additive `±log(m)` Clause Volume Knobs (`2026-12-01`):**
  [`2026-12-01_causal_v2a_artic9_and_clause_volume_knob.md`](../bench/results/2026-12-01_causal_v2a_artic9_and_clause_volume_knob.md)
- **Sweep 2 Temporal Memory Atlas & Causal A/B Falsification (`Q_vid(t) → K_vid(t')`, `2026-12-01`):**
  [`2026-12-01_sweep2_temporal_memory_atlas.md`](../bench/results/2026-12-01_sweep2_temporal_memory_atlas.md)
- **Sweep 3 `Q_txt` ("Text Scratchpad") Atlas, Zero-ASR Aligner `B31 H17` & Causal Verification (`2026-12-01`):**
  [`2026-12-01_sweep3_qtxt_text_scratchpad.md`](../bench/results/2026-12-01_sweep3_qtxt_text_scratchpad.md)
- **Companion (`2026-12-01`) — `Qwen3-VL-32B` Provenance, *Plato's Key* Subspace Transport, `204`-Anchor Monitors & Differentiable Vision-Tower Talismans:**
  [`universal_transformation_engine.md`](universal_transformation_engine.md) · [`2026-12-01_universal_transformation_platos_key_and_vision_talismans.md`](../bench/results/2026-12-01_universal_transformation_platos_key_and_vision_talismans.md)

**Quick links:** **[Contrastive Self-Mask Guide (`contrastive_self_mask.md`)](contrastive_self_mask.md)** ·
**[Query Routing (`query_routing.md`)](query_routing.md)** ·
[live sensor & self-mask runtime (`steering/live_policy.py`)](../steering/live_policy.py) ·
[query-router & selective firewall (`steering/hooks.py`)](../steering/hooks.py) ·
[spatial router (`steering/spatial_query_router.py`)](../steering/spatial_query_router.py) ·
[read-only sensor probe (`bench/probe_h3_sensors.py`)](../bench/probe_h3_sensors.py) ·
[full node reference (`self_steering.md`)](self_steering.md) ·
[Tracks A/B/C plan (`research/2026-11-30_self_attention_head_surgery_plan.md`)](research/2026-11-30_self_attention_head_surgery_plan.md)

---

## 0. Plain-English Synthesis: Verified vs. Tradeoffs vs. Inferred vs. Unknown

Before diving into block indices and heatmaps, this section separates **what we actually measured on silicon** from **what it costs in tradeoffs**, **what we likely infer *(uncertain)***, and **what remains unknown**.

### What Attention Surgery Does vs. Does Not Do *(Verified on Silicon)*

- **What DOES work (shipped & causally proven vs. matched-depth random controls):**
  Every verified head-surgery win sits on a **cross-modal bridge** (`video ↔ audio` or `video ↔ text`), where H3 funnels signals through narrow `0.04–0.36%` specialist bottlenecks:
  - **Zero-SAM subject tracking (`B45 H43` + `4` contrast heads = `0.18%` of DiT):** Pulls a clean moving-subject mask straight out of Step-0 noise ([`MiniMaxH3SelfMaskRouter`](../steering/live_policy.py)) so `2× EditGuider` edits one person while locking bystanders (`0.0 px` hem drift) and architecture.
  - **Sight → Sound lip-sync firewall (`10 / 2,800` heads = `0.36%`):** Muting the other `99.64%` of `Q_aud → K_vid` plus `1`-hop shadow text cuts fire/rain background bleed by `-45 dB` while preserving `0 to -50 ms` lip-sync ([`MiniMaxH3QueryRouter`](../steering/query_router.py) `preserve_lip_sync`).
  - **Sound → Sight articulation router (`ARTIC_9 = 9 / 2,800` heads = `0.32%`):** Boosting only those `9` heads sharpens mouth shapes and drum strikes at `+1%` time on Base-28 + `MiniMaxH3Sol`; muting only those `9` stops off-screen voiceovers from making B-roll characters lip-flap ([`MiniMaxH3ArticulationRouter`](../steering/lse_surgery.py)). Only **1 head (`B23 H50`)** is shared with forward lip-sync.
  - **Zero-rewrite prompt-clause volume knob (`0× → 16×` on DiT `Q_vid / Q_aud → K_txt`) + late-half `Q_txt` temporal-horizon seal (`Sweep 3 q1`):** Dials any phrase from exact deletion (`0×` dry alley) to heavy boost (`16×` monsoon) on rotated Sage LSE ([`MiniMaxH3ClauseVolume`](../steering/lse_surgery.py)); sealing **only** the second half of video & audio keys from text (`Q_txt → K_vid/K_aud(t ≥ half)`, `+2.9 s`) stops late-clip storms from rewriting neutral alley words (`"Kyoto alley"`, `"cobblestones"`), unlocking a smooth **`+36.0 dB` (`-71.2 → -35.2 dBFS`) / `+274%` visual** silent-clear-dusk → monsoon ramp in one pass (pending `ramp_end_gain = 4–8×` tuning + node promotion).
  - **Zero-ASR word-to-audio alignment gauge (`B31 H17`, `1 / 2,800 = 0.036%`, `Sweep 3`):** Reads exact monotonic `<d>` spoken (`r = +0.989`) and sung (`r = +0.931`) word timestamps straight out of `Q_txt → K_aud(t)` (clean readout gauge — muting it leaves speech intact at `env_corr = 0.980`).
  - **Hard architectural constraint (verified in `comfy/text_encoders/minimax.py`):** `Qwen3-VL-32B` **sees** `<Picture N>` and `2 fps` `<Video N>` as vision tokens, but is **100% audio-deaf** — `<Audio N>` enters Qwen only as plain BPE text (`"<Audio 1>: "`), never as a tensor. Real audio only ever meets text and video inside the jointly trained `50`-block bidirectional DiT ([`core/h3_conditioning_end_to_end.md`](core/h3_conditioning_end_to_end.md)).
- **What DOES NOT work (honestly falsified on silicon — do not ship):**
  - **"Immutable prompt anchors" — freezing `100%` of `Q_txt → K_vid` (`Sweep 3 q2, r1`):** Does the **exact opposite** of locking words — it **decouples and erases** them! Freezing `style_lighting_words` on `ref2va` (`r1`) **deleted the bright turquoise skylights** (`cyan: +4.06 → -8.61`), and freezing `100%` of `Q_txt` on Kyoto (`q2`) broke prompt adherence (hallucinating piano music + 3 umbrella walkers). Text tokens *must* read early/live `K_vid` in `B00–B19` to ground themselves into DiT canvas coordinates.
  - **Breaking `<Picture 1>` copy-freeze (`Track C1`):** Even zeroing `100%` of `B00–B24` (`1,400` heads) left `f0` pasted (`DINOv3 ref_cos_f0 = 0.9800` vs. `0.9807`). Physically dropping the reference at `0.33` ([`MiniMaxH3ReleaseReferences`](../reference_conditioning.py)) broke freeze and ran `20%` faster.
  - **Stopping late-clip rain via `V→V` head-subset causal cuts (`Sweep 2A`):** Causal `t_k ≤ t_q` on `top 28` future heads nudged `early_d2` only `-5.8%`; widening to `top 560` (`20%` of DiT) **backfired** (`+24.4%` early shimmer, ramp dropped `+27.1% → +16.1%`) — whereas sealing late-half `Q_txt` (`Sweep 3 q1`) solved it cleanly!
  - **Tightening `141f` orbit identity beyond stock (`Sweep 2B`):** Boosting `top 100` `anchor_t0` heads `3×` was cleaner than boosting random heads (`0.9242` vs. `0.8910`), yet added only `+0.0038` visually indistinguishable noise over H3's already rock-solid native `141f` orbit (`0.9204`) at `+7.5%` wall time.
  - **Scaling clauses inside `Qwen3-VL-32B` (`c7`/`c8`):** Biasing `Qwen3-VL` `L21–49` failed because H3's DiT reads all prompt tokens directly in parallel — the real knob lives inside the DiT.
- **Practical rule of thumb:** Use sparse head surgery on **cross-modal bridges (`V↔A`, `V→T`)** and **partial temporal-horizon `Q_txt` seals** (never `100%` `Q_txt` freezes!) for single-pass ramps; use **sequence-level controls** (`MiniMaxH3ReleaseReferences(0.33)`, `17·m`-aligned `MiniMaxH3SpatialQueryRouter`, `MiniMaxH3GuideLatent`) for **reference-pixel and hard-cut** boundaries.

### Practical Tradeoffs of Attention Levers *(Verified Costs — Nothing Is Free)*

Because H3's DiT is **jointly trained across bidirectional audio, video, text, and references** to stay coherent in just `6` Pika steps, every intervention trades off some mix of **compute (`2×`)**, **smoothing/coherence**, **cross-modal bleed**, or **timing freedom**:

| Lever / Choice | What You Gain | What You Trade Away |
| :--- | :--- | :--- |
| **`ARTIC_9` `boost`/`mute` vs. `preserve_articulation`** | `boost`/`mute` touch only `9` heads (`+1%` time, preserves full `MiniMaxH3Sol` speed on `243f–345f`). | Global background `V→A` bleed stays stock. `preserve_articulation` seals the remaining `99.68%` of heads (`~96.8%` of total `V→Aud` mass), **trading away** `Sol` sparsity (dense Sage/Flash LSE speed) and allowing mild global lighting/color drift (`frame_MAE` moves while mouth locks). |
| **`preserve_lip_sync` (`10` heads) vs. uniform `a2v = 0.0`** | Keeps `0 to -50 ms` lip-sync while still cutting fire/rain bleed by `-45 dB`. | Not a 100% blind wall — mouth/foley motion still steers audio (by design), whereas uniform `a2v = 0.0` gives total visual isolation **at the cost of** `-275 to -800 ms` desync. |
| **`1×` Attention Routing vs. `2× EditGuider`** | `1×` (`SpatialQueryRouter` / `SelfMask`) runs at `1.0–1.35×` and keeps natural dance/body motion. | Gives up strict take-lock on small `< 9%` subjects (new layout/scale) and can flicker on fast turns. `2× EditGuider` locks architecture & bystanders (`0.0 px` hem), **at the cost of** `2×` compute + stiffer motion (`first_step=1` gives strong weather transfer with `~17 px` stride shift; `first_step=2` locks stride at half the weather transfer). |
| **`MiniMaxH3ClauseVolume` (static vs. ramp + `Q_txt` horizon seal)** | Zero-rewrite `0× → 16×` dial and video-only deletion on rotated Sage LSE (`~35–38 s`); adding Sweep 3 `q1`'s late-half `Q_txt` seal (`+2.9 s`) turns ramps into a `+36 dB` silent-start → storm swell. | `~10–15%` slower than stock kitchen; non-`1.0` `audio_gain` currently conflicts with non-`1.0` `AudioRefRouter` (`Q_aud` splice overwrite); `q1`'s late-half `Q_txt` seal shifts base seed framing (`MAE = 40.7`) and undilutes `16×` into white mist (needs `ramp_end_gain = 4–8×`), while sealing `100%` of `Q_txt` breaks prompt grounding altogether. |
| **`MiniMaxH3ReleaseReferences(0.33)`** | Only reliable way to break `<Picture 1>` copy-freeze **and** runs `20%` faster. | Gives up strict `f0` staging/pose lock after Step 1 (pose and camera move more freely). |
| **`17·m` Smash Cuts (`1× SpatialQueryRouter`)** | Clean, artifact-free hard cuts at `1×` speed aligned with H3's `570×` `17n` clip-start lattice. | Locks cut timing to the `17`-frame (`0.71 s`) VAE boundary grid — mid-packet cuts bleed across 4-frame chunks. |

### What This Likely Infers *(Plausible Explanations — Explicitly Uncertain)*

These architectural interpretations fit all five sweeps and our cover experiments cleanly, but are **inferences rather than directly proven laws**:

1. **Audio-deaf `Qwen3-VL` + joint AV DiT training likely drive the asymmetric `A↔V` and `A→Txt` wiring:**
   - Because `Qwen3-VL` sees `<Picture N>`/`<Video N>` up front (`Door 1`) while `<Audio N>` arrives completely unheard, the DiT's audio stream likely has to lean much harder on prompt prose and `<d>` lyrics (`A→Txt` mean mass is `3.1×` larger than `V→Txt` [`0.2453` vs. `0.0783`], with `3.96×` more dominant heads [`915` vs. `231`]), covers without `<d>` slip into simlish (`cross_modal_reinterpretation.md`), and reverse `ARTIC_9` acts as a **tri-modal** binder (`audio + lyric text + mouth pixels`) whereas forward `DEFAULT_LIP_SYNC_HEADS` are `90%` text-blind.
   - *Uncertainty:* Without training or probing a counterfactual H3 with an audio-capable VLM encoder, we cannot tell how much of the `3.1×` `A→Txt` ratio comes from Qwen's deafness versus intrinsic differences in audio vs. video token count and entropy.
2. **Joint bidirectional AV training likely creates the "sparse cross-modal vs. distributed intra-stream" split:**
   - Spatiotemporal video denoising across `6` flow-matching steps appears to spread temporal continuity across hundreds of `V→V` heads plus audio and text feedback — explaining why cutting `20%` of future heads broke smoothing without stopping the storm leak (`Sweep 2A`) and why cutting `B00–B24` didn't break copy-freeze (`Track C1`). By contrast, aligning two different modalities (mouth ↔ phoneme, footstep ↔ impact, phrase ↔ foreground mover) appears to route through tight `1–10`-head translation bottlenecks.
   - *Uncertainty:* This is an empirical pattern observed on one model family (`MiniMax-H3` / Pika Flex), not a theorem about all multimodal DiTs.
3. **DiT text tokens act as *both* canvas-grounding adapters (`B00–B19`) and live cross-modal scratchpads (`B38–B49`):**
   - Sweep 3 directly showed why `Q_txt → K_vid` (`79–83%` mass in `B00–B19`) is double-edged: text tokens *need* live video grounding to stay legible to `Q_vid` in `B35–B49` (blocking `100%` erased turquoise skylights in `r1` and lost the prompt in `q2`), yet leaving late-clip `K_vid/K_aud` open lets late-clip concepts rewrite neutral words and broadcast backward into `t = 0` (`q1` fixed this by keeping early `t < half` grounding open while sealing late `t ≥ half`).

### What Is Still Unknown *(Untested on Silicon)*

- **Load-bearing router vs. passive readout gauge (`Q` vs. `K` swaps):** Sweep 3 proved `B31 H17` is a passive readout gauge (muting it left speech at `env_corr = 0.980`), but we have **not** run Sauers-style query-vs-key swaps on `B45 H43`, `DEFAULT_CONTRAST_HEADS`, `DEFAULT_LIP_SYNC_HEADS`, or `ARTIC_9`.
- **Causal necessity of `B26 H37` (now 5-way super-hub) and the `570×` `17n` clip-start lattice:** We do not yet know what breaks if `B26 H37` is muted alone, or whether scaling `B03 H29` / `B01 H16` / `B10 H18` causally hardens or softens `17·m` cuts.
- **Generalization & calibration of `q1`'s `Q_txt` late-half ramp seal:** Verified dramatically on Kyoto rain (`+36 dB`), but needs `ramp_end_gain ∈ {4, 6, 8}` tuning and a held-out second scene (e.g., fog/fire/crowd) before promoting into `MiniMaxH3ClauseVolume`.
- **Pass-1 singing-cover lip inertia & multi-router stacking:** Whether `ARTIC_9` boost + `<d>` fixes `00:00–00:01` `<Picture 2>` closed-lip inertia in Pass-1 `243f` `ref2va` covers (`bench/h3_cover.py`), and how to cleanly compose `AudioRefRouter` + `preserve_lip_sync` + `MiniMaxH3ClauseVolume` without `audio_ref_router.py:576-585`'s `Q_aud` splice overwrite.
- **Untested visual regimes:** Close-up seated talking heads, fast handheld cameras (`SelfMask` `B45 H43`), and non-motion `1×` cues (color/wardrobe/size under shared masks) remain unmeasured.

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
| **Sparse head circuits & pre-softmax bias** | [`attention_introspection`](https://github.com/SauersML/attention_introspection): 6 copier + reading heads (`L20–36`), `w += log(m)`, random-head & Q/K-swap controls | **Verified & shipped:** `B45 H43` (`1/2,800`), `DEFAULT_CONTRAST_HEADS` (`4/2,800`), forward `DEFAULT_LIP_SYNC_HEADS` (`10/2,800`), causal reverse `ARTIC_9` (`9/2,800`), & DiT `±log(m)` clause knobs (`0×->16×`) | **Verified (`2026-12-01`):** bidirectional `~0.3%` sparse circuits (`10h` forward / `9h` reverse, only `B23 H50` shared) + monotonic DiT `±log(m)` clause knob (while `Qwen3-VL` `L21–49` bias fails because DiT reads clause tokens directly); **staged:** causal Q/K swaps |
| **Intermediate-layer readout (Diffusion Lens)** | [`vlens`](https://github.com/SauersML/vlens): draws unmapped `Qwen3-VL-8B` states peaking at `L28/36` (`77.8%` depth) | **Verified architecture:** H3 reads `Qwen3-VL-32B` at `L50/64` (`78.1%` depth) into `TokenRefiner` + AV DiT; `J-Lens` unembeds text steering | **Verified (`AV-Lens`, `2026-12-01`):** unmapped `L36 -> L44 -> L50` resolves an unspoken Hendrix riddle (`13` neutral tokens, zero training) into Stratocasters, Marshall amp & sung guitar (`-15.4 dBFS`); diffuse atmosphere shifts audio only (Section 3.4) |
| **Residual-stream axes & concept directions** | [`body`](https://github.com/SauersML/body): plain-PyTorch residual probes separating shared body place-code from `"mine"` ownership in `Qwen3`; gradient-elicited concept images (e.g., Qwen 27B joy direction) | **Verified:** `MiniMaxH3Steer` Pole-A subspace erasure (`5376-D` post-refiner residual, `50` orthogonal stems) | **Verified (`2026-12-01`):** Qwen-27B joy image through pure `Qwen3-VL-32B` (`use_vae=False`, zero text) decodes into smiling creatures, daisy & music-box audio vs. plain painted circle on 2D-FFT control; `j3` `QueryRouter` lifts neutral room audio `+38.4 dB` (Section 3.4) |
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

### Consolidated `50`-Block Functional Atlas (Sweeps 1A, 1B, 1C & 1D)

Every full-stack corner we scanned (`Q_vid -> K_ref_img` in Sweep 1B, `Q_aud -> K_vid` in Sweep 1C, and
`Q_vid -> K_aud` in Sweep 1D) showed high **cross-scene architectural invariance** (`r = 0.88–0.98` across
completely different prompts, aspect ratios, and audio domains): head roles are wired into the pretrained
weights rather than being clip-specific noise. Forward and reverse cross-modal attention masses are nearly
orthogonal across all `2,800` heads (`r = +0.031`), while temporal-diagonal (`r = +0.475`) and stereo L/R
(`r = +0.280`) coordinate wiring are partially shared.

| DiT Depth Band | `Q_aud -> K_vid` *(Sweep 1C, `r = 0.951–0.983`)* | `Q_vid -> K_aud` *(Sweep 1D, `r = 0.929–0.983`)* | `Q_vid -> K_ref_img` *(Sweep 1B, `r = 0.882–0.956`)* | `Q_vid -> K_txt` *(Sweep 1A & 1B, Step-0 logits)* | Shipped / Decision |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`B00–B14`** | **Massive visual-ambience sponge (`51.95%` of total mass; `B05–09` mean `45.2%`)**, temporally diffuse | Quiet (`13.21%` of reverse mass); sparse coordinate prep (`B00 H55` `td=0.93`, `B01 H26` `lr=-0.63`) | Background coordinate-copy (`52` heads) + `t = 0` first-frame freeze (`B07 H09` `2974×`); **`0` ID heads** | — | **Seal `-1e4`** on `Q_aud -> K_vid` (except `B05 H13/29`, `B10 H07`); **do not** head-cut `K_ref_img` |
| **`B15–B19`** | Transition + early impact foley (**`B18 H02`** `vm=0.804`, `tc=+0.997`: boots, door slams, hand impacts) | Broadcaster ramp (`16.47%`: `B16 H35` `am=0.186`, `B19 H20` `0.173`; border sinks filtered) | Background coordinate-copy (`B17 H29`, `B19 H37` `cc=+0.97/+0.94`); **`0` ID heads** | — | Keep `B15 H29`, `B18 H02` open in `DEFAULT_LIP_SYNC_HEADS` |
| **`B20–B24`** | **Stereo L/R panning** (**`B21 H47`** `lr=+0.877`) + tightest diagonal sync (**`B23 H50`** `td=0.829`) | **Reverse peak (`21.56%`)**: face/kit sync (**`B22 H22`** `int_pk=0.965`), beat broadcaster (**`B24 H29`**), **bidir hub `B23 H50`** (`td=0.857`), stereo `B21 H39`/`B23 H42` | Remainder of `B00–24` `~78%` bg copy (`15` heads); **`0` ID heads** | — | Keep `B21 H53`, `B23 H50/54` open in `DEFAULT_LIP_SYNC_HEADS`; Sweep 1D causal A/B next |
| **`B25–B29`** | **Mouth-lock peak** (**`B28 H27`** `vm=0.702`, `tc=+0.999` pinpoint lips; near-silent in reverse `am=0.005`) | **Global broadcasters (`20.13%`)**: **`B27 H01`** (`am=0.259`, `p95=0.827`), **`B28 H33`** (`am=0.253`, `ent=0.953`, `face 1.0×`) | **Sharp `B25` split:** shift-invariant subject-ID begins (`B28 H48` `AUC 0.78–0.82`) | — | Keep `B28 H27` open; `B25..49` still re-imposes `f0` pose if refs stay packed |
| **`B30–B39`** | Sharp spotlights (`sp_ent 0.488–0.581`; **`B36 H54`** `vm=0.737` lips; near-silent in reverse `am=0.001`) + rising text (`39.6%`) | Interior mouth/kit articulation (`15.42%` in `B30–34`, **`73.57%` total `B15–34`**): **`B32 H16/51`**, `B34 H53` (`int_pk 0.76–0.87`) | **Shift-invariant identity peak** (`B30 H43/42` `AUC 0.78–0.84`, `fg/bg 6–22×`, `0` copy heads) | Shipped `B35+B40` all-56 mean (`0.851` on static `t = 1` stills) | Keep `B36 H54` open; keep `shipped_b35_b40` default for static stills |
| **`B40–B49`** | Text-dominated vocal rendering (`45.8%` mean, `57.1%` at `B44`; `vid_mass` `4.4%`) | **Pinpoint reverse lips/sticks (`6.59%`)**: **`B40 H21`** (`int_pk=0.982`), **`B41 H44`** (`td=0.704`, `tc=+0.985`) | Late identity refinement (`4` ID heads in `B45–49`) | **Stage 1 movers:** **`B45 H43`** (`#1/392`, `7/7` video) · **Stage 2 contrast:** **`B46 H13, B48 H3/29, B47 H17`** (`0.906` vid, **`0.9903`** `t = 1`) | Shipped `movers_b45_h43` + `contrast_phrase` on `MiniMaxH3SelfMaskRouter` |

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

### 3.4 VLM-to-DiT Bridge (`Sauers` Joy Transfer & `AV-Lens`) and Reverse `Q_vid -> K_aud` Atlas (`2026-12-01`)

Full record: [`2026-12-01_sauers_joy_avlens_and_sweep1d_vid_to_aud.md`](../bench/results/2026-12-01_sauers_joy_avlens_and_sweep1d_vid_to_aud.md).

Three matched-seed (`730451892`, `90f @ 24 fps`, `1344×768`) probes directly tested the `Qwen3-VL-32B` ↔ DiT
bridge and completed the reverse side of the bidirectional AV attention matrix:

![Sauers Qwen-27B Joy Transfer, Zero-Training AV-Lens, and Sweep 1D Reverse Q_vid to K_aud Proof Board](assets/h3_sauers_joy_avlens_and_v2a_proof.jpg)

1. **Cross-Model Concept Transfer (`use_vae = False`, zero text, zero VAE pixels):** Feeding `@Sauers_`'s
   gradient-elicited Qwen-27B joy image strictly through H3's `Qwen3-VL-32B` Layer-50 vision tokens (`584`
   tokens, zero VAE latents) decoded into an animated pastel storybook meadow of smiling rosy-cheeked creatures
   holding a yellow daisy alongside blooming tulips/wildflowers, with music-box piano and a cheerful child's
   giggle (`j0a`, `-23.64 dBFS`, `762.9 Hz`). A 2D-FFT phase-scrambled control matching the exact RGB histogram
   and spatial power spectrum (`j0b`) rendered zero creatures, zero flowers, and zero music-box audio — just a
   human hand painting a flat pastel circle on paper (`-19.97 dBFS`, flat adult voice). *Boundaries:* stripping
   vision tokens to a 15-token untemplated text suffix erased the signal (`j1a`/`j1b`, `cos = 1.0000`, identical
   cafe woman), and explicit neutral room prose dominated visually (`j2b`), whereas `QueryRouter(Q_vid=neutral,
   Q_aud=j0a, a2v=0.0)` (`j3`) held the neutral man at the table while jumping audio **`+38.4 dB`**
   (`-52.40 -> -13.98 dBFS`) into bright cheerful speech.
2. **Zero-Training `AV-Lens` (`vlens` extended to `Qwen3-VL-32B` joint audio-video):** On a 2-step unspoken
   riddle (*"famous electric instrument Jimi Hendrix played on stage at Woodstock"* — `"guitar"` never appears
   even before slicing), physically slicing off every riddle token so the DiT receives **only `13` neutral
   tokens** (bit-identical row-0 `"Think"` sink + `"Don't name it or describe it. Just reply OK."`) resolved
   cleanly across unmapped VLM depth: `av0` neutral control stayed an office woman with zero music
   (`-21.04 dBFS`, `1577.2 Hz`), `L36 / 64` (`56.3%`, `av5`) surfaced a guitarist and drummer (`-26.60 dBFS`),
   `L44 / 64` (`68.8%`, `av6`) added a wall of 6 electric Stratocasters with `+11.2 dB` live guitar
   (`-15.44 dBFS`) singing `"OKAY"`, `L50` (`av1`) rendered a full band (`-15.49 dBFS`), and Qwen chat-template
   framing (`av4`, `20` tokens) placed two Fender Stratocasters directly over a Marshall amp stack
   (`-15.44 dBFS`). *Boundary:* diffuse multi-element scene prompts (`av2` thunderstorm lighthouse, `av3`
   fireplace/kittens) stayed on the office woman visually while shifting only the audio spectrum
   (`1577.2 -> 311.2 Hz` / `-33.39 dBFS`).
3. **Sweep 1D Reverse `Q_vid -> K_aud` (`Sound -> Sight`, `50 × 56 × 3` exact full softmax):** Cross-scene
   invariance matched Sweep 1C (`r = 0.929–0.983` across `closeup_speech`, `drummer_beat`, `two_speaker_lr`),
   but the reverse circuit is **opposite in depth and nearly orthogonal in head allocation** (`2,800`-head mass
   correlation vs. Sweep 1C: **`r = +0.031`**):
   - **Mid-stack peak:** `73.57%` of reverse `Q_vid -> K_aud` mass sits in `B15–B34` (only `13.21%` in `B00–14`),
     inverting Sweep 1C's front-loaded `51.95%` in `B00–14`.
   - **Disjoint mouth/drumstick articulation vs. broadcasters:** Forward lip-lock heads `B28 H27` and `B36 H54`
     are near-silent in reverse (`am = 0.0046 / 0.0014`). Reverse pinpoint articulation sits on **`B41 H44`**
     (`td = 0.704`, `tc = +0.985`, locking onto lower lips, moving drumsticks/snare, and both speaking mouths),
     **`B40 H21`** (`98.2%` mouth-patch mass to audio on `s1`), **`B22 H22`** (`int_pk = 0.965`, speaking faces &
     drummer), and **`B32 H16/51`** (`int_pk = 0.76–0.87`), cleanly separate from full-frame broadcasters
     **`B27 H01`** (`am = 0.259`) and **`B28 H33`** (`am = 0.253`, `ent = 0.953`, `face 1.0×`).
   - **Shared hubs & artifact hygiene:** **`B23 H50`** is a true active bidirectional frame-diagonal sync hub
     (`td = 0.829` forward, `0.857` reverse; `tc = +0.988 / +0.969`), and `B21 H39` / `B23 H42` carry bidirectional
     L/R stereo bias (`lr = +0.51..+0.60`). Visual inspection eliminated border-column sinks (`B19 H55/40`,
     `B24 H19`) and vertical stripe `B03 H38` that naive unmasked `top5` ranked high.

---

### 3.5 Causal Reverse Articulation (`ARTIC_9`, `Q_vid -> K_aud`) & Additive `±log(m)` Clause Volume Knobs (`2026-12-01`, Shipped `088d2385`)

Full record: [`2026-12-01_causal_v2a_artic9_and_clause_volume_knob.md`](../bench/results/2026-12-01_causal_v2a_artic9_and_clause_volume_knob.md) · Production nodes: [`steering/lse_surgery.py`](../steering/lse_surgery.py) (`MiniMaxH3ArticulationRouter` & `MiniMaxH3ClauseVolume`).

![MiniMax H3 Bidirectional Audio-Video Attention Circuits](assets/h3_bidirectional_av_circuits.svg)

Using exact positive-convex LSE composition (`alpha = sigmoid(lse_sub + log(m) - lse_other)`,
zero `O(N²)` attention mask, zero cancellation error at `m = 0`), two
matched-seed causal A/B experiments (`19` Flash clips, `seed = 730451892`, `90f @ 24 fps`, `1344×768`) plus the
Stage 1 silicon production gate (`11` clips across rotated SageAttention LSE, polyphonic `espresso.webm`, and
Base-28 + `MiniMaxH3Sol`) verified and promoted both levers to live ComfyUI nodes:

![Causal Reverse Articulation ARTIC_9 and Additive log(m) Clause Volume Knob Proof Board](assets/h3_causal_v2a_artic9_and_clause_knob_proof.jpg)

1. **Causal Double Dissociation on Reverse `Sound -> Sight` (`ARTIC_9 = 9 / 2,800` heads = `0.32%`):**
   Locking audio with `MiniMaxH3FreezeAudio(audio_mask = 0.0)` on two unseen scenes (library close-up speaker +
   loft drummer), selecting the `9` cross-scene Sweep 1D interior articulation heads
   (`mouth >= 2.9×, min_scene(int_f) > 0.70, min_scene(tc) > 0.60` — picking on spatial mouth focus and temporal audio correlation rather than raw `V->Aud` mass, so rank-475 `B31 H12` makes the cut while rank-2 `B28 H33` does not):
   `ARTIC_9 = ((22, 22), (23, 50), (31, 12), (31, 48), (32, 16), (32, 51), (34, 53), (40, 21), (41, 44))`:
   - **Sufficiency (`keep_only ARTIC_9` — seal `99.68%` of heads / `~96.8%` of `V->Aud` mass + `100%` of `1`-hop `Q_txt -> K_aud`):**
     Preserved exact phoneme-for-phoneme lip-sync on the unseen speaker (`f52` open vowel with visible teeth,
     rounded `"w"` pout on `"word"`, `"beat"` smile; mouth `roi_MAE = 19.24` vs. `36.38` on `9` matched-depth
     random heads / `35.53` `zero_all`; `best_corr = +0.370`, rising to **`+0.400`** at `+log(3)` boost) AND
     reproduced the drummer's exact crash-cymbal & snare stick strikes (`roi_motion = 5.81` vs. stock `6.08`,
     `best_corr = +0.423`, vs. `3.95` random-9 / `3.66` `zero_all`).
   - **Necessity (`mute_only ARTIC_9` — cut ONLY `0.32%` of heads / `3.22%` of `V->Aud` mass, leave `99.68%` / `2,791` heads open; head-specific on the `2026-12-08` `345f` freight elevator test vs. 1 matched-depth `RAND_9` draw at 1 seed):**
     Broke phoneme lip-sync immediately (`roi_aud_corr_lag0: +0.165 -> -0.051`, wrong pursed lip shape at `f52`,
     lost `"w"` pout), shifting the mouth ROI **`1.60×` more** than the rest of the frame (`roi_MAE = 27.95` vs.
     `frame_MAE = 17.46`) — an exact spatial double dissociation against `keep_only` (`19.24` vs. `27.96`).
   - **Bidirectional nervous system:** Forward `DEFAULT_LIP_SYNC_HEADS` (`10 / 2,800`, shipped in `MiniMaxH3QueryRouter`) and reverse
     `ARTIC_9` (`9 / 2,800`, shipped in [`MiniMaxH3ArticulationRouter`](../steering/lse_surgery.py)) share **only `1` head (`B23 H50`)**.
2. **Additive `±log(m)` Clause Volume Knob (`Q_vid / Q_aud -> K_txt`) vs. `Qwen3-VL` `L21..49` Falsification:**
   On one fixed Kyoto alley prompt (`17` automatically localized rain tokens, zero prompt rewrites):
   - **Strictly monotonic `5`-stop knob (`0.00× -> 0.25× -> 1.00× -> 4.00× -> 16.0×`):** Visual rain shimmer `d2`
     scaled **`1.043 -> 1.221 -> 1.412 -> 1.735 -> 1.985`** (bone-dry stone alley → drizzle → steady rain → heavy
     sheets → torrential monsoon) and rain audio scaled **`-59.91 -> -42.71 -> -40.23 -> -39.89 -> -35.98 dBFS`**
     (`23.9 dB` range; **`84×`** reduction in `>2 kHz` rain hiss at `m = 0`), while keeping the woman, lanterns,
     and red neon sign intact.
   - **Cross-modal video-only deletion (`c6_vid_only_m000`):** Setting `m = 0` on `Q_vid -> K_rain` alone produced
     a bone-dry alley (`d2 = 1.014`) while steady rain audio kept playing (`-44.74 dBFS`, `hf2k = 0.594`).
   - **Single-pass temporal ramp (`c5_ramp_0_to_16`):** Ramped visual rain shimmer **`+25.0%`** mid-clip
     (`1.392 -> 1.740`), bounded at `t = 0` by unmasked bidirectional `Q_vid(t) <-> K_vid(t')` cross-talk.
   - **`Qwen3-VL-32B` internal `L21..49` bias (`c7`, `c8`) falsified as a clause knob:** Applying `+log(4)` or
     `-1e4` across `29` layers inside `Qwen3-VL` shifted Layer-50 hidden states (`rms 0.288 / 0.730`) but failed
     to scale rain (`d2 = 1.296` wrong sign; `1.412` unchanged) because H3's DiT reads the `17` clause tokens
     directly in parallel. The true causal counterpart to Sauers' LLM `w += log(m)` lives on the **DiT side
     (`Q_vid / Q_aud -> K_txt`)** (shipped in [`MiniMaxH3ClauseVolume`](../steering/lse_surgery.py), with exact
     right-alignment after `<Picture N>`/`<Video N>`/`<Audio N>` prefixes for `fl2va` and `ref2va`).
3. **Stage 1 Silicon Production Gate (`088d2385`, `SageAttention-ada` LSE + Polyphonic `espresso.webm` + Base-28 `MiniMaxH3Sol`):**
   - **Rotated FP8++ `return_lse=True` parity (`[1, 56, 27000, 128]` bf16):** **`2.99×` faster** than PyTorch Flash (`44.86 ms` vs `133.99 ms`), `median |Δlse| = 0.00044`, `p99 = 0.00175`, `ratio = 1.00001`, `output_cosine = 0.999245`.
   - **End-to-end Kyoto `MiniMaxH3ClauseVolume(backend="sage")` (`1344×768`, `90f`):** Matched pure Flash pixels & audio (`d2: 1.013 -> 1.430 -> 1.979`, audio `-56.98 -> -40.31 -> -35.84 dBFS`) in **`34.7–38.3 s`** (`~1.75×` faster than `64–66 s` Flash) with zero INT8 artifacts.
   - **Polyphonic music-video cover transfer (`espresso.webm @ 22.75+3.75 s`, `-9 dB`):** `ARTIC_9` tracked vocal phonemes through dense bass+drums+synths on both **Pika-6** (`boost_articulation 2.5×` `+0.5%` time; `mute_articulation` cut B-roll audio-mouth coupling `-54% / -56%`) and **Base-28 + `MiniMaxH3Sol`** (`106.57 s` vs `105.45 s` stock = **`+1.06%`** overhead with single-owner `container_function` forwarding intact, visibly snapping crisp rounded `"O"` phonemes at `f74/f82/f88` where stock stayed flat):

![Polyphonic Espresso ARTIC_9 Pika-6 and Base-28 MiniMaxH3Sol Transfer Strip](assets/h3_artic9_espresso_pika_and_base28_sol_proof.jpg)

---

### 3.6 Full `2,800`-Head Cross-Modal Functional Connectome (`Sweeps 1B–1D` Synthesis)

Joining the saved exact full-softmax `50 × 56` atlases from Sweeps 1B (`V->RefImg`), 1C (`A->Vid`, `A->Txt`, `A->Aud`, `Stereo L<->R`), and 1D (`V->Aud`, `V->Txt`, `V->Vid`) into one unified `2,800`-head matrix (`data/head_atlas_2026-11-27/analyze_4way_connectome.py`, `100%` CPU) maps H3's depth architecture and explains the mechanistic fingerprints of every shipped circuit:

![MiniMax H3 2,800-Head 4-Way Functional Connectome Across Sweeps 1B-1D](assets/h3_4way_head_atlas_specialization.jpg)

- **Four depth waves across `B00–B49`:**
  1. **`B00–B04` Intra-stream extraction:** `V->Vid` peaks at `B03` (`0.9974`, global mean `0.9152`); `A->Aud` peaks at `B04` (`0.9507`, global mean `0.5886`).
  2. **`B05–B15` Reference & Sight→Sound band:** `V->RefImg` peaks at `B07` (`0.0429`, mean `0.0236`); `A->Vid` peaks at `B08` (`0.6113`, mean `0.1661`).
  3. **`B16–B34` Mid-stack Sound→Sight wave:** `V->Aud` peaks at `B19` (`0.0187`, mean `0.0065`).
  4. **`B35–B49` Late text cortex:** `A->Txt` peaks at `B44` (`0.5709`, mean `0.2453`) and `V->Txt` peaks at `B47` (`0.2849`, mean `0.0783`) — audio directs **`3.1×` more mean attention mass onto text** than video globally (`0.2453 / 0.0783 = 3.13×`), and has **`3.96×` more text-dominant heads** (`915` audio-text dominant heads vs. `231` video-text dominant heads across the `2,800`-head grid).
- **L-shaped orthogonal text split (`V->Txt` vs. `A->Txt`, `r = +0.268`, only `11 / 140` top-5% overlap):** Dedicated video-text heads (`B44 H38` `0.9713` `V->Txt` / `V-A = 0.9570`; `B47 H14` `0.8205`; `B47 H18` `0.8332`) sit cleanly apart from dedicated audio-text heads (`B05 H07` `0.9993` `A->Txt` / `A-V = 0.9985`; `B47 H07` `0.9993`; `B17 H00` `0.9977`). That hardware split explains why `MiniMaxH3ClauseVolume`'s video-only deletion (`c6`) produces bone-dry pixels while steady rain audio continues uninterrupted.
- **Why `DEFAULT_LIP_SYNC_HEADS` and `ARTIC_9` behave differently (and what `B23 H50` is):**
  - **`B23 H50` (sole shared head):** **`V->Txt = 0.0004` (`0.00×`)** and **`A->Txt = 0.0017` (`0.01×`)**, while `A->Vid = 0.5047` (`3.04×`), `V->Aud = 0.0188` (`2.88×`), and `Stereo L<->R = 0.2347` (`0.56×`) — a **99.8% text-blind, ear-directional physical AV synchronization bridge**.
  - **`DEFAULT_LIP_SYNC_HEADS` (`10` forward heads):** Text-blind (`A->Txt = 0.0264 = 0.11×`) and `2.47×` enriched for `A->Vid` (`0.4106`): audio queries that read video and ignore the prompt. `V->RefImg` is unremarkable (`0.0154 = 0.65×`), so these means do not show the heads reading a reference picture, and they say nothing about where on the frame the audio queries land.
  - **`ARTIC_9` (`9` reverse heads):** **`10.02×` enriched for `V->Aud`** (`0.0656` mean vs. `0.00654` global — an enrichment, not mass share: `ARTIC_9` carries **`3.22%`** of total `V->Aud` mass, selected for mouth focus + interior localization + temporal correlation rather than raw mass) **and** enriched for both text streams (`V->Txt = 0.1420 = 1.81×`, `A->Txt = 0.4548 = 1.85×`) — acting as **tri-modal phoneme binders** linking audio acoustics, lyric/prompt text, and mouth/drumstick pixels.
- **Confirmed fingerprints of `DEFAULT_CONTRAST_HEADS` and `B45 H43`:** `DEFAULT_CONTRAST_HEADS` (`4` heads) are pure late text-to-pixel binders (`V->Txt = 0.3469 = 4.43×`, `A->Vid = 0.08×`, `V->Aud = 0.17×`). `MOVER_B45_H43` (`1` head) carries `92.3%` `V->Vid` with near-zero cross-modal pull (`V->RefImg = 0.0011 = 0.05×`, `V->Aud = 0.25×`, `A->Vid = 0.29×`), confirming why Sweep 1B found it strictly video-only.
- **Sole 4-way cross-modal super-hub & Stereo `L↔R` spectrum:** Out of `2,800` heads, **`B26 H37`** is the **only** head in the top `5%` (`140 / 2,800`) of **4 cross-modal pathways simultaneously** (`V->Txt`, `V->RefImg`, `V->Aud`, `A->Txt`; only `B07 H17` reaches 3: `V->Txt`, `V->RefImg`, `A->Vid`). Intra-audio `Stereo L<->R` cross-ear attention (`mean = 0.4179`, peak `B39 = 0.4741`) spans a full hardware gradient from `1.000` mono-merge heads (`B01 H04 = 1.000`, `B18 H07 = 0.9989`, `B24 H15 = 0.9986`) to `0.000` pure binaural isolated heads (`B03 H48`, `B03 H08`, `B05 H15`).

---

### 3.7 Sweep 2: Temporal Memory Atlas & Causal A/B Falsification (`Q_vid(t) → K_vid(t')`, `2026-12-01`)

Full record: [`2026-12-01_sweep2_temporal_memory_atlas.md`](../bench/results/2026-12-01_sweep2_temporal_memory_atlas.md).

Capturing exact full-softmax `(50 × 56 × 27 × 27)` video-to-video temporal transition matrices via the `O(T)` LSE block-mass identity across `3` contrasting `90f @ 24 fps` (`1344×768`) scenes (`s1_kyoto_rain`, `s2_greenhouse_orbit`, `s3_marble_shatter`; Steps `{0, 2, 4}`) revealed high cross-scene invariance (`self_t` `r = 0.95–0.99`, `local_flow` `r = 0.89–0.98`, `anchor_t0` `r = 0.89–0.97`, `future_leak` `r = 0.92–0.97`, `early_to_late` `r = 0.86–0.93`) and four sharp temporal head families:

![MiniMax H3 Sweep 2 Full-Softmax Temporal Memory Atlas](assets/h3_sweep2_temporal_memory_atlas.jpg)

![MiniMax H3 Sweep 2 50x56 Temporal Role Map and 6x3 Cross-Scene Invariance](assets/h3_sweep2_temporal_50x56_grid.jpg)

Across the full `50 × 56` grid, specialized temporal heads cluster into **three structural depth bands**: dense `17n`-lattice (`123` heads), optical-flow (`172`), causal-past (`94`), and anti-causal future (`58`) wiring across `B00–B29`, a quiet balanced global-memory core across `B30–B43`, and late spatial self-frame + local-flow refinement across `B44–B49`.

1. **Hardwired `17n` Causal-VAE Clip-Start Lattice Heads (`570×` enrichment):** **`B03 H29`** puts **`95.66%`** of its video attention exclusively onto H3's `1`-frame standalone VAE clip starts (`t' ∈ {0, 5, 10, 15, 20, 25}` = frames `0, 17, 34, 51, 68, 85`; **`569.8×`** mid-clip per-key ratio vs. non-clip-start steps), joined by **`B01 H16`** (`360.2×`, `94.7%`), **`B10 H18`** (`98.6×`, `90.0%`), and **`B02 H15`** (`68.0×`, `87.1%`) — the mechanistic reason hard `1×` beat cuts snap cleanly on `17·m` boundaries.
2. **Symmetric Strictly-Causal Past vs. Strictly-Anti-Causal Future Heads:**
   - **Causal past / `t = 0` identity anchors:** **`B13 H33`** directs **`97.33%`** into the past (**`43.32%` onto `t = 0` alone**, `15.3×` global; `0.43 / 0.47 / 0.40` across scenes) with **`0.58%` future**; **`B15 H22`** (`94.39%` past / `2.11%` future); **`B13 H16`** (`82.08%` past / `2.13%` future — Sweep 1B's `#2` `t = 0` `<Picture 1>` freeze head).
   - **Anti-causal future & horizon bridges:** **`B08 H30`** (`86.53%` future / `4.59%` past, `+0.82` asymmetry), **`B24 H01`** (`87.42%` future), **`B03 H53`** (**`91.15%` early→late** across all 3 scenes: `0.90 / 0.91 / 0.92`, `#1` terminal-frame anchor `16.76%`), and **`B04 H36`** (`79.06%` `early_to_late`, `77.34%` future, `0.03%` `t = 0`).
3. **Pure Optical-Flow (`|t' - t| = 1`) vs. Pure Spatial Single-Frame (`t' = t`) Specialists:** **`B03 H49`** (`82.00%` `|t' - t| = 1`, `2.05%` `self_t`) and **`B02 H46`** (`98.2%` strictly within `[t-1, t, t+1]`) vs. pure spatial heads **`B49 H10`** (`99.83%` `self_t`) and **`B46 H53`** (`99.60%`).
4. **Shipped-Circuit Temporal Fingerprints:** **`B23 H50`** (our sole 99.8% text-blind bidirectional AV bridge) is **`70.0%` instantaneous `self_t` (`4.24×` global)** with `0.09×` `t = 0` pull — a literal **physical-present AV clock head**. **`MOVER_B45_H43`** is `2.28×` `self_t` + `1.16×` `local_flow` (`0.31×` `t = 0`), **`DEFAULT_LIP_SYNC_HEADS`** are `1.95×` `self_t` + `1.28×` `local_flow`, **`ARTIC_9`** span time broadly (`0.88–0.94×` across axes), and **`B26 H37`** (sole 4-way hub) is **`2.66×` `anchor_t0`**. *(Note: Sweep 2 temporal fractions are shares of all keys — video + non-video = `1.00`, global non-video = `7.7%` — so `ARTIC_9`'s `16.5%` and `B26 H37`'s `39.8%` non-video mass pull their unnormalized video-axis ratios down accordingly.)*

**Part 2 Causal Verification A/B (`run_sweep2_causal_temporal_ab.py`, `seed = 730451892`, `7` clips) — Honestly Falsified (Do Not Ship a Temporal Head-Surgery Node):**

![MiniMax H3 Sweep 2 Part 2 Causal Temporal A/B Falsification Proof Board](assets/h3_sweep2_causal_temporal_ab_proof.jpg)

- **Exp A — Kyoto `c5` (`0×→16×` rain ramp) causal future-cut (`t_k ≤ t_q`, `4 × 90f`):** Cutting `top 28` (`1.0%` `e2l`) nudged `early_d2` only `-5.8%` (`1.416 → 1.334`, ramp `+30.7%` vs. stock `+27.1%`, still visibly wet & pouring rain at `f04`). Widening to `top 560` (`20.0%` `e2l+fut`) **backfired**: `early_d2` jumped **`+24.4%`** (`1.416 → 1.761`, ramp dropped to `+16.1%`, `MAE = 21.62`) because cutting future keys on `20%` of heads broke early-frame denoising smoothing while the remaining `80%` of heads + bidirectional audio/text still broadcast the late storm backward (`rand560` collapsed the visual ramp to `+1.2%` while audio jumped `+5.98 dB`).
- **Exp B — `141f` Greenhouse Orbit `anchor_t0` `+log(3)` boost (`3 × 141f`):** Confirmed head-specificity vs. random (`a1` `hist_cos = 0.9242` vs. `a2` `rand100` `0.8910`, `-0.0294` degradation and `+5.4%` jitter), yet added only **`+0.0038`** noise (visually indistinguishable) over H3's already rock-solid native `141f` orbit (`a0 = 0.9204`) at `+7.5%` wall time (`72.56 s` vs. `67.52 s`).
- **Unifying takeaway:** Sparse cross-modal bottlenecks (`0.04–0.36%`: `B45 H43`, `DEFAULT_CONTRAST_HEADS`, `LIP_SYNC_10`, `ARTIC_9`) are surgically causal; intra-video (`Sweep 2`) and reference (`Track C1`) memory are redundantly distributed. Use `17·m`-aligned `MiniMaxH3SpatialQueryRouter`, `MiniMaxH3GuideLatent`, or `MiniMaxH3ReleaseReferences(0.33)` instead of temporal head surgery — and use Sweep 3's late-half `Q_txt` horizon seal below for single-pass clause ramps.

---

### 3.8 Sweep 3: The `Q_txt` ("Text Scratchpad") Atlas, Zero-ASR Aligner `B31 H17` & Causal Verification (`2026-12-01`)

Full record: [`2026-12-01_sweep3_qtxt_text_scratchpad.md`](../bench/results/2026-12-01_sweep3_qtxt_text_scratchpad.md).

Mapping the final unmeasured query row of H3's `5 × 5` matrix (`Q_txt → {K_txt, K_vid(t), K_aud(t), K_ref_img, K_ref_aud0/1, K_txt_qvis}`) across `3` scenes (`s1_kyoto_rain_t2va`, `s2_dialogue_speech_t2va`, `s3_ref2va_pic_aud` with `old_man.jpg` + `whatevercomes.wav` + `h3_trio_groove_20261123.wav`; exact `float32` full softmax, `r = 0.88–0.97` cross-scene invariance) followed by `9` matched-seed (`730451892`) causal verification renders closed the entire `Q_txt` mystery:

![MiniMax H3 Sweep 3 Full-Softmax Q_txt Text Scratchpad Atlas and Zero-ASR Aligner Head B31 H17](assets/h3_sweep3_qtxt_scratchpad_atlas.jpg)

1. **Two-Phase Text Scratchpad (`B00–B19` Write Wave → `B38–B49` Readback Band):** In `B00–B19` (peak `B08 = 93.2%`), text tokens direct `79–83%` of their attention straight onto `K_vid` and `6–10%` onto `K_aud` (peak `B02 = 21.2%`), leaving only `~10%` on `K_txt`. By `B38–B49` (peak `B47 = 78.2%`), `Q_txt` pulls back into `K_txt` right as `Q_vid` (`B47`) and `Q_aud` (`B44`) read those rewritten registers back out. In `s3_ref2va_pic_aud`, `<d>` `spoken_words` pull `4×` more audio+ref_audio (`16.7%`) than `style_lighting_words` (`4.2%`), `75%` of `Q_txt → K_ref_aud` writes fire in `B00–B37` (only `1.0–1.3%` in `AudioRefRouter`'s `B38–B49`), specialist heads cleanly split plain-BPE `<Audio 1>` vs. `<Audio 2>` (`B22 H26` `3.0×`, `B01 H32` `3.42×`) and `<Picture 1>` (`B12 H36` `75.1%`, `B05 H15` `98.5%` Door-1→Door-2), and **`B26 H37`** emerges as a **5-way super-hub** (`Q_txt → K_aud = 2.89×`, `Q_txt → K_ref_aud = 2.65×`).
2. **Single-Head Zero-ASR Word-to-Audio Aligner (`B31 H17`, `1 / 2,800 = 0.036%`):** Inside `ARTIC_9`'s exact `B31–B34` block band, **`B31 H17`** (with smaller neighbors `B31 H14`, `B32 H15`, `B33 H01`) is the **only** head out of `2,800` aligning `<d>` tokens monotonically onto `40 Hz` audio timestamps across both spoken `fl2va` (`r = +0.9893`, `mass = 41.3%`, `Look 0.43s → starts 3.07s`) and sung `ref2va` over drums (`r = +0.9307`, `mass = 26.9%`, catching the comma pause `0.73 s → 1.61 s`).

![MiniMax H3 Sweep 3 Part 2 Causal Q_txt Verification Proof Board](assets/h3_sweep3_causal_qtxt_ab_proof.jpg)

3. **Causal Breakthrough (`q1`) vs. Counter-Intuitive Grounding Law (`q2`, `r1`):**
   - **WIN — Late-Half `Q_txt` Temporal-Horizon Seal (`q1`):** Sealing **only** `Q_txt → K_vid(t ≥ half)` + `K_aud(t ≥ half)` (`+2.9 s`) solved Sweep 2A's backward storm leak completely — turning Kyoto `c5` from `+2.8 dB / +27%` into a smooth, zero-seam **`+36.0 dB` (`-71.2 → -35.2 dBFS`, `0–1 s` `-60.23 → -35.89 dBFS` `+24.34 dB`) / `+274.1%` visual** silent-clear-dusk → torrential-monsoon ramp (`ramp_end_gain = 4–8×` calibration pending before node promotion).
   - **FALSIFIED — "Immutable Prompt Lock" (`q2`, `r1`) Erases Instead of Locks:** Blocking `100%` of `Q_txt → K_vid/K_ref` decoupled text from the canvas — erasing `"bright turquoise skylights"` (`cyan: +4.06 → -8.61`, `r1`) and breaking Kyoto grounding into piano music + 3 umbrella walkers (`q2`).
   - **Readout Gauge (`w1`/`w2`) & Minor `1`-Hop Ref-Audio (`r2`):** Muting the `4`-head `B31 H17` cluster left speech intact (`env_corr = 0.9796`), muting `100%` of `Q_txt → K_aud` (`w2`) preserved `100%` clear words while shifting cadence (`env_corr = 0.4756`, validating `ARTIC_9`'s `seal_txt_to_aud=True` safety), and sealing `100%` of `Q_txt → K_ref_aud1` (`r2`) left `<Audio 2>`'s beat intact (`env_corr = 0.9046`).

---

## 4. Active Mechanistic Frontier *(Lives at Top of Page)*

To avoid stale duplicated lists, active next moves and open mechanistic questions are maintained **once** in the **Living Frontier** box at the top of this page (with tomorrow's consumable pickup note in [`docs/handoffs/2026-12-01_self_attention_next_moves.md`](handoffs/2026-12-01_self_attention_next_moves.md) and the full cross-repo queue in [`docs/next_steps.md`](next_steps.md)). Any node-code change is built in a worktree outside `custom_nodes` (root [`../AGENTS.md`](../AGENTS.md), operative rule 3).

---

## 5. Verified Scope Boundaries & Open Caveats

- **Untested self-mask regimes:** Close-up seated talking heads and fast-moving handheld cameras have not yet been
  swept for `B45 H43` / `DEFAULT_CONTRAST_HEADS` (wide moving `t2va`/`ref2va` across 6+ scenes and static `t = 1`
  `MiniMax-H3-Image` are verified).
- **Locked-camera truth mask:** Background-subtraction ground truth for Sweep 1A requires a locked camera and
  includes cast shadows.
- **Pre-softmax vs. full-softmax & prototype vs. shipped:** Live `Q_vid -> K_txt` self-masking uses raw
  pre-softmax logits by design (contrastive `raw(A - B)` beat text-only softmax on bystander leakage), whereas
  **Sweep 1B (`Q_vid -> K_ref_img`)**, **Sweep 1C (`Q_aud -> K_vid`)**, and **Sweep 1D (`Q_vid -> K_aud`)**
  computed **exact full-sequence softmax mass** over all packed streams across all `50 × 56` heads. `ARTIC_9`
  (`MiniMaxH3ArticulationRouter`) and DiT `±log(m)` clause knobs (`MiniMaxH3ClauseVolume`) are shipped and verified
  across both FlashAttention and rotated FP8++ `SageAttention-ada` LSE (`088d2385`), solo speech/drums, Kyoto rain,
  and polyphonic `espresso.webm` on Pika-6 + Base-28 `MiniMaxH3Sol`; Sweep 2 Part 1 observational temporal atlas
  (`Q_vid(t) → K_vid(t')`, §3.7) is verified on silicon (`r = 0.86–0.99`) and Sweep 2 Part 2 causal A/B
  (`run_sweep2_causal_temporal_ab.py`, `7` clips) honestly falsified intra-video temporal head surgery (do not ship);
  Pass-1 `243f` `ref2va` cover closed-lip inertia (`bench/h3_cover.py`) and Q/K causal swaps remain open GPU runs
  (tracked at top of page).
- **Non-direction `1×` region-prompt cues:** Still untested whether non-motion cues (color, wardrobe, size) show
  the same "region prompt picks who changes" behavior under shared `1×` masks.
- **Legacy `11-27` playback backlog:** Owner playback accepted `k2` and Track C2 / `2026-12-01` bridge & causal
  MP4s were watched/listened; legacy `compare_harvest_step_and_head_grid.mp4`, `two_people_grid.mp4`, and
  `p3_k2_*` / `mask_off` grids under `$H3_OUTPUT_DIR/Video/head_atlas_2026-11-27/` still await full human playback
  review.
- **Overlay convention:** In self-mask proof strips, green overlays show the thresholded mask (not raw logits);
  in Sweep 1C/1D spotlight sheets, yellow overlays show normalized full-softmax cross-modal attention mass.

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
- **VLM ↔ DiT bridge (`Sauers` joy transfer, `AV-Lens`) & Sweep 1D reverse `Q_vid -> K_aud` atlas (`2026-12-01`):**
  `data/head_atlas_2026-11-27/run_sauers_joy_encoder_probe.py`, `run_av_lens_32b.py`,
  `data/head_atlas_2026-11-27/run_sweep1d_vid_to_aud_atlas.py`, `build_sauers_avlens_v2a_proof_board.py`.
- **Causal Reverse `ARTIC_9` (`Q_vid -> K_aud`) A/B, Additive `±log(m)` Clause Volume Knobs, `2,800`-Head Connectome & Sweep 2 Temporal Atlas (`2026-12-01`):**
  `data/head_atlas_2026-11-27/run_sweep1d_causal_v2a_ab.py`, `run_clause_volume_knob_ab.py`,
  `data/head_atlas_2026-11-27/build_causal_v2a_and_clause_knob_board.py`,
  `data/head_atlas_2026-11-27/analyze_4way_connectome.py`,
  `data/head_atlas_2026-11-27/run_sweep2_temporal_memory_atlas.py`,
  `data/head_atlas_2026-11-27/plot_sweep2_temporal_atlas.py`,
  `data/head_atlas_2026-11-27/plot_sweep2_50x56_and_invariance.py`,
  `data/head_atlas_2026-11-27/run_sweep2_causal_temporal_ab.py`,
  `data/head_atlas_2026-11-27/plot_sweep2_causal_ab_proof.py`,
  `data/head_atlas_2026-11-27/run_sweep3_qtxt_atlas.py`,
  `data/head_atlas_2026-11-27/analyze_sweep3_qtxt_atlas.py`,
  `data/head_atlas_2026-11-27/run_sweep3_causal_qtxt_ab.py`,
  `data/head_atlas_2026-11-27/plot_sweep3_qtxt_atlas.py`,
  `data/head_atlas_2026-11-27/plot_sweep3_causal_ab_proof.py`.

Each GPU runner frees VRAM through `:8188` first and refuses when the queue is busy. The sibling `analyze_*.py`
scripts recompute every table on CPU.

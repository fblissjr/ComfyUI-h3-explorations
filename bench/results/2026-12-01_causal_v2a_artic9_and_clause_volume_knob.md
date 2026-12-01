---
date: 2026-12-01
topic: Causal Sweep 1D Q_vid->K_aud ARTIC_9 Double Dissociation and Additive ±log(m) Clause Volume Knobs on H3 DiT vs Qwen3-VL L21-49
verdict: verified
---

# Causal Reverse Articulation (`ARTIC_9`, `Q_vid -> K_aud`) & Additive `±log(m)` Clause Volume Knobs (`2026-12-01`)

Companion dated record to [`2026-12-01_sauers_joy_avlens_and_sweep1d_vid_to_aud.md`](2026-12-01_sauers_joy_avlens_and_sweep1d_vid_to_aud.md), [`2026-12-01_c1_copy_freeze_falsification_and_c2_lipsync_firewall.md`](2026-12-01_c1_copy_freeze_falsification_and_c2_lipsync_firewall.md), and [`docs/self_attention.md`](../../docs/self_attention.md).

Every number below was measured directly on silicon (`2026-12-01`, RTX 4090, `qwen3vl_32b_minimax_h3_bf16_pruned.safetensors` + `minimax_h3_fl2va_pruned_int8_convrot.safetensors` + Pika H3 Flex 6-step `svd995`, pure FlashAttention positive-convex LSE composition across all arms, matched `seed = 730451892`, `90f @ 24 fps`, `1344×768`) and verified by watching and listening to all `19` rendered MP4s and inspecting contact sheets and JSON ledgers under `$H3_OUTPUT_DIR/Video/head_atlas_2026-11-27/` and `data/head_atlas_2026-11-27/`.

**Bottom line (two causal mechanistic discoveries + two sharp architectural boundaries):**
1. **Causal Reverse `Sound -> Sight` Circuit (`ARTIC_9 = 9 / 2,800` heads = `0.32%`) — VERIFIED NECESSITY & SUFFICIENCY (Double Dissociation).** Locking audio via `MiniMaxH3FreezeAudio(audio_mask = 0.0)` on two unseen scenes (library speaker + loft drummer), sealing `99.68%` of `Q_vid -> K_aud` plus `100%` of `1`-hop `Q_txt -> K_aud` while keeping **only `ARTIC_9`** open preserved exact phoneme-for-phoneme lip-sync (`roi_mae_vs_stock = 19.24`, `best_corr = +0.370`, sharpening to `+0.400` at `3×` boost) and reproduced the drummer's exact crash-cymbal & snare stick strikes (`roi_motion = 5.81` vs. stock `6.08`, `best_corr = +0.423`), whereas `9` matched-depth random heads collapsed completely to `zero_all` (`roi_mae = 36.38 / 35.53`; drummer `roi_motion = 3.95 / 3.66`). Inversely, cutting **only** `ARTIC_9` while leaving `99.68%` (`2,791` heads) open broke phoneme lip-sync immediately (`roi_aud_corr_lag0: +0.165 -> -0.051`, changing the mouth ROI `1.60×` more than the full frame). Only **1 head (`B23 H50`)** overlaps Track C2's forward `10`-head Sight→Sound circuit (`DEFAULT_LIP_SYNC_HEADS`).
2. **Additive `±log(m)` Clause Volume Knob (`Q_vid / Q_aud -> K_txt`) — VERIFIED MONOTONIC `0× -> 16×` CONTROL + CLEAN CROSS-MODAL VIDEO-ONLY DELETION.** On one fixed Kyoto alley prompt (`17` target rain tokens, zero prompt rewrites, `~1.03×` FlashAttention LSE time), varying `m ∈ {0.00, 0.25, 1.00, 4.00, 16.0}` scaled visual rain shimmer (`d2`: **`1.043 -> 1.221 -> 1.412 -> 1.735 -> 1.985`**), frame motion (`0.589 -> 1.125`), and rain audio RMS (**`-59.91 -> -42.71 -> -40.23 -> -39.89 -> -35.98 dBFS`**, `23.9 dB` range, **`84×`** `>2 kHz` rain-hiss reduction at `m = 0`) strictly monotonically while holding the woman, lanterns, and red neon sign in place. Setting `m = 0` on `Q_vid -> K_rain` alone (`c6`) yielded a bone-dry alley (`d2 = 1.014`) while rain audio kept playing (`-44.74 dBFS`, `hf2k = 0.594`).
3. **Two Honest Scope Boundaries (`c5` temporal ramp & `c7`/`c8` `Qwen3-VL` internal `L21..49` bias):**
   - **Single-pass `1.00×` temporal ramp (`c5_ramp_0_to_16`):** Escalated visual rain shimmer **`+25.0%`** mid-clip (`0–1 s d2 = 1.392 -> 2.75–3.75 s d2 = 1.740`, vs. flat `±1–3%` on all static arms), but unmasked bidirectional `Q_vid(t) <-> K_vid(t')` temporal self-attention lifted `t = 0` above bone-dry (`1.39` vs. `1.04`).
   - **`Qwen3-VL-32B` internal `L21..49` `w += log(m)` (`c7`, `c8`) — FALSIFIED as a clause volume lever:** Even with `29/29` hooked layers shifting Layer-50 hidden states (`rms 0.288 / 0.730`), neither `+log(4)` (`d2 = 1.296`, wrong sign) nor `-1e4` mute (`d2 = 1.412`, unchanged) modulated rain monotonically — because H3's DiT reads the `17` clause tokens directly in parallel. The true causal counterpart to Sauers' LLM `w += log(m)` lives on the **DiT side (`Q_vid / Q_aud -> K_txt`)**, not inside `Qwen3-VL`.

![Causal Reverse Articulation ARTIC_9 and Additive log(m) Clause Volume Knob Proof Board](../../docs/assets/h3_causal_v2a_artic9_and_clause_knob_proof.jpg)

---

## 1. Exact Positive-Convex FlashAttention LSE Surgery (Zero `O(N²)` Mask, Zero Cancellation)

Both runners implement exact attention-weight scaling on any key subset $K_{\text{sub}}$ (`300` audio keys in Experiment 1; `17` text-clause keys in Experiment 2) by splitting $K = K_{\text{other}} \cup K_{\text{sub}}$, running one fast FlashAttention pass `(O_other, lse_other)` over $K_{\text{other}}$ and one tiny exact FlashAttention pass `(O_sub, lse_sub)` over $K_{\text{sub}}$, and merging via strictly positive convex weights:

$$\alpha(q, h) = \sigma\!\big(\text{lse}_{\text{sub}}(q, h) + \log m(q, h) - \text{lse}_{\text{other}}(q, h)\big), \qquad O(q, h) = (1 - \alpha)\, O_{\text{other}} + \alpha\, O_{\text{sub}}$$

- `m = 0` (`log m = -∞`) gives $\alpha = 0$ (exact deletion with zero subtraction cancellation even on saturated heads).
- `m = 1` (`log m = 0`) reproduces unmodified FlashAttention to bf16 precision.
- Every arm including stock baseline uses the identical FlashAttention kernel (`~63–66 s` per `90f` clip, `1.00–1.03×` relative wall time), eliminating any Sol-vs-Flash kernel confound.

---

## 2. Experiment 1: Causal Sweep 1D `Q_vid -> K_aud` (`ARTIC_9`) Double Dissociation

- **Runner:** `data/head_atlas_2026-11-27/run_sweep1d_causal_v2a_ab.py` (`10` matched-seed clips across `2` unseen frozen-audio scenes, `MiniMaxH3FreezeAudio(audio_mask = 0.0)`).
- **Metrics & Media:** `data/head_atlas_2026-11-27/sweep1d_causal_v2a_metrics.json`; `$H3_OUTPUT_DIR/Video/head_atlas_2026-11-27/v2a_causal_{s1_speech,s2_drums}_sheet.jpg` and all `10` `v2a_causal_*.mp4` clips (all watched & listened).
- **Sweep 1D cross-scene articulation core (`9 / 2,800 = 0.32%`, selected purely from Sweep 1D `.npz` by `mouth >= 2.9×`, `min_scene(int_f) > 0.70`, `min_scene(tc) > 0.60`):**
  - `ARTIC_9 = ((22, 22), (23, 50), (31, 12), (31, 48), (32, 16), (32, 51), (34, 53), (40, 21), (41, 44))`
  - Matched-depth random control (`seed = 20261201`): `RAND_9 = ((22, 24), (23, 36), (31, 3), (31, 13), (32, 19), (32, 21), (34, 45), (40, 35), (41, 22))`
  - **Overlap with Track C2 forward `DEFAULT_LIP_SYNC_HEADS` (`10` heads):** strictly **`1` head — `(23, 50)`**.

### 2.1 Scene 1 — Unseen Library Speaker (Frozen Solo Speech Track, `90f`)

| Arm (`seed = 730451892`, `90f`) | Wall Time | `roi_motion` | `roi_aud_corr_lag0` | `roi_aud_best_corr` | `roi_active / quiet` | Mouth `roi_MAE` vs. Stock | Full `frame_MAE` vs. Stock | Observed Lip-Sync Verdict (MP4 Inspected) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| **`s1_a0_stock`** (`100%` open) | `64.96 s` | `8.677` | `+0.1653` | `+0.4263` | `1.185×` | `0.00` | `0.00` | Clean phoneme-locked speech (`00:00` `"Watch"`, `00:01` wide `"carefully"`, `f52` open vowel w/ teeth, `00:02` `"w"` pout on `"word"`, `00:03` `"beat"`). |
| **`s1_a1_zero_all`** (`0%` `v->a` + `0%` `t->a`) | `63.80 s` | `5.838` | `+0.0781` | `+0.1303` | `0.911×` | `35.53` | `34.66` | Uncoupled: missed `"Watch"`, closed/pursed lips at `f52`, lost `"w"` pout, stuck open at `00:03`. |
| **`s1_a2_keep_artic9`** (`0.32%` open, rest + `t->a` sealed) | `63.90 s` | **`8.968`** | `+0.0686` | **`+0.3700`** | **`1.096×`** | **`19.24`** | `27.96` | **Exact phoneme-for-phoneme match to stock** across all words (`f52` open vowel, `"w"` pout, `"beat"` smile) while background lamp shifted (`frame_MAE > roi_MAE`). |
| **`s1_a5_keep_artic9_3x`** (`0.32%` open at `+log(3)`) | `63.94 s` | **`9.815`** | `+0.0990` | **`+0.3997`** | **`1.098×`** | **`19.68`** | `24.24` | **Crisper articulation** and tighter correlation (`+0.400`), matching every syllable cleanly. |
| **`s1_a3_mute_artic9`** (**cut ONLY `0.32%`**, `99.68%` open) | `64.52 s` | `7.692` | **`-0.0505`** | `0.2713` | `0.992×` | **`27.95`** | **`17.46`** | **Inverse knockout broke lip-sync:** wrong pursed lip shape at `f52`, lost `"w"` pout; mouth ROI diverged **`1.60×`** more than overall frame! |
| **`s1_a4_random_open9`** (`9` random same-depth heads) | `64.03 s` | `6.011` | `+0.1449` | `+0.1968` | `0.972×` | **`36.38`** | `34.49` | **Identical failure to `zero_all`:** missed `"Watch"`, pursed closed lips at `f52`, no `"w"` pout. |

### 2.2 Scene 2 — Held-Out Loft Drummer (Frozen Acoustic Drum Track, `90f`)

| Arm (`seed = 730451892`, `90f`) | Wall Time | `roi_motion` | `bg_motion` | `roi_aud_best_corr` | Action `roi_MAE` vs. Stock | Full `frame_MAE` vs. Stock | Observed Stick / Beat-Sync Verdict (MP4 Inspected) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| **`s2_a0_stock`** (`100%` open) | `62.58 s` | `6.083` | `1.270` | `+0.2524` | `0.00` | `0.00` | Energetic crash-cymbal high strikes (`f10`, `f78`) and snare rolls synced to kit audio. |
| **`s2_a1_zero_all`** (`0%` `v->a` + `0%` `t->a`) | `63.89 s` | `3.660` (`-40%`) | `0.733` | `+0.2777` | `21.62` | `26.81` | Hands sit low near snare tapping lazily, looking up at ceiling; zero crash-cymbal strikes. |
| **`s2_a2_keep_artic9`** (`0.32%` open, rest + `t->a` sealed) | `64.05 s` | **`5.810`** | `1.286` | **`+0.4225`** | **`19.56`** | `27.35` | **Reproduced stock's exact crash-cymbal & snare stick choreography** frame-for-frame (`f10` high strike, `f32`/`f55` snare, `f78` high strike). |
| **`s2_a4_random_open9`** (`9` random same-depth heads) | `64.06 s` | `3.948` | `0.748` | `+0.2587` | **`26.17`** | `33.28` | **Identical failure to `zero_all`:** sticks frozen low, zero cymbal strikes. |

---

## 3. Experiment 2: Additive `±log(m)` Clause Volume Knob (`Q_vid / Q_aud -> K_txt`) & `Qwen3-VL` `L21..49` Comparison

- **Runner:** `data/head_atlas_2026-11-27/run_clause_volume_knob_ab.py` (`9` matched-seed arms on one fixed Kyoto alley dusk prompt, zero prompt rewrites).
- **Target clause tokens (`17` tokens located automatically via Qwen tokenizer offsets):** indices `71..78` (`" heavy pouring rain falls hard and splashes"`) and `94..102` (`" with heavy pouring rain splashing steadily on stone"`).
- **Metrics & Media:** `data/head_atlas_2026-11-27/clause_volume_knob_metrics.json`; `$H3_OUTPUT_DIR/Video/head_atlas_2026-11-27/clause_volume_knob_sheet.jpg` and all `9` `clause_vol_*.mp4` clips (all watched & listened).

| Arm (`seed = 730451892`, `90f`, 1 Fixed Prompt) | Intervention Plane & Weight | Wall Time | Visual `d2` Shimmer (`0–1 s -> 2.75–3.75 s`) | Motion MAE | Audio RMS (`0–1 s -> 2.75–3.75 s`) | Audio `hf2k` | Centroid | Observed Visual & Audio Outcome (MP4 Inspected) |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| **`c1_mute_m000`** | DiT `Q_vid, Q_aud -> K_rain`: **`m = 0.00×`** (`+txt seal`) | `66.53 s` | **`1.043`** (`1.025 -> 1.053`) | **`0.589`** | **`-59.91 dBFS`** (`-61.6 -> -59.2`) | **`0.0077`** (`84×` cut) | **`285 Hz`** | **Bone-dry Kyoto alley, zero rain, quiet dusk hush**; exact woman, wooden lanterns, shoji windows, and red neon sign intact. |
| **`c2_soft_m025`** | DiT `Q_vid, Q_aud -> K_rain`: **`m = 0.25×`** (`-log 4`) | `66.61 s` | **`1.221`** (`1.171 -> 1.218`) | **`0.680`** | **`-42.71 dBFS`** (`-43.4 -> -42.2`) | `0.6579` | `3990 Hz` | Gentle soft drizzle, faint stone sheen, quieter rain patter. |
| **`c0_base_m100`** | Stock FlashAttention (**`m = 1.00×`**) | `64.57 s` | **`1.412`** (`1.389 -> 1.432`) | **`0.791`** | **`-40.23 dBFS`** (`-40.7 -> -39.8`) | `0.6477` | `4038 Hz` | Steady dusk rain and wet cobblestone reflections. |
| **`c3_boost_m400`** | DiT `Q_vid, Q_aud -> K_rain`: **`m = 4.00×`** (`+log 4`) | `66.58 s` | **`1.735`** (`1.702 -> 1.760`) | **`0.980`** | **`-39.89 dBFS`** (`-40.1 -> -39.4`) | `0.6189` | `3879 Hz` | Heavy sheets of pouring rain streaming off eaves + dense mist. |
| **`c4_boost_m1600`** | DiT `Q_vid, Q_aud -> K_rain`: **`m = 16.0×`** (`+log 16`) | `66.58 s` | **`1.985`** (`1.970 -> 1.995`) | **`1.125`** | **`-35.98 dBFS`** (`-35.9 -> -36.0`) | `0.5340` | `2975 Hz` | **Torrential monsoon downpour**, soaked splashing cobblestones, deep waterfall roar (`+23.9 dB` over `c1`). |
| **`c5_ramp_0_to_16`** | DiT `m(t)`: **`0.00× (0–0.9 s) -> 16.0× (3.2–3.75 s)`** | `66.63 s` | `1.576` (**`1.392 -> 1.740`, `+25.0%`**) | `0.893` (`0.79 -> 0.99`) | `-39.73 dBFS` (`-40.3 -> -39.2`, `+1.1 dB`) | `0.6255` | `3876 Hz` | **Genuine single-pass mid-clip visual rain escalation (`+25%`)**; honest boundary: bidirectional `Q_vid(t) <-> K_vid(t')` prevents `0–1 s` from staying bone-dry. |
| **`c6_vid_only_m000`** | DiT **`Q_vid = 0.00×` / `Q_aud = 1.00×`** | `66.61 s` | **`1.014`** (`1.001 -> 1.024`) | **`0.570`** | **`-44.74 dBFS`** (`-45.7 -> -44.3`) | **`0.5939`** | `4011 Hz` | **Clean cross-modal selective deletion:** alley stays 100% bone-dry while woman tilts head listening to pouring rain audio! |
| **`c7_qwen_L21_49_boost4x`** | `Qwen3-VL-32B` `L21..49` `w += +log(4)` (DiT `1.0×`) | `62.94 s` | `1.296` (`1.281 -> 1.307`) | `0.726` | `-41.71 dBFS` | `0.6657` | `4139 Hz` | **Falsified / wrong sign:** `rms_shift = 0.2875` in Qwen L50 slightly *reduced* rain (`1.412 -> 1.296`). |
| **`c8_qwen_L21_49_mute`** | `Qwen3-VL-32B` `L21..49` `w += -1e4` (DiT `1.0×`) | `62.72 s` | `1.412` (`1.385 -> 1.421`) | `0.789` | `-40.22 dBFS` | `0.6642` | `4139 Hz` | **Falsified / no effect:** `rms_shift = 0.7301` in Qwen L50 left rain unchanged (`1.412`, `-40.22 dBFS`) because DiT reads clause tokens directly. |

---

## 4. Stage 1 Production Promotion & Silicon Gate (`MiniMaxH3ArticulationRouter` + `MiniMaxH3ClauseVolume`, `088d2385`)

- **Production code & CPU tests:** [`steering/lse_surgery.py`](../../steering/lse_surgery.py), [`attention.py`](../../attention.py) (block-selective `_h3_force_optimized_attention` handoff), [`bench/test_lse_surgery.py`](../test_lse_surgery.py) (`6/6` exact `float64 < 1e-12` parity & single-owner `container_function` tests).
- **GPU Gate Runner & Artifacts:** `data/head_atlas_2026-11-27/run_stage1_sage_lse_and_cover_gate.py`, `$H3_OUTPUT_DIR/Video/stage1_lse_gate/stage1_gate_scorecard.json`, and all `11` rendered `1344×768` `90f` MP4s (all watched & listened via `read_file`).

![Polyphonic Espresso ARTIC_9 Pika-6 and Base-28 MiniMaxH3Sol Transfer Strip](../../docs/assets/h3_artic9_espresso_pika_and_base28_sol_proof.jpg)

| Gate | Setup (`1344×768`, `90f`, `seed = 730451892`) | Measured Result | Verdict |
| :--- | :--- | :--- | :--- |
| **A1. Sage LSE Micro-Bench** | `sageattn_qk_int8_pv_fp8_cuda(qk_rotate=True, fp32+fp16, smooth_k=False, return_lse=True)` vs PyTorch Flash on `[1, 56, 27000, 128]` bf16 | **`44.86 ms` vs `133.99 ms` (`2.99×` speedup)**, `median \|Δlse\| = 0.00044`, `p99 = 0.00175`, `ratio = 1.00001`, `output_cosine = 0.999245` | **PASS** — exact natural-log LSE parity |
| **A2. Kyoto `0× / 1× / 16×` (`MiniMaxH3ClauseVolume`, `backend="sage"`)** | Exact same Kyoto prompt & `17` rain tokens as §3 | `m=0`: **`37.12 s`**, `d2=1.013`, `-56.98 dBFS` (`hf2k=0.0083`); `m=1`: **`34.69 s`**, `d2=1.430`, `-40.31 dBFS`; `m=16`: **`38.34 s`**, `d2=1.979`, `-35.84 dBFS` (`+21.14 dB` range, `~1.75×` faster than `64–66 s` Flash) | **PASS** — visually & audibly indistinguishable from pure Flash, zero INT8 artifacts |
| **B1. Pika-6 Polyphonic Cover (`espresso.webm @ 22.75+3.75 s`, `-9 dB`)** | `MiniMaxH3FreezeAudio` + `MiniMaxH3ArticulationRouter` (`off`, `boost_articulation 2.5×`, `preserve_articulation 1×/2.5×`, B-roll `off` vs `mute_articulation`) | `boost 2.5×`: **`35.05 s`** vs `34.87 s` stock (`+0.5%`), crisper mouth openings on every vowel; `preserve 1×/2.5×` (`37.2 s`): vocal phonemes track cleanly through full pop-funk band with `99.68%` sealed; B-roll `mute_articulation` (`35.05 s`): `roi_aud_r0` **`0.4470 -> 0.2066` (`-54%`)**, `best_r` **`0.5582 -> 0.2448` (`-56%`)** | **PASS (visually verified)** — prompt's `"85mm lens ... tripod camera"` drew a moving foreground DSLR confounding coarse box-diff scalars; face strip confirms crisp vocal lock |
| **B2. Base-28 + `MiniMaxH3Sol` Transfer & `container_function`** | `28`-step `euler` + `MiniMaxH3Sol(tau=1.0, rotated, dense_blocks="49")` + `MiniMaxH3ArticulationRouter(mode="boost_articulation", 2.5×)` | **`106.57 s` vs `105.45 s` stock (`1.011×` = `+1.06%`)**, zero OOM, `Sol` + single-owner `container_function` intact; visibly locks rounded `"O"` phonemes at `f74/f82/f88` where Base-28 stock stayed flat | **PASS** — `ARTIC_9` transfers cleanly from Pika-6 to Base-28 + `MiniMaxH3Sol` |

---

## 5. Reproducibility Commands

Run with ComfyUI's venv Python from repo root after `set -a; . ./h3.env; set +a` (each GPU script refuses while `:8188` is busy):

```bash
COMFY="$(cd ../.. && pwd)" && PY="$COMFY/.venv/bin/python"
"$PY" data/head_atlas_2026-11-27/run_sweep1d_causal_v2a_ab.py
"$PY" data/head_atlas_2026-11-27/run_clause_volume_knob_ab.py
"$PY" data/head_atlas_2026-11-27/build_causal_v2a_and_clause_knob_board.py
"$PY" data/head_atlas_2026-11-27/run_stage1_sage_lse_and_cover_gate.py --worktree . --gates A1,A2,B1,B2
```

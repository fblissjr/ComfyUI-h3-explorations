---
date: 2026-12-01
topic: End-to-End Input, Geometry, Mask, Router, Attention & Decode Trace + Gap Map for 2-Pass Zero-Prep H3 Covers
status: verified
---

# 2-Pass MiniMax H3 Cover Transformation Trace & Gap Map (`2026-12-01`)

Joint architectural trace (upstream tensor geometry + DiT attention/mask/decode execution) for [`bench/h3_cover.py`](../../bench/h3_cover.py) on the canonical `243f` (`10.125 s @ 24 fps`), `1024x768`, `Pure Base-28` (`unet_ref2va`, `MiniMaxH3Sol`, `comfy kitchen attention`) cover pipeline:

- **`<Picture 1>`, `<Picture 2>`:** `cover_jobs/ctrl_kurt_v2/ref_pic_01.png`, `ref_pic_02.png` (`1440x1080` RGB PNGs)
- **`<Audio 1>` (timbre/style ref):** `unplugged_compressed.mp4` (`44.1 kHz`, `2 ch`, `75.500s + 4.750s`, `RMS -19.6 dBFS`, `Crest 17.3 dB`, `3-8k -15.2 dB` -> `PASS`)
- **`source_audio` / `<Audio 2>` (Pass-1 frozen driver + Pass-2 melody ref):** `espresso.webm` (`48.0 kHz`, `2 ch`, `22.750s + 10.125s`, `RMS -7.6 dBFS`, `Peak +1.41 dBFS`, `Crest 9.0 dB`, `FLAT1-4 0.890`, `3-8k -14.6 dB`, `3,467` samples `>= 0.9999` -> `WARN`)
- **Pass-1 -> Pass-2 carry:** `pass1_video_*.latent` (`[1, 24, 72, 48, 64]`) via `SaveLatent` -> `LoadLatent`

> **Companion files:** [`cross_modal_reinterpretation.md`](../cross_modal_reinterpretation.md) · [`core/h3_audio_rules.md`](../core/h3_audio_rules.md) · [`core/h3_frame_rules.md`](../core/h3_frame_rules.md) · [`query_routing.md`](../query_routing.md) · [`bench/preflight_transform.py`](../../bench/preflight_transform.py)

---

## 1. Stage-by-Stage Input & Tensor Transformations

### 1.1 Shared Stills, Empty Target & Qwen3-VL Conditioning (`Pass 1` & `Pass 2`)

| Stage / Node | Code Owner | Input Shape / Dtype / Rate | Output Shape / Dtype / Rate | Key Transform & Timestep / RoPE Semantics |
| :--- | :--- | :--- | :--- | :--- |
| **`LoadImage`** (`15_p1`, `15_p2`) | Comfy `nodes.py`, [`bench/h3_cover.py`](../../bench/h3_cover.py#L368-L370) | PNG (`1440x1080` RGB) | `[1, 1080, 1440, 3]` `float32` CPU `[0, 1]` | Decoded without crop or resize. |
| **`MiniMaxH3AppendRefImage`** (`50_p1`, `50_p2`) | [`reference_conditioning.py`](../../reference_conditioning.py#L678-L701) | `[1, 1080, 1440, 3]` | Metadata ref record (`RuntimeImageReference`) | Pure Base: `size_policy="max"`, `dit_short_edge=2048`, `allow_upscale=False`, `qwen_view="separate"`, `qwen_short_edge=512`, `use_vae=True`. |
| **`EncodeReferences` (DiT view)** | [`reference_geometry.py`](../../reference_geometry.py#L72-L138), [`reference_conditioning.py`](../../reference_conditioning.py#L524-L536) | `[1, 1080, 1440, 3]` `float32` | `[1, 1088, 1440, 3]` `float32` `[0, 1]` | `scale=min(1.0, 2048/1080)=1.0`; `snap_to_multiple(1080)=1088`. Runs PIL Lanczos `uint8` round-trip (`+8 px` vertical stretch, `+0.74%`). |
| **`EncodeReferences` (Video VAE)** | `comfy/sd.py`, `comfy/ldm/minimax/vae.py` | `[1, 1088, 1440, 3]` `[0, 1]` | `[1, 24, 1, 68, 90]` `float32` normalized | `t == 1` still branch; `(mean - latents_mean)/latents_std`; `1,530` patch rows/pic (`3,060` total). |
| **`EncodeReferences` (Qwen view)** | [`reference_conditioning.py`](../../reference_conditioning.py#L539-L557) | `[1, 1080, 1440, 3]` `float32` | `[1, 512, 672, 3]` `float32` `[0, 1]` | `scale=512/1080=0.47407`; `snap(1440*scale)=672` (`-1.56%` horizontal squeeze), PIL Lanczos `uint8` round-trip. |
| **`EncodeReferences` (Empty AV)** (`132[1]`) | `comfy_extras/nodes_minimax_h3.py:57-65` | `1024x768`, `length=243` | `NestedTensor(zeros([1,24,72,48,64]), zeros([1,32,2,405]))` | `243 = 14*17+5 -> 72` video steps; `round(243/24*40) = 405` audio steps (`39+51m`). |
| **`MiniMaxH3PromptOnReferences`** (`5_w1`) | `comfy/text_encoders/{minimax.py,qwen3vl.py,qwen_vl.py}` | `[1, 512, 672, 3]` x 2 + prompt | `c_crossattn: [1, L_txt, 5120]` + `minimax_token_tags: [L_txt]` `int64` | Qwen2-VL bilinear `F.interpolate((512,672))` + temporal repeat `t=2` -> `2x2` merge (`336` pads/pic; `676` `tag=0` tokens total). `Qwen3-VL-32B` truncated to 50 layers, `final_norm=False`. |
| **`MiniMaxH3.extra_conds`** | `comfy/model_base.py`, `comfy/ldm/minimax/model.py` | `[1, L_txt, 5120]` | `[1, L_txt, 5376]` (`bf16`) + `PackedLayout` | Runs `condition_proj` (`5120->5376`) + 2-layer `TokenRefiner` once before sampler loop; stores `audio_scale = 4.0`. |

### 1.2 Pass 1 Audio Freeze (`espresso.webm` -> `pass1_video.latent` + `pass1_kinematic.mp4`)

| Stage / Node | Code Owner | Input Shape / Rate | Output Shape / Rate | Transform & Timestep / Mask |
| :--- | :--- | :--- | :--- | :--- |
| **`LoadAudio`** (`80_aud`) | `nodes_audio.py` | `espresso.webm` (`48 kHz`, `2 ch`) | `[1, 2, L_48k]` `float32` @ `48 kHz` | Full-track float32 decode (`peak=1.1764` / `+1.41 dBFS`). |
| **`MiniMaxH3FreezeAudio`** (`82_frz`) | [`audio_freeze.py`](../../audio_freeze.py#L166-L345), `comfy/audio.py` | `[1, 2, L_48k]` `float32` | `NestedTensor(vid_0, [1,32,2,405])` + `clip_audio [1,2,324000]` | **Resamples full track first** (`48k->32k` `3:2` `sinc_interp_hann`), slices `910*800` (`22.750 s`) for `324,000` samples (`10.125 s`), applies `clip_guard` (`0.999/peak`), AudioVAE `mean_proj` (`right_pad=0`), attaches `noise_mask=(video=1.0, audio=0.0)`. `seg_t["audio"] = AUDIO_COND_TIMESTEP = 1.0`. |
| **Pass-1 Optional Steer (`122_qr`, `124_ag`)** | [`steering/query_router.py`](../../steering/query_router.py), [`audio_freeze.py`](../../audio_freeze.py#L762-L878) | Model patch chain | Wrapped model (`soundscape_to_audio`, optional `kv_scale` `0-29`) | See **Gap #1** below: `kv_scale` is inert behind `Sol`/`Kitchen` unless `make_steer_attention_override` (`122_qr`) or `SageAttention` is active. |
| **`SamplerCustomAdvanced`** (`89_run`, `euler`/`simple` `28`) | `comfy/model_base.py`, [`sol_attn_h3.py`](../../sol_attn_h3.py) | `NestedTensor` + `noise_mask` | Sampled `NestedTensor` | `shift_v=12.0, shift_a=3.0, audio_scale=4.0`. Steps `0..5` dense (`Kitchen`); steps `6..27` `MiniMaxH3Sol` (`0..48` routed, `49` dense). |
| **`LTXVSeparateAVLatent` -> `SaveLatent` (`93_savev`) / `VHS_VideoCombine` (`92_vhs`)** | [`bench/h3_cover.py`](../../bench/h3_cover.py#L574-L593) | Sampled `NestedTensor` | `pass1_video_*.latent` (`[1,24,72,48,64]`) + `pass1_kinematic.mp4` (`1024x768 @ 24 fps`, `crf=19`) | `SaveLatent` strips `noise_mask`. `VHS_VideoCombine` muxes Pass-1 video with `clip_audio` (`32 kHz`). |

### 1.3 Pass 2 Reference Audio, Latent Carry, Sampling & Final Mux

| Stage / Node | Code Owner | Input Shape / Rate | Output Shape / Rate | Transform & Timestep / Mask |
| :--- | :--- | :--- | :--- | :--- |
| **`TrimAudioDuration` -> `_encode_ref_audio_aligned` (`<Audio 1>`)** | [`bench/h3_cover.py`](../../bench/h3_cover.py#L396-L400), [`reference_conditioning.py`](../../reference_conditioning.py#L294-L315) | `unplugged_compressed.mp4` `[1,2,209475]` @ `44.1 kHz` | `[1, 32, 2, 190]` normalized (`ref_audio_t=190`) | `75.500s + 4.750s` cut **before** `44.1k -> 32k` `sinc_interp_hann` -> `[1,2,152000]`; `clip_guard` no-op (`peak=0.761`); `right_pad=0`; AudioVAE `mean_proj`. (`seg_t=1.0`). |
| **`TrimAudioDuration` -> `_encode_ref_audio_aligned` (`<Audio 2>`)** | [`bench/h3_cover.py`](../../bench/h3_cover.py#L637-L643), [`reference_conditioning.py`](../../reference_conditioning.py#L294-L315) | `espresso.webm` `[1,2,488400]` @ `48 kHz` | `[1, 32, 2, 405]` normalized (`ref_audio_t=405`) | `+0.05 s` margin (`10.175 s`) sliced -> resampled -> `[..., :324000]` cap (`10.125 s`); `clip_guard` (`0.999/peak`); `right_pad=0`; AudioVAE `mean_proj`. (`seg_t=1.0`). |
| **`LoadLatent` (`72_vlat`) -> `LTXVConcatAVLatent` (`74_cat`) -> `AudioRefineMask` (`75_refmask`)** | [`audio_refine.py`](../../audio_refine.py#L55-L74), `nodes.py` | `pass1_video_*.latent` + empty `[1,32,2,405]` | `NestedTensor` + `noise_mask(v=0.0, a=1.0)` | `LoadLatent` casts `float32`. `scale_latent_inpaint` injects `0.999 * pass1_video + 0.001 * noise` (`VISUAL_COND_TIMESTEP = 0.999`) every step while clamping video velocity delta to `0`. |
| **`AudioRefRouter` (`123_ar`) & `QueryRouter` (`125_pls`)** | [`audio_ref_router.py`](../../audio_ref_router.py), [`steering/query_router.py`](../../steering/query_router.py), [`steering/hooks.py`](../../steering/hooks.py) | Wrapped `model` + `28` steps | Per-step / per-block `Q_aud` & layout modifications | **Arm 1 / 2a:** `123_ar` (`gains=1.0`, zero side-SDPA) drops `<Audio 2>` at **Step `12`** (`12/28 = 0.4286 >= 0.40`); `125_pls` masks `2,790/2,800` `Q_aud->K_vid` heads (`-1e4`), keeping `10` `DEFAULT_LIP_SYNC_HEADS` (`0.0`) + isolated `shadow_a` text (`100%` blind to `K_vid`). **Arm 2b:** keeps `<Audio 2>` to Step `22` (`0.80`), runs `123_ar` (`split_block=36, late=0.0`) with **no** `QueryRouter`. |
| **`MiniMaxH3DecodeAudio` (`95_dec`) -> `SaveAudio` (`96_save`) -> `mux_cover_mp4`** | [`h3_audio_vae.py`](../../h3_audio_vae.py#L92-L129), [`bench/h3_cover.py`](../../bench/h3_cover.py#L862-L878) | `[1, 32, 2, 405]` latent | `pass2_cover_audio_00001.flac` (`32 kHz`) -> `cover_muxed.mp4` (`1024x768 @ 24 fps`, `aac 256k`) | Unity-gain BigVGAN decode (avoids core `VAEDecodeAudio`'s `std * 5.0` compression) -> lossless FLAC -> lossy `256k` AAC mux with Pass-1 H.264 stream (`-c:v copy`). |

---

## 2. Exact `PackedLayout`, 3D RoPE Coordinates & 28-Step Attention Matrix (`1024x768`, `243f`)

### 2.1 `PackedLayout` Token Geometry & RoPE Positions (`comfy/ldm/minimax/model.py`)
- **Pass 1 (`seq_len = L_txt1 + 59,166`, all `28` steps):**
  - `text` (`[0, L_txt1)`): `t = 0..L_txt1-1, h = 0, w = 0`, `seg_t = 1 - sigma_v` (`676` `tag=0` Qwen image+delimiter tokens + `tag=1` text tokens).
  - `ref_img #1, #2` (`3,060` rows = `2 x 1,530`, `68x90` / `2x2`): `t = L_txt1`, `L_txt1+1`, `rh in [2.092, 29.090]`, `rw in [-2.407, 33.589]`, `seg_t = 0.999`.
  - `audio` (`810` rows, `[L(405), R(405)]`): `t = L_txt1+2 + [0..404]`, `h = 0`, `w = (-2.475209, +33.320508)`, **`seg_t = 1.0`**.
  - `video` (`55,296` rows, `72 x 24 x 32`): `t = L_txt1+2 + [0, 1.667, 8.333, ..., 398.333]` (`FRAME_RESCALE = 5/3`, `FRAME_PER_TOKEN = (1,4,4,4,4)`), `vh in [2.144, 28.702]`, `vw in [-2.475, 33.321]`, `seg_t = 1 - sigma_v`.
- **Pass 2 (`seq_len = L_txt2 + 60,356` before release -> `L_txt2 + 59,546` after release):**
  - Prepends `ref_audio #1` (`380` rows, `t cursor +190.0`, `seg_t = 1.0`) and `ref_audio #2` (`810` rows, `t cursor +405.0`, `seg_t = 1.0`) before target `audio` (`810` rows, `seg_t = 1 - sigma_a`) and target `video` (`55,296` rows, **`seg_t = 0.999`**).
  - Dropping `ref_audio #2` via `_drop_melody_from_layout` shifts `audio`/`video` segment boundaries down by `810` while **preserving original `position_ids`** (`cursor = L_txt2 + 597.0`), avoiding any temporal RoPE jump at step 12 (`Arm 1/2a`) or step 23 (`Arm 2b`).

### 2.2 Attention & Kernel Connectivity Matrix Across Arms (`28` Steps, `50` Blocks)

| Pass / Arm | Steps | Blocks | `Q_vid -> K_aud` | `Q_aud -> K_vid` | `Q_aud -> K_txt` | `Q_aud -> K_ref_aud[1]` (`<Audio 2>`) | Execution Path (`out_main` / `Q_aud`) |
| :--- | :---: | :---: | :--- | :--- | :--- | :--- | :--- |
| **Pass 1: Arm 1 (`d_sync`)** | `0..27` | `0..49` | **OPEN** (with plain `<d>`) | **OPEN** (`audio` @ `1.0`) | **OPEN** (`shadow_a` = full; `ctx_vid` strips `overall_soundscape`) | *(absent)* | `0..5`: Kitchen / `6..27`: `Sol` (`49`: Kitchen) + `Q_aud` bf16 SDPA |
| **Pass 1: Arm 2a (`--no-lyrics`, `122_qr` + `124_ag`)** | `0..27` | `0..29` / `30..49` | **OPEN*** (`kv_scale 2.0/1.5` in `0..29` only; misses `5/9` `ARTIC_9` in `B31..41`; no `<d>`) | **OPEN** (also scales `Q_aud -> K_aud` in `0..29`) | **OPEN** (no `<d>`) | *(absent)* | `0..5`: Kitchen / `6..27`: `Sol` + `Q_aud` bf16 SDPA |
| **Pass 2: Arm 1 & Arm 2a (`preserve_lip_sync`)** | `0..11` | `0..49` | **OPEN** (`video` @ `0.999`) | **10-HEAD** (`2,790` heads `-1e4`; `10` `DEFAULT_LIP_SYNC_HEADS` open `0.0`) | **ISO-TEXT** (`shadow_a` `100%` sealed from `K_vid`; `<d>` in Arm 1, none in Arm 2a) | **OPEN (`1.0`)** | `0..5`: Kitchen / `6..11`: `Sol` + `Q_aud` bf16 SDPA |
| **Pass 2: Arm 1 & Arm 2a** | `12..27` | `0..49` | **OPEN** (`video` @ `0.999`) | **10-HEAD** (`10` mouth heads open) | **ISO-TEXT** | **DROPPED** (removed from `PackedLayout`) | `Sol` (`49`: Kitchen) + `Q_aud` bf16 SDPA |
| **Pass 2: Arm 2b (`split36_080`, no `QueryRouter`)** | `0..22` | `0..35` / `36..49` | **OPEN** | **OPEN (`1.0`)** (ambience sponges open!) | **OPEN** (**1-hop leak** in `36..49`: `K_ref_aud[1] -> {txt, vid, ref_aud[0]} -> Q_aud`) | `0..35`: **OPEN (`1.0`)**; `36..49`: **SEALED (`-1e4`) directly**, leaks 1-hop | `0..5`: Kitchen / `6..22`: `Sol`; `36..49` `Q_aud` bf16 SDPA |
| **Pass 2: Arm 2b** | `23..27` | `0..49` | **OPEN** | **OPEN (`1.0`)** | **OPEN** | **DROPPED** (only `5` release steps!) | `Sol` (`49`: Kitchen) |

---

## 3. Verified Architectural Gaps & Subtle Failure Modes (Code Audit)

1. **`MiniMaxH3AudioAttentionGain(mode="kv_scale")` silent no-op without an active seam override ([`audio_freeze.py`](../../audio_freeze.py#L865-L877), [`steering/hooks.py`](../../steering/hooks.py#L432-L442)):** On `Sol` + `comfy kitchen attention` graphs without `MiniMaxH3SageAttention` or `MiniMaxH3QueryRouter`, `kv_scale` writes `transformer_options["minimax_h3_audio_gain"]` and nothing reads it. **`bench/h3_cover.py::build_pass1_graph` now raises `ValueError`** if non-`1.0` `pass1_audio_key_gain`/`value_gain` is requested with `"comfy kitchen attention"` and `pass1_query_router=False`. Even with `--pass1-query-router` wired (`arm2a`), `blocks="0-29"` misses `5/9` of causal `ARTIC_9` (`B31 H12/48, B32 H16/51, B34 H53, B40 H21, B41 H44`) and scales `Q_aud -> K_aud` self-attention too.
2. **Arm 2b (`split_block=36`, no `QueryRouter`) `1`-hop relay + `5`-step tail ([`audio_ref_router.py`](../../audio_ref_router.py#L423-L458)):** Masking only `Q_aud -> K_ref_aud[1]` inside `AudioRefRouter`'s side-SDPA leaves `K_ref_aud[1]` unmasked to `text`, `video`, and `<Audio 1>` inside `out_main`, enabling a 1-hop leak across `blocks 36..49`, while keeping `Q_aud -> K_vid` ambience open and leaving only `5/28` steps after `0.80` release.
3. **`<Audio 1>` missing `+0.05 s` pre-resample trailing margin ([`bench/h3_cover.py`](../../bench/h3_cover.py#L638-L643), [`reference_conditioning.py`](../../reference_conditioning.py#L799-L816), `comfy/audio.py:36-77`):** Inside `_compile_reference_records`, `aud_max_dur = frame_count / FPS` (`10.125 s`) post-resample-caps `<Audio 2>` (`10.175 -> 10.125 s = 405` tokens), whereas `<Audio 1>` (`4.750 s < 10.125 s`) relies on `TrimAudioDuration` directly because `RuntimeAudioReference` carries no per-record `max_duration` (passing `4.800 s` without per-record capping would change `<Audio 1>` from `190` to `192` tokens). Note `comfy/audio.py:36` uses **Hann-windowed sinc (`sinc_interp_hann`)**, not Kaiser; `h3_audio_rules.py` and `docs/core/h3_audio_rules.md` have been aligned to match.
4. **Reference image `+8 px` stretch & `uint8` PIL round-trip ([`reference_geometry.py`](../../reference_geometry.py#L72-L138), [`reference_conditioning.py`](../../reference_conditioning.py#L534-L557)):** `1440x1080` snaps to `1440x1088` (`+0.74%` stretch) for DiT VAE and `672x512` (`-1.56%` squeeze) for Qwen via PIL `uint8` Lanczos, followed by a second Qwen2-VL bilinear interpolate pass.
5. **Dual `clip_guard` slice difference & unadjusted `espresso.webm` peak (`data/h3_cover_proofs_20261201/summary.json`):** `espresso.webm` peaks at `+1.41 dBFS` (`1.1764`, `3,467` samples `>= 0.9999`, `RMS -7.6 dBFS`, `Crest 9.0 dB`). Pass 1 resamples the full track before slicing while Pass 2 slices `[22.750, 32.925]` before resampling, so `0.999 / peak` can differ slightly between passes.
6. **4-frame (`166.67 ms`) DiT visual latent quantization & `256k` AAC mux jitter (`comfy/ldm/minimax/model.py:32`, [`bench/h3_cover.py`](../../bench/h3_cover.py#L862-L878)):** Interior video steps pack `FRAME_PER_TOKEN = (1, 4, 4, 4, 4)` (`166.67 ms` per latent vs `25 ms` audio tokens), bounding raw interior lip-sync precision, and `mux_cover_mp4` transcodes `32 kHz` lossless `.flac` into `1024`-sample (`32 ms`) `256k` AAC.
7. **28-step `simple` tail jump & `step_in_window` `0.40 -> Step 12` quantization (`comfy/model_base.py`, [`steering/hooks.py`](../../steering/hooks.py#L114-L116)):** `shift_v=12.0` compresses `21/28` steps into `sigma_v >= 0.828` and jumps the last step across `sigma_v: 0.3095 -> 0.0` (`sigma_a: 0.1007 -> 0.0`), while `end_percent=0.40` drops `<Audio 2>` at Step `12` (`sigma_a = 0.8004`) rather than `b = 0.500` (Step `14`, `sigma_a = 0.7500`).

---

## 4. Verified 3-Arm Espresso Showdown (`1024x768`, `243f`, `seed = 420242`)

Summary JSON: [`data/h3_cover_proofs_20261201/espresso_showdown_summary.json`](../../data/h3_cover_proofs_20261201/espresso_showdown_summary.json) (media under `$H3_OUTPUT_DIR/Video/cover_showdown_20261201/`). All `3` arms ran on Pure Base-28 (`unet_ref2va`, `MiniMaxH3Sol`, `comfy kitchen attention`) and were inspected directly via native `read_file` on `cover_muxed.mp4` (`arm1`, `arm2a`, `arm2b`) and `arm2a`'s `pass1_kinematic_00001-audio.mp4`:

| Arm (`$H3_OUTPUT_DIR/Video/cover_showdown_20261201/`) | Pass-1 / Pass-2 Configuration | Elapsed (`P1 / P2`) | `.flac` (`RMS / Peak / Crest / 1-4k / 3-8k / LRm,LRh / Clips`) | `300-3500 Hz` vs. Source (`r0 / best_r @ lag`) | Observed Ear & Visual Verdict (`read_file`) |
| :--- | :--- | :---: | :--- | :---: | :--- |
| **`arm1_d_sync_243f`** | Plain `(S1)` + `<d>[English] ...</d>` in **both** Pass 1 & Pass 2 + `--pass1-query-router` + `AudioRefRouter(gains=1.0, end=0.40)` + `preserve_lip_sync` | `456.2 s` / `474.2 s` | **`-20.15 dBFS`** / `-2.28 dBFS` / **`17.87 dB`** / `0.808` / **`-12.87 dB`** / `+0.56/+0.31` / **`0`** (`PASS`) | `r0 = +0.0387`, `best_r = +0.1517 @ -325 ms` | **Canonical winner.** Open acoustic guitar, bass, and brush groove in Kurt's unplugged voice singing every word of *Espresso*, zero tin-can EQ, zero Sabrina bleed, steady medium stage shot with clear on-mic mouth articulation (`00:01..00:08`) and soft lip closure (`00:09`). |
| **`arm2a_nolyrics_040_243f`** | `--no-lyrics` (`"sings..."`, zero `<d>`) + `--pass1-query-router` (`kv_scale 2.0/1.5`, `blocks 0-29`) + `AudioRefRouter(gains=1.0, end=0.40)` + `preserve_lip_sync` | `434.2 s` / `464.2 s` | `-18.21 dBFS` / `-1.74 dBFS` / `16.47 dB` / `0.798` / `-16.66 dB` / `+0.73/+0.29` / `0` (`PASS`) | `r0 = +0.2295`, `best_r = +0.2436 @ -25 ms` | **Falsified (`<Audio 1>` lyric hijack).** Audio is open, but Kurt sings `<Audio 1>`'s ***"I wish I was like you ... I wish I was like you"*** twice (`00:01–00:03`, `00:05–00:08`) instead of *Espresso*, with muted Pass-1 mouth movement in profile. |
| **`arm2b_nolyrics_split36_080_243f`** | `--no-lyrics` (reuses `arm2a` Pass-1 latent) + `AudioRefRouter(split_block=36, melody_early=1.0, melody_late=0.0, melody_end=0.80, end=1.0)`, **no `QueryRouter`** | *(reused)* / `398.2 s` | `-18.48 dBFS` / `-1.88 dBFS` / `16.61 dB` / `0.757` / `-15.77 dB` / `+0.81/+0.41` / `0` (`PASS`) | `r0 = -0.0494`, `best_r = +0.0884 @ -275 ms` | **Falsified (split-block double trap).** Kurt still opens (`00:01–00:03`) with `<Audio 1>`'s *"I wish I was like you"*, while holding `<Audio 2>` in `blocks 0..35` to `0.80` (`Step 22`) slurs `00:05–00:09` into garbled syllables (*"so much, sound as I'm so shy now..."*) and leaks a pop/female vocal `"yeah..."` tail at `00:09`. |

*(Calibration note: baseline `kurt_espresso_raw_243f/pass2_cover_audio_00001.flac` without `preserve_lip_sync` scored `r0 = best_r = +0.4386 @ 0.0 ms` against `espresso.webm` because `2,790/2,800` `Q_aud -> K_vid` heads copied the pop-drum cadence of Pass 1; sealing `2,790` non-lip-sync `Q_aud -> K_vid` heads in `arm1_d_sync_243f` freed the acoustic unplugged ensemble from raw pop drum hits while keeping clear `<d>`-driven vocal articulation.)*

### Why `--no-lyrics` Failed in Two Distinct Ways
1. **`0.40` release (`arm2a`) leaves `Q_aud` with `<Audio 1>` as the only phoneme source (`sigma_a = 0.8004`):** Under `shift_a = 3.0`, Step `12` (`0.40` release) is still `~80%` audio noise, before fine consonant/vowel identities crystallize. Without `<d>` lyrics in `Q_aud`'s isolated `shadow_a` text context, `<Audio 1>` (`unplugged_compressed.mp4` `75.500+4.750s`, where Kurt literally sings *"I wish I was like you"*) is the only vocal phoneme reference remaining in `PackedLayout` during Steps `12..27` — so `Q_aud` copies `<Audio 1>`'s words cleanly onto the groove.
2. **`split_block=36, melody_end=0.80` (`arm2b`) hits both traps at once:** Masking `Q_aud -> K_ref_aud[1]` in `blocks 36..49` still leaves `<Audio 1>` dominant for the opening phrase (`00:01–00:03`), while holding `<Audio 2>` in `blocks 0..35` until `Step 22` (`0.80`) leaves only `5/28` release steps (`Steps 23..27`) plus 1-hop leakage through `{text, video, ref_audio[0]}` inside `out_main`, slurring phrase `2` and bleeding a female pop vocal tail (`"yeah..."`).

### Canonical 2-Pass Cover Recipe (`bench/h3_cover.py`)
1. **Prompt both passes identically on lyrics & shot structure:** Plain `(S1)` + `<d>[Language] ...</d>` inside **both** Pass 1 (`MiniMaxH3FreezeAudio`) and Pass 2 (`MiniMaxH3AudioRefineMask`), single continuous shot unless `[Shot 2]` has matched timing across passes, zero `(Sx)` tags on background performers, and `non_diegetic_music: N/A`. (Local ASR on `source_audio` can populate `<d>` automatically without manual transcription.)
2. **Pass 1 (`--pass1-query-router`):** Pure Base-28 `MiniMaxH3FreezeAudio(audio_mask=0.0, level="clip_guard")` on `243f` (`39+51m`, `1024x768`) + `MiniMaxH3QueryRouter(section_split="soundscape_to_audio")`.
3. **Pass 2 (`--preserve-lip-sync`):** Clean acoustic `<Audio 1>` (`Crest >= 13 dB`, `3-8 kHz >= -19 dB`, `sum(refs) <= 15.0 s`, `0.250 s` grid) + raw `<Audio 2>` (`+0.05 s` trim margin) -> `MiniMaxH3AudioRefRouter(gains=1.0, end=0.40)` + `MiniMaxH3QueryRouter(aud_to_vid_gain=0.0, aud_to_vid_mode="preserve_lip_sync")` (composes conflict-free because release-only `AudioRefRouter` skips side-SDPA) -> `MiniMaxH3DecodeAudio(level="clip_guard")` -> lossless FLAC + `-c:v copy -c:a aac -b:a 256k` mux.

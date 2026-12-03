---
date: 2026-12-02
lane: cover
verdict: One-pass dual-channel audio unfreeze (`MiniMaxH3FreezeAudioChannel` -> `SplitSigmas` -> `MiniMaxH3UnfreezeAudioChannel`) broke out of 2-pass stiffness at matched `seed = 420242`. Holding raw `espresso.webm` to `step 20` with chorus `<Audio 1>` (`44.50 s`) stayed on key (`"its the best one we have so far. it doesnt sound a ton like kurt but holy cow its better"` by the owner's ear), unfreezing early at `step 17` (`0 st`) moved closer to Kurt's voice while going off-key (`"off key in cover_dual_channel but seems like it has a better chance at succeeding and sounds closer to kurt's voice"`), and shifting only the discarded Stage-1 `left` guide `+1` semitone (`step 17 +1 st`) fixed the scale clash (`85.5%` in `C# major`) and landed `"its ok. not wonderful, not bad... but better i guess"` by the owner's ear.
---

# 1-Pass Dual-Channel Audio Unfreeze Covers (`2026-12-02`)

Companion summary and probe script: `data/h3_cover_proofs_20261202/dual_channel_cover_summary.json` and `data/h3_cover_proofs_20261202/run_dual_channel_cover_probe.py`.
Media outputs sit under `$H3_OUTPUT_DIR/Video/dual_channel_cover_20261202/`.

## 1. Mechanism & Shipped Surface

`H3-AudioVAE` (`32 kHz`, `hop = 800`) encodes dual-mono `[B, 32, 2, T]`, while MiniMax H3's `50`-block AV DiT accepts per-channel `audio_denoise_mask` (`comfy/ldm/minimax/model.py`, `comfy/model_base.py`). Together, [`dual_channel_cover.py`](../../dual_channel_cover.py) and [`bench/h3_cover.py`](../h3_cover.py) (`--mode dual_channel`) replace `<Audio 2>` conditioning with a 1-pass split schedule (`seed = 420242`, `28` `simple` steps, `shift_v = 12.0, shift_a = 3.0`, `MiniMaxH3Sol(start_percent=0.2, dense_blocks="49")`, `1024x768`, `243f = 10.125 s`):

1. **Stage 1 (`steps 0..unfreeze_step - 1`, [`MiniMaxH3FreezeAudioChannel`](../../dual_channel_cover.py#L107)):** Mono-mixes and attenuates (`-10.0 dB`, `clip_guard`) the source guide into `left` (`ch=0`, `mask = 0.0`) while leaving `right` (`ch=1`, `mask = 1.0`) and video (`mask = 1.0`) open to `<Picture 1..2>`, `<Audio 1>`, and the 6-section `<d>` prompt ([`prompt_bank/ref2va_dual_channel_cover.txt`](../../prompt_bank/ref2va_dual_channel_cover.txt)).
2. **Stage 2 (`steps unfreeze_step..27`, [`MiniMaxH3UnfreezeAudioChannel`](../../dual_channel_cover.py#L239)):** Copies Stage 1's clean open `x0_R` (`denoised`) into `left`, drops `noise_mask`, and injects fresh noise (`seed + 1009 = 421251`) exclusively onto `left` via `_SelectiveChannelNoise`, preserving bit-exact carried Euler flow (`CONST.noise_scaling`, verified `< 1e-6` in [`bench/check_dual_channel_cover.py`](../check_dual_channel_cover.py)) across the rest of Stage 2 before decoding at unity gain (`MiniMaxH3DecodeAudio`).
3. **Shipped workflow & prompt bank:** [`workflows/h3_ref2v_dual_channel_cover_api.json`](../../workflows/h3_ref2v_dual_channel_cover_api.json) (`bench/check_h3_cover.py`).

## 2. Matched-Seed (`420242`) Arms & Owner Ear Verdicts

Common inputs: `<Picture 1..2>` (`cover_jobs/ctrl_kurt_v2/ref_pic_01.png`, `ref_pic_02.png`), `<Audio 1>` `unplugged_compressed.mp4` (`75.50 s` quiet verse or `44.50 s` chorus, `10.125 s` after `reference_conditioning.py::_prepare_audio`), frozen `left` slice `@ 22.75 s` (`-10.0 dB`).

| Arm (`$H3_OUTPUT_DIR/Video/dual_channel_cover_20261202/`) | `unfreeze` (`sigma_a`) | `<Audio 1>` (`start`) | Guide (`left`) | `C#maj` / `Cmaj` | `sub180 r` | Output `.flac` (`RMS / Crest / LR`) | Owner Ear Verdict / Finding |
| :--- | :---: | :---: | :--- | :---: | :---: | :--- | :--- |
| `arm_a_naked_bare` | none (`0.0`) | `75.50 s` | `0 st` raw `espresso.webm` | `24.9% / 85.8%` | `+0.889` | `-17.28 / 15.70 / 0.275` | Raw `left` pop guide preserved `L`; bare prompt (no `<d>`). |
| `arm_b0_unfreeze_bare` | `14` (`0.750`) | `75.50 s` | `0 st` raw `espresso.webm` | `88.9% / 40.6%` | `+0.172` | `-20.87 / 18.74 / 0.694` | Stage 2 dropped `0 st` pop key, bare prompt (no `<d>`). |
| `arm_b2_unfreeze_d` | `14` (`0.750`) | `75.50 s` | `0 st` raw `espresso.webm` + `<d>` | `82.8% / 35.2%` | `+0.329` | `-20.54 / 17.48 / 0.613` | Broke out of 2-pass stiffness with natural guitar stage motion; off-tune. |
| `arm_b2_step20_unfreeze_d` | `20` (`0.546`) | `75.50 s` | `0 st` raw `espresso.webm` + `<d>` | `39.0% / 82.8%` | `+0.538` | `-20.13 / 19.29 / 0.727` | Held *Espresso* melody cleanly over quiet `<Audio 1>`; light likeness. |
| `arm_b2_step20_kurt44_unfreeze_d` | `20` (`0.546`) | `44.50 s` | `0 st` raw `espresso.webm` + `<d>` | `38.2% / 78.9%` | `+0.496` | `-18.06 / 18.05 / 0.738` | **Owner:** *"its the best one we have so far. it doesnt sound a ton like kurt but holy cow its better"*. |
| `arm_b2_step17_kurt44_unfreeze_d` (`:8188`) | `17` (`0.660`) | `44.50 s` | `0 st` raw `espresso.webm` + `<d>` | `45.2% / 66.0%` | `+0.381` | `-17.65 / 17.44 / 0.684` | **Owner:** *"off key in cover_dual_channel but seems like it has a better chance at succeeding and sounds closer to kurt's voice"* (top chroma `B, C#, A, E`: `1`-st split). |
| `arm_b2_step17_plus1st_kurt44_unfreeze_d` (`:8188`) | `17` (`0.660`) | `44.50 s` | **`+1 st` `espresso_plus1st_f32.wav`** | **`85.5% / 52.1%`** | **`+0.322`** | **`-17.82 / 16.91 / 0.660`** | **Owner:** *"its ok. not wonderful, not bad... but better i guess"*; fixed `C#` key clash (`F, C, A#, C#`), `0` clips, `17k max\|dY\| = 1.40`. |

*(Input scale baseline on `180–1200 Hz` tight STFT: `<Audio 1>` `unplugged_compressed.mp4 @ 44.50 s` = `90.4% C# major / 26.1% C major`, `sub-180 Hz` envelope corr vs `espresso.webm` = `-0.009`; `espresso_plus1st_f32.wav @ 22.75 s` = `81.0% C# major`, `0 ms` envelope lag at `r = 0.847`.)*

## 3. Probe vs `:8188` Parity Audit

Checking `data/h3_cover_proofs_20261202/run_dual_channel_cover_probe.py` against [`bench/h3_cover.py`](../h3_cover.py) on CPU confirmed `Step 20` vs `Step 17 (0 st)` was a genuine single-variable (`unfreeze_step: 20 -> 17`) comparison:
- **`<Audio 1>` (`unplugged_compressed.mp4 @ 44.50 s`):** [`reference_conditioning.py::_prepare_audio`](../../reference_conditioning.py#L799-L806) clips both the `10.175 s` probe slice and `:8188`'s `10.25 s` `TrimAudioDuration` slice to identical `(1, 2, 448718)` float32 before encoding `405` audio tokens (`max_abs_diff = 0.0`).
- **Stage-2 noise & frozen `left` slice:** Both paths draw unfrozen-channel Gaussian noise from `seed + 1009 = 421251` (`_SelectiveChannelNoise`), and frozen `espresso.webm` `32 kHz` waveforms match to `max_abs_diff = 5.96e-8`.
- **Sole minor execution difference:** `SamplerCustomAdvanced` #2 passes `noise.seed = 421251` into `guider.sample` (`payload["seed"]`) where the probe passed `420242`. In `comfy/ldm/minimax/model.py`, `AUDIO_COND_TIMESTEP = 1.0` adds zero RNG noise to `<Audio 1>`, so only the `0.001` (`-60 dB`) `VISUAL_COND_TIMESTEP = 0.999` aug on `<Picture 1..2>` differs.

## 4. Why `Step 17 (+1 st)` Still Stopped at "Ok, Not Wonderful" & Next Moves

Measured with [`bench/probe_yin_f0_drift.py`](../probe_yin_f0_drift.py) (`65..520 Hz` unless noted):
1. **Register + pop drum/bass bleed into `x0_R` (and why `YIN` is now retired from covers):** *Espresso*'s isolated `0 st` chorus vocal (`$H3_OUTPUT_DIR/Video/dual_channel_cover_20261202/_input_previews/full_voc_aligned_10.125s.wav`) sits at `median = 221.9 Hz` (`p25..p75 = 218.7..247.2 Hz`), while Kurt's isolated Unplugged chorus vocal (`$H3_INPUT_DIR/cover_jobs/ctrl_kurt_chorus/ref_vocal_192f.wav`, `8.0 s`) sits at `median = 204.8 Hz` (`176.3..210.5 Hz`). Running `YIN` on raw polyphonic `unplugged_compressed.mp4 @ 44.50 s` gave `median = 69.6 Hz` (`n = 27`), locking onto the `C#3 = 138.6 Hz` guitar/bass root sub-octave rather than Kurt's voice — **do not shift the guide `-11` semitones (`~117 Hz`)**, which drops below Kurt's singing register toward `122 Hz` spoken fry. [`bench/probe_yin_f0_drift.py`](../probe_yin_f0_drift.py) is retired from cover evaluation and now mechanically refuses polyphonic mixes (`exit 2`, enforced in [`docs/cross_modal_reinterpretation.md`](../../docs/cross_modal_reinterpretation.md) §4.4). Meanwhile, keeping `espresso.webm`'s full pop kick/bass inside `left` across Steps `0..16` left `sub-180 Hz` beat correlation at `+0.322` (`0.381` at `Step 17 0 st`, `0.496` at `Step 20 0 st`).
2. **Swallowed opening `"Now"` (`00:00–00:01`):** `source_start_s = 22.75` opens on the downbeat word while `<Picture 1>` starts closed-lipped.

**Ordered next steps:**
1. **Strip sub-`220 Hz` kick/bass from the `+1 st` (or `-3..-4 st`) discarded `left` guide** (`AudioEqualizer3Band` high-pass or isolated vocal stem via `rubberband=pitch=...:channels=together:pitchq=quality` in `pcm_f32le`) with `--source-start-s 22.50` (`0.25 s` pre-roll before `"Now"`, clean `"-so"` finish at `32.625 s`).
2. **Test fractional Stage-1 `audio_denoise_mask` (`0 < m < 1`) at `Step 20`** (`comfy/samplers.py::KSamplerX0Inpaint`, `comfy/model_base.py::MiniMaxH3.scale_latent_inpaint`, and `comfy/ldm/minimax/model.py` natively re-inject clean guide at `1 - m` and label `left` at `1 - m * sigma_a`; relax [`dual_channel_cover.py::_resolve_unfreeze_channel`](../../dual_channel_cover.py#L77-L105) or pass `channel="left"`).
3. Validate any winner across multiple seeds and a second song/artist pair before baking optional guide pitch/mask controls into `dual_channel_cover.py` + `bench/h3_cover.py`.

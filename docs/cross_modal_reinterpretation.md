# Cross-Modal Reinterpretation in MiniMax H3

Turn a source audio track into a fresh audio + video cover/reinterpretation on undistilled Base (`workflows/h3_config.py::SAMPLING["steps"] = 16`, `euler`/`simple`, `denoise = 1.0`, `0.0 st` on `<Audio 1>`).

> **Ground Truth Rule (`docs/ops/eval_comparison.md`):** The **owner's ear and eye** are the sole quality gate for covers. `bench/preflight_audio.py` and `bench/audio_lineage.py` check technical hygiene only — they are blind to key/pitch drift, singer likeness, background-drum bleed, and 50 ms short-time vocoder thinning.

> **Lane Status (`2026-12-07`): PARKED.** Pure-H3 internal cover-audio synthesis hit a structural wall (`Qwen3-VL-32B` is `100%` audio-deaf so `<d>` carries lyrics with zero pitch/melody, and `H3-AudioVAE`'s 32 channels entangle pitch contour, singer timbre, brickwall mastering, and drums — holding source audio past `sigma_a ≈ 0.55–0.64` leaks the source singer/compression while dropping early `<= 0.40` loses key, and full-mix `<Audio 1>` leaks reference drums). Zero further cover renders are queued; for music-video production, use `MiniMaxH3FreezeAudio` over clean external audio ([`core/h3_audio_freeze.md`](core/h3_audio_freeze.md)).

---

## §1. Hard Plumbing Invariants & Falsified Paths (Do Not Repeat)

- **Unity-gain audio decode ([`h3_audio_vae.py`](../h3_audio_vae.py)):** Always use `h3_audio_vae.py::MiniMaxH3DecodeAudio`. Core `VAEDecodeAudio` divides by `std * 5.0` above `h3_audio_rules.py::CORE_DECODE_STD_CRUSH_THRESHOLD` (crushing music up to `-6 dB`) and crashes inside ComfyUI core's 2D spatial tiler on 4D `[B, C, 2, T]` OOM (`MiniMaxH3DecodeAudio` falls back to 1D chunked decode).
- **Clocks, format, & SGLang Ref2VA limits:**
  - Target video lengths sit on the **`39 + 51m`** dual-clock grid (`192f = 8.000 s`, `243f = 10.125 s`; [`h3_rules.py`](../h3_rules.py), `h3_rules.py::on_both_clocks`).
  - Audio inputs slice on the **`0.250 s`** five-clock grid in **`32,000 Hz` stereo `pcm_f32le` `.wav`** ([`bench/prep_audio.py`](../bench/prep_audio.py); zero MP3/AAC slice padding, zero `librubberband channels=apart`). Leave **`0.250–0.500 s` pre-roll** before the first sung syllable and inspect `0.125 s` (`3f`) tail energy so phrases are not cut mid-word.
  - Upstream Ref2VA allows **`<= 3` `<Audio N>` clips**, **`2.0 s .. frame_count / 24.0`** each (`reference_conditioning.py::_prepare_audio` SGLang cap), and **`<= 15.0 s` total** (`h3_audio_rules.py::REF2VA_MAX_AUDIO_SECONDS`).

### Definitively Falsified / Banned on Covers (Code- & Owner-Ear Verified)
1. **Audio SDEdit (`denoise < 1.0` or `sigma_0 < 1.0`) & 6-step Pika LoRAs:** Off-key above `denoise >= 0.36`; watery phase-vocoder sheen at `denoise = 0.29` (enforced by [`bench/preflight_transform.py`](../bench/preflight_transform.py)).
2. **`EchoEdit` OT transport, `FlowDPS`/`FlowChef` BigVGAN backprop (`2.5 kHz` cliff), & `FrozenVideoCache` / latent tail-chaining (`+7.9 dB` `1–3 kHz` spike):** Retired ([`2026-11-28` postmortem](research/postmortems/2026-11-28_span_music-cover-audio-2026-11-27-28.md)).
3. **Untrained `melody_source="cond_audio"` (`t >= 0`) & `<Audio>` slot swap (`melody_source="ref_audio_1"`):** `cond_audio` is untrained in upstream `Ref2VA`; swapping `<Audio 1>/<Audio 2>` slots sounded tin-can and off-key by owner ear ([`2026-12-02` slot-swap record](../data/results/records/2026-12-02_pass1_flash_cause_and_audio_slot_swap.md)).
4. **Pass-1 `MiniMaxH3AudioAttentionGain` (`17*k` luma flashes)** (same record) and **Pass-2 `MiniMaxH3QueryRouter(..., preserve_lip_sync)` or non-`1.0` `MiniMaxH3ClauseVolume` stacking** ([`audio_ref_router.py`](../audio_ref_router.py) side-SDPA overwrite / `0.88%` `Q_aud -> K_vid` mass drowning).
5. **`dual_channel` zero-fresh-noise `carry_open` (`x_L == x_R` copy):** Falsified `2026-12-07` — copying Stage-1's noisy open channel (`~64%` Gaussian noise at `sigma_a = 0.643`) verbatim onto Left forces `corr(eps_L, eps_R) = +1.000` (unseen in H3 training), collapsing stereo `S/M` by `~22 dB` (`-28.6..-30.1 dB`) and crushing `50 ms` short-time flatness `4x`.
6. **Late-block `<Audio 1>` timbre boosting (`Regime B` `timbre_gain_late = 1.6..2.5` in `B38..49`) & drum-heavy full-mix `<Audio 1>`:** Failed owner ear checks across `2026-12-02` (`w01`, off-key), `2026-12-04` (`regB_t175`, off-key), and `2026-12-06` (`hold45_split38`, leaking *Human Behaviour* drums). Also note `2026-12-01` `kurt_espresso_raw_243f` was `1` lucky draw in `4` (`s11, s22, s33` sang off-key gibberish; [`2026-12-02_cover_one_shot_per_window.md`](../data/results/records/2026-12-02_cover_one_shot_per_window.md)), and `cover_showdown_20261201/` was broken by owner ear.
7. **Automated pitch/timbre win gates (`bench/probe_yin_f0_drift.py`, `timbre_sim_b`, time-averaged `preflight_audio.py` `FLAT`/`CR`):** `YIN` refuses polyphonic mixes (`exit 2`), and time-averaged PSD metrics missed `carry_open`'s `4x` 50 ms frame crush and passed `7/7` off-key `2026-12-04` renders.

---

## §2. 2-Pass Kinematic AV Relay (`bench/h3_cover.py --mode 2pass`)

- **Pipeline:** Pass 1 ([`audio_freeze.py`](../audio_freeze.py)`::MiniMaxH3FreezeAudio` on `0 st` isolated vocal/source + `<Picture 1..N>`) locks mouth/body kinematics at `t >= target_cursor`; Pass 2 ([`audio_refine.py`](../audio_refine.py)`::MiniMaxH3AudioRefineMask(video_mask=0, audio_mask=1)` + [`audio_ref_router.py`](../audio_ref_router.py)`::MiniMaxH3AudioRefRouter` + `MiniMaxH3DecodeAudio`) synthesizes cover audio against the frozen Pass-1 video, muxed losslessly (`-c:v copy`). Generic workflow: [`workflows/h3_ref2v_3ref_cover_2pass_api.json`](../workflows/h3_ref2v_3ref_cover_2pass_api.json).
- **Owner-verified lip-sync contract:**
  1. Exact `39 + 51m` frame count and `0.250 s` audio slices with `0.25–0.50 s` opening pre-roll.
  2. Verbatim `<d>[Language] ...</d>` lyrics and `(S1)` in **both** Pass 1 and Pass 2.
  3. **One continuous `[Shot 1]` per window** (never `[Shot 2]`), `MiniMaxH3QueryRouter` OFF on Pass 2, and concise reference-first prompts (`h3-prompt` skill, binding `(S1)` strictly to `<Audio 1>`, `non_diegetic_music: N/A` for diegetic performance).
- **Owner-verified `<Audio 1..3>` & midpoint-release tradeoff (`all gains = 1.0`):**
  - Whichever `<Audio N>` clips survive past `<Audio 2>` release (`~0.40–0.48`, `b ~ 0.50`) govern late-step acoustics.
  - Drum-heavy full-mix `<Audio 1>` bleeds its beat (`mix15`, `2026-12-06` batch). Leaving only a dry RoFormer vocal in `<Audio 1>` narrows spectral flatness (`0.241`), especially on ultra-quiet lossy sources (`humanbehavior.mp4` `-32.5 dBFS` 128k AAC hitting `+16 dB` boost clamp before RoFormer).
  - The `2026-12-03` 3-ref split (`4.50 s` vocal `<Audio 1>` + `8.00 s` vocal `<Audio 2>` dropped @ `0.40` + `2.50 s` `inst` `<Audio 3>`, `all gains = 1.0`) remains the strongest owner-rated 2-pass baseline (*"seriously 100x better than its ever been"*, residual slight tin-can sheen), while `0.40` on isolated-vocal `<Audio 2>` sits on the pitch-lock cliff (`7/7` `2026-12-04` variants went off-key).

---

## §3 & §3.5. 1-Pass Dual-Channel Audio Unfreeze (`dual_channel_cover.py`, `--mode dual_channel`)

- **Pipeline:** Stage 1 ([`dual_channel_cover.py`](../dual_channel_cover.py)`::MiniMaxH3FreezeAudioChannel`) freezes an attenuated mono-mixed guide in `left` (`mask = 0.0`) while `right` (`mask = 1.0`) and `video` (`mask = 1.0`) denoise jointly from `t = 0` against `<Picture 1..N>`, `<Audio 1>`, and `<d>` lyrics. At `SplitSigmas`, Stage 2 (`MiniMaxH3UnfreezeAudioChannel`) writes Stage-1's clean `x0_R` into `left`, strips `noise_mask`, and injects independent Gaussian noise (`_SelectiveChannelNoise`, `fresh_noise`) strictly into `left` while carrying `video` and `right` on their exact ODE trajectories ([`workflows/h3_ref2v_dual_channel_cover_api.json`](../workflows/h3_ref2v_dual_channel_cover_api.json)).
- **Honest empirical status (owner ear):**
  - On `2026-12-02` (`Kurt × Espresso`, natural acoustic+voice `<Audio 1>` `44.50 s`, [`2026-12-02_dual_channel_cover_unfreeze.md`](../data/results/records/2026-12-02_dual_channel_cover_unfreeze.md)), unfreezing near `sigma_a ≈ 0.55` produced natural joint stage motion, wide live-room stereo (`S/M = -8.2 dB`, `CR = 18.1 dB`), and zero *All Apologies* riff bleed (*"holy cow its better"*, softer Kurt likeness; earlier `sigma_a = 0.66` with `+1 st` guide shifted closer to Kurt's voice in `C# major`, *"ok, not wonderful, not bad... better"*).
  - On `2026-12-03` (`bjork_stay_b16_solo_step8`, `sigma_a = 0.750` + RoFormer solo-vocal `<Audio 1>` with no instrumental bed), it sounded tin-canny/compressed.
  - On `2026-12-07` (`bjork_espresso_b28_dc_stock_step20_20261207`, stock `Base-28` `fresh_noise` unfreeze at `step 20/28` with `+3 dB` RoFormer `81.25 s` vocal-only `<Audio 1>` + `-3 dB` brickwalled `8.6 dB`-crest full-mix *Espresso* `Left`), it still failed owner ear checks (`RMS -14.5 dBFS`, `CR 14.2 dB`, `+6.3 dB` `1–3 kHz` honk — tin-can compressed and Sabrina-dominated rather than Björk).
  - Lane parked `2026-12-07` (zero further cover renders queued). If inspecting historical `dual_channel` graphs, keep `fresh_noise` (never `x_L == x_R` `carry_open`) and `0.25–0.50 s` opening pre-roll.

---

## §4. Invocation & Lineage Diagnostics

```bash
# Prepare cached 32 kHz float32 stems + manifest.json
"$COMFY/.venv/bin/python" bench/prep_audio.py cover-pack ...

# 2-pass cover (inherits SAMPLING["steps"] = 16; explicit hand-crafted prompt files required)
"$COMFY/.venv/bin/python" bench/h3_cover.py --mode 2pass --job-subdir <job> \
  --cover-pack "$H3_INPUT_DIR/<job>/manifest.json" --ref-images <pic1.png> \
  --pass1-prompt-file <pass1.txt> --pass2-prompt-file <pass2.txt>

# 1-pass dual-channel cover (fresh_noise, Base-16)
"$COMFY/.venv/bin/python" bench/h3_cover.py --mode dual_channel --job-subdir <job> \
  --cover-pack "$H3_INPUT_DIR/<job>/manifest.json" --ref-images <pic1.png> \
  --prompt-file <prompt.txt>

# Graph & audio hygiene checks (technical health only — always judge final renders by ear & eye)
"$COMFY/.venv/bin/python" bench/preflight_transform.py <graph.json>
"$COMFY/.venv/bin/python" bench/preflight_audio.py <file.flac> --role output --length 243
"$COMFY/.venv/bin/python" bench/audio_lineage.py <job_dir>
```

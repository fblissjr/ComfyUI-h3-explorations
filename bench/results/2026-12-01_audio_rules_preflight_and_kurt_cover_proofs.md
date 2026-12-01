# Audio Rules SSOT, Unified Any-to-Any Preflight, & Raw Kurt Cover Proofs (`2026-12-01`)

Records the `2026-12-01` closure of the cover tin-can audio isolation track, exact upstream `sglang` audio parity verification, dead-code retirements (`MiniMaxH3FrozenVideoCache`, `MiniMaxH3EchoEdit`, cover tail-chaining inputs), creation of the single-source rules and unified non-blocking transformation preflight (`h3_audio_rules.py`, `h3_rules.py`, `bench/preflight_audio.py`, `bench/preflight_transform.py`), and live Pure Base-28 raw proofs on `$H3_INPUT_DIR/pinky.webm` and `$H3_INPUT_DIR/espresso.webm`.

- **Canonical guide:** [`docs/cross_modal_reinterpretation.md`](../../docs/cross_modal_reinterpretation.md)
- **Generated specs:** [`docs/core/h3_audio_rules.md`](../../docs/core/h3_audio_rules.md) · [`docs/core/h3_frame_rules.md`](../../docs/core/h3_frame_rules.md)
- **Non-media summary JSON:** `data/h3_cover_proofs_20261201/summary.json`

---

## 1. Verified `sglang` Audio-Stack Parity (`coderef/sglang`)

Checked line-by-line against `coderef/sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/reference_encoding.py`, `coderef/sglang/python/sglang/multimodal_gen/runtime/models/vaes/minimax_h3_audio_vae/audio_vae.py`, `bigvgan.py`, and commit `44a3919` (`#51935`):

- **Encoder, `AttnProjection`, posterior & `BigVGAN-v2` match 100%:** Independent `[B * 2, 1, L]` L/R encoding, deterministic `mean_proj` posterior, `hop = 800`, `32,000 Hz`, and `weight_norm` folding match `comfy/ldm/minimax/audio_vae.py::MiniMaxH3AudioVAE` identically (`sglang` ROCm Triton Snake opt stays inactive on CUDA).
- **`+0.05 s` pre-resample margin (`reference_conditioning.py:294-303`) kept deliberately:** Feeding `duration + 0.05 s` (`RESAMPLE_MARGIN_SECONDS`) into the Hann-windowed sinc resampler (`comfy.audio.resample`) and capping at exact `round(duration * 32000)` afterward is bit-identical (`0.000e+00`) to `sglang` pre-trim across `323,994 / 324,000` samples while eliminating edge-ringing on the final `6` samples (`max_abs = 0.0467`).
- **`sglang` `44a3919` (`#51935`):** Covers Pika-only visual reference resizing (`allow_upscale=True`, already wired in `workflows/h3_config.py::PIKA_REF_SIZE_POLICY`) and `< 800`-sample tail trim (`0` effect on `0.250 s` / `39 + 51m` grid).

---

## 2. Code Retirements (`73 -> 71` Nodes)

Archived to gitignored `archive/` and removed via `git rm`:
- `MiniMaxH3FrozenVideoCache` (`archive/frozen_video_cache.py`, `archive/bench/check_frozen_video_cache.py`) and its two probe workflows: introduced single-window divergence (`r = 0.2856` vs. uncached stock Base-28) and compounded a `+7.9 dB` `1–3 kHz` tin-can resonance spike across chained passes.
- `MiniMaxH3EchoEdit` (`archive/echo_edit.py`, `archive/bench/check_echo_edit.py`): cover-only CFG=1 OT sampler falsified against `1x` Pure Base `denoise = 1.0`.
- `audio_refine.py::MiniMaxH3AudioRefineMask`: stripped cover-only tail-chaining inputs (`previous_audio`, `context_audio_steps`), preserving the clean 3-input (`latent`, `video_mask`, `audio_mask`) contract (`bench/check_audio_refine.py` `2/2` ok).

---

## 3. Live Zero-Prep Pure Base-28 Cover Proofs (`243f = 10.125 s`, `1024x768`, `seed = 420242`)

Executed live on `:8188` (`2026-12-01`) via [`bench/h3_cover.py`](../h3_cover.py) using **zero** external `ffmpeg` audio prep, **zero** stem separation (`MelBand-RoFormer`), **zero** Pika LoRA (`unet_ref2va` Pure Base-28 + `MiniMaxH3Sol` + `MiniMaxH3AudioRefRouter` all-`1.0` gains releasing `<Audio 2>` at `0.40`):

| Stage / File | Stream (`SR/CH` or `WxH @ FPS`) | RMS (`dBFS`) | Peak (`dBFS`) | Crest (`dB`) | `1-4k` Flatness | `3-8k` Air (`dB`) | `LRm / LRh` | Clipped | Verdict / Lag (`300-3500 Hz`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`<Audio 1>` Input:** `unplugged_compressed.mp4` (`75.500+4.750 s`) | `44.1k / 2ch` | `-19.65` | `-2.37` | `17.28` | `0.801` | `-15.17` | `+0.82/+0.78` | `0` | **`PASS`** (healthy acoustic reference) |
| **`<Audio 2>` Input:** `pinky.webm` (`24.000+10.125 s`) | `48.0k / 2ch` | `-8.22` | `-0.22` | `7.99` | `0.362` | `-20.73` | `+0.85/+0.82` | `0` | `WARN` (`hot_master`, `brickwall_crest`, `dark_air`) |
| **`<Audio 2>` Input:** `espresso.webm` (`22.750+10.125 s`) | `48.0k / 2ch` | `-7.63` | `+1.41` | `9.04` | `0.890` | `-14.61` | `+0.98/+0.97` | `3467` | `WARN` (`peak_over_unity`, `hot_master`, `brickwall_crest`) |
| **`kurt_pinky_raw_243f/pass2_cover_audio_00001.flac`** | `32.0k / 2ch` | **`-19.83`** | `-2.91` | **`16.92`** | `0.701` | **`-15.03`** | `+0.69/+0.29` | **`0`** | **`PASS`** · **`0 ms` (`0.0f`) lag**, `r = +0.486` |
| **`kurt_pinky_raw_243f/cover_muxed.mp4`** | `1024x768 @ 24.0 fps`, `243f` | `-19.86` | `-2.90` | `16.96` | `0.697` | `-15.14` | `+0.69/+0.28` | `0` | **`PASS`** audio, open vocal/guitar; Pass-1 lips off |
| **`kurt_espresso_raw_243f/pass2_cover_audio_00001.flac`** | `32.0k / 2ch` | **`-20.05`** | `-0.95` | **`19.11`** | `0.639` | **`-13.06`** | `+0.69/+0.33` | **`0`** | **`PASS`** · **`0 ms` (`0.0f`) lag**, `r = +0.432` |
| **`kurt_espresso_raw_243f/cover_muxed.mp4`** | `1024x768 @ 24.0 fps`, `243f` | `-20.09` | `-1.07` | `19.02` | `0.635` | `-13.14` | `+0.69/+0.33` | `0` | **`PASS`** audio, open vocal/guitar; Pass-1 lips off |

**Key proof findings (ear + eye verified via native `read_file`):**
1. **Tin-can mystery resolved & zero stem-splitting needed:** Even raw brickwalled/clipping `<Audio 2>` inputs (`espresso.webm` at `+1.41 dBFS`, `pinky.webm` at `-20.73 dB` `3-8 kHz`) rendered open `-19.8..-20.1 dBFS` / `16.9..19.1 dB`-crest acoustic covers because **`<Audio 2>` releases at `0.40`**, letting clean `<Audio 1>` (`unplugged_compressed.mp4`, `-15.17 dB` `3-8 kHz` air) govern late-step (`0.40 -> 1.0`) acoustic synthesis.
2. **Lip-sync root cause isolated:** Pass-2 audio stayed dead-on-clock (`0 ms` lag on both tracks). Lip sync missed in `cover_muxed.mp4` because `bench/h3_cover.py::build_cover_prompt` omitted `(S1)` and `<d>[English] ...</d>` lyrics from **Pass 1** (leaving audio-deaf Qwen with zero phonemes against a dense full-band pop mix), whereas `2026-11-28` `kurt_covers_pinky_243f/prompts/pass1.txt` included `<d>` and locked mouth movement directly in Pass 1.

---

## 4. Built Diagnostics, SSOT Rules, & Verification (`CUDA_VISIBLE_DEVICES=`)

- **Audio SSOT & doc sync:** [`h3_audio_rules.py`](../../h3_audio_rules.py) generates [`docs/core/h3_audio_rules.md`](../../docs/core/h3_audio_rules.md) and binds `reference_conditioning.py`, `audio_freeze.py`, `guide_latent.py`, `h3_audio_vae.py`, `sound_cues.py`, `bench/h3_cover.py`, and `bench/preflight_graph.py`.
- **Video/Canvas/FPS SSOT:** [`h3_rules.py`](../../h3_rules.py) (`h3_rules.py::trained_video_canvas`, `h3_rules.py::audit_video_target`, `h3_rules.py::audit_video_input`) checks `24.0 fps`, `17n + 5` `[1,4,4,4,4]` snapping, `39 + 51m` dual-clock, `32x32` px alignment, `768` short-edge / `1344x768` trained canvas, and un-resampled VHS inputs.
- **Non-blocking PyAV-first preflight:** [`bench/preflight_audio.py`](../preflight_audio.py) (decodes via `av.open` + `comfy.audio.resample` with zero `ffmpeg`/`ffprobe` `PATH` requirement) and [`bench/preflight_transform.py`](../preflight_transform.py) (unified Video + Image + Latent + Audio inspector, exit `0` by default) are wired automatically into `bench/_lib/comfy_client.py::submit_prompt`, `bench/bench_e2e_h3.py`, `bench/preflight_graph.py`, and `bench/h3_cover.py` (`H3_SKIP_PREFLIGHT=1` opt-out).
- **Offline gates verified green:** `bench/check_audio_rules.py` (`6/6`), `bench/check_h3_cover.py` (`3/3`), `bench/check_doc_links.py`, `bench/check_doc_inventory.py`, `bench/check_no_owner_paths.py`, `bench/check_reference_runtime.py` (`24/24`), and `bench/check_director_studio.py` (`5/5`).

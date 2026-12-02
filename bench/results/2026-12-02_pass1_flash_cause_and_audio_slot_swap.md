---
date: 2026-12-02
lane: cover
verdict: the Pass-1 flash on every 17th frame comes with MiniMaxH3AudioAttentionGain and is the same with Sol's dense blocks "49", "0,1,49" or Sol off; in the sampled latent the clip-start steps lose the signature the video VAE decodes them by, and erasing that signature from a clean latent makes it flash. The <Audio> slot swap is not an improvement by the owner's ear: on arm3 it removed the measured copy but sounds tin-can and like neither Kurt nor Espresso, and on w01 it cannot be told from the baseline; arm3 itself is a broken baseline. The copy and envelope figures did not track what the owner hears.
---

# Pass-1 flash cause and `<Audio>` slot swap (`2026-12-02`)

Two matched-seed experiments from the upstream sweep ([`docs/upstream/sweeps/2026-12-02.md`](../../docs/upstream/sweeps/2026-12-02.md), items 2 and 4). Run on the RTX 4090 at `seed = 420242`, Pure Base-28, `minimax_h3_ref2va_pruned_int8_convrot.safetensors`, `comfy kitchen attention`, `1024x768`. Media is under `$H3_OUTPUT_DIR/Video/cover_flash_sol_20261202/` and `$H3_OUTPUT_DIR/Video/cover_slot_swap_20261202/`; graphs, run rows, scripts and scores are under `data/h3_cover_proofs_20261202/`.

## Frame and audio rules, per render

Read against [`docs/core/h3_frame_rules.md`](../../docs/core/h3_frame_rules.md) and [`docs/core/h3_audio_rules.md`](../../docs/core/h3_audio_rules.md):

| Renders | `length` | Frame rules | Audio rules |
| :--- | :---: | :--- | :--- |
| Pass 1 `b49`, `b0149`, `bnosol`, `bnoaag` (replays of `arm2a`'s saved graph) | `243` | `17n + 5` and `39 + 51m`: `72` video latent steps, `405` audio tokens | `MiniMaxH3FreezeAudio` start `22.75 s` on `espresso.webm` (`48 kHz`), on the `0.250 s` grid |
| Pass 2 `a_eq_base`, `a_eq_swap` (on `w01`'s Pass-1 latent) | `243` | same | `<Audio>` slices `75.50 + 4.75 s` and `22.25 + 10.125 s` (`+0.05 s` resample margin, capped back per record); budget `14.875 s` |
| Pass 2 `a3_swap` (on `arm1`'s Pass-1 latent) | `243` | same | `71.75 + 4.25 s` and `22.75 + 10.125 s`; budget `14.375 s` |
| Decode-only test | `72` latent steps | only the channel means of steps `5k` shifted | none |

Every output video read back at `243` frames, and every output `.flac` at `324,000` samples at `32 kHz` (`10.125 s`, `405` audio tokens; `ffprobe`). The known `<Audio 1>` margin gap (no `+0.05 s` trailing margin on a slice shorter than the target, [`2026-12-01_cover_transformation_trace_and_gap_map.md`](../../docs/research/2026-12-01_cover_transformation_trace_and_gap_map.md) gap 3) applies equally to every Pass-2 arm here.

## 1. The Pass-1 flash

`arm2a_nolyrics_040_243f` (2026-12-01) and `arm1_d_sync_243f` differ in their Pass-1 graphs only by `MiniMaxH3AudioAttentionGain(key_gain=2.0, value_gain=1.5, blocks="0-29", mode="kv_scale")` and the lyric line. The four arms below replay `arm2a`'s saved graph and change one node each (`make_b_arms.py`).

Mean brightness jump into frames `17, 34, ..., 238` (`luma_jumps.py`, `pass1_flash_luma.json`):

| Arm | Change from `arm2a` | Mean jump into `17k` | Clip-start latent offset |
| :--- | :--- | :---: | :---: |
| `arm2a` (2026-12-01) | none | `+26.25` | `0.0434` |
| `b49` | none (replay) | `+26.25` (same frames, same values) | `0.0434` |
| `b0149` | Sol `dense_blocks = "0,1,49"` | `+26.23` | `0.0413` |
| `bnosol` | Sol removed | `+26.52` | `0.0389` |
| `bnoaag` | `AudioAttentionGain` removed | `-0.34` | `1.0122` |
| `arm1` (2026-12-01) | gain removed, lyrics | `-0.37` | `1.0695` |
| `w01` (2026-12-01) | one picture, lyrics, no router, no gain | `-0.45` | `1.0761` |

*Clip-start latent offset:* per channel, the spatial mean of latent step `5k` minus the mean of its two neighbours, averaged over `k = 1..14`, then its norm. Step `5k` is the standalone one-frame token that starts each causal clip (`h3_frame_rules.md` §2).

**Reading.** The flash comes with `AudioAttentionGain` and not with Sol. It does not move with Sol's dense blocks, so WanGP's `0,1,49` setting is not a fix for it. In every clean latent the one-frame clip-start steps carry a strong channel-mean signature of their own. In every flashing latent that signature is almost gone, so those steps look like their four-frame neighbours. The frame strip `flash_f49-53_b49_top_bnoaag_bottom.png` shows frame `51` washed out across the whole picture and fading over the next three frames. Sol off was the slowest of the four arms (`pass1_flash_runs.jsonl`).

**Decode-only test** (`decode_test_runs.jsonl`; videos in `decode_test/`):

| Latent decoded | Mean `|jump|` at `17k` |
| :--- | :---: |
| `bnoaag`, unmodified (control) | `0.37`: frame for frame the same as the render's own decode |
| `bnoaag` with its clip-start channel-mean offset subtracted | `12.26`: flashes on every `17k` |
| `b49` with the clean arms' mean offset added back at each `5k` | `3.19`: mostly repaired; leaves dips into frame `1` and the frames after `17k` |

The decoder needs the clip-start signature. Taking it away makes a clean latent flash, and putting back only its mean is a partial repair: the signature has spatial structure beyond the channel means. A latent-level check (clip-start offset near zero) would catch this before decode; none is written yet.

## 2. `<Audio>` slot swap

`melody_source = "ref_audio_1"` (`1f424395`) makes `<Audio 1>` the melody and `<Audio 2>` the timbre. The swapped arm changes three things against its base graph and nothing else (`make_a_arms.py`): the order of the two `MiniMaxH3AppendRefAudio` nodes, the `<Audio 1>`/`<Audio 2>` tags in the prompt (definitions kept in slot order), and `melody_source`. The server log confirms that each swapped run released the Espresso rows (`810`), not the Kurt rows.

`a_eq_base` is `w01`'s `fw_s38_eq` graph re-rendered after the router change. Its `.flac` is bit-identical to the 2026-12-01 file, so the default path is unchanged and replays are deterministic. On that basis the 2026-12-01 `arm3` render stands as `a3_swap`'s control.

Scores (`cover_metrics.py`, `copy_anywhere.py`, `slot_swap_scores.txt`; levels from `bench/preflight_audio.py --role output`):

| Arm | Router | Copy of the Kurt slice, aligned | Kurt half-second chunks found anywhere at `r >= 0.5` | Envelope lock to the Espresso slice | Output level (preflight) |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `a_eq_base` | Regime B, lyrics | `0.034` | `0 / 9` | `0.570` | `-21.4 dBFS`, crest `17.6 dB`, PASS |
| `a_eq_swap` | same, slots swapped | `0.026` | `0 / 9` | `0.621` (at `-25 ms`) | `-20.4 dBFS`, crest `17.1 dB`, PASS |
| `arm3` (2026-12-01) | Regime A `0.40` + `preserve_lip_sync`, no lyrics | `0.888` | `8 / 8`, each at its own offset | `0.125` | `-13.3 dBFS`, crest `13.3 dB`, WARN `hot_master` |
| `a3_swap` | same, slots swapped | `0.053` | `0 / 8` | `0.497` | `-14.1 dBFS`, crest `14.1 dB`, PASS |

No arm copies the Espresso slice (no half-second chunk anywhere at `r >= 0.5`). The envelope figure is `300-3400 Hz`, a `25 ms` hop, best lag within `±100 ms`. It is not the same computation as the 2026-12-01 shootout's figure (that record has `+0.5158` for `fw_s38_eq`, where this one has `0.570`), so compare these rows only with each other. The aligned copy figure does reproduce the 2026-12-01 `arm3` number (`+0.8885`).

**Reading.** In `arm3` the reference that stays to the end sat in `<Audio 1>` and was replayed almost sample for sample through its first four seconds. With the same reference in `<Audio 2>` and the released melody in `<Audio 1>`, nothing was replayed and the envelope followed Espresso. On `w01` (lyrics, Regime B firewall) the baseline copied nothing, and the swap changed little.

**What this does not show.**

- It is one seed per pair.
- Removing the copy is not the same as keeping Kurt's voice. Whether `a3_swap` still sounds like the `<Audio 2>` reference, and whether it sings words or simlish, needs the owner's ear (`cover_a3_swap_muxed.mp4`).
- It does not separate what the copy follows: the slot's position in the packed prefix, its `<Audio 1>` label, or its persistence past the release.

## Owner's listen (`2026-12-02`)

- Everything under `cover_showdown_20261201/` is broken, so `arm3` was a bad control for `a3_swap`.
- `a3_swap`: tin-can and compressed, and sounds like neither Kurt nor Espresso.
- `a_eq_swap`: no compression sound and quiet; better than `a3_swap`, but off key, not quite Kurt and not quite the song. It cannot be told from `a_eq_base`.
- The closest Espresso cover so far, on key, with no tin-can sound and still a cover, is `$H3_OUTPUT_DIR/Video/cover_proofs_20261201/kurt_espresso_raw_243f/cover_muxed.mp4`. Nothing rendered since it comes close.

So the slot swap changes no recipe. Section 2's copy and envelope figures moved where the ear heard either nothing or something worse: they are measuring tapes for a copy, not a grade of a cover.

## Next

1. ~~Listen to the swaps~~ (done, above). ~~Second seed of the `arm3` pair~~ (dropped: the base is broken and the swap is not a gain).
2. Compare later work against `kurt_espresso_raw_243f`, not against `w01` or the showdown arms.
3. Keep `MiniMaxH3AudioAttentionGain` off Pass 1, which [`docs/cross_modal_reinterpretation.md`](../../docs/cross_modal_reinterpretation.md) §4.3 already says; `MiniMaxH3ArticulationRouter` (`ARTIC_9`) is still the open alternative there.

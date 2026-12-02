# Handoff: Kurt Unplugged *Espresso* Cover State & 2-Regime Recipe (`2026-12-01`)

- **Output Directory:** `$H3_OUTPUT_DIR/Video/kurt_espresso_3win_20261201/`
- **Inputs:** `$H3_INPUT_DIR/cover_jobs/ctrl_kurt_v2/ref_pic_01.png`, `$H3_INPUT_DIR/unplugged_compressed.mp4`, `$H3_INPUT_DIR/espresso.webm`, and optional vocal stem `$H3_INPUT_DIR/h3_kinematic_covers/pinky_covers_espresso_full/full_voc_32k.wav`

## 1. Ready-to-Reuse Assets on Disk (`1024x768`, `243f @ 24.0 fps`, `seed = 420242`)

Pass-1 close-up face videos and latents for all 3 windows (clean `0` flashes, `0` cuts) are already rendered and saved:
- `w01` (`espresso.webm @ 22.250 + 10.125 s`): `$H3_OUTPUT_DIR/Video/kurt_espresso_3win_20261201/w01/pass1_video_00001_.latent` + `pass1_kinematic_00001-audio.mp4`
- `w02` (`espresso.webm @ 32.250 + 10.125 s`): `$H3_OUTPUT_DIR/Video/kurt_espresso_3win_20261201/w02/pass1_video_00001_.latent` + `pass1_kinematic_00001-audio.mp4`
- `w03` (`espresso.webm @ 41.750 + 10.125 s`): `$H3_OUTPUT_DIR/Video/kurt_espresso_3win_20261201/w03/pass1_video_00001_.latent` + `pass1_kinematic_00001-audio.mp4`

## 2. Window-1 (`w01`) Pass-2 Shootout Results (`2026-12-01`)

Using [`docs/cross_modal_reinterpretation.md`](../cross_modal_reinterpretation.md) Regime-B `split_block = 38` firewall (`melody_source="ref_audio_2"`, `melody_gain_late = 0.0`, `timbre_gain_late = 2.5`, `melody_end_percent = 0.48`, `end_percent = 1.0`, `melody_clean_level = 1.0`, no `QueryRouter`):
- `cover_fw_s38_muxed.mp4`: raw `espresso.webm (-10 dB)` -> Kurt baritone + real lyrics (`181.8 Hz`, `21.7%` jumps), some bass-chord rub (`62.3% < 220 Hz` in source).
- `cover_fw_s38_eq_muxed.mp4`: zero-prep `AudioEqualizer3Band(250–4500 Hz) + -10 dB` -> cleaner acoustic guitar + brush groove, `+0 ms` envelope lock (`+0.5492` on `3..10.1 s`), `20.1%` jumps.
- `cover_fw_s38_voc_muxed.mp4`: `full_voc_32k.wav @ 1.05 + 10.125 s` (`-4 dB` -> `-18.6 dBFS` RMS) -> warmest *MTV Unplugged* chords (`-3 st`, `0.5493`), lowest pitch jumps (`16.5%`), strongest opening-3s envelope lock (`+0.5326`).

## 3. Recommended Next Steps (Next Session)

0. **Added 2026-12-02:** the `<Audio>` slot swap (`melody_source="ref_audio_1"`) is no gain by the owner's ear (tin-can on `arm3`, indistinguishable on `w01`), and the owner's best Espresso cover so far is still `$H3_OUTPUT_DIR/Video/cover_proofs_20261201/kurt_espresso_raw_243f/cover_muxed.mp4`, which sounds better than every `w01` arm ([`bench/results/2026-12-02_pass1_flash_cause_and_audio_slot_swap.md`](../../bench/results/2026-12-02_pass1_flash_cause_and_audio_slot_swap.md); muxes in `$H3_OUTPUT_DIR/Video/cover_slot_swap_20261202/`). Keep `MiniMaxH3AudioAttentionGain` off any re-rendered Pass 1 (it is the flash cause). **Later on 2026-12-02:** `kurt_espresso_raw_243f` is one good draw in four (three more seeds of its Pass 2 have late lip sync and gibberish by the owner's ear), and the same recipe with `[Shot 2]` removed from both prompts (`$H3_OUTPUT_DIR/Video/cover_one_shot_20261202/cover_one_shot_muxed.mp4`) is better than every other render of the day, though slightly off key; adding `(S1)` and the `<d>` lyrics to its Pass 1 and changing nothing else (`$H3_OUTPUT_DIR/Video/cover_one_shot_lyrics_p1_20261202/s420242/cover_s420242_muxed.mp4`) is probably the best yet by the owner's ear ([`bench/results/2026-12-02_cover_one_shot_per_window.md`](../../bench/results/2026-12-02_cover_one_shot_per_window.md)).

1. **Test gravelly chorus `<Audio 1>` on `w01` (reusing `w01/pass1_video_00001_.latent`, zero Pass-1 render):** Swap `<Audio 1>` from `unplugged_compressed.mp4 @ 75.50 + 4.75 s` (quiet verse) to **`44.50 + 4.75 s`** (*"What else should I be?"*, ending on `-17.2 dB` rest at `49.00 s`) or `44.50 + 8.00 s` (*"All apologies!"* if trimmed `<= 4.875 s` to fit the `15.0 s` Ref2VA budget) to trade polite lounge smoothness for Kurt's real chorus grit.
2. **If moving to full 3-window cut (`w01 -> w02 -> w03`):** Re-slice `w01` `source_start_s` to **`22.500`** (`32.625 s` end catches `"-so"` before the `-15.5 dBFS` breath at `32.750 s`, avoiding the `32.375 s` mid-word chop), inspect `w02`/`w03` phrase ends in `0.125 s` bins, align stitched joins to `3k`-frame (`0.125 s`) boundaries, and optionally fold `preserve_lip_sync` into [`audio_ref_router.py`](../../audio_ref_router.py)'s single `Q_aud` SDPA pass or enable [`MiniMaxH3ArticulationRouter`](../../steering/lse_surgery.py) on any re-rendered Pass 1.

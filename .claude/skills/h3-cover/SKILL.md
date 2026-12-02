---
name: h3-cover
description: Route any music cover, voice/style audio reinterpretation, or 2-pass AV cover work in this repo -- "make a cover", "have <person> sing <song>", "why does this cover sound like karaoke or off-key", "how should AudioRefRouter be configured", "slice <Audio 1> or <Audio 2>", "preflight cover inputs", "stitch cover windows" -- to the files that own each answer and the checks that verify them. Points at them; restates nothing that could drift.
reviewed: 8301e43f
---

# Working on an H3 Music Cover

Nothing here is a rule. Each line names the file that is. **If a line here
disagrees with the file it names, the file is right and this skill is stale.**
Name sections, not rules: a rule restated here is a second place to edit.

## The one authority

`docs/cross_modal_reinterpretation.md` is the master guide and source of truth
for 2-pass MiniMax H3 covers (`Pass 1` `MiniMaxH3FreezeAudio` -> `Pass 2`
`MiniMaxH3AudioRefineMask` + `MiniMaxH3AudioRefRouter` -> `MiniMaxH3DecodeAudio`),
including the 2-regime router law (`Regime A` release-only vs. `Regime B`
`split_block=38` late-block firewall), `<Audio 2>` bass/chord hygiene,
prompt minimalism, matched `<Audio 1>` vocal energy, and falsified paths.

## By what you are doing

**Checking pending cover state before queuing anything.** List
`docs/handoffs/README.md`'s folder (`docs/handoffs/`) for active cover
handoffs and check [`README.md`](../../../README.md) row 1 ("Open & Active
Research and Experiments") before starting fresh renders.

**Configuring `MiniMaxH3AudioRefRouter` and choosing Regime A vs. B.** Read
`docs/cross_modal_reinterpretation.md` §2–§4.4 and inspect
[`audio_ref_router.py`](../../../audio_ref_router.py) (`MiniMaxH3AudioRefRouter`,
the `Q_aud` side-SDPA composition law vs. `MiniMaxH3QueryRouter` /
`MiniMaxH3ClauseVolume`). Always use `melody_source="ref_audio_2"` (`t < 0`),
never `"cond_audio"` (`t >= 0`, falsified memorization trap in
`docs/research/postmortems/2026-11-28_span_music-cover-audio-2026-11-27-28.md`).

**Selecting, slicing, and leveling `<Audio 1>` and `<Audio 2>`.**
`docs/core/h3_audio_rules.md` (`h3_audio_rules.py`) and
`docs/core/h3_frame_rules.md` (`h3_rules.py`) own the `39 + 51m` dual-clock
video grid (`24.0 fps`), `0.250 s` `5-clock` ref grid, `<= 15.0 s` Ref2VA budget,
and empirical RMS / crest / `3–8 kHz` air thresholds. Before queuing, check
`docs/cross_modal_reinterpretation.md` §4.1 & §4.4 for `0.125 s` (`3f`) phrase-end
inspection, opening pre-roll, `<Audio 1>` chorus-vs-verse energy matching, and
`$H3_INPUT_DIR` vocal-stem vs. `AudioEqualizer3Band` choices.

**Writing the Pass-1 and Pass-2 prompts.** `docs/prompting/06_singing_text_markers_and_audio.md`,
`docs/prompting/09_references_ref2va.md`, and `docs/cross_modal_reinterpretation.md`
§4.1–§4.3 own `(S1)` speaker attribution, `<d>[Language] ...</d>` placement in
both passes, single-shot framing, and avoiding adjective-bloat pitch collapse.
See `docs/research/2026-12-01_cover_transformation_trace_and_gap_map.md` for the
end-to-end RoPE, mask, and `<d>` showdown trace.

**Building graphs and running preflight.** `bench/h3_cover.py` is the canonical
2-pass Pure Base-28 cover graph builder (`build_pass1_graph`,
`build_pass2_graph`), `bench/preflight_transform.py` inspects the full graph
(video, canvas, latents, and audio refs), and `bench/preflight_audio.py`
audits standalone slices and rendered `.flac` / `.mp4` outputs.

## Before trusting a cover result

- Verify inputs and outputs with `bench/preflight_transform.py` and listen
  directly via native `read_file` alongside matched-seed side-by-side audits
  (`AGENTS.md`).
- When touching cover builders or audio rules, run `bench/check_h3_cover.py`,
  `bench/check_audio_rules.py`, and `bench/check_music_cover_routing.py`.

`bench/check_skill_routes.py` reports when a file named here has changed
since `reviewed` above; re-read this skill against it and bump the commit.

---
name: h3-cover
description: Route any music cover, voice/style audio reinterpretation, 1-pass dual-channel unfreeze, or 2-pass AV cover work in this repo -- "make a cover", "have <person> sing <song>", "why does this cover sound like karaoke or off-key", "how should AudioRefRouter be configured", "slice <Audio 1> or <Audio 2>", "preflight cover inputs" -- to the files that own each answer and the checks that verify them. Points at them; restates nothing that could drift.
reviewed: 70726220
---

# Working on an H3 Music Cover

Nothing here is a rule. Each line names the file that is. **If a line here
disagrees with the file it names, the file is right and this skill is stale.**
Name sections, not rules: a rule restated here is a second place to edit.

## The one authority

`docs/cross_modal_reinterpretation.md` is the master guide and source of truth
for Pure-H3 (undistilled Base `euler`/`simple`, `denoise = 1.0`; `--steps 28`
in all verified open proofs, `16` vs `28` A/B `[OPEN]`) 2-pass covers (`Pass 1`
`MiniMaxH3FreezeAudio` -> `Pass 2` `MiniMaxH3AudioRefineMask` +
`MiniMaxH3AudioRefRouter` -> `MiniMaxH3DecodeAudio`, supporting `2`-ref or
`3`-ref `<Audio 1..3>` within `<= 3` clips / `<= 15.0 s` / `<= target_dur` per
clip) and experimental/parked §3.5 1-pass dual-channel unfreeze covers
(`dual_channel_cover.py`), including the 2-regime router law (`Regime A`
release-only vs. `Regime B` `split_block=38` late-block firewall), `<Audio 1..3>`
hygiene, prompt minimalism, falsified paths, and the §4.5 `2026-12-03` empirical
table + explicit `[OPEN]` questions. Always-on cover bans (no Audio SDEdit /
Pika-6 covers, no `preserve_lip_sync` on Pass-2 music covers with `<Audio N>`
refs, no ultra-dry `-65 dBFS` vocal in `<Audio 1>`) live in
`docs/core/h3_fundamentals.md` and `bench/preflight_transform.py`.

## By what you are doing

**Checking pending cover state before queuing anything.** List
`docs/handoffs/README.md`'s folder (`docs/handoffs/`) for active cover
handoffs and check [`README.md`](../../../README.md) row 1 ("Open & Active
Research and Experiments") before starting fresh renders.

**Configuring `MiniMaxH3AudioRefRouter` (Regime A vs. B, `2`-ref vs. `3`-ref) or experimental `dual_channel_cover`.**
Read `docs/cross_modal_reinterpretation.md` §2–§4.5 and inspect
[`audio_ref_router.py`](../../../audio_ref_router.py) (`MiniMaxH3AudioRefRouter`,
the `Q_aud` side-SDPA composition law vs. `MiniMaxH3QueryRouter` /
`MiniMaxH3ClauseVolume`; keep `MiniMaxH3QueryRouter(..., preserve_lip_sync)` off
on all Pass-2 music covers with `<Audio N>` refs; in `3`-ref mode keep the
dropped guide in `<Audio 2>` and persistent bed in `<Audio 3>`) or
[`dual_channel_cover.py`](../../../dual_channel_cover.py) for the parked/experimental
1-pass option. Always use `melody_source="ref_audio_2"` (`t < 0`), never
`"cond_audio"` (`t >= 0`, falsified memorization trap in
`docs/research/postmortems/2026-11-28_span_music-cover-audio-2026-11-27-28.md`).

**Selecting, slicing, and leveling `<Audio 1>`, `<Audio 2>`, and optional `<Audio 3>`.**
`docs/core/h3_audio_rules.md` (`h3_audio_rules.py`),
`docs/core/h3_references.md`, and `docs/core/h3_frame_rules.md` (`h3_rules.py`)
own the `39 + 51m` dual-clock video grid (`24.0 fps`), `0.250 s` `5-clock` ref
grid, `<= 3` clip / `2–15 s` / `<= 15.0 s` Ref2VA budget, SGLang `frame_count / 24`
per-clip cap, and empirical RMS / crest / `3–8 kHz` air thresholds. Before
queuing, check `docs/cross_modal_reinterpretation.md` §4.1, §4.4, & §4.5 for
`0.125 s` (`3f`) phrase-end inspection, opening pre-roll, `<Audio 1>` full-mix
vs. vocal-only + `<Audio 3>` tradeoffs (and open questions), and `<Audio 2>` /
discarded Stage-1 guide vocal-stem vs. `AudioEqualizer3Band` choices.

**Writing the Pass-1, Pass-2, and dual-channel prompts (and locking lip-sync).**
Never use boilerplate prompt templates — `bench/h3_cover.py` requires real
authored `.txt` prompt files (`--prompt-file`, `--pass1-prompt-file`,
`--pass2-prompt-file`, validated by `bench/h3_cover.py::load_and_validate_prompt`).
Follow `docs/prompting/prompting.md` (the `h3-prompt` skill),
`docs/prompting/06_singing_text_markers_and_audio.md`,
`docs/prompting/09_references_ref2va.md`, and
`docs/cross_modal_reinterpretation.md` §4.1–§4.3 (including the **Verified
Lip-Sync Recipe** in §4.2: `39 + 51m` dual-clock + isolated vocal in Pass-1
`FreezeAudio` + verbatim `<d>[Language] ...</d>` and `(S1)` in both passes +
single `[Shot 1]` + `QueryRouter` OFF on Pass 2 + undistilled Base `denoise=1.0`;
never describe both `<Audio 1>` and `<Audio 2>` as competing vocal references
for `(S1)`). See `docs/research/2026-12-01_cover_transformation_trace_and_gap_map.md`
for the end-to-end RoPE, mask, and `<d>` showdown trace.

**Building graphs and running preflight.** `bench/prep_audio.py` prepares
cached `32 kHz` float32 stems and emits typed `manifest.json` packs
(`cover-pack`). `bench/h3_cover.py` consumes `--cover-pack <manifest.json>` (or
explicit `--source-audio` / `--pass2-source-audio`) as the canonical 2-pass
(`--mode 2pass`: `build_pass1_graph`, `build_pass2_graph`, mirrored as a
song-agnostic 1-click ComfyUI workflow in
[`workflows/h3_ref2v_3ref_cover_2pass_api.json`](../../../workflows/h3_ref2v_3ref_cover_2pass_api.json)),
1-pass joint (`--mode 1pass`), and experimental/parked 1-pass dual-channel
audio unfreeze (`--mode dual_channel`,
[`dual_channel_cover.py`](../../../dual_channel_cover.py) :: `MiniMaxH3FreezeAudioChannel` ->
`SplitSigmas` -> `MiniMaxH3UnfreezeAudioChannel`, shipped in
[`workflows/h3_ref2v_dual_channel_cover_api.json`](../../../workflows/h3_ref2v_dual_channel_cover_api.json))
cover graph builder. `bench/preflight_transform.py` inspects the full graph
(video, canvas, latents, and audio refs), and `bench/preflight_audio.py`
audits standalone slices and rendered `.flac` / `.mp4` outputs.

## Before trusting a cover result

- Verify inputs and outputs with `bench/preflight_transform.py` and listen
  directly via native `read_file` alongside matched-seed side-by-side audits
  (`AGENTS.md`).
- When touching cover builders or audio rules, run `bench/check_h3_cover.py`,
  `bench/check_dual_channel_cover.py`, `bench/check_audio_rules.py`, and
  `bench/check_music_cover_routing.py`.
- Never use `bench/probe_yin_f0_drift.py` (solo-speech `M2` triage; refuses
  polyphonic mixes) to judge a cover or read register on accompanied audio —
  see `docs/cross_modal_reinterpretation.md` §4.4 ("Definitively Falsified /
  Do-Not-Use").

## Updating or repairing this skill

1. **Cover recipe or builder changed:** Update the owning source first —
   `docs/cross_modal_reinterpretation.md` (router regimes, `<Audio 1>`/`<Audio 2>`
   hygiene, prompt rules, newly falsified traps) or `bench/h3_cover.py` +
   `bench/check_h3_cover.py` (graph builder and tests) — never hardcode rules
   inside `.claude/skills/h3-cover/SKILL.md`.
2. **Stale or broken routes (`bench/check_skill_routes.py`, `bench/check_doc_links.py`):**
   Both gates run in `bench/run_checks.py` (`ALWAYS`). `bench/check_doc_links.py`
   fails immediately if a linked file or `::Symbol` moves or disappears;
   `bench/check_skill_routes.py` fails on missing backticked routes and flags
   `REVIEW` (`--strict` exits `1`) whenever a routed file changed after
   `reviewed:` above. Re-read this skill against the changed file, update any
   moved pointers, and bump `reviewed:` to `git rev-parse --short HEAD` (either
   in the same commit as the source edit or in a follow-up review commit).
3. **Missing `agy` discovery on a fresh clone or worktree:** `.claude/skills/h3-cover/SKILL.md`
   is git-tracked, while `.agents/` is gitignored and is where Antigravity (`agy`)
   discovers workspace skills. Restore the relative symlink with:
   `mkdir -p .agents/skills && ln -sfn ../../.claude/skills/h3-cover .agents/skills/h3-cover`.

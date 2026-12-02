---
date: 2026-12-02
lane: cover
verdict: Rewriting the best Espresso cover's Pass-2 prompt to match its references made it worse by the owner's ear (off tune, awful, lip sync late). The owner's diagnosis of the best run itself is two shots in one 243-frame window; its Pass-1 video has no cut, so both of its prompts describe a cut the video never makes. A one-shot pair and three more seeds of the best run are queued.
---

# One shot per window: the best Espresso cover's prompts (`2026-12-02`)

Base: `$H3_OUTPUT_DIR/Video/cover_proofs_20261201/kurt_espresso_raw_243f/`, the owner's best Espresso cover so far ([`2026-12-02_pass1_flash_cause_and_audio_slot_swap.md`](2026-12-02_pass1_flash_cause_and_audio_slot_swap.md), "Owner's listen"). Its Pass 2 replays bit-identical on today's code (`cover_honest_prompt_20261202/best_replay`). Scripts and their outputs are under `data/h3_cover_proofs_20261202/`.

## Frame and audio rules

Read against [`docs/core/h3_frame_rules.md`](../../docs/core/h3_frame_rules.md) and [`docs/core/h3_audio_rules.md`](../../docs/core/h3_audio_rules.md). Every render here is the best run's graph with the changes named below and nothing else:

- `length = 243`: on `17n + 5` and `39 + 51m`, `72` video latent steps, `405` audio tokens, `324,000` samples.
- Pass 1 freezes `espresso.webm` from `22.75 s`. No `MiniMaxH3AudioAttentionGain` on either pass.
- `<Audio 1>` `unplugged_compressed.mp4` `75.50 + 4.75 s`; `<Audio 2>` `espresso.webm` `22.75 + 10.175 s` (`10.125 s` plus the resample margin). Budget `14.875 s`.

## 1. A prompt that matches the references (`p2_honest`)

The best run's Pass 2 with only its prompt rewritten (`cover_honest_prompt_20261202/p2_honest/`). The rewrite changed seven things at once: the `<Audio 1>` role, the `<Audio 2>` role, the summary, both audio retention lines, two shots made into one with a camera push-in, the two lyric spans joined into one `<d>`, and `overall_soundscape` naming the guitar and the room.

**The owner's listen:** off tune, sounds awful, and the lip sync is late.

`vocal_lag.py` finds no whole-clip offset in either render against Espresso's isolated vocal, which is what the Pass-1 lips were made to (`vocal_lag_best_vs_p2_honest.json`). Whatever the owner hears as late is not a whole-clip shift this measure sees; the ear stands.

**Reading.** A prompt change at a matched seed is a different sample, and this one changed seven things, so it says nothing about any one of them. It does not support the thesis that a reference-matched prompt helps, and it does not refute it.

## 2. Two shots in one window

**The owner (`2026-12-02`):** the best run is still probably the best, but its flaws likely come from putting two shots into a single window without aligning to the frame rules.

- Both of the best run's prompts carry `[Shot 2] The shot cuts as <Subject 1> leans into the microphone in a close-up side angle ...`; Pass 2 splits the lyrics at that cut.
- Its Pass-1 video has no hard cut (`cut_check.py`, `cut_check_best_and_w01.json`): the lowest frame-to-frame colour-histogram overlap is in the same range as `w01`'s, whose prompt had one shot. The model rendered one continuous push-in from a medium shot to a close-up. So both prompts describe a cut the video never makes, and Pass 2 was told its lyrics change at a boundary that is not there.
- The house rule keeps times off shot headers ([`docs/prompting/prompting.md`](../../docs/prompting/prompting.md) §3.1), so a second shot inside one window lands wherever the model puts it, never on a chosen `17`-frame clip boundary. The masked-V2V lane renders one shot per window ([`docs/masked_v2v.md`](../../docs/masked_v2v.md), "A shot, made whole").

## 3. Queued

- `cover_best_seeds_20261202/s11`, `s22`, `s33`: the best run's Pass 2 at three other seeds, on the best run's Pass-1 latent. Whether the best run is a recipe or one draw.
- `cover_one_shot_20261202/`: the best run with `[Shot 2]` removed from both prompts (Pass 2's two lyric spans joined into one `<d>`), seed `420242`, new Pass 1 and Pass 2. The one change is the shot count.

Both await the owner's listen.

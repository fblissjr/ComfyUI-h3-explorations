---
date: 2026-12-02
lane: cover
verdict: The best Espresso cover (kurt_espresso_raw_243f) was one good draw in four; the same graph at three other seeds has late lip sync and gibberish or off-key singing by the owner's ear. The same recipe with [Shot 2] removed from both prompts, at the best run's seed, is slightly off key but better than every other render of the day. Three rewrites of Pass 2's prompt alone, each on a fixed Pass-1 video at the matched seed, were all worse by the owner's ear. Adding (S1) and the <d> lyrics to Pass 1's shot line, and changing nothing else, is probably the best render yet by the owner's ear. None of the day's renders is good by the owner's ear: "they all suck, just some worse than others".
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

## 3. The best run at other seeds

`cover_best_seeds_20261202/s11`, `s22`, `s33`: the best run's Pass 2 at three other seeds, on the best run's Pass-1 latent, nothing else changed. Output levels all pass (`bench/preflight_audio.py --role output`).

**The owner's listen:**

- `s11`: lip sync off, off key and off tune.
- `s22`: a little better, but he sings gibberish; lip sync off.
- `s33`: much like `s22`, gibberish; lip sync off.

**Reading.** The best run is one good draw in four, not a recipe. Every comparison made against it on `2026-12-01` and `2026-12-02` was one draw against one draw ([`docs/ops/eval_comparison.md`](../../docs/ops/eval_comparison.md), "What it must not be used for").

**Do the lyrics match the frozen slice?** Yes. Gemini listened to the slice Pass 1 freezes (`espresso.webm` from `22.75 s`) and to Espresso's isolated vocal over it: the window holds the four chorus lines of the `<d>` text, from just after the start of "Now" to the end of "espresso"; "Move it up" starts after the window. A level map of the stem had suggested otherwise; the listen settles it.

**Lip sync.** All four takes share one Pass-1 video, so seed-to-seed differences come from Pass 2. That Pass 1 had no lyrics, which [`docs/cross_modal_reinterpretation.md`](../../docs/cross_modal_reinterpretation.md) §4.2 already names as why its mouths miss ("Putting `<d>` into both Pass 1 and Pass 2 fixes the Pass-1 mouth clock").

## 4. One shot per window

`cover_one_shot_20261202/`: the best run with `[Shot 2]` removed from both prompts (Pass 2's two lyric spans joined into one `<d>`), seed `420242`, new Pass 1 and Pass 2. Pass 1 has no flash at the `17k` frames (`luma_jumps.py`) and no cut (`cut_check.py`); its camera pulls back from the close-up to the medium shot, where the best run pushed in.

**The owner's listen:** slightly off key, but better than every other render of the day.

**Reading.** One draw, so it shows that one shot per window CAN help, not that it does in general. Its Pass 1 still has no lyrics, copied from the best run.

## 5. Lyrics in Pass 1

`cover_one_shot_lyrics_p1_20261202/s420242/`: `cover_one_shot_20261202` with one change. Pass 1's shot line gains `(S1)` and the `<d>` lyrics, in the builder's form (`bench/h3_cover.py::build_cover_prompt`):

```text
[Shot 1] <Subject 1> (S1) sings earnestly into a black dynamic microphone on a warm candlelit stage while strumming his acoustic guitar: <d>[English] Now he's thinkin' 'bout me every night, oh, is it that sweet? I guess so. Say you can't sleep, baby, I know, that's that me espresso.</d>
```

Pass 2 is the same graph, reading this Pass 1's latent. The two graphs differ only in that line and the file paths (diff of the saved `pass1_graph.json` and `pass2_graph.json`). Pass 1 has no flash at the `17k` frames (`luma_jumps.py`) and no cut (`cut_check.py`), and the output level passes (`bench/preflight_audio.py --role output`).

**The owner's listen:** "probably the best we got".

**Reading.** One draw, at the base run's seed. A planned second seed was dropped by the owner's rule of the same day: a change that does not work on one seed does not work, so no second draws are queued. It is the first ear-checked render to follow [`docs/cross_modal_reinterpretation.md`](../../docs/cross_modal_reinterpretation.md) §4.2 (`<d>` in both passes).

## 6. Next: the prompt cut down to the references

The owner, after section 5: trim the prompt down to what each reference is and what it is used for, in `subject_definitions`, `summary` and `retention_analysis`. Each step below starts from section 5's graphs at seed `420242` and changes only the prompt text. Each has a `p2_on_best` arm, the new Pass 2 on section 5's own Pass-1 video, and an `s420242` arm, the new text in both passes. Texts are `pass1.txt` and `pass2.txt` in each folder.

| Step | Folder under `$H3_OUTPUT_DIR/Video/` | Rendered |
| :--- | :--- | :--- |
| Minimal: a label keeps one meaning in every section ([`vendor_guides/ref_en.md`](../../vendor_guides/ref_en.md), line 35), no negatives, no lyric tokens, the masked lane's lip-sync sentence in Pass 1 | `cover_minimal_prompt_20261202/` | only `p2_on_one_shot` (on `cover_one_shot_20261202`'s video); `s420242` stopped for the next step |
| Trimmed: body-part lists, the lip-sync sentence and repeated roles cut; guitar, cardigan and stage kept | `cover_trimmed_prompt_20261202/` | only `p2_on_best`; `s420242` stopped for the next step |
| Strict: only the subject's hair and where the appearance comes from, what each `<Audio>` is for, one style line, and the `<d>` words; nothing of guitar, clothing or stage (the fun lane's form, `bench/load_text.py`) | `cover_strict_prompt_20261202/` | `p2_on_best` and `s420242` |
| Explicit: each reference says what it contains and exactly what is kept from it, as the vendor's own example does (`vendor_guides/ref_en.md`, section 7); the stage is `<Subject 2>`; `<Audio 2>` is named as a woman singing a pop chorus, and its sung melody, lyric rhythm and tempo are what is taken | `cover_explicit_prompt_20261202/` | none: held after the owner's verdict below, its Pass 1 interrupted on start. Only `s420242` was planned: section 5's video shows the candlelit stage of the old text, so a Pass-2-only arm on it would describe a stage it does not show |

**The owner's listen:** the trimmed and the strict `p2_on_best` both "suck". With `p2_honest` (section 1), that is three rewrites of Pass 2's text alone, on a fixed video at the matched seed, and all three were worse.

**Reading.** Each Pass-2-only arm changed the text away from the one that made its frozen video: section 5's video was rendered from "a warm candlelit stage ... strumming his acoustic guitar", which its Pass 2 repeats. The trimmed text names a blue and violet stage that video does not show, and the strict text names almost nothing of it. The `s420242` arms keep each pass's text matched to the video it makes, so they are the test of the shorter texts. This is a reading, not a measured cause.

**The owner, after these:** "they all suck dude, just some worse than others". The strict `s420242` pair rendered (no flash at the `17k` frames, no cut, output level passes) and was not judged separately. Prompt variants are stopped: none moved a render from bad to good. The audio inputs (raw Espresso as `<Audio 2>`, the quiet `75.50 + 4.75 s` Kurt verse as `<Audio 1>`, the `0.40` release) are unchanged since `2026-12-01`.

The trimmed step kept the guitar on the strength of one line in [`docs/cross_modal_reinterpretation.md`](../../docs/cross_modal_reinterpretation.md), that stripping it leaves thin, dry karaoke. That line had no render or record behind it and is retracted there.

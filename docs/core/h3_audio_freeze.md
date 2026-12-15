# Freezing a known audio track: audio-driven video on MiniMax H3

last updated: 2026-12-15 (`MiniMaxH3FreezeAudio` gained `frozen_rows = noised`, section 2, "Two ways to show the model a frozen row"; rendered the same day on two Pika freeze graphs, where the owner could not tell the two apart); 2026-11-25 (`compile_audio_redub(isolate_visuals=True)` `7a7693d0` — uncached `MiniMaxH3AudioRefineMask` + `MiniMaxH3QueryRouter(audio_conditioning=..., aud_to_vid_gain=0.0)` cuts frozen-video redub water hiss `5.8x` in [`../../../bench/results/2026-11-25_query_router_step1_bidirectional.md`](../../bench/results/2026-11-25_query_router_step1_bidirectional.md)); 2026-11-16 (section 4: causal `seam_taper` context schedule, zero-mask context pin, timeline-scoped DiT `section_anchor` + `0.33` release, mass-conserving LSE subset attention balance, and `0-29` `AudioAttentionGain` scoping + idempotency guard; 6-step Pika verification records under `bench/results/2026-11-16_*`); 2026-11-04 (the PDD8 graphs of this lane retired: the note below); 2026-11-04 (section 8: the sglang scheduler citation repointed, the no-noise claim narrowed to base H3, the trajectory refusal reworded to sglang's current one; section 2: sglang's audio-derived duration narrowed to a request with no duration); 2026-10-08 (section 8 re-read at a newer sglang head, one sentence narrowed with a dated note); 2026-10-04 (section 4, the song node's `source`: masked video to video; `docs/masked_v2v.md` is the lane's current map); 2026-09-27 (section 5 idea 9, the TaoMate adapter, removed with that lane); 2026-09-25 (dated notes in sections 3 and 5); 2026-09-15

**The owner of this lane.** Opened 2026-09-12 by the owner: drop a song of any
length, keep it exactly, and have the picture move to it, the way the owner's
LTX 2.3 pack (`ComfyUI-AudioLoopHelper`, a sibling custom node, not part of
this repo) does with a per-stream `noise_mask` and an integer-latent loop.
This page says what the mechanism is on H3, what already exists on this box,
the plan in order, and every idea worth a render, each with a confidence.
Nothing here has rendered yet; every claim is a source read, cited, until a
dated record under `bench/results/` says otherwise.

> **Dated note, 2026-11-04: the PDD8 graphs this page names are retired.**
> The owner retired PDD from primary use that day (`roadmap.md`, "Closed
> lanes"). `h3_candidate_t2v_pdd8_baked_audio_freeze` (and its `_gain` and
> `_guide` twins), `h3_text_to_video_audio_freeze_song_pdd8`, `_song_ref_pdd8`
> and `_song_lists_pdd8`, and `h3_video_to_video_masked_song_pdd8` are in git
> at `358e6199`. The base graphs stay: `h3_text_to_video_audio_freeze`,
> `h3_first_frame_to_video_audio_freeze`, `h3_text_to_video_audio_freeze_2windows`
> and `h3_text_to_video_audio_freeze_song`, and the masked lane's ref2va graphs.
> The guide rows, a reference still on the song node and prompt lists on its
> sections are node inputs with no shipped graph now. Where the text below says
> a PDD8 graph is the chain or the graph, read it as the record of that time.

The day's postmortem and session log are under `internal/` (gitignored):
`internal/postmortems/2026-09-12_session_audio-freeze-lane.md` and
`internal/log/log_2026-09-12.md`.

Read first: [`h3_geometry_and_nodes.md`](h3_geometry_and_nodes.md) for the two
clocks and the frame grid, [`h3_references.md`](h3_references.md) "Audio
references" for how core encodes audio and where it crops, and
[`research/sglang_h3_pipeline.md`](../research/sglang_h3_pipeline.md) for the
vendor's serving path.

---

## 1. LTX and H3 are different machines, and the freeze means different things

The owner's LTX pack freezes audio by holding one of two streams still while
cross-modal bridges feed it across. H3 has no second stream and no bridge: it
is a single-stream transformer over one packed sequence of text, conditioning
rows, audio rows and video rows, with full attention across all of them
(module docstring, `comfy/ldm/minimax/model.py`). Audio and video share one
time axis through the position ids: `FRAME_RESCALE` audio latent frames per
pixel frame, one position per audio latent frame (`PackedLayout.__init__`,
same file). Each stream has its own sigma shift, video and audio, declared in
the DiT constructor, and the sampler carries the audio latent on the video
schedule through a change of variable (`MiniMaxH3Model.forward`, the
`audio_scale` block).

What a per-stream mask does on H3, all in core (ComfyUI 0.35.0, read
2026-09-12):

- `comfy/samplers.py::CFGGuider.sample` unbinds a nested `noise_mask` into one
  mask per stream and packs them with the latents.
- `comfy/model_base.py::MiniMaxH3.denoise_mask_conds` pools each mask to the
  token grid, quantises to a 1/256 grid, and drops a stream's mask entirely
  when every value is within a thousandth of one.
- `MiniMaxH3.scale_latent_inpaint` re-injects the clean latent into masked
  rows every step: video at the visual conditioning timestep, audio rescaled
  through the schedule carry so the model sees it clean.
- `MiniMaxH3Model._forward` gives each masked row its own timestep,
  `1 - m * sigma`, clamped at the conditioning timestep. A row with mask zero
  is a clean token at its target position, which is how H3 represents its own
  keyframe and reference rows.

So the abstraction is the one the LTX pack uses, and the plumbing is native.
The semantics are H3's own conditioning-row semantics applied to target rows.

**Why it is less of a leap than "zero-shot" suggests.** The audio shift is
smaller than the video shift, so at every step of an ordinary render the audio
rows already sit at a lower sigma than the video rows (`time_shift_sigma`,
`comfy/ldm/minimax/model.py`). A fully clean track is the far end of a
direction the model trains along in every run, not a foreign regime. What the
release did not train is the exact case: sglang's fl2va task profile admits
image keyframes only (`coderef/sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/task_profiles.py::MINIMAX_H3_TASK_PROFILES`,
the fl2va row), and DiffSynth's audio-input embedder runs only under
`scheduler.training`
(`coderef/DiffSynth-Studio/diffsynth/pipelines/minimax_h3_audio_video.py::MiniMaxH3Unit_InputAudioEmbedder`).
DiffSynth's inference retake path does what core does, timestep one on masked
rows (`model_fn_minimax_h3`, the `denoise_mask_audio` lines), so both
implementations treat this as inpainting.

---

## 2. Three mechanisms on this box, and a hybrid

| mechanism | where the audio sits | final track | model | trained? |
|---|---|---|---|---|
| **mask freeze** | target audio rows, mask zero | yours, exact if the original waveform is muxed at output | fl2va or ref2va | adjacent: conditioning-row semantics on target rows |
| **reference audio** | reference segment, `<Audio N>: fully_copy` in the prompt ([`prompting.md`](../prompting/prompting.md) §9.8 vocabulary) | regenerated; when a request gives no duration, sglang derives the target duration from the one reference that has an audio stream, and refuses if there is not exactly one (`duration_from_audio_reference` in the same task table; `coderef/sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/prequeue.py::_resolve_deferred_temporal_shape`). *Corrected 2026-11-04: this cell used to say sglang "derives the target duration from it" with no condition.* | ref2va only; an audio reference cannot stand alone and the budgets cap it ([`h3_references.md`](h3_references.md), the budgets paragraph) | yes, the release's path |
| **guide audio** | keyframe conditioning rows anchored at a frame index (`comfy_extras/nodes_minimax_h3.py::MiniMaxH3AddGuide`, the `audio` input) | regenerated | fl2va | no: a ComfyUI extension with no counterpart in sglang or the release |
| **hybrid** | reference audio *and* the same track frozen in the target rows | yours | ref2va | the reference says what the track is, the mask guarantees it |

**The frozen latent is a control signal, not the deliverable.** The audio VAE
round trip is lossy (DAC-lineage encoder, BigVGAN decoder,
`comfy/ldm/minimax/audio_vae.py`), so the shipped track is the original
waveform muxed at output, as the LTX pack does. Two consequences drive the
ideas in section 5: audio drift in the latent costs nothing in the file, and
the frozen latent need not be the track you ship.

### Two ways to show the model a frozen row

Added 2026-12-15, from sglang #56362 (`pin_reference_audio`, open and unreviewed that day;
[`../upstream/sweeps/2026-12-15.md`](../upstream/sweeps/2026-12-15.md), item 2). The mask freeze has one
outcome, the track on the audio rows, and two presentations of those rows to the DiT while it samples.
`MiniMaxH3FreezeAudio`'s `frozen_rows` input picks one; the two window nodes have `clean` only.

| `frozen_rows` | what the DiT is shown on a frozen row | how the row is labelled | first step |
|---|---|---|---|
| `clean` (default, core's inpaint path) | the track, no noise, every step | a condition, at the clean timestep | the whole track |
| `noised` | `lerp(track, noise, sigma_a)` at that step's audio noise level, on one fixed draw | ordinary target audio | noise alone |

- **Why it might matter.** The release did not train the exact case of a clean track on the target rows
  (section 1). `noised` shows the model audio rows as it sees its own audio mid-generation, which happen to
  resolve to the track. `clean` gives the picture the whole track from the first step, where `noised` gives it
  none until the audio level has come down; layout is decided early, so that is the trade to look for.
- **Where it lives.** On the model, not the latent: core takes both a row's label and what the sampler returns
  for it from one mask value, so a latent cannot ask for "returned as the track, labelled as a target". The node
  takes the model in and hands it back carrying a diffusion-model wrapper
  (`audio_freeze.py::noised_rows_wrapper`). With `clean` the model passes through untouched and may be left
  unwired. `noised` refuses a soft `audio_mask`.
- **Not the loose mask of idea 2.** A mask above zero lets the model own the rows and the track drifts.
  `noised` holds the rows to the track on every step; only their presentation changes.
- **What holds it.** `bench/check_freeze_audio_noised_rows.py` runs core's own sampler, inpaint path and
  `MiniMaxH3Model.forward` over a stand-in for the blocks and reads what that stand-in is handed, in both
  presentations.
- **Rendered, and the owner saw no difference.** 2026-12-15: the shipped Pika `articulation` and `beat_cut`
  freeze graphs at their shipped seed, both presentations (`data/results/2026-12-15_freeze_audio_frozen_rows/`,
  clips `Video/h3_freeze_rows_*`). All four finished and the track came back. The owner watched both pairs the
  same day: "cant tell a difference on these". `clean` stays the default and `noised` stays an option nothing
  ships with. The Base freeze graph was not run.

---

## 3. What already exists on this box

Read 2026-09-12. The two packs are installed as siblings of this repo under
ComfyUI's `custom_nodes/`, live in the render server, and are not under
`coderef/` on this date; [`wiki/references.md`](../references.md) does not
yet map them. *(2026-10-01: `ComfyUI-H3-Motion-Context-MultiRef` is no longer
installed, so its two paths below no longer resolve; they are declared absent
in `docs/ops/checks.md`.)*

- **Core**: the mask path above; `MiniMaxH3AddGuide` for guide audio;
  nested-latent noise and mask packing. Core's `_encode_ref_audio` still
  passes through the generic input crop for the H3 audio VAE
  (`comfy/sd.py` sets `crop_input` false for other VAEs and not this one), so
  a target-audio encode must pad the end to the hop first:
  `reference_conditioning.py::_encode_ref_audio_aligned` does exactly that and
  is the encoder this lane reuses.
- **`ComfyUI-H3-Motion-Context-MultiRef`** (seitanism's fork): a song node
  (`custom_nodes/ComfyUI-H3-Motion-Context-MultiRef/h3_song_audio_context.py::MiniMaxH3SongMaskedAVContext`, a path under ComfyUI, not this repo) that writes a
  master-song slice into the target audio rows, zeros the whole audio mask,
  optionally copies the previous clip's video latent tail in as a frozen
  prefix, and returns the nested mask; an extension node with a short audio
  feather at the seam (`custom_nodes/ComfyUI-H3-Motion-Context-MultiRef/existing_video_extension.py::_apply_audio_context_feather`);
  a mask-editing pair (`MiniMaxH3SetAVNoiseMask`, `MiniMaxH3ClearAVNoiseMask`);
  and the geometry fact that contexts of 39 plus multiples of 51 frames land
  on both the video run grid and the audio grid (`TECHNICAL_ARCHITECTURE.md`
  section 3, derivable from `FRAME_PER_TOKEN` and the audio rate). The
  owner's 2026-08-30 read (`internal/`, gitignored) judged the premise and the
  level of the stack right and the code not worth adopting; its V2V node
  installs a process-wide precision patch that does not retire until restart.
  The song node does not install it. Use the pack as an instrument.
- **`ComfyUI-H3-AudioRefine`**: the inverse, video frozen and audio refined,
  with a KV cache over the frozen rows. The cache does not invert usefully:
  frozen audio is a sliver of the sequence, so a step with frozen audio still
  costs a full forward.
- **This repo**: the aligned encoder above, the audio-carry probe
  (`audio_carry_probe.py`, which understands the schedule carry), the length
  rules (`h3_rules.py`), the generator and `h3_config`. No shipped graph
  writes a `noise_mask` (verified 2026-08-30, and `custom_node_gaps.md`
  section 8 excluded the looping packs from its read).
  *Stale since the freeze nodes shipped; noted 2026-09-25. A walk of
  `h3_config.graph_paths` finds shipped graphs wiring `MiniMaxH3FreezeAudio`,
  `MiniMaxH3FreezeAudioWindow` and `MiniMaxH3AudioFreezeSong`, each of which
  writes one.*

---

## 4. The plan, in order

Owner agreed 2026-09-12; rewritten the same evening once the first
verdicts were in. Process note from the owner, same day: this does not need
to be perfect scientific research. Verdicts are the owner's free-text on a
clip or a pair, the instrument sits beside them, and one dated record per
batch is enough.

**Done, and what it found.**

1. **The freeze node, its graph and its control**
   (`audio_freeze.py::MiniMaxH3FreezeAudio`,
   `workflows/h3_text_to_video_audio_freeze_api.json`,
   `bench/check_audio_freeze.py`; the pack's song node as the bit-for-bit
   control, [`../data/results/2026-09-12_audio_freeze_control.json`](../../data/results/2026-09-12_audio_freeze_control.json)).
   The node also fixes what it is given (rate, channels, level) and names
   every transform; section 9 checks its path against the vendor's.
2. **Does the picture follow a frozen track: yes, on both scenes**, on the
   owner's word ([`../bench/results/2026-09-12_audio_freeze_step2_verdict.json`](../../bench/results/2026-09-12_audio_freeze_step2_verdict.json);
   arms `bench/audio_freeze_step2_arms.json`, rows
   `data/results/2026-09-12_audio_freeze_step2_arms.jsonl`). The dancer
   "is definitely moving to the beat" at mask 0.0 and "pretty awesome" at
   0.25; the speaker's lip sync "looks good". The mechanism question is
   closed for this lane. What the same batch left open: whether the loose
   mask is better or the seed was (the pair at a second seed,
   `bench/audio_freeze_mask_seed2_arms.json`), and whether the transcript
   needs to be in the prompt (the `voice_untold` arm). The wide framing
   blurs the face, so later renders use `t2va_studio_dancer_close`.

   The lower-face instrument
   ([`../data/results/2026-09-12_audio_freeze_voice_mouth_own_audio.json`](../../data/results/2026-09-12_audio_freeze_voice_mouth_own_audio.json))
   reads the wrong thing on this scene: the silent tail is where she turns
   her head, so a fixed region sees more motion in silence than in speech
   on every arm, and this OpenCV build has no face detector. The eye is the
   verdict here; the instrument's mouth mode needs a landmark model before
   it says anything.

**Built while the owner was away, 2026-09-12 evening**, for steps 5 and 6:
`audio_freeze.py::MiniMaxH3FreezeAudioWindow` (one window of a long track,
the previous window's video latent tail copied in as frozen context, the
geometry rules in `window_geometry`), the first-frame twin
`workflows/h3_first_frame_to_video_audio_freeze_api.json`, and the API-only
two-window seam graph `workflows/h3_text_to_video_audio_freeze_2windows_api.json`
(second window fed the first sampler's output, decoded separately, the
39-frame overlap dropped, the two joined, the muxer on the track's span).
The freeze node also grew a `level` input (the level guard above).

3. **PDD8 is the iteration chain** (closed 2026-09-12 evening, owner:
   both PDD8 arms "look and sound great"; rows
   `data/results/2026-09-12_audio_freeze_pdd_arms.jsonl`). Every later
   render in this lane goes through
   `workflows/h3_candidate_t2v_pdd8_baked_audio_freeze_api.json` first; the base
   chain is for keepers.
4. **The two open pairs from step 2, answered in direction.** Loose against
   frozen at a second seed: both read good, so the seed-1 gap was the seed;
   hard freeze stays the default, the loose mask a knob
   (`data/results/2026-09-12_audio_freeze_mask_seed2_arms.jsonl`).
   Transcript against none: the untold arm works, the mouth's timing follows
   the clip, and the words in the text add polish; the still delivery was
   the prompt's. Open now: how much subject and camera motion a frozen line
   carries (three motion arms, `bench/audio_freeze_seam_and_moving_arms.json`)
   and whether more of the track without words closes the gap (the loose
   mask and guide audio, `bench/audio_freeze_untold_arms.json`).

**For the owner to judge, rendered 2026-09-12 evening and not yet judged.**
Clips are in the output share under `Video/`; the rows name each arm's graph,
prompt id and seed. One line per clip into
`bench/results/2026-09-12_audio_freeze_step2_verdict.json` is what closes each.

| clip (under `Video/`) | what it asks | rows |
|---|---|---|
| `h3_t2v_audio_freeze_2windows_seam_dancer_close_00001-audio.mp4` | the loop's first seam: two windows joined at 39 frames, about 12.75 s in. Does the join read? **Owner, 2026-09-13: "even better" than either single window; the join reads.** Recorded in the step 2 verdict file | `2026-09-12_audio_freeze_seam_and_moving_arms.jsonl` |
| `h3_candidate_t2v_pdd8_baked_audio_freeze_voice_moving_subject_pdd8_00001-audio.mp4` | subject moves during the line, camera held: lip sync intact, natural? **Owner, 2026-09-13: good.** | same |
| `..._voice_moving_camera_pdd8_00001-audio.mp4` | camera arcs, delivery still. **Owner, 2026-09-13: good.** | same |
| `..._voice_moving_both_pdd8_00001-audio.mp4` | both. **Owner, 2026-09-13: good.** | same |
| `h3_candidate_t2v_pdd8_baked_audio_freeze_untold_loose_pdd8_00001-audio.mp4` | no transcript, loose mask: more natural than the untold base arm? **Owner, 2026-09-13: the one failure. Lip sync holds for about two seconds, then she stops talking while the audio continues. Not the loose mask, which the dancer arms clear: the missing transcript, which the guide arm made up for.** | `2026-09-12_audio_freeze_untold_arms.jsonl` |
| `h3_candidate_t2v_pdd8_baked_audio_freeze_guide_untold_guide_pdd8_00001-audio.mp4` | no transcript, the clip also as guide rows **Owner, 2026-09-13: good.** | same |
| `..._guide_untold_guide_loose_pdd8_00001-audio.mp4` | both. **Owner, 2026-09-13: good.** | same |

**Built the same evening, first run still owed** (a new tool's first run is
a throwaway): the whole-track node `MiniMaxH3AudioFreezeSong`
(`workflows/h3_text_to_video_audio_freeze_song_api.json`, a 30 s look by
default; its window-length and prompt-block modes went on 2026-09-14 for the
timeline); the shot-per-window chain
(`workflows/h3_text_to_video_audio_freeze_shots.json` and
`..._shots_repeat.json`, retired unrendered on 2026-09-14: the song node's
timeline and `--- label` blocks cover them);
the audio attention gain knob (`MiniMaxH3AudioAttentionGain`,
`bench/audio_freeze_gain_arms.json` renders key and value gains of two on the
PDD8 chain). The first item tomorrow is one short run of the song graph.

**2026-09-14, the song node's second shape** (`audio_freeze_song.py`,
`loop_output.py`): it encodes the track and each distinct prompt once
before any window samples, takes reference stills with every window's
prompt, writes its window files to `<prefix>_windows/`, and embeds the prompt
and workflow in the finished file. Resume followed the same day
(`loop_resume.py`: stored windows whose inputs had not changed were reused
in order) and was removed on 2026-10-10 under the owner's rule that nothing
an earlier run made is reused by a key; every run renders every window, and
a stored window is read again only when `continue_from` names it. Prompt lists followed
(`prompt_lists.py`, `MiniMaxH3PromptList`): a `__name__` in the prompt takes
a value from a Prompt List chained into the node's `lists`, typed or read from
a file in `wildcards/` under the input directory, without repeats until the
list is used up unless the list says `random`. Every loop node fills through
the same call, and a graph built from separate nodes uses Fill Prompt Lists by
index. Then the node was simplified (owner): a `timeline` of `mm:ss label`
lines lines the windows up with the song's sections, a list moves on once per
section, one `--- label` block per label is optional, and `preview` reports
the plan without loading a model (`loop_plan.py`). The example graph is
`workflows/h3_text_to_video_audio_freeze_song_lists_pdd8_api.json`, on
`just-a-flicker.mp3` with its sections as the timeline. The module docstrings
hold the rules; `docs/next_steps.md` holds what is still owed.

**2026-10-04, a source video for the song node** (owner: take a music video,
keep its audio and everything outside one subject, replace the subject from a
reference still). The node's `source` input takes a Masked Source
(`video_mask.py`, `MiniMaxH3MaskedSource`): the track's own frames and a
per-frame mask over the subject, which core's SAM 3 nodes track from a word.
Each window then starts from the source's frames over its span, regenerates
only the masked tokens, and after the decode gets the source's own pixels back
outside them. The mechanism is core's (a latent mask is a per-token timestep,
`comfy/ldm/minimax/model.py::mask_row_values`); the module docstring says what
this pack adds and why stock `SetLatentNoiseMask` and core's mask resize are
not enough. Three things a reader should know before trusting it:

- **It is not a trained task.** The release trains t2va, fl2va and ref2va,
  and its edit is ref2va with the source as a reference block
  (`workflows/h3_ref_video_swap_api.json`). A spatial mask on a base
  checkpoint is an inference-time method in every implementation read
  (`docs/references.md`, the vllm-omni rows). What is new here is a mask
  together with a reference still.
- **One sampler per window is what carries the mask, as the graphs are
  wired.** The song chain is one; the two-sampler graphs in `workflows/daily/`
  are not, because the second sampler's starting latent is still noisy and
  core's inpaint step uses it as the clean plate
  (`comfy/samplers.py::KSamplerX0Inpaint`). A peer session (mrblue,
  2026-10-04) reproduced that on core's sampler classes with a stub model,
  and found the fix: restore the plate in the pinned rows of both streams
  between the two samplers. Neither the failure nor the fix has run on H3,
  and [`plate_restore.py`](../../plate_restore.py) (`MiniMaxH3RestorePlate`,
  later built for the masked V2V two-sampler lane) now restores the pinned
  plate between two samplers (note kept from the 2026-10-04 record: *used to
  say no node here does it yet*).
- **The mask is the body, not what the body does to the room.** The original
  subject's shadow and reflections stay in the plate.
- **The tracker's object cap counts every track it ever made**
  (`h3_config.SEGMENTER_TRACK` says where in core). A subject lost after a
  cut shows as a window whose report line says few or no tokens regenerate;
  a window with none is written from the source without sampling.

**What the afternoon of 2026-10-04 added and what it ruled out**, on two
clips (`bench/results/2026-10-04_masked_v2v_first_run.md`,
`bench/results/2026-10-04_masked_v2v_band.md`):

- **The node says what it masks.** `replace`, `composite`, the detector's
  phrases, threshold and margin are inputs, and the mask the node used is an
  output for a preview (owner: "we should unhide the detection stuff").
- **`composite` = `only what changed`** keeps the render where it differs
  from the source or the old subject stood and restores the source in the
  margin, so the margin can be generous. Built after the owner saw a cut-off
  cap and a cut-out look; from frames the cap is whole and the margin clean,
  and the owner called the render that used it the best. It is the default.
- **`replace` = `head and hair`** keeps the body as source pixels. On a
  long-haired original it gave a head half as wide again as the original's,
  twice (owner: "a giant bobblehead"): the model sizes what it paints to the
  hole. Kept as an option, not a recommendation, until a short-haired
  original shows otherwise.
- **`paint_out`** made things worse and stays off.
- **Movement is not carried.** A generic prompt leaves the replaced subject
  facing the camera when the original turns away; naming the shot fixes it
  and is specific prompting; a generic "do what the people beside you do"
  turns him at the right moment and twice at wrong ones. Starting the
  sampler part-way into its schedule, so the source shows through under the
  mask, does carry the turn with no prompt text and brings the original's
  hair and clothes with it, from the first knot dropped
  (`bench/results/2026-10-04_masked_v2v_band.md`, "The turn without a
  prompt"). The same start from a softened copy of the original still
  changes his clothes
  (`bench/results/2026-10-04_masked_v2v_turn_soft_arms.md`). **Open**: the
  owner does not want to prompt movement.
- **The margin decides how far the new subject may differ from the old one,
  in place as well as in outline.** Seen on the band clip: at the wider
  margin the replaced lead stands further to one side than at the default,
  which uncovers a band member the source never shows, and the model invents
  him. The explanation the owner endorsed (2026-10-04, "it makes sense"),
  and confirmed by the render that changes the margin alone
  (`band_changed32_w1`: at the default margin he is back in the original's
  footprint and the hidden member stays hidden): the only thing telling the model where the original stood is the shape of the hole, so a wider hole lets him stand somewhere else. The reference still carries no
  height or build either, so the subject's size comes from the hole and the
  scene around it. The invented member kept one identity through the shot
  (owner, on playback), so this is a trade and not a fault: a tight margin
  keeps the new subject in the original's footprint, a wide one stops a
  differently shaped subject being cut off, and on that pair the owner found
  the wide one kept the reference's identity better.
- **Two pack nodes, and one pick** (owner, 2026-10-04: two nodes, "Lets make
  that the shipped workflow"). `MiniMaxH3SubjectTrack` (`subject_track.py`,
  a peer session's) finds the clip's cuts, takes the subject on one frame by
  a stated rule, finds them again at the start of every other shot and
  tracks each shot from there; `MiniMaxH3MaskedSource` decides what happens
  to them. Kept apart so a change to the margin or the composite never runs
  the tracker again inside one server session (core's own node cache); the
  kept-mask store that carried a mask across runs was removed on
  2026-10-10. The shipped graph carries no core
  tracker and no object index. On the band clip one pick took the three
  shots the lead is in and no cutaway, once the match threshold was set from
  that run's own numbers. *(Later the same day the node stopped needing a
  frame or a threshold from the user, and a third clip changed what a match
  is compared on: [`wiki/masked_v2v.md`](../masked_v2v.md) is the current
  description, and the code beats both.)*
- **What was compared and dropped, same window and seed** (the band rows'
  `per_node_s` have the times): the baseline chain, no distill and no Sol,
  several times slower and to the owner's eye worse on likeness, with a
  sampler that adds noise every step, so not a like-for-like test; the
  distill with Sol's window closed, slower and with the reference's clothes
  lost, which fits Sol keeping the conditioning rows exact
  (`sink_conditioning`) where the dense int8 fallback does not. The owner:
  "still seems like our original distill/sol worked best".
- **One word does not isolate one person among several**; the first band arms
  select the lead's tracked objects by index.

The graph is `workflows/h3_video_to_video_masked_song_pdd8_api.json`, on the
placeholder clip and still, with a prompt that names no setting or shot
(`prompt_bank/ref2va_masked_subject_swap.txt`) so one text serves every
window of any clip. (Since 2026-10-06 the graph's prompt is written by the
Masked Prompt node, `masked_prompt.py`, and is `ref2va_masked_person_swap`.) The first renders, on the owner's clip, are the arms in
`bench/masked_v2v_arms.json`; their record and what the owner made of them
are in `bench/results/2026-10-04_masked_v2v_first_run.md`.
A second graph, `workflows/h3_video_to_video_masked_song_ref2va_motion_api.json`
(2026-10-05), carries the original's movement to the replaced subject through
the Masked Source's motion reference on the ref2va base; what it costs and
why it is ref2va: `bench/results/2026-10-05_masked_v2v_motion_arms.md`.

**2026-11-16, multi-window seam taper, timeline section anchors, and LSE subset balance on 6-step Pika** (clean-room MIT implementations following [`../research/2026-11-16_geiru_keystone_audit_and_roadmap.md`](../research/2026-11-16_geiru_keystone_audit_and_roadmap.md)):

- **Causal seam taper & clean context pin (`7b930ca1`):** [`MiniMaxH3FreezeAudioWindow`](../../audio_freeze.py#L473) and [`MiniMaxH3AudioFreezeSong`](../../audio_freeze_song.py) gain optional `context_profile = "flat" | "seam_taper"` ([`context_noise_schedule`](../../audio_freeze.py#L437)). Under `seam_taper`, context noise ramps down from `context_noise` while locking the final `SEAM_LOCK_STEPS = 2` steps (`c - 2`, `c - 1`) clean across the causal Video VAE's `token_overlap = 2` (`c % 5 == 2` on `39 / 90 / 141`), paired in `MiniMaxH3AudioFreezeSong` with exact `clean_ctx` restoration on zero-mask context cells, `soft_empty_cache()` before VAE decode, and un-redrawn `prev` carry (`2.39x` lower `f140 -> f141` `L1` cut discontinuity `7.3153 -> 3.0608` at `context_noise = 0.6` in [`bench/results/2026-11-16_seam_taper_and_audio_gain_guard.md`](../../bench/results/2026-11-16_seam_taper_and_audio_gain_guard.md)).
- **`AudioAttentionGain` block scoping, idempotency guard, & `lse_balance` mode (`4040e4dc`, `7b930ca1`):** Added `_h3_audio_gain_applied` in [`apply_audio_gain`](../../attention.py#L273) so `sol_take_forward -> optimized_attention -> make_sage_override` never double-scales Block `49` audio `K/V`; verified on 6-step Pika that `blocks = "all"` collapses into dark noise (`43.431` luma) while `blocks = "0-29"` with mild gain (`1.35 / 1.15`) holds exposure (`140.896`) and boosts `on/off` beat articulation (`1.2085` vs `1.1630` baseline; [`bench/results/2026-11-16_pika_anchor_and_audio_gain_probe.md`](../../bench/results/2026-11-16_pika_anchor_and_audio_gain_probe.md), [`bench/results/2026-11-16_seam_taper_and_audio_gain_guard.md`](../../bench/results/2026-11-16_seam_taper_and_audio_gain_guard.md)). `MiniMaxH3AudioAttentionGain` also exposes `mode = "kv_scale" | "lse_balance"`, which works on **any** joint AV H3 workflow (both frozen audio and standard `t2va` / `fl2va` / `ref2va`) without requiring `MiniMaxH3SageAttention` (running natively via PyTorch FlashAttention-2 under `ModelAttentionBackend("comfy kitchen attention") + MiniMaxH3Sol`, or `sage-fork`'s `return_lse=True` when Sage is wired).
- **Timeline-scoped DiT `section_anchor` & `0.33` release (`73b74e55`):** `MiniMaxH3AudioFreezeSong` appends optional `section_anchor = "off" | "per_section" | "whole_track"` and `anchor_end_percent = 0.33`, encoding a section's post-trim opening frame `images[:1]` once per section (`0.2 s` VAE encode), releasing only `section_anchor = True` segments from `PackedLayout` after step fraction `0.33` while keeping user `<Picture N>` refs and 3D RoPE intact, and resetting at `--- label` timeline boundaries (`4.72x` lower `W3 -> W4` stage drift `+71.96% -> +15.25%` across `447` frames vs `off`; [`bench/results/2026-11-16_song_section_anchor_ab.md`](../../bench/results/2026-11-16_song_section_anchor_ab.md)).
- **Mass-conserving `return_lse=True` subset balance (`6654678a`, `anchor_weight` & `attach_lse_reference_balance`):** [`MiniMaxH3AudioFreezeSong`](../../audio_freeze_song.py#L1080) appends `anchor_weight = 1.0` (`[0.1, 16.0]`) and `anchor_blocks = "30-49"` backed by [`attention.py`](../../attention.py#L589) (`lse_subset_balance_bhnd` on FlashAttention-2 `D = 128` and optional `sage-fork` `return_lse=True`) plus dense fallback `route("lse_balance", ...)` in [`sol_attn_h3.py`](../../sol_attn_h3.py#L767). On 2-window studio (`w = 4.0`, blocks `30–49`), `W2` luma drop improves `-8.82% -> -8.54%` on `sage + Sol` (`128.572` vs `128.175`, with brisk `7.4203` motion and `47.39` sharpness) and `-8.14%` (`129.672`) on `comfy kitchen attention + Sol`, with live [`sol_observe`](../../sol_observe.py) confirming `40` `lse_balance` routes on blocks `[30..49]`; `anchor_weight = 1.0` stays the conservative default for multi-room `--- label` switches (`+15.25%` vs `+36.38%` across bright-studio -> dark-stage `f243` transitions, while `4.0..8.0` targets single-environment chains; [`bench/results/2026-11-16_lse_attention_balance_ab.md`](../../bench/results/2026-11-16_lse_attention_balance_ab.md)). Beyond `section_anchor` and `MiniMaxH3AudioAttentionGain` (the two nodes exposing `lse_balance` in the UI today), [`attach_lse_reference_balance`](../../attention.py#L841) in `attention.py` also supports balancing arbitrary `<Picture N>` / `<Video N>` reference slices (`ref_img`) for future `ref2va` / `M3` workflows, with no dependency on `MiniMaxH3SageAttention`.

**Next, in order.**

5. **First-frame keyframe**: the LTX pack's init-image pattern, one graph
   change on the freeze graph, for a first window
   (`workflows/h3_first_frame_to_video_audio_freeze_api.json`). **Corrected
   2026-09-14:** this said the keyframe was needed before the loop because
   the loop anchors each window on a frame. The loop anchors on the previous
   window's frozen latent tail, and no per-window image goes to the encoder
   (`docs/decisions.md`).
6. **The loop**: one shot per window (owner, 2026-09-12 evening), windows
   of different lengths allowed, each on both clocks (39 plus multiples of
   51 frames, `h3_rules.chain_lengths()`), the context on the same grid, the
   previous window's video latent tail copied in as a frozen prefix, the
   next song slice frozen at the previous window's `next_start_seconds`,
   hard masks on both streams, iterations through the installed TensorLoop
   pack. Shorter windows are the lane's cost lever: attention is quadratic
   in the packed sequence (`bench/preflight_graph.py` prices it), a seam
   re-pays its context, and short windows sit inside the trained range.
   The two-window seam render at the longest chained length is the first
   join to look at.
   Expect identity drift across windows first; the lever is a fixed
   reference still presented with every window's prompt, which fl2va takes
   (owner, 2026-09-14): the song node's `references` input and
   `workflows/h3_text_to_video_audio_freeze_song_ref_pdd8_api.json`. Corrected
   2026-09-14 from "the ref2va checkpoint with a per-window reference image".
7. **Then the ideas in section 5**, ordered by what the verdicts so far
   suggest: the stem (once a separated stem is on disk), the hybrid and the
   ref2va-checkpoint freeze at the loop stage, guide audio and the ceiling
   as single renders when the card is free, feather only when a seam shows.
   Every idea renders eventually (owner); results decide the order.

Alongside: a `next_steps.md` pointer kept current, and the check that no
shipped graph feeds an AV latent through the stock `SetLatentNoiseMask`,
which is in `bench/check_audio_freeze.py`.

---

## 5. Ideas worth a render, with confidence

Each is cheap against what it could change. Confidence is the owner's session
judgement on 2026-09-12, not a measurement.

1. **Freeze a stem, ship the mix.** Freeze a vocal or dialogue stem while
   muxing the full mix, so the model sees speech without drums in the same
   rows; or a click or beat-only stem for a dance piece. Medium confidence,
   very cheap; the largest candidate win for lip and beat coupling.
2. **A slightly loose audio mask.** A mask value around a quarter puts the
   audio rows just below the clean timestep and lets the model own them a
   little, which may couple the video more tightly than rows pinned at one.
   A three-rung ladder answers it. Verify first that the fractional-mask
   x0-conversion defect the 2026-08-30 session found is gone on this build;
   core's forward now applies the mask to the velocity before the carry
   (`MiniMaxH3Model.forward`), which is the fix that PR carried. Low to
   medium confidence, cheap.
3. **The hybrid on ref2va.** Song as a `fully_copy` reference and the same
   song frozen in the target rows. Slots in at the loop stage with the
   checkpoint swap. Medium confidence.
4. **Transcript in the prompt versus not.** With frozen dialogue, lines that
   match the audio may lock mouths to words; lines that do not may produce
   flapping. One pair, and it changes how every dialogue prompt in this lane
   is written ([`prompting.md`](../prompting/prompting.md) 5.10). High confidence it
   matters, direction unknown.
5. **Two ways to continue a clip.** Frozen latent prefix against the previous
   clip's tail fed as a guide clip through `MiniMaxH3AddGuide`, which is how
   the pack's older continuation worked. Same information, different position
   in the sequence, seams uncompared. Medium confidence either wins.
   *2026-09-25: vllm-omni ships the guide arm, taken from the sampled latent
   tail with no decode, and adds a global temporal offset per window
   ([`wiki/references.md`](../references.md), "What moved by 2026-09-25").
   Core can place a latent tail as `minimax_keyframes` rows, so the guide
   half is buildable as a pack node, and `ttulttul`'s pack already ships one.
   *Corrected the same day:* this note said the offset needed a core change.
   It does not: LongMedia adds it with a per-clone model wrapper. It is worth
   little, since RoPE sees only position differences and the offset moves
   media only against text and stills. The comparison and a design:
   [`archive/2026-09-25_continuation_guide_rows.md`](../archive/2026-09-25_continuation_guide_rows.md).*
6. **Guide audio on fl2va.** Core's audio anchor puts the song in
   conditioning rows and lets the target audio generate. Expected to lose to
   the freeze, but it is one graph edit and it says whether H3 copies audio it
   is merely shown, which bears on item 3. Worth trying; the only reason not
   to lead with it is that the target audio regenerates. Low confidence,
   near-zero cost.
7. **Past the trained ceiling, once, with frozen audio.** The ceiling is
   trained, not hard (`h3_rules.py`, the `MAX_LENGTH` note), and a frozen
   track is the strongest anchor the model can get for extrapolating time.
   One step up the grid before the loop exists, expecting failure. Low
   confidence.

8. **Hard freeze on the ref2va checkpoint against fl2va.** Only ref2va
   training ever showed the model clean audio rows at the audio modality
   tag: its reference audio is pinned at timestep one on every step
   (`coderef/sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/denoise_loop.py::MINIMAX_H3_AUDIO_REF_COND_TIMESTEP`),
   while fl2va has no audio conditioning at all. So a frozen target row is
   an index the ref2va weights have seen and the fl2va weights have not.
   If the fl2va freeze looks weak, the same graph on the ref2va checkpoint
   with one image reference is the next arm before any prompt work. This is
   also the argument for idea 2 on fl2va: a loose mask keeps the rows at
   timesteps fl2va saw at its late steps. Medium confidence.

---

## 6. Traps

- **Stock `SetLatentNoiseMask` destroys the nested mask.** It reshapes one
  tensor and stores it flat; the sampler then pads a ones mask for the audio
  stream and the track regenerates. Only a nested mask freezes audio.
- **The trained ceiling does not land on the audio grid; `LONG_LENGTH` does.**
  `temporal_shape` rounds the audio length, so a window that lands on both
  clocks has no rounded tail to reconcile at a seam.
- **Fractional masks are coarse and near-one masks vanish.** The 1/256 grid
  and the drop threshold are in `_token_grid_masks` and
  `_denoise_mask_values`. Hard masks are unaffected.
- **Matched seeds do not match the audio noise across lengths.** Noise for
  both streams comes from one generator consumed in order
  ([`custom_node_gaps.md`](custom_node_gaps.md), the methodological item),
  and with a frozen track the audio draw is consumed and discarded.
- **Two models, one vocabulary.** "Audio" here means DiT-side audio rows.
  Nothing in this lane touches the encoder's handling of audio references.

---

## 7. What would count as finding it

The lane closes as a result, not a build, when a dated record under
`bench/results/` carries: the matched pair from step 2 with the owner's
free-text verdict; the geometry the loop ran at; and, for each idea in
section 5 that rendered, the arm, the seed and the verdict. A rendered clip
that looks right is one sample; two seeds on two scene classes is the floor
([`eval_comparison.md`](../ops/eval_comparison.md)).

---

## 8. What the vendor's serving path says

Read 2026-09-12 by a scoped source read of `coderef/sglang` at `b5a2aebc7e`;
[`research/sglang_h3_pipeline.md`](../research/sglang_h3_pipeline.md) is the
stage-by-stage authority and this section records only what bears on this
lane. sglang is where the model's authors work, so what it has and what it
lacks are both evidence.

*Re-read in part 2026-10-08 at `214347891a`, for the owner's question
whether sglang does anything with frozen audio. Checked again at that head
and still so, for sglang's own pipeline: reference audio rows clean and
pinned, the shared origin of target audio and video, reference audio
placed before the target, the unused audio mask hook in the DiT forward,
the per-stream seeding, the duration limits at validation, and the absence
of any edit, continuation or chunking path. Not checked again: the Video
DeltaNet layout, the scheduler's two sigma grids, the unit tests and the
web app named below. One sentence had stopped being true and carries a
dated note where it stands; the read is
[`research/sglang_comparison.md`](../research/sglang_comparison.md), "Ninth
read".*

**Reinforced.**

- **Audio rows are always fully visible to every video token.** The Video
  DeltaNet variant windows the video rows and keeps text, condition and audio
  rows dense in both directions (`coderef/sglang/python/sglang/multimodal_gen/runtime/models/dits/minimax_h3_vdn.py::VDNH3Layout`,
  `global_ranges`). When the authors chose what attention could be sparse,
  audio to video was not on the list. Coupling runs through attention over
  the packed sequence, which is what a frozen track needs.
- **Frozen means clean and pinned at timestep one, and that is the authors'
  own semantics.** Reference audio rows get no noise at all
  (`coderef/sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/condition_noise.py`, the `noise_aug == 1.0` early return) and
  keep timestep one every step. The mask freeze puts target rows in the
  same state; the difference is position, below.
- **Audio and video share one origin on the time axis, as core places them.**
  The packed-sequence builder starts target audio and target video at the
  same cursor, one position per audio latent frame and `FRAME_RESCALE` per
  pixel frame (`coderef/sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/packed_sequence.py`), and a unit test asserts the
  shared origin. A track frozen into the target rows is therefore in
  temporal register with the frames by construction.
- **The two schedules are the ones core derives.** sglang builds video and
  audio sigma grids up front from one base grid with the two shifts, and the
  audio grid equals core's per-step change of variable to floating-point
  precision (the reader checked the nine-point grid). Its scheduler steps
  each stream on its own sigmas with eta zero and draws no noise inside the
  loop for base H3 (`coderef/sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/denoise_loop.py::_minimax_h3_update_target_rows_`).
  So freezing one stream disturbs nothing the other stream's update depends
  on. *Corrected 2026-11-04: sglang `329072d99a` (#44690) deleted the scheduler
  file this cited; the loop's Euler update now lives in the function above.
  The no-noise reading holds for base H3 only: since `37fc17b8d6` (#47378) the
  Pika H3 Flex release re-noises each step with fresh noise
  (`coderef/sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/denoise_loop.py::_minimax_h3_renoise_target_rows_`,
  taken when the denoising stage's
  `stochastic_sampling` is set). This line used to say the scheduler "draws no
  noise inside the loop" and cited
  `runtime/models/schedulers/scheduling_minimax_h3_euler_ancestral.py`.*
- **The audio mask hook is half-built in the authors' DiT.** The forward
  accepts an `update_audio_mask` and multiplies the audio logits by it
  (`coderef/sglang/python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py`, the `update_audio_mask`
  lines), but the serving loop never passes one and masks by slicing
  instead, with `skip_mask_out_condition` set. The mechanism is native to
  the authors' code; only the product does not reach it.

**Contradicted, or absent.**

- **No inpainting, retake, mask, extension, continuation, prefix, chunking,
  looping or streaming path exists in sglang's own H3 pipeline.** One
  request is one clip through a flat stage list. The sampling parameters
  refuse trajectory output and point to the RL rollout path instead, which
  takes t2va only
  (`coderef/sglang/python/sglang/multimodal_gen/configs/sample/minimax_h3.py::MiniMaxH3SamplingParams`,
  the `return_trajectory_latents` check). The web app exposes audio only as a
  `reference` condition and has no target-track input
  (`coderef/sglang/python/sglang/multimodal_gen/apps/webui/minimax_h3.py`).
  *Corrected 2026-11-04: sglang `0931a72eb2` (#34365, 2026-09-30) added the
  rollout path and reworded the refusal; still so at origin/main
  `8884b4b421`. This line used to say the reject list "names trajectory output
  as unsupported 'for its coupled video/audio denoise state'".*
  *2026-10-08: until this date the sentence said "anywhere in the H3 serving
  code", which one file now contradicts. sglang can run its DiT as the model
  of a ComfyUI graph, one step per call, and the stage that does it takes
  ComfyUI's video and audio denoise masks and gives each masked target row
  the timestep core gives it
  (`coderef/sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/comfyui_step.py::_audio_mask_values`,
  `::_overlay_per_row_timesteps`; core's rule is the `audio_denoise_mask`
  branch of `comfy/ldm/minimax/model.py::MiniMaxH3Model`). An audio row
  frozen by a mask is therefore labelled clean there as it is here. It is
  core's rule carried across so that a ComfyUI sampler can drive sglang's
  DiT: no request field, task or native loop of sglang's can ask for it, so
  it says nothing about what the checkpoint was trained on.*
- **Reference audio is not in register with the target.** A reference audio
  block advances the time cursor by its length, and the target audio and
  video start at the new cursor (`coderef/sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/packed_sequence.py`, the ref2va
  cursor arithmetic). The authors' known-audio path conditions on audio that
  sits *before* the target on the time axis, not on top of it. `fully_copy`
  is a prompt instruction the model follows through attention, not a
  positional alignment. This is the strongest argument in this document for
  the mask freeze over reference audio when sync is the aim, and it is the
  reason the hybrid (idea 3) is worth one pair: the reference states the
  track, the frozen rows give it a position.
- **Keyframes carry no audio, and only first or last frames.** The task
  table admits one keyframe rule per task, image only, and the packed builder
  hardcodes an empty audio conditioning stream. Core's guide-audio segment
  (idea 6) is ComfyUI's construction; nothing in the authors' path suggests
  the checkpoint saw it.
- **The trained ceiling is hard-blocked three times**: the duration constant
  (`coderef/sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/constants.py::MINIMAX_H3_MAX_DURATION_SECONDS`), request
  validation, and the pre-queue probe, with a unit test that a tenth of a
  second past it raises. Idea 7 is outside every validation the authors
  wrote.
- **Noise seeding differs from core.** sglang re-seeds an independent
  generator per stream from the same seed
  (`coderef/sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/latent_preparation.py`); core consumes one generator in
  order. Neither matters once the audio draw is discarded by the mask, but a
  seed-matched pair across engines is not matched on audio.

---

## 9. The audio path, checked against the vendor's

Owner's ask, 2026-09-12: is the track sampled correctly, at the rate,
channel layout and grid the audio VAE expects, as sglang does it. Read the
same day; each row names the observable on both sides.

| step | sglang (reference audio, the only audio it encodes) | this node | agree |
|---|---|---|---|
| decode | ffmpeg to interleaved float PCM at the file's own rate, forced to two channels (`coderef/sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/reference_encoding.py::_load_waveform`) | core's `LoadAudio` decodes with PyAV to float in [-1, 1] at the file's rate (`comfy_extras/nodes_audio.py::load`, `f32_pcm`) | yes: same codec output, different decoder |
| channels | ffmpeg `-ac 2`: mono duplicated, more than two downmixed from the file's layout | mono duplicated; more than two downmixed with ffmpeg's default coefficients under the standard order for that count, the assumed order named in the report (`audio_freeze.py::_stereo`, `_DOWNMIX`); a count with no standard layout averaged. Owner, 2026-09-12: fix it rather than refuse | yes, with the layout assumed here where sglang reads it |
| resample | `torchaudio.transforms.Resample(source, 32000)` at its defaults (`_audio_resampler`) | `torchaudio.functional.resample(wave, source, 32000)` at its defaults (`slice_window`); the transform precomputes the same kernel | yes: same sinc interpolation, same lowpass width and rolloff |
| target rate and grid | 32 kHz, one latent step per 800 samples, 40 steps per second (`coderef/sglang/python/sglang/multimodal_gen/runtime/models/vaes/minimax_h3_audio_vae/audio_vae.py`, `hop_length` from the encoder rates) | read off the loaded VAE (`audio_grid`: `audio_sample_rate` and `spacial_compression_encode()`), refused if they do not give the 40 Hz grid | yes, and checked at run time rather than assumed |
| length | `-t` caps at the target's duration, then `preprocess` right-pads with zeros to a whole number of hops | exactly `audio_t * hop` samples from a start snapped to the grid; zeros only when the track runs out | yes: the slice is already whole hops, so the VAE's pad is a no-op; core's generic input crop is a no-op for the same reason |
| level | no gain, no peak or loudness normalisation | `level=clip_guard` (default): a DC offset removed, a peak above full scale pulled under it, a well-formed file untouched; `peak` and `none` are the other settings (`audio_freeze.py::condition_level`) | yes on a well-formed file; a clipped or offset file is corrected here and reported, where sglang would encode it as is |
| encoder | encoder, attention projection, `mean_proj`, then `(z - mean) / std` with the stored latent statistics; the posterior mean, no sampling | core's `MiniMaxH3AudioVAE.encode` does the same four steps in the same order (`comfy/ldm/minimax/audio_vae.py`) | yes |
| layout | `[2*T, 32]` rows, channel-major | latent `[1, 32, 2, T]`, packed channel-major by core's `pack_audio` when the sampler runs | yes |
| precision | fp32 | core pins the H3 audio VAE to fp32 (`comfy/sd.py`, the H3 audio VAE block) | yes |

Two things that are not the same and are meant not to be. (The channel
and level rows used to say the node refused more than two channels and
touched nothing; changed the same day at the owner's ask.) sglang's audio
enters as a reference block ahead of the target on the time axis (section
8); ours enters the target rows in register with the frames, which is the
point of the lane. And DiffSynth's retake path pads a short track by
repeating its last latent step; this node pads the waveform with silence
and encodes that, so a track that runs out reads as silence rather than as
a held frame.

The muxed `clip_audio` is the same resampled slice the VAE saw, so the file
carries what the model heard, at the VAE's rate.

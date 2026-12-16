# 3D Sight and the scene-geometry stack

Last checked against the code on 2026-12-15: this repo at `3b45ac83`, the Studio app at `d00dd97`, the `talking-head` repo at `6d3d4d3`.

This page says what 3D Sight is today, how it works, what it leaves out, and what the same measurement could carry. Read it before changing or testing the feature. It is a cache of the code: where it disagrees with a `.py` file, the code is right.

## What it is

3D Sight is a toggle on Expand in H3 Studio. When it is on, the server measures the depth of the first attached picture with MoGe-2 and adds a short text brief to what the prompt expander reads.

Three things follow from that, and each has been misread at least once:

- It changes the prompt and nothing else. No latent, reference, mask or node input comes from it. The brief has no other route to the render. The request does differ with the toggle on, so the expander samples a different prompt even when it uses nothing from the brief; one Expand per arm cannot tell the brief from the expander's own variance.
- It is not the camera move. The camera move is a separate feature that shares the measurement. The button reads `+3D Sight · Cam` when both are on.
- It runs on stills as well as video. The image path gets its own wording.

## One measurement, several consumers

MoGe-2 turns one picture into a metric point for every pixel, a validity mask and camera intrinsics. [`scene_geometry.py`](../scene_geometry.py) owns loading it, choosing the device and cleaning the depth (`scene_geometry.py::MoGeSession`). Everything below starts from that same result.

| Consumer | What it does with the points | What reaches H3 | Code |
| :--- | :--- | :--- | :--- |
| 3D Sight | Reduces them to a few depth bands and a left, centre, right profile | Words in the expander's user turn | `video_geometry.py::describe_scene_spatial_3d`, `video_geometry.py::format_spatial_3d_brief` |
| Camera move reference | Builds surfels and splats them along a camera path into a small proxy clip | A `<Video N>` reference | `camera_trajectory.py::MiniMaxH3AppendCameraTrajectory` |
| Steal camera move | Solves the camera path of an existing clip | Keyframes for the node above | `video_geometry.py::extract_camera_trajectory_from_video` |
| Check 3D | Re-projects one frame of a clip into another and scores how well they agree | Nothing; it is a score for the person | `video_geometry.py::score_video_3d_consistency` |
| Depth beat mask | Turns depth and a beat track into a mask | A mask | `depth_beat_mask.py::MiniMaxH3DepthBeatMask` |

The camera rows are where the measurement acts on the render directly. 3D Sight is the only row that goes through language, which is why it is the weakest link and the one with the most room.

For an external comparison of how Meta's `Surround` and `MapAnything` bear on the 2D-Gaussian splat camera rows above (multi-view surfels, joint pose estimation, `Sim(3)` adherence checks, and environment guardrails), see [`research/2026-12-15_surround_and_mapanything_for_2d_splat.md`](research/2026-12-15_surround_and_mapanything_for_2d_splat.md).

## What happens on Expand

1. The page shows the `+3D Sight` toggle when any picture is attached (`app/web/src/components/PromptCard.tsx`), including Ideogram 4.6 edits, and sends `include_spatial_3d`.
2. The server reads the flag in one place, the expand worker in `app/heylook_bridge.py`. Remix and the query router do not read it.
3. Before measuring, the server asks ComfyUI whether a render is running. If one is, MoGe-2 runs on the CPU so it does not take memory from the render.
4. Only the first attached picture is measured (`describe_spatial_3d_bytes` in `app/camera_preview.py`). When Expand has no floorplan requested, it shares the same `CameraSplatCache` entry at `FOCUS_DEPTH_MAX_EDGE` (`384 px`, `cinema_50`) with Tap to Focus and `Layout only`, so each uploaded picture runs MoGe-2 at most once.
5. The field of view is assumed, not read from the picture, unless the caller asks for `auto_moge` (`scene_geometry.py::resolve_fov_arg`). Expand uses the default of `summarize_depth_map` / `describe_scene_spatial_3d`, which assumes one. The brief states a field of view only when it was measured (`fov_measured`).
6. The points are summarized into: a foreground pivot (`scene_geometry.py::compute_pivot_z`), near, middle and far depth quantiles, a near-to-far range for each third of the frame, neutral depth-range descriptions (`depth_class`: `flat_or_shallow`, `close_interior`, `medium_interior`, `deep_exterior` without room/tabletop place guesses), and one sentence on which side sits closer.
7. `format_spatial_3d_brief` words the result as neutral reference measurements (`_spatial_picture_label` in `app/heylook_bridge.py`: `<Picture 1>`, `Picture 1`, `image 1`, or `the attached image`) with no `"room acoustics"` or directive framing constraints, explicitly instructing Heylook to follow the user's request whenever it reframes, repositions, or changes the scene. Image expansion calls in `heylook_client.py::prepare_heylook_images_for_model` also honor `engine.vision.max_soft_tokens`, strip removed `422` `/v1/messages` fields (`response_format`, `vision_tokens`), and consult resident `POST /v1/models/{id}/image-plan` (falling back silently on `409`/errors).
8. The brief is appended to the end of the user turn (video) or to the idea (image / Ideogram). The system prompt is untouched and no extra image is sent. When a camera move is set on a video, its own brief is appended beside it (`describe_camera_trajectory_brief`).
9. The page gets a one-line summary to show under the prompt. If the measurement was asked for and did not make it into the prompt, the page gets a notice that names the cause (`_spatial_skip_notice`).

The brief has this shape. The values come from the measurement; the bracketed parts vary.

```text
METRIC 3D SPATIAL MEASUREMENTS OF <picture label> (HyDen MoGe-2 depth estimate from the single picture):
- Depth range: <neutral depth range sentence>.
- Depth bands: foreground pivot <m>, near <m>, mid <m>, background <m> (ratio <x>).
- Left / Center / Right depth: L=<near>-<far>, C=<near>-<far>, R=<near>-<far>. <which side sits closer>
- Reference measurements only; follow the user's request whenever it reframes, repositions, or changes the scene.
```

## What it leaves out

- It measures the first picture whatever that picture is. In first-frame video that is the scene. In `ref2va` it is an identity reference, so the brief describes a portrait and then asks the expander to stage a scene with it. In an H3-Image edit the first picture has no special role beyond sizing the canvas (the "a role for the first picture" row in [`image/h3_image.md`](image/h3_image.md)), so a composite edit can put a person first.
- It knows no subjects. The left, centre and right ranges are thirds of the frame, not people or objects. Two people at different depths in the same third come out as one range.
- It speaks in metres. H3 prompts have no slot for a distance, so the expander has to turn numbers into staging words by itself, or drop them.
- It tells the expander what it can already see. The expander is a vision model and gets the picture. Only the part of the brief the pixels do not give, such as true depth order at a distance, adds anything.
- A top-down map of the scene is built for exactly this purpose and then not sent. `video_geometry.py::_render_topdown_floorplan_png` draws it; Expand passes `include_floorplan=False`, and nothing else in the app asks for it.
- It says something even when the measurement is weak. A flat drawing gets a brief that calls the scene shallow, not silence.

## What has been shown

The premise is that an expander writing from one picture guesses depth order and scale, and a measurement can replace the guess. The sets below are the first test of it. They were run on the render machine on 2026-12-15 at seed `730451892`, and inside a set the prompt is the only graph input that differs. Each is one picture at one seed and the owner has not ruled on any of them, so nothing here is a ship or kill decision yet.

The records are in the untracked `data/results/2026-12-15_3d_sight_ab/` on that machine. For each arm, `<arm>.response.json` holds the user turn as sent (`provenance.user_prompt`, brief included), the summary line (`spatial_3d_summary`) and the expander's reasoning (`thinking`); `<arm>.prompt.txt` is the expanded prompt; `<arm>.graph.json` is the graph that was queued; `arms.jsonl` is the render log. The media are under `$H3_OUTPUT_DIR`. A pair counts only when the measured picture is the one whose layout the output keeps.

| Set and record folder | Slot and the picture measured | What the brief said and what reached the prompt | Outputs |
| :--- | :--- | :--- | :--- |
| First-frame video, off and on (top level) | `video:i2va`; a rendered study room, which is the scene | Class sentence "Full room / medium architectural depth". No figure from the brief is in the on prompt. The on prompt calls the armchair "foreground left" where the off prompt puts the coffee table in the foreground. The two prompts also differ where the brief asks for nothing: the music field and a vocal line | `Video/sight_ab_20261215/study_room_off_off_00001.mp4`, `study_room_on_on_00001.mp4`, `study_room_off_vs_on_sheet.png` |
| Two people by reference, off and on (`stairwell/`) | `video:ref2va`; `fun_dad.jpg`, an identity selfie and not the scene | Class sentence "Close tabletop / tight interior space", with "Center subject sits prominently in foreground", said of a selfie. Not a counting pair. The on prompt needed the repair round (`provenance.repair_used`) | `Video/sight_ab_20261215/stairwell_fun_spark_keep10_3dsight_off_00001.mp4`, `stairwell_fun_spark_keep10_3dsight_on_00001.mp4`, `stairwell_handwritten_off_on_sheet.png` |
| Image edit with no person, off and on (`image_edit/`) | `h3image:edit`; the same study room | The same class sentence as the first row. No figure reached the prompt | `Image/sight_ab_20261215/study_room_edit_off_00001_.png`, `study_room_edit_on_00001_.png`, `study_room_edit_source_off_on_sheet.png` |
| Image edit of a person, the promoted test (`person_edit/`) | `h3image:edit`; `fun_mom_edit.jpg`, a close portrait on a beach, which is the picture being edited | Arms: `off`; `today`, the toggle on; `oldbrief`, the toggle off with the whole brief from before `ea2eff0a`, lens line included, appended to the idea; `photo`, the toggle off with one photography sentence in the idea. Class sentence "Full room / medium architectural depth", said of a beach. No lens, focus or distance word is in the `off`, `today` or `oldbrief` prompt. The `photo` prompt carries the lens and a blurred background | `Image/sight_ab_20261215/person_edit_off_00001_.png`, `person_edit_today_00001_.png`, `person_edit_oldbrief_00001_.png`, `person_edit_photo_00001_.png`, `person_edit_arms_sheet.png` |
| Hand-written prompts sent without Expand (`person_edit/`) | `h3image:edit`; the same portrait | No brief. Each pair of prompts differs in one sentence: `focus_near` and `focus_deep`, `light_left` and `light_right`, `place_near` and `place_far` | `Image/sight_ab_20261215/person_edit_focus_near_00001_.png` and its five siblings, `person_edit_probes_sheet.png` |

What the sets say so far. The readings of the stills are those of the session that ran them; the owner's eye judges.

- No figure from the brief reached an expanded prompt, and no arm's reasoning cites the brief. To check, search every `<arm>.prompt.txt` and every `thinking` field in the record folder. That does not show the brief had no effect: an expander can be steered by text it never quotes, and the owner reports better image edits with the toggle on across many edits. The blind set in `blind_edit/` of the record folder is the test of that.
- The lens line was not doing the work. On a still the brief is appended to the idea (`eff_user_idea` in `app/heylook_bridge.py`), so the `oldbrief` arm sends the old brief where the old toggle sent it. Its prompt has no lens word.
- A plain photography sentence in the idea is carried into the prompt, and `person_edit_photo_00001_.png` is the only arm still with a blurred background.
- The person edit does not show that the brief makes the expander keep more. The `today`, `oldbrief` and toggle-off `photo` prompts all put the beach, the gate and the hill in the list of things to keep; only the `off` prompt leaves them out, and its still is the one that rebuilt the scene with the gate centred. `person_edit_today_00001_.png` keeps the source framing in place of the wider framing the idea asked for, and so does the hand-written `person_edit_focus_deep_00001_.png`, which had no brief. That edit also asked to move the camera, which the brief's closing sentence argues against, so it was a poor test of an edit that keeps the framing. One Expand per arm cannot separate a brief from the expander's own variation.
- H3-Image follows plain words for focus, for the side the light comes from, and for near or far placement. The probe stills differ as their one sentence asks.
- The depth class names a kind of place the measurement does not know. It called a beach portrait a room and a backdrop selfie a tabletop, because the class is chosen from the far depth alone (`video_geometry.py::describe_scene_spatial_3d`).
- The measured field of view fails on a wide room and not only on close framing. `measured_fov.txt` in the record folder compares `cinema_50` with `auto_moge` on the three pictures: the measured lens is plausible on both phone portraits and implausible on the study room, where it also changes the depth class, at every `max_edge` tried.

### Later on 2026-12-15: the blind sets, and depth sent as a picture

Run by the same session after the sets above; each folder named here is in the same record folder and has a `NOTES.md`. The owner ruled on what is marked as theirs.

**The blind sets (`blind_edit/`, `face_kept/`).** Five arms per picture under shuffled letters, the key in `key.json`: toggle off, toggle off at the next expander seed, toggle on, the brief's closing sentence alone, and the whole brief from before `ea2eff0a`.

- The owner rejected the first set's two pictures of real people before any arm was compared: the stills did not look like them. Both ideas asked for a new expression, and one described an outfit, which every prompt read as the whole outfit and so removed the man's cap. The owner gave no picks on that set.
- `face_kept/` repeats those two pictures with one added garment each. The owner, with the key closed: every still looks like the person; on the first picture the five look alike; on the second one letter is best, two more are close, and the last two are too glossy (`face_kept/owner_picks.json`).
- With the key open (`face_kept/NOTES.md`): the two the owner ranked together are toggle on and toggle off at the same expander seed, toggle off at the next seed is one of the glossy two, and the best letter is the old brief, on that picture only.
- So on a simple edit the brief moved the still less than a second Expand did. Whether the toggle stays on still edits is the owner's call and has not been made.

**What Expand removes (`no_removal_rule/`, `grounding_check/`).** The edit system prompt forbade inventing an accessory and said nothing about removing one. Both edit prompts now say that a request is a list of changes and that nothing it leaves out is removed (`4b42b982`, then `c323ddc1` after the first wording still lost the cap in the Studio's Expand). `count_cap.py` in `no_removal_rule/` prints what each wording did per expander model, and `removal_check.py` in `grounding_check/` lists what any prompt removes that its idea never named.

**The depth picture shown to the expander (`heylook_depth/`).** The photo went as `<Picture 1>` and the depth picture after it as a labelled helper, with a paragraph in the system prompt saying what it is and never to cite it. The expander kept it out of the prompt as told. Its prompts matched the ones written without the helper, and its reasoning never mentions the depth picture. No still was rendered from them. Together with the brief, that is twice the expander was handed depth and did not use it.

**The depth picture sent to H3 in place of the photo (`depth_fill/`).** H3-Image got a grey depth picture of a workshop photo as `<Picture 1>`, never the photo, and a hand-written prompt that says what the picture is.

- With words alone the still is a different composition. With the depth picture it is a full-colour photograph in the photo's layout, and so is a different world described on the same shapes.
- With the owner's photo added as `<Picture 2>` for the person, the layout still holds and the person is taken from the photo.
- `depth_agreement.txt` holds a check that needs no eye: each result measured again with MoGe-2 and its depth correlated with the source's (`depth_agreement.py`). The words-only still stands apart from the rest.
- A clay-shaded picture of the same measurement held the layout as the depth picture did and gained nothing over it.
- The owner, after the three sheets, asked whether to test harder scenes before building: "No I think it works." The Studio control is now built (`app/` `a0be6df`, reusing [`../scene_geometry.py`](../scene_geometry.py)`::nearness_to_grayscale_rgb` from `85220adc` and `POST /api/layout_depth`). Before building, a two-arm prompt-only Expand check (`data/results/2026-12-15_3d_sight_ab/depth_fill/expand_ab.json`, `gemma-4-26B-A4B-it-8bit`, `seed = 42`, `h3-image-edit-ar`) tested showing Heylook the grey depth picture vs. showing Heylook the RGB photo while telling it H3 gets only the depth map (`RGB -> Heylook, depth -> H3`); the RGB arm produced zero source-photo leaks and richer geometry nouns, so Studio Expand keeps sending Heylook the RGB photo alongside that depth-map instruction while H3 receives only the grayscale depth PNG.

**The mark through the live Studio (`layout_live/`).** After the Studio was restarted on `a0be6df`, one edit went through its own routes twice, with the request bodies the page builds and one expander seed and one render seed: the workshop photo and the owner's photo with the photo sent as it is, and the same with picture 1 marked `Layout only`. The page's controls were not clicked.

- Both stills keep the pose and the hold and take the person from `<Picture 2>`. The still given the photo keeps pieces of the photo's object inside the new one and swaps the benches for a console wall. The marked still has nothing of the photo's object and keeps a work surface where each bench was.
- The head is too large in the marked still. `head_outline_sheet.jpg` draws the depth picture's figure outline over each still: given the photo, the head sits inside the outline; in the marked still, and in the hand-written still from `depth_fill/`, the cap and face fill it. The outline is the workshop man's head and hair as one shape, and a depth picture has no line between the two.
- The verdict reached the session as a note the owner pasted, which also raised the fault: keep the mark for the layout and for carrying nothing over from the photo, and log the head-size fault.
- The hair region, tried by hand at the same seed (`head_fix/`): arm B's request twice more, with only the depth picture changed. The pack's own part model ([`../sapiens2_parts.py`](../sapiens2_parts.py)) found the hair in the photo. Painted black, the region changed nothing: the head is as large as before, and there is no halo. Given the depth of the wall behind it, the head came back to the size it has when the photo is sent. `head_size.txt` measures every still the same way, and it shows the head drawn to the light shape, whatever the shape is: the face alone when H3 has the photo, the head and hair when it has the depth picture, the face shape that is left when the hair is made wall.
- Sizes are not the cause. The Studio measures depth on a copy shrunk to `app/camera_preview.py::FOCUS_DEPTH_MAX_EDGE` and draws the depth picture at the photo's size, and a picture is sized again for the language model and for the VAE ([`../reference_encode.py`](../reference_encode.py)`::_prepare_h3_image_ref`), so the sizes are not the same along the way. But they are the same in every arm, and the head changed size between stills that differ only in the grey of the hair region.
- Not tried: a sentence asking for natural head proportions, a prompt that calls black unmeasured, a body mesh in place of the figure, a source with a hat. One scene, one seed. The fill was made by a script; the Studio loads no part model.

## What talking-head already settled

The `talking-head` repo solved the same problem for a webcam: cheap perception that runs all the time, a language model that sometimes gets the pixels, and text cues between them. Its rules are in the comment at the top of `src/talking_head/orchestrator/probes/default.json` and in `src/talking_head/orchestrator/decisions_vision.py`. Each one applies here.

| Rule there | What it means for 3D Sight |
| :--- | :--- |
| Cue text goes only on turns that carry no camera image, because the model sees the pixels otherwise | Do not restate the picture. Send only what the expander cannot read from it |
| A wrong cue is worse than a missed one, so cut-offs aim at high precision | Say nothing when the measurement is weak or the picture is not the scene |
| A cue is a short phrase in the model's own words (`phrase`); scores are shown to the person only | Staging words go to the prompt. Metres go to the summary line under it |
| Probes are data in a JSON file and are fitted to labelled photos (`probe_calibration.py`) | Thresholds such as the depth classes should be data that can be fitted, not constants in a function |
| A choice probe picks one option from a few described in words | The same kind of probe can say whether a picture is a scene, a person or an object, and so which picture to measure. No such probe exists yet in either repo |
| The user's words decide when to look harder (`classify_deixis`) | The idea text can decide when depth matters ("behind", "in front of", a camera move), in place of a manual toggle |

## What the measurement could carry

None of this is built. Each row needs one real scene against a baseline at a matched seed before it is kept ([`../AGENTS.md`](../AGENTS.md), the applied-first rules).

| Direction | What exists | What is missing |
| :--- | :--- | :--- |
| Measure the picture the output keeps the layout of | The slot is known at the call site | A rule per slot, and a scene, person or object call for composite edits |
| Depth order per subject ("the woman stands in front of the man, who is by the far wall") | The point map; the mask tools in [`masked_v2v/meta_perception_models.md`](masked_v2v/meta_perception_models.md) | Joining masks to points, and wording the order |
| Staging words in place of metres (shot size, near, middle distance, far) | Pivot depth and the depth class | A mapping to the words the vendor guides use |
| Send H3 the depth picture in place of a photo, as a layout-only reference | Built in Studio (`app/` `a0be6df` & `ca16758` across all non-video edits, `POST /api/layout_depth` + [`../scene_geometry.py`](../scene_geometry.py)`::nearness_to_grayscale_rgb` `85220adc`), reusing Tap-to-Focus's cached MoGe-2 measurement and routing `<Picture 2+>` canvas sizing; `RGB -> Heylook, depth -> H3` Expand check recorded in `depth_fill/expand_ab.json`; matched pair through the live Studio in `layout_live/`, kept | Hair-to-wall fill in `head_fix/` worked with a script, **but the owner ruled (`2026-12-15`) not to add Sapiens into Studio for this** — if addressed later, use a prompt sentence or non-Sapiens boundary cue |
| Show the expander the top-down map | The renderer | Sending it as a second image, and a check that it helps. The depth picture sent that way changed nothing (above) |
| Help an image edit place an object ("behind the armchair") | Depth at any pixel, and the still wording | Free space at a depth, and the size an object should have there |
| Check the output against the source | `score_video_3d_consistency`, and the same measurement run on a rendered frame | A comparison of the two layouts, and a place to show it |
| Turn itself on | The idea text is in hand at the call site | A deixis-style test on the idea |

## Rules for the next change

- Measure the picture whose layout the output keeps, or send nothing.
- Put words the prompt language has into the prompt, and numbers into the summary.
- No brief is better than a wrong one.
- Depth has changed a render only where H3 was given it as a picture or a clip. Handed to the expander, as words or as a picture, it has changed nothing so far.
- A depth picture carries the source's outline, hair and headwear included. A person swapped in is drawn to fill it.
- Painting a region black does not take it out of the outline. Giving it the background's depth does.
- One real scene against baseline at a matched seed decides ship or kill. The owner's eye judges the pair.

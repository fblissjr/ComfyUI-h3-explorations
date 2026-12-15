# 3D Sight and the scene-geometry stack

Last checked against the code on 2026-12-15: this repo at `3b45ac83`, the Studio app at `d00dd97`, the `talking-head` repo at `6d3d4d3`.

This page says what 3D Sight is today, how it works, what it leaves out, and what the same measurement could carry. Read it before changing or testing the feature. It is a cache of the code: where it disagrees with a `.py` file, the code is right.

## What it is

3D Sight is a toggle on Expand in H3 Studio. When it is on, the server measures the depth of the first attached picture with MoGe-2 and adds a short text brief to what the prompt expander reads.

Three things follow from that, and each has been misread at least once:

- It changes the prompt and nothing else. No latent, reference, mask or node input comes from it. If the expander ignores the brief, the render is the same as without it.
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

## What happens on Expand

1. The page shows the toggle when a picture is attached and the engine is not Ideogram (`app/web/src/components/PromptCard.tsx`), and sends `include_spatial_3d`.
2. The server reads the flag in one place, the expand worker in `app/heylook_bridge.py`. It is dropped for Ideogram. Remix and the query router do not read it.
3. Before measuring, the server asks ComfyUI whether a render is running. If one is, MoGe-2 runs on the CPU so it does not take memory from the render.
4. Only the first attached picture is measured. It is shrunk first (`max_edge` in `describe_spatial_3d_bytes`, `app/camera_preview.py`). Nothing is cached: each Expand measures again.
5. The field of view is assumed, not read from the picture, unless the caller asks for `auto_moge` (`scene_geometry.py::resolve_fov_arg`). Expand uses the default of `describe_scene_spatial_3d`, which assumes one. The brief states a field of view only when it was measured (`fov_measured`).
6. The points are reduced to: a foreground pivot (`scene_geometry.py::compute_pivot_z`), near, middle and far depth quantiles, a near-to-far range for each third of the frame, a depth class (flat, close interior, room, deep exterior) and one sentence on which side sits closer.
7. `format_spatial_3d_brief` words the result. The picture is named the way the slot's prompt names it (`_spatial_picture_label` in `app/heylook_bridge.py`), and the last line asks for different uses on a video and on a still.
8. The brief is appended to the end of the user turn (video) or to the idea (image). The system prompt is untouched and no extra image is sent. When a camera move is set on a video, its own brief is appended beside it (`describe_camera_trajectory_brief`).
9. The page gets a one-line summary to show under the prompt. If the measurement was asked for and did not make it into the prompt, the page gets a notice that names the cause (`_spatial_skip_notice`).

The brief has this shape. The values come from the measurement; the bracketed parts vary.

```text
METRIC 3D SPATIAL MEASUREMENTS OF <picture label> (HyDen MoGe-2 depth estimate from the single picture):
- Scene depth: <depth class sentence>.
- Depth bands: foreground pivot <m>, near <m>, mid <m>, background <m> (ratio <x>).
- Left / Center / Right depth: L=<near>-<far>, C=<near>-<far>, R=<near>-<far>. <which side sits closer>
- Use these spatial relationships when describing <uses for a video or for a still>; do not invent contradictory placement.
```

## What it leaves out

- It measures the first picture whatever that picture is. In first-frame video that is the scene. In `ref2va` it is an identity reference, so the brief describes a portrait and then asks the expander to stage a scene with it. In an H3-Image edit the first picture has no special role beyond sizing the canvas (the "a role for the first picture" row in [`image/h3_image.md`](image/h3_image.md)), so a composite edit can put a person first.
- It knows no subjects. The left, centre and right ranges are thirds of the frame, not people or objects. Two people at different depths in the same third come out as one range.
- It speaks in metres. H3 prompts have no slot for a distance, so the expander has to turn numbers into staging words by itself, or drop them.
- It tells the expander what it can already see. The expander is a vision model and gets the picture. Only the part of the brief the pixels do not give, such as true depth order at a distance, adds anything.
- A top-down map of the scene is built for exactly this purpose and then not sent. `video_geometry.py::_render_topdown_floorplan_png` draws it; Expand passes `include_floorplan=False`, and nothing else in the app asks for it.
- It says something even when the measurement is weak. A flat drawing gets a brief that calls the scene shallow, not silence.

## What has been shown

No render record for 3D Sight is in this repo as of the date above. The premise is that an expander writing from one picture guesses depth order and scale, and a measurement can replace the guess. That is a premise, not a result.

The first pairs were run on the render machine on 2026-12-15. The session that ran them should add them here by file name and seed, with what the brief said and whether any of it reached the expanded prompt. A pair counts only when the measured picture is the one whose layout the output keeps.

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
| Show the expander the top-down map | The renderer | Sending it as a second image, and a check that it helps |
| Help an image edit place an object ("behind the armchair") | Depth at any pixel, and the still wording | Free space at a depth, and the size an object should have there |
| Check the output against the source | `score_video_3d_consistency`, and the same measurement run on a rendered frame | A comparison of the two layouts, and a place to show it |
| Turn itself on | The idea text is in hand at the call site | A deixis-style test on the idea |

## Rules for the next change

- Measure the picture whose layout the output keeps, or send nothing.
- Put words the prompt language has into the prompt, and numbers into the summary.
- No brief is better than a wrong one.
- One real scene against baseline at a matched seed decides ship or kill. The owner's eye judges the pair.

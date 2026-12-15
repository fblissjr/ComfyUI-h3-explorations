# A layout-only reference for H3-Image in the Studio

Written 2026-12-15 by the session on the render machine that ran the test. Nothing is built. What was seen is in "What has been shown" on [`../3d_sight.md`](../3d_sight.md); this file is the one step to take next.

## State

- H3-Image was given a MoGe-2 depth picture as `<Picture 1>` and never the photo it was measured from. With a prompt that says what the picture is, it drew a full-colour photograph in the photo's layout: the same scene, then a different world on the same shapes, then both again with the owner's photo as `<Picture 2>` for the person.
- The owner saw the three sheets and, asked whether to test harder scenes before anything is built, said "No I think it works."
- It is one scene with one centred figure, one seed per still, and both pictures square. Every prompt was written by hand; none went through Expand.
- Records: the render machine's untracked `data/results/2026-12-15_3d_sight_ab/depth_fill/` (`NOTES.md`, the prompts, the graphs, `rows.jsonl`, `depth_agreement.txt`). Media: `$H3_OUTPUT_DIR/Image/sight_ab_20261215/depth_fill/`.

## The step

In H3 Studio, let the owner mark an attached picture of an image edit as layout only. H3 is then given that picture's depth picture in its place, and the prompt says what it is.

Ship or kill: one real edit of the owner's through the control, against the same pictures and idea with the photo sent as it is, at a matched seed. Keep it if the marked arm holds the layout and leaves the photo's people, clothes and colours behind. The owner's eye judges the pair.

## What the test used, to carry over

- **The depth picture.** Inverse metric depth, nearer is lighter, stretched between two quantiles of the valid pixels, grey with no colour map: `make_geometry_pictures.py` in the record folder. It needs one tracked owner beside `scene_geometry.py::depth_to_turbo_rgb`; the Studio must not grow a second renderer.
- **The words.** The opening of `depth.prompt.txt` tells H3 that the picture is a depth map and not a photograph, which way its greys run, to keep its layout, and to turn it into a full-colour photograph. `me_workshop.prompt.txt` adds a second picture for the person, who is named by picture with no feature described.
- **The graph.** The Studio's own `h3_image_edit` recipe, with the depth picture as `guide_image` and the photo in `images` (`build_fill_graphs.py` in the record folder). No node changed.
- **A check that needs no eye.** `depth_agreement.py` in the record folder measures a result with MoGe-2 and correlates its depth with the source's. It tells a kept layout from a new composition and nothing else.

## What the build has to settle first

1. **Expand has never written for a depth picture.** The prompts that worked were written by hand, by a session that had seen the photo. Compare two ways of giving the expander its footing, prompt only, on one idea against real Heylook, and read both before anything is rendered:
   - **Heylook sees what H3 sees.** It is sent the grey depth picture and told what it is. This is what the Studio does today for any attached picture.
   - **Heylook sees the photo, H3 sees the depth picture.** The slot and its `<Picture N>` number stay the same; only Heylook's copy differs, as Tap to Focus already sends Heylook a ringed copy and H3 the clean one (`app/focus_mark.py::draw_focus_mark`). The expander is told that H3 will be given only a depth map of that picture, for layout and pose, that no colour, material, light or identity carries over from it, and that every surface and subject therefore has to be described in words. The owner relayed this suggestion on 2026-12-15. It lets the expander name what each shape is (a bench, a pegboard, pipes) and carry it into a new world.

   Read both for the same things: the prompt names the picture as a depth map, asks for full colour in its layout, takes any person from the other picture by number, and gives the layout picture no colour, material, light or identity. The second way is nearer to what was tested. It can also let the photo's people and clothes back in through the expander's words, which is what the mark is there to leave out, so read for that too. The owner's instruction for anything sent to Heylook is that its prompt or system prompt carries the right context.
2. **Which picture sets the canvas.** Both test pictures were square, so the test does not show which picture `MiniMaxH3ImageSize`'s `same as the picture` follows. Check with a depth picture and a photo of different shapes.
3. **Where the depth comes from.** The Studio already measures an upload for Tap to Focus and keeps the result per upload (`app/camera_preview.py::_measure_focus_depth`). Use that measurement; do not take a second one.
4. **What the owner sees before sending.** The depth picture that H3 will get, and any sentence the control adds, word for word. Both follow from [`../../app/AGENTS.md`](../../app/AGENTS.md): show the effective value, and no precanned prompts.

## Not tested

- A second scene, a wide or outdoor one, two people, or two identity pictures on one depth picture.
- Pose alone: a grey body mesh in place of the room's depth (`body_pose.py::render` draws one). One still would say whether the control wants a third choice.
- Video: a depth clip as `<Video N>`.
- A clay-shaded picture held the layout as the depth picture did, and gained nothing over it in the one still. The surface-normal checkpoint in the model store was not used.

## Working in `app/`

When this was written another session was building in `app/` (Tap to Focus) and had uncommitted work in `app/server.py`. Run `git -C app status` first, leave its hunks alone, and build in a worktree.

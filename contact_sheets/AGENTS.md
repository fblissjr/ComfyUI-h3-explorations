# contact_sheets/: the frames of each input video, made once and kept

Loaded when a session opens a file here; the root [`AGENTS.md`](../AGENTS.md) still governs.

Every input video this repo has worked on has its raw frames laid out here as contact sheets, each tile with its frame number and nothing drawn over it, so that every session reads the same frames by the same numbers (the owner, 2026-10-10). The layout, naming and how each number is proved are in the docstring of `bench/contact_sheets.py`.

- **A question a frame number and the raw frame can answer is answered by opening a sheet:** who is on screen, where a cut falls, what someone holds, which way they face.
- **Do not make the sheets again, and do not sample the video into a scratch folder for a few stills.** Make something else only when a raw frame at this size cannot answer it (a full-size frame, a mask on a frame, a render beside its source): `bench/frame_sheet.py`, `bench/capture_masked_run.py`.
- **Sheets are made only by `bench/contact_sheets.py`, only into this folder.** If the tool refuses to keep a set, tell the owner; do not make sheets another way and trust their numbers.
- **Nothing here but this file is tracked, and nothing here is uploaded.** The pictures are frames of the owner's clips.

```
<python> bench/contact_sheets.py list              # which videos have sheets
<python> bench/contact_sheets.py find STEM FRAME   # the sheet that holds a frame
<python> bench/contact_sheets.py make VIDEO        # a new video; does nothing if its sheets exist
<python> bench/contact_sheets.py verify VIDEO      # re-check a set, writing nothing
```

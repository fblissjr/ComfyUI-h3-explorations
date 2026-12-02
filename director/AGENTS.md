# director/: the Spatial Director

Loaded when a session opens a file here; the root [`AGENTS.md`](../AGENTS.md) still governs.

A standalone web app and ComfyUI route extension that compiles spatial edits, cutouts and sound cues into H3 graphs. What it is for: [`VISION.md`](VISION.md). What is missing: [`ROADMAP.md`](ROADMAP.md). How to use it: [`docs/spatial_director_guide.md`](../docs/spatial_director_guide.md). What each module does: its docstring.

## Rules

1. Draft takes write only to ComfyUI's temp folder (`save_output` off, `director/compiler.py`). Only `POST /api/export` copies an MP4 into `$H3_OUTPUT_DIR/Video/`.
2. Top-level imports in `routes.py`, `compiler.py`, `graph_builder.py`, `store.py` and `media.py` stay standard-library or `director` modules; anything else is imported inside the function that needs it. No check enforces this.
3. Take lengths come from `h3_rules.py::on_both_clocks` (`director/compiler.py::all_on_both_clocks`), never from a hand-written list.

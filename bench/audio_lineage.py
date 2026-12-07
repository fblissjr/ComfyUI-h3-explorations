#!/usr/bin/env python3
"""End-to-end Audio Lineage & Health Diagnostic for MiniMax H3 pipelines.

Thin CLI entry point over `bench/lineage/`: traces any H3 audio artifact (job
output dir, cover-pack manifest, `audio_prep` track cache, ComfyUI API graph,
or standalone audio/video file) from raw source through `1->2` RoFormer stem
separation, conditioning, slicing, graph transforms, FLAC decode, and MP4 mux.

Usage:
  "$PY" bench/audio_lineage.py "$H3_OUTPUT_DIR/Video/<job_dir>"
  "$PY" bench/audio_lineage.py "$H3_INPUT_DIR/humanbehavior.mp4"
  "$PY" bench/audio_lineage.py "$H3_OUTPUT_DIR/Video/<job_dir>" --json [out.json] --markdown [out.md]
"""

from __future__ import annotations

from pathlib import Path
import sys

BENCH_DIR = Path(__file__).resolve().parent
REPO = BENCH_DIR.parent
for _p in (str(REPO), str(BENCH_DIR), str(REPO / "workflows")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from lineage import (  # noqa: E402, F401
    AudioNode,
    DiagnosticFlag,
    LineageReport,
    TransformEdge,
    build_lineage,
    format_markdown_report,
    format_text_report,
    main,
    measure_audio_metrics,
    probe_stream_details,
    report_to_dict,
    scrub_path,
    sha256_file,
)

if __name__ == "__main__":
    raise SystemExit(main())

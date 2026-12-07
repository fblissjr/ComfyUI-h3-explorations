"""CLI runner for MiniMax H3 end-to-end audio lineage diagnostics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .formatters import format_markdown_report, format_text_report, report_to_dict
from .graph_trace import build_lineage


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="End-to-end MiniMax H3 audio lineage, transform & health inspector.")
    p.add_argument("target", help="Job output dir, cover-pack dir/manifest.json, audio_prep track dir, workflow .json, or audio/video file.")
    p.add_argument("--prep-cache", type=Path, default=None, help="Optional extra audio_prep cache root to search for track_analysis.json.")
    p.add_argument("--no-raw-window-reprobe", action="store_true", help="Skip decoding raw source windows for exact raw-vs-separated deltas.")
    p.add_argument("--json", dest="json_out", nargs="?", const="-", default=None, help="Emit structured JSON report (stdout if omitted or '-', else write to path).")
    p.add_argument("--markdown", dest="md_out", nargs="?", const="-", default=None, help="Emit Markdown report (stdout if omitted or '-', else write to path).")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        rep = build_lineage(
            args.target,
            extra_cache=args.prep_cache,
            reprobe_raw_windows=not args.no_raw_window_reprobe,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    stdout_special = (args.json_out == "-") or (args.md_out == "-")
    if not stdout_special:
        print(format_text_report(rep))
    if args.json_out is not None:
        payload = json.dumps(report_to_dict(rep), indent=2) + "\n"
        if args.json_out == "-":
            sys.stdout.write(payload)
        else:
            out_p = Path(args.json_out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(payload)
            if not stdout_special:
                print(f"\nWrote JSON report -> {out_p}")
    if args.md_out is not None:
        md_text = format_markdown_report(rep)
        if args.md_out == "-":
            sys.stdout.write(md_text)
        else:
            out_p = Path(args.md_out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(md_text)
            if not stdout_special:
                print(f"Wrote Markdown report -> {out_p}")
    return 0

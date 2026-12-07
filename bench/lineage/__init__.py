"""End-to-end MiniMax H3 audio lineage, transform & health diagnostic package."""

from .cli import main
from .formatters import format_markdown_report, format_text_report, report_to_dict
from .graph_trace import (
    build_lineage,
    build_lineage_for_file,
    build_lineage_for_graph,
    build_lineage_for_job_dir,
    walk_graph_audio_nodes,
)
from .models import AudioNode, DiagnosticFlag, LineageReport, TransformEdge
from .prep_trace import build_cover_pack_lineage, build_track_prep_lineage
from .probe import (
    compute_metric_deltas,
    expand_scrubbed_path,
    find_cover_packs_for_sha,
    find_raw_source_file,
    find_track_analysis,
    measure_audio_metrics,
    probe_stream_details,
    scrub_path,
    sha256_file,
)

__all__ = [
    "AudioNode",
    "DiagnosticFlag",
    "LineageReport",
    "TransformEdge",
    "build_cover_pack_lineage",
    "build_lineage",
    "build_lineage_for_file",
    "build_lineage_for_graph",
    "build_lineage_for_job_dir",
    "build_track_prep_lineage",
    "compute_metric_deltas",
    "expand_scrubbed_path",
    "find_cover_packs_for_sha",
    "find_raw_source_file",
    "find_track_analysis",
    "format_markdown_report",
    "format_text_report",
    "main",
    "measure_audio_metrics",
    "probe_stream_details",
    "report_to_dict",
    "scrub_path",
    "sha256_file",
    "walk_graph_audio_nodes",
]

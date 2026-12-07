"""Data models and diagnostic thresholds for MiniMax H3 audio lineage reports."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

LOSSY_CODECS: frozenset[str] = frozenset({
    "aac", "mp3", "opus", "vorbis", "wmav2", "wmav1", "ac3", "eac3", "mp2", "amr_nb", "amr_wb",
})
AUDIO_MEDIA_EXTS: frozenset[str] = frozenset({
    ".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".webm", ".mp4", ".mkv", ".mov",
})
LOW_BITRATE_KBPS: float = 160.0
LARGE_GAIN_BOOST_DB: float = 10.0
ROFORMER_FLATNESS_DROP_WARN: float = 0.15
ROFORMER_FLATNESS_BOXY_CEILING: float = 0.28
HONK_EXCESS_DB: float = 7.0
HONK_LIFT_WARN_DB: float = 3.0
SIBLING_RMS_SPREAD_WARN_DB: float = 3.0
BIGVGAN_SAT_099_WARN: int = 10
BIGVGAN_SAT_0998_WARN: int = 5

SLICE_FILENAME_RE = re.compile(
    r"^(ref1|src|tgt)_(.+?)_(vocals|inst|mix)_(\d+(?:\.\d+)?)s_(\d+f|\d+(?:\.\d+)?s)(?:_(m\d+st|p\d+st|0st))?_32k\.wav$"
)


@dataclass
class AudioNode:
    node_id: str
    stage: str  # raw_source | raw_window | separated_stem | conditioned_master | prepared_slice | graph_input | h3_output | final_mux
    role: str
    label: str
    path: str | None = None
    exists: bool = False
    window_start_s: float | None = None
    window_dur_s: float | None = None
    stream: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class TransformEdge:
    edge_id: str
    kind: str  # ingest_decode | stem_separation | track_conditioning | slice_export | graph_load | h3_pass1 | h3_pass2 | h3_dual_channel | h3_decode | ffmpeg_mux
    sources: list[str]
    targets: list[str]
    code: str
    params: str
    deltas: dict[str, dict[str, float]] = field(default_factory=dict)
    delta_baseline: str = ""


@dataclass
class DiagnosticFlag:
    level: str  # FAIL | WARN | INFO
    code: str
    subject: str
    message: str


@dataclass
class LineageReport:
    target: str
    mode: str
    nodes: dict[str, AudioNode] = field(default_factory=dict)
    node_order: list[str] = field(default_factory=list)
    edges: list[TransformEdge] = field(default_factory=list)
    flags: list[DiagnosticFlag] = field(default_factory=list)
    context: dict[str, Any] = field(default_factory=dict)

    def add_node(self, node: AudioNode) -> AudioNode:
        if node.node_id not in self.nodes:
            self.node_order.append(node.node_id)
            self.nodes[node.node_id] = node
        else:
            existing = self.nodes[node.node_id]
            if not existing.metrics and node.metrics:
                existing.metrics = node.metrics
            if not existing.stream and node.stream:
                existing.stream = node.stream
            existing.extra.update(node.extra)
        return self.nodes[node.node_id]

    def add_edge(self, edge: TransformEdge) -> None:
        for existing in self.edges:
            if (
                existing.kind == edge.kind
                and existing.sources == edge.sources
                and existing.targets == edge.targets
                and existing.code == edge.code
            ):
                return
        self.edges.append(edge)

    def add_flag(self, level: str, code: str, subject: str, message: str) -> None:
        key = (level, code, subject, message)
        for f in self.flags:
            if (f.level, f.code, f.subject, f.message) == key:
                return
        self.flags.append(DiagnosticFlag(level=level, code=code, subject=subject, message=message))

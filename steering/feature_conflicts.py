"""Which one-pass features cannot run together, and which one yields: the one list everybody reads.

The recipe resolver (`steering/recipes.py::resolve_modules`) drops the feature that yields and says
so in `dropped`; Studio's graph builder (`app/graph_video_fx.py`, `app/graph_lens.py`) refuses the
pair with the same words; and `GET /api/options` hands the list to the page as `feature_conflicts`,
which offers to turn the yielding feature off before Generate. Add a pair here, not in one of them.

Pure data: no torch, no ComfyUI import.
"""

from __future__ import annotations

import dataclasses
from typing import Collection

#: Feature id -> what the page calls it.
FEATURE_LABELS: dict[str, str] = {
    "spatial_router": "1x World Split / Portal",
    "query_router": "1x Sight <-> Sound Split",
    "articulation": "Articulation Router",
    "clause_volume": "Clause Volume (±log m)",
    "hidden_preamble": "Hidden Briefing",
    "edit_guidance": "2x Edit Guidance",
    "separate_av_prompts": "separate Query Router audio/video prompts",
    "freeze_audio": "Freeze Audio",
    "sound_cues": "Sound Cues",
}


@dataclasses.dataclass(frozen=True)
class FeatureConflict:
    """`yields` cannot run in the same pass as `keeps`; a recipe that asks for both keeps `keeps`."""

    keeps: str
    yields: str
    hint: str = "disable one of them."

    @property
    def message(self) -> str:
        return (
            f"{FEATURE_LABELS[self.yields]} cannot be combined with {FEATURE_LABELS[self.keeps]} "
            f"in the same pass; {self.hint}"
        )

    @property
    def left_out(self) -> str:
        """The same pair as a recipe reports it, once it has dropped `yields` itself."""
        return f"{FEATURE_LABELS[self.yields]} is left out: it cannot run in the same pass as {FEATURE_LABELS[self.keeps]}."


#: `articulation_mode` values that keep the model's fast attention (`steering/lse_surgery.py::FAST_ARTIC_MODES`,
#: repeated here because this file imports no torch; `bench/check_steering_recipes.py` holds them equal).
FAST_ARTICULATION_MODES: frozenset[str] = frozenset({"off", "boost_articulation", "mute_articulation"})

#: Why a recipe's articulation mode outside that set is dropped.
SLOW_ARTICULATION_LEFT_OUT = (
    "Articulation Router is left out: this mode turns off fast attention and makes the render several times "
    "slower. Use the 1x Sight <-> Sound Split instead."
)

#: In the order they are settled: a feature dropped by an earlier row no longer conflicts with a later one.
FEATURE_CONFLICTS: tuple[FeatureConflict, ...] = (
    FeatureConflict(
        "spatial_router",
        "query_router",
        "disable one of them or use World Split's Audio World switch.",
    ),
    FeatureConflict("query_router", "articulation"),
    FeatureConflict("spatial_router", "articulation"),
    FeatureConflict("query_router", "clause_volume"),
    FeatureConflict("spatial_router", "clause_volume"),
    FeatureConflict("articulation", "clause_volume"),
    FeatureConflict("edit_guidance", "hidden_preamble"),
    FeatureConflict("spatial_router", "hidden_preamble"),
    FeatureConflict("separate_av_prompts", "hidden_preamble"),
    FeatureConflict("freeze_audio", "sound_cues", "clear one of them."),
)


def conflict_message(keeps: str, yields: str) -> str:
    """The words for a pair in the list. An unlisted pair is a programming error."""
    for row in FEATURE_CONFLICTS:
        if row.keeps == keeps and row.yields == yields:
            return row.message
    raise KeyError(f"no feature conflict listed for {keeps!r} / {yields!r}")


def settle_conflicts(active: Collection[str]) -> list[FeatureConflict]:
    """The rows that apply to `active`, each dropping its `yields`, until no pair is left."""
    left = set(active)
    out: list[FeatureConflict] = []
    for row in FEATURE_CONFLICTS:
        if row.keeps in left and row.yields in left:
            left.discard(row.yields)
            out.append(row)
    return out


def conflicts_payload() -> list[dict[str, str]]:
    """`feature_conflicts` of `GET /api/options`."""
    return [
        {
            "keeps": row.keeps,
            "yields": row.yields,
            "keeps_label": FEATURE_LABELS[row.keeps],
            "yields_label": FEATURE_LABELS[row.yields],
            "message": row.message,
        }
        for row in FEATURE_CONFLICTS
    ]

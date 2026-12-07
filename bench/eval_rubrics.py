"""Generic, model-agnostic multimodal evaluation rubrics and roll-up rules.

Defines orthogonal defect factors across audio fidelity, musicality/reference
control, video synthesis, and joint audio-video cohesion, using an even
forced-polarity 4-point scale (`pass | minor_flaw | major_flaw | fail`) that
eliminates central-tendency hedging, plus transparent deterministic roll-up into
`good | promising | bad | broken`.

Contains zero hardcoded songs, artists, models, or machine paths.
"""

from __future__ import annotations

from typing import Any

SEVERITIES: tuple[str, ...] = ("pass", "minor_flaw", "major_flaw", "fail")
SEVERITY_RANK: dict[str, int] = {
    "pass": 0,
    "minor_flaw": 1,
    "major_flaw": 2,
    "fail": 3,
    # Legacy 3-point aliases preserved for backward-compatible ledger reads
    "clean": 0,
    "mild": 1,
    "severe": 3,
}

TIERS: tuple[str, ...] = ("broken", "bad", "promising", "good")
TIER_RANK: dict[str, int] = {"broken": 0, "bad": 1, "promising": 2, "good": 3}

TASKS: tuple[str, ...] = ("auto", "music_cover", "music_video", "song_audio", "av_scene")

AUDIO_FACTORS: dict[str, str] = {
    "compression_tin_can": (
        "Hollow or boxy 1-3 kHz tin-can resonance, metallic sheen, squashed "
        "dynamics, low-bitrate swish, or over-compressed pumping."
    ),
    "mix_separation_clarity": (
        "Sounds bleeding or smearing into each other — vocals, drums, and "
        "instruments mushing into a low-quality muddy wash instead of clean layers."
    ),
    "phase_stereo_artifacts": (
        "Flat mono-collapsed soundstage, L/R doublet, chorusing, flanging, "
        "vocoder shimmer, or comb-filtering."
    ),
    "vocal_clarity_artifacts": (
        "Slurred or garbled consonants, robotic vowel buzz, unprompted vocal-fry "
        "collapse, or noise-gate clicks."
    ),
    "audio_temporal_glitches": (
        "Abrupt mid-clip timbre or volume jump, clipped opening syllable at 00:00, "
        "crackles/pops, or chopped ending."
    ),
    "pitch_key_drift": (
        "Lead vocal out of tune with the backing harmony or drifting flat/sharp "
        "across phrases."
    ),
    "arrangement_coherence": (
        "Awkward genre/instrument clash, incoherent rhythm section, or starved "
        "thin backing."
    ),
}

REFERENCE_COVER_FACTORS: dict[str, str] = {
    "ref_backing_bleed": (
        "Drums, percussion grooves, riffs, or backing instruments from the "
        "timbre-reference audio bleeding into the candidate."
    ),
    "source_voice_leak": (
        "Candidate lead vocal still sounding like the source-guide vocalist "
        "instead of the target vocalist."
    ),
    "lyric_drift_or_bleed": (
        "Wrong/invented words, stuttered extra syllables, or slipping back into "
        "lyrics from the timbre-reference audio instead of the expected lyrics."
    ),
    "artist_voice_mismatch": (
        "Lead vocal timbre, register, or phrasing failing to match the "
        "timbre-reference vocalist."
    ),
}

VIDEO_FACTORS: dict[str, str] = {
    "visual_dit_artifacts": (
        "Melting or ghosting fine detail (hands, teeth, strings, crowd), "
        "rubbery anatomy, extra props, or texture flicker."
    ),
    "temporal_video_instability": (
        "Unintended mid-clip camera cuts, periodic luminance flashes, sudden "
        "lighting pops, or frozen frames."
    ),
    "identity_drift": (
        "Subject face, hair, or outfit drifting away from the visual reference "
        "across the clip."
    ),
}

JOINT_AV_FACTORS: dict[str, str] = {
    "lip_sync_mismatch": (
        "Mouth openings, plosives, vowel shapes, or closed-lip rests out of sync "
        "with the sung or spoken syllables."
    ),
    "body_rhythm_desync": (
        "Head motion, breathing, expression, or visible instrument playing out "
        "of time with the beat and vocal energy."
    ),
    "av_world_mismatch": (
        "Audible acoustics/reverb contradicting the visible space or visible "
        "instruments."
    ),
}

BROKEN_FACTORS: frozenset[str] = frozenset({
    "pitch_key_drift",
    "lyric_drift_or_bleed",
    "lip_sync_mismatch",
    "temporal_video_instability",
    "identity_drift",
    "audio_temporal_glitches",
})

BAD_FACTORS: frozenset[str] = frozenset({
    "compression_tin_can",
    "mix_separation_clarity",
    "phase_stereo_artifacts",
    "vocal_clarity_artifacts",
    "ref_backing_bleed",
    "source_voice_leak",
    "artist_voice_mismatch",
    "arrangement_coherence",
    "visual_dit_artifacts",
    "body_rhythm_desync",
    "av_world_mismatch",
})

CORE_QUALITY_FACTORS: frozenset[str] = frozenset({
    "pitch_key_drift",
    "compression_tin_can",
    "mix_separation_clarity",
    "phase_stereo_artifacts",
    "ref_backing_bleed",
    "source_voice_leak",
    "artist_voice_mismatch",
    "lyric_drift_or_bleed",
    "lip_sync_mismatch",
})

# Canonical mapping from normalized owner tag labels to perceptual factors
# (used by `report` to measure per-tag precision/recall against owner verdicts).
TAG_TO_FACTOR: dict[str, str] = {
    "off_key": "pitch_key_drift",
    "off_key_pitch": "pitch_key_drift",
    "tin_can": "compression_tin_can",
    "tin_can_boxy": "compression_tin_can",
    "boxy": "compression_tin_can",
    "compressed": "compression_tin_can",
    "low_quality": "compression_tin_can",
    "sounds_bleeding": "mix_separation_clarity",
    "muddy_mix": "mix_separation_clarity",
    "ref_song_bleed": "ref_backing_bleed",
    "ref_bleed": "ref_backing_bleed",
    "too_source_like": "source_voice_leak",
    "source_leak": "source_voice_leak",
    "phase_doublet": "phase_stereo_artifacts",
    "mono_collapse": "phase_stereo_artifacts",
    "lip_sync_off": "lip_sync_mismatch",
    "visual_glitch": "visual_dit_artifacts",
    "wrong_lyrics": "lyric_drift_or_bleed",
    "weak_voice": "artist_voice_mismatch",
    "awkward_backing": "arrangement_coherence",
}

MONO_COLLAPSE_SIDE_MID_DB: float = -22.0


def normalize_tag(raw: str) -> str:
    """Normalize free-form owner tag strings into snake_case keys."""
    out = []
    prev_sep = False
    for ch in str(raw).strip().lower():
        if ch.isalnum():
            out.append(ch)
            prev_sep = False
        elif not prev_sep and out:
            out.append("_")
            prev_sep = True
    return "".join(out).strip("_")


def normalize_owner_tier(raw: str | None) -> str | None:
    """Map legacy or free-form owner verdict strings onto `good|promising|bad|broken`."""
    if not raw:
        return None
    s = str(raw).strip().lower()
    if s in TIER_RANK:
        return s
    if "good" in s or "keep" in s or "ship" in s or "best yet" in s:
        return "good"
    if "promis" in s:
        return "promising"
    if "broken" in s or "kill" in s or "fail" in s or "awful" in s:
        return "broken"
    if "bad" in s or "mix" in s or "pass" in s or "regress" in s:
        return "bad"
    return None


def resolve_task(
    task: str,
    *,
    has_video: bool,
    has_audio: bool,
    has_ref_audio: bool,
    has_source_audio: bool,
) -> str:
    if task != "auto":
        if task not in TASKS:
            raise ValueError(f"Unknown task {task!r}; expected one of {TASKS}")
        return task
    if has_ref_audio or has_source_audio:
        return "music_cover"
    if has_audio and not has_video:
        return "song_audio"
    if has_video and has_audio:
        return "music_video"
    return "av_scene"


def select_active_factors(
    task: str,
    *,
    has_video: bool,
    has_audio: bool,
    has_ref_image: bool,
    has_ref_audio: bool,
    has_source_audio: bool,
) -> dict[str, str]:
    """Select only the defect factors that the provided attachments can actually support."""
    eff_task = resolve_task(
        task,
        has_video=has_video,
        has_audio=has_audio,
        has_ref_audio=has_ref_audio,
        has_source_audio=has_source_audio,
    )
    active: dict[str, str] = {}
    if has_audio or has_video:
        if has_audio or eff_task in ("music_cover", "music_video", "song_audio", "av_scene"):
            for k, v in AUDIO_FACTORS.items():
                if eff_task == "av_scene" and k in ("pitch_key_drift", "arrangement_coherence"):
                    continue
                active[k] = v
    if eff_task == "music_cover":
        if has_ref_audio:
            active["ref_backing_bleed"] = REFERENCE_COVER_FACTORS["ref_backing_bleed"]
            active["artist_voice_mismatch"] = REFERENCE_COVER_FACTORS["artist_voice_mismatch"]
            active["lyric_drift_or_bleed"] = REFERENCE_COVER_FACTORS["lyric_drift_or_bleed"]
        if has_source_audio:
            active["source_voice_leak"] = REFERENCE_COVER_FACTORS["source_voice_leak"]
            active.setdefault("lyric_drift_or_bleed", REFERENCE_COVER_FACTORS["lyric_drift_or_bleed"])
    if has_video:
        active["visual_dit_artifacts"] = VIDEO_FACTORS["visual_dit_artifacts"]
        active["temporal_video_instability"] = VIDEO_FACTORS["temporal_video_instability"]
        if has_ref_image:
            active["identity_drift"] = VIDEO_FACTORS["identity_drift"]
        if has_audio or eff_task in ("music_cover", "music_video", "av_scene"):
            active.update(JOINT_AV_FACTORS)
    return active


def build_response_schema(active_factors: dict[str, str]) -> dict[str, Any]:
    """Build strict Gemini Interactions API `response_format` JSON Schema.

    Orders `summary`, `moments`, and `primary_defects` ahead of `factors` so
    observations are written before factor ratings are committed.
    """
    if not active_factors:
        raise ValueError("active_factors cannot be empty")
    factor_keys = list(active_factors.keys())
    factor_props = {
        k: {"type": "string", "enum": list(SEVERITIES), "description": desc}
        for k, desc in active_factors.items()
    }
    return {
        "type": "text",
        "mime_type": "application/json",
        "schema": {
            "type": "object",
            "properties": {
                "summary": {
                    "type": "string",
                    "description": (
                        "Blunt 1-2 sentence clinical listening/viewing verdict on overall "
                        "fidelity, tuning, separation, and realism."
                    ),
                },
                "moments": {
                    "type": "array",
                    "description": (
                        "Timestamped localized defects heard or seen (empty only if truly clean). "
                        "Every `major_flaw` or `fail` factor must be backed by at least one entry here."
                    ),
                    "items": {
                        "type": "object",
                        "properties": {
                            "t_start_s": {"type": "number"},
                            "t_end_s": {"type": "number"},
                            "modality": {"type": "string", "enum": ["audio", "video", "av"]},
                            "factor": {"type": "string", "enum": factor_keys},
                            "severity": {"type": "string", "enum": ["minor_flaw", "major_flaw", "fail"]},
                            "detail": {"type": "string"},
                        },
                        "required": [
                            "t_start_s",
                            "t_end_s",
                            "modality",
                            "factor",
                            "severity",
                            "detail",
                        ],
                    },
                },
                "primary_defects": {
                    "type": "array",
                    "description": "Up to 4 highest-impact factor keys hurting this clip (empty if good).",
                    "items": {"type": "string", "enum": factor_keys},
                },
                "factors": {
                    "type": "object",
                    "properties": factor_props,
                    "required": factor_keys,
                },
            },
            "required": ["summary", "moments", "primary_defects", "factors"],
        },
    }


def build_pairwise_schema(active_factors: dict[str, str]) -> dict[str, Any]:
    """Build strict forced-choice pairwise A/B comparison JSON Schema."""
    if not active_factors:
        raise ValueError("active_factors cannot be empty")
    factor_keys = list(active_factors.keys())
    per_factor_props = {
        k: {
            "type": "string",
            "enum": ["A", "B", "tie"],
            "description": f"Which candidate is cleaner/better on {k} ({desc})",
        }
        for k, desc in active_factors.items()
    }
    return {
        "type": "text",
        "mime_type": "application/json",
        "schema": {
            "type": "object",
            "properties": {
                "key_differences": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "per_factor": {
                    "type": "object",
                    "properties": per_factor_props,
                    "required": factor_keys,
                },
                "overall_winner": {"type": "string", "enum": ["A", "B", "tie"]},
                "summary": {"type": "string"},
            },
            "required": ["key_differences", "per_factor", "overall_winner", "summary"],
        },
    }


def build_eval_prompt(
    attachment_roles: list[str],
    active_factors: dict[str, str],
    *,
    expected_lyrics: str | None = None,
    dsp_context: dict[str, Any] | None = None,
) -> str:
    """Construct a generic, zero-filename-leak multimodal rubric prompt."""
    lines = [
        "You are a ruthless mastering engineer and video QA auditor evaluating an AI-generated clip.",
        "Judge strictly by real commercial listening/viewing standards, NOT forgiving 'good for AI' grading.",
        "Listen closely to the lossless audio for tin-can/hollow compression, muddy instruments bleeding",
        "into each other, flat mono-squashed soundstage, off-key vocal drift, and reference-track drum/riff bleed.",
        "",
        "Attachments in exact order (no filenames are supplied):",
    ]
    for idx, role in enumerate(attachment_roles, 1):
        lines.append(f"  {idx}. {role}")

    if expected_lyrics:
        lines.append("")
        lines.append(f"Expected sung/spoken text: {expected_lyrics}")

    if dsp_context:
        compact = ", ".join(f"{k}={v}" for k, v in dsp_context.items() if v is not None)
        if compact:
            lines.append("")
            lines.append(f"Measured local signal telemetry (secondary context; trust your ears/eyes): {compact}")

    lines.extend([
        "",
        "Forced-polarity 4-level rating scale (NO neutral middle — decide good side vs bad side on every factor):",
        "  - pass: clean by real listener/viewer standards; use `pass` whenever you have NO concrete defect for a factor",
        "    (for example, if the timbre reference audio is solo vocals with no drums/instruments, `ref_backing_bleed` is `pass`).",
        "  - minor_flaw: small, localized polish flaw that does NOT spoil listening/watching; clip still feels genuinely promising.",
        "  - major_flaw: clear, distracting defect that makes the clip sound/look low-quality, muddy, hollow/tin-can,",
        "    karaoke-like, bleeding together, or noticeably off-pitch.",
        "  - fail: dealbreaking failure (unlistenable compression/mush, blatantly off-key, heavy ref-song drum bleed,",
        "    garbled lyrics, broken lip-sync, or severe visual break).",
        "",
        "Strict grounding rules:",
        "  1. Write `summary`, timestamped `moments`, and `primary_defects` FIRST from what you actually hear and see.",
        "  2. Every factor rated `major_flaw` or `fail` MUST have a concrete timestamped entry in `moments`.",
        "  3. Do NOT hedge clean factors to `minor_flaw` — differentiate cleanly between `pass` dimensions and actual defects.",
        "",
        "Factors to score:",
    ])
    for k, desc in active_factors.items():
        lines.append(f"  - {k}: {desc}")
    lines.append("")
    lines.append("Return JSON strictly matching the schema.")
    return "\n".join(lines)


def build_pairwise_prompt(
    attachment_roles: list[str],
    active_factors: dict[str, str],
    *,
    expected_lyrics: str | None = None,
) -> str:
    """Construct a generic forced-choice pairwise A/B evaluation prompt."""
    lines = [
        "You are comparing two AI-generated media candidates (Candidate A vs Candidate B) on identical criteria.",
        "Prefer concrete audible/visual differences over ties; only return `tie` when genuinely indistinguishable.",
        "",
        "Attachments in exact order:",
    ]
    for idx, role in enumerate(attachment_roles, 1):
        lines.append(f"  {idx}. {role}")
    if expected_lyrics:
        lines.append("")
        lines.append(f"Expected sung/spoken text: {expected_lyrics}")
    lines.append("")
    lines.append("For each factor, choose which candidate is cleaner/better (`A`, `B`, or `tie`):")
    for k, desc in active_factors.items():
        lines.append(f"  - {k}: {desc}")
    lines.append("")
    lines.append("Return JSON strictly matching the schema.")
    return "\n".join(lines)


def rollup_tier(
    factors: dict[str, str],
    dsp_cv: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministic, transparent roll-up from Granularity 2 factors -> 4-tier verdict."""
    dsp = dsp_cv or {}
    audio_health = dsp.get("audio_health") if isinstance(dsp.get("audio_health"), dict) else dsp

    def _rank(val: str | None) -> int:
        return SEVERITY_RANK.get(str(val), 0)

    broken_triggers = sorted(k for k in BROKEN_FACTORS if _rank(factors.get(k)) >= 3)
    if isinstance(audio_health, dict):
        clipped = audio_health.get("clipped", 0)
        if isinstance(clipped, (int, float)) and clipped > 100:
            broken_triggers.append("dsp_clipped")
        if audio_health.get("mono_collapse") is True:
            broken_triggers.append("dsp_mono_collapse")
        else:
            sm_db = audio_health.get("side_mid_full_db")
            if isinstance(sm_db, (int, float)) and sm_db < MONO_COLLAPSE_SIDE_MID_DB:
                broken_triggers.append("dsp_mono_collapse")

    bad_triggers = sorted(k for k in BAD_FACTORS if _rank(factors.get(k)) >= 3)
    broken_majors = sorted(k for k in BROKEN_FACTORS if _rank(factors.get(k)) == 2)
    core_majors = sorted(k for k in CORE_QUALITY_FACTORS if _rank(factors.get(k)) == 2)
    all_majors = sorted(k for k, v in factors.items() if _rank(v) == 2)
    all_minors = sorted(k for k, v in factors.items() if _rank(v) == 1)

    if broken_triggers:
        tier = "broken"
    elif bad_triggers or broken_majors or len(core_majors) >= 2:
        tier = "bad"
    elif all_majors or len(all_minors) >= 2:
        tier = "promising"
    else:
        tier = "good"

    return {
        "tier": tier,
        "tier_rank": TIER_RANK[tier],
        "broken_triggers": broken_triggers,
        "bad_triggers": sorted(set(bad_triggers + broken_majors)),
        "major_flaws": all_majors,
        "bottlenecks_blocking_good": sorted(set(all_majors + all_minors)),
    }

"""Generic, model-agnostic multimodal evaluation rubrics and roll-up rules.

Defines orthogonal defect factors across audio fidelity, musicality/reference
control, video synthesis, and joint audio-video cohesion, supporting both:
  1. Gemini Decisions API (`gemini-decision-1`): parallel, isolated 4-level
     linear `score` rubrics (0..3) and pairwise `choice` comparisons returning
     calibrated probabilities and confidence with zero output tokens.
  2. Interactions API structured JSON (`gemini-4-neon`): forced-polarity 4-point
     scale (`pass | minor_flaw | major_flaw | fail`) with timestamped `moments`
     for on-demand diagnostic deep dives.

Contains zero hardcoded songs, artists, models, or machine paths.
"""

from __future__ import annotations

import re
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

# Thresholds converting continuous Decisions API expected score [0..3] to discrete level.
SCORE_LEVEL_THRESHOLDS: tuple[float, float, float] = (0.65, 1.55, 2.35)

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

# Decisions API per-factor score specs: full self-contained instructions (the model
# never sees question keys) and 4 clearly distinct linear levels (0=clean .. 3=fail).
DECISION_FACTOR_SPECS: dict[str, dict[str, Any]] = {
    "compression_tin_can": {
        "instructions": (
            "Listen closely to the Candidate audio track by commercial mastering standards. "
            "How severe is any hollow/boxy 1-3 kHz tin-can resonance, metallic sheen, "
            "low-bitrate swish, or over-compressed squashed dynamics?"
        ),
        "criteria": [
            "Open, natural tonal balance and healthy dynamics with no tin-can boxiness or metallic compression.",
            "Slight hollowness or mild compression sheen in brief moments, still pleasant to listen to.",
            "Clearly boxy, tin-can, or over-compressed low-quality sound that degrades listening.",
            "Severe unlistenable tin-can hollowness, harsh metallic artifacts, or crushed pumping throughout.",
        ],
    },
    "mix_separation_clarity": {
        "instructions": (
            "Listen closely to the Candidate audio track. How severely do the lead vocal, "
            "drums, bass, and instruments bleed or smear into a muddy low-quality wash "
            "instead of sitting in clean, distinct layers?"
        ),
        "criteria": [
            "Clean, well-separated mix layers where vocals and instruments sit clearly without smearing.",
            "Minor localized muddiness or slight instrument overlap that does not spoil clarity.",
            "Noticeable muddy wash with sounds bleeding and masking each other across phrases.",
            "Heavy indistinct mush where vocals and backing instruments collapse into smeared noise.",
        ],
    },
    "phase_stereo_artifacts": {
        "instructions": (
            "Evaluate the stereo image and phase coherence of the Candidate audio track. "
            "How severe is any flat mono collapse, L/R doublet, flanging, chorusing, "
            "comb-filtering, or vocoder shimmer?"
        ),
        "criteria": [
            "Natural, stable stereo image with clean phase and no flanging, shimmer, or mono collapse.",
            "Subtle stereo narrowness or brief light shimmer that is barely distracting.",
            "Noticeably flat/mono-collapsed soundstage, phasey comb-filtering, or obvious vocoder shimmer.",
            "Severe broken phase, robotic flanging/doublets, or completely collapsed hollow mono sound.",
        ],
    },
    "vocal_clarity_artifacts": {
        "instructions": (
            "Focus on the lead vocal intelligibility and texture in the Candidate audio track. "
            "How severe are slurred/garbled consonants, robotic vowel buzz, vocal-fry collapse, "
            "or noise-gate clicks?"
        ),
        "criteria": [
            "Natural human vocal articulation with clear consonants and smooth, lifelike vowels.",
            "Occasional slight consonant softness or minor synthetic edge on a single syllable.",
            "Noticeably robotic vowel buzz, slurred consonants, or unnatural vocal texture.",
            "Heavily garbled, unintelligible, or glitchy robotic vocals throughout.",
        ],
    },
    "audio_temporal_glitches": {
        "instructions": (
            "Check the Candidate audio track from start to finish for temporal defects: "
            "clipped opening onset at 00:00, sudden mid-clip timbre or volume jumps, "
            "crackles, pops, dropouts, or an abruptly chopped ending."
        ),
        "criteria": [
            "Smooth temporal continuity from start to end with zero clicks, dropouts, or abrupt jumps.",
            "One tiny transient imperfection at an edge or transition that barely distracts.",
            "Clear audible volume/timbre jump, clipped start, or repeating pops/clicks mid-clip.",
            "Severe audio dropouts, jarring splice jumps, or harsh crackles breaking continuity.",
        ],
    },
    "pitch_key_drift": {
        "instructions": (
            "Listen critically to the lead vocal pitch against the backing harmony in the "
            "Candidate audio track. How severely does the vocal sing out of tune, clash with "
            "the harmonic key, or drift flat/sharp across phrases?"
        ),
        "criteria": [
            "Lead vocal stays firmly in tune and locked to the backing harmony throughout.",
            "One brief slight pitch bend or minor intonation wobble that quickly resolves.",
            "Clearly flat or sharp notes that clash noticeably with the chords or melody.",
            "Blatantly off-key, wrong-scale, or persistently out-of-tune singing that ruins the track.",
        ],
    },
    "arrangement_coherence": {
        "instructions": (
            "Evaluate the musical arrangement and rhythm section in the Candidate audio track. "
            "How severe is any awkward genre/instrument clash, disjointed groove, or starved thin backing?"
        ),
        "criteria": [
            "Cohesive, musical arrangement with steady groove and fitting instrumentation.",
            "Mostly coherent backing with minor awkwardness or slightly sparse instrumentation.",
            "Noticeably disjointed rhythm section, clashing styles, or distracting karaoke-like backing.",
            "Chaotic, incoherent, or broken accompaniment that fights the vocal performance.",
        ],
    },
    "ref_backing_bleed": {
        "instructions": (
            "Compare the Timbre / vocalist reference audio against the Candidate audio track. "
            "How severely do background drums, percussion grooves, riffs, or backing instruments "
            "from the timbre-reference track bleed into the Candidate? (If the timbre reference is "
            "clean solo vocals with no backing instruments, rate level 0.)"
        ),
        "criteria": [
            "Zero audible drums, riffs, or backing instruments bleeding from the timbre-reference track.",
            "Faint, barely audible hint of timbre-reference texture that does not interfere.",
            "Noticeable drums, bassline, or instrument fragments from the timbre-reference bleeding in.",
            "Heavy, unmistakable backing-track bleed from the timbre-reference overriding the candidate.",
        ],
    },
    "source_voice_leak": {
        "instructions": (
            "Compare the Source melody and timing guide audio against the Candidate audio track. "
            "How much does the Candidate lead vocal still sound like the source-guide singer "
            "instead of being transformed into the timbre-reference vocalist?"
        ),
        "criteria": [
            "Candidate lead vocal clearly belongs to the target vocalist with zero source-singer leak.",
            "Mostly target vocalist with brief subtle phrasing traces of the source-guide singer.",
            "Candidate vocal sounds noticeably blended with or leaning toward the source-guide singer.",
            "Candidate vocal still unmistakably sounds like the source-guide singer rather than the target.",
        ],
    },
    "lyric_drift_or_bleed": {
        "instructions": (
            "Compare the sung/spoken words in the Candidate audio track against the expected lyrics "
            "and source melody guide. How severe are wrong/invented words, stuttered syllables, "
            "or words bleeding in from the timbre-reference track?"
        ),
        "criteria": [
            "All sung/spoken words match the expected lyrics cleanly with natural phrasing.",
            "One minor slurred word or slight syllable slip that does not confuse the lyric.",
            "Multiple wrong, skipped, repeated, or invented words or noticeable reference-lyric bleed.",
            "Severe garbled gibberish, completely wrong lyrics, or heavy timbre-reference lyrics taking over.",
        ],
    },
    "artist_voice_mismatch": {
        "instructions": (
            "Compare the lead vocal timbre, register, and vocal character in the Candidate audio "
            "against the Timbre / vocalist reference audio. How poorly does the Candidate capture "
            "the target vocalist's distinctive voice?"
        ),
        "criteria": [
            "Unmistakable, authentic match to the timbre-reference vocalist's tone and register.",
            "Recognizable likeness to the timbre-reference vocalist, slightly smoothed or generic in spots.",
            "Weak or generic vocal resemblance that only faintly recalls the timbre-reference vocalist.",
            "Completely wrong voice identity with no recognizable match to the timbre-reference vocalist.",
        ],
    },
    "visual_dit_artifacts": {
        "instructions": (
            "Inspect the Candidate video frames carefully. How severe are visual generation "
            "artifacts such as melting or ghosting hands/teeth/instruments, rubbery anatomy, "
            "extra morphing objects, or heavy texture flicker?"
        ),
        "criteria": [
            "Crisp, coherent visual detail with natural anatomy and no distracting morphing or flicker.",
            "Minor brief fine-detail softness or tiny background flicker that rarely draws the eye.",
            "Clearly visible warping of hands, face, mouth, or props or distracting texture flicker.",
            "Severe visual breakdown with melting anatomy, severe ghosting, or garbled frames.",
        ],
    },
    "temporal_video_instability": {
        "instructions": (
            "Watch the Candidate video from start to finish for temporal video stability. "
            "How severe are unintended mid-clip cuts, periodic luminance flashes, sudden "
            "lighting pops, or frozen frames?"
        ),
        "criteria": [
            "Smooth, continuous motion and stable lighting across the entire clip.",
            "One mild lighting shift or subtle cadence hitch that barely interrupts flow.",
            "Noticeable lighting pops, periodic flashes, stuttered motion, or awkward camera jumps.",
            "Severe unintended cuts, strobing flashes, or long frozen/broken video segments.",
        ],
    },
    "identity_drift": {
        "instructions": (
            "Compare the subject in the Candidate video against the Visual reference still. "
            "How severely does the subject's face, hair, age, or outfit drift away from the reference?"
        ),
        "criteria": [
            "Subject face, hair, and outfit stay faithfully locked to the visual reference throughout.",
            "Strong overall likeness with slight minor variation in expression, hair, or lighting.",
            "Noticeable facial or outfit drift where the subject begins to look like a different person.",
            "Severe identity mismatch or morphing into an unrecognizable subject.",
        ],
    },
    "lip_sync_mismatch": {
        "instructions": (
            "Compare the mouth movements in the Candidate video against the sung/spoken words in "
            "the Candidate audio. How severe is any lip-sync timing offset, wrong vowel/plosive "
            "shape, or mouth flapping during silence?"
        ),
        "criteria": [
            "Natural, tight lip-sync with mouth openings, plosives, and rests aligned to the audio.",
            "Mostly synced with occasional slight timing looseness on fast syllables.",
            "Noticeably out-of-sync mouth motion, mismatched syllables, or moving lips during rests.",
            "Severely broken lip-sync: frozen mouth while singing, silent lip-flapping, or gross offset.",
        ],
    },
    "body_rhythm_desync": {
        "instructions": (
            "Watch the performer's head movement, breathing, body posture, and visible instruments "
            "in the Candidate video alongside the Candidate audio beat. How out of sync is the physical rhythm?"
        ),
        "criteria": [
            "Physical motion, phrasing, and visible playing feel locked to the beat and vocal energy.",
            "Generally natural movement with minor rhythmic stiffness or slight lag.",
            "Noticeably mismatched body energy or visible playing out of time with the beat.",
            "Completely disconnected or stiff physical motion contradicting the musical rhythm.",
        ],
    },
    "av_world_mismatch": {
        "instructions": (
            "Compare the audible room acoustics and instruments in the Candidate audio with the "
            "visible space and instruments in the Candidate video. How strongly do they contradict?"
        ),
        "criteria": [
            "Audible room acoustics and sound sources feel completely believable for the visible scene.",
            "Minor acoustic mismatch (e.g. slightly wetter/drier reverb than the room suggests).",
            "Noticeable contradiction between visible setting/instruments and what is heard.",
            "Jarring audio-visual mismatch where the soundtrack clearly belongs to a different space.",
        ],
    },
}

OVERALL_QUALITY_DECISION_SPEC: dict[str, Any] = {
    "instructions": (
        "Act as a strict commercial mastering engineer and video QA reviewer. "
        "Considering audio fidelity, tuning, mix separation, reference fidelity, and visual/AV "
        "cohesion together, rate the overall quality tier of the Candidate clip."
    ),
    "criteria": [
        "Broken: unusable failure with severe off-key vocals, unlistenable mush/mono collapse, garbled lyrics, or severe visual break.",
        "Bad: clearly low-quality, tin-can/compressed, muddy bleeding sounds, heavy reference bleed, or weak voice match.",
        "Promising: genuinely solid core performance and acoustics with only 1-2 localized flaws to polish.",
        "Good: clean, natural commercial-grade audio and visuals ready to keep or ship as-is.",
    ],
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
_WORD_RE = re.compile(r"[a-z0-9]+")
_NEG_POSITIVE_RE = re.compile(
    r"\b(?:not|no|never|don'?t|do\s+not)\s+(?:a\s+)?(?:good|great|keep|keeper|ship|winner|promising)\b"
)
_NOT_BROKEN_RE = re.compile(r"\b(?:not|no|never)\s+broken\b")
_NOT_BAD_RE = re.compile(r"\b(?:not|no|never)\s+(?:bad|awful|regression|regress)\b")
_PROMISING_RE = re.compile(r"\bpromising\b")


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
    """Map legacy or free-form owner verdict strings onto `good|promising|bad|broken`.

    Uses word-boundary tokens and checks negations carefully so neutral words like
    bare `pass`, `clean mix`, `unpromising`, `compromised`, or `not bad` are never
    misclassified.
    """
    if not raw:
        return None
    s = str(raw).strip().lower()
    if s in TIER_RANK:
        return s

    # Scrub explicit negated defect phrases before checking defect keywords
    s_clean = _NOT_BROKEN_RE.sub(" ", s)
    s_clean = _NOT_BAD_RE.sub(" ", s_clean)
    tokens = set(_WORD_RE.findall(s_clean))

    # Severe broken signals take precedence even if paired with "not good"
    if (
        tokens & {"broken", "kill", "fail", "failed", "awful", "unusable", "garbled", "unplayable"}
        or "broken /" in s_clean
    ):
        return "broken"

    # Explicit negations of positive terms -> bad
    if _NEG_POSITIVE_RE.search(s):
        return "bad"

    if (
        tokens & {"bad", "mixed", "regress", "regression", "reject", "rejected", "poor", "weak", "unpromising"}
        or any(p in s_clean for p in ("hard pass", "pass on", "mixed / pass", "mixed/pass"))
    ):
        return "bad"

    if _PROMISING_RE.search(s_clean):
        return "promising"

    if (
        tokens & {"good", "keep", "keeper", "ship", "great", "excellent", "winner"}
        or "best yet" in s_clean
    ):
        return "good"

    return None


def score_to_severity(score: float) -> str:
    """Convert a continuous Decisions API expected score [0..3] to a discrete 4-level severity."""
    t0, t1, t2 = SCORE_LEVEL_THRESHOLDS
    if score < t0:
        return "pass"
    if score < t1:
        return "minor_flaw"
    if score < t2:
        return "major_flaw"
    return "fail"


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
    if has_audio:
        for k, v in AUDIO_FACTORS.items():
            if eff_task == "av_scene" and k in ("pitch_key_drift", "arrangement_coherence"):
                continue
            active[k] = v
    if eff_task == "music_cover" and has_audio:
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
        if has_audio:
            active.update(JOINT_AV_FACTORS)
    return active


# ---------------------------------------------------------------------------
# Gemini Decisions API (`gemini-decision-1`) Question Builders & Parsers
# ---------------------------------------------------------------------------

def build_decision_questions(
    active_factors: dict[str, str],
    *,
    expected_lyrics: str | None = None,
    include_overall: bool = True,
) -> dict[str, dict[str, Any]]:
    """Build parallel Decisions API `score` questions (4 ordered linear levels, 0 output tokens)."""
    if not active_factors:
        raise ValueError("active_factors cannot be empty")
    questions: dict[str, dict[str, Any]] = {}
    for key, fallback_desc in active_factors.items():
        spec = DECISION_FACTOR_SPECS.get(key)
        if spec is not None:
            instr = str(spec["instructions"])
            criteria = list(spec["criteria"])
        else:
            instr = f"Rate the severity of this issue in the Candidate clip: {fallback_desc}"
            criteria = [
                "Clean by commercial standards with no distracting defect.",
                "Minor localized polish flaw that does not spoil listening or viewing.",
                "Clear distracting defect that noticeably degrades quality.",
                "Severe dealbreaking failure.",
            ]
        if expected_lyrics and key == "lyric_drift_or_bleed":
            instr = f"{instr} Expected sung/spoken lyrics: {expected_lyrics}"
        questions[key] = {
            "type": "score",
            "instructions": instr,
            "criteria": criteria,
        }
    if include_overall:
        ov_instr = str(OVERALL_QUALITY_DECISION_SPEC["instructions"])
        if expected_lyrics:
            ov_instr = f"{ov_instr} Expected sung/spoken lyrics: {expected_lyrics}"
        questions["overall_quality"] = {
            "type": "score",
            "instructions": ov_instr,
            "criteria": list(OVERALL_QUALITY_DECISION_SPEC["criteria"]),
        }
    return questions


def build_decision_pairwise_questions(
    active_factors: dict[str, str],
    *,
    expected_lyrics: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Build parallel Decisions API `choice` questions for pairwise A/B evaluation."""
    if not active_factors:
        raise ValueError("active_factors cannot be empty")
    questions: dict[str, dict[str, Any]] = {}
    for key, desc in active_factors.items():
        instr = (
            f"Compare Candidate A and Candidate B on this criterion: {desc} "
            "Which candidate is cleaner and higher quality?"
        )
        if expected_lyrics and key == "lyric_drift_or_bleed":
            instr = f"{instr} Expected sung/spoken lyrics: {expected_lyrics}"
        questions[key] = {
            "type": "choice",
            "instructions": instr,
            "criteria": {
                "A": "Candidate A is clearly cleaner and better on this criterion.",
                "B": "Candidate B is clearly cleaner and better on this criterion.",
                "tie": "Both candidates are genuinely indistinguishable on this criterion.",
            },
        }
    ov_instr = (
        "Considering commercial audio fidelity, tuning, separation, reference match, and visuals "
        "together, which candidate (A or B) is the stronger clip overall?"
    )
    if expected_lyrics:
        ov_instr = f"{ov_instr} Expected sung/spoken lyrics: {expected_lyrics}"
    questions["overall_winner"] = {
        "type": "choice",
        "instructions": ov_instr,
        "criteria": {
            "A": "Candidate A is stronger overall.",
            "B": "Candidate B is stronger overall.",
            "tie": "Both candidates are equally strong overall.",
        },
    }
    return questions


def parse_decision_answers(
    answers: dict[str, Any],
    active_factors: dict[str, str],
) -> dict[str, Any]:
    """Convert raw Decisions API `answers` map into structured factors, continuous scores, and confidences."""
    if not isinstance(answers, dict) or not answers:
        raise RuntimeError("Decisions API returned empty answers (possible safety block or invalid request).")

    factors: dict[str, str] = {}
    factor_scores: dict[str, float] = {}
    factor_confidences: dict[str, float] = {}
    factor_probabilities: dict[str, dict[str, float]] = {}

    missing: list[str] = []
    for key in active_factors:
        ans = answers.get(key)
        if not isinstance(ans, dict):
            missing.append(key)
            continue
        raw_score = ans.get("score")
        probs = ans.get("probabilities") if isinstance(ans.get("probabilities"), dict) else {}
        if isinstance(raw_score, (int, float)):
            score = round(float(raw_score), 4)
        elif probs:
            score = round(sum(float(k) * float(v) for k, v in probs.items()), 4)
        else:
            missing.append(key)
            continue
        conf = ans.get("confidence")
        factor_scores[key] = score
        factors[key] = score_to_severity(score)
        if isinstance(conf, (int, float)):
            factor_confidences[key] = round(float(conf), 4)
        if probs:
            factor_probabilities[key] = {str(k): round(float(v), 4) for k, v in probs.items()}

    if missing:
        raise RuntimeError(
            f"Decisions API response missing {len(missing)} requested factor answer(s): {missing[:6]}"
        )

    primary_defects = [
        k for k, _s in sorted(factor_scores.items(), key=lambda kv: kv[1], reverse=True)
        if _s >= 1.25
    ][:4]

    overall: dict[str, Any] | None = None
    ov_ans = answers.get("overall_quality")
    if isinstance(ov_ans, dict) and isinstance(ov_ans.get("score"), (int, float)):
        ov_score = round(float(ov_ans["score"]), 4)
        ov_probs = ov_ans.get("probabilities") if isinstance(ov_ans.get("probabilities"), dict) else {}
        if ov_probs:
            best_idx = int(max(ov_probs, key=lambda idx: float(ov_probs[idx])))
        else:
            best_idx = max(0, min(len(TIERS) - 1, int(round(ov_score))))
        best_idx = max(0, min(len(TIERS) - 1, best_idx))
        overall = {
            "score": ov_score,
            "tier": TIERS[best_idx],
            "confidence": round(float(ov_ans["confidence"]), 4) if isinstance(ov_ans.get("confidence"), (int, float)) else None,
            "probabilities": {str(k): round(float(v), 4) for k, v in ov_probs.items()},
        }

    return {
        "factors": factors,
        "factor_scores": factor_scores,
        "factor_confidences": factor_confidences,
        "factor_probabilities": factor_probabilities,
        "primary_defects": primary_defects,
        "overall_quality": overall,
        "moments": [],
        "summary": "",
    }


def parse_decision_pairwise_answers(
    answers: dict[str, Any],
    active_factors: dict[str, str],
) -> dict[str, Any]:
    """Convert raw Decisions API pairwise `choice` answers into a clean A/B comparison record."""
    if not isinstance(answers, dict) or not answers:
        raise RuntimeError("Decisions API returned empty pairwise answers.")

    per_factor: dict[str, str] = {}
    per_factor_details: dict[str, dict[str, Any]] = {}
    diffs: list[tuple[float, str]] = []
    missing: list[str] = []

    for key in active_factors:
        ans = answers.get(key)
        if not isinstance(ans, dict) or not isinstance(ans.get("choice"), str):
            missing.append(key)
            continue
        choice = str(ans["choice"])
        conf = round(float(ans["confidence"]), 4) if isinstance(ans.get("confidence"), (int, float)) else 0.0
        probs = ans.get("probabilities") if isinstance(ans.get("probabilities"), dict) else {}
        per_factor[key] = choice
        per_factor_details[key] = {
            "choice": choice,
            "confidence": conf,
            "probabilities": {str(k): round(float(v), 4) for k, v in probs.items()},
        }
        if choice in ("A", "B") and conf >= 0.55:
            diffs.append((conf, f"{key}: {choice} (conf={conf:.2f})"))

    ov = answers.get("overall_winner")
    if missing or not isinstance(ov, dict) or not isinstance(ov.get("choice"), str):
        raise RuntimeError(
            f"Decisions API pairwise response incomplete (missing factors={missing[:6]}, "
            f"has_overall_winner={isinstance(ov, dict) and isinstance(ov.get('choice'), str)})"
        )

    diffs.sort(key=lambda item: item[0], reverse=True)
    return {
        "overall_winner": str(ov["choice"]),
        "overall_confidence": round(float(ov["confidence"]), 4) if isinstance(ov.get("confidence"), (int, float)) else None,
        "overall_probabilities": {
            str(k): round(float(v), 4)
            for k, v in (ov.get("probabilities") or {}).items()
        } if isinstance(ov.get("probabilities"), dict) else {},
        "per_factor": per_factor,
        "per_factor_details": per_factor_details,
        "key_differences": [txt for _, txt in diffs[:6]],
    }


# ---------------------------------------------------------------------------
# Interactions API (`gemini-4-neon`) Compact Schema & Prompts
# ---------------------------------------------------------------------------

def build_response_schema(active_factors: dict[str, str]) -> dict[str, Any]:
    """Build compact Gemini Interactions API `response_format` JSON Schema.

    Factor definitions live once in `build_eval_prompt` (not duplicated inside the
    schema) to avoid ~1,000-1,500 wasted schema input tokens per call.
    Orders `summary`, `moments`, and `primary_defects` ahead of `factors` so
    observations are written before factor ratings are committed.
    """
    if not active_factors:
        raise ValueError("active_factors cannot be empty")
    factor_keys = list(active_factors.keys())
    factor_props = {
        k: {"type": "string", "enum": list(SEVERITIES)}
        for k in factor_keys
    }
    return {
        "type": "text",
        "mime_type": "application/json",
        "schema": {
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "moments": {
                    "type": "array",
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
    """Build compact forced-choice pairwise A/B comparison JSON Schema."""
    if not active_factors:
        raise ValueError("active_factors cannot be empty")
    factor_keys = list(active_factors.keys())
    per_factor_props = {
        k: {"type": "string", "enum": ["A", "B", "tie"]}
        for k in factor_keys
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
        "  1. Write `summary` (1-2 blunt sentences), timestamped `moments`, and `primary_defects` (up to 4 keys) FIRST.",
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


def dsp_broken_triggers(dsp_cv: dict[str, Any] | None) -> list[str]:
    """Return deterministic local $0 DSP broken triggers (empty list if healthy).

    Respects explicit `mono_collapse` boolean so native 1-channel mono audio
    (upmixed to identical L/R by `inspect_slice`) is never misflagged as stereo collapse.
    """
    dsp = dsp_cv or {}
    audio_health = dsp.get("audio_health") if isinstance(dsp.get("audio_health"), dict) else dsp
    triggers: list[str] = []
    if isinstance(audio_health, dict):
        clipped = audio_health.get("clipped", 0)
        if isinstance(clipped, (int, float)) and clipped > 100:
            triggers.append("dsp_clipped")
        if "mono_collapse" in audio_health:
            if audio_health.get("mono_collapse") is True:
                triggers.append("dsp_mono_collapse")
        else:
            # Legacy rows without `mono_collapse`: only flag stereo (channels != 1)
            ch = audio_health.get("channels")
            sm_db = audio_health.get("side_mid_full_db")
            if ch != 1 and isinstance(sm_db, (int, float)) and sm_db < MONO_COLLAPSE_SIDE_MID_DB:
                triggers.append("dsp_mono_collapse")
    return triggers


def rollup_tier(
    factors: dict[str, str],
    dsp_cv: dict[str, Any] | None = None,
    factor_scores: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Deterministic, transparent roll-up from Granularity 2 factors -> 4-tier verdict."""
    eff_factors = dict(factors)
    if factor_scores:
        for k, s in factor_scores.items():
            if isinstance(s, (int, float)):
                eff_factors[k] = score_to_severity(float(s))

    def _rank(val: str | None) -> int:
        return SEVERITY_RANK.get(str(val), 0)

    broken_triggers = sorted(k for k in BROKEN_FACTORS if _rank(eff_factors.get(k)) >= 3)
    broken_triggers.extend(dsp_broken_triggers(dsp_cv))

    if not eff_factors and not broken_triggers:
        raise ValueError("Cannot roll up empty perceptual factors when no local DSP broken trigger exists.")

    bad_triggers = sorted(k for k in BAD_FACTORS if _rank(eff_factors.get(k)) >= 3)
    broken_majors = sorted(k for k in BROKEN_FACTORS if _rank(eff_factors.get(k)) == 2)
    core_majors = sorted(k for k in CORE_QUALITY_FACTORS if _rank(eff_factors.get(k)) == 2)
    all_majors = sorted(k for k, v in eff_factors.items() if _rank(v) == 2)
    all_minors = sorted(k for k, v in eff_factors.items() if _rank(v) == 1)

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

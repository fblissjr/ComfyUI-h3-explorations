"""Stage 0.5 deterministic prompt compiler, vocal-silence bridge detector, and append-only revision upsert."""
from __future__ import annotations

import json
import math
import re
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import wavfile

from . import db

# Three alternating safe shot-pair framing templates: every shot keeps face, vocal mic, and instrument together.
SHOT_TEMPLATES: tuple[tuple[str, str], ...] = (
    (
        "A steady chest-up medium shot inside <Subject 2> frames <Subject 1> matching {pic_refs} "
        "centered beside the stage vocal microphone with hands and instrument clearly visible in frame.",
        "The camera cuts smoothly to a closer medium close-up inside <Subject 2> keeping <Subject 1>'s "
        "face, vocal microphone, and playing posture together in frame.",
    ),
    (
        "A slightly angled three-quarter medium shot inside <Subject 2> captures <Subject 1> matching {pic_refs} "
        "at the stage microphone while playing smoothly with warm key light across the face and instrument.",
        "The camera cuts smoothly to a centered chest-up broadcast shot inside <Subject 2> keeping <Subject 1>'s "
        "face, microphone grille, and instrument body cleanly framed together.",
    ),
    (
        "A slightly wider concert medium shot inside <Subject 2> captures <Subject 1> matching {pic_refs} "
        "centered on stage at the vocal microphone with stage lighting and atmosphere framing the performance.",
        "The camera cuts smoothly to a steady chest-up medium close-up inside <Subject 2> keeping <Subject 1>'s "
        "face, vocal microphone, and strumming/playing motion together in frame.",
    ),
)

_BRIDGE_PROSE = {
    "intro": (
        "During the opening instrumental pause, <Subject 1> keeps lips comfortably closed while playing "
        "in steady tempo before leaning toward the microphone."
    ),
    "shot1_mid": (
        "During the mid-phrase instrumental pause, <Subject 1> keeps lips comfortably closed while holding "
        "steady rhythm before resuming the vocal line."
    ),
    "shot2_tail": (
        "As the vocal phrase resolves into the closing instrumental tail, <Subject 1> keeps lips comfortably "
        "closed and lets the acoustic sustain carry cleanly through the end of the clip."
    ),
}


def _read_wav_mono_f32(wav_path: Path) -> tuple[int, np.ndarray]:
    sr, data = wavfile.read(str(wav_path))
    if np.issubdtype(data.dtype, np.integer):
        info = np.iinfo(data.dtype)
        scale = float(max(abs(info.min), info.max))
        arr = data.astype(np.float32) / scale
    else:
        arr = data.astype(np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    return int(sr), arr


def detect_silence_bridges(
    voc_wav_path: Path,
    *,
    thresh_db: float = -40.0,
    min_dur_s: float = 1.0,
    frame_ms: float = 25.0,
) -> list[tuple[float, float]]:
    """Detect contiguous vocal silence spans `< thresh_db` lasting at least `min_dur_s` seconds."""
    sr, mono = _read_wav_mono_f32(Path(voc_wav_path))
    hop = max(1, int(round(sr * (float(frame_ms) / 1000.0))))
    n_frames = len(mono) // hop
    if n_frames <= 0:
        return []
    blocks = mono[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(blocks.astype(np.float64) ** 2, axis=1) + 1e-18)
    db_vals = 20.0 * np.log10(rms)
    silent = db_vals < float(thresh_db)

    spans: list[tuple[float, float]] = []
    start_idx: int | None = None
    for idx, is_sil in enumerate(silent):
        if is_sil and start_idx is None:
            start_idx = idx
        elif not is_sil and start_idx is not None:
            t0 = (start_idx * hop) / sr
            t1 = (idx * hop) / sr
            if t1 - t0 >= float(min_dur_s):
                spans.append((round(t0, 4), round(t1, 4)))
            start_idx = None
    if start_idx is not None:
        t0 = (start_idx * hop) / sr
        t1 = (n_frames * hop) / sr
        if t1 - t0 >= float(min_dur_s):
            spans.append((round(t0, 4), round(t1, 4)))
    return spans


def classify_bridge_slot(spans: list[tuple[float, float]], win_dur_s: float) -> str | None:
    """Classify the dominant vocal silence bridge as `'intro'`, `'shot1_mid'`, or `'shot2_tail'`."""
    if not spans:
        return None
    t0, t1 = max(spans, key=lambda s: s[1] - s[0])
    if t0 <= 0.75:
        return "intro"
    if t1 >= float(win_dur_s) - 0.75:
        return "shot2_tail"
    return "shot1_mid"


def split_phrase_pair(text: str) -> tuple[str, str]:
    """Split a window's lyric string cleanly into `(shot1, shot2)` on a phrase boundary near the midpoint."""
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean:
        return "", ""
    words = clean.split(" ")
    if len(words) <= 3:
        return clean, ""

    mid = len(clean) / 2.0
    # Prefer strong sentence/clause boundaries near the midpoint, avoiding tiny fragments (<20% of length).
    min_pos = max(1, int(len(clean) * 0.2))
    max_pos = min(len(clean) - 1, int(len(clean) * 0.8))

    for pat in (r"[.!?]\s+", r"[;,]\s+"):
        candidates = [m.end() for m in re.finditer(pat, clean) if min_pos <= m.end() <= max_pos]
        if candidates:
            cut = min(candidates, key=lambda pos: abs(pos - mid))
            return clean[:cut].strip(), clean[cut:].strip()

    # Fallback: split cleanly on whitespace closest to the midpoint.
    spaces = [m.start() for m in re.finditer(r"\s+", clean) if min_pos <= m.start() <= max_pos]
    if spaces:
        cut = min(spaces, key=lambda pos: abs(pos - mid))
        return clean[:cut].strip(), clean[cut:].strip()

    half = len(words) // 2
    return " ".join(words[:half]).strip(), " ".join(words[half:]).strip()


def _format_pic_refs(n_pics: int) -> str:
    if n_pics <= 1:
        return "<Picture 1>"
    if n_pics == 2:
        return "<Picture 1> and <Picture 2>"
    return ", ".join(f"<Picture {i}>" for i in range(1, n_pics)) + f", and <Picture {n_pics}>"


def compile_window_prompts(
    performer: dict[str, Any] | sqlite3.Row,
    window: dict[str, Any] | sqlite3.Row,
    lyric_entry: dict[str, Any] | None,
    *,
    n_pictures: int = 2,
    voc_wav_path: Path | None = None,
    thresh_db: float = -40.0,
    min_dur_s: float = 1.0,
) -> dict[str, Any]:
    """Compile canonical 6-section H3 prompts (`pass1`, `pass2`, `pass3`) for one window."""
    w_idx = int(window["window_idx"])
    win_dur_s = float(window["end_s"]) - float(window["start_s"])
    is_inst = bool(window["is_instrumental"])
    pic_refs = _format_pic_refs(max(1, int(n_pictures)))

    entry = lyric_entry or {}
    section = str(entry.get("section") or f"window_{w_idx:02d}").strip()
    delivery = str(entry.get("delivery_notes") or "").strip()
    raw_lyrics = str(entry.get("full_window_lyrics") or entry.get("new_lyrics") or "").strip()
    if is_inst:
        raw_lyrics = ""

    spans: list[tuple[float, float]] = []
    if not is_inst and voc_wav_path is not None and Path(voc_wav_path).is_file():
        spans = detect_silence_bridges(Path(voc_wav_path), thresh_db=thresh_db, min_dur_s=min_dur_s)
    bridge_slot = classify_bridge_slot(spans, win_dur_s)
    if bridge_slot is None and not is_inst and entry.get("has_acoustic_bridge"):
        bridge_slot = "shot2_tail"

    shot1_lyrics, shot2_lyrics = split_phrase_pair(raw_lyrics)
    tmpl1, tmpl2 = SHOT_TEMPLATES[w_idx % len(SHOT_TEMPLATES)]
    shot1_base = tmpl1.format(pic_refs=pic_refs)
    shot2_base = tmpl2.format(pic_refs=pic_refs)

    subject_def = str(performer["subject_def"]).strip()
    stage_def = str(performer["stage_def"]).strip()
    style_preamble = str(performer["style_preamble"]).strip()
    soundscape = str(performer["soundscape"]).strip()
    audio1_desc = str(performer["audio1_desc"]).strip()

    def _build_for_stage(stage: str) -> str:
        is_p2 = stage == "pass2"
        ret_lines = [
            "<Subject 1> (appears in [Shot 1], [Shot 2]): fully_preserved - face, hair, wardrobe, instrument, and stage microphone.",
            "<Subject 2> (appears in [Shot 1], [Shot 2]): fully_preserved - stage lighting, backdrop, and ambient room depth.",
        ]
        if is_p2:
            ret_lines.append(f"<Audio 1>: reference - {audio1_desc}")
            if not is_inst:
                ret_lines.append("<Audio 2>: reference - melodic contour and rhythmic phrasing guide.")

        desc_parts = [style_preamble]
        if delivery:
            desc_parts.append(delivery if delivery.endswith(".") else delivery + ".")

        if is_inst:
            s1_text = (
                f"[Shot 1] {shot1_base} Keeping lips comfortably closed throughout the instrumental passage, "
                "<Subject 1> focuses on steady rhythm, hand motion, and resonant accompaniment."
            )
            s2_text = (
                f"[Shot 2] {shot2_base} With lips remaining closed, <Subject 1> sustains the instrumental "
                "groove cleanly through the end of the clip."
            )
        else:
            if is_p2:
                voice_cue_1 = (
                    "delivers cleanly in the vocal timbre referenced from <Audio 1> "
                    "following the melody of <Audio 2>"
                )
                voice_cue_2 = "delivers cleanly in the vocal timbre referenced from <Audio 1>"
            else:
                voice_cue_1 = "sings cleanly into the vocal microphone"
                voice_cue_2 = "sings cleanly beside the microphone grille"

            s1_chunks = [f"[Shot 1] {shot1_base}"]
            if bridge_slot == "intro":
                s1_chunks.append(_BRIDGE_PROSE["intro"])
            if shot1_lyrics:
                s1_chunks.append(
                    f"Leaning naturally toward the vocal microphone while playing in tight rhythm, "
                    f"<Subject 1> (S1) {voice_cue_1}: "
                    f"<|lyrics_start|><d>[English] {shot1_lyrics}</d><|lyrics_end|>"
                )
            else:
                if is_p2:
                    s1_chunks.append(
                        "<Subject 1> holds steady phrasing matching <Audio 1> and the melodic contour of <Audio 2> "
                        "while keeping accompaniment locked in tempo."
                    )
                else:
                    s1_chunks.append(
                        "<Subject 1> keeps lips comfortably closed while holding steady accompaniment."
                    )
            if bridge_slot == "shot1_mid":
                s1_chunks.append(_BRIDGE_PROSE["shot1_mid"])
            s1_chunks.append("Natural jaw articulation, breath cadence, and expression track every syllable cleanly.")
            s1_text = " ".join(s1_chunks)

            s2_chunks = [f"[Shot 2] {shot2_base}"]
            if shot2_lyrics:
                s2_chunks.append(
                    f"Continuing smoothly in tempo, <Subject 1> (S1) {voice_cue_2}: "
                    f"<|lyrics_start|><d>[English] {shot2_lyrics}</d><|lyrics_end|>"
                )
            else:
                s2_chunks.append(
                    "Holding steady focus beside the microphone with lips closed, <Subject 1> carries the accompaniment smoothly."
                )
            if bridge_slot == "shot2_tail":
                s2_chunks.append(_BRIDGE_PROSE["shot2_tail"])
            else:
                s2_chunks.append("Natural breathing and clean acoustic sustain carry through the end of the clip.")
            s2_text = " ".join(s2_chunks)

        desc_parts.extend([s1_text, s2_text])
        return "\n".join([
            "subject_definitions:",
            f"<Subject 1> {subject_def}" if not subject_def.startswith("<Subject 1>") else subject_def,
            f"<Subject 2> {stage_def}" if not stage_def.startswith("<Subject 2>") else stage_def,
            "",
            "summary:",
            f"[reference generation] Live performance inside <Subject 2>: <Subject 1> performs {section} across two shots.",
            "",
            "retention_analysis:",
            *ret_lines,
            "",
            "detailed_description:",
            " ".join(desc_parts),
            "",
            "overall_soundscape:",
            soundscape,
            "",
            "non_diegetic_music:",
            "N/A",
        ])

    return {
        "window_idx": w_idx,
        "bridge_slot": bridge_slot,
        "silence_spans": spans,
        "pass1": _build_for_stage("pass1"),
        "pass2": _build_for_stage("pass2"),
        "pass3": _build_for_stage("pass3"),
    }


def upsert_prompts(
    con: sqlite3.Connection,
    project_id: int,
    window_prompts: list[dict[str, Any]],
    *,
    note: str = "",
    commit: bool = True,
) -> dict[str, int]:
    """Append new `prompt_rev` rows only when `sha256(body)` differs from standing."""
    inserted = 0
    unchanged = 0
    now = db.utc_now()
    for item in window_prompts:
        wi = int(item["window_idx"] if "window_idx" in item else item["index"])
        for stage in ("pass1", "pass2", "pass3"):
            if stage not in item or item[stage] is None:
                continue
            body = str(item[stage]).strip()
            sha = db.sha256_bytes(body.encode("utf-8"))
            cur = con.execute(
                "SELECT rev, sha256 FROM prompt_standing "
                "WHERE project_id = ? AND window_idx = ? AND stage = ?",
                (int(project_id), wi, stage),
            ).fetchone()
            if cur is not None and cur["sha256"] == sha:
                unchanged += 1
                continue
            next_rev = 1 if cur is None else int(cur["rev"]) + 1
            con.execute(
                "INSERT INTO prompt_rev (project_id, window_idx, stage, rev, body, sha256, note, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (int(project_id), wi, stage, next_rev, body, sha, note or None, now),
            )
            inserted += 1
    if commit:
        con.commit()
    return {"inserted": inserted, "unchanged": unchanged}


def load_lyrics_json(path: Path) -> dict[int, dict[str, Any]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    items = raw["windows"] if isinstance(raw, dict) and "windows" in raw else raw
    if not isinstance(items, list):
        raise db.Refused(f"lyrics JSON must be a list or dict with 'windows', got {type(raw).__name__}")
    out: dict[int, dict[str, Any]] = {}
    for pos, entry in enumerate(items):
        if not isinstance(entry, dict):
            continue
        idx = int(entry.get("index", entry.get("window_idx", pos)))
        out[idx] = entry
    return out


def compile_project_prompts(
    con: sqlite3.Connection,
    project_id: int,
    lyrics_json: Path,
    *,
    thresh_db: float = -40.0,
    min_dur_s: float = 1.0,
    note: str = "compiled",
) -> dict[str, Any]:
    proj = con.execute("SELECT * FROM project WHERE id = ?", (int(project_id),)).fetchone()
    if proj is None:
        raise db.Refused(f"project_id={project_id} not found")
    perf = con.execute("SELECT * FROM performer WHERE id = ?", (proj["performer_id"],)).fetchone()
    n_pics = int(
        con.execute(
            "SELECT COUNT(*) FROM performer_ref WHERE performer_id = ? AND role = 'picture'",
            (proj["performer_id"],),
        ).fetchone()[0]
    )
    windows = con.execute(
        "SELECT * FROM track_window WHERE track_id = ? ORDER BY window_idx",
        (proj["track_id"],),
    ).fetchall()
    if not windows:
        raise db.Refused(f"track_id={proj['track_id']} has no prepared windows")

    lyric_map = load_lyrics_json(lyrics_json)
    compiled: list[dict[str, Any]] = []
    bridges: list[dict[str, Any]] = []
    for w in windows:
        wi = int(w["window_idx"])
        voc_path = db.resolve_location(con, int(w["voc_location_id"]))
        res = compile_window_prompts(
            perf,
            w,
            lyric_map.get(wi),
            n_pictures=n_pics,
            voc_wav_path=voc_path if voc_path.is_file() else None,
            thresh_db=thresh_db,
            min_dur_s=min_dur_s,
        )
        compiled.append(res)
        if res["bridge_slot"] is not None:
            bridges.append({"window_idx": wi, "slot": res["bridge_slot"], "spans": res["silence_spans"]})

    counts = upsert_prompts(con, int(project_id), compiled, note=note)
    return {**counts, "n_windows": len(compiled), "bridges": bridges}


def import_prompts_json(
    con: sqlite3.Connection,
    project_id: int,
    prompts_json: Path,
    *,
    note: str = "imported",
    commit: bool = True,
) -> dict[str, int]:
    raw = json.loads(Path(prompts_json).read_text(encoding="utf-8"))
    items = raw["windows"] if isinstance(raw, dict) and "windows" in raw else raw
    if not isinstance(items, list):
        raise db.Refused(f"prompts JSON must be a list or dict with 'windows', got {type(raw).__name__}")
    normalized: list[dict[str, Any]] = []
    for pos, entry in enumerate(items):
        idx = int(entry.get("index", entry.get("window_idx", pos)))
        p1 = str(entry.get("pass1", "")).strip()
        p2 = str(entry.get("pass2", "")).strip()
        p3 = str(entry.get("pass3", p1)).strip()
        normalized.append({"window_idx": idx, "pass1": p1, "pass2": p2, "pass3": p3})
    return upsert_prompts(con, int(project_id), normalized, note=note, commit=commit)

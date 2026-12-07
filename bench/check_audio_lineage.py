#!/usr/bin/env python3
"""Offline CPU checks for `bench/audio_lineage.py` end-to-end audio lineage & health reports.

Verifies:
1. Full synthetic lineage (`raw -> MelBandRoformer 1->2 vocals+inst split -> cover-pack slices ->
   Pass 1/2 ComfyUI graphs -> FLAC output`), including explicit `[1x resample]` (`44.1k->32k`) vs
   `[2x resample]` (`48k->44.1k->32k`), `3/3` (`15.0 s`) Ref2VA budget accounting, `BigVGAN`
   near-ceiling saturation (`>= 0.99` hidden under `clipped=0`), and scrubbed `$H3_INPUT_DIR` /
   `$H3_OUTPUT_DIR` reporting.
2. Missing `audio_prep` cache fallback (`sha256` raw-source reconstruction + ad-hoc `-3 st` slice
   filename linkage + Pass-2 actual pitch-shift reconciliation over pack manifest `0.0 st`).
3. Raw source file mode discovering downstream `audio_prep` 1->2 separation and cover-pack slices.
4. `docs/core/h3_audio_rules.md` contract violations (`124f` off-dual-clock, stock `VAEDecodeAudio`,
   `> 3` clips & `> 15.0 s` Ref2VA budget, off-5-clock timestamps, `> 3 dB` sibling RMS spread).
5. CLI subprocess execution for text, `--json` (stdout & path), and `--markdown` (stdout & path).
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import wave

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
REPO = BENCH_DIR.parent
for _p in (str(REPO), str(BENCH_DIR), str(REPO / "workflows")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _lib import case, finish  # noqa: E402
import audio_lineage as al  # noqa: E402


@contextmanager
def _isolated_h3_env(in_dir: Path, out_dir: Path):
    keys = ("H3_INPUT_DIR", "H3_COMFY_INPUT", "H3_OUTPUT_DIR", "H3_COMFY_OUTPUT")
    saved = {k: os.environ.get(k) for k in keys}
    os.environ["H3_INPUT_DIR"] = str(in_dir)
    os.environ["H3_COMFY_INPUT"] = str(in_dir)
    os.environ["H3_OUTPUT_DIR"] = str(out_dir)
    os.environ["H3_COMFY_OUTPUT"] = str(out_dir)
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _write_wav_f32(path: Path, stereo: np.ndarray, sr: int = 32000) -> None:
    """Write an IEEE float32 (`pcm_f32le`) stereo WAV without needing scipy/torch."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(stereo, dtype="<f4")
    assert arr.ndim == 2 and arr.shape[0] == 2, arr.shape
    interleaved = arr.T.reshape(-1)
    data = interleaved.tobytes()
    n_ch = 2
    bits = 32
    byte_rate = sr * n_ch * (bits // 8)
    block_align = n_ch * (bits // 8)
    fmt_chunk = struct.pack("<4sIHHIIHH", b"fmt ", 16, 3, n_ch, sr, byte_rate, block_align, bits)
    fact_chunk = struct.pack("<4sII", b"fact", 4, arr.shape[1])
    data_chunk = struct.pack("<4sI", b"data", len(data)) + data
    riff_size = 4 + len(fmt_chunk) + len(fact_chunk) + len(data_chunk)
    header = struct.pack("<4sI4s", b"RIFF", riff_size, b"WAVE")
    path.write_bytes(header + fmt_chunk + fact_chunk + data_chunk)


def _write_wav_i16(path: Path, stereo: np.ndarray, sr: int = 44100) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(stereo, dtype=np.float32)
    pcm = np.clip(np.round(arr[:2].T * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _write_flac_24(path: Path, stereo: np.ndarray, sr: int = 32000) -> None:
    """Encode stereo float32 array to lossless 24-bit FLAC via ffmpeg."""
    tmp_wav = path.with_suffix(".tmp_src.wav")
    _write_wav_f32(tmp_wav, stereo, sr=sr)
    try:
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", str(tmp_wav), "-c:a", "flac", "-sample_fmt", "s32", str(path)],
            check=True,
            capture_output=True,
        )
    finally:
        tmp_wav.unlink(missing_ok=True)


def _synth_signal(
    dur_s: float,
    sr: int,
    *,
    rms_db: float = -17.5,
    seed: int = 11,
    saturate_count: int = 0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    env = 0.25 + 0.75 * np.power(np.maximum(0.0, np.sin(2.0 * math.pi * 2.0 * t)), 6)
    l = rng.standard_normal(n) * env
    r = 0.80 * l + 0.20 * rng.standard_normal(n) * env
    stereo = np.stack([l, r], axis=0)
    cur_rms = math.sqrt(float(np.mean(stereo ** 2)) + 1e-12)
    stereo = stereo * ((10.0 ** (rms_db / 20.0)) / cur_rms)
    pk = float(np.max(np.abs(stereo)))
    if pk > 0.88:
        stereo = stereo * (0.88 / pk)
    out = stereo.astype(np.float32)
    if saturate_count > 0:
        # Inject >= 0.998 near-ceiling samples (below 0.9999 clip threshold) to simulate BigVGAN wall
        step = max(1, n // (saturate_count + 2))
        for i in range(saturate_count):
            idx = min(n - 1, (i + 1) * step)
            out[0, idx] = 0.9985 if (i % 2 == 0) else -0.9985
    return out


def _make_ref2va_graph(
    audio_files: list[str],
    *,
    length: int = 192,
    decode_class: str = "MiniMaxH3DecodeAudio",
    decode_level: str = "clip_guard",
    steps: int = 16,
    router_gains: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
) -> dict:
    g: dict = {
        "1": {"class_type": "EmptyMiniMaxH3LatentAV", "inputs": {"width": 768, "height": 512, "length": length}},
        "2": {"class_type": "BasicScheduler", "inputs": {"steps": steps, "scheduler": "simple", "denoise": 1.0}},
        "3": {
            "class_type": "MiniMaxH3AudioRefRouter",
            "inputs": {
                "melody_source": "ref_audio_2",
                "split_block": 38,
                "melody_gain_early": router_gains[0],
                "melody_gain_late": router_gains[1],
                "timbre_gain_early": router_gains[2],
                "timbre_gain_late": router_gains[3],
                "melody_end_percent": 0.4,
                "end_percent": 0.4,
            },
        },
        "4": {
            "class_type": "MiniMaxH3Sol",
            "inputs": {"start_percent": 0.2, "end_percent": 1.0, "dense_blocks": 49, "rows.audio_rows": "exact"},
        },
        "5": {"class_type": decode_class, "inputs": {"level": decode_level} if decode_class == "MiniMaxH3DecodeAudio" else {}},
    }
    prev_ref = None
    nid = 10
    for af in audio_files:
        load_id = str(nid)
        app_id = str(nid + 1)
        g[load_id] = {"class_type": "LoadAudio", "inputs": {"audio": af}}
        app_in = {"audio": [load_id, 0]}
        if prev_ref is not None:
            app_in["references"] = [prev_ref, 0]
        g[app_id] = {"class_type": "MiniMaxH3AppendRefAudio", "inputs": app_in}
        prev_ref = app_id
        nid += 2
    g["90"] = {"class_type": "MiniMaxH3EncodeReferences", "inputs": {"references": [prev_ref, 0], "length": length}}
    return g


def _build_fixture(root: Path, *, include_prep_cache: bool = True) -> dict[str, Path]:
    in_dir = root / "input"
    out_dir = root / "output"
    prep_dir = out_dir / "audio_prep"
    pack_dir = in_dir / "synth_covers_192f"
    job_dir = out_dir / "Video" / "synth_cover_job"
    for d in (in_dir, out_dir, pack_dir, job_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Raw target (44.1 kHz, very quiet -31 dBFS) and raw source (48 kHz, hot -11 dBFS)
    raw_tgt = in_dir / "tgtsong.wav"
    raw_src = in_dir / "srcsong.wav"
    _write_wav_i16(raw_tgt, _synth_signal(10.0, 44100, rms_db=-31.0, seed=1), sr=44100)
    _write_wav_i16(raw_src, _synth_signal(12.0, 48000, rms_db=-11.0, seed=2), sr=48000)

    tgt_sha = al.sha256_file(raw_tgt)
    src_sha = al.sha256_file(raw_src)

    if include_prep_cache:
        for slug, raw_p, sha, src_sr, raw_rms, mix_g, voc_g in (
            ("tgtsong", raw_tgt, tgt_sha, 44100, -31.0, 13.5, 16.0),
            ("srcsong", raw_src, src_sha, 48000, -11.0, -6.5, -4.0),
        ):
            td = prep_dir / slug
            td.mkdir(parents=True, exist_ok=True)
            _write_wav_f32(td / "mix_32k_f32.wav", _synth_signal(4.0, 32000, rms_db=-17.5, seed=3), sr=32000)
            _write_wav_f32(td / "vocals_32k_f32.wav", _synth_signal(4.0, 32000, rms_db=-18.0, seed=4), sr=32000)
            _write_wav_f32(td / "inst_32k_f32.wav", _synth_signal(4.0, 32000, rms_db=-19.0, seed=5), sr=32000)
            ta = {
                "slug": slug,
                "ingest": {
                    "source_path": str(raw_p),
                    "sha256": sha,
                    "codec": "pcm_s16le",
                    "src_sample_rate": src_sr,
                    "src_channels": 2,
                    "duration_s": 10.0 if slug == "tgtsong" else 12.0,
                    "raw_rms_dbfs": raw_rms,
                    "raw_peak_dbfs": raw_rms + 14.0,
                    "samples_over_unity": 0,
                },
                "separation": {
                    "separator": "melband",
                    "arch": "melband",
                    "checkpoint": "MelBandRoformer_fp16.safetensors",
                    "residual_max_abs": 1.2e-8,
                },
                "conditioning": {
                    "target_rms_dbfs": -17.5,
                    "max_gain_db": 16.0,
                    "mix": {"active_rms_dbfs": raw_rms, "conditioned_active_rms_dbfs": -17.5, "conditioned_peak_dbfs": -2.0, "applied_gain_db": mix_g},
                    "vocals": {"active_rms_dbfs": raw_rms - 3.0, "conditioned_active_rms_dbfs": raw_rms - 3.0 + voc_g, "conditioned_peak_dbfs": -1.5, "applied_gain_db": voc_g, "peak_percentile": 99.99},
                    "inst": {"active_rms_dbfs": -19.0, "applied_gain_db": mix_g},
                },
                "musical": {"bpm": 120.0 if slug == "tgtsong" else 88.0, "consensus": {"key": "G major" if slug == "tgtsong" else "C# major"}},
            }
            (td / "track_analysis.json").write_text(json.dumps(ta, indent=2))

    # 3 cover-pack slices totaling 15.00 s (4.50 + 8.00 + 2.50)
    s1 = pack_dir / "ref1_tgtsong_vocals_1.0s_4.50s_32k.wav"
    s2 = pack_dir / "src_srcsong_vocals_2.0s_192f_0st_32k.wav"
    s3 = pack_dir / "src_srcsong_inst_4.0s_2.50s_32k.wav"
    _write_wav_f32(s1, _synth_signal(4.50, 32000, rms_db=-18.0, seed=10), sr=32000)
    _write_wav_f32(s2, _synth_signal(8.00, 32000, rms_db=-17.5, seed=11), sr=32000)
    _write_wav_f32(s3, _synth_signal(2.50, 32000, rms_db=-18.5, seed=12), sr=32000)

    manifest = {
        "job": "synth_covers_192f",
        "ref1_stem": "vocals",
        "applied_pitch_shift_st": 0.0,
        "source_track": {"slug": "srcsong", "sha256": src_sha, "bpm": 88.0, "key": {"key": "C# major"}},
        "target_track": {"slug": "tgtsong", "sha256": tgt_sha, "bpm": 120.0, "key": {"key": "G major"}},
        "key_alignment": {"source_key": "C# major", "target_key": "G major", "recommended_st": -6, "direct_tonic_st": -6},
        "window_chroma_alignment": {"recommended_st": 1, "src_window_top_notes": [["C#", 0.5], ["Ab", 0.4]]},
        "tempo_advisory": {"src_bpm": 88.0, "tgt_bpm": 120.0, "ratio_tgt_over_src": 1.364},
        "slices": {
            "ref1_vocals": {"name": s1.name, "role": "ref_audio_1", "stem": "vocals", "start_s": 1.0, "duration_s": 4.50, "pitch_shift_st": 0.0},
            "freeze_vocals": {"name": s2.name, "role": "freeze_audio", "stem": "vocals", "start_s": 2.0, "duration_s": 8.00, "pitch_shift_st": 0.0},
            "ref3_inst": {"name": s3.name, "role": "ref_audio_3", "stem": "inst", "start_s": 4.0, "duration_s": 2.50, "pitch_shift_st": 0.0},
        },
    }
    (pack_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    p1 = {
        "1": {"class_type": "EmptyMiniMaxH3LatentAV", "inputs": {"width": 768, "height": 512, "length": 192}},
        "2": {"class_type": "LoadAudio", "inputs": {"audio": f"synth_covers_192f/{s2.name}"}},
        "3": {"class_type": "MiniMaxH3FreezeAudio", "inputs": {"audio": ["2", 0], "start_seconds": 0.0}},
    }
    p2 = _make_ref2va_graph(
        [f"synth_covers_192f/{s1.name}", f"synth_covers_192f/{s2.name}", f"synth_covers_192f/{s3.name}"],
        length=192,
        steps=16,
    )
    (job_dir / "pass1_graph.json").write_text(json.dumps(p1, indent=2))
    (job_dir / "pass2_graph.json").write_text(json.dumps(p2, indent=2))
    (job_dir / "audio_chain_manifest.json").write_text(
        json.dumps({"mode": "2pass", "cover_pack": "$H3_INPUT_DIR/synth_covers_192f/manifest.json"}, indent=2)
    )
    # Output FLAC with 48 near-ceiling samples (>= 0.998) simulating BigVGAN wall
    _write_flac_24(job_dir / "pass2_cover_audio_00001.flac", _synth_signal(8.0, 32000, rms_db=-15.0, seed=20, saturate_count=48), sr=32000)

    return {"in_dir": in_dir, "out_dir": out_dir, "prep_dir": prep_dir, "pack_dir": pack_dir, "job_dir": job_dir, "raw_tgt": raw_tgt, "raw_src": raw_src}


def check_full_job_1to2_roformer_and_saturation() -> None:
    with tempfile.TemporaryDirectory() as td:
        fx = _build_fixture(Path(td), include_prep_cache=True)
        with _isolated_h3_env(fx["in_dir"], fx["out_dir"]):
            rep = al.build_lineage(fx["job_dir"], extra_cache=fx["prep_dir"])
            txt = al.format_text_report(rep)
            md = al.format_markdown_report(rep)
            payload = al.report_to_dict(rep)

        # 1. Explicit 1->2 stem_separation edges showing both vocals_32k and inst_32k from shared raw source
        sep_edges = [e for e in rep.edges if e.kind == "stem_separation"]
        assert len(sep_edges) == 2, f"expected 2 stem_separation edges, got {len(sep_edges)}"
        tgt_sep = next(e for e in sep_edges if e.edge_id == "sep:tgtsong")
        src_sep = next(e for e in sep_edges if e.edge_id == "sep:srcsong")
        assert tgt_sep.sources == ["raw:tgtsong"]
        assert tgt_sep.targets == ["prep:tgtsong:vocals_32k", "prep:tgtsong:inst_32k"]
        assert "[1x resample]" in tgt_sep.code, tgt_sep.code
        assert src_sep.sources == ["raw:srcsong"]
        assert src_sep.targets == ["prep:srcsong:vocals_32k", "prep:srcsong:inst_32k"]
        assert "48000->44100->32000 Hz [2x resample]" in src_sep.code, src_sep.code

        # 2. Ref2VA budget contract: 3/3 clips, 15.0s total, dual_clock_ok=True
        bgt = rep.context["ref2va_budget"]
        assert bgt["length_frames"] == 192 and bgt["dual_clock_ok"] is True
        assert bgt["clip_count"] == 3, bgt
        assert abs(bgt["total_ref_audio_s"] - 15.0) < 1e-3, bgt

        # 3. Pass-2 audio2 promoted to ref_audio_2 & delta baseline annotations present
        s2_node = rep.nodes["slice:src_srcsong_vocals_2.0s_192f_0st_32k.wav"]
        assert s2_node.role == "ref_audio_2", s2_node.role
        p2_edge = next(e for e in rep.edges if e.kind == "h3_pass2")
        assert p2_edge.delta_baseline == "vs <Audio 1>", p2_edge.delta_baseline
        assert "route_active=False" in p2_edge.params, p2_edge.params
        slice_edge = next(e for e in rep.edges if e.edge_id == "export:ref1_tgtsong_vocals_1.0s_4.50s_32k.wav")
        assert slice_edge.delta_baseline == "vs raw win", slice_edge.delta_baseline

        # 4. Expected root-cause flags triggered (incl. BigVGAN ceiling saturation with clipped=0)
        flag_codes = {f.code for f in rep.flags}
        for need in (
            "very_quiet_raw_source",
            "large_prep_gain_boost",
            "bigvgan_ceiling_saturation",
            "key_vs_chroma_shift_disagreement",
            "large_key_distance",
            "tempo_ratio_mismatch",
        ):
            assert need in flag_codes, f"missing flag {need}; got {sorted(flag_codes)}"
        flac_m = rep.nodes["out:pass2_flac"].metrics
        assert flac_m["clipped"] == 0 and flac_m["samples_ge_099"] >= 40, flac_m

        # 5. Zero raw temp root path leaks in text, markdown, or JSON
        raw_root = str(Path(td))
        for label, blob in (("text", txt), ("md", md), ("json", json.dumps(payload))):
            assert raw_root not in blob, f"unscrubbed path leaked in {label}"


def check_missing_prep_cache_and_adhoc_pitch_override() -> None:
    with tempfile.TemporaryDirectory() as td:
        fx = _build_fixture(Path(td), include_prep_cache=False)
        # Add an ad-hoc -3 st vocal slice NOT in manifest["slices"] and wire it into pass2_graph.json
        adhoc = fx["pack_dir"] / "src_srcsong_vocals_2.0s_192f_m3st_32k.wav"
        _write_wav_f32(adhoc, _synth_signal(8.00, 32000, rms_db=-17.0, seed=33), sr=32000)
        p2 = _make_ref2va_graph(
            [
                "synth_covers_192f/ref1_tgtsong_vocals_1.0s_4.50s_32k.wav",
                f"synth_covers_192f/{adhoc.name}",
                "synth_covers_192f/src_srcsong_inst_4.0s_2.50s_32k.wav",
            ],
            length=192,
            steps=16,
        )
        (fx["job_dir"] / "pass2_graph.json").write_text(json.dumps(p2, indent=2))

        with _isolated_h3_env(fx["in_dir"], fx["out_dir"]):
            rep = al.build_lineage(fx["job_dir"])
            txt = al.format_text_report(rep)

        flag_codes = {f.code for f in rep.flags}
        assert "prep_cache_missing" in flag_codes, flag_codes
        # Ad-hoc -3 st slice must be inferred, linked to 48k->44.1k->32k [2x sinc] + rubberband, and reconcile shift
        adhoc_edge = next(e for e in rep.edges if e.edge_id == f"export:{adhoc.name}")
        assert "rubberband" in adhoc_edge.code and "pitch=-3.0st" in adhoc_edge.params, (adhoc_edge.code, adhoc_edge.params)
        assert "48000->44100->32000 Hz [2x sinc]" in adhoc_edge.code, adhoc_edge.code
        assert rep.context["cover_pack"]["actual_applied_pitch_shift_st"] == -3.0
        assert "applied=-3.0 st (pack manifest=0.0 st)" in txt, txt
        assert rep.context["ref2va_budget"]["clip_count"] == 3


def check_raw_media_downstream_discovery() -> None:
    with tempfile.TemporaryDirectory() as td:
        fx = _build_fixture(Path(td), include_prep_cache=True)
        with _isolated_h3_env(fx["in_dir"], fx["out_dir"]):
            rep = al.build_lineage(fx["raw_tgt"], extra_cache=fx["prep_dir"])
        assert rep.mode == "raw_media_file"
        sep = next((e for e in rep.edges if e.edge_id == "sep:tgtsong"), None)
        assert sep is not None and len(sep.targets) == 2
        assert "downstream_cover_packs" in rep.context and len(rep.context["downstream_cover_packs"]) == 1
        assert "slice:ref1_tgtsong_vocals_1.0s_4.50s_32k.wav" in rep.nodes


def check_h3_audio_rules_contract_violations() -> None:
    with tempfile.TemporaryDirectory() as td:
        fx = _build_fixture(Path(td), include_prep_cache=True)
        # Create 4 slices totaling 18.25s with wide RMS spread (> 5 dB) and off-5-clock manifest timestamps
        s4 = fx["pack_dir"] / "src_srcsong_mix_0.13s_3.25s_32k.wav"
        _write_wav_f32(s4, _synth_signal(3.25, 32000, rms_db=-12.0, seed=40), sr=32000)
        # Overwrite s3 to be quiet (-24.5 dBFS) vs s1/s2 (~-18 dBFS) for > 6 dB sibling spread
        _write_wav_f32(fx["pack_dir"] / "src_srcsong_inst_4.0s_2.50s_32k.wav", _synth_signal(2.50, 32000, rms_db=-24.5, seed=41), sr=32000)

        mpath = fx["pack_dir"] / "manifest.json"
        m = json.loads(mpath.read_text())
        m["slices"]["bad_off_grid"] = {
            "name": s4.name,
            "role": "ref_audio_1",
            "stem": "mix",
            "start_s": 0.13,
            "duration_s": 2.13,
            "pitch_shift_st": 0.0,
        }
        mpath.write_text(json.dumps(m, indent=2))

        bad_p2 = _make_ref2va_graph(
            [
                "synth_covers_192f/ref1_tgtsong_vocals_1.0s_4.50s_32k.wav",
                "synth_covers_192f/src_srcsong_vocals_2.0s_192f_0st_32k.wav",
                "synth_covers_192f/src_srcsong_inst_4.0s_2.50s_32k.wav",
                f"synth_covers_192f/{s4.name}",
            ],
            length=124,  # 17n+5 off-dual-clock!
            decode_class="VAEDecodeAudio",
        )
        (fx["job_dir"] / "pass2_graph.json").write_text(json.dumps(bad_p2, indent=2))

        with _isolated_h3_env(fx["in_dir"], fx["out_dir"]):
            rep = al.build_lineage(fx["job_dir"], extra_cache=fx["prep_dir"])

        fails = {f.code for f in rep.flags if f.level == "FAIL"}
        warns = {f.code for f in rep.flags if f.level == "WARN"}
        for need_fail in (
            "off_dual_clock_length",
            "stock_vaedecodeaudio_crush",
            "ref2va_too_many_audio_clips",
            "ref2va_budget_exceeded",
        ):
            assert need_fail in fails, f"missing FAIL {need_fail}; fails={sorted(fails)}"
        for need_warn in ("off_five_clock_start", "off_five_clock_duration", "sibling_rms_mismatch", "ref_audio_exceeds_target_dur"):
            assert need_warn in warns, f"missing WARN {need_warn}; warns={sorted(warns)}"


def check_cli_stdout_and_file_modes() -> None:
    with tempfile.TemporaryDirectory() as td:
        fx = _build_fixture(Path(td), include_prep_cache=True)
        env = dict(os.environ)
        env["H3_INPUT_DIR"] = str(fx["in_dir"])
        env["H3_COMFY_INPUT"] = str(fx["in_dir"])
        env["H3_OUTPUT_DIR"] = str(fx["out_dir"])
        env["H3_COMFY_OUTPUT"] = str(fx["out_dir"])

        script = str(BENCH_DIR / "audio_lineage.py")
        # 1. --json to stdout
        p_json = subprocess.run(
            [sys.executable, script, str(fx["job_dir"]), "--prep-cache", str(fx["prep_dir"]), "--json"],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        parsed = json.loads(p_json.stdout)
        assert parsed["mode"] == "job_dir" and parsed["summary"]["nodes"] >= 10
        assert td not in p_json.stdout

        # 2. --markdown to stdout
        p_md = subprocess.run(
            [sys.executable, script, str(fx["job_dir"]), "--prep-cache", str(fx["prep_dir"]), "--markdown"],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert p_md.stdout.startswith("# H3 Audio Lineage Report")
        assert "## 2. Transformation Lineage" in p_md.stdout
        assert td not in p_md.stdout

        # 3. File output flags + default text report
        j_out = Path(td) / "out.json"
        m_out = Path(td) / "out.md"
        p_both = subprocess.run(
            [sys.executable, script, str(fx["job_dir"]), "--prep-cache", str(fx["prep_dir"]), "--json", str(j_out), "--markdown", str(m_out)],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert "H3 AUDIO LINEAGE REPORT" in p_both.stdout
        assert j_out.is_file() and m_out.is_file()
        assert json.loads(j_out.read_text())["summary"]["edges"] >= 6


def check_single_pass_decode_and_lazy_hash() -> None:
    import lineage.probe as lp
    import preflight_audio as pa

    with tempfile.TemporaryDirectory() as td:
        wav32 = Path(td) / "clean_32k.wav"
        _write_wav_f32(wav32, _synth_signal(2.0, 32000, rms_db=-17.5, seed=77, saturate_count=12), sr=32000)
        lp._STREAM_CACHE.clear()
        lp._SHA_CACHE.clear()

        decode_calls = 0
        sha_calls = 0
        orig_decode = pa._decode_f32
        orig_sha = lp.sha256_file

        def counted_decode(*args, **kwargs):
            nonlocal decode_calls
            decode_calls += 1
            return orig_decode(*args, **kwargs)

        def counted_sha(*args, **kwargs):
            nonlocal sha_calls
            sha_calls += 1
            return orig_sha(*args, **kwargs)

        pa._decode_f32 = counted_decode
        lp.sha256_file = counted_sha
        try:
            st = lp.probe_stream_details(wav32)
            assert sha_calls == 0, f"probe_stream_details eagerly hashed file ({sha_calls} calls)"
            m = lp.measure_audio_metrics(wav32, role="ref_audio_1", stream=st)
            assert decode_calls == 1, f"expected exactly 1 decode on 32k stereo WAV, got {decode_calls}"
            assert m["samples_ge_099"] >= 12 and m["clipped"] == 0, m
        finally:
            pa._decode_f32 = orig_decode
            lp.sha256_file = orig_sha


def check_raw_trim_edge_and_noop_cover_trim_guard() -> None:
    with tempfile.TemporaryDirectory() as td:
        fx = _build_fixture(Path(td), include_prep_cache=True)
        # Case A: Raw un-sliced file -> LoadAudio -> TrimAudioDuration(2.0, 4.5) -> AppendRefAudio (volume_db=0)
        raw_job = fx["out_dir"] / "Video" / "raw_trim_job"
        raw_job.mkdir(parents=True, exist_ok=True)
        raw_p2 = {
            "1": {"class_type": "EmptyMiniMaxH3LatentAV", "inputs": {"width": 768, "height": 512, "length": 192}},
            "10": {"class_type": "LoadAudio", "inputs": {"audio": "tgtsong.wav"}},
            "11": {"class_type": "TrimAudioDuration", "inputs": {"audio": ["10", 0], "start_index": 2.0, "duration": 4.5}},
            "12": {"class_type": "MiniMaxH3AppendRefAudio", "inputs": {"audio": ["11", 0]}},
            "90": {"class_type": "MiniMaxH3EncodeReferences", "inputs": {"references": ["12", 0], "length": 192}},
        }
        (raw_job / "pass2_graph.json").write_text(json.dumps(raw_p2, indent=2))

        # Case B: Cover-pack slice with no-op TrimAudioDuration(0.0, 4.50) must NOT create a duplicate graph_input node
        noop_job = fx["out_dir"] / "Video" / "noop_trim_job"
        noop_job.mkdir(parents=True, exist_ok=True)
        noop_p2 = {
            "1": {"class_type": "EmptyMiniMaxH3LatentAV", "inputs": {"width": 768, "height": 512, "length": 192}},
            "10": {"class_type": "LoadAudio", "inputs": {"audio": "synth_covers_192f/ref1_tgtsong_vocals_1.0s_4.50s_32k.wav"}},
            "11": {"class_type": "TrimAudioDuration", "inputs": {"audio": ["10", 0], "start_index": 0.0, "duration": 4.5}},
            "12": {"class_type": "MiniMaxH3AppendRefAudio", "inputs": {"audio": ["11", 0]}},
            "90": {"class_type": "MiniMaxH3EncodeReferences", "inputs": {"references": ["12", 0], "length": 192}},
        }
        (noop_job / "pass2_graph.json").write_text(json.dumps(noop_p2, indent=2))
        (noop_job / "audio_chain_manifest.json").write_text(
            json.dumps({"mode": "2pass", "cover_pack": "$H3_INPUT_DIR/synth_covers_192f/manifest.json"}, indent=2)
        )

        with _isolated_h3_env(fx["in_dir"], fx["out_dir"]):
            rep_raw = al.build_lineage(raw_job)
            rep_noop = al.build_lineage(noop_job, extra_cache=fx["prep_dir"])

        # Case A assertions: file-level raw node + graph_input trimmed window + explicit TrimAudioDuration edge
        raw_n = rep_raw.nodes["raw:tgtsong"]
        assert raw_n.window_start_s is None and raw_n.metrics == {}, (raw_n.window_start_s, raw_n.metrics)
        g_n = rep_raw.nodes["graph:pass2:ref_audio_1"]
        assert g_n.window_start_s == 2.0 and g_n.window_dur_s == 4.5 and g_n.metrics.get("rms_dbfs") is not None
        trim_edge = next(e for e in rep_raw.edges if e.edge_id == "load:pass2:ref_audio_1")
        assert "TrimAudioDuration(2.000s, dur=4.5s)" in trim_edge.params, trim_edge.params
        assert rep_raw.context["ref2va_budget"]["total_ref_audio_s"] == 4.5

        # Case B assertions: no duplicate graph_input node for no-op cover-pack TrimAudioDuration(0.0, 4.5)
        assert "graph:pass2:ref_audio_1" not in rep_noop.nodes, list(rep_noop.nodes.keys())
        assert rep_noop.context["ref2va_budget"]["total_ref_audio_s"] == 4.5


def main() -> int:
    case("full_job_1to2_roformer_and_saturation", check_full_job_1to2_roformer_and_saturation)
    case("missing_prep_cache_and_adhoc_pitch_override", check_missing_prep_cache_and_adhoc_pitch_override)
    case("raw_media_downstream_discovery", check_raw_media_downstream_discovery)
    case("h3_audio_rules_contract_violations", check_h3_audio_rules_contract_violations)
    case("single_pass_decode_and_lazy_hash", check_single_pass_decode_and_lazy_hash)
    case("raw_trim_edge_and_noop_cover_trim_guard", check_raw_trim_edge_and_noop_cover_trim_guard)
    case("cli_stdout_and_file_modes", check_cli_stdout_and_file_modes)
    return finish()


if __name__ == "__main__":
    raise SystemExit(main())

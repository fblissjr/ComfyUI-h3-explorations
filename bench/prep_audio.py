#!/usr/bin/env python3
"""Pure-H3 audio preparation CLI (`$H3_INPUT_DIR` -> `32 kHz` `pcm_f32le` H3 slices).

Ingests raw `.mp4`/`.webm`/`.wav`/`.flac`/`.mp3` files in lossless `float32`, separates
full tracks once at `44.1 kHz` via vendored `MelBandRoformer` (exact linear complement
`inst = mix - vocals`), applies ITU-R BS.1770 relative active loudness gating with a single
track-wide scalar gain, measures STFT chroma key/tonic + BPM, detects `10 ms` vocal breath
valleys (`>= 250 ms`), ranks `<Audio 1>` natural-mix and `39 + 51m` cover windows, resamples
once to `32,000 Hz`, and emits `bench/preflight_audio.py`-verified slices + `manifest.json`.

Usage:
  <comfy venv python> bench/prep_audio.py analyze imissedyou.mp4 --compare humanbehavior.mp4
  <comfy venv python> bench/prep_audio.py cover-pack --source imissedyou.mp4 --target humanbehavior.mp4 --job bjork_covers_stay --length 192
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
REPO = BENCH_DIR.parent
for _p in (str(REPO), str(BENCH_DIR), str(REPO / "workflows")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _lib import audio_prep as ap  # noqa: E402
import h3_audio_rules as ar  # noqa: E402
import h3_rules  # noqa: E402


def _format_d_lyrics(text: str, lang: str = "English") -> str:
    s = " ".join(text.strip().split())
    if not s:
        return ""
    s = s.rstrip(",;:")
    if s[-1] not in ".!?":
        s += "."
    return f"<d>[{lang}] {s}</d>"


def _print_track_summary(rep: dict[str, Any]) -> None:
    ing = rep["ingest"]
    sep = rep["separation"]
    cond = rep["conditioning"]
    mus = rep["musical"]
    print(f"=== Track: {rep['slug']} ({ing['source_name']}) ===")
    print(
        f"  Raw audio  : {ing['codec']} {ing['src_sample_rate']} Hz {ing['src_channels']}ch | "
        f"dur={ing['duration_s']:.3f}s | RMS={ing['raw_rms_dbfs']} dBFS | Peak={ing['raw_peak_dbfs']} dBFS "
        f"(>1.0: {ing['samples_over_unity']}) | A/V offset={ing['av_offset_s']}"
    )
    print(
        f"  Separation : {sep['separator']} ({sep['device']}) | residual_max_abs={sep['residual_max_abs']:.2e} | "
        f"cached={rep['reused_cache']}"
    )
    cm = cond["mix"]
    print(
        f"  Mix gain   : active_RMS={cm['active_rms_dbfs']} dBFS -> {cm['conditioned_active_rms_dbfs']} dBFS "
        f"(gain={cm['applied_gain_db']:+.2f} dB, peak={cm['conditioned_peak_dbfs']} dBFS)"
    )
    if cond.get("vocals"):
        cv = cond["vocals"]
        print(
            f"  Vocal gain : active_RMS={cv['active_rms_dbfs']} dBFS -> {cv['conditioned_active_rms_dbfs']} dBFS "
            f"(gain={cv['applied_gain_db']:+.2f} dB, peak={cv['conditioned_peak_dbfs']} dBFS)"
        )
    c_top = ", ".join(f"{k['key']} ({k['corr']:.3f})" for k in mus["consensus_top3"])
    i_top = ", ".join(f"{k['key']} ({k['corr']:.3f})" for k in mus["inst_top3"][:2])
    v_top = ", ".join(f"{k['key']} ({k['corr']:.3f})" for k in mus["vocals_top3"][:2])
    bpms = ", ".join(f"{b['bpm']} ({b['strength']:.2f})" for b in mus["bpm_candidates"][:3])
    print(f"  Key (STFT) : consensus=[{c_top}] | inst=[{i_top}] | vocals=[{v_top}]")
    print(f"  BPM (flux) : {mus['bpm']} | candidates=[{bpms}]")

    ref1 = rep.get("candidate_ref1_windows") or {}
    for dur_k in ("4.50s", "4.75s", "8.00s", "10.00s"):
        rows = ref1.get(dur_k) or []
        if rows:
            top_s = " | ".join(
                f"{r['start_s']:.2f}s (sc={r['score']:.3f}, v={r['voiced_ratio']:.2f}, i={r['inst_continuity']:.2f}, vRMS={r['vocal_rms_dbfs']:.1f})"
                for r in rows[:3]
            )
            print(f"  Top <A1> {dur_k:6}: {top_s}")

    srcw = rep.get("candidate_source_windows") or {}
    for lk in ("192f", "243f"):
        rows = srcw.get(lk) or []
        if rows:
            top_s = " | ".join(
                f"{r['start_s']:.2f}s (sc={r['score']:.3f}, pre={r['preroll_s']:.2f}s, tail={r['tail_rest_s']:.2f}s, v={r['voiced_ratio']:.2f})"
                for r in rows[:4]
            )
            print(f"  Top Src  {lk:6}: {top_s}")


def cmd_analyze(args: argparse.Namespace) -> int:
    cache_root = Path(args.cache_dir) if args.cache_dir else None
    ckpt = Path(args.roformer_ckpt) if args.roformer_ckpt else None
    rep1 = ap.prepare_track(
        args.source,
        cache_root=cache_root,
        slug=args.slug,
        separator=args.separator,
        device=args.device,
        roformer_ckpt=ckpt,
        target_rms_dbfs=args.target_rms_dbfs,
        max_gain_db=args.max_gain_db,
        force=args.force,
    )
    _print_track_summary(rep1)
    out_payload: dict[str, Any] = {"track": ap.scrub_obj(rep1)}

    if args.compare:
        rep2 = ap.prepare_track(
            args.compare,
            cache_root=cache_root,
            separator=args.separator,
            device=args.device,
            roformer_ckpt=ckpt,
            target_rms_dbfs=args.target_rms_dbfs,
            max_gain_db=args.max_gain_db,
            force=args.force,
        )
        print()
        _print_track_summary(rep2)
        a_to_b = ap.recommended_semitone_shifts(rep1["musical"]["consensus"], rep2["musical"]["consensus"])
        b_to_a = ap.recommended_semitone_shifts(rep2["musical"]["consensus"], rep1["musical"]["consensus"])
        print()
        print(f"=== Key Alignment ({rep1['slug']} <-> {rep2['slug']}) ===")
        print(
            f"  {rep1['slug']} -> {rep2['slug']}: direct={a_to_b['direct_tonic_st']:+d} st | "
            f"relative={a_to_b['relative_scale_st']:+d} st | recommended={a_to_b['recommended_st']:+d} st ({a_to_b['reason']})"
        )
        print(
            f"  {rep2['slug']} -> {rep1['slug']}: direct={b_to_a['direct_tonic_st']:+d} st | "
            f"relative={b_to_a['relative_scale_st']:+d} st | recommended={b_to_a['recommended_st']:+d} st ({b_to_a['reason']})"
        )
        out_payload["compare"] = ap.scrub_obj(rep2)
        out_payload["key_shifts"] = {"source_to_target": a_to_b, "target_to_source": b_to_a}

    if args.json_out:
        jp = Path(args.json_out)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(out_payload, indent=2) + "\n")
    return 0


def cmd_slice(args: argparse.Namespace) -> int:
    cache_root = Path(args.cache_dir) if args.cache_dir else None
    ckpt = Path(args.roformer_ckpt) if args.roformer_ckpt else None
    rep = ap.prepare_track(
        args.source,
        cache_root=cache_root,
        separator=args.separator,
        device=args.device,
        roformer_ckpt=ckpt,
        target_rms_dbfs=args.target_rms_dbfs,
        max_gain_db=args.max_gain_db,
        force=args.force,
    )
    res = ap.export_h3_slice(
        rep,
        stem=args.stem,
        start_s=args.start,
        duration_s=args.duration,
        out_wav=Path(args.out),
        role=args.role,
        length=args.length,
        other_ref_durs=list(args.other_ref_dur or []),
        pitch_shift_st=args.pitch_shift_st,
        preserve_formant=not args.shift_formant,
        melody_high_shelf_hz=args.melody_high_shelf_hz,
        melody_high_shelf_db=args.melody_high_shelf_db,
    )
    pf = res["preflight"]
    print(
        f"Wrote {res['name']}: {res['samples_32k']} samps ({res['audio_tokens_40hz']} tok @ 40Hz) | "
        f"RMS={pf['rms_dbfs']} dBFS | Peak={pf['peak_dbfs']} dBFS | Crest={pf['crest_db']} dB | "
        f"3-8k={pf['air_3k_8k_db']} dB | verdict={pf['verdict']}"
    )
    for item in pf["fails"] + pf["warns"]:
        print(f"  [{item['level']}] {item['code']}: {item['message']}")
    return 1 if (args.strict and pf["verdict"] != "PASS") else 0


def cmd_cover_pack(args: argparse.Namespace) -> int:
    length = int(args.length)
    if not h3_rules.on_both_clocks(length):
        raise SystemExit(f"--length {length} must sit on H3's 39 + 51m dual-clock grid: {ar.DUAL_CLOCK_FRAMES}")
    win_dur = float(length) / float(ar.VIDEO_FPS)
    ref1_short_dur = float(args.ref1_dur)
    if ref1_short_dur + win_dur > ar.REF2VA_MAX_AUDIO_SECONDS + 1e-9:
        raise SystemExit(
            f"ref1_dur ({ref1_short_dur:.3f}s) + window ({win_dur:.3f}s) exceeds "
            f"Ref2VA {ar.REF2VA_MAX_AUDIO_SECONDS:.1f}s budget"
        )

    cache_root = Path(args.cache_dir) if args.cache_dir else None
    ckpt = Path(args.roformer_ckpt) if args.roformer_ckpt else None
    src_rep = ap.prepare_track(
        args.source,
        cache_root=cache_root,
        separator=args.separator,
        device=args.device,
        roformer_ckpt=ckpt,
        target_rms_dbfs=args.target_rms_dbfs,
        max_gain_db=args.max_gain_db,
        force=args.force,
    )
    tgt_rep = ap.prepare_track(
        args.target,
        cache_root=cache_root,
        separator=args.separator,
        device=args.device,
        roformer_ckpt=ckpt,
        target_rms_dbfs=args.target_rms_dbfs,
        max_gain_db=args.max_gain_db,
        force=args.force,
    )

    # Pick explicit or top-ranked start timestamps (always 0.250 s aligned).
    if args.source_start is not None:
        src_start = float(args.source_start)
    else:
        cands = (src_rep.get("candidate_source_windows") or {}).get(f"{length}f") or []
        if not cands:
            raise SystemExit(f"No {length}f candidate source windows found in {src_rep['slug']}")
        src_start = float(cands[0]["start_s"])

    if args.ref1_start is not None:
        ref1_short_start = float(args.ref1_start)
    else:
        cands_r1 = (tgt_rep.get("candidate_ref1_windows") or {}).get(f"{ref1_short_dur:.2f}s") or []
        ref1_short_start = float(cands_r1[0]["start_s"]) if cands_r1 else 0.0

    ref1_long_dur = float(args.ref1_long_dur)
    if args.ref1_long_start is not None:
        ref1_long_start = float(args.ref1_long_start)
    else:
        cands_r1l = (tgt_rep.get("candidate_ref1_windows") or {}).get(f"{ref1_long_dur:.2f}s") or []
        ref1_long_start = float(cands_r1l[0]["start_s"]) if cands_r1l else ref1_short_start

    # Compute BOTH full-song K-S key shift AND exact window-to-window chroma overlap shift!
    key_shift = ap.recommended_semitone_shifts(src_rep["musical"]["consensus"], tgt_rep["musical"]["consensus"])
    src_cache = Path(src_rep["cache_dir"])
    tgt_cache = Path(tgt_rep["cache_dir"])
    src_44k_path = (src_cache / "vocals_44k_f32.wav") if (src_cache / "vocals_44k_f32.wav").is_file() else (src_cache / "mix_44k_f32.wav")
    tgt_44k_path = tgt_cache / "mix_44k_f32.wav"
    s44, sr_s = ap.read_wav_f32(src_44k_path)
    t44, sr_t = ap.read_wav_f32(tgt_44k_path)
    src_seg_44k = s44[:, int(round(src_start * sr_s)) : int(round((src_start + win_dur) * sr_s))]
    tgt_seg_44k = t44[:, int(round(ref1_short_start * sr_t)) : int(round((ref1_short_start + ref1_short_dur) * sr_t))]
    window_shift = ap.estimate_window_chroma_shift(src_seg_44k, tgt_seg_44k, sr=sr_s)

    if args.pitch_shift_st == "auto":
        shift_st = float(window_shift["recommended_st"])
    else:
        shift_st = float(args.pitch_shift_st)

    job_slug = ap.slugify(args.job)
    out_dir = Path(args.out_dir) if args.out_dir else (ap.default_input_dir() / job_slug)
    out_dir.mkdir(parents=True, exist_ok=True)

    lyrics_raw = args.lyrics or ""
    if args.lyrics_file:
        lyrics_raw = Path(args.lyrics_file).read_text().strip()
    lyrics_d = _format_d_lyrics(lyrics_raw, lang=args.language) if lyrics_raw else ""

    emitted: dict[str, Any] = {}
    # 1. Target <Audio 1> natural mix — short (2-pass AudioRefRouter, fits <= 15.0 s with <Audio 2>)
    emitted["ref1_short_mix"] = ap.export_h3_slice(
        tgt_rep,
        stem="mix",
        start_s=ref1_short_start,
        duration_s=ref1_short_dur,
        out_wav=out_dir / f"ref1_{tgt_rep['slug']}_mix_{ref1_short_start:g}s_{ref1_short_dur:.2f}s_32k.wav",
        role="ref_audio_1",
        length=length,
        other_ref_durs=[win_dur],
    )
    # 2. Target <Audio 1> natural mix — long (1-pass dual_channel_cover, sole ref clip)
    if ref1_long_dur > 0 and ref1_long_dur <= ar.REF2VA_MAX_AUDIO_SECONDS:
        emitted["ref1_long_mix"] = ap.export_h3_slice(
            tgt_rep,
            stem="mix",
            start_s=ref1_long_start,
            duration_s=ref1_long_dur,
            out_wav=out_dir / f"ref1_{tgt_rep['slug']}_mix_{ref1_long_start:g}s_{ref1_long_dur:.2f}s_32k.wav",
            role="ref_audio_1",
            length=length,
        )
    # 3. Source full-bandwidth isolated vocals (0.0 st) -> Pass-1 FreezeAudio kinematic lip visemes + unshifted guide
    if src_rep["masters"].get("vocals_32k"):
        emitted["src_vocals_0st"] = ap.export_h3_slice(
            src_rep,
            stem="vocals",
            start_s=src_start,
            duration_s=win_dur,
            out_wav=out_dir / f"src_{src_rep['slug']}_vocals_{src_start:g}s_{length}f_0st_32k.wav",
            role="freeze_audio",
            length=length,
        )
    # 4. Source full mix (0.0 st) -> reference / mix Pass-1 option
    emitted["src_mix_0st"] = ap.export_h3_slice(
        src_rep,
        stem="mix",
        start_s=src_start,
        duration_s=win_dur,
        out_wav=out_dir / f"src_{src_rep['slug']}_mix_{src_start:g}s_{length}f_0st_32k.wav",
        role="ref_audio_2",
        length=length,
        other_ref_durs=[ref1_short_dur],
    )
    # 5. Optional key-matched discarded melody guide (pitch-shifted at 44.1 kHz before single 32 kHz resample)
    if src_rep["masters"].get("vocals_44k") and abs(shift_st) > 1e-6:
        st_tag = f"{int(round(shift_st)):+d}st".replace("+", "p").replace("-", "m")
        emitted["src_vocals_key_matched"] = ap.export_h3_slice(
            src_rep,
            stem="vocals",
            start_s=src_start,
            duration_s=win_dur,
            out_wav=out_dir / f"src_{src_rep['slug']}_vocals_{src_start:g}s_{length}f_{st_tag}_32k.wav",
            role="ref_audio_2",
            length=length,
            other_ref_durs=[ref1_short_dur],
            pitch_shift_st=shift_st,
            preserve_formant=not args.shift_formant,
        )
    # 6. Opt-in source-formant high-shelf melody guide (for 1-variable ablation only; default OFF)
    if src_rep["masters"].get("vocals_44k") and args.melody_high_shelf_hz > 0.0:
        hz_tag = int(round(args.melody_high_shelf_hz))
        st_tag = f"{int(round(shift_st)):+d}st".replace("+", "p").replace("-", "m") if abs(shift_st) > 1e-6 else "0st"
        emitted["src_vocals_melody_shelf"] = ap.export_h3_slice(
            src_rep,
            stem="vocals",
            start_s=src_start,
            duration_s=win_dur,
            out_wav=out_dir / f"src_{src_rep['slug']}_vocals_{src_start:g}s_{length}f_{st_tag}_shelf{hz_tag}hz_32k.wav",
            role="ref_audio_2",
            length=length,
            other_ref_durs=[ref1_short_dur],
            pitch_shift_st=shift_st,
            preserve_formant=not args.shift_formant,
            melody_high_shelf_hz=args.melody_high_shelf_hz,
            melody_high_shelf_db=args.melody_high_shelf_db,
        )

    manifest = {
        "job": job_slug,
        "out_dir": str(out_dir),
        "window": {
            "length_frames": length,
            "duration_s": round(win_dur, 4),
            "audio_tokens_40hz": int(round(win_dur * ar.AUDIO_LATENT_FPS)),
            "samples_32k": int(round(win_dur * ar.AUDIO_SAMPLE_RATE)),
            "source_start_s": src_start,
            "ref1_short_start_s": ref1_short_start,
            "ref1_short_dur_s": ref1_short_dur,
            "ref1_long_start_s": ref1_long_start,
            "ref1_long_dur_s": ref1_long_dur,
        },
        "source_track": {
            "slug": src_rep["slug"],
            "sha256": src_rep["ingest"]["sha256"],
            "key": src_rep["musical"]["consensus"],
            "bpm": src_rep["musical"]["bpm"],
        },
        "target_track": {
            "slug": tgt_rep["slug"],
            "sha256": tgt_rep["ingest"]["sha256"],
            "key": tgt_rep["musical"]["consensus"],
            "bpm": tgt_rep["musical"]["bpm"],
        },
        "key_alignment": key_shift,
        "window_chroma_alignment": window_shift,
        "applied_pitch_shift_st": shift_st,
        "lyrics_d": lyrics_d,
        "slices": emitted,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(ap.scrub_obj(manifest), indent=2) + "\n")

    print(f"=== Cover Pack Ready: {job_slug} ({out_dir}) ===")
    print(
        f"  Source ({src_rep['slug']}): {src_rep['musical']['consensus']['key']} @ {src_rep['musical']['bpm']} BPM | "
        f"window={src_start:.2f}s + {win_dur:.3f}s ({length}f)"
    )
    print(
        f"  Target ({tgt_rep['slug']}): {tgt_rep['musical']['consensus']['key']} @ {tgt_rep['musical']['bpm']} BPM | "
        f"window_chroma_shift={window_shift['recommended_st']:+d} st (ov={window_shift['best_overlap']:.4f} vs 0st={window_shift['zero_shift_overlap']:.4f}) | "
        f"applied={shift_st:+.1f} st"
    )
    any_fail = False
    for key, info in emitted.items():
        pf = info["preflight"]
        if pf["verdict"] == "FAIL":
            any_fail = True
        print(
            f"  {key:24} -> {info['name']} | RMS={pf['rms_dbfs']} dBFS | Peak={pf['peak_dbfs']} dBFS | "
            f"Crest={pf['crest_db']} dB | 3-8k={pf['air_3k_8k_db']} dB | {pf['verdict']}"
        )
        for item in pf["fails"]:
            print(f"      [FAIL] {item['code']}: {item['message']}")
    print(f"  Manifest: {manifest_path}")
    return 1 if (args.strict and any_fail) else 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--separator", choices=("melband", "hdemucs", "none"), default="melband")
    common.add_argument("--device", default=None, help="cuda or cpu (default: auto with :8188 queue guard)")
    common.add_argument("--roformer-ckpt", default=None, help="Override MelBandRoformer checkpoint path")
    common.add_argument("--cache-dir", default=None, help="Override $H3_OUTPUT_DIR/audio_prep cache directory")
    common.add_argument("--target-rms-dbfs", type=float, default=-17.5)
    common.add_argument("--max-gain-db", type=float, default=16.0)
    common.add_argument("--force", action="store_true", help="Re-run separation/conditioning even if cached")

    sub = p.add_subparsers(dest="cmd", required=True)

    p_an = sub.add_parser("analyze", parents=[common], help="Ingest, separate, analyze key/BPM & candidate windows")
    p_an.add_argument("source", help="Input audio/video file (name in $H3_INPUT_DIR or path)")
    p_an.add_argument("--slug", default=None)
    p_an.add_argument("--compare", default=None, help="Optional second track for pairwise key-shift report")
    p_an.add_argument("--json", dest="json_out", default=None, help="Write scrubbed analysis JSON")
    p_an.set_defaults(func=cmd_analyze)

    p_sl = sub.add_parser("slice", parents=[common], help="Export one preflight-verified 32 kHz H3 WAV slice")
    p_sl.add_argument("source")
    p_sl.add_argument("--stem", choices=("mix", "vocals", "inst"), required=True)
    p_sl.add_argument("--start", type=float, required=True)
    p_sl.add_argument("--duration", type=float, required=True)
    p_sl.add_argument("--role", choices=("ref_audio_1", "ref_audio_2", "freeze_audio"), required=True)
    p_sl.add_argument("--out", required=True)
    p_sl.add_argument("--length", type=int, default=None)
    p_sl.add_argument("--other-ref-dur", action="append", type=float, default=[])
    p_sl.add_argument("--pitch-shift-st", type=float, default=0.0)
    p_sl.add_argument("--shift-formant", action="store_true", help="Use rubberband formant=shifted instead of preserved")
    p_sl.add_argument("--melody-high-shelf-hz", type=float, default=0.0, help="Opt-in high-shelf cutoff Hz (default 0=off)")
    p_sl.add_argument("--melody-high-shelf-db", type=float, default=-9.0)
    p_sl.add_argument("--strict", action="store_true")
    p_sl.set_defaults(func=cmd_slice)

    p_cp = sub.add_parser("cover-pack", parents=[common], help="Stage a full Pure-H3 cover pack + manifest.json")
    p_cp.add_argument("--source", required=True, help="Source song being covered")
    p_cp.add_argument("--target", required=True, help="Target performer/style track")
    p_cp.add_argument("--job", required=True, help="Job folder slug under $H3_INPUT_DIR")
    p_cp.add_argument("--length", type=int, default=192, help="Dual-clock length on 39+51m (192 or 243)")
    p_cp.add_argument("--source-start", type=float, default=None, help="0.250s-aligned start in source song")
    p_cp.add_argument("--ref1-start", type=float, default=None, help="0.250s-aligned start for short <Audio 1>")
    p_cp.add_argument("--ref1-dur", type=float, default=4.50, help="Short <Audio 1> duration (2-pass AudioRefRouter)")
    p_cp.add_argument("--ref1-long-start", type=float, default=None, help="0.250s-aligned start for long <Audio 1>")
    p_cp.add_argument("--ref1-long-dur", type=float, default=8.00, help="Long <Audio 1> duration (1-pass dual_channel)")
    p_cp.add_argument("--pitch-shift-st", default="auto", help="Semitone shift on discarded source guide ('auto' or number)")
    p_cp.add_argument("--shift-formant", action="store_true")
    p_cp.add_argument("--melody-high-shelf-hz", type=float, default=0.0, help="Opt-in high-shelf cutoff Hz (0=off)")
    p_cp.add_argument("--melody-high-shelf-db", type=float, default=-9.0)
    p_cp.add_argument("--lyrics", default="", help="Plain lyrics text (wrapped into <d>[Language] ...</d>)")
    p_cp.add_argument("--lyrics-file", default=None, help="Plain .txt file containing window lyrics")
    p_cp.add_argument("--language", default="English")
    p_cp.add_argument("--out-dir", default=None, help="Override staging dir (default: $H3_INPUT_DIR/<job>)")
    p_cp.add_argument("--strict", action="store_true")
    p_cp.set_defaults(func=cmd_cover_pack)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Pure-H3 audio preparation CLI (`$H3_INPUT_DIR` -> `32 kHz` `pcm_f32le` H3 slices).

General-purpose in-repo pure-PyTorch audio prep for any H3 voice, redub, sound-design,
music-video, or cover workflow (`analyze` + `slice` for any `ref_audio_1..3` / `freeze_audio`
asset; `cover-pack` for 2-ref & 3-ref cover manifests). Ingests raw `.mp4`/`.webm`/`.wav`/
`.flac`/`.mp3` in lossless `float32`, separates full tracks once at `44.1 kHz` via vendored
`MelBandRoformer` / `BSRoformer` (auto-detected from weights, exact linear complement
`inst = mix - vocals`), applies ITU-R BS.1770 active loudness gating with a single scalar
gain, measures STFT chroma key/tonic + BPM, detects `10 ms` vocal breath valleys, ranks
honk- and phrase-edge-aware `<Audio 1>` and `39 + 51m` windows, enforces upstream SGLang /
Ref2VA limits (`<= 3` clips, `<= 15.0 s` total, `<= frame_count / 24` per clip), resamples
`mix` directly to `32,000 Hz` (stems once `44.1 -> 32.0 kHz`), and emits
`bench/preflight_audio.py`-verified slices + `manifest.json`.

Usage:
  <comfy venv python> bench/prep_audio.py analyze track.mp4 --compare ref.mp4
  <comfy venv python> bench/prep_audio.py slice track.mp4 --stem vocals --start 37.50 --duration 4.50 --role ref_audio_1 --length 192 --out ref1.wav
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
    sep_extra = ""
    if sep.get("checkpoint"):
        arch = sep.get("arch") or "melband"
        stems = f" stem={sep.get('stem_index', 0)}/{sep.get('num_stems', 1)}" if sep.get("num_stems") else ""
        dims = f" dim={sep['inferred_dim']}x{sep['inferred_depth']}" if sep.get("inferred_dim") else ""
        sep_extra = f" [{arch}: {sep['checkpoint']}{dims}{stems}]"
    print(
        f"  Separation : {sep['separator']} ({sep['device']}){sep_extra} | "
        f"residual_max_abs={sep['residual_max_abs']:.2e} | cached={rep['reused_cache']}"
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
                f"{r['start_s']:.2f}s (sc={r['score']:.3f}, v={r['voiced_ratio']:.2f}, i={r['inst_continuity']:.2f}, "
                f"edge={r.get('edge_clean', 0):.2f}, honk={r.get('honk_1_3k_vs_3_8k_db', 0):+.1f}dB)"
                for r in rows[:3]
            )
            print(f"  Top <A1>mix {dur_k:6}: {top_s}")

    ref1_voc = rep.get("candidate_ref1_vocal_windows") or {}
    for dur_k in ("4.50s", "4.75s", "8.00s", "10.00s"):
        rows = ref1_voc.get(dur_k) or []
        if rows:
            top_s = " | ".join(
                f"{r['start_s']:.2f}s (sc={r['score']:.3f}, v={r['voiced_ratio']:.2f}, "
                f"edge={r.get('edge_clean', 0):.2f}, honk={r.get('honk_1_3k_vs_3_8k_db', 0):+.1f}dB, vRMS={r['vocal_rms_dbfs']:.1f})"
                for r in rows[:3]
            )
            print(f"  Top <A1>voc {dur_k:6}: {top_s}")

    srcw = rep.get("candidate_source_windows") or {}
    for lk in ("192f", "243f"):
        rows = srcw.get(lk) or []
        if rows:
            top_s = " | ".join(
                f"{r['start_s']:.2f}s (sc={r['score']:.3f}, pre={r['preroll_s']:.2f}s, tail={r['tail_rest_s']:.2f}s, v={r['voiced_ratio']:.2f})"
                for r in rows[:4]
            )
            print(f"  Top Src  {lk:6}: {top_s}")


def _tempo_advisory(src_bpm: float | None, tgt_bpm: float | None) -> dict[str, Any]:
    if not src_bpm or not tgt_bpm or src_bpm <= 0 or tgt_bpm <= 0:
        return {"src_bpm": src_bpm, "tgt_bpm": tgt_bpm, "ratio_tgt_over_src": None, "warning": None}
    ratio = float(tgt_bpm) / float(src_bpm)
    warn = None
    if ratio > 1.15 or ratio < (1.0 / 1.15):
        direction = "faster" if ratio > 1.0 else "slower"
        warn = (
            f"Target <Audio 1> tempo ({tgt_bpm:.1f} BPM) is {ratio:.2f}x {direction} than source ({src_bpm:.1f} BPM); "
            "watch Pass-2 / Stage-2 cadence pull toward target groove."
        )
    return {
        "src_bpm": round(float(src_bpm), 2),
        "tgt_bpm": round(float(tgt_bpm), 2),
        "ratio_tgt_over_src": round(ratio, 3),
        "warning": warn,
    }


def _roformer_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "roformer_ckpt": Path(args.roformer_ckpt) if args.roformer_ckpt else None,
        "roformer_config": Path(args.roformer_config) if args.roformer_config else None,
        "stem_index": int(args.stem_index),
        "batch_size": args.batch_size,
        "vocal_target_rms_dbfs": float(args.vocal_target_rms_dbfs),
        "vocal_peak_percentile": float(args.vocal_peak_percentile),
    }


def cmd_analyze(args: argparse.Namespace) -> int:
    cache_root = Path(args.cache_dir) if args.cache_dir else None
    rf_kw = _roformer_kwargs(args)
    rep1 = ap.prepare_track(
        args.source,
        cache_root=cache_root,
        slug=args.slug,
        separator=args.separator,
        device=args.device,
        target_rms_dbfs=args.target_rms_dbfs,
        max_gain_db=args.max_gain_db,
        force=args.force,
        **rf_kw,
    )
    _print_track_summary(rep1)
    out_payload: dict[str, Any] = {"track": ap.scrub_obj(rep1)}

    if args.compare:
        rep2 = ap.prepare_track(
            args.compare,
            cache_root=cache_root,
            separator=args.separator,
            device=args.device,
            target_rms_dbfs=args.target_rms_dbfs,
            max_gain_db=args.max_gain_db,
            force=args.force,
            **rf_kw,
        )
        print()
        _print_track_summary(rep2)
        a_to_b = ap.recommended_semitone_shifts(rep1["musical"]["consensus"], rep2["musical"]["consensus"])
        b_to_a = ap.recommended_semitone_shifts(rep2["musical"]["consensus"], rep1["musical"]["consensus"])
        tempo_adv = _tempo_advisory(rep1["musical"]["bpm"], rep2["musical"]["bpm"])
        print()
        print(f"=== Key & Tempo Alignment ({rep1['slug']} <-> {rep2['slug']}) ===")
        print(
            f"  {rep1['slug']} -> {rep2['slug']}: direct={a_to_b['direct_tonic_st']:+d} st | "
            f"relative={a_to_b['relative_scale_st']:+d} st | recommended={a_to_b['recommended_st']:+d} st ({a_to_b['reason']})"
        )
        print(
            f"  {rep2['slug']} -> {rep1['slug']}: direct={b_to_a['direct_tonic_st']:+d} st | "
            f"relative={b_to_a['relative_scale_st']:+d} st | recommended={b_to_a['recommended_st']:+d} st ({b_to_a['reason']})"
        )
        if tempo_adv["ratio_tgt_over_src"] is not None:
            print(f"  Tempo ratio: {tempo_adv['tgt_bpm']} / {tempo_adv['src_bpm']} BPM = {tempo_adv['ratio_tgt_over_src']:.3f}x")
            if tempo_adv["warning"]:
                print(f"  [WARN] {tempo_adv['warning']}")
        out_payload["compare"] = ap.scrub_obj(rep2)
        out_payload["key_shifts"] = {"source_to_target": a_to_b, "target_to_source": b_to_a}
        out_payload["tempo_advisory"] = tempo_adv

    if args.json_out:
        jp = Path(args.json_out)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(out_payload, indent=2) + "\n")
    return 0


def cmd_slice(args: argparse.Namespace) -> int:
    cache_root = Path(args.cache_dir) if args.cache_dir else None
    rep = ap.prepare_track(
        args.source,
        cache_root=cache_root,
        separator=args.separator,
        device=args.device,
        target_rms_dbfs=args.target_rms_dbfs,
        max_gain_db=args.max_gain_db,
        force=args.force,
        **_roformer_kwargs(args),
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
    if ref1_short_dur > win_dur + 1e-9:
        raise SystemExit(
            f"ref1_dur ({ref1_short_dur:.3f}s) exceeds target clip {win_dur:.3f}s ({length}f @ 24 fps); "
            f"MiniMaxH3EncodeReferences (SGLang parity) truncates standalone <Audio 1> at {win_dur:.3f}s"
        )
    if ref1_short_dur + win_dur > ar.REF2VA_MAX_AUDIO_SECONDS + 1e-9:
        raise SystemExit(
            f"ref1_dur ({ref1_short_dur:.3f}s) + window ({win_dur:.3f}s) exceeds "
            f"Ref2VA {ar.REF2VA_MAX_AUDIO_SECONDS:.1f}s budget"
        )
    max_long_5c = int((win_dur + 1e-9) / ap.FIVE_CLOCK_STEP_S) * ap.FIVE_CLOCK_STEP_S
    if args.ref1_long_dur is None:
        ref1_long_dur = round(min(8.00, max_long_5c), 4)
    else:
        ref1_long_dur = float(args.ref1_long_dur)
        if ref1_long_dur > win_dur + 1e-9:
            raise SystemExit(
                f"ref1_long_dur ({ref1_long_dur:.3f}s) exceeds target clip {win_dur:.3f}s ({length}f @ 24 fps); "
                f"MiniMaxH3EncodeReferences (SGLang parity) truncates standalone <Audio 1> at {win_dur:.3f}s "
                f"(use <= {max_long_5c:.2f}s on the 0.250s grid)"
            )
    rem_3ref_s = ar.REF2VA_MAX_AUDIO_SECONDS - ref1_short_dur - win_dur
    max_ref3_5c = int(max(0.0, min(win_dur, rem_3ref_s) + 1e-9) / ap.FIVE_CLOCK_STEP_S) * ap.FIVE_CLOCK_STEP_S
    if getattr(args, "ref3_dur", None) is None:
        ref3_dur = round(max_ref3_5c, 4) if max_ref3_5c >= ar.REF2VA_MIN_CLIP_SECONDS - 1e-9 else 0.0
    else:
        ref3_dur = float(args.ref3_dur)
        if ref3_dur > 0.0:
            if ref3_dur > win_dur + 1e-9:
                raise SystemExit(
                    f"ref3_dur ({ref3_dur:.3f}s) exceeds target clip {win_dur:.3f}s ({length}f @ 24 fps); "
                    f"MiniMaxH3EncodeReferences truncates standalone <Audio 3> at {win_dur:.3f}s"
                )
            if ref1_short_dur + win_dur + ref3_dur > ar.REF2VA_MAX_AUDIO_SECONDS + 1e-9:
                raise SystemExit(
                    f"ref1_dur ({ref1_short_dur:.3f}s) + window ({win_dur:.3f}s) + ref3_dur ({ref3_dur:.3f}s) "
                    f"exceeds Ref2VA {ar.REF2VA_MAX_AUDIO_SECONDS:.1f}s budget"
                )

    cache_root = Path(args.cache_dir) if args.cache_dir else None
    rf_kw = _roformer_kwargs(args)
    src_rep = ap.prepare_track(
        args.source,
        cache_root=cache_root,
        separator=args.separator,
        device=args.device,
        target_rms_dbfs=args.target_rms_dbfs,
        max_gain_db=args.max_gain_db,
        force=args.force,
        **rf_kw,
    )
    tgt_rep = ap.prepare_track(
        args.target,
        cache_root=cache_root,
        separator=args.separator,
        device=args.device,
        target_rms_dbfs=args.target_rms_dbfs,
        max_gain_db=args.max_gain_db,
        force=args.force,
        **rf_kw,
    )

    # Pick explicit or top-ranked start timestamps (always 0.250 s aligned).
    # When auto-selecting ref1_short and/or ref1_long, nest ref1_short inside ref1_long so Arm A (2pass)
    # and Arm B (dual_channel) share the exact same musical section and key.
    if args.source_start is not None:
        src_start = float(args.source_start)
    else:
        cands = (src_rep.get("candidate_source_windows") or {}).get(f"{length}f") or []
        if not cands:
            raise SystemExit(f"No {length}f candidate source windows found in {src_rep['slug']}")
        src_start = float(cands[0]["start_s"])

    src_cache = Path(src_rep["cache_dir"])
    tgt_cache = Path(tgt_rep["cache_dir"])
    tgt_dur_s = float(tgt_rep["ingest"]["duration_s"])

    ref1_stem = str(getattr(args, "ref1_stem", "mix") or "mix")
    ref1_pool_key = "candidate_ref1_vocal_windows" if ref1_stem == "vocals" else "candidate_ref1_windows"
    ref1_pool = tgt_rep.get(ref1_pool_key) or tgt_rep.get("candidate_ref1_windows") or {}

    def _best_nested_short_start(long_start: float, long_dur: float, short_dur: float) -> float:
        if short_dur >= long_dur - 1e-6:
            return long_start
        tv_p = tgt_cache / "vocals_44k_f32.wav"
        ti_p = tgt_cache / "inst_44k_f32.wav"
        if tv_p.is_file() and (ref1_stem == "vocals" or ti_p.is_file()):
            tv_all, sr_tv = ap.read_wav_f32(tv_p)
            ti_all = ap.read_wav_f32(ti_p)[0] if (ref1_stem != "vocals" and ti_p.is_file()) else None
            a = int(round(long_start * sr_tv))
            b = min(int(tv_all.shape[1]), int(round((long_start + long_dur) * sr_tv)))
            sub_ranks = ap.rank_ref1_windows(
                tv_all[:, a:b],
                ti_all[:, a:b] if ti_all is not None else None,
                sr_tv,
                durations=(short_dur,),
                top_k=1,
                mode=ref1_stem,
            )
            rows = sub_ranks.get(f"{short_dur:.2f}s") or []
            if rows:
                return round(long_start + float(rows[0]["start_s"]), 4)
        return long_start

    if args.ref1_start is not None and args.ref1_long_start is not None:
        ref1_short_start = float(args.ref1_start)
        ref1_long_start = float(args.ref1_long_start)
    elif args.ref1_start is not None:
        ref1_short_start = float(args.ref1_start)
        if ref1_long_dur > 0 and ref1_long_dur >= ref1_short_dur:
            max_long_start = max(0.0, int((tgt_dur_s - ref1_long_dur) / ap.FIVE_CLOCK_STEP_S) * ap.FIVE_CLOCK_STEP_S)
            ref1_long_start = round(min(ref1_short_start, max_long_start), 4)
        else:
            ref1_long_start = ref1_short_start
    elif args.ref1_long_start is not None:
        ref1_long_start = float(args.ref1_long_start)
        ref1_short_start = _best_nested_short_start(ref1_long_start, ref1_long_dur, ref1_short_dur)
    else:
        cands_r1l = ref1_pool.get(f"{ref1_long_dur:.2f}s") or []
        if cands_r1l and ref1_long_dur >= ref1_short_dur:
            ref1_long_start = float(cands_r1l[0]["start_s"])
            ref1_short_start = _best_nested_short_start(ref1_long_start, ref1_long_dur, ref1_short_dur)
        else:
            cands_r1 = ref1_pool.get(f"{ref1_short_dur:.2f}s") or []
            ref1_short_start = float(cands_r1[0]["start_s"]) if cands_r1 else 0.0
            ref1_long_start = ref1_short_start

    # Compute BOTH full-song K-S key shift AND symmetric 0.65*inst + 0.35*vocals window chroma overlap shift!
    key_shift = ap.recommended_semitone_shifts(src_rep["musical"]["consensus"], tgt_rep["musical"]["consensus"])

    def _slice_if_exists(path: Path, st_s: float, d_s: float) -> tuple[Any, int]:
        if not path.is_file():
            return None, ap.STEM_SR
        w, sr_w = ap.read_wav_f32(path)
        return w[:, int(round(st_s * sr_w)) : int(round((st_s + d_s) * sr_w))], sr_w

    src_mix_seg, sr_s = _slice_if_exists(src_cache / "mix_44k_f32.wav", src_start, win_dur)
    src_inst_seg, _ = _slice_if_exists(src_cache / "inst_44k_f32.wav", src_start, win_dur)
    src_voc_seg, _ = _slice_if_exists(src_cache / "vocals_44k_f32.wav", src_start, win_dur)
    tgt_mix_seg, _ = _slice_if_exists(tgt_cache / "mix_44k_f32.wav", ref1_short_start, ref1_short_dur)
    tgt_inst_seg, _ = _slice_if_exists(tgt_cache / "inst_44k_f32.wav", ref1_short_start, ref1_short_dur)
    tgt_voc_seg, _ = _slice_if_exists(tgt_cache / "vocals_44k_f32.wav", ref1_short_start, ref1_short_dur)
    window_shift = ap.estimate_window_chroma_shift(
        src_mix_seg if src_mix_seg is not None else src_voc_seg,
        tgt_mix_seg,
        src_inst_seg_44k=src_inst_seg,
        src_vocals_seg_44k=src_voc_seg,
        tgt_inst_seg_44k=tgt_inst_seg,
        tgt_vocals_seg_44k=tgt_voc_seg,
        sr=sr_s,
    )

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
    # 2b. Target <Audio 1> isolated vocals — short & long (enables 1-variable mix vs. vocal-only <Audio 1> A/B)
    if tgt_rep["masters"].get("vocals_32k"):
        emitted["ref1_short_vocals"] = ap.export_h3_slice(
            tgt_rep,
            stem="vocals",
            start_s=ref1_short_start,
            duration_s=ref1_short_dur,
            out_wav=out_dir / f"ref1_{tgt_rep['slug']}_vocals_{ref1_short_start:g}s_{ref1_short_dur:.2f}s_32k.wav",
            role="ref_audio_1",
            length=length,
            other_ref_durs=[win_dur],
        )
        if ref1_long_dur > 0 and ref1_long_dur <= ar.REF2VA_MAX_AUDIO_SECONDS:
            emitted["ref1_long_vocals"] = ap.export_h3_slice(
                tgt_rep,
                stem="vocals",
                start_s=ref1_long_start,
                duration_s=ref1_long_dur,
                out_wav=out_dir / f"ref1_{tgt_rep['slug']}_vocals_{ref1_long_start:g}s_{ref1_long_dur:.2f}s_32k.wav",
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
    # 7. Optional 3-ref instrumental bed (<Audio 3>, kept 0->100% while <Audio 2> source vocals drop at 40%).
    # Fits strictly inside H3's <= 3 clips and <= 15.0 s total Ref2VA audio budget (e.g. 4.50 + 8.00 + 2.50 = 15.00 s).
    ref3_start: float | None = None
    src_inst_32k_p = src_cache / "inst_32k_f32.wav"
    if ref3_dur > 0.0 and src_rep["masters"].get("inst_32k") and src_inst_32k_p.is_file():
        if getattr(args, "ref3_start", None) is not None:
            ref3_start = float(args.ref3_start)
        else:
            inst_w, _ = ap.read_wav_f32(src_inst_32k_p)
            best_sc = -1e9
            best_t = src_start
            t_cur = src_start
            t_max = src_start + max(0.0, win_dur - ref3_dur) + 1e-9
            while t_cur <= t_max:
                a32 = int(round(t_cur * ar.AUDIO_SAMPLE_RATE))
                b32 = a32 + int(round(ref3_dur * ar.AUDIO_SAMPLE_RATE))
                if b32 <= inst_w.shape[1]:
                    m3 = ar.analyze_stereo_32k(
                        inst_w[:, a32:b32],
                        role="ref_audio_3",
                        start_s=t_cur,
                        source_sample_rate=ar.AUDIO_SAMPLE_RATE,
                        source_channels=2,
                        source_duration_s=inst_w.shape[1] / float(ar.AUDIO_SAMPLE_RATE),
                    )
                    f3 = ar.evaluate_health(m3)
                    ok_bonus = 2.0 if all(x.level == "PASS" for x in f3) else 0.0
                    sc = (
                        ok_bonus
                        + 4.0 * float(m3.flatness_1k_4k)
                        + 0.15 * float(m3.psd_bands_db.get("3k_8khz", -24.0))
                        + 0.10 * float(m3.psd_bands_db.get("lt_120hz", -24.0))
                        + 0.05 * float(m3.crest_db)
                    )
                    if sc > best_sc:
                        best_sc = sc
                        best_t = round(t_cur, 4)
                t_cur = round(t_cur + 0.50, 4)
            ref3_start = best_t
        emitted["src_inst_ref3"] = ap.export_h3_slice(
            src_rep,
            stem="inst",
            start_s=ref3_start,
            duration_s=ref3_dur,
            out_wav=out_dir / f"src_{src_rep['slug']}_inst_{ref3_start:g}s_{ref3_dur:.2f}s_32k.wav",
            role="ref_audio_3",
            length=length,
            other_ref_durs=[ref1_short_dur, win_dur],
        )

    tempo_adv = _tempo_advisory(src_rep["musical"]["bpm"], tgt_rep["musical"]["bpm"])

    def _comfy_rel(slice_key: str) -> str | None:
        item = emitted.get(slice_key)
        if not item:
            return None
        p = Path(item["file"])
        try:
            in_root = ap.default_input_dir().resolve()
            return p.resolve().relative_to(in_root).as_posix()
        except Exception:
            return f"{job_slug}/{p.name}"

    for slice_key, item in emitted.items():
        item["comfy_rel"] = _comfy_rel(slice_key)

    preferred_guide = _comfy_rel("src_vocals_key_matched") or _comfy_rel("src_vocals_0st") or _comfy_rel("src_mix_0st")
    pass1_guide = _comfy_rel("src_vocals_0st") or _comfy_rel("src_mix_0st")
    ref1_short_key = "ref1_short_vocals" if (ref1_stem == "vocals" and "ref1_short_vocals" in emitted) else "ref1_short_mix"
    ref1_long_key = "ref1_long_vocals" if (ref1_stem == "vocals" and "ref1_long_vocals" in emitted) else "ref1_long_mix"
    ref1_short_rel = _comfy_rel(ref1_short_key)
    ref1_long_rel = _comfy_rel(ref1_long_key) or ref1_short_rel
    ref3_rel = _comfy_rel("src_inst_ref3")
    ref1_voc_rel = _comfy_rel("ref1_short_vocals") or ref1_short_rel
    h3_cover_hints = {
        "recommended_source_gain_db": 0.0,
        "ref1_stem": ref1_stem,
        "dual_channel_flags": (
            f"--mode dual_channel --length {length} --source-gain-db 0.0 "
            f"--ref-audio {ref1_long_rel} --ref-audio-start-s 0.0 --ref-audio-dur-s {ref1_long_dur:.2f} "
            f"--source-audio {preferred_guide} --source-start-s 0.0"
        ),
        "two_pass_flags": (
            f"--mode 2pass --length {length} "
            f"--ref-audio {ref1_short_rel} --ref-audio-start-s 0.0 --ref-audio-dur-s {ref1_short_dur:.2f} "
            f"--source-audio {pass1_guide} --source-start-s 0.0"
            + (f" --pass2-source-audio {preferred_guide}" if preferred_guide != pass1_guide else "")
        ),
    }
    if ref3_rel and ref3_dur > 0.0:
        h3_cover_hints["three_ref_flags"] = (
            f"--mode 2pass --steps 28 --length {length} "
            f"--ref-audio {ref1_voc_rel} --ref-audio-start-s 0.0 --ref-audio-dur-s {ref1_short_dur:.2f} "
            f"--source-audio {pass1_guide} --source-start-s 0.0 "
            f"--ref-audio-3 {ref3_rel} --ref-audio-3-start-s 0.0 --ref-audio-3-dur-s {ref3_dur:.2f}"
        )

    manifest_slices = dict(emitted)
    manifest_slices["src_melody_guide"] = (
        emitted.get("src_vocals_key_matched") or emitted.get("src_vocals_0st") or emitted["src_mix_0st"]
    )

    manifest = {
        "job": job_slug,
        "out_dir": str(out_dir),
        "recommended_source_gain_db": 0.0,
        "ref1_stem": ref1_stem,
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
            "ref3_start_s": ref3_start,
            "ref3_dur_s": ref3_dur if ref3_start is not None else 0.0,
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
        "tempo_advisory": tempo_adv,
        "applied_pitch_shift_st": shift_st,
        "lyrics_d": lyrics_d,
        "h3_cover_hints": h3_cover_hints,
        "slices": manifest_slices,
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
    if tempo_adv["warning"]:
        print(f"  [WARN] {tempo_adv['warning']}")
    any_fail = False
    for key, info in emitted.items():
        pf = info["preflight"]
        if pf["verdict"] == "FAIL":
            any_fail = True
        rms_note = f" rms_match={info['rms_match_gain_db']:+.2f}dB" if abs(info.get("rms_match_gain_db", 0.0)) > 1e-3 else ""
        print(
            f"  {key:24} -> {info['name']} | RMS={pf['rms_dbfs']} dBFS | Peak={pf['peak_dbfs']} dBFS | "
            f"Crest={pf['crest_db']} dB | 3-8k={pf['air_3k_8k_db']} dB{rms_note} | {pf['verdict']}"
        )
        for item in pf["fails"] + pf["warns"]:
            print(f"      [{item['level']}] {item['code']}: {item['message']}")
    print(f"  Manifest: {manifest_path}")
    return 1 if (args.strict and any_fail) else 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--separator", choices=("melband", "roformer", "hdemucs", "none"), default="melband")
    common.add_argument("--device", default=None, help="cuda or cpu (default: auto with :8188 queue guard)")
    common.add_argument("--roformer-ckpt", default=None, help="Override MelBandRoformer or BSRoformer checkpoint path")
    common.add_argument("--roformer-config", default=None, help="Optional JSON or MSST YAML RoFormer model config override")
    common.add_argument("--stem-index", type=int, default=0, help="Target stem index for multi-stem RoFormer checkpoints (default: 0)")
    common.add_argument("--batch-size", type=int, default=None, help="RoFormer OLA chunk batch size (default: 2 on CUDA, 1 on CPU)")
    common.add_argument("--cache-dir", default=None, help="Override $H3_OUTPUT_DIR/audio_prep cache directory")
    common.add_argument("--target-rms-dbfs", type=float, default=-17.5, help="Active-gated target RMS for mix (<Audio 1>)")
    common.add_argument("--vocal-target-rms-dbfs", type=float, default=-16.0, help="Active-gated target RMS for isolated vocals")
    common.add_argument("--vocal-peak-percentile", type=float, default=99.99, help="Soft peak percentile for isolated vocals (slice_exact_32k still caps <=0.95)")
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
    p_sl.add_argument("--role", choices=("ref_audio_1", "ref_audio_2", "ref_audio_3", "freeze_audio"), required=True)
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
    p_cp.add_argument("--ref1-long-dur", type=float, default=None, help="Long <Audio 1> duration (default: min(8.00s, target_duration) on 0.250s grid; 0=skip)")
    p_cp.add_argument("--ref1-stem", choices=("mix", "vocals"), default="mix", help="Which <Audio 1> ranker/hint stem to prefer ('mix' default; emits both mix & vocals slices when separated)")
    p_cp.add_argument("--ref3-start", type=float, default=None, help="0.250s-aligned start in source instrumental for 3-ref <Audio 3> (default: auto-best inside window)")
    p_cp.add_argument("--ref3-dur", type=float, default=None, help="Duration for 3-ref <Audio 3> source inst bed (default: remaining <=15.0s budget when >=2.00s; 0=skip)")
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

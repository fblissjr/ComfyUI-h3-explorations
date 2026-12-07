"""Stage-1 track prep (`audio_prep`) and cover-pack slice lineage builders."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h3_audio_rules as ar

from .models import (
    AudioNode,
    HONK_EXCESS_DB,
    HONK_LIFT_WARN_DB,
    LARGE_GAIN_BOOST_DB,
    LOSSY_CODECS,
    LOW_BITRATE_KBPS,
    LineageReport,
    ROFORMER_FLATNESS_BOXY_CEILING,
    ROFORMER_FLATNESS_DROP_WARN,
    SLICE_FILENAME_RE,
    TransformEdge,
)
from .probe import (
    compute_metric_deltas,
    expand_scrubbed_path,
    find_raw_source_file,
    find_track_analysis,
    measure_audio_metrics,
    probe_stream_details,
    scrub_path,
)


def build_track_prep_lineage(
    report: LineageReport,
    *,
    track_role: str,
    slug: str,
    sha256: str | None = None,
    hint_raw_path: str | None = None,
    key_info: dict[str, Any] | None = None,
    bpm: float | None = None,
    extra_cache: Path | None = None,
    extra_input_dirs: list[Path] | None = None,
    needed_windows: list[tuple[str, float, float, str]] | None = None,
    reprobe_raw_windows: bool = True,
) -> dict[str, str]:
    """Populate raw source -> RoFormer vocals+inst separation -> conditioned 32 kHz masters.

    Returns `{stem_name: master_node_id}` (plus `"raw"` -> raw_node_id) for downstream slice edges.
    """
    cache_dir, track_meta = find_track_analysis(slug, sha256, extra_cache=extra_cache)
    ingest = (track_meta or {}).get("ingest") or {}
    sep = (track_meta or {}).get("separation") or {}
    cond = (track_meta or {}).get("conditioning") or {}
    musical = (track_meta or {}).get("musical") or {}

    raw_hint = ingest.get("source_path") or hint_raw_path
    raw_sha = ingest.get("sha256") or sha256
    raw_path = find_raw_source_file(slug, raw_sha, raw_hint, extra_input_dirs=extra_input_dirs)

    raw_id = f"raw:{slug}"
    raw_stream = probe_stream_details(raw_path, known_sha256=raw_sha) if raw_path else {}
    if not raw_stream and ingest:
        raw_stream = {
            "codec": ingest.get("codec"),
            "sample_rate": ingest.get("src_sample_rate"),
            "channels": ingest.get("src_channels"),
            "duration_s": ingest.get("duration_s"),
            "av_offset_s": ingest.get("av_offset_s"),
            "sha256_12": (raw_sha or "")[:12] or None,
        }

    raw_metrics: dict[str, Any] = {}
    if ingest:
        raw_metrics = {
            "rms_dbfs": ingest.get("raw_rms_dbfs"),
            "peak_dbfs": ingest.get("raw_peak_dbfs"),
            "peak_linear": ingest.get("raw_peak_linear"),
            "clipped": ingest.get("samples_over_unity", 0),
        }
        if isinstance(raw_metrics.get("peak_dbfs"), (int, float)) and isinstance(raw_metrics.get("rms_dbfs"), (int, float)):
            raw_metrics["crest_db"] = round(raw_metrics["peak_dbfs"] - raw_metrics["rms_dbfs"], 2)

    raw_extra: dict[str, Any] = {
        "slug": slug,
        "key": (key_info or musical.get("consensus") or {}).get("key"),
        "bpm": bpm if bpm is not None else musical.get("bpm"),
        "prep_cache_present": bool(track_meta is not None),
    }

    report.add_node(
        AudioNode(
            node_id=raw_id,
            stage="raw_source",
            role=f"raw_{track_role}",
            label=raw_path.name if raw_path else f"{slug} (raw source missing)",
            path=scrub_path(raw_path) if raw_path else scrub_path(raw_hint),
            exists=bool(raw_path and raw_path.is_file()),
            stream=raw_stream,
            metrics=raw_metrics,
            extra=raw_extra,
        )
    )

    br = raw_stream.get("bit_rate_kbps")
    codec = str(raw_stream.get("codec") or "").lower()
    if codec in LOSSY_CODECS and isinstance(br, (int, float)) and br < LOW_BITRATE_KBPS:
        report.add_flag(
            "WARN",
            "low_bitrate_lossy_source",
            raw_path.name if raw_path else slug,
            f"Raw source uses low-bitrate lossy {codec.upper()} ({br:.0f} kbps < {LOW_BITRATE_KBPS:.0f} kbps); "
            "RoFormer separation + H3 AudioVAE amplify codec swirl/ringing.",
        )
    if isinstance(raw_metrics.get("rms_dbfs"), (int, float)) and raw_metrics["rms_dbfs"] < -28.0:
        report.add_flag(
            "WARN",
            "very_quiet_raw_source",
            raw_path.name if raw_path else slug,
            f"Raw source is very quiet ({raw_metrics['rms_dbfs']:.1f} dBFS RMS, peak {raw_metrics.get('peak_dbfs')} dBFS); "
            "requires large downstream gain boost that lifts lossy codec noise floor.",
        )
    if isinstance(raw_metrics.get("clipped"), int) and raw_metrics["clipped"] >= ar.DEFAULT_HEALTH_BANDS.clipped_samples_fail:
        report.add_flag(
            "WARN",
            "raw_source_over_unity",
            raw_path.name if raw_path else slug,
            f"Raw source decodes {raw_metrics['clipped']} float32 samples > 1.0 (peak {raw_metrics.get('peak_dbfs')} dBFS).",
        )

    anchors: dict[str, str] = {"raw": raw_id}

    raw_win_nodes: dict[tuple[float, float], str] = {}
    if reprobe_raw_windows and raw_path and raw_path.is_file() and needed_windows:
        for _stem, st_s, dur_s, slice_role in needed_windows:
            wkey = (round(st_s, 4), round(dur_s, 4))
            if wkey in raw_win_nodes:
                continue
            win_id = f"raw_win:{slug}:{wkey[0]:.3f}+{wkey[1]:.3f}s"
            wm = measure_audio_metrics(raw_path, role=slice_role, start_s=st_s, duration_s=dur_s, stream=raw_stream)
            report.add_node(
                AudioNode(
                    node_id=win_id,
                    stage="raw_window",
                    role=f"raw_win ({slice_role})",
                    label=f"{raw_path.name} [{st_s:.2f}+{dur_s:.2f}s]",
                    path=scrub_path(raw_path),
                    exists=True,
                    window_start_s=st_s,
                    window_dur_s=dur_s,
                    stream=raw_stream,
                    metrics=wm,
                    extra={"slug": slug, "parent_raw": raw_id},
                )
            )
            raw_win_nodes[wkey] = win_id

    if track_meta is None or cache_dir is None:
        report.add_flag(
            "INFO",
            "prep_cache_missing",
            slug,
            f"Intermediate audio_prep/{slug}/track_analysis.json not found on disk; "
            + (
                f"reconstructed raw source {raw_path.name} via sha256/slug and measured raw window(s) directly."
                if raw_path
                else "raw source could not be located on disk."
            ),
        )
        for wkey, win_id in raw_win_nodes.items():
            anchors[f"raw_win:{wkey[0]:.3f}+{wkey[1]:.3f}"] = win_id
        return anchors

    mix_cond = cond.get("mix") or {}
    voc_cond = cond.get("vocals") or {}
    inst_cond = cond.get("inst") or {}

    mix_32k_p = cache_dir / "mix_32k_f32.wav"
    voc_32k_p = cache_dir / "vocals_32k_f32.wav"
    inst_32k_p = cache_dir / "inst_32k_f32.wav"
    voc_44k_p = cache_dir / "vocals_44k_f32.wav"

    mix_id = f"prep:{slug}:mix_32k"
    mix_gain = mix_cond.get("applied_gain_db")
    mix_stream = probe_stream_details(mix_32k_p) if mix_32k_p.is_file() else {}
    mix_m: dict[str, Any] = {
        "rms_dbfs": mix_cond.get("conditioned_active_rms_dbfs"),
        "peak_dbfs": mix_cond.get("conditioned_peak_dbfs"),
    }
    if isinstance(mix_m.get("peak_dbfs"), (int, float)) and isinstance(mix_m.get("rms_dbfs"), (int, float)):
        mix_m["crest_db"] = round(mix_m["peak_dbfs"] - mix_m["rms_dbfs"], 2)
    report.add_node(
        AudioNode(
            node_id=mix_id,
            stage="conditioned_master",
            role="mix_32k",
            label=f"{slug}/mix_32k_f32.wav",
            path=scrub_path(mix_32k_p),
            exists=mix_32k_p.is_file(),
            stream=mix_stream,
            metrics=mix_m,
            extra={"applied_gain_db": mix_gain, "target_rms_dbfs": cond.get("target_rms_dbfs")},
        )
    )
    src_sr = raw_stream.get("sample_rate") or ingest.get("src_sample_rate")
    resample_note = f" + sinc {src_sr}->32000 Hz [1x resample]" if src_sr and src_sr != ar.AUDIO_SAMPLE_RATE else " [0x resample]"
    report.add_edge(
        TransformEdge(
            edge_id=f"cond_mix:{slug}",
            kind="track_conditioning",
            sources=[raw_id],
            targets=[mix_id],
            code="bench/_lib/audio_prep.py::compute_track_gain_db + apply_dc_and_gain",
            params=f"BS.1770 gated gain={mix_gain:+.2f} dB (target {cond.get('target_rms_dbfs')} dBFS, DC removed){resample_note}"
            if isinstance(mix_gain, (int, float))
            else f"DC removed{resample_note}",
        )
    )
    anchors["mix"] = mix_id

    if isinstance(mix_gain, (int, float)) and mix_gain >= LARGE_GAIN_BOOST_DB:
        report.add_flag(
            "WARN",
            "large_prep_gain_boost",
            f"{slug} (mix)",
            f"prep_audio applied {mix_gain:+.2f} dB constant gain to raise active RMS {mix_cond.get('active_rms_dbfs')} -> {mix_cond.get('conditioned_active_rms_dbfs')} dBFS.",
        )

    sep_name = str(sep.get("separator") or "none")
    if sep_name != "none" and (voc_cond or voc_32k_p.is_file() or voc_44k_p.is_file()):
        voc_id = f"prep:{slug}:vocals_32k"
        inst_id = f"prep:{slug}:inst_32k"
        voc_gain = voc_cond.get("applied_gain_db")
        inst_gain = inst_cond.get("applied_gain_db", mix_gain)

        voc_m: dict[str, Any] = {
            "rms_dbfs": voc_cond.get("conditioned_active_rms_dbfs"),
            "peak_dbfs": voc_cond.get("conditioned_peak_dbfs"),
        }
        if isinstance(voc_m.get("peak_dbfs"), (int, float)) and isinstance(voc_m.get("rms_dbfs"), (int, float)):
            voc_m["crest_db"] = round(voc_m["peak_dbfs"] - voc_m["rms_dbfs"], 2)
        inst_m: dict[str, Any] = {"rms_dbfs": inst_cond.get("active_rms_dbfs")}

        report.add_node(
            AudioNode(
                node_id=voc_id,
                stage="separated_stem",
                role="vocals_32k",
                label=f"{slug}/vocals_32k_f32.wav",
                path=scrub_path(voc_32k_p),
                exists=voc_32k_p.is_file(),
                stream=probe_stream_details(voc_32k_p) if voc_32k_p.is_file() else {},
                metrics=voc_m,
                extra={
                    "separator": sep_name,
                    "checkpoint": sep.get("checkpoint"),
                    "raw_stem_rms_dbfs": voc_cond.get("active_rms_dbfs"),
                    "applied_gain_db": voc_gain,
                    "peak_percentile": voc_cond.get("peak_percentile"),
                    "sibling_inst": inst_id,
                },
            )
        )
        report.add_node(
            AudioNode(
                node_id=inst_id,
                stage="separated_stem",
                role="inst_32k",
                label=f"{slug}/inst_32k_f32.wav",
                path=scrub_path(inst_32k_p),
                exists=inst_32k_p.is_file(),
                stream=probe_stream_details(inst_32k_p) if inst_32k_p.is_file() else {},
                metrics=inst_m,
                extra={
                    "separator": sep_name,
                    "checkpoint": sep.get("checkpoint"),
                    "formula": "inst = mix - vocals (exact float32 residual)",
                    "residual_max_abs": sep.get("residual_max_abs"),
                    "applied_gain_db": inst_gain,
                    "sibling_vocals": voc_id,
                },
            )
        )

        ckpt_s = sep.get("checkpoint") or sep_name
        arch_s = sep.get("arch") or sep_name
        res_err = sep.get("residual_max_abs")
        res_txt = f", residual={res_err:.2e}" if isinstance(res_err, (int, float)) else ""
        vg_txt = f"voc_gain={voc_gain:+.2f} dB (p{voc_cond.get('peak_percentile', 99.99)})" if isinstance(voc_gain, (int, float)) else ""
        ig_txt = f"inst_gain={inst_gain:+.2f} dB" if isinstance(inst_gain, (int, float)) else ""
        sep_resamp = (
            f"sinc {src_sr}->44100->32000 Hz [2x resample]"
            if src_sr and int(src_sr) != 44100
            else "sinc 44100->32000 Hz [1x resample]"
        )
        report.add_edge(
            TransformEdge(
                edge_id=f"sep:{slug}",
                kind="stem_separation",
                sources=[raw_id],
                targets=[voc_id, inst_id],
                code=f"bench/_lib/audio_prep.py::separate_full_track_44k ({arch_s}: {ckpt_s}) -> apply_dc_and_gain -> {sep_resamp}",
                params=f"1->2 split (vocals + exact inst=mix-vocals{res_txt}); {vg_txt}, {ig_txt}",
            )
        )
        anchors["vocals"] = voc_id
        anchors["inst"] = inst_id

        if isinstance(voc_gain, (int, float)) and voc_gain >= LARGE_GAIN_BOOST_DB:
            clamped = " [HIT +16 dB CLAMP]" if abs(voc_gain - float(cond.get("max_gain_db", 16.0))) < 0.05 else ""
            report.add_flag(
                "WARN",
                "large_prep_gain_boost",
                f"{slug} (vocals)",
                f"prep_audio boosted separated vocals by {voc_gain:+.2f} dB{clamped} "
                f"({voc_cond.get('active_rms_dbfs')} -> {voc_cond.get('conditioned_active_rms_dbfs')} dBFS); "
                "amplifies RoFormer masking residue and codec artifacts.",
            )
        if isinstance(voc_cond.get("conditioned_peak_dbfs"), (int, float)) and voc_cond["conditioned_peak_dbfs"] > 0.0:
            report.add_flag(
                "INFO",
                "master_peak_over_unity",
                f"{slug} (vocals_32k)",
                f"Conditioned vocal master peaks at {voc_cond['conditioned_peak_dbfs']:+.2f} dBFS under p{voc_cond.get('peak_percentile')} budget "
                "(export_h3_slice scales each exported slice linearly to <= 0.95 peak).",
            )

    for wkey, win_id in raw_win_nodes.items():
        anchors[f"raw_win:{wkey[0]:.3f}+{wkey[1]:.3f}"] = win_id
    return anchors


def build_cover_pack_lineage(
    report: LineageReport,
    manifest_path: Path,
    *,
    only_slice_names: set[str] | None = None,
    extra_cache: Path | None = None,
    reprobe_raw_windows: bool = True,
) -> dict[str, str]:
    """Trace a `prep_audio.py cover-pack` manifest: raw sources -> RoFormer stems -> slices."""
    m = json.loads(manifest_path.read_text())
    pack_dir = manifest_path.parent
    report.context["cover_pack"] = {
        "job": m.get("job"),
        "manifest": scrub_path(manifest_path),
        "ref1_stem": m.get("ref1_stem"),
        "applied_pitch_shift_st": m.get("applied_pitch_shift_st"),
        "key_alignment": m.get("key_alignment"),
        "window_chroma_alignment": m.get("window_chroma_alignment"),
        "tempo_advisory": m.get("tempo_advisory"),
        "source_track": m.get("source_track"),
        "target_track": m.get("target_track"),
    }

    slices_dict: dict[str, Any] = m.get("slices") or {}
    src_track = m.get("source_track") or {}
    tgt_track = m.get("target_track") or {}
    src_slug = str(src_track.get("slug") or "")
    tgt_slug = str(tgt_track.get("slug") or "")

    src_windows: list[tuple[str, float, float, str]] = []
    tgt_windows: list[tuple[str, float, float, str]] = []
    selected_slices: list[tuple[str, dict[str, Any]]] = []
    for skey, sinfo in slices_dict.items():
        if not isinstance(sinfo, dict):
            continue
        sname = str(sinfo.get("name") or "")
        if only_slice_names and sname not in only_slice_names:
            continue
        selected_slices.append((skey, sinfo))
        stem = str(sinfo.get("stem") or "mix")
        st_s = float(sinfo.get("start_s", 0.0))
        dur_s = float(sinfo.get("duration_s", 0.0))
        role = str(sinfo.get("role") or "ref_audio_1")
        is_target = skey.startswith("ref1") or skey.startswith("tgt") or (tgt_slug and tgt_slug in sname)
        if is_target:
            tgt_windows.append((stem, st_s, dur_s, role))
        else:
            src_windows.append((stem, st_s, dur_s, role))

    extra_in = [pack_dir.parent]
    tgt_anchors: dict[str, str] = {}
    src_anchors: dict[str, str] = {}
    if tgt_slug:
        tgt_anchors = build_track_prep_lineage(
            report,
            track_role="target",
            slug=tgt_slug,
            sha256=tgt_track.get("sha256"),
            key_info=tgt_track.get("key"),
            bpm=tgt_track.get("bpm"),
            extra_cache=extra_cache,
            extra_input_dirs=extra_in,
            needed_windows=tgt_windows,
            reprobe_raw_windows=reprobe_raw_windows,
        )
    if src_slug and src_slug != tgt_slug:
        src_anchors = build_track_prep_lineage(
            report,
            track_role="source",
            slug=src_slug,
            sha256=src_track.get("sha256"),
            key_info=src_track.get("key"),
            bpm=src_track.get("bpm"),
            extra_cache=extra_cache,
            extra_input_dirs=extra_in,
            needed_windows=src_windows,
            reprobe_raw_windows=reprobe_raw_windows,
        )
    elif src_slug:
        src_anchors = tgt_anchors

    slice_map: dict[str, str] = {}
    seen_files: dict[str, str] = {}
    for skey, sinfo in selected_slices:
        sname = str(sinfo.get("name") or skey)
        if sname in seen_files:
            slice_map[sname] = seen_files[sname]
            continue
        sp = pack_dir / sname
        if not sp.is_file():
            sp_exp = expand_scrubbed_path(sinfo.get("file"))
            if sp_exp is not None:
                sp = sp_exp

        role = str(sinfo.get("role") or "ref_audio_1")
        stem = str(sinfo.get("stem") or "mix")
        st_s = float(sinfo.get("start_s", 0.0))
        dur_s = float(sinfo.get("duration_s", 0.0))
        shift_st = float(sinfo.get("pitch_shift_st", 0.0) or 0.0)
        rms_match = float(sinfo.get("rms_match_gain_db", 0.0) or 0.0)
        shelf_hz = float(sinfo.get("melody_high_shelf_hz", 0.0) or 0.0)

        node_id = f"slice:{sname}"
        stream = probe_stream_details(sp) if sp.is_file() else {}
        metrics = measure_audio_metrics(sp, role=role, stream=stream) if sp.is_file() else {}
        report.add_node(
            AudioNode(
                node_id=node_id,
                stage="prepared_slice",
                role=role,
                label=sname,
                path=scrub_path(sp),
                exists=sp.is_file(),
                window_start_s=st_s,
                window_dur_s=dur_s,
                stream=stream,
                metrics=metrics,
                extra={
                    "slice_key": skey,
                    "stem": stem,
                    "pitch_shift_st": shift_st,
                    "rms_match_gain_db": rms_match,
                    "melody_high_shelf_hz": shelf_hz,
                    "audio_tokens_40hz": sinfo.get("audio_tokens_40hz"),
                },
            )
        )
        slice_map[sname] = node_id
        seen_files[sname] = node_id

        is_target = skey.startswith("ref1") or skey.startswith("tgt") or (tgt_slug and tgt_slug in sname)
        anchors = tgt_anchors if is_target else src_anchors
        parent_id = anchors.get(stem) or anchors.get(f"raw_win:{st_s:.3f}+{dur_s:.3f}") or anchors.get("raw")
        raw_win_id = anchors.get(f"raw_win:{st_s:.3f}+{dur_s:.3f}")

        params_parts = [f"stem={stem}", f"slice={st_s:.3f}+{dur_s:.3f}s", "32k pcm_f32le", "fade=15ms", "peak<=0.95"]
        code_str = "bench/_lib/audio_prep.py::export_h3_slice"
        if abs(shift_st) > 1e-6:
            params_parts.append(f"rubberband pitch={shift_st:+.1f}st (formant=preserved, rms_match={rms_match:+.2f} dB)")
            code_str += " + ffmpeg rubberband"
        if shelf_hz > 0:
            params_parts.append(f"high_shelf={shelf_hz:.0f}Hz ({sinfo.get('melody_high_shelf_db', -9.0)} dB)")
        if stem in ("vocals", "inst") and stem not in anchors:
            raw_sr = report.nodes[anchors["raw"]].stream.get("sample_rate") if "raw" in anchors and anchors["raw"] in report.nodes else None
            rpath = f" ({raw_sr}->44100->32000 Hz [2x sinc])" if raw_sr and int(raw_sr) != 44100 else " (44100->32000 Hz [1x sinc])"
            code_str = f"bench/_lib/audio_prep.py::separate_full_track_44k (RoFormer){rpath} -> export_h3_slice [prep cache absent]"
        elif stem in ("vocals", "inst") and "raw" in anchors and anchors["raw"] in report.nodes:
            raw_sr = report.nodes[anchors["raw"]].stream.get("sample_rate")
            if raw_sr and int(raw_sr) != 44100:
                params_parts.append(f"stem_resample={raw_sr}->44100->32000 Hz [2x sinc]")

        if role == "ref_audio_3" and stem == "inst" and "raw" in anchors and anchors["raw"] in report.nodes:
            rs = report.nodes[anchors["raw"]].stream
            rc = str(rs.get("codec") or "").lower()
            rbr = rs.get("bit_rate_kbps")
            if rc in LOSSY_CODECS and isinstance(rbr, (int, float)) and rbr < LOW_BITRATE_KBPS:
                report.add_flag(
                    "WARN",
                    "roformer_inst_bed_from_lossy_source",
                    f"{role} ({sname})",
                    f"Persistent 0->100% <Audio 3> bed is a RoFormer residual (mix - vocals) from {rc.upper()} {rbr:.0f} kbps; "
                    "vocal-carve ghosting/phasiness stays live all the way to sigma=0.",
                )

        if not ar.is_five_clock_aligned(st_s):
            report.add_flag("WARN", "off_five_clock_start", f"{role} ({sname})", f"Slice start_s={st_s} is off H3's 0.250 s five-clock grid.")
        if role in ("ref_audio_1", "ref_audio_3") and not ar.is_five_clock_aligned(dur_s):
            report.add_flag("WARN", "off_five_clock_duration", f"{role} ({sname})", f"Slice duration_s={dur_s} is off H3's 0.250 s five-clock grid.")

        deltas: dict[str, dict[str, float]] = {}
        ref_parent_for_delta = raw_win_id or parent_id
        delta_base = "vs raw win" if (raw_win_id and raw_win_id != parent_id) else ""
        if ref_parent_for_delta and ref_parent_for_delta in report.nodes:
            d = compute_metric_deltas(report.nodes[ref_parent_for_delta].metrics, metrics)
            if d:
                deltas[node_id] = d

        if parent_id:
            report.add_edge(
                TransformEdge(
                    edge_id=f"export:{sname}",
                    kind="slice_export",
                    sources=[parent_id],
                    targets=[node_id],
                    code=code_str,
                    params=", ".join(params_parts),
                    deltas=deltas,
                    delta_baseline=delta_base,
                )
            )

        if metrics:
            if metrics.get("verdict") in ("WARN", "FAIL"):
                for hf in metrics.get("health_findings") or []:
                    report.add_flag(hf["level"], hf["code"], f"{role} ({sname})", hf["message"])

            honk = metrics.get("honk_1_3k_vs_3_8k_db")
            if isinstance(honk, (int, float)) and honk >= HONK_EXCESS_DB and role in ("ref_audio_1", "ref_audio_3"):
                report.add_flag(
                    "WARN",
                    "honk_excess",
                    f"{role} ({sname})",
                    f"1-3 kHz minus 3-8 kHz honk is {honk:+.2f} dB (>= +{HONK_EXCESS_DB:.1f} dB); risks boxy midrange.",
                )

            if raw_win_id and raw_win_id in report.nodes:
                rm = report.nodes[raw_win_id].metrics
                d_flat = compute_metric_deltas(rm, metrics).get("d_flatness")
                d_honk = compute_metric_deltas(rm, metrics).get("d_honk_db")
                if (
                    stem == "vocals"
                    and isinstance(d_flat, (int, float))
                    and d_flat <= -ROFORMER_FLATNESS_DROP_WARN
                    and isinstance(metrics.get("flatness_1k_4k"), (int, float))
                    and float(metrics["flatness_1k_4k"]) <= ROFORMER_FLATNESS_BOXY_CEILING
                ):
                    report.add_flag(
                        "WARN",
                        "roformer_flatness_drop",
                        f"{role} ({sname})",
                        f"RoFormer vocal separation dropped 1-4 kHz flatness by {d_flat:+.3f} "
                        f"({rm.get('flatness_1k_4k')} raw -> {metrics.get('flatness_1k_4k')} separated, <= {ROFORMER_FLATNESS_BOXY_CEILING}) "
                        f"on the exact same [{st_s:.2f}+{dur_s:.2f}s] window.",
                    )
                if stem in ("vocals", "inst") and isinstance(d_honk, (int, float)) and d_honk >= HONK_LIFT_WARN_DB:
                    report.add_flag(
                        "WARN",
                        "roformer_honk_lift",
                        f"{role} ({sname})",
                        f"Stem separation lifted 1-3k/3-8k honk by {d_honk:+.2f} dB ({rm.get('honk_1_3k_vs_3_8k_db')} -> {metrics.get('honk_1_3k_vs_3_8k_db')} dB).",
                    )

    ka = m.get("key_alignment") or {}
    wca = m.get("window_chroma_alignment") or {}
    ta = m.get("tempo_advisory") or {}
    ka_rec = ka.get("recommended_st")
    wca_rec = wca.get("recommended_st")
    if ka_rec is not None and wca_rec is not None and int(ka_rec) != int(wca_rec):
        report.add_flag(
            "WARN",
            "key_vs_chroma_shift_disagreement",
            str(m.get("job") or pack_dir.name),
            f"Global key_alignment ({ka.get('source_key')} -> {ka.get('target_key')}) recommends {ka_rec:+d} st, "
            f"but window_chroma_alignment recommends {wca_rec:+d} st (applied={m.get('applied_pitch_shift_st')} st); "
            f"verify by ear against src_window_top_notes={wca.get('src_window_top_notes')}.",
        )
    direct_st = ka.get("direct_tonic_st")
    if isinstance(direct_st, int) and abs(direct_st) >= 5:
        report.add_flag(
            "WARN",
            "large_key_distance",
            str(m.get("job") or pack_dir.name),
            f"Source ({ka.get('source_key')}) and target ({ka.get('target_key')}) sit {direct_st:+d} semitones apart "
            "(high off-key pull between <Audio 1> and <Audio 2>/<Audio 3>).",
        )
    ratio = ta.get("ratio_tgt_over_src")
    if isinstance(ratio, (int, float)) and (ratio < 0.80 or ratio > 1.25):
        report.add_flag(
            "WARN",
            "tempo_ratio_mismatch",
            str(m.get("job") or pack_dir.name),
            f"Target BPM ({ta.get('tgt_bpm')}) is {ratio:.2f}x source BPM ({ta.get('src_bpm')}); risks groove/cadence pull.",
        )

    # Catch ad-hoc exported slices sitting inside the cover-pack dir that were not listed in manifest["slices"]
    if only_slice_names:
        for fname in sorted(only_slice_names):
            if fname in slice_map:
                continue
            sp = pack_dir / fname
            if not sp.is_file():
                continue
            mat = SLICE_FILENAME_RE.match(fname)
            if not mat:
                continue
            prefix, fslug, fstem, st_str, dur_tok, shift_tok = mat.groups()
            st_s = float(st_str)
            dur_s = (int(dur_tok[:-1]) / float(ar.VIDEO_FPS)) if dur_tok.endswith("f") else float(dur_tok[:-1])
            shift_st = 0.0
            if shift_tok and shift_tok != "0st":
                sign = -1.0 if shift_tok.startswith("m") else 1.0
                shift_st = sign * float(shift_tok[1:-2])
            inferred_role = "ref_audio_1" if prefix == "ref1" else ("ref_audio_3" if fstem == "inst" else "ref_audio_2")
            is_target = prefix in ("ref1", "tgt") or (tgt_slug and fslug in tgt_slug)
            track_slug = tgt_slug if is_target else src_slug
            anchors = tgt_anchors if is_target else src_anchors

            raw_win_id: str | None = None
            raw_id = anchors.get("raw")
            if reprobe_raw_windows and raw_id and raw_id in report.nodes:
                raw_p = expand_scrubbed_path(report.nodes[raw_id].path)
                if raw_p is not None and raw_p.is_file():
                    wkey = f"raw_win:{st_s:.3f}+{dur_s:.3f}"
                    if wkey in anchors:
                        raw_win_id = anchors[wkey]
                    else:
                        raw_win_id = f"raw_win:{track_slug}:{st_s:.3f}+{dur_s:.3f}s"
                        wm = measure_audio_metrics(
                            raw_p,
                            role=inferred_role,
                            start_s=st_s,
                            duration_s=dur_s,
                            stream=report.nodes[raw_id].stream,
                        )
                        report.add_node(
                            AudioNode(
                                node_id=raw_win_id,
                                stage="raw_window",
                                role=f"raw_win ({inferred_role})",
                                label=f"{raw_p.name} [{st_s:.2f}+{dur_s:.2f}s]",
                                path=scrub_path(raw_p),
                                exists=True,
                                window_start_s=st_s,
                                window_dur_s=dur_s,
                                stream=report.nodes[raw_id].stream,
                                metrics=wm,
                                extra={"slug": track_slug, "parent_raw": raw_id},
                            )
                        )
                        anchors[wkey] = raw_win_id

            node_id = f"slice:{fname}"
            sp_stream = probe_stream_details(sp)
            metrics = measure_audio_metrics(sp, role=inferred_role, stream=sp_stream)
            report.add_node(
                AudioNode(
                    node_id=node_id,
                    stage="prepared_slice",
                    role=inferred_role,
                    label=fname,
                    path=scrub_path(sp),
                    exists=True,
                    window_start_s=st_s,
                    window_dur_s=dur_s,
                    stream=sp_stream,
                    metrics=metrics,
                    extra={"stem": fstem, "pitch_shift_st": shift_st, "inferred_from_filename": True},
                )
            )
            slice_map[fname] = node_id
            parent_id = anchors.get(fstem) or raw_win_id or raw_id
            raw_sr = report.nodes[raw_id].stream.get("sample_rate") if raw_id and raw_id in report.nodes else None
            rpath = f" ({raw_sr}->44100->32000 Hz [2x sinc])" if raw_sr and int(raw_sr) != 44100 else " (44100->32000 Hz [1x sinc])"
            code_str = f"bench/_lib/audio_prep.py::separate_full_track_44k (RoFormer){rpath} -> export_h3_slice [filename-inferred; absent from manifest.slices]"
            if abs(shift_st) > 1e-6:
                code_str += " + ffmpeg rubberband"
            params = f"stem={fstem}, slice={st_s:.3f}+{dur_s:.3f}s, 32k pcm_f32le" + (
                f", rubberband pitch={shift_st:+.1f}st" if abs(shift_st) > 1e-6 else ""
            )
            deltas: dict[str, dict[str, float]] = {}
            ref_parent = raw_win_id or parent_id
            delta_base = "vs raw win" if (raw_win_id and raw_win_id != parent_id) else ""
            if ref_parent and ref_parent in report.nodes:
                d = compute_metric_deltas(report.nodes[ref_parent].metrics, metrics)
                if d:
                    deltas[node_id] = d
            if parent_id:
                report.add_edge(
                    TransformEdge(
                        edge_id=f"export:{fname}",
                        kind="slice_export",
                        sources=[parent_id],
                        targets=[node_id],
                        code=code_str,
                        params=params,
                        deltas=deltas,
                        delta_baseline=delta_base,
                    )
                )

    return slice_map

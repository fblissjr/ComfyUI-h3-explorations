"""ComfyUI API graph, job output, standalone media file, and top-level lineage builders."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h3_audio_rules as ar
import preflight_audio as pa

from .models import (
    AudioNode,
    BIGVGAN_SAT_0998_WARN,
    BIGVGAN_SAT_099_WARN,
    LineageReport,
    SIBLING_RMS_SPREAD_WARN_DB,
    TransformEdge,
)
from .prep_trace import build_cover_pack_lineage, build_track_prep_lineage
from .probe import (
    compute_metric_deltas,
    expand_scrubbed_path,
    find_cover_packs_for_sha,
    measure_audio_metrics,
    probe_stream_details,
    scrub_path,
    sha256_file,
)


def _is_effective_trim(
    *,
    has_trim: bool,
    start_s: float,
    dur_s: float | None,
    file_dur_s: float | None,
    is_cover_pack_slice: bool,
) -> bool:
    """True when `TrimAudioDuration` actually cuts a sub-window rather than a no-op full-file pass-through."""
    if not has_trim:
        return False
    if start_s > 1e-4:
        return True
    if dur_s is not None and isinstance(file_dur_s, (int, float)) and abs(float(dur_s) - float(file_dur_s)) > 0.05:
        return True
    # For non-cover-pack raw inputs with an explicit trim duration, preserve the trim edge even if start_s == 0
    return (not is_cover_pack_slice) and (dur_s is not None)


def walk_graph_audio_nodes(graph: dict[str, Any]) -> dict[str, Any]:
    """Extract all audio input chains, router settings, Sol settings, sampler steps, and decode nodes."""
    inputs: list[dict[str, Any]] = []
    ref_audio_links: list[tuple[str, Any]] = []
    for nid, node in sorted(graph.items()):
        if not isinstance(node, dict):
            continue
        cls = str(node.get("class_type") or "")
        ins = node.get("inputs") or {}
        if cls == "MiniMaxH3AppendRefAudio":
            ref_audio_links.append((nid, ins.get("audio")))
        elif cls in ("MiniMaxH3FreezeAudio", "MiniMaxH3FreezeAudioWindow", "MiniMaxH3FreezeAudioChannel"):
            chain = pa._trace_audio_chain(graph, ins.get("audio"))
            chain["consumer"] = cls
            chain["consumer_id"] = nid
            chain["role"] = "freeze_audio"
            chain["consumer_inputs"] = {
                k: v for k, v in ins.items()
                if k in ("start_seconds", "audio_mask", "frozen_channel", "gain_db", "mono_mix", "level")
            }
            inputs.append(chain)

    ordered_refs: list[tuple[str, Any]] = []
    enc_node = next(
        (n for n in graph.values() if isinstance(n, dict) and n.get("class_type") in ("MiniMaxH3EncodeReferences", "MiniMaxH3ReferenceConditioning")),
        None,
    )
    if enc_node is not None:
        cur = pa._as_link((enc_node.get("inputs") or {}).get("references"))
        rev: list[tuple[str, Any]] = []
        seen: set[str] = set()
        while cur is not None and cur[0] not in seen:
            seen.add(cur[0])
            n = graph.get(cur[0])
            if not isinstance(n, dict):
                break
            if n.get("class_type") == "MiniMaxH3AppendRefAudio":
                rev.append((cur[0], (n.get("inputs") or {}).get("audio")))
            cur = pa._as_link((n.get("inputs") or {}).get("references"))
        ordered_refs = list(reversed(rev))
    else:
        ordered_refs = ref_audio_links

    for idx, (nid, aud_link) in enumerate(ordered_refs, start=1):
        chain = pa._trace_audio_chain(graph, aud_link)
        chain["consumer"] = "MiniMaxH3AppendRefAudio"
        chain["consumer_id"] = nid
        chain["role"] = f"ref_audio_{idx}"
        chain["consumer_inputs"] = {}
        inputs.append(chain)

    router = None
    sol = None
    sched = None
    decode = None
    unfreeze = None
    split_step = None
    for nid, node in sorted(graph.items()):
        if not isinstance(node, dict):
            continue
        cls = str(node.get("class_type") or "")
        ins = node.get("inputs") or {}
        if cls == "MiniMaxH3AudioRefRouter":
            gains = (
                float(ins.get("melody_gain_early", 1.0)),
                float(ins.get("melody_gain_late", 1.0)),
                float(ins.get("timbre_gain_early", 1.0)),
                float(ins.get("timbre_gain_late", 1.0)),
            )
            router = {
                "node_id": nid,
                "melody_source": ins.get("melody_source", "ref_audio_2"),
                "split_block": ins.get("split_block", 38),
                "gains": gains,
                "melody_end_percent": ins.get("melody_end_percent"),
                "end_percent": ins.get("end_percent"),
                "melody_clean_level": ins.get("melody_clean_level", 1.0),
                "any_non_identity_gain": any(abs(g - 1.0) > 1e-4 for g in gains),
            }
        elif cls == "MiniMaxH3Sol":
            sol = {
                "node_id": nid,
                "start_percent": ins.get("start_percent"),
                "end_percent": ins.get("end_percent"),
                "dense_blocks": ins.get("dense_blocks"),
                "audio_rows": ins.get("rows.audio_rows"),
                "reference_rows": ins.get("rows.reference_rows"),
            }
        elif cls in ("BasicScheduler", "MiniMaxH3Scheduler"):
            sched = {
                "class_type": cls,
                "steps": ins.get("steps"),
                "scheduler": ins.get("scheduler"),
                "denoise": ins.get("denoise"),
            }
        elif cls in ("MiniMaxH3DecodeAudio", "VAEDecodeAudio"):
            decode = {
                "class_type": cls,
                "level": ins.get("level", "stock_std5_crush" if cls == "VAEDecodeAudio" else "raw"),
            }
        elif cls == "MiniMaxH3UnfreezeAudioChannel":
            unfreeze = {
                "node_id": nid,
                "channel": ins.get("channel", "from_mask"),
                "noise_seed": ins.get("noise_seed"),
            }
        elif cls == "SplitSigmas":
            split_step = ins.get("step")

    if unfreeze is not None and split_step is not None:
        unfreeze["step"] = split_step

    return {
        "length": pa._find_target_length(graph),
        "inputs": inputs,
        "router": router,
        "sol": sol,
        "scheduler": sched,
        "decode": decode,
        "unfreeze": unfreeze,
    }


def build_lineage_for_job_dir(
    job_dir: Path,
    *,
    extra_cache: Path | None = None,
    reprobe_raw_windows: bool = True,
) -> LineageReport:
    report = LineageReport(target=scrub_path(job_dir) or str(job_dir), mode="job_dir")

    acm_path = job_dir / "audio_chain_manifest.json"
    acm = json.loads(acm_path.read_text()) if acm_path.is_file() else {}
    p1_path = job_dir / "pass1_graph.json"
    p2_path = job_dir / "pass2_graph.json"
    if not p2_path.is_file():
        for alt_name in ("dual_channel_graph.json", "1pass_graph.json"):
            cand = job_dir / alt_name
            if cand.is_file():
                p2_path = cand
                break
    p1_graph = json.loads(p1_path.read_text()) if p1_path.is_file() else None
    p2_graph = json.loads(p2_path.read_text()) if p2_path.is_file() else None

    p1_info = walk_graph_audio_nodes(p1_graph) if p1_graph else None
    p2_info = walk_graph_audio_nodes(p2_graph) if p2_graph else None

    used_files: set[str] = set()
    cover_pack_manifest: Path | None = None
    if acm.get("cover_pack"):
        cp = expand_scrubbed_path(acm["cover_pack"])
        if cp is not None and cp.is_file():
            cover_pack_manifest = cp

    for ginfo in (p1_info, p2_info):
        if not ginfo:
            continue
        for ch in ginfo["inputs"]:
            sname = ch.get("source_name")
            if sname:
                p = pa.resolve_media_path(sname)
                used_files.add(p.name if p else Path(sname).name)
                if cover_pack_manifest is None and p is not None and (p.parent / "manifest.json").is_file():
                    cover_pack_manifest = p.parent / "manifest.json"

    slice_map: dict[str, str] = {}
    if cover_pack_manifest is not None:
        slice_map = build_cover_pack_lineage(
            report,
            cover_pack_manifest,
            only_slice_names=used_files or None,
            extra_cache=extra_cache,
            reprobe_raw_windows=reprobe_raw_windows,
        )

    pass2_refs: list[tuple[str, str]] = []
    pass2_ref_rms: list[tuple[str, float]] = []
    for pass_name, ginfo in (("pass1", p1_info), ("pass2", p2_info)):
        if not ginfo:
            continue
        for ch in ginfo["inputs"]:
            src_spec = str(ch.get("source_name") or "")
            p = pa.resolve_media_path(src_spec) if src_spec else None
            fname = p.name if p else Path(src_spec).name
            role = str(ch["role"])
            cins = ch.get("consumer_inputs") or {}
            vol_db = float(ch.get("volume_db") or 0.0)
            if role == "freeze_audio" and cins.get("gain_db") is not None:
                vol_db += float(cins["gain_db"])
            st_s = float(ch.get("start_s") or 0.0)
            if role == "freeze_audio" and cins.get("start_seconds") is not None and st_s == 0.0:
                st_s = float(cins["start_seconds"])
            dur_s = ch.get("trim_duration_s")
            if role == "freeze_audio" and dur_s is None and isinstance(ginfo.get("length"), int):
                dur_s = round(ginfo["length"] / float(ar.VIDEO_FPS), 4)
            has_trim = bool(ch.get("has_trim")) or (role == "freeze_audio" and (st_s > 0.0 or dur_s is not None))

            p_stream = probe_stream_details(p) if (p and p.is_file()) else {}
            parent_id = slice_map.get(fname)
            is_cover_slice = parent_id is not None
            effective_trim = _is_effective_trim(
                has_trim=has_trim,
                start_s=st_s,
                dur_s=dur_s,
                file_dur_s=p_stream.get("duration_s"),
                is_cover_pack_slice=is_cover_slice,
            )

            if parent_id is None and p is not None:
                parent_id = f"raw:{p.stem}"
                # Keep raw node file-level when a real TrimAudioDuration edge will carry the sub-window metrics
                raw_m = {} if effective_trim else measure_audio_metrics(p, role=role, start_s=st_s, duration_s=dur_s, stream=p_stream)
                report.add_node(
                    AudioNode(
                        node_id=parent_id,
                        stage="raw_source",
                        role=f"raw_{role}",
                        label=p.name,
                        path=scrub_path(p),
                        exists=True,
                        stream=p_stream,
                        metrics=raw_m,
                    )
                )

            needs_graph_node = (
                (abs(vol_db) > 1e-6)
                or effective_trim
                or (parent_id is None)
                or (pass_name == "pass1" and role == "freeze_audio")
            )
            if needs_graph_node:
                gid = f"graph:{pass_name}:{role}"
                gm = measure_audio_metrics(p, role=role, start_s=st_s, duration_s=dur_s, volume_db=vol_db, stream=p_stream) if p else {}
                label_parts: list[str] = []
                if effective_trim:
                    dur_lbl = f"+{dur_s:.2f}s" if isinstance(dur_s, (int, float)) else "+end"
                    label_parts.append(f"{st_s:.2f}{dur_lbl}")
                if vol_db:
                    label_parts.append(f"{vol_db:+.0f} dB")
                if not label_parts:
                    label_parts.append(pass_name)
                report.add_node(
                    AudioNode(
                        node_id=gid,
                        stage="graph_input",
                        role=f"{pass_name}:{role}" if pass_name == "pass1" else role,
                        label=f"{fname} [{' '.join(label_parts)}]",
                        path=scrub_path(p),
                        exists=bool(p and p.is_file()),
                        window_start_s=st_s if (effective_trim or st_s > 0) else None,
                        window_dur_s=dur_s if effective_trim else None,
                        stream=p_stream,
                        metrics=gm,
                        extra={"consumer": ch.get("consumer"), "volume_db": vol_db, "has_trim": effective_trim, **ch.get("consumer_inputs", {})},
                    )
                )
                if parent_id:
                    t_parts = ["LoadAudio(f32_pcm)"]
                    if effective_trim:
                        t_parts.append(f"TrimAudioDuration({st_s:.3f}s, dur={dur_s}s)")
                    if vol_db:
                        t_parts.append(f"AudioAdjustVolume({vol_db:+.0f} dB)")
                    t_parts.append(str(ch.get("consumer")))
                    report.add_edge(
                        TransformEdge(
                            edge_id=f"load:{pass_name}:{role}",
                            kind="graph_load",
                            sources=[parent_id],
                            targets=[gid],
                            code="comfy_extras/nodes_audio.py::LoadAudio -> "
                            + ("TrimAudioDuration -> " if effective_trim else "")
                            + str(ch.get("consumer")),
                            params=" -> ".join(t_parts),
                        )
                    )
                used_nid = gid
            else:
                used_nid = parent_id

            if pass_name == "pass2" and used_nid:
                if role.startswith("ref_audio_") and report.nodes[used_nid].role == "freeze_audio":
                    report.nodes[used_nid].extra.setdefault("manifest_role", "freeze_audio")
                    report.nodes[used_nid].role = role
                pass2_refs.append((role, used_nid))
                rms_v = report.nodes[used_nid].metrics.get("rms_dbfs")
                if isinstance(rms_v, (int, float)):
                    pass2_ref_rms.append((role, float(rms_v)))

    pass2_input_node_ids = [nid for _r, nid in pass2_refs]

    if "cover_pack" in report.context:
        ref2_nid = next((nid for r, nid in pass2_refs if r == "ref_audio_2"), None)
        if ref2_nid and ref2_nid in report.nodes:
            actual_st = report.nodes[ref2_nid].extra.get("pitch_shift_st")
            if isinstance(actual_st, (int, float)):
                cp_ctx = report.context["cover_pack"]
                cp_ctx["actual_applied_pitch_shift_st"] = float(actual_st)
                man_st = cp_ctx.get("applied_pitch_shift_st")
                if isinstance(man_st, (int, float)) and abs(float(actual_st) - float(man_st)) > 1e-6:
                    for fl in report.flags:
                        if fl.code == "key_vs_chroma_shift_disagreement":
                            fl.message = fl.message.replace(
                                f"(applied={man_st} st)",
                                f"(actual job applied={actual_st:+.1f} st; pack manifest={man_st} st)",
                            )

    if len(pass2_ref_rms) >= 2:
        vals = [v for _, v in pass2_ref_rms]
        spread = max(vals) - min(vals)
        if spread > SIBLING_RMS_SPREAD_WARN_DB:
            detail = ", ".join(f"{r}={v:.1f} dBFS" for r, v in pass2_ref_rms)
            report.add_flag(
                "WARN",
                "sibling_rms_mismatch",
                "Pass-2 <Audio N> refs",
                f"RMS spread across sibling audio refs is {spread:.1f} dB (> {SIBLING_RMS_SPREAD_WARN_DB:.1f} dB; h3_audio_rules.md recommends ~1-2 dB): {detail}.",
            )

    if p2_info is not None:
        p2_len = p2_info.get("length")
        if isinstance(p2_len, int) and not ar.is_dual_clock(p2_len):
            report.add_flag(
                "FAIL",
                "off_dual_clock_length",
                f"pass2 length={p2_len}",
                f"Pass-2 length {p2_len}f is not on H3's 39 + 51m dual-clock grid {ar.DUAL_CLOCK_FRAMES}.",
            )
        ref_durs: list[tuple[str, float]] = []
        for p2_role, nid in pass2_refs:
            nd = report.nodes[nid]
            if p2_role.startswith("ref_audio_"):
                d_val = nd.window_dur_s or nd.metrics.get("duration_s") or nd.stream.get("duration_s")
                if isinstance(d_val, (int, float)):
                    ref_durs.append((p2_role, float(d_val)))
        if len(ref_durs) > ar.REF2VA_MAX_AUDIO_CLIPS:
            report.add_flag(
                "FAIL",
                "ref2va_too_many_audio_clips",
                "Pass-2 <Audio N> refs",
                f"{len(ref_durs)} audio refs exceed official Ref2VA limit ({ar.REF2VA_MAX_AUDIO_CLIPS}).",
            )
        total_ref_s = sum(d for _, d in ref_durs)
        if total_ref_s > ar.REF2VA_MAX_AUDIO_SECONDS + 1e-3:
            report.add_flag(
                "FAIL",
                "ref2va_budget_exceeded",
                "Pass-2 <Audio N> refs",
                f"Aggregate <Audio N> duration {total_ref_s:.3f}s exceeds {ar.REF2VA_MAX_AUDIO_SECONDS:.1f}s Ref2VA budget.",
            )
        target_dur_s = (p2_len / float(ar.VIDEO_FPS)) if isinstance(p2_len, int) else None
        for rname, rd in ref_durs:
            if rd < ar.REF2VA_MIN_CLIP_SECONDS - 1e-3:
                report.add_flag("WARN", "ref_audio_under_2s", rname, f"{rname} duration {rd:.3f}s < 2.0s official Ref2VA minimum.")
            if target_dur_s is not None and rd > target_dur_s + 0.06:
                report.add_flag("WARN", "ref_audio_exceeds_target_dur", rname, f"{rname} duration {rd:.3f}s > target {target_dur_s:.3f}s (SGLang cap truncates).")
        report.context["ref2va_budget"] = {
            "length_frames": p2_len,
            "dual_clock_ok": ar.is_dual_clock(p2_len) if isinstance(p2_len, int) else None,
            "target_duration_s": round(target_dur_s, 4) if target_dur_s is not None else None,
            "clip_count": len(ref_durs),
            "total_ref_audio_s": round(total_ref_s, 3),
            "sibling_rms_spread_db": round(max(v for _, v in pass2_ref_rms) - min(v for _, v in pass2_ref_rms), 2)
            if len(pass2_ref_rms) >= 2
            else None,
        }

    report.context["job"] = {
        "mode": acm.get("mode") or ("2pass" if p2_graph else "1pass"),
        "pass1": {
            "length": p1_info["length"] if p1_info else None,
            "scheduler": p1_info["scheduler"] if p1_info else None,
            "sol": p1_info["sol"] if p1_info else None,
        } if p1_info else None,
        "pass2": {
            "length": p2_info["length"] if p2_info else None,
            "scheduler": p2_info["scheduler"] if p2_info else None,
            "sol": p2_info["sol"] if p2_info else None,
            "router": p2_info["router"] if p2_info else None,
            "unfreeze": p2_info.get("unfreeze") if p2_info else None,
            "decode": p2_info["decode"] if p2_info else None,
        } if p2_info else None,
    }

    flac_candidates = sorted(job_dir.glob("pass2_cover_audio_*.flac")) or sorted(job_dir.glob("cover_audio_*.flac")) or sorted(job_dir.glob("*.flac"))
    flac_path = flac_candidates[0] if flac_candidates else None
    mp4_path = job_dir / "cover_muxed.mp4"
    if not mp4_path.is_file():
        mp4_cands = sorted(job_dir.glob("cover_*-audio.mp4"))
        mp4_path = mp4_cands[0] if mp4_cands else mp4_path

    flac_id: str | None = None
    if flac_path and flac_path.is_file():
        flac_id = "out:pass2_flac"
        flac_stream = probe_stream_details(flac_path)
        fm = measure_audio_metrics(flac_path, role="output", stream=flac_stream)
        report.add_node(
            AudioNode(
                node_id=flac_id,
                stage="h3_output",
                role="output_flac",
                label=flac_path.name,
                path=scrub_path(flac_path),
                exists=True,
                stream=flac_stream,
                metrics=fm,
            )
        )
        p2_desc: list[str] = []
        if p2_info and p2_info.get("scheduler"):
            sc = p2_info["scheduler"]
            p2_desc.append(f"Base-{sc.get('steps')} {sc.get('scheduler')} denoise={sc.get('denoise')}")
        if p2_info and p2_info.get("router"):
            rt = p2_info["router"]
            g = rt["gains"]
            p2_desc.append(
                f"AudioRefRouter(gains={g}, drop@{rt.get('melody_end_percent')}, end={rt.get('end_percent')}, "
                f"route_active={rt.get('any_non_identity_gain')})"
            )
        if p2_info and p2_info.get("unfreeze"):
            uf = p2_info["unfreeze"]
            p2_desc.append(
                f"DualChannelUnfreeze(step={uf.get('step')}, ch={uf.get('channel')})"
            )
        if p2_info and p2_info.get("sol"):
            sl = p2_info["sol"]
            p2_desc.append(f"Sol(start={sl.get('start_percent')}, dense={sl.get('dense_blocks')}, aud={sl.get('audio_rows')})")
        else:
            p2_desc.append("Sol=OFF (dense)")
        if p2_info and p2_info.get("decode"):
            dec = p2_info["decode"]
            p2_desc.append(f"{dec['class_type']}(level={dec['level']})")
            if dec["class_type"] == "VAEDecodeAudio":
                report.add_flag(
                    "FAIL",
                    "stock_vaedecodeaudio_crush",
                    flac_path.name,
                    "Graph uses stock VAEDecodeAudio (std*5.0 loudness crush); switch to MiniMaxH3DecodeAudio.",
                )

        deltas_out: dict[str, dict[str, float]] = {}
        ref1_id = next((nid for r, nid in pass2_refs if r == "ref_audio_1"), None)
        if ref1_id:
            d = compute_metric_deltas(report.nodes[ref1_id].metrics, fm)
            if d:
                deltas_out[flac_id] = d
            if isinstance(d.get("d_crest_db"), (int, float)) and d["d_crest_db"] <= -2.5:
                report.add_flag(
                    "WARN",
                    "output_crest_drop",
                    flac_path.name,
                    f"Output crest dropped {d['d_crest_db']:+.2f} dB vs <Audio 1> "
                    f"({report.nodes[ref1_id].metrics.get('crest_db')} -> {fm.get('crest_db')} dB).",
                )

        if fm.get("verdict") in ("WARN", "FAIL"):
            for hf in fm.get("health_findings") or []:
                report.add_flag(hf["level"], f"out_{hf['code']}", flac_path.name, hf["message"])

        sat99 = int(fm.get("samples_ge_099") or 0)
        sat998 = int(fm.get("samples_ge_0998") or 0)
        if sat99 >= BIGVGAN_SAT_099_WARN or sat998 >= BIGVGAN_SAT_0998_WARN:
            report.add_flag(
                "WARN",
                "bigvgan_ceiling_saturation",
                flac_path.name,
                f"Output slams into BigVGAN [-1, 1] clamp / clip_guard wall: {sat99} samples >= 0.99 "
                f"({sat998} >= 0.998; clipped>=0.9999={fm.get('clipped', 0)}, peak={fm.get('peak_dbfs')} dBFS, rms={fm.get('rms_dbfs')} dBFS).",
            )

        report.add_edge(
            TransformEdge(
                edge_id="h3:pass2_synth",
                kind="h3_pass2",
                sources=pass2_input_node_ids or [],
                targets=[flac_id],
                code="reference_conditioning.py::_encode_ref_audio_aligned -> MiniMaxH3 DiT -> h3_audio_vae.py::MiniMaxH3DecodeAudio -> SaveAudio",
                params="; ".join(p2_desc),
                deltas=deltas_out,
                delta_baseline="vs <Audio 1>" if deltas_out else "",
            )
        )

    if mp4_path.is_file():
        mp4_id = "out:cover_muxed_mp4"
        mp4_stream = probe_stream_details(mp4_path)
        mm = measure_audio_metrics(mp4_path, role="output", stream=mp4_stream)
        report.add_node(
            AudioNode(
                node_id=mp4_id,
                stage="final_mux",
                role="final_mp4",
                label=mp4_path.name,
                path=scrub_path(mp4_path),
                exists=True,
                stream=mp4_stream,
                metrics=mm,
            )
        )
        if flac_id:
            d_mux = compute_metric_deltas(report.nodes[flac_id].metrics, mm)
            br_txt = f"{mp4_stream.get('bit_rate_kbps')} kbps" if mp4_stream.get("bit_rate_kbps") else "256k"
            report.add_edge(
                TransformEdge(
                    edge_id="mux:cover_mp4",
                    kind="ffmpeg_mux",
                    sources=[flac_id],
                    targets=[mp4_id],
                    code="bench/h3_cover.py::mux_cover_mp4",
                    params=f"ffmpeg -c:v copy -c:a {mp4_stream.get('codec', 'aac')} -b:a {br_txt} -movflags +faststart -shortest",
                    deltas={mp4_id: d_mux} if d_mux else {},
                )
            )
            if (mm.get("clipped") or 0) > (report.nodes[flac_id].metrics.get("clipped") or 0):
                report.add_flag(
                    "WARN",
                    "aac_mux_clipping",
                    mp4_path.name,
                    f"AAC mux introduced clipping ({report.nodes[flac_id].metrics.get('clipped')} in FLAC -> {mm.get('clipped')} in MP4).",
                )
            if isinstance(d_mux.get("d_air_db"), (int, float)) and abs(d_mux["d_air_db"]) > 1.0:
                report.add_flag(
                    "WARN",
                    "aac_mux_spectral_shift",
                    mp4_path.name,
                    f"AAC mux shifted 3-8 kHz air by {d_mux['d_air_db']:+.2f} dB vs FLAC.",
                )

    return report


def build_lineage_for_graph(
    graph_path: Path,
    *,
    extra_cache: Path | None = None,
    reprobe_raw_windows: bool = True,
) -> LineageReport:
    if (graph_path.parent / "audio_chain_manifest.json").is_file():
        rep = build_lineage_for_job_dir(graph_path.parent, extra_cache=extra_cache, reprobe_raw_windows=reprobe_raw_windows)
        rep.target = scrub_path(graph_path) or str(graph_path)
        return rep

    report = LineageReport(target=scrub_path(graph_path) or str(graph_path), mode="graph_json")
    graph = json.loads(graph_path.read_text())
    ginfo = walk_graph_audio_nodes(graph)
    report.context["graph"] = {
        "length": ginfo["length"],
        "scheduler": ginfo["scheduler"],
        "sol": ginfo["sol"],
        "router": ginfo["router"],
        "unfreeze": ginfo.get("unfreeze"),
        "decode": ginfo["decode"],
    }

    manifests: dict[Path, set[str]] = {}
    for ch in ginfo["inputs"]:
        p = pa.resolve_media_path(ch["source_name"]) if ch.get("source_name") else None
        if p is not None and (p.parent / "manifest.json").is_file():
            manifests.setdefault(p.parent / "manifest.json", set()).add(p.name)

    slice_map: dict[str, str] = {}
    for mp, names in manifests.items():
        slice_map.update(
            build_cover_pack_lineage(
                report,
                mp,
                only_slice_names=names,
                extra_cache=extra_cache,
                reprobe_raw_windows=reprobe_raw_windows,
            )
        )

    for ch in ginfo["inputs"]:
        src_spec = str(ch.get("source_name") or "")
        p = pa.resolve_media_path(src_spec) if src_spec else None
        fname = p.name if p else Path(src_spec).name
        role = str(ch["role"])
        st_s = float(ch.get("start_s") or 0.0)
        dur_s = ch.get("trim_duration_s")
        vol_db = float(ch.get("volume_db") or 0.0)
        has_trim = bool(ch.get("has_trim"))
        p_stream = probe_stream_details(p) if (p and p.is_file()) else {}

        parent_id = slice_map.get(fname)
        effective_trim = _is_effective_trim(
            has_trim=has_trim,
            start_s=st_s,
            dur_s=dur_s,
            file_dur_s=p_stream.get("duration_s"),
            is_cover_pack_slice=parent_id is not None,
        )
        if parent_id is None and p is not None and effective_trim:
            parent_id = f"raw:{p.stem}"
            report.add_node(
                AudioNode(
                    node_id=parent_id,
                    stage="raw_source",
                    role=f"raw_{role}",
                    label=p.name,
                    path=scrub_path(p),
                    exists=True,
                    stream=p_stream,
                )
            )

        gid = f"graph:{role}"
        gm = measure_audio_metrics(p, role=role, start_s=st_s, duration_s=dur_s, volume_db=vol_db, stream=p_stream) if p else {}
        report.add_node(
            AudioNode(
                node_id=gid,
                stage="graph_input",
                role=role,
                label=f"{fname} ({vol_db:+.0f} dB)" if vol_db else fname,
                path=scrub_path(p),
                exists=bool(p and p.is_file()),
                window_start_s=st_s if (effective_trim or st_s > 0) else None,
                window_dur_s=dur_s if effective_trim else None,
                stream=p_stream,
                metrics=gm,
                extra={"consumer": ch.get("consumer"), "volume_db": vol_db, "has_trim": effective_trim},
            )
        )
        if parent_id:
            report.add_edge(
                TransformEdge(
                    edge_id=f"graph_load:{role}",
                    kind="graph_load",
                    sources=[parent_id],
                    targets=[gid],
                    code="LoadAudio -> " + ("TrimAudioDuration -> " if effective_trim else "") + str(ch.get("consumer")),
                    params=f"start={st_s:.3f}s, dur={dur_s}s, vol={vol_db:+.0f} dB",
                )
            )
    return report


def build_lineage_for_file(
    media_path: Path,
    *,
    extra_cache: Path | None = None,
    reprobe_raw_windows: bool = True,
) -> LineageReport:
    parent = media_path.parent
    if (parent / "audio_chain_manifest.json").is_file() or (parent / "pass2_graph.json").is_file():
        rep = build_lineage_for_job_dir(parent, extra_cache=extra_cache, reprobe_raw_windows=reprobe_raw_windows)
        rep.target = scrub_path(media_path) or str(media_path)
        return rep
    if (parent / "manifest.json").is_file():
        rep = LineageReport(target=scrub_path(media_path) or str(media_path), mode="slice_in_cover_pack")
        build_cover_pack_lineage(
            rep,
            parent / "manifest.json",
            only_slice_names={media_path.name},
            extra_cache=extra_cache,
            reprobe_raw_windows=reprobe_raw_windows,
        )
        return rep
    if (parent / "track_analysis.json").is_file():
        ta = json.loads((parent / "track_analysis.json").read_text())
        rep = LineageReport(target=scrub_path(media_path) or str(media_path), mode="prep_master_file")
        build_track_prep_lineage(
            rep,
            track_role="track",
            slug=str(ta.get("slug") or parent.name),
            sha256=(ta.get("ingest") or {}).get("sha256"),
            hint_raw_path=(ta.get("ingest") or {}).get("source_path"),
            extra_cache=parent.parent,
            reprobe_raw_windows=False,
        )
        return rep

    rep = LineageReport(target=scrub_path(media_path) or str(media_path), mode="raw_media_file")
    digest = sha256_file(media_path)
    build_track_prep_lineage(
        rep,
        track_role="source",
        slug=media_path.stem,
        sha256=digest,
        hint_raw_path=str(media_path),
        extra_cache=extra_cache,
        extra_input_dirs=[media_path.parent],
        reprobe_raw_windows=False,
    )
    raw_id = f"raw:{media_path.stem}"
    st_info = rep.nodes[raw_id].stream
    dur = st_info.get("duration_s")
    if not rep.nodes[raw_id].metrics or "flatness_1k_4k" not in rep.nodes[raw_id].metrics:
        probe_dur = None if (isinstance(dur, (int, float)) and dur <= 30.0) else 15.0
        m = measure_audio_metrics(media_path, role="ref_audio_1", start_s=0.0, duration_s=probe_dur, stream=st_info)
        rep.nodes[raw_id].metrics.update(m)
        if probe_dur is not None:
            rep.nodes[raw_id].extra["metrics_sample_window"] = f"0.0+{probe_dur:.1f}s preview"

    packs = find_cover_packs_for_sha(digest, extra_input_dirs=[media_path.parent])
    if packs:
        rep.context["downstream_cover_packs"] = [scrub_path(p) for p in packs]
        for mp in packs:
            build_cover_pack_lineage(
                rep,
                mp,
                extra_cache=extra_cache,
                reprobe_raw_windows=reprobe_raw_windows,
            )
    return rep


def build_lineage(
    target_spec: str | Path,
    *,
    extra_cache: Path | None = None,
    reprobe_raw_windows: bool = True,
) -> LineageReport:
    p = expand_scrubbed_path(str(target_spec))
    if p is None or not p.exists():
        raise FileNotFoundError(f"Lineage target not found: {target_spec}")
    if p.is_dir():
        if (p / "audio_chain_manifest.json").is_file() or (p / "pass2_graph.json").is_file() or (p / "pass1_graph.json").is_file():
            return build_lineage_for_job_dir(p, extra_cache=extra_cache, reprobe_raw_windows=reprobe_raw_windows)
        if (p / "manifest.json").is_file():
            rep = LineageReport(target=scrub_path(p) or str(p), mode="cover_pack")
            build_cover_pack_lineage(rep, p / "manifest.json", extra_cache=extra_cache, reprobe_raw_windows=reprobe_raw_windows)
            return rep
        if (p / "track_analysis.json").is_file():
            ta = json.loads((p / "track_analysis.json").read_text())
            rep = LineageReport(target=scrub_path(p) or str(p), mode="track_prep_cache")
            build_track_prep_lineage(
                rep,
                track_role="track",
                slug=str(ta.get("slug") or p.name),
                sha256=(ta.get("ingest") or {}).get("sha256"),
                hint_raw_path=(ta.get("ingest") or {}).get("source_path"),
                extra_cache=p.parent,
                reprobe_raw_windows=False,
            )
            return rep
        raise ValueError(f"Directory contains no audio_chain_manifest.json, manifest.json, pass*_graph.json, or track_analysis.json: {p}")

    if p.name == "manifest.json":
        rep = LineageReport(target=scrub_path(p) or str(p), mode="cover_pack")
        build_cover_pack_lineage(rep, p, extra_cache=extra_cache, reprobe_raw_windows=reprobe_raw_windows)
        return rep
    if p.name == "track_analysis.json":
        ta = json.loads(p.read_text())
        rep = LineageReport(target=scrub_path(p) or str(p), mode="track_prep_cache")
        build_track_prep_lineage(
            rep,
            track_role="track",
            slug=str(ta.get("slug") or p.parent.name),
            sha256=(ta.get("ingest") or {}).get("sha256"),
            hint_raw_path=(ta.get("ingest") or {}).get("source_path"),
            extra_cache=p.parent.parent,
            reprobe_raw_windows=False,
        )
        return rep
    if p.suffix.lower() == ".json":
        return build_lineage_for_graph(p, extra_cache=extra_cache, reprobe_raw_windows=reprobe_raw_windows)
    return build_lineage_for_file(p, extra_cache=extra_cache, reprobe_raw_windows=reprobe_raw_windows)

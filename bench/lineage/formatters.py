"""Terminal text, Markdown, and structured JSON formatters for `LineageReport`."""

from __future__ import annotations

from dataclasses import asdict
import math
from typing import Any

import h3_audio_rules as ar

from .models import AudioNode, LineageReport


def _fmt_num(v: Any, spec: str = ".2f", fallback: str = "-") -> str:
    if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
        return format(v, spec)
    return fallback


def _fmt_codec(stream: dict[str, Any]) -> str:
    c = str(stream.get("codec") or "-")
    if c.startswith("pcm_"):
        c = c[4:]
    br = stream.get("bit_rate_kbps")
    if c == "-":
        return "-"
    if isinstance(br, (int, float)):
        return f"{c} {br:.0f}k"
    return c


def _fmt_sr_ch(stream: dict[str, Any]) -> str:
    sr = stream.get("sample_rate")
    ch = stream.get("channels")
    if not sr:
        return "-"
    sr_s = f"{sr // 1000}k" if sr % 1000 == 0 else f"{sr / 1000:.1f}k"
    return f"{sr_s}/{ch or '?'}ch"


def _fmt_win(node: AudioNode) -> str:
    if node.window_start_s is not None and node.window_dur_s is not None:
        return f"{node.window_start_s:.2f}+{node.window_dur_s:.2f}s"
    d = node.stream.get("duration_s") or node.metrics.get("duration_s")
    return f"full ({d:.1f}s)" if isinstance(d, (int, float)) else "-"


def _fmt_deltas(d: dict[str, float], baseline: str = "") -> str:
    if not d:
        return ""
    parts = []
    for k, lbl, sp in (
        ("d_rms_db", "dRMS", "+.1f"),
        ("d_crest_db", "dCR", "+.1f"),
        ("d_flatness", "dFlat", "+.3f"),
        ("d_air_db", "dAir", "+.1f"),
        ("d_honk_db", "dHonk", "+.1f"),
        ("d_lrh", "dLRh", "+.2f"),
    ):
        if k in d:
            parts.append(f"{lbl}={format(d[k], sp)}")
    if not parts:
        return ""
    prefix = f"{baseline}: " if baseline else ""
    return f" [{prefix}" + ", ".join(parts) + "]"


def format_text_report(rep: LineageReport) -> str:
    lines: list[str] = []
    n_fail = sum(1 for f in rep.flags if f.level == "FAIL")
    n_warn = sum(1 for f in rep.flags if f.level == "WARN")
    overall = "FAIL" if n_fail else ("WARN" if n_warn else "CLEAN")

    lines.append("=" * 110)
    lines.append(f"H3 AUDIO LINEAGE REPORT  |  mode={rep.mode}  |  nodes={len(rep.nodes)}  edges={len(rep.edges)}  |  status={overall} ({n_fail} FAIL, {n_warn} WARN)")
    lines.append(f"Target: {rep.target}")
    lines.append("=" * 110)

    lines.append("")
    lines.append("1. DIAGNOSTIC FLAGS & ROOT-CAUSE CALLOUTS")
    lines.append("-" * 110)
    if not rep.flags:
        lines.append("  [PASS] No audio lineage red flags detected.")
    else:
        order = {"FAIL": 0, "WARN": 1, "INFO": 2}
        for fl in sorted(rep.flags, key=lambda x: (order.get(x.level, 9), x.code)):
            lines.append(f"  [{fl.level:4s}] {fl.code} ({fl.subject}): {fl.message}")

    lines.append("")
    lines.append("2. END-TO-END TRANSFORMATION LINEAGE (Source -> Code/Command -> Target(s))")
    lines.append("-" * 110)
    if not rep.edges:
        lines.append("  (Single standalone audio file; no upstream/downstream transform edges found.)")
    else:
        for idx, edge in enumerate(rep.edges, start=1):
            src_labels = [rep.nodes[s].label if s in rep.nodes else s for s in edge.sources]
            lines.append(f"  [{idx:02d}] {edge.kind.upper()}")
            lines.append(f"       FROM : {' + '.join(src_labels) if src_labels else '(none)'}")
            lines.append(f"       CODE : {edge.code}")
            lines.append(f"       ARGS : {edge.params}")
            for ti, tid in enumerate(edge.targets):
                tn = rep.nodes.get(tid)
                branch = "├──" if ti < len(edge.targets) - 1 else "└──"
                tlabel = f"{tn.role}: {tn.label}" if tn else tid
                dt = _fmt_deltas(edge.deltas.get(tid, {}), edge.delta_baseline)
                lines.append(f"       {branch} TO: {tlabel}{dt}")

    lines.append("")
    lines.append("3. UNIFIED AUDIO METRICS, CODEC & LOUDNESS TABLE")
    lines.append("-" * 110)
    hdr = (
        f"{'ROLE':16s} {'FILE':36s} {'CODEC':13s} {'SR/CH':9s} {'WINDOW':12s} "
        f"{'RMS':>6s} {'PEAK':>6s} {'CR':>5s} {'FLAT':>5s} {'AIR':>6s} {'HONK':>6s} {'LRm/LRh':>11s} {'CLIP/SAT':>9s} {'STATUS'}"
    )
    lines.append(hdr)
    lines.append("-" * len(hdr))
    for nid in rep.node_order:
        n = rep.nodes[nid]
        m = n.metrics
        lrm = _fmt_num(m.get("lr_mid"), "+.2f", "-")
        lrh = _fmt_num(m.get("lr_high"), "+.2f", "-")
        lr_str = f"{lrm}/{lrh}" if (lrm != "-" or lrh != "-") else "-"
        clip_s = str(m["clipped"]) if "clipped" in m and m["clipped"] is not None else "-"
        sat_s = str(m["samples_ge_099"]) if "samples_ge_099" in m and m["samples_ge_099"] is not None else "-"
        cs_str = f"{clip_s}/{sat_s}" if (clip_s != "-" or sat_s != "-") else "-"
        verdict = str(m.get("verdict") or ("OK" if n.exists else "MISSING"))
        codes = ",".join(m.get("health_codes") or [])
        status = f"{verdict} ({codes})" if codes else verdict
        fname = n.label if len(n.label) <= 36 else ("..." + n.label[-33:])
        role = n.role if len(n.role) <= 16 else n.role[:16]
        lines.append(
            f"{role:16s} {fname:36s} {_fmt_codec(n.stream):13s} {_fmt_sr_ch(n.stream):9s} {_fmt_win(n):12s} "
            f"{_fmt_num(m.get('rms_dbfs'), '.1f'):>6s} {_fmt_num(m.get('peak_dbfs'), '.1f'):>6s} "
            f"{_fmt_num(m.get('crest_db'), '.1f'):>5s} {_fmt_num(m.get('flatness_1k_4k'), '.3f'):>5s} "
            f"{_fmt_num(m.get('air_3k_8k_db'), '.1f'):>6s} {_fmt_num(m.get('honk_1_3k_vs_3_8k_db'), '+.1f'):>6s} "
            f"{lr_str:>11s} {cs_str:>9s} {status}"
        )

    cp = rep.context.get("cover_pack")
    job = rep.context.get("job")
    if cp or job or rep.context.get("ref2va_budget"):
        lines.append("")
        lines.append("4. MUSICAL ALIGNMENT, H3 AUDIO CONTRACT & RUNTIME SUMMARY")
        lines.append("-" * 110)
        bgt = rep.context.get("ref2va_budget")
        if bgt:
            lines.append(
                f"  H3 Contract   : length={bgt.get('length_frames')}f ({bgt.get('target_duration_s')}s, dual_clock_ok={bgt.get('dual_clock_ok')}) | "
                f"refs={bgt.get('clip_count')}/{ar.REF2VA_MAX_AUDIO_CLIPS} total={bgt.get('total_ref_audio_s')}s/{ar.REF2VA_MAX_AUDIO_SECONDS}s | "
                f"sibling_rms_spread={bgt.get('sibling_rms_spread_db')} dB"
            )
        if cp:
            ka = cp.get("key_alignment") or {}
            wca = cp.get("window_chroma_alignment") or {}
            ta = cp.get("tempo_advisory") or {}
            man_st = cp.get("applied_pitch_shift_st")
            act_st = cp.get("actual_applied_pitch_shift_st")
            if isinstance(act_st, (int, float)) and isinstance(man_st, (int, float)) and abs(float(act_st) - float(man_st)) > 1e-6:
                applied_txt = f"{act_st:+.1f} st (pack manifest={man_st} st)"
            else:
                applied_txt = f"{man_st} st"
            lines.append(
                f"  Key Alignment : {ka.get('source_key')} -> {ka.get('target_key')} "
                f"(global rec={ka.get('recommended_st')} st | window chroma rec={wca.get('recommended_st')} st | applied={applied_txt})"
            )
            if wca.get("src_window_top_notes") or wca.get("tgt_window_top_notes"):
                lines.append(f"  Top Notes     : src={wca.get('src_window_top_notes')} | tgt={wca.get('tgt_window_top_notes')}")
            if ta:
                lines.append(f"  Tempo         : src={ta.get('src_bpm')} BPM | tgt={ta.get('tgt_bpm')} BPM | ratio={ta.get('ratio_tgt_over_src')}x")
        if job and job.get("pass2"):
            p2 = job["pass2"]
            rt = p2.get("router") or {}
            sl = p2.get("sol") or {}
            sc = p2.get("scheduler") or {}
            dec = p2.get("decode") or {}
            lines.append(
                f"  Pass-2 Engine : steps={sc.get('steps')} ({sc.get('scheduler')}, denoise={sc.get('denoise')}), "
                f"decode={dec.get('class_type')}({dec.get('level')}), "
                f"Sol={'ON ' + str(sl.get('audio_rows')) if sl else 'OFF'}"
            )
            if rt:
                lines.append(
                    f"  AudioRefRouter: gains={rt.get('gains')} split={rt.get('split_block')} "
                    f"melody_end={rt.get('melody_end_percent')} end={rt.get('end_percent')} "
                    f"attention_hook_active={rt.get('any_non_identity_gain')}"
                )

    return "\n".join(lines)


def format_markdown_report(rep: LineageReport) -> str:
    n_fail = sum(1 for f in rep.flags if f.level == "FAIL")
    n_warn = sum(1 for f in rep.flags if f.level == "WARN")
    overall = "FAIL" if n_fail else ("WARN" if n_warn else "CLEAN")
    out: list[str] = [
        f"# H3 Audio Lineage Report (`{overall}`)",
        "",
        f"- **Target:** `{rep.target}`",
        f"- **Mode:** `{rep.mode}` (`{len(rep.nodes)}` audio nodes, `{len(rep.edges)}` transforms, `{n_fail}` FAIL, `{n_warn}` WARN)",
        "",
        "## 1. Diagnostic Flags",
        "",
    ]
    if not rep.flags:
        out.append("- `[PASS]` No red flags detected.")
    else:
        for fl in rep.flags:
            out.append(f"- **`[{fl.level}] {fl.code}`** (`{fl.subject}`): {fl.message}")

    out += ["", "## 2. Transformation Lineage", ""]
    for idx, edge in enumerate(rep.edges, start=1):
        srcs = ", ".join(f"`{rep.nodes[s].label}`" if s in rep.nodes else f"`{s}`" for s in edge.sources) or "(none)"
        tgts = ", ".join(
            f"`{rep.nodes[t].role}: {rep.nodes[t].label}`{_fmt_deltas(edge.deltas.get(t, {}), edge.delta_baseline)}"
            if t in rep.nodes
            else f"`{t}`"
            for t in edge.targets
        )
        out.append(f"{idx}. **`{edge.kind}`**: {srcs} -> {tgts}")
        out.append(f"   - Code: `{edge.code}`")
        out.append(f"   - Params: `{edge.params}`")

    out += [
        "",
        "## 3. Audio Metrics & Codec Table",
        "",
        "| Role | File | Codec / Bitrate | SR/Ch | Window | RMS | Peak | Crest | 1-4k Flat | 3-8k Air | Honk | LRm / LRh | Clips / >=.99 | Status |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for nid in rep.node_order:
        n = rep.nodes[nid]
        m = n.metrics
        lrm = _fmt_num(m.get("lr_mid"), "+.2f", "-")
        lrh = _fmt_num(m.get("lr_high"), "+.2f", "-")
        lr_s = f"{lrm} / {lrh}" if (lrm != "-" or lrh != "-") else "-"
        codes = ", ".join(m.get("health_codes") or [])
        verdict = str(m.get("verdict") or ("OK" if n.exists else "MISSING"))
        status = f"`{verdict}` ({codes})" if codes else f"`{verdict}`"
        cs_s = f"{m.get('clipped', '-')} / {m.get('samples_ge_099', '-')}"
        out.append(
            f"| `{n.role}` | `{n.label}` | `{_fmt_codec(n.stream)}` | `{_fmt_sr_ch(n.stream)}` | `{_fmt_win(n)}` | "
            f"{_fmt_num(m.get('rms_dbfs'), '.1f')} | {_fmt_num(m.get('peak_dbfs'), '.1f')} | "
            f"{_fmt_num(m.get('crest_db'), '.1f')} | {_fmt_num(m.get('flatness_1k_4k'), '.3f')} | "
            f"{_fmt_num(m.get('air_3k_8k_db'), '.1f')} | {_fmt_num(m.get('honk_1_3k_vs_3_8k_db'), '+.1f')} | "
            f"{lr_s} | {cs_s} | {status} |"
        )
    return "\n".join(out) + "\n"


def report_to_dict(rep: LineageReport) -> dict[str, Any]:
    return {
        "target": rep.target,
        "mode": rep.mode,
        "summary": {
            "nodes": len(rep.nodes),
            "edges": len(rep.edges),
            "fails": sum(1 for f in rep.flags if f.level == "FAIL"),
            "warns": sum(1 for f in rep.flags if f.level == "WARN"),
        },
        "flags": [asdict(f) for f in rep.flags],
        "nodes": [asdict(rep.nodes[nid]) for nid in rep.node_order],
        "edges": [asdict(e) for e in rep.edges],
        "context": rep.context,
    }

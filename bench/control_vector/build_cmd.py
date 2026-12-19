"""Build and audit universal Qwen3-VL v3 mid-layer (`L15..L36`) control vectors."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
import stat
import time

import torch

from steering import data as sd
from steering import midlayer as ml
from steering.math_ops import _chmod_group_readable
from workflows import h3_config

from . import helpers as _h
from .helpers import (
    PAIR_BANK_DIR,
    PROMPT_BANK_DIR,
    USER_PAIR_BANK_DIR,
    _display_path,
    _extra_cv_toml_dirs,
    _resolve_midlayer_pair_source,
)


def _parse_layer_range(spec: str) -> tuple[int, ...]:
    raw = str(spec or "15..36").strip()
    if ".." in raw:
        lo_s, hi_s = raw.split("..", 1)
        lo, hi = int(lo_s), int(hi_s)
        if lo > hi:
            lo, hi = hi, lo
        return tuple(range(lo, hi + 1))
    return tuple(sorted({int(part.strip()) for part in raw.split(",") if part.strip()}))


def _scan_toml_sources(explicit_dir: str | None) -> list[Path]:
    scan_dirs = (
        [Path(explicit_dir)]
        if explicit_dir
        else [PAIR_BANK_DIR, USER_PAIR_BANK_DIR, *_extra_cv_toml_dirs()]
    )
    seen_stems: set[str] = set()
    out: list[Path] = []
    for td in scan_dirs:
        if not td.is_dir():
            continue
        for tp in sorted(td.glob("*.toml")):
            if tp.name.startswith((".", "_")):
                continue
            if tp.stem not in seen_stems:
                seen_stems.add(tp.stem)
                out.append(tp)
    return out


def cmd_status(args: argparse.Namespace) -> int:
    """Audit v3 mid-layer `.safetensors` freshness against `.toml` banks and `0664` group permissions."""
    ml.register_control_vectors_folder()
    out_dir = Path(args.out_dir).resolve() if getattr(args, "out_dir", None) else ml.midlayer_dir()
    explicit_dir = getattr(args, "toml_dir", None)
    toml_paths = _scan_toml_sources(explicit_dir)

    layers = _parse_layer_range(getattr(args, "layers", "15..36"))
    body_frac = float(getattr(args, "body_frac", ml.MIDLAYER_BODY_FRAC_PER_LAYER))
    build_erasure = not bool(getattr(args, "no_erasure", False))
    erasure_anchors = int(getattr(args, "erasure_anchors", ml.MIDLAYER_ERASURE_ANCHOR_COUNT))
    erasure_rank = int(getattr(args, "erasure_rank", ml.MIDLAYER_ERASURE_MAX_RANK))
    is_default_layers = tuple(layers) == tuple(ml.MIDLAYER_DEFAULT_LAYERS)
    layer_suffix = (
        ml.MIDLAYER_SUFFIX
        if is_default_layers
        else f"__qwen3vl_l{min(layers)}_{max(layers)}.safetensors"
    )
    cur_er_cfg = (
        {
            "anchors": int(erasure_anchors),
            "max_rank": int(erasure_rank),
            "contrastive_alpha": float(ml.MIDLAYER_ERASURE_CONTRASTIVE_ALPHA),
        }
        if build_erasure
        else {"anchors": 0, "max_rank": 0, "contrastive_alpha": 0.0}
    )

    def _audit() -> tuple[list[tuple[Path, str]], list[Path]]:
        stale: list[tuple[Path, str]] = []
        perm_warn: list[Path] = []
        for tp in toml_paths:
            ps = sd.load_pairs(tp, bank_dir=PROMPT_BANK_DIR)
            out_path = out_dir / f"{ps.name}{layer_suffix}"
            if not out_path.is_file():
                stale.append((tp, f"missing ({out_path.name})"))
                continue
            try:
                mode = stat.S_IMODE(out_path.stat().st_mode)
                if (mode & 0o040) == 0:
                    perm_warn.append(out_path)
            except OSError:
                pass
            try:
                meta = ml.read_midlayer_metadata(out_path)
                prev_sha = str((meta.get("pairs") or {}).get("sha256") or "")
                prev_layers = meta.get("layers")
                prev_frac = float(meta.get("body_frac_per_layer", -1.0))
                raw_prev_rt = meta.get("routing")
                prev_rt = (
                    ml.canonical_midlayer_routing(raw_prev_rt)
                    if isinstance(raw_prev_rt, dict) and raw_prev_rt
                    else {}
                )
                cur_rt = ml.canonical_midlayer_routing(ps.routing)
                prev_er_cfg = (
                    meta.get("erasure_config") if isinstance(meta.get("erasure_config"), dict) else {}
                )
                if str(meta.get("format") or "") != ml.MIDLAYER_FORMAT_VERSION:
                    stale.append((tp, f"format ({meta.get('format')!r})"))
                elif prev_sha != ps.sha256:
                    stale.append((tp, "toml_sha256 changed"))
                elif prev_layers != list(layers):
                    stale.append((tp, "layers changed"))
                elif abs(prev_frac - body_frac) >= 1e-6:
                    stale.append((tp, "body_frac changed"))
                elif prev_rt != cur_rt:
                    stale.append((tp, "routing changed"))
                elif prev_er_cfg != cur_er_cfg:
                    stale.append((tp, "erasure_config changed"))
            except Exception as exc:
                stale.append((tp, f"read_error ({exc})"))
        return stale, perm_warn

    stale_items, perm_warns = _audit()

    if getattr(args, "rebuild_stale", False):
        for vp in perm_warns:
            _chmod_group_readable(vp)
        if stale_items:
            reb_args = argparse.Namespace(
                sources=[str(tp) for tp, _reason in stale_items],
                build_all=False,
                toml_dir=explicit_dir,
                out_dir=str(out_dir),
                layers=getattr(args, "layers", "15..36"),
                body_frac=body_frac,
                snr_gamma=float(getattr(args, "snr_gamma", ml.MIDLAYER_SNR_GAMMA)),
                max_layer_weight=float(getattr(args, "max_layer_weight", ml.MIDLAYER_MAX_LAYER_WEIGHT)),
                no_erasure=bool(getattr(args, "no_erasure", False)),
                erasure_anchors=erasure_anchors,
                erasure_rank=erasure_rank,
                encoder=getattr(args, "encoder", None),
                device=getattr(args, "device", "default"),
                force=False,
            )
            cmd_build_midlayer(reb_args)
        stale_items, perm_warns = _audit()

    print("=== H3 Steering v3 Mid-Layer Status ===")
    print(f"Mid-layer folder : {_display_path(out_dir)}")
    print(f"TOML sources     : {len(toml_paths)} pair file(s)")
    print(f"Up to date       : {len(toml_paths) - len(stale_items)} / {len(toml_paths)}")
    print(f"Stale / missing  : {len(stale_items)}")
    print(f"Perms (<0664)    : {len(perm_warns)}")
    for tp, reason in stale_items[:20]:
        print(f"  - {tp.stem}: {reason}")
    if len(stale_items) > 20:
        print(f"  - ... and {len(stale_items) - 20} more")
    for vp in perm_warns[:10]:
        print(f"  - perms (<0664): {vp.name}")
    return 0


def cmd_build_midlayer(args: argparse.Namespace) -> int:
    """Build universal Qwen3-VL mid-layer (`L15..L36`) `.safetensors` steering vectors."""
    ml.register_control_vectors_folder()
    layers = _parse_layer_range(getattr(args, "layers", "15..36"))
    body_frac = float(getattr(args, "body_frac", ml.MIDLAYER_BODY_FRAC_PER_LAYER))
    snr_gamma = float(getattr(args, "snr_gamma", ml.MIDLAYER_SNR_GAMMA))
    max_layer_weight = float(getattr(args, "max_layer_weight", ml.MIDLAYER_MAX_LAYER_WEIGHT))
    build_erasure = not bool(getattr(args, "no_erasure", False))
    erasure_anchors = int(getattr(args, "erasure_anchors", ml.MIDLAYER_ERASURE_ANCHOR_COUNT))
    erasure_rank = int(getattr(args, "erasure_rank", ml.MIDLAYER_ERASURE_MAX_RANK))
    out_dir = Path(args.out_dir) if getattr(args, "out_dir", None) else ml.midlayer_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    force = bool(getattr(args, "force", False))

    explicit_dir = getattr(args, "toml_dir", None) or getattr(args, "dir", None)
    if getattr(args, "build_all", False):
        toml_paths = _scan_toml_sources(explicit_dir)
    else:
        raw_sources = list(getattr(args, "sources", None) or [])
        if not raw_sources:
            raise ValueError("Pass one or more .toml pair paths/stems, or --all")
        toml_paths = [_resolve_midlayer_pair_source(s) for s in raw_sources]

    if not toml_paths:
        raise ValueError("No .toml pair files found to build")

    is_default_layers = tuple(layers) == tuple(ml.MIDLAYER_DEFAULT_LAYERS)
    layer_suffix = (
        ml.MIDLAYER_SUFFIX
        if is_default_layers
        else f"__qwen3vl_l{min(layers)}_{max(layers)}.safetensors"
    )
    cur_er_cfg = (
        {
            "anchors": int(erasure_anchors),
            "max_rank": int(erasure_rank),
            "contrastive_alpha": float(ml.MIDLAYER_ERASURE_CONTRASTIVE_ALPHA),
        }
        if build_erasure
        else {"anchors": 0, "max_rank": 0, "contrastive_alpha": 0.0}
    )

    pending: list[tuple[sd.PairSet, str, Path]] = []
    skipped = 0
    for tp in toml_paths:
        ps = sd.load_pairs(tp, bank_dir=PROMPT_BANK_DIR)
        out_path = out_dir / f"{ps.name}{layer_suffix}"
        if out_path.is_file() and not force:
            try:
                meta = ml.read_midlayer_metadata(out_path)
                prev_sha = str((meta.get("pairs") or {}).get("sha256") or "")
                prev_layers = meta.get("layers")
                prev_frac = float(meta.get("body_frac_per_layer", -1.0))
                raw_prev_rt = meta.get("routing")
                prev_rt = (
                    ml.canonical_midlayer_routing(raw_prev_rt)
                    if isinstance(raw_prev_rt, dict) and raw_prev_rt
                    else {}
                )
                cur_rt = ml.canonical_midlayer_routing(ps.routing)
                prev_er_cfg = (
                    meta.get("erasure_config") if isinstance(meta.get("erasure_config"), dict) else {}
                )
                if (
                    str(meta.get("format") or "") == ml.MIDLAYER_FORMAT_VERSION
                    and prev_sha == ps.sha256
                    and prev_layers == list(layers)
                    and abs(prev_frac - body_frac) < 1e-6
                    and prev_rt == cur_rt
                    and prev_er_cfg == cur_er_cfg
                ):
                    skipped += 1
                    continue
            except Exception:
                pass
        pending.append((ps, _display_path(tp), out_path))

    if not pending:
        print(
            f"=== Mid-Layer Build: all {skipped} vector(s) up to date in {_display_path(out_dir)} "
            "(pass --force to rebuild) ==="
        )
        return 0

    t0 = time.perf_counter()
    encoder_name = getattr(args, "encoder", None) or h3_config.MODELS["clip"]
    device = str(getattr(args, "device", "default") or "default")
    print(
        f"=== Building {len(pending)} Universal Mid-Layer Vector(s) "
        f"(L{min(layers)}..L{max(layers)}, body_frac={body_frac:.4f}, snr_gamma={snr_gamma:.2f}, "
        f"erasure={'off' if not build_erasure else f'{erasure_anchors}x r{erasure_rank}'}, skipped={skipped}) ==="
    )
    clip = _h._load_clip(encoder_name, device=device)

    def _prog(chunk_idx: int, total_chunks: int, bsz: int, max_l: int) -> None:
        print(
            f"  [qwen batch {chunk_idx}/{total_chunks}] B={bsz} max_L={max_l} "
            f"({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    print(
        f"\n{'Concept':32s} {'Bus':7s} {'Target':16s} {'Pairs':>5s} {'Holds':>5s} "
        f"{'PairCos':>8s} {'SplitCos':>8s} {'HoldLoss':>8s} {'PeakL':>5s} {'ErAnch':>6s}",
        flush=True,
    )
    chunk_size = 32
    total_chunks = (len(pending) + chunk_size - 1) // chunk_size
    written = 0
    for chunk_idx in range(total_chunks):
        chunk = pending[chunk_idx * chunk_size : (chunk_idx + 1) * chunk_size]
        print(
            f"  --- Chunk {chunk_idx + 1}/{total_chunks} "
            f"({len(chunk)} vectors, {written}/{len(pending)} done) ---",
            flush=True,
        )
        vecs = ml.extract_midlayer_vectors_batch(
            clip,
            [(ps, src) for ps, src, _out in chunk],
            layers=layers,
            body_frac_per_layer=body_frac,
            snr_gamma=snr_gamma,
            max_layer_weight=max_layer_weight,
            build_erasure=build_erasure,
            erasure_anchors=erasure_anchors,
            erasure_rank=erasure_rank,
            progress_cb=_prog,
        )
        for vec, (_ps, _src, out_path) in zip(vecs, chunk):
            ml.save_midlayer_vector(out_path, vec)
            written += 1
            rt = vec.routing
            m = vec.metadata.get("metrics") or {}
            pinfo = vec.metadata.get("pairs") or {}
            peak_l = int(m.get("snr_peak_layer", 0))
            er_n = len(m.get("erasure_anchor_layers") or ())
            print(
                f"{vec.name:32s} {str(rt.get('bus', 'look')):7s} {vec.default_target():16s} "
                f"{int(pinfo.get('n_pairs', 0)):5d} {int(pinfo.get('n_holds', 0)):5d} "
                f"{float(m.get('mean_pair_cos_mid', 0.0)):+8.3f} {float(m.get('split_half_cos_mid', 0.0)):+8.3f} "
                f"{float(m.get('hold_max_norm_loss_pct', 0.0)):7.1f}% L{peak_l:<4d} {er_n:6d}",
                flush=True,
            )
        del vecs
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    elapsed = time.perf_counter() - t0
    print(
        f"\n=== Mid-Layer Build Complete: wrote {written} vector(s) to {_display_path(out_dir)} "
        f"in {elapsed:.1f}s (skipped {skipped}) ==="
    )
    return 0

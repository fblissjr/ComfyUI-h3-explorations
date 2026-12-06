"""CLI commands for `make`, `make-media`, and `from-md` (`import-md`)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch

import control_vector_nodes as cv_nodes
import control_vectors as cv
import h3_pair_compiler as pair_compiler
import h3_spans
import j_lens
import substrate
from workflows import h3_config

from .llm_pairs import _repair_multichange_markdown_pairs
from . import helpers as _h
from .helpers import (
    REPO_ROOT,
    _apply_erasure_holds,
    _apply_post_refiner_holds,
    _compile_pair_set_from_args,
    _display_path,
    _load_image_tensor_list,
    _parse_lora_specs,
    _resolve_cli_target_prompt,
    _resolve_requested_families,
)

def _resolve_scene_prompts_arg(raw: Any) -> list[str] | None:
    """Resolve CLI `--scene-prompts` (repeated strings, JSON array file, or line-delimited file/@path)."""
    if raw is None:
        return None
    if isinstance(raw, (str, Path)):
        items = [str(raw)]
    else:
        items = [str(x or "") for x in raw]
    if not items:
        return None
    if len(items) == 1:
        spec = items[0].strip()
        explicit_at = spec.startswith("@")
        cand = Path(spec[1:] if explicit_at else spec)
        if explicit_at or cand.is_file():
            if not cand.is_file():
                raise ValueError(f"--scene-prompts file not found: {cand}")
            text = cand.read_text(encoding="utf-8")
            stripped = text.lstrip()
            if stripped.startswith("["):
                parsed = json.loads(stripped)
                if not isinstance(parsed, list) or not parsed:
                    raise ValueError(f"--scene-prompts JSON file {cand} must contain a non-empty list")
                out = [str(p or "").strip() for p in parsed]
            else:
                out = [ln.strip() for ln in text.splitlines() if ln.strip()]
            if not out or any(not p for p in out):
                raise ValueError(f"--scene-prompts file {cand} contains empty prompt entries")
            return out
    out = [p.strip() for p in items]
    if any(not p for p in out):
        raise ValueError("--scene-prompts entries must all be non-empty strings")
    return out


def cmd_make_media(args: argparse.Namespace) -> int:
    if args.pooling not in cv.VALID_MEDIA_POOLING:
        raise ValueError(
            f"pooling must be one of {cv.VALID_MEDIA_POOLING}, got {args.pooling!r}"
        )
    list_a = _load_image_tensor_list(args.image_a)
    list_b = _load_image_tensor_list(args.image_b)
    if len(list_a) != len(list_b):
        raise ValueError(
            f"--image-a and --image-b must have the same number of images, got {len(list_a)} vs {len(list_b)}"
        )
    # Match geometry per pair to the first image's aspect ratio at short_edge
    matched_a_list: list[torch.Tensor] = []
    matched_b_list: list[torch.Tensor] = []
    target_size = (0, 0)
    for ia, ib in zip(list_a, list_b):
        ma, mb, t_sz = cv_nodes.match_media_pair_geometry(
            ia if not matched_a_list else cv_nodes._repo("reference_conditioning")._view_or_source(ia, ia.shape[2], ia.shape[1], target_size[0], target_size[1]),
            ib,
            short_edge=int(args.short_edge),
        )
        target_size = t_sz
        matched_a_list.append(ma)
        matched_b_list.append(mb)
    batch_a = torch.cat(matched_a_list, dim=0)
    batch_b = torch.cat(matched_b_list, dim=0)
    resolved_scene_prompts = _resolve_scene_prompts_arg(getattr(args, "scene_prompts", None))
    if resolved_scene_prompts is not None and len(resolved_scene_prompts) != int(batch_a.shape[0]):
        raise ValueError(
            f"--scene-prompts count ({len(resolved_scene_prompts)}) must match media pair count ({int(batch_a.shape[0])})"
        )

    dit_override = getattr(args, "dit", None) or getattr(args, "unet", None)
    families_raw = getattr(args, "families", None)
    if dit_override:
        dit_names = [str(dit_override)]
    elif families_raw:
        fams = _resolve_requested_families(families_raw, auto_family="ref2va")
        dit_names = [
            h3_config.MODELS["unet_ref2va"]
            if f == "ref2va"
            else (h3_config.H3_IMAGE_UNET if f == "h3_image" else h3_config.MODELS["unet_fl2va"])
            for f in fams
        ]
    else:
        dit_names = [h3_config.MODELS["unet_ref2va"]]

    encoder_name = args.encoder or h3_config.MODELS["clip"]
    encoder_path = Path(_h.folder_paths.get_full_path_or_raise("text_encoders", encoder_name))
    loras = _parse_lora_specs(args.lora)

    clip = getattr(args, "_clip_override", None) or _h._load_clip(encoder_name, device=args.device)
    out_dir = Path(args.out_dir) if getattr(args, "out_dir", None) else None
    hold_specs = getattr(args, "hold", None)
    hold_words = str(getattr(args, "hold_words", "") or "").strip() or None
    hold_alpha = float(getattr(args, "hold_alpha", 1.0))

    for dit_name in dit_names:
        dit_path = Path(_h.folder_paths.get_full_path_or_raise("diffusion_models", dit_name))
        model_or_path = getattr(args, "_model_override", None) or dit_path
        fam_detected = cv.detect_family(dit_path)
        if getattr(args, "no_lora", False):
            loras_fam: list[dict[str, Any]] = []
        elif loras:
            loras_fam = loras
        elif getattr(args, "_model_override", None) is not None or dit_override or fam_detected == "h3_image":
            loras_fam = []
        else:
            default_lora_name = (
                h3_config.PIKA_REF2VA_SVD995_LORA
                if fam_detected == "ref2va"
                else h3_config.PIKA_FL2VA_SVD995_LORA
            )
            loras_fam = _parse_lora_specs([f"{default_lora_name}:1.0"])
        out_path, report = cv_nodes.make_control_vector_from_media_pairs(
            image_a=batch_a,
            image_b=batch_b,
            model=model_or_path,
            clip=clip,
            output_name=str(args.output_name or "media_contrast"),
            pooling=str(args.pooling),
            short_edge=int(args.short_edge),
            scene_prompt=str(getattr(args, "scene_prompt", "") or ""),
            scene_prompts=resolved_scene_prompts,
            output_dir=out_dir,
            overwrite=bool(args.overwrite),
            made_by="bench/control_vectors.py::make-media/1",
            loras=loras_fam,
            encoder_path_override=encoder_path,
            refiner_device=getattr(args, "refiner_device", "auto"),
        )
        if hold_specs or hold_words:
            m_tensors, m_meta = cv.load_vector(out_path)
            m_fam = str(m_meta.get("family", "ref2va"))
            m_prompt = str(args.scene_prompt or "") or None
            scrubbed_vec, hold_labels, n_bef, n_aft = _apply_post_refiner_holds(
                m_tensors["vector.post_refiner"],
                family=m_fam,
                hold_specs=hold_specs,
                hold_words=hold_words,
                hold_alpha=hold_alpha,
                prompt=m_prompt,
                extra_dir=out_dir,
            )
            if hold_labels:
                m_tensors["vector.post_refiner"] = scrubbed_vec
                _apply_erasure_holds(
                    m_tensors,
                    family=m_fam,
                    hold_specs=hold_specs,
                    hold_words=hold_words,
                    hold_alpha=hold_alpha,
                    prompt=m_prompt,
                    extra_dir=out_dir,
                )
                m_meta.setdefault("provenance", {})["applied_holds"] = {
                    "holds": hold_labels,
                    "alpha": hold_alpha,
                    "norm_before": round(n_bef, 4),
                    "norm_after_raw": round(n_aft, 4),
                }
                if j_lens.bundle_available():
                    try:
                        jl_ro = j_lens.decode_vector(
                            scrubbed_vec,
                            v_enc=m_tensors.get("vector.encoder"),
                            space="post_refiner",
                            family=m_fam,
                            top_k=12,
                        )
                        if (
                            "erasure.vr" in m_tensors
                            and "erasure.diag" in m_tensors
                            and hasattr(j_lens, "decode_erasure_payload")
                        ):
                            jl_ro["erasure_readout"] = j_lens.decode_erasure_payload(
                                scrubbed_vec,
                                m_tensors["erasure.vr"],
                                m_tensors["erasure.diag"],
                                erasure_mu_d=m_tensors.get("erasure.mu_d"),
                                v1d_readout=jl_ro,
                                family=m_fam,
                            )
                        m_meta.setdefault("quality_report", {})["j_lens_readout"] = jl_ro
                    except Exception:
                        pass
                cv.save_vector(out_path, m_tensors, m_meta, overwrite=True)
                report["metadata"] = m_meta

        qrep = report["metadata"]["quality_report"]
        pts = report["metadata"]["points"]["post_refiner"]
        mpc_str = (
            f"{qrep['mean_pairwise_cosine']:.4f}"
            if qrep.get("mean_pairwise_cosine") is not None
            else "n/a (1 pair)"
        )
        sh_str = (
            f"{qrep['split_half_cosine']:.4f}"
            if qrep.get("split_half_cosine") is not None
            else "n/a (1 pair)"
        )
        print(f"=== Media-Contrast Control Vector Saved: {out_path.name} ===")
        print(f"  path            : {out_path}")
        print(f"  qwen_view_size  : {report['qwen_view_size'][0]}x{report['qwen_view_size'][1]} (32-px M-RoPE grid)")
        print(f"  pooling         : {args.pooling}")
        print(f"  raw_norm        : {pts['raw_norm']:.4f}   median_row_norm: {pts['median_row_norm']:.4f}")
        print(f"  pairwise_cosine : {mpc_str}   split_half: {sh_str}")
    return 0


def cmd_make(args: argparse.Namespace) -> int:
    if args.pooling not in cv.VALID_POOLING:
        raise ValueError(f"pooling must be one of {cv.VALID_POOLING}, got {args.pooling!r}")

    resolved_pair_path: Path | None = None
    words_arg = str(getattr(args, "words", "") or "").strip()
    tp_arg = _resolve_cli_target_prompt(args)
    if words_arg:
        pair_set = _compile_pair_set_from_args(args)
    else:
        if not getattr(args, "pairs", None):
            raise ValueError("either a pair TOML file or --words is required for 'make'")
        if tp_arg:
            raise ValueError(
                "--target-prompt requires --words (or use 'from-prompt'); .toml pair banks are not spliced into --target-prompt"
            )
        resolved_pair_path = cv_nodes.resolve_pair_file_path(args.pairs)
        pair_set = cv.load_pairs(resolved_pair_path, bank_dir=cv_nodes.PROMPT_BANK_DIR)

    auto_fam = "ref2va" if (args.ref_images or pair_set.mode == "ref2va") else "fl2va"
    req_fams = _resolve_requested_families(
        getattr(args, "families", "fl2va"), auto_family=auto_fam
    )
    primary_fam = auto_fam if auto_fam in req_fams else req_fams[0]
    dit_name = getattr(args, "dit", None) or getattr(args, "unet", None) or (
        h3_config.MODELS["unet_ref2va"]
        if primary_fam == "ref2va"
        else (h3_config.H3_IMAGE_UNET if primary_fam == "h3_image" else h3_config.MODELS["unet_fl2va"])
    )
    dit_path = Path(_h.folder_paths.get_full_path_or_raise("diffusion_models", dit_name))
    encoder_name = args.encoder or h3_config.MODELS["clip"]
    encoder_path = Path(_h.folder_paths.get_full_path_or_raise("text_encoders", encoder_name))

    family = cv.detect_family(dit_path)
    explicit_loras = _parse_lora_specs(args.lora)

    def _resolve_make_loras(fam: str) -> list[dict[str, Any]]:
        if getattr(args, "no_lora", False) or fam == "h3_image":
            return []
        if explicit_loras:
            return explicit_loras
        if getattr(args, "dit", None) or getattr(args, "unet", None):
            return []
        default_lora_name = (
            h3_config.PIKA_REF2VA_SVD995_LORA
            if fam == "ref2va"
            else h3_config.PIKA_FL2VA_SVD995_LORA
        )
        return _parse_lora_specs([f"{default_lora_name}:1.0"])

    loras = _resolve_make_loras(family)
    recipe = cv_nodes.extract_model_recipe(
        None,
        None,
        dit_path_override=dit_path,
        encoder_path_override=encoder_path,
        loras_override=loras,
    )

    t0 = time.perf_counter()
    clip = getattr(args, "_clip_override", None) or _h._load_clip(encoder_name, device=args.device)
    t_clip = time.perf_counter()
    ref_cache = getattr(args, "_refiner_cache", None)
    ref_key = (
        str(dit_path),
        str(args.refiner_device),
        tuple((l["file"], float(l["strength"])) for l in loras),
    )
    if isinstance(ref_cache, dict) and ref_key in ref_cache:
        refiner_run = ref_cache[ref_key]
    else:
        refiner_run = cv_nodes.build_refiner_runner(
            dit_path, device=args.refiner_device, loras=loras
        )
        if isinstance(ref_cache, dict):
            ref_cache[ref_key] = refiner_run
    t_ref = time.perf_counter()

    encoded_refs = None
    if args.ref_images:
        imgs = [s.strip() for s in args.ref_images.split(",") if s.strip()]
        encoded_refs = _h._load_encoded_references(
            clip, h3_config.MODELS["video_vae"], imgs
        )

    print(f"=== Control Vector Make: {pair_set.name} ===")
    pairs_label = (
        str(resolved_pair_path.relative_to(REPO_ROOT) if resolved_pair_path.is_relative_to(REPO_ROOT) else resolved_pair_path)
        if resolved_pair_path is not None
        else str(pair_set.path)
    )
    print(f"  pairs_file  : {pairs_label}")
    print(f"  pooling     : {args.pooling}   frame: {pair_set.frame}   mode: {pair_set.mode}")
    print(f"  family      : {family}")
    print(f"  checkpoint  : {recipe['checkpoint']['file']} ({recipe['checkpoint']['sha256'][:12]})")
    if loras:
        lora_summary = ", ".join(
            f"{l['file']}:{l['strength']:g} ({l['sha256'][:12]})" for l in loras
        )
        print(f"  loras       : {lora_summary}")
    print(f"  encoder     : {recipe['encoder']['file']} ({recipe['encoder']['sha256'][:12]})")
    print(f"  load_times  : encoder={t_clip - t0:.2f}s   refiner={t_ref - t_clip:.2f}s")

    ref_censuses: list[dict[str, float]] = []

    print(f"\n--- Pair Spans ({len(pair_set.pairs)} pairs) ---")
    raw_cached_pairs, raw_cached_holds, enc_censuses, _weights_list = _h._encode_pair_set_through_clip(
        clip,
        pair_set,
        encoded_refs=encoded_refs,
        no_holds=bool(args.no_holds),
        log_rows=False,
    )
    all_enc_make = [t for cp in raw_cached_pairs for t in (cp["enc_a"], cp["enc_b"])] + [
        t for ch in raw_cached_holds for t in (ch["enc_a"], ch["enc_b"])
    ]
    all_ref_make = cv_nodes.run_refiner_batch(refiner_run, all_enc_make)
    refined_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    mk_idx = 0
    for cp in raw_cached_pairs:
        ref_a, ref_b = all_ref_make[mk_idx], all_ref_make[mk_idx + 1]
        mk_idx += 2
        refined_pairs.append((ref_a, ref_b))
        ref_censuses.append(cv.row_norm_census(ref_a, cp["tags_a"]))
        ref_censuses.append(cv.row_norm_census(ref_b, cp["tags_b"]))
    refined_holds = []
    for _ch in raw_cached_holds:
        refined_holds.append((all_ref_make[mk_idx], all_ref_make[mk_idx + 1]))
        mk_idx += 2

    # The one pair build, shared with the node and `build` (`control_vectors.pool_pair_set`).
    use_unit_mean_make = bool(getattr(args, "unit_mean", False))
    is_compiled_make = str(pair_set.path).startswith("<compiled:")
    force_low_erasure_make = bool(getattr(args, "force_low_pair_erasure", False))
    min_er_make = cv.MIN_ERASURE_PAIRS if (is_compiled_make and not force_low_erasure_make) else 1
    if is_compiled_make and len(pair_set.pairs) < cv.MIN_ERASURE_PAIRS and not force_low_erasure_make:
        print(
            f"  WARNING: {pair_set.name}: skipping Pole-A subspace erasure on low-pair compiled build "
            f"(n_pairs={len(pair_set.pairs)} < {cv.MIN_ERASURE_PAIRS}; pass --bank-scenes 8 to span "
            "multi-scene Pole-A variance, or --force-low-pair-erasure to override)",
            file=sys.stderr,
        )
    c_alpha_make = float(getattr(args, "contrastive_alpha", cv.DEFAULT_CONTRASTIVE_ALPHA))
    pooled = cv.pool_pair_set(
        raw_cached_pairs,
        refined_pairs,
        raw_cached_holds,
        refined_holds,
        pooling=args.pooling,
        unit_mean=use_unit_mean_make,
        include_encoder=bool(args.include_encoder),
        min_erasure_pairs=min_er_make,
        contrastive_alpha=c_alpha_make,
    )
    a_mat, b_mat, w_vec = pooled.a_mat, pooled.b_mat, pooled.w_vec
    pair_spans = pooled.pair_spans
    for cp, sp in zip(raw_cached_pairs, pair_spans):
        item = cp["item"]
        pool_info = (
            f"pool=({sp['pooled_rows_a']:2d}t/{sp['pooled_rows_b']:2d}t [{sp['first_diff']}:{sp['end_a']}/{sp['end_b']}]) "
            if args.pooling == "diff_span"
            else ""
        )
        print(
            f"  [{sp['index']:02d}] w={item.weight:.2f} first_diff_tok={sp['first_diff']:3d} "
            f"L_a={sp['len_a']:3d} L_b={sp['len_b']:3d} {pool_info}| "
            f"-{item.a_span[:44]!r} -> +{item.b_span[:44]!r}"
        )

    tensors_to_save: dict[str, torch.Tensor] = {}
    if pooled.hold_basis is not None:
        tensors_to_save["holds.post_refiner"] = pooled.hold_basis
    final_vec = pooled.vector

    hold_specs_make = getattr(args, "hold", None)
    hold_words_make = str(getattr(args, "hold_words", "") or "").strip() or None
    hold_alpha_make = float(getattr(args, "hold_alpha", 1.0))
    extra_hold_dir = Path(args.out).parent if getattr(args, "out", None) else None
    applied_holds_make: list[str] = []
    if not args.no_holds and (hold_specs_make or hold_words_make):
        final_vec, applied_holds_make, norm_bef_make, norm_aft_make = _apply_post_refiner_holds(
            final_vec,
            family=family,
            hold_specs=hold_specs_make,
            hold_words=hold_words_make,
            hold_alpha=hold_alpha_make,
            prompt=tp_arg or None,
            extra_basis=tensors_to_save.get("holds.post_refiner"),
            extra_dir=extra_hold_dir,
        )

    tensors_to_save["vector.post_refiner"] = final_vec
    cv.attach_erasure_tensors(tensors_to_save, pooled)
    if not args.no_holds and (hold_specs_make or hold_words_make):
        _apply_erasure_holds(
            tensors_to_save,
            family=family,
            hold_specs=hold_specs_make,
            hold_words=hold_words_make,
            hold_alpha=hold_alpha_make,
            prompt=tp_arg or None,
            extra_dir=extra_hold_dir,
        )

    routing_bus_make = str(getattr(pair_set.routing, "bus", "look")).strip().lower()
    bus_ds_make: dict[str, Any] | None = None
    if (
        not bool(getattr(args, "no_bus_descaffold", False))
        and routing_bus_make in ("audio", "motion")
        and "erasure.vr" in tensors_to_save
        and "erasure.diag" in tensors_to_save
    ):
        bank_dir_make = Path(_h.folder_paths.get_folder_paths(cv_nodes.CONTROL_VECTORS_FOLDER)[0]) / "bank"
        basis_dirs_mk = [d for d in (extra_hold_dir, bank_dir_make) if d is not None and d.is_dir()]
        lb_mk = cv.load_look_bus_erasure_basis(basis_dirs_mk, family=family)
        ds_mk = cv.descaffold_bus_erasure(
            tensors_to_save["erasure.vr"],
            tensors_to_save["erasure.diag"],
            bus=routing_bus_make,
            look_basis=lb_mk,
            hold_basis=tensors_to_save.get("holds.post_refiner"),
        )
        if ds_mk is not None:
            tensors_to_save["erasure.vr"], tensors_to_save["erasure.diag"], ov0_mk, ov1_mk = ds_mk
            bus_ds_make = {"rank": int(lb_mk.shape[0]), "overlap_before": round(ov0_mk, 4), "overlap_after": round(ov1_mk, 6)}

    gen = torch.Generator(device="cpu").manual_seed(int(args.seed))
    q_report = cv.quality_report(a_mat, b_mat, w_vec, generator=gen)
    if bus_ds_make is not None:
        q_report["bus_descaffold"] = bus_ds_make
    if pooled.hold_basis is not None or applied_holds_make:
        hc_mk = cv.check_hold_conflict(
            pooled.raw_vec, final_vec, b_side=pair_set.b_side, family=family, j_lens_mod=j_lens
        )
        q_report["hold_conflict"] = hc_mk
        if hc_mk.get("warning"):
            print(f"  WARNING: {pair_set.name} ({family}): {hc_mk['warning']}", file=sys.stderr)
    bank_dir_ortho = Path(_h.folder_paths.get_folder_paths(cv_nodes.CONTROL_VECTORS_FOLDER)[0]) / "bank"
    ortho_dirs_mk = [d for d in (extra_hold_dir, bank_dir_ortho) if d is not None and d.is_dir()]
    if ortho_dirs_mk:
        bv_mk = cv.load_family_bank_vectors(ortho_dirs_mk, family=family)
        bo_mk = cv.check_bank_orthogonality(final_vec, stem=(args.output_name or pair_set.name).strip(), bank_vectors=bv_mk)
        q_report["bank_orthogonality"] = bo_mk
        if bo_mk.get("warning"):
            print(f"  WARNING: {(args.output_name or pair_set.name).strip()} ({family}): {bo_mk['warning']}", file=sys.stderr)
    raw_norm = float(torch.linalg.vector_norm(final_vec.to(dtype=torch.float64)).item())
    median_ref_row_norm = float(sum(c["median_row_norm"] for c in ref_censuses) / len(ref_censuses))
    median_enc_row_norm_ex0 = float(sum(c["median_row_norm_ex_row0"] for c in enc_censuses) / len(enc_censuses))

    points_meta: dict[str, Any] = {
        "post_refiner": {
            "unit": "mean_pair_difference",
            "raw_norm": raw_norm,
            "median_row_norm": median_ref_row_norm,
        }
    }
    if pooled.enc_raw_vec is not None:
        enc_vec, enc_raw_norm = cv.encoder_point(pooled.enc_raw_vec)
        if enc_vec is None:
            raise ValueError("vector.encoder has zero norm")
        tensors_to_save["vector.encoder"] = enc_vec
        points_meta["encoder"] = {
            "unit": "median_row_norm",
            "raw_norm": enc_raw_norm,
            "median_row_norm": median_enc_row_norm_ex0,
            "row0_excluded": True,
        }

    if encoded_refs is not None:
        ref_hash = hashlib.sha256()
        for sp in getattr(encoded_refs, "spans", ()):
            ref_hash.update(cv._tensor_bf16_bytes(sp.rows))
        prefix_meta: Any = {"references_sha256": ref_hash.hexdigest()}
    else:
        prefix_meta = "none"

    stem = (args.output_name or pair_set.name).strip()
    if resolved_pair_path is not None:
        try:
            rel_pair_path = str(resolved_pair_path.relative_to(REPO_ROOT))
        except ValueError:
            rel_pair_path = resolved_pair_path.name
    else:
        rel_pair_path = str(pair_set.path)

    is_bank_toml_make = (
        resolved_pair_path is not None
        and resolved_pair_path.resolve().is_relative_to(cv_nodes.PAIR_BANK_DIR.resolve())
        and not tp_arg
    )
    pairs_dict_make = cv.pairs_record(
        pair_set,
        path=rel_pair_path,
        pair_spans=pair_spans,
        n_holds=0 if args.no_holds else (len(pair_set.holds) + len(applied_holds_make)),
        inline=not is_bank_toml_make,
        words_spec=str(words_arg) if words_arg else None,
        inline_holds=not args.no_holds,
    )

    metadata: dict[str, Any] = {
        "format": cv.FORMAT_VERSION,
        "name": stem,
        "quality": pair_set.quality,
        "family": family,
        "pairs": pairs_dict_make,
        "recipe": recipe,
        "measured_under": {
            "mode": "ref2va" if encoded_refs is not None else pair_set.mode,
            "frame": pair_set.frame,
            "prefix": prefix_meta,
            "pooling": args.pooling,
            **(
                {"erasure_contrastive_alpha": float(c_alpha_make)}
                if "erasure.vr" in tensors_to_save
                else {}
            ),
        },
        "points": points_meta,
        "quality_report": q_report,
        "provenance": {
            "core_revision": substrate.git_head(cv_nodes.COMFY_ROOT) or "unknown",
            "pack_commit": substrate.git_head(REPO_ROOT) or "unknown",
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "made_by": "bench/control_vectors.py",
            **(
                {
                    "applied_holds": {
                        "holds": applied_holds_make,
                        "alpha": hold_alpha_make,
                        "norm_before": round(norm_bef_make, 4),
                        "norm_after_raw": round(norm_aft_make, 4),
                    }
                }
                if applied_holds_make
                else {}
            ),
        },
    }

    ch_stats = cv.channel_census(final_vec)
    enc_r0_ratio = sum(c["row0_to_median_ratio"] for c in enc_censuses) / len(enc_censuses)
    ref_r0_ratio = sum(c["row0_to_median_ratio"] for c in ref_censuses) / len(ref_censuses)
    print("\n--- E2.1 Row-Norm & Channel Census ---")
    print(
        f"  encoder_rows : median_ex_row0={median_enc_row_norm_ex0:.4f}  "
        f"row0/median={enc_r0_ratio:.4f}"
    )
    print(
        f"  refiner_rows : median_tag1={median_ref_row_norm:.4f}  "
        f"row0/median={ref_r0_ratio:.4f}"
    )
    print(
        f"  channels     : top1_energy={ch_stats['top1_energy_share']:.4f}  "
        f"top5_energy={ch_stats['top5_energy_share']:.4f}  "
        f"top10_energy={ch_stats['top10_energy_share']:.4f}  "
        f"max_abs/rms={ch_stats['max_abs_over_rms']:.2f}"
    )

    jl_make_readout: dict[str, Any] | None = None
    if j_lens.bundle_available():
        try:
            jl_make_readout = j_lens.decode_vector(
                final_vec,
                v_enc=tensors_to_save.get("vector.encoder"),
                space="post_refiner",
                family=family,
                top_k=12,
            )
            if "erasure.vr" in tensors_to_save and "erasure.diag" in tensors_to_save:
                jl_make_readout["erasure_readout"] = j_lens.decode_erasure_payload(
                    final_vec,
                    tensors_to_save["erasure.vr"],
                    tensors_to_save["erasure.diag"],
                    erasure_mu_d=tensors_to_save.get("erasure.mu_d"),
                    v1d_readout=jl_make_readout,
                    family=family,
                )
            jl_make_readout["b_side_alignment"] = j_lens.check_b_side_alignment(
                jl_make_readout,
                pair_set.b_side,
                a_side=pair_set.a_side,
                erasure_readout=jl_make_readout.get("erasure_readout"),
            )
            if tp_arg:
                jl_make_readout["prompt_coupling"] = j_lens.analyze_prompt_coupling(
                    final_vec,
                    tp_arg,
                    readout=jl_make_readout,
                    family=family,
                )
            q_report["j_lens_readout"] = jl_make_readout
        except Exception:
            jl_make_readout = None

    mpc_val = q_report["mean_pairwise_cosine"]
    sh_val = q_report["split_half_cosine"]
    mpc_str = f"{mpc_val:.4f}" if mpc_val is not None else "n/a (1 pair)"
    sh_str = f"{sh_val:.4f}" if sh_val is not None else "n/a (1 pair)"
    print("\n--- Agreement & Norm Statistics ---")
    print(f"  raw_norm             : {raw_norm:.6f}")
    print(f"  mean_pairwise_cosine : {mpc_str}")
    print(f"  split_half_cosine    : {sh_str}")
    print(
        f"  per_pair_cosine      : min={min(q_report['per_pair_cosine']):.4f}  "
        f"max={max(q_report['per_pair_cosine']):.4f}"
    )
    if jl_make_readout is not None:
        print(f"  j_lens (+)           : {jl_make_readout['pos_summary']}")
        print(f"  j_lens (-)           : {jl_make_readout['neg_summary']}")
        b_aln_make = jl_make_readout.get("b_side_alignment") or {}
        if b_aln_make.get("warning"):
            print(f"  WARNING              : {b_aln_make['warning']}")

    if args.out:
        out_path = Path(args.out)
        if not out_path.is_absolute() and len(out_path.parts) == 1:
            out_dir = Path(_h.folder_paths.get_folder_paths(cv_nodes.CONTROL_VECTORS_FOLDER)[0])
            out_path = out_dir / out_path
    else:
        out_dir = Path(_h.folder_paths.get_folder_paths(cv_nodes.CONTROL_VECTORS_FOLDER)[0])
        out_path = out_dir / cv.default_vector_filename(
            stem,
            family,
            pooling=args.pooling,
            prefix=prefix_meta,
            apply_holds=not bool(args.no_holds),
            n_holds=len(pair_set.holds) + len(applied_holds_make),
            loras=loras,
        )

    t_enc_done = time.perf_counter()
    saved = cv.save_vector(
        out_path,
        tensors_to_save,
        metadata,
        overwrite=bool(getattr(args, "overwrite", False)),
    )
    elapsed = time.perf_counter() - t0
    print(
        f"\n  timings     : encoder_load={t_clip - t0:.2f}s  refiner_load={t_ref - t_clip:.2f}s  "
        f"encode_and_refine={t_enc_done - t_ref:.2f}s  total={elapsed:.2f}s"
    )
    print(f"  saved       : {saved.name} ({saved.stat().st_size} bytes, {elapsed:.2f}s)")

    if (
        not args.out
        and not getattr(args, "dit", None)
        and not getattr(args, "unet", None)
        and not explicit_loras
    ):
        for sib_fam in req_fams:
            if sib_fam == family or sib_fam not in ("fl2va", "ref2va", "h3_image"):
                continue
            sib_dit_name = (
                h3_config.MODELS["unet_ref2va"]
                if sib_fam == "ref2va"
                else (h3_config.H3_IMAGE_UNET if sib_fam == "h3_image" else h3_config.MODELS["unet_fl2va"])
            )
            try:
                sib_dit_file = _h.folder_paths.get_full_path("diffusion_models", sib_dit_name)
            except Exception:
                sib_dit_file = None
            if not sib_dit_file or not Path(sib_dit_file).is_file():
                continue
            sib_dit_path = Path(sib_dit_file)
            sib_loras = _resolve_make_loras(sib_fam)
            sib_key = (
                str(sib_dit_path),
                str(args.refiner_device),
                tuple((l["file"], float(l["strength"])) for l in sib_loras),
            )
            if isinstance(ref_cache, dict) and sib_key in ref_cache:
                sib_ref_run = ref_cache[sib_key]
            else:
                sib_ref_run = cv_nodes.build_refiner_runner(
                    sib_dit_path, device=args.refiner_device, loras=sib_loras
                )
                if isinstance(ref_cache, dict):
                    ref_cache[sib_key] = sib_ref_run
            sib_recipe = cv_nodes.extract_model_recipe(
                None,
                None,
                dit_path_override=sib_dit_path,
                encoder_path_override=encoder_path,
                loras_override=sib_loras,
            )
            sib_all_ref = cv_nodes.run_refiner_batch(sib_ref_run, all_enc_make)
            sib_refined: list[tuple[torch.Tensor, torch.Tensor]] = []
            sib_ref_cens: list[dict[str, float]] = []
            sr_idx = 0
            for cp in raw_cached_pairs:
                s_ref_a, s_ref_b = sib_all_ref[sr_idx], sib_all_ref[sr_idx + 1]
                sr_idx += 2
                sib_refined.append((s_ref_a, s_ref_b))
                sib_ref_cens.append(cv.row_norm_census(s_ref_a, cp["tags_a"]))
                sib_ref_cens.append(cv.row_norm_census(s_ref_b, cp["tags_b"]))
            sib_refined_holds = []
            for _ch in raw_cached_holds:
                sib_refined_holds.append((sib_all_ref[sr_idx], sib_all_ref[sr_idx + 1]))
                sr_idx += 2
            # The encoder's own direction does not depend on the family: the first build's is reused below.
            sib_pooled = cv.pool_pair_set(
                raw_cached_pairs,
                sib_refined,
                raw_cached_holds,
                sib_refined_holds,
                pooling=args.pooling,
                unit_mean=use_unit_mean_make,
                include_encoder=False,
                min_erasure_pairs=min_er_make,
                contrastive_alpha=c_alpha_make,
            )
            sib_a_mat, sib_b_mat = sib_pooled.a_mat, sib_pooled.b_mat
            sib_tensors: dict[str, torch.Tensor] = {}
            if sib_pooled.hold_basis is not None:
                sib_tensors["holds.post_refiner"] = sib_pooled.hold_basis
            sib_final_vec = sib_pooled.vector
            sib_applied_holds: list[str] = []
            sib_nb = 0.0
            sib_na = 0.0
            if not args.no_holds and (hold_specs_make or hold_words_make):
                sib_final_vec, sib_applied_holds, sib_nb, sib_na = _apply_post_refiner_holds(
                    sib_final_vec,
                    family=sib_fam,
                    hold_specs=hold_specs_make,
                    hold_words=hold_words_make,
                    hold_alpha=hold_alpha_make,
                    prompt=tp_arg or None,
                    extra_basis=sib_tensors.get("holds.post_refiner"),
                    extra_dir=out_dir,
                )
            sib_tensors["vector.post_refiner"] = sib_final_vec
            cv.attach_erasure_tensors(sib_tensors, sib_pooled)
            if not args.no_holds and (hold_specs_make or hold_words_make):
                _apply_erasure_holds(
                    sib_tensors,
                    family=sib_fam,
                    hold_specs=hold_specs_make,
                    hold_words=hold_words_make,
                    hold_alpha=hold_alpha_make,
                    prompt=tp_arg or None,
                    extra_dir=out_dir,
                )
            sib_bus_ds: dict[str, Any] | None = None
            if (
                not bool(getattr(args, "no_bus_descaffold", False))
                and routing_bus_make in ("audio", "motion")
                and "erasure.vr" in sib_tensors
                and "erasure.diag" in sib_tensors
            ):
                bank_dir_sib = Path(_h.folder_paths.get_folder_paths(cv_nodes.CONTROL_VECTORS_FOLDER)[0]) / "bank"
                lb_sib = cv.load_look_bus_erasure_basis(
                    [d for d in (out_dir, bank_dir_sib) if d is not None and d.is_dir()],
                    family=sib_fam,
                )
                ds_sib = cv.descaffold_bus_erasure(
                    sib_tensors["erasure.vr"],
                    sib_tensors["erasure.diag"],
                    bus=routing_bus_make,
                    look_basis=lb_sib,
                    hold_basis=sib_tensors.get("holds.post_refiner"),
                )
                if ds_sib is not None:
                    sib_tensors["erasure.vr"], sib_tensors["erasure.diag"], ov0_s, ov1_s = ds_sib
                    sib_bus_ds = {"rank": int(lb_sib.shape[0]), "overlap_before": round(ov0_s, 4), "overlap_after": round(ov1_s, 6)}
            if "vector.encoder" in tensors_to_save:
                sib_tensors["vector.encoder"] = tensors_to_save["vector.encoder"]
            sib_gen = torch.Generator(device="cpu").manual_seed(int(args.seed))
            sib_qrep = cv.quality_report(sib_a_mat, sib_b_mat, w_vec, generator=sib_gen)
            if sib_bus_ds is not None:
                sib_qrep["bus_descaffold"] = sib_bus_ds
            if sib_pooled.hold_basis is not None or sib_applied_holds:
                hc_sib = cv.check_hold_conflict(
                    sib_pooled.raw_vec, sib_final_vec, b_side=pair_set.b_side, family=sib_fam, j_lens_mod=j_lens
                )
                sib_qrep["hold_conflict"] = hc_sib
                if hc_sib.get("warning"):
                    print(f"  WARNING: {stem} ({sib_fam}): {hc_sib['warning']}", file=sys.stderr)
            bank_dir_sib_o = Path(_h.folder_paths.get_folder_paths(cv_nodes.CONTROL_VECTORS_FOLDER)[0]) / "bank"
            sib_ortho_dirs = [d for d in (out_dir, bank_dir_sib_o) if d is not None and d.is_dir()]
            if sib_ortho_dirs:
                bv_sib = cv.load_family_bank_vectors(sib_ortho_dirs, family=sib_fam)
                bo_sib = cv.check_bank_orthogonality(sib_final_vec, stem=stem, bank_vectors=bv_sib)
                sib_qrep["bank_orthogonality"] = bo_sib
                if bo_sib.get("warning"):
                    print(f"  WARNING: {stem} ({sib_fam}): {bo_sib['warning']}", file=sys.stderr)
            if j_lens.bundle_available():
                try:
                    sib_qrep["j_lens_readout"] = j_lens.decode_vector(
                        sib_final_vec,
                        v_enc=sib_tensors.get("vector.encoder"),
                        space="post_refiner",
                        family=sib_fam,
                    )
                except Exception:
                    pass
            sib_raw_norm = float(torch.linalg.vector_norm(sib_final_vec.to(dtype=torch.float64)).item())
            sib_med_ref = float(sum(c["median_row_norm"] for c in sib_ref_cens) / len(sib_ref_cens))
            sib_points: dict[str, Any] = {
                "post_refiner": {
                    "unit": "mean_pair_difference",
                    "raw_norm": sib_raw_norm,
                    "median_row_norm": sib_med_ref,
                }
            }
            if "encoder" in points_meta:
                sib_points["encoder"] = dict(points_meta["encoder"])
            sib_prov = {
                k: v for k, v in metadata["provenance"].items() if k != "applied_holds"
            }
            if sib_applied_holds:
                sib_prov["applied_holds"] = {
                    "holds": sib_applied_holds,
                    "alpha": hold_alpha_make,
                    "norm_before": round(sib_nb, 4),
                    "norm_after_raw": round(sib_na, 4),
                }
            sib_meta = {
                **metadata,
                "family": sib_fam,
                "pairs": {
                    **pairs_dict_make,
                    "n_holds": 0
                    if args.no_holds
                    else (len(pair_set.holds) + len(sib_applied_holds)),
                },
                "recipe": sib_recipe,
                "points": sib_points,
                "quality_report": sib_qrep,
                "provenance": sib_prov,
            }
            sib_out = out_dir / cv.default_vector_filename(
                stem,
                sib_fam,
                pooling=args.pooling,
                prefix=prefix_meta,
                apply_holds=not bool(args.no_holds),
                n_holds=len(pair_set.holds) + len(sib_applied_holds),
                loras=sib_loras,
            )
            sib_saved = cv.save_vector(
                sib_out,
                sib_tensors,
                sib_meta,
                overwrite=bool(getattr(args, "overwrite", False)),
            )
            print(f"  saved       : {sib_saved.name} ({sib_saved.stat().st_size} bytes, sibling={sib_fam})")
    return 0



def cmd_from_md(args: argparse.Namespace) -> int:
    md_path = Path(args.md_path)
    if not md_path.is_file():
        raise ValueError(f"markdown file not found: {md_path}")

    out_target: str | Path = (
        Path(args.out) if getattr(args, "out", None) else cv_nodes.USER_PAIR_BANK_DIR
    )
    repaired_md = _repair_multichange_markdown_pairs(md_path.read_text(encoding="utf-8"))
    parsed = cv.parse_markdown_pairs(repaired_md)
    saved_toml = cv.write_markdown_to_toml(
        repaired_md,
        out_target,
        name=getattr(args, "name", None) or md_path.stem,
        mode=getattr(args, "mode", None),
        frame=getattr(args, "frame", "scene") or "scene",
        quality=getattr(args, "quality", None),
        a_side=getattr(args, "a_side", None),
        b_side=getattr(args, "b_side", None),
        test_prompt_out=getattr(args, "test_prompt_out", None),
        overwrite=bool(getattr(args, "overwrite", False)),
        bank_dir=cv_nodes.PROMPT_BANK_DIR,
    )
    pair_set = cv.load_pairs(saved_toml, bank_dir=cv_nodes.PROMPT_BANK_DIR)
    test_prompt = parsed["test_scene_prompt"]
    has_test_prompt = bool(test_prompt)

    print(f"=== Control Vector From-MD: {pair_set.name} ===")
    print(f"  md_file           : {_display_path(md_path)}")
    print(f"  saved_toml        : {_display_path(saved_toml)}")
    print(
        f"  name              : {pair_set.name}   mode: {pair_set.mode}   "
        f"frame: {pair_set.frame}   n_pairs: {len(pair_set.pairs)}"
    )
    if has_test_prompt:
        tp_msg = f"yes ({len(test_prompt.split())} words, {len(test_prompt)} chars)"
        if getattr(args, "test_prompt_out", None):
            tp_msg += f" -> {_display_path(Path(args.test_prompt_out))}"
    else:
        tp_msg = "no"
    print(f"  test_scene_prompt : {tp_msg}")
    print(f"  quality           : {pair_set.quality}")
    print(f"  a_side            : {pair_set.a_side}")
    print(f"  b_side            : {pair_set.b_side}")
    print(f"\n--- Pair Spans ({len(pair_set.pairs)} pairs) ---")
    for item in pair_set.pairs:
        sec_idx, sec_name = cv.differing_section_info(item.a, item.b, frame=pair_set.frame)
        wa = len(item.a_span.split())
        wb = len(item.b_span.split())
        print(
            f"  [{item.index:02d}] [sec {sec_idx}:{sec_name}] ({wa:2d}w -> {wb:2d}w) | "
            f"-{item.a_span[:48]!r} -> +{item.b_span[:48]!r}"
        )
    return 0


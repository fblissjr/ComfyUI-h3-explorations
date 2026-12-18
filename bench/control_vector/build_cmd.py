"""One-shot and batch `build` and `words` CLI commands for H3 control vectors."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import time
from typing import Any

from safetensors import safe_open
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
    _pair_set_to_markdown,
    _parse_lora_specs,
    _recommended_strength_text,
    _resolve_cli_target_prompt,
    _resolve_requested_families,
)

def _l49_cache_path(
    cache_dir: Path,
    stem: str,
    encoder_path: Path,
    pair_set: cv.PairSet,
    *,
    no_holds: bool,
) -> Path:
    enc_dig = cv.safetensors_recipe_digest(encoder_path)
    key_raw = f"l49_v1|{enc_dig}|{pair_set.sha256}|{int(bool(no_holds))}"
    digest = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:24]
    return cache_dir / f"{stem}__{digest}.pt"


def _strip_span_dict_for_cache(spans: dict[str, Any]) -> dict[str, torch.Tensor]:
    return {
        k: v.detach().to(device="cpu", dtype=torch.bool).contiguous()
        for k, v in spans.items()
        if isinstance(v, torch.Tensor) and v.ndim == 1
    }


def _restore_span_dict_from_cache(
    spans_plain: dict[str, torch.Tensor],
    tok_ids: list[int],
) -> dict[str, torch.Tensor]:
    out = {k: v.clone() for k, v in spans_plain.items()}
    if "scene" in out:
        setattr(out["scene"], "_h3_token_ids", tuple(int(i) for i in tok_ids))
    return out


def _save_l49_cache(
    cache_path: Path,
    cached_pairs: list[dict[str, Any]],
    cached_holds: list[dict[str, Any]],
    enc_censuses: list[dict[str, float]],
) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "pairs": [
            {
                "idx": int(cp["idx"]),
                "enc_a": cp["enc_a"].detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
                "enc_b": cp["enc_b"].detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
                "tags_a": cp["tags_a"].detach().to(device="cpu").contiguous(),
                "tags_b": cp["tags_b"].detach().to(device="cpu").contiguous(),
                "ids_a": [int(x) for x in cp["ids_a"]],
                "ids_b": [int(x) for x in cp["ids_b"]],
                "spans_a": _strip_span_dict_for_cache(cp["spans_a"]),
                "spans_b": _strip_span_dict_for_cache(cp["spans_b"]),
                "first_diff": int(cp["first_diff"]),
                "end_a": int(cp["end_a"]),
                "end_b": int(cp["end_b"]),
            }
            for cp in cached_pairs
        ],
        "holds": [
            {
                "idx": int(ch.get("idx", i)),
                "enc_a": ch["enc_a"].detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
                "enc_b": ch["enc_b"].detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
                "tags_a": ch["tags_a"].detach().to(device="cpu").contiguous(),
                "tags_b": ch["tags_b"].detach().to(device="cpu").contiguous(),
                "ids_a": [int(x) for x in ch["ids_a"]],
                "ids_b": [int(x) for x in ch["ids_b"]],
                "spans_a": _strip_span_dict_for_cache(ch["spans_a"]),
                "spans_b": _strip_span_dict_for_cache(ch["spans_b"]),
                "first_diff": int(ch["first_diff"]),
                "end_a": int(ch["end_a"]),
                "end_b": int(ch["end_b"]),
            }
            for i, ch in enumerate(cached_holds)
        ],
        "enc_censuses": enc_censuses,
    }
    tmp_path = cache_path.with_suffix(".pt.tmp")
    torch.save(payload, str(tmp_path))
    os.replace(tmp_path, cache_path)


def _load_l49_cache(
    cache_path: Path,
    pair_set: cv.PairSet,
    *,
    no_holds: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, float]], list[float]] | None:
    if not cache_path.is_file():
        return None
    try:
        data = torch.load(str(cache_path), map_location="cpu", weights_only=False)
        if not isinstance(data, dict) or data.get("version") != 1:
            return None
        raw_pairs = data.get("pairs") or []
        raw_holds = data.get("holds") or []
        exp_holds = () if no_holds else pair_set.holds
        if len(raw_pairs) != len(pair_set.pairs) or len(raw_holds) != len(exp_holds):
            return None
        cached_pairs: list[dict[str, Any]] = []
        for item, rp in zip(pair_set.pairs, raw_pairs):
            cached_pairs.append(
                {
                    "idx": int(rp["idx"]),
                    "item": item,
                    "enc_a": rp["enc_a"],
                    "enc_b": rp["enc_b"],
                    "tags_a": rp["tags_a"],
                    "tags_b": rp["tags_b"],
                    "ids_a": list(rp["ids_a"]),
                    "ids_b": list(rp["ids_b"]),
                    "spans_a": _restore_span_dict_from_cache(rp["spans_a"], rp["ids_a"]),
                    "spans_b": _restore_span_dict_from_cache(rp["spans_b"], rp["ids_b"]),
                    "first_diff": int(rp["first_diff"]),
                    "end_a": int(rp["end_a"]),
                    "end_b": int(rp["end_b"]),
                }
            )
        cached_holds: list[dict[str, Any]] = []
        for h_item, rh in zip(exp_holds, raw_holds):
            cached_holds.append(
                {
                    "idx": int(rh["idx"]),
                    "h_item": h_item,
                    "enc_a": rh["enc_a"],
                    "enc_b": rh["enc_b"],
                    "tags_a": rh["tags_a"],
                    "tags_b": rh["tags_b"],
                    "ids_a": list(rh["ids_a"]),
                    "ids_b": list(rh["ids_b"]),
                    "spans_a": _restore_span_dict_from_cache(rh["spans_a"], rh["ids_a"]),
                    "spans_b": _restore_span_dict_from_cache(rh["spans_b"], rh["ids_b"]),
                    "first_diff": int(rh["first_diff"]),
                    "end_a": int(rh["end_a"]),
                    "end_b": int(rh["end_b"]),
                }
            )
        return cached_pairs, cached_holds, list(data["enc_censuses"]), [float(p.weight) for p in pair_set.pairs]
    except Exception:
        return None


def _toml_bus_sort_key(toml_path: Path) -> tuple[int, str]:
    """Order `look` bus stems before `audio`/`motion` so freshly built Look PCs feed downstream de-scaffolding."""
    try:
        ps = cv.load_pairs(toml_path, bank_dir=cv_nodes.PROMPT_BANK_DIR)
        bus = str(getattr(ps.routing, "bus", "look")).strip().lower()
    except Exception:
        bus = "look"
    return (0 if bus == "look" else 1, toml_path.name)


def cmd_build(args: argparse.Namespace) -> int:
    if getattr(args, "build_all", False):
        toml_dir = Path(getattr(args, "toml_dir", None) or cv_nodes.PAIR_BANK_DIR)
        all_tomls = sorted(toml_dir.glob("*.toml"), key=_toml_bus_sort_key)
        if not all_tomls:
            raise ValueError(f"no .toml pair files found in {toml_dir}")
        encoder_name = getattr(args, "encoder", None) or h3_config.MODELS["clip"]
        t_batch_0 = time.perf_counter()
        clip_box: list[Any] = [getattr(args, "_clip_override", None)]
        refiner_cache: dict[Any, Any] = (
            args._refiner_cache
            if isinstance(getattr(args, "_refiner_cache", None), dict)
            else {}
        )
        look_basis_cache: dict[Any, torch.Tensor] = {}
        bank_vecs_cache: dict[Any, dict[str, torch.Tensor]] = {}
        all_rows: list[dict[str, Any]] = []
        print(
            f"=== Batch Building {len(all_tomls)} Control Vector Banks from {_display_path(toml_dir)} ==="
        )
        for toml_path in all_tomls:
            sub_args = argparse.Namespace(**vars(args))
            sub_args.build_all = False
            sub_args.source = str(toml_path)
            sub_args.name = None
            sub_args.output_name = ""
            sub_args._clip_override = clip_box[0]
            sub_args._clip_box = clip_box
            sub_args._refiner_cache = refiner_cache
            sub_args._look_basis_cache = look_basis_cache
            sub_args._bank_vecs_cache = bank_vecs_cache
            sub_args._summary_rows_out = all_rows
            cmd_build(sub_args)
        out_dir_batch = (
            Path(args.out_dir)
            if getattr(args, "out_dir", None)
            else Path(_h.folder_paths.get_folder_paths(cv_nodes.CONTROL_VECTORS_FOLDER)[0])
        )
        if out_dir_batch.is_dir():
            _refresh_dir_bank_orthogonality(out_dir_batch)
        if getattr(args, "_summary_rows_out", None) is not None:
            args._summary_rows_out.extend(all_rows)
        t_batch_elapsed = time.perf_counter() - t_batch_0
        print(
            f"\n=== Batch Build Complete: {len(all_rows)} vector file(s) from {len(all_tomls)} TOML bank(s) in {t_batch_elapsed:.2f}s ==="
        )
        return 0

    from_words_str = str(getattr(args, "from_words", "") or "").strip()
    if from_words_str:
        t_w0 = time.perf_counter()
        raw_stem = (getattr(args, "output_name", None) or getattr(args, "name", None) or "").strip()
        if not raw_stem:
            first_w = [w.strip().lower() for part in from_words_str.split(",") for w in part.split() if w.strip()]
            raw_stem = "_".join(first_w[:3]) if first_w else "word_vector"
        stem = "".join(c if (c.isalnum() or c == "_") else "_" for c in raw_stem.lower()).strip("_") or "word_vector"
        if not cv.NAME_RE.match(stem):
            raise ValueError(f"output vector stem must match [a-z0-9_]+, got {stem!r}")

        target_fams = _resolve_requested_families(getattr(args, "families", "fl2va"))
        out_dir = (
            Path(args.out_dir)
            if getattr(args, "out_dir", None)
            else Path(_h.folder_paths.get_folder_paths(cv_nodes.CONTROL_VECTORS_FOLDER)[0])
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        against_w = str(getattr(args, "against_words", "") or "").strip() or None
        hold_w = str(getattr(args, "hold_words", "") or "").strip() or None
        hold_alpha = float(getattr(args, "hold_alpha", 1.0))
        prompt_w = str(getattr(args, "prompt", "") or "").strip() or None

        summary_rows_w: list[dict[str, Any]] = []
        for fam in target_fams:
            synth = j_lens.synthesize_from_words(
                from_words_str,
                against_w,
                family=fam,
                hold_words=hold_w,
                alpha=hold_alpha,
                prompt=prompt_w,
            )
            loras_meta = j_lens._DEFAULT_RECIPES.get(fam, {}).get("loras")
            fname = cv.default_vector_filename(
                stem,
                fam,
                pooling="diff_span",
                loras=loras_meta,
            )
            saved = j_lens.save_synthesized_vector(out_dir / fname, synth, name=stem)
            r_norm = float(synth["readout"]["norm_after_holds"])
            summary_rows_w.append(
                {
                    "file": saved.name,
                    "family": fam,
                    "pooling": "diff_span (j_lens words)",
                    "raw_norm": r_norm,
                    "mpc": 1.0,
                    "split_half": 1.0,
                    "rec_strength": _recommended_strength_text(r_norm),
                    "j_lens": synth["readout"],
                }
            )
        if getattr(args, "_summary_rows_out", None) is not None:
            args._summary_rows_out.extend(summary_rows_w)
        elapsed_w = time.perf_counter() - t_w0
        print(
            f"\n=== Ready to Render in ComfyUI ({len(summary_rows_w)} word-synthesized vector file(s) built in {elapsed_w * 1000.0:.1f} ms on CPU) ==="
        )
        for row in summary_rows_w:
            jl = row.get("j_lens") or {}
            rd = jl.get("readiness") or {}
            print(
                f"  * {row['file']}\n"
                f"      family={row['family']}  pooling={row['pooling']}  "
                f"raw_norm={row['raw_norm']:.2f}  recommended strength: {row['rec_strength']}\n"
                f"      j_lens (+): {jl.get('pos_summary', '')}\n"
                f"      j_lens (-): {jl.get('neg_summary', '')}"
            )
            if rd:
                print(f"      readiness : {rd.get('summary', '')}")
                for rec_line in rd.get("recommendations", ()):
                    print(f"                  -> {rec_line}")
            pc = jl.get("prompt_coupling") or {}
            if pc:
                print(f"      coupling  : {pc.get('summary', '')}")
        return 0

    words_arg = str(getattr(args, "words", "") or "").strip()
    compiled_override: cv.PairSet | None = getattr(args, "_compiled_pair_set", None)

    if (
        not words_arg
        and compiled_override is None
        and (not getattr(args, "source", None) or not str(args.source).strip())
    ):
        raise ValueError("either a source (.md/.toml/stem), --from-words, --words, or --all is required for 'build'")

    raw_poolings = [p.strip() for p in str(args.pooling).split(",") if p.strip()]
    if not raw_poolings:
        raise ValueError("--pooling must specify at least one pooling mode")
    poolings: list[str] = []
    for pm in raw_poolings:
        if pm == "all":
            for cand in ("diff_span", "from_first_diff", "scene_text"):
                if cand not in poolings:
                    poolings.append(cand)
        elif pm in cv.VALID_POOLING:
            if pm not in poolings:
                poolings.append(pm)
        else:
            raise ValueError(
                f"pooling must be one of {cv.VALID_POOLING} or 'all', got {pm!r}"
            )

    resolved_pair_path: Path | None = None
    test_prompt_saved: Path | None = None
    stem_override = (getattr(args, "name", None) or getattr(args, "output_name", None) or "").strip() or None
    tp_arg = _resolve_cli_target_prompt(args)
    is_compiled_inplace = False

    if compiled_override is not None:
        pair_set = compiled_override
        is_compiled_inplace = str(pair_set.path).startswith("<compiled:")
    elif words_arg:
        pair_set = _compile_pair_set_from_args(args)
        is_compiled_inplace = True
        toml_out_arg = getattr(args, "toml_out", None) or (
            cv_nodes.USER_PAIR_BANK_DIR if getattr(args, "save_toml", False) else None
        )
        if toml_out_arg:
            t_out = Path(toml_out_arg)
            if t_out.suffix.lower() != ".toml":
                t_out = t_out / f"{pair_set.name}.toml"
            md_doc_for_toml = _pair_set_to_markdown(None, pair_set)
            resolved_pair_path = cv.write_markdown_to_toml(
                md_doc_for_toml,
                t_out,
                name=t_out.stem,
                mode=pair_set.mode,
                frame=pair_set.frame,
                quality=getattr(args, "quality", None) or pair_set.quality,
                a_side=getattr(args, "a_side", None) or pair_set.a_side,
                b_side=getattr(args, "b_side", None) or pair_set.b_side,
                overwrite=bool(getattr(args, "overwrite", False)),
                bank_dir=cv_nodes.PROMPT_BANK_DIR,
            )
            pair_set = cv.load_pairs(resolved_pair_path, bank_dir=cv_nodes.PROMPT_BANK_DIR)
    else:
        src_arg = str(args.source).strip()
        src_path = Path(src_arg)
        if src_path.suffix.lower() == ".md" or (src_path.is_file() and src_arg.lower().endswith(".md")):
            if not src_path.is_file():
                raise ValueError(f"markdown file not found: {src_path}")
            md_text = _repair_multichange_markdown_pairs(src_path.read_text(encoding="utf-8"))
            parsed = cv.parse_markdown_pairs(md_text)
            toml_target_path = (
                Path(args.toml_out) if getattr(args, "toml_out", None) else cv_nodes.USER_PAIR_BANK_DIR
            )
            eff_stem = (
                stem_override
                if stem_override
                else (toml_target_path.stem if toml_target_path.suffix.lower() == ".toml" else src_path.stem)
            )
            tp_out = getattr(args, "test_prompt_out", None)
            if tp_out is None and parsed.get("test_scene_prompt"):
                base_dir = toml_target_path if toml_target_path.suffix.lower() != ".toml" else toml_target_path.parent
                tp_out = base_dir / f"{eff_stem}_test_prompt.txt"
            try:
                resolved_pair_path = cv.write_markdown_to_toml(
                    md_text,
                    toml_target_path,
                    name=eff_stem,
                    mode=getattr(args, "mode", None),
                    frame=getattr(args, "frame", "scene") or "scene",
                    quality=getattr(args, "quality", None),
                    a_side=getattr(args, "a_side", None),
                    b_side=getattr(args, "b_side", None),
                    test_prompt_out=tp_out,
                    overwrite=bool(getattr(args, "overwrite", False)),
                    bank_dir=cv_nodes.PROMPT_BANK_DIR,
                )
            except (ValueError, FileExistsError) as exc:
                if "already exists" not in str(exc):
                    raise
                cand_toml = (
                    toml_target_path
                    if toml_target_path.suffix.lower() == ".toml"
                    else toml_target_path / f"{eff_stem}.toml"
                )
                if not cand_toml.is_file():
                    raise
                existing_ps = cv.load_pairs(cand_toml, bank_dir=cv_nodes.PROMPT_BANK_DIR)
                existing_ab = [(round(float(p.weight), 6), p.a, p.b) for p in existing_ps.pairs]
                new_ab = [(round(float(p.get("weight", 1.0)), 6), p["a"], p["b"]) for p in parsed["pairs"]]
                existing_holds = [(h.group, h.a, h.b) for h in existing_ps.holds]
                new_holds = [(h["group"], h["a"], h["b"]) for h in parsed.get("holds", [])]
                if existing_ab != new_ab or existing_holds != new_holds:
                    raise
                resolved_pair_path = cand_toml
                if tp_out is not None and parsed.get("test_scene_prompt"):
                    Path(tp_out).parent.mkdir(parents=True, exist_ok=True)
                    Path(tp_out).write_text(parsed["test_scene_prompt"] + "\n", encoding="utf-8")
            if tp_out is not None and Path(tp_out).is_file():
                test_prompt_saved = Path(tp_out)
            pair_set = cv.load_pairs(resolved_pair_path, bank_dir=cv_nodes.PROMPT_BANK_DIR)
        else:
            resolved_pair_path = cv_nodes.resolve_pair_file_path(src_arg)
            pair_set = cv.load_pairs(resolved_pair_path, bank_dir=cv_nodes.PROMPT_BANK_DIR)
        if tp_arg:
            raise ValueError(
                "--target-prompt requires --words (or use 'from-prompt'); .toml/.md pair files are not spliced into --target-prompt"
            )

    stem = (getattr(args, "output_name", None) or getattr(args, "name", None) or pair_set.name).strip()
    if not cv.NAME_RE.match(stem):
        raise ValueError(f"output vector stem must match [a-z0-9_]+, got {stem!r}")

    dit_arg = getattr(args, "dit", None) or getattr(args, "unet", None)
    if dit_arg:
        family_targets = [("custom", str(dit_arg))]
    else:
        auto_fam = "ref2va" if (getattr(args, "ref_images", None) or pair_set.mode == "ref2va") else "fl2va"
        req_fams = _resolve_requested_families(getattr(args, "families", "fl2va"), auto_family=auto_fam)
        family_targets = [
            (
                f,
                h3_config.MODELS["unet_ref2va"]
                if f == "ref2va"
                else (h3_config.H3_IMAGE_UNET if f == "h3_image" else h3_config.MODELS["unet_fl2va"]),
            )
            for f in req_fams
        ]

    encoder_name = getattr(args, "encoder", None) or h3_config.MODELS["clip"]
    encoder_path = Path(_h.folder_paths.get_full_path_or_raise("text_encoders", encoder_name))

    t0 = time.perf_counter()
    l49_cache_dir_raw = getattr(args, "l49_cache_dir", None)
    l49_cache_path: Path | None = None
    cached_l49_hit = None
    if l49_cache_dir_raw and not getattr(args, "ref_images", None):
        l49_cache_path = _l49_cache_path(
            Path(l49_cache_dir_raw),
            stem,
            encoder_path,
            pair_set,
            no_holds=bool(getattr(args, "no_holds", False)),
        )
        cached_l49_hit = _load_l49_cache(
            l49_cache_path,
            pair_set,
            no_holds=bool(getattr(args, "no_holds", False)),
        )

    clip = None
    if cached_l49_hit is None:
        clip_box_shared = getattr(args, "_clip_box", None)
        if isinstance(clip_box_shared, list) and clip_box_shared and clip_box_shared[0] is not None:
            clip = clip_box_shared[0]
        else:
            clip = getattr(args, "_clip_override", None) or _h._load_clip(encoder_name, device=args.device)
            if isinstance(clip_box_shared, list) and clip_box_shared:
                clip_box_shared[0] = clip
    t_clip = time.perf_counter()

    encoded_refs = None
    if getattr(args, "ref_images", None):
        imgs = [s.strip() for s in str(args.ref_images).split(",") if s.strip()]
        encoded_refs = _h._load_encoded_references(
            clip, h3_config.MODELS["video_vae"], imgs
        )

    if encoded_refs is not None:
        ref_hash = hashlib.sha256()
        for sp in getattr(encoded_refs, "spans", ()):
            ref_hash.update(cv._tensor_bf16_bytes(sp.rows))
        prefix_meta: Any = {"references_sha256": ref_hash.hexdigest()}
    else:
        prefix_meta = "none"

    print(f"=== Control Vector One-Shot Build: {stem} ===")
    pairs_label = _display_path(resolved_pair_path) if resolved_pair_path is not None else str(pair_set.path)
    print(f"  pairs_toml        : {pairs_label} ({len(pair_set.pairs)} pairs)")
    is_compiled_inplace = is_compiled_inplace or str(pair_set.path).startswith("<compiled:")
    force_low_erasure = bool(getattr(args, "force_low_pair_erasure", False))
    min_erasure_pairs = cv.MIN_ERASURE_PAIRS if (is_compiled_inplace and not force_low_erasure) else 1
    if is_compiled_inplace and len(pair_set.pairs) < cv.MIN_ERASURE_PAIRS and not force_low_erasure:
        print(
            f"  WARNING: {stem}: skipping Pole-A subspace erasure on low-pair compiled build "
            f"(n_pairs={len(pair_set.pairs)} < {cv.MIN_ERASURE_PAIRS}; pass --bank-scenes 8 to span "
            "multi-scene Pole-A variance, or --force-low-pair-erasure to override)",
            file=sys.stderr,
        )
    if test_prompt_saved is not None:
        print(f"  test_prompt_file  : {_display_path(test_prompt_saved)}")
    print(f"  poolings          : {', '.join(poolings)}")
    enc_note = "L49 cache hit" if cached_l49_hit is not None else f"loaded in {t_clip - t0:.2f}s"
    print(f"  encoder           : {encoder_path.name} ({enc_note})")

    # Encode all pairs and holds once through Qwen3-VL layers.49 (or load from --l49-cache-dir)
    t_enc_start = time.perf_counter()
    if cached_l49_hit is not None:
        cached_pairs, cached_holds, enc_censuses, weights_list = cached_l49_hit
        print(f"\n--- Loaded {len(pair_set.pairs)} Cached L49 Pairs ({l49_cache_path.name}) ---")
    else:
        print(f"\n--- Encoding {len(pair_set.pairs)} Contrastive Pairs (Single Pass) ---")
        cached_pairs, cached_holds, enc_censuses, weights_list = _h._encode_pair_set_through_clip(
            clip,
            pair_set,
            encoded_refs=encoded_refs,
            no_holds=bool(getattr(args, "no_holds", False)),
            log_rows=True,
        )
        if l49_cache_path is not None:
            _save_l49_cache(l49_cache_path, cached_pairs, cached_holds, enc_censuses)
    t_enc_done = time.perf_counter()
    if cached_l49_hit is None and torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"  encoded {len(pair_set.pairs)} pairs in {t_enc_done - t_enc_start:.2f}s")

    w_vec = torch.tensor(weights_list, dtype=torch.float32)
    median_enc_row_norm_ex0 = float(
        sum(c["median_row_norm_ex_row0"] for c in enc_censuses) / len(enc_censuses)
    )
    if resolved_pair_path is not None:
        try:
            rel_pair_path = str(resolved_pair_path.relative_to(REPO_ROOT))
        except ValueError:
            rel_pair_path = resolved_pair_path.name
    else:
        rel_pair_path = str(pair_set.path)

    out_dir = (
        Path(args.out_dir)
        if getattr(args, "out_dir", None)
        else Path(_h.folder_paths.get_folder_paths(cv_nodes.CONTROL_VECTORS_FOLDER)[0])
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, Any]] = []
    hold_specs_build = getattr(args, "hold", None)
    hold_words_build = str(getattr(args, "hold_words", "") or "").strip() or None
    hold_alpha_build = float(getattr(args, "hold_alpha", 1.0))
    prompt_build = str(getattr(args, "prompt", "") or tp_arg or "").strip() or None

    for fam_hint, dit_name in family_targets:
        dit_path = Path(_h.folder_paths.get_full_path_or_raise("diffusion_models", dit_name))
        family = cv.detect_family(dit_path)
        if getattr(args, "no_lora", False):
            loras: list[dict[str, Any]] = []
        elif getattr(args, "lora", None):
            loras = _parse_lora_specs(args.lora)
        elif dit_arg or family == "h3_image" or fam_hint == "h3_image":
            loras = []
        else:
            default_lora_name = (
                h3_config.PIKA_REF2VA_SVD995_LORA
                if (family == "ref2va" or fam_hint == "ref2va")
                else h3_config.PIKA_FL2VA_SVD995_LORA
            )
            loras = _parse_lora_specs([f"{default_lora_name}:1.0"])

        ref_cache = getattr(args, "_refiner_cache", None)
        cache_key = (
            str(dit_path),
            str(encoder_path),
            str(args.refiner_device),
            json.dumps(loras, sort_keys=True),
        )
        if isinstance(ref_cache, dict) and cache_key in ref_cache:
            family, recipe, refiner_run = ref_cache[cache_key]
        else:
            recipe = cv_nodes.extract_model_recipe(
                None,
                None,
                dit_path_override=dit_path,
                encoder_path_override=encoder_path,
                loras_override=loras,
            )
            refiner_run = cv_nodes.build_refiner_runner(
                dit_path, device=args.refiner_device, loras=loras
            )
            if isinstance(ref_cache, dict):
                ref_cache[cache_key] = (family, recipe, refiner_run)

        # Refine all pairs & holds in one batch for this (family, lora) target
        all_enc_for_ref = [t for cp in cached_pairs for t in (cp["enc_a"], cp["enc_b"])] + [
            t for ch in cached_holds for t in (ch["enc_a"], ch["enc_b"])
        ]
        all_ref_out = cv_nodes.run_refiner_batch(refiner_run, all_enc_for_ref)
        refined_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        ref_censuses: list[dict[str, float]] = []
        r_idx = 0
        for cp in cached_pairs:
            ra, rb = all_ref_out[r_idx], all_ref_out[r_idx + 1]
            r_idx += 2
            refined_pairs.append((ra, rb))
            ref_censuses.append(cv.row_norm_census(ra, cp["tags_a"]))
            ref_censuses.append(cv.row_norm_census(rb, cp["tags_b"]))
        median_ref_row_norm = float(
            sum(c["median_row_norm"] for c in ref_censuses) / len(ref_censuses)
        )

        refined_holds: list[tuple[torch.Tensor, torch.Tensor]] = []
        for _ch in cached_holds:
            refined_holds.append((all_ref_out[r_idx], all_ref_out[r_idx + 1]))
            r_idx += 2

        for pool_mode in poolings:
            # The one pair build, shared with the node (`control_vectors.pool_pair_set`).
            use_unit_mean = bool(getattr(args, "unit_mean", False))
            contrastive_alpha = float(getattr(args, "contrastive_alpha", cv.DEFAULT_CONTRASTIVE_ALPHA))
            pooled = cv.pool_pair_set(
                cached_pairs,
                refined_pairs,
                cached_holds,
                refined_holds,
                pooling=pool_mode,
                unit_mean=use_unit_mean,
                include_encoder=bool(getattr(args, "include_encoder", True)),
                min_erasure_pairs=min_erasure_pairs,
                contrastive_alpha=contrastive_alpha,
            )
            a_mat, b_mat = pooled.a_mat, pooled.b_mat
            pair_spans = pooled.pair_spans
            final_vec = pooled.vector
            tensors_to_save: dict[str, torch.Tensor] = {}
            if pooled.hold_basis is not None:
                tensors_to_save["holds.post_refiner"] = pooled.hold_basis

            applied_holds_build: list[str] = []
            norm_bef_build = 0.0
            norm_aft_build = 0.0
            if not getattr(args, "no_holds", False) and (hold_specs_build or hold_words_build):
                final_vec, applied_holds_build, norm_bef_build, norm_aft_build = _apply_post_refiner_holds(
                    final_vec,
                    family=family,
                    hold_specs=hold_specs_build,
                    hold_words=hold_words_build,
                    hold_alpha=hold_alpha_build,
                    prompt=prompt_build,
                    extra_basis=tensors_to_save.get("holds.post_refiner"),
                    extra_dir=out_dir,
                )

            tensors_to_save["vector.post_refiner"] = final_vec
            cv.attach_erasure_tensors(tensors_to_save, pooled)
            if not getattr(args, "no_holds", False) and (hold_specs_build or hold_words_build):
                _apply_erasure_holds(
                    tensors_to_save,
                    family=family,
                    hold_specs=hold_specs_build,
                    hold_words=hold_words_build,
                    hold_alpha=hold_alpha_build,
                    prompt=prompt_build,
                    extra_dir=out_dir,
                )

            # Automatic cross-bus visual de-scaffolding (LookPC16 projected out of audio/motion erasure.vr)
            routing_bus = str(getattr(pair_set.routing, "bus", "look")).strip().lower()
            bus_descaffold_info: dict[str, Any] | None = None
            if (
                not bool(getattr(args, "no_bus_descaffold", False))
                and routing_bus in ("audio", "motion")
                and "erasure.vr" in tensors_to_save
                and "erasure.diag" in tensors_to_save
            ):
                default_bank_dir = (
                    Path(_h.folder_paths.get_folder_paths(cv_nodes.CONTROL_VECTORS_FOLDER)[0]) / "bank"
                )
                basis_dirs = [out_dir]
                if default_bank_dir.is_dir() and default_bank_dir.resolve() != out_dir.resolve():
                    basis_dirs.append(default_bank_dir)
                lb_cache = getattr(args, "_look_basis_cache", None)
                lb_key = (tuple(str(d.resolve()) for d in basis_dirs), family)
                if isinstance(lb_cache, dict) and lb_key in lb_cache:
                    look_basis = lb_cache[lb_key]
                else:
                    look_basis = cv.load_look_bus_erasure_basis(basis_dirs, family=family)
                    if isinstance(lb_cache, dict):
                        lb_cache[lb_key] = look_basis
                ds_res = cv.descaffold_bus_erasure(
                    tensors_to_save["erasure.vr"],
                    tensors_to_save["erasure.diag"],
                    bus=routing_bus,
                    look_basis=look_basis,
                    hold_basis=tensors_to_save.get("holds.post_refiner"),
                )
                if ds_res is not None:
                    vr_ds, dg_ds, ov0, ov1 = ds_res
                    tensors_to_save["erasure.vr"] = vr_ds
                    tensors_to_save["erasure.diag"] = dg_ds
                    bus_descaffold_info = {
                        "rank": int(look_basis.shape[0]),
                        "overlap_before": round(ov0, 4),
                        "overlap_after": round(ov1, 6),
                    }

            gen = torch.Generator(device="cpu").manual_seed(int(args.seed))
            q_report = cv.quality_report(a_mat, b_mat, w_vec, generator=gen)
            if bus_descaffold_info is not None:
                q_report["bus_descaffold"] = bus_descaffold_info
            raw_norm_before_holds = float(torch.linalg.vector_norm(pooled.raw_vec.to(dtype=torch.float64)).item())
            raw_norm = float(torch.linalg.vector_norm(final_vec.to(dtype=torch.float64)).item())
            hold_conflict_info: dict[str, Any] | None = None
            if raw_norm_before_holds > 1e-6 and (pooled.hold_basis is not None or applied_holds_build):
                hold_conflict_info = cv.check_hold_conflict(
                    pooled.raw_vec,
                    final_vec,
                    b_side=pair_set.b_side,
                    family=family,
                    j_lens_mod=j_lens,
                )
                q_report["hold_conflict"] = hold_conflict_info
                if hold_conflict_info.get("warning"):
                    print(f"  WARNING: {stem} ({family}): {hold_conflict_info['warning']}", file=sys.stderr)

            # Bank cross-vector orthogonality gate (< 2 ms CPU, cached across batch builds)
            bv_cache = getattr(args, "_bank_vecs_cache", None)
            bv_key = (str(out_dir.resolve()), family)
            if isinstance(bv_cache, dict) and bv_key in bv_cache:
                bank_vecs = bv_cache[bv_key]
            else:
                bank_vecs = cv.load_family_bank_vectors(out_dir, family=family)
                if isinstance(bv_cache, dict):
                    bv_cache[bv_key] = bank_vecs
            bank_ortho_info = cv.check_bank_orthogonality(
                final_vec, stem=stem, bank_vectors=bank_vecs
            )
            q_report["bank_orthogonality"] = bank_ortho_info
            if bank_ortho_info.get("warning"):
                print(f"  WARNING: {stem} ({family}): {bank_ortho_info['warning']}", file=sys.stderr)

            points_meta: dict[str, Any] = {
                "post_refiner": {
                    "unit": "mean_pair_difference",
                    "raw_norm": raw_norm,
                    "raw_norm_before_holds": raw_norm_before_holds,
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

            jl_build_readout: dict[str, Any] | None = None
            if j_lens.bundle_available():
                try:
                    jl_build_readout = j_lens.decode_vector(
                        final_vec,
                        v_enc=tensors_to_save.get("vector.encoder"),
                        space="post_refiner",
                        family=family,
                        top_k=12,
                    )
                    if pooled.hold_basis is not None or applied_holds_build:
                        jl_build_readout["norm_before_holds"] = round(raw_norm_before_holds, 4)
                        jl_build_readout["norm_after_holds"] = round(raw_norm, 4)
                        jl_build_readout["alpha"] = float(hold_alpha_build if applied_holds_build else 1.0)
                    if "erasure.vr" in tensors_to_save and "erasure.diag" in tensors_to_save:
                        jl_build_readout["erasure_readout"] = j_lens.decode_erasure_payload(
                            final_vec,
                            tensors_to_save["erasure.vr"],
                            tensors_to_save["erasure.diag"],
                            erasure_mu_d=tensors_to_save.get("erasure.mu_d"),
                            v1d_readout=jl_build_readout,
                            family=family,
                        )
                    jl_build_readout["b_side_alignment"] = j_lens.check_b_side_alignment(
                        jl_build_readout,
                        pair_set.b_side,
                        a_side=pair_set.a_side,
                        erasure_readout=jl_build_readout.get("erasure_readout"),
                    )
                    if prompt_build:
                        jl_build_readout["prompt_coupling"] = j_lens.analyze_prompt_coupling(
                            final_vec,
                            prompt_build,
                            readout=jl_build_readout,
                            family=family,
                        )
                    q_report["j_lens_readout"] = jl_build_readout
                except Exception:
                    jl_build_readout = None

            measured_mode = "ref2va" if encoded_refs is not None else pair_set.mode
            saved_words = getattr(args, "_words_spec_saved", None)
            pairs_dict_build = cv.pairs_record(
                pair_set,
                path=rel_pair_path,
                pair_spans=pair_spans,
                n_holds=len(cached_holds) + len(applied_holds_build),
                inline=resolved_pair_path is None,
                words_spec=(
                    str(words_arg)
                    if isinstance(words_arg, str) and words_arg.strip()
                    else (saved_words if isinstance(saved_words, str) else None)
                ),
            )
            metadata: dict[str, Any] = {
                "format": cv.FORMAT_VERSION,
                "name": stem,
                "quality": pair_set.quality,
                "family": family,
                "pairs": pairs_dict_build,
                "recipe": recipe,
                "measured_under": {
                    "mode": measured_mode,
                    "frame": pair_set.frame,
                    "prefix": prefix_meta,
                    "pooling": pool_mode,
                    **(
                        {"erasure_contrastive_alpha": float(contrastive_alpha)}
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
                                "holds": applied_holds_build,
                                "alpha": hold_alpha_build,
                                "norm_before": round(norm_bef_build, 4),
                                "norm_after_raw": round(norm_aft_build, 4),
                            }
                        }
                        if applied_holds_build
                        else {}
                    ),
                },
            }
            cv.merge_toml_metadata_into_vector(metadata, pair_set)

            fname = cv.default_vector_filename(
                stem,
                family,
                pooling=pool_mode,
                prefix=prefix_meta,
                apply_holds=not bool(getattr(args, "no_holds", False)),
                n_holds=len(pair_set.holds) + len(applied_holds_build),
                loras=loras,
            )
            out_path = out_dir / fname
            saved = cv.save_vector(
                out_path,
                tensors_to_save,
                metadata,
                overwrite=bool(getattr(args, "overwrite", False)),
            )
            # Keep batch caches fresh: update bank_vecs with new direction & invalidate Look basis on Look saves
            if isinstance(bv_cache, dict) and bv_key in bv_cache and raw_norm > 1e-12:
                bv_cache[bv_key][stem] = final_vec.detach().to(device="cpu", dtype=torch.float64).flatten() / raw_norm
            lb_cache_post = getattr(args, "_look_basis_cache", None)
            if isinstance(lb_cache_post, dict) and routing_bus == "look":
                for k_lb in [k for k in lb_cache_post if k[1] == family]:
                    lb_cache_post.pop(k_lb, None)
            # The band for the node's default norm-matched erasure/additive modes; the per-vector band for mode
            # `add` is in `rec_strength`'s text. Both from `control_vectors.strength_ranges`.
            rec_band = [round(x, 2) for x in cv.strength_ranges(raw_norm)[0]]
            mpc_raw = q_report.get("mean_pairwise_cosine")
            sh_raw = q_report.get("split_half_cosine")
            d_mat = (b_mat - a_mat).to(dtype=torch.float64)
            mean_d_sq = float(torch.mean(torch.sum(d_mat ** 2, dim=-1)).item()) if d_mat.numel() else 0.0
            mean_d_norm = float(torch.mean(torch.linalg.vector_norm(d_mat, dim=-1)).item()) if d_mat.numel() else 0.0
            mu_d_tensor = tensors_to_save.get("erasure.mu_d")
            mu_d_norm = (
                float(torch.linalg.vector_norm(mu_d_tensor.to(dtype=torch.float64)).item())
                if mu_d_tensor is not None
                else float(torch.linalg.vector_norm(d_mat.mean(dim=0)).item())
            )
            erasure_rank = int(tensors_to_save["erasure.vr"].shape[0]) if "erasure.vr" in tensors_to_save else 0
            one_d_energy_pct = (100.0 * (mu_d_norm ** 2) / max(mean_d_sq, 1e-12)) if mean_d_sq > 1e-12 else 0.0
            mu_over_e_d = (mu_d_norm / max(mean_d_norm, 1e-12)) if mean_d_norm > 1e-12 else 0.0
            summary_rows.append(
                {
                    "file": saved.name,
                    "family": family,
                    "pooling": pool_mode,
                    "raw_norm": raw_norm,
                    "vector_norm": raw_norm,
                    "mpc": float(mpc_raw) if mpc_raw is not None else None,
                    "split_half": float(sh_raw) if sh_raw is not None else None,
                    "split_half_cosine": float(sh_raw) if sh_raw is not None else None,
                    "per_pair_cosine": [round(float(x), 4) for x in q_report["per_pair_cosine"]],
                    "pair_spans": pair_spans,
                    "rec_strength": _recommended_strength_text(raw_norm),
                    "recommended_strength_band": rec_band,
                    "erasure_rank": erasure_rank,
                    "one_d_energy_pct": round(one_d_energy_pct, 1),
                    "mu_over_e_d": round(mu_over_e_d, 3),
                    "bus_descaffold": bus_descaffold_info,
                    "hold_conflict": hold_conflict_info,
                    "bank_orthogonality": bank_ortho_info,
                    "j_lens": jl_build_readout,
                }
            )

    if getattr(args, "_summary_rows_out", None) is not None:
        args._summary_rows_out.extend(summary_rows)
    elif getattr(args, "_bank_vecs_cache", None) is None and out_dir.is_dir():
        _refresh_dir_bank_orthogonality(out_dir)
    elapsed = time.perf_counter() - t0
    print(f"\n=== Ready to Render in ComfyUI ({len(summary_rows)} vector file(s) built in {elapsed:.2f}s) ===")
    for row in summary_rows:
        cos_s = f"{row['mpc']:.4f}" if row.get("mpc") is not None else "n/a (1 pair)"
        sh_s = f"{row['split_half']:.4f}" if row.get("split_half") is not None else "n/a (1 pair)"
        ppc = row.get("per_pair_cosine") or []
        min_ppc = min(ppc) if ppc else None
        weak_reasons: list[str] = []
        if row.get("mpc") is not None and row["mpc"] < 0.62:
            weak_reasons.append(f"mpc={row['mpc']:.3f}<0.62")
        if row.get("split_half") is not None and row["split_half"] < 0.88:
            weak_reasons.append(f"split_half={row['split_half']:.3f}<0.88")
        if min_ppc is not None and min_ppc < 0.50:
            weak_reasons.append(f"min_ppc={min_ppc:.3f}<0.50")
        jl_row = row.get("j_lens")
        b_aln = jl_row.get("b_side_alignment") or {} if isinstance(jl_row, dict) else {}
        health_s = f"WEAK ({', '.join(weak_reasons)})" if weak_reasons else "PASS"
        if b_aln.get("warning"):
            health_s += " [j_lens eyeball note]"
        er_rank = int(row.get("erasure_rank") or 0)
        er_note = (
            f"  erasure=r{er_rank} 1D_E={row['one_d_energy_pct']:.1f}% |mu_d|/E|d|={row['mu_over_e_d']:.3f}"
            if er_rank > 0
            else ""
        )
        print(
            f"  * {row['file']}\n"
            f"      family={row['family']}  pooling={row['pooling']}  "
            f"raw_norm={row['raw_norm']:.2f}  cos={cos_s} (split_half={sh_s}){er_note}  health={health_s}\n"
            f"      recommended strength: {row['rec_strength']}"
        )
        if isinstance(jl_row, dict) and jl_row.get("pos_summary"):
            print(f"      j_lens (+): {jl_row['pos_summary']}")
            print(f"      j_lens (-): {jl_row['neg_summary']}")
            if b_aln.get("warning"):
                print(f"      WARNING   : {b_aln['warning']}")
        ds_row = row.get("bus_descaffold")
        if isinstance(ds_row, dict):
            print(
                f"      bus_hygiene: LookPC{ds_row['rank']} overlap "
                f"{ds_row['overlap_before']*100:.1f}% -> {ds_row['overlap_after']*100:.2f}%"
            )
        hc_row = row.get("hold_conflict")
        if isinstance(hc_row, dict) and hc_row.get("warning"):
            print(f"      HOLD WARN : {hc_row['warning']}")
        bo_row = row.get("bank_orthogonality")
        if isinstance(bo_row, dict) and bo_row.get("warning"):
            print(f"      ORTHO WARN: {bo_row['warning']}")
    if test_prompt_saved is not None:
        print(f"\n  Test Scene Prompt saved to: {_display_path(test_prompt_saved)}")
    return 0



def cmd_words(args: argparse.Namespace) -> int:
    """Synthesize fl2va + ref2va control vectors directly from plain English words in < 2 ms via J-Lens."""
    args.from_words = args.pos_words
    args.build_all = False
    return cmd_build(args)


def _extract_hold_words_from_meta(meta: dict[str, Any]) -> tuple[str | None, float]:
    prov = meta.get("provenance") or {}
    ah = prov.get("applied_holds")
    if not isinstance(ah, dict):
        return None, 1.0
    alpha = float(ah.get("alpha", 1.0))
    word_parts: list[str] = []
    for item in ah.get("holds") or ():
        s = str(item).strip()
        if s.startswith("words:"):
            w = s.split("words:", 1)[1].strip()
            if w:
                word_parts.append(w)
    return (", ".join(word_parts) if word_parts else None), alpha


def _resolve_existing_toml_from_meta(meta: dict[str, Any], toml_dir: Path) -> Path | None:
    stem = str(meta.get("name", "")).strip()
    pairs_path = str((meta.get("pairs") or {}).get("path", "")).strip()
    if pairs_path and pairs_path.endswith(".toml") and not pairs_path.startswith("<"):
        for cand in (Path(pairs_path), REPO_ROOT / pairs_path, toml_dir / Path(pairs_path).name):
            if cand.is_file():
                return cand
    if stem:
        bank_cand = toml_dir / f"{stem}.toml"
        if bank_cand.is_file():
            return bank_cand
    return None


def _iter_vector_safetensors(vec_dir: Path) -> list[Path]:
    """List `.safetensors` files recursively inside `vec_dir`, excluding `j_lens/`, `midlayer/`, and hidden/retired subtrees."""
    if not vec_dir.is_dir():
        return []
    return sorted(
        p
        for p in vec_dir.rglob("*.safetensors")
        if not any(
            part in ("j_lens", "midlayer") or part.startswith(("_", "."))
            for part in p.relative_to(vec_dir).parts[:-1]
        )
    )


def _existing_families_for_items(
    items: Sequence[tuple[Path, dict[str, torch.Tensor], dict[str, Any]]],
    *,
    default: str = "fl2va",
) -> str:
    """Return existing `(fl2va / ref2va / h3_image)` family selector preserved from saved `.safetensors` metadata."""
    fams = sorted(
        {str(m.get("family", "")) for _, _, m in items if m.get("family") in ("fl2va", "ref2va", "h3_image")}
    )
    if fams == ["fl2va", "ref2va"]:
        return "both"
    return ",".join(fams) if fams else default


def _has_erasure_tensors(tensors: Mapping[str, torch.Tensor]) -> bool:
    """Return True when paired `erasure.vr` and `erasure.diag` tensors are present."""
    return "erasure.vr" in tensors and "erasure.diag" in tensors


def cmd_rebuild(args: argparse.Namespace) -> int:
    """Rebuild all control vectors in a folder (defaults to `models/control_vectors/`
    + `prompt_bank/control_vectors/`) or a single specified control vector with zero
    hardcoded vector names."""
    t_start = time.perf_counter()
    raw_target = (
        getattr(args, "vector_target", None)
        or getattr(args, "target", None)
        or ""
    )
    raw_target = str(raw_target).strip()

    default_vec_dir = Path(
        getattr(args, "vec_dir", None)
        or getattr(args, "out_dir", None)
        or _h.folder_paths.get_folder_paths(cv_nodes.CONTROL_VECTORS_FOLDER)[0]
    )
    default_toml_dir = Path(getattr(args, "toml_dir", None) or cv_nodes.PAIR_BANK_DIR)
    encoder_name = getattr(args, "encoder", None) or h3_config.MODELS["clip"]
    clip_box: list[Any] = [getattr(args, "_clip_override", None)]
    refiner_cache: dict[Any, Any] = (
        args._refiner_cache
        if isinstance(getattr(args, "_refiner_cache", None), dict)
        else {}
    )

    look_basis_cache: dict[Any, torch.Tensor] = {}
    bank_vecs_cache: dict[Any, dict[str, torch.Tensor]] = {}

    def _get_shared_clip() -> Any:
        if clip_box[0] is None:
            clip_box[0] = _h._load_clip(encoder_name, device=getattr(args, "device", "default"))
        return clip_box[0]

    def _rebuild_from_toml(toml_path: Path, vec_dir: Path, families_arg: str, rows_out: list[dict[str, Any]]) -> None:
        sub_args = argparse.Namespace(**vars(args))
        sub_args.build_all = False
        sub_args.from_words = ""
        sub_args.words = ""
        sub_args.source = str(toml_path)
        sub_args.name = None
        sub_args.output_name = ""
        sub_args.families = families_arg
        sub_args.out_dir = str(vec_dir)
        sub_args.overwrite = True
        sub_args._clip_override = clip_box[0]
        sub_args._clip_box = clip_box
        sub_args._refiner_cache = refiner_cache
        sub_args._look_basis_cache = look_basis_cache
        sub_args._bank_vecs_cache = bank_vecs_cache
        sub_args._summary_rows_out = rows_out
        cmd_build(sub_args)

    def _rebuild_jlens_words(stem: str, items: list[tuple[Path, dict[str, torch.Tensor], dict[str, Any]]], vec_dir: Path, families_override: str | None, rows_out: list[dict[str, Any]]) -> None:
        meta0 = items[0][2]
        pairs_meta = meta0.get("pairs") or {}
        pos_words = str(pairs_meta.get("b_side", "")).strip()
        raw_against = str(pairs_meta.get("a_side", "")).strip()
        default_neutral_str = ", ".join(getattr(j_lens, "DEFAULT_NEUTRAL_WORDS", ()))
        against_words = (
            None
            if (
                not raw_against
                or raw_against == "neutral vocabulary mean"
                or raw_against == default_neutral_str
            )
            else raw_against
        )
        hold_w, hold_alpha = _extract_hold_words_from_meta(meta0)
        if families_override:
            fams = _resolve_requested_families(families_override)
        else:
            fams = sorted(
                {str(m.get("family", "fl2va")) for _, _, m in items if m.get("family") in ("fl2va", "ref2va", "h3_image")}
            ) or ["fl2va", "ref2va"]
        sub_args = argparse.Namespace(**vars(args))
        sub_args.build_all = False
        sub_args.from_words = pos_words
        sub_args.against_words = against_words or ""
        sub_args.hold_words = hold_w or ""
        sub_args.hold_alpha = hold_alpha
        sub_args.name = stem
        sub_args.output_name = stem
        sub_args.families = ",".join(fams)
        sub_args.out_dir = str(vec_dir)
        sub_args.overwrite = True
        sub_args._summary_rows_out = rows_out
        cmd_build(sub_args)
        for p_old, _, _ in items:
            if p_old.is_file() and "__" not in p_old.name and not p_old.with_suffix(".md").is_file():
                try:
                    t_old, m_old = cv.load_vector(p_old)
                    cv.save_vector(p_old, t_old, m_old, overwrite=True)
                except Exception:
                    pass

    def _rebuild_compiled_words(stem: str, items: list[tuple[Path, dict[str, torch.Tensor], dict[str, Any]]], vec_dir: Path, families_override: str | None, rows_out: list[dict[str, Any]]) -> None:
        meta0 = items[0][2]
        pairs_meta = meta0.get("pairs") or {}
        a_side = str(pairs_meta.get("a_side", "")).strip().rstrip(",")
        b_side = str(pairs_meta.get("b_side", "")).strip().rstrip(",")
        measured = meta0.get("measured_under") or {}
        mode_val = str(measured.get("mode", "t2va"))
        pooling_val = str(measured.get("pooling", getattr(args, "pooling", "diff_span")))
        hold_w, hold_alpha = _extract_hold_words_from_meta(meta0)
        # Guard against accidental self-hold where hold_words was set to b_side
        if hold_w and b_side and hold_w.lower().strip() == b_side.lower().strip():
            hold_w = None
        if families_override:
            fams = _resolve_requested_families(families_override)
        else:
            fams = sorted(
                {str(m.get("family", "fl2va")) for _, _, m in items if m.get("family") in ("fl2va", "ref2va", "h3_image")}
            ) or ["fl2va", "ref2va"]
        words_spec_saved = str(pairs_meta.get("words_spec", "")).strip()
        raw_pairs_ab = pairs_meta.get("pairs_ab")
        raw_holds_ab = pairs_meta.get("holds_ab")
        reconstructed_ps: cv.PairSet | None = None
        if isinstance(raw_pairs_ab, list) and len(raw_pairs_ab) >= 1:
            try:
                p_items: list[cv.PairItem] = []
                for idx_p, item_p in enumerate(raw_pairs_ab):
                    a_txt = str(item_p["a"])
                    b_txt = str(item_p["b"])
                    w_val = float(item_p.get("weight", 1.0))
                    a_sp, b_sp = cv.differing_span(
                        a_txt,
                        b_txt,
                        frame=str(measured.get("frame", "scene")),
                        allow_multi_span=True,
                    )
                    p_items.append(cv.PairItem(index=idx_p, a=a_txt, b=b_txt, weight=w_val, a_span=a_sp, b_span=b_sp))
                h_items: list[cv.HoldItem] = []
                if isinstance(raw_holds_ab, list):
                    for idx_h, item_h in enumerate(raw_holds_ab):
                        ha_txt = str(item_h["a"])
                        hb_txt = str(item_h["b"])
                        hw_val = float(item_h.get("weight", 1.0))
                        h_grp = str(item_h.get("group", f"hold_{idx_h}"))
                        ha_sp, hb_sp = cv.differing_span(ha_txt, hb_txt, frame=str(measured.get("frame", "scene")))
                        h_items.append(cv.HoldItem(index=idx_h, group=h_grp, a=ha_txt, b=hb_txt, weight=hw_val, a_span=ha_sp, b_span=hb_sp))
                reconstructed_ps = cv.PairSet(
                    path=Path(str(pairs_meta.get("path", f"<compiled:{stem}>"))),
                    sha256=str(pairs_meta.get("sha256", "")),
                    name=stem,
                    quality=str(meta0.get("quality", stem)),
                    mode=mode_val if mode_val in cv.VALID_MODES else "t2va",
                    frame=str(measured.get("frame", "scene")),
                    a_side=a_side or "baseline",
                    b_side=b_side or stem,
                    pairs=tuple(p_items),
                    holds=tuple(h_items),
                    exclude_shots=(),
                )
            except Exception:
                reconstructed_ps = None

        words_spec = (
            words_spec_saved
            if words_spec_saved
            else (f"{a_side} -> {b_side}" if a_side and not a_side.startswith("balanced neutral contrast") else b_side)
        )
        sub_args = argparse.Namespace(**vars(args))
        sub_args.build_all = False
        sub_args.from_words = ""
        sub_args.source = None
        sub_args.words = "" if reconstructed_ps is not None else words_spec
        sub_args._words_spec_saved = words_spec
        sub_args._compiled_pair_set = reconstructed_ps
        sub_args.mode = mode_val if mode_val in cv.VALID_MODES else "t2va"
        sub_args.pooling = pooling_val if pooling_val in cv.VALID_POOLING else "diff_span"
        sub_args.quality = str(meta0.get("quality", "")) or None
        sub_args.a_side = a_side or None
        sub_args.b_side = b_side or None
        sub_args.hold_words = hold_w or ""
        sub_args.hold_alpha = hold_alpha
        sub_args.name = stem
        sub_args.output_name = stem
        sub_args.families = ",".join(fams)
        sub_args.out_dir = str(vec_dir)
        sub_args.overwrite = True
        sub_args._clip_override = _get_shared_clip()
        sub_args._refiner_cache = refiner_cache
        sub_args._summary_rows_out = rows_out
        cmd_build(sub_args)

    def _refresh_sidecar_and_jlens(items: list[tuple[Path, dict[str, torch.Tensor], dict[str, Any]]], rows_out: list[dict[str, Any]]) -> None:
        for p, tensors, meta in items:
            fam = str(meta.get("family", "fl2va"))
            qrep = meta.setdefault("quality_report", {})
            if "j_lens_readout" not in qrep and j_lens.bundle_available() and "vector.post_refiner" in tensors:
                try:
                    qrep["j_lens_readout"] = j_lens.decode_vector(
                        tensors["vector.post_refiner"],
                        v_enc=tensors.get("vector.encoder"),
                        space="post_refiner",
                        family=fam,
                    )
                except Exception:
                    pass
            saved = cv.save_vector(p, tensors, meta, overwrite=True)
            pr_norm = float(meta.get("points", {}).get("post_refiner", {}).get("raw_norm", 0.0))
            mpc_r = qrep.get("mean_pairwise_cosine")
            sh_r = qrep.get("split_half_cosine")
            rows_out.append(
                {
                    "file": saved.name,
                    "family": fam,
                    "pooling": str(meta.get("measured_under", {}).get("pooling", "diff_span")),
                    "raw_norm": pr_norm,
                    "mpc": float(mpc_r) if mpc_r is not None else None,
                    "split_half": float(sh_r) if sh_r is not None else None,
                    "rec_strength": _recommended_strength_text(pr_norm),
                    "j_lens": qrep.get("j_lens_readout"),
                }
            )

    all_rows: list[dict[str, Any]] = []
    target_path = Path(raw_target) if raw_target else None

    # Mode 1: Single vector target (file or stem, not a directory)
    if target_path is not None and not target_path.is_dir():
        # Check if target resolves directly to a .toml file
        toml_cand: Path | None = None
        if target_path.suffix.lower() == ".toml" and target_path.is_file():
            toml_cand = target_path
        elif not target_path.suffix and (default_toml_dir / f"{raw_target}.toml").is_file():
            toml_cand = default_toml_dir / f"{raw_target}.toml"

        # Also check if a specific .safetensors file was named so we preserve its family if --families wasn't explicitly restricted
        matched_st: list[Path] = []
        if target_path.is_file() and target_path.suffix.lower() == ".safetensors":
            matched_st = [target_path]
        elif (default_vec_dir / raw_target).is_file():
            matched_st = [default_vec_dir / raw_target]
        elif (default_vec_dir / f"{raw_target}.safetensors").is_file():
            matched_st = [default_vec_dir / f"{raw_target}.safetensors"]
        else:
            norm_t = raw_target.replace("\\", "/")
            sub_dir = (
                default_vec_dir / norm_t.rsplit("/", 1)[0]
                if "/" in norm_t
                else None
            )
            search_root = sub_dir if (sub_dir is not None and sub_dir.is_dir()) else default_vec_dir
            stem_q = target_path.stem.split("__")[0]
            all_sts = _iter_vector_safetensors(search_root)
            matched_st = [p for p in all_sts if p.name.startswith(f"{stem_q}__")]
            if not matched_st:
                matched_st = [p for p in all_sts if p.name.startswith(f"{stem_q}_")]
            if toml_cand is None and (default_toml_dir / f"{stem_q}.toml").is_file():
                toml_cand = default_toml_dir / f"{stem_q}.toml"

        if toml_cand is None and not matched_st:
            raise ValueError(
                f"control vector or pair TOML {raw_target!r} not found in {default_vec_dir} or {default_toml_dir}"
            )

        loaded_items: list[tuple[Path, dict[str, torch.Tensor], dict[str, Any]]] = []
        for p in matched_st:
            t, m = cv.load_vector(p)
            loaded_items.append((p, t, m))
            if toml_cand is None:
                toml_cand = _resolve_existing_toml_from_meta(m, default_toml_dir)

        # If the user omitted --families and files already exist for this stem, preserve all on-disk
        # families (`fl2va`, `ref2va`, or `both`) so siblings aren't stranded; new stems default to 'fl2va'.
        raw_fam_arg = getattr(args, "families", None)
        if raw_fam_arg:
            single_fam_override = str(raw_fam_arg)
        elif loaded_items:
            single_fam_override = _existing_families_for_items(loaded_items, default="fl2va")
        else:
            single_fam_override = "fl2va"

        single_vec_dir = loaded_items[0][0].parent if loaded_items else default_vec_dir
        if toml_cand is not None:
            print(f"=== Rebuilding Single Control Vector `{toml_cand.stem}` from {_display_path(toml_cand)} ===")
            _rebuild_from_toml(toml_cand, single_vec_dir, single_fam_override, all_rows)
        else:
            stem = str(loaded_items[0][2].get("name", loaded_items[0][0].stem.split("__")[0]))
            made_by = str(loaded_items[0][2].get("provenance", {}).get("made_by", ""))
            pairs_path = str(loaded_items[0][2].get("pairs", {}).get("path", ""))
            a_side = str(loaded_items[0][2].get("pairs", {}).get("a_side", "")).strip()
            b_side = str(loaded_items[0][2].get("pairs", {}).get("b_side", "")).strip()
            if made_by.startswith("j_lens.synthesize_from_words") or pairs_path == "j_lens.synthesize_from_words":
                print(f"=== Rebuilding J-Lens Word Control Vector `{stem}` ===")
                _rebuild_jlens_words(stem, loaded_items, single_vec_dir, single_fam_override, all_rows)
            elif b_side and not pairs_path.startswith("<media_pairs:") and not made_by.startswith("j_lens.save_composed_recipe_vector"):
                print(f"=== Rebuilding Compiled Control Vector `{stem}` ({a_side!r} -> {b_side!r}) ===")
                _rebuild_compiled_words(stem, loaded_items, single_vec_dir, single_fam_override, all_rows)
            else:
                print(f"=== Refreshing Control Vector Sidecar & J-Lens Readout for `{stem}` ===")
                _refresh_sidecar_and_jlens(loaded_items, all_rows)

        if single_vec_dir.is_dir():
            _refresh_dir_bank_orthogonality(single_vec_dir)
        if getattr(args, "_summary_rows_out", None) is not None:
            args._summary_rows_out.extend(all_rows)
        elapsed = time.perf_counter() - t_start
        print(f"\n=== Rebuild Complete: {len(all_rows)} vector file(s) updated in {elapsed:.2f}s ===")
        return 0

    # Mode 2: Folder mode (defaulting to models/control_vectors/ + prompt_bank/control_vectors/)
    if target_path is not None and target_path.is_dir():
        has_tomls = any(target_path.glob("*.toml"))
        has_sts = bool(_iter_vector_safetensors(target_path))
        if has_tomls and not has_sts:
            toml_dir = target_path
            vec_dir = default_vec_dir
            scan_tomls = True
            scan_vecs = False
        else:
            vec_dir = target_path
            toml_dir = default_toml_dir
            scan_tomls = (vec_dir.resolve() == default_vec_dir.resolve()) or has_tomls
            scan_vecs = True
    else:
        vec_dir = default_vec_dir
        toml_dir = default_toml_dir
        scan_tomls = True
        scan_vecs = True

    toml_by_stem: dict[str, Path] = {}
    if scan_tomls and toml_dir.is_dir():
        for tp in sorted(toml_dir.glob("*.toml")):
            toml_by_stem[tp.stem] = tp

    vecs_by_stem: dict[str, list[tuple[Path, dict[str, torch.Tensor], dict[str, Any]]]] = {}
    if scan_vecs and vec_dir.is_dir():
        for sp in _iter_vector_safetensors(vec_dir):
            try:
                t, m = cv.load_vector(sp)
            except Exception:
                continue
            stem = str(m.get("name", sp.stem.split("__")[0])).strip()
            vecs_by_stem.setdefault(stem, []).append((sp, t, m))
            if stem not in toml_by_stem:
                resolved_t = _resolve_existing_toml_from_meta(m, toml_dir)
                if resolved_t is not None:
                    toml_by_stem[stem] = resolved_t

    def _stem_bus_sort_key(st: str) -> tuple[int, str]:
        if st in toml_by_stem:
            return _toml_bus_sort_key(toml_by_stem[st])
        items_s = vecs_by_stem.get(st, [])
        bus = str((items_s[0][2].get("routing") or {}).get("bus", "look")).strip().lower() if items_s else "look"
        return (0 if bus == "look" else 1, st)

    all_stems = sorted(set(toml_by_stem.keys()) | set(vecs_by_stem.keys()), key=_stem_bus_sort_key)
    if not all_stems:
        raise ValueError(f"no control vectors or pair TOMLs found in {vec_dir} or {toml_dir}")

    print(
        f"=== Rebuilding {len(all_stems)} Control Vector Stem(s) (vec_dir={vec_dir}, toml_dir={_display_path(toml_dir)}) ==="
    )
    raw_fam_arg = getattr(args, "families", None)
    force_rebuild = bool(getattr(args, "force", False))
    for idx, stem in enumerate(all_stems, start=1):
        if stem in toml_by_stem:
            tp = toml_by_stem[stem]
            existing_items = vecs_by_stem.get(stem, [])
            stem_fams_str = (
                str(raw_fam_arg)
                if raw_fam_arg
                else _existing_families_for_items(existing_items, default="fl2va")
            )
            stem_fams_set = set(_resolve_requested_families(stem_fams_str))
            if not force_rebuild and existing_items:
                try:
                    ps_check = cv.load_pairs(tp, bank_dir=cv_nodes.PROMPT_BANK_DIR)
                    existing_fams = {str(m.get("family", "")) for _, _, m in existing_items}
                    all_complete = stem_fams_set.issubset(existing_fams) and all(
                        ("vector.encoder" in t or not getattr(args, "include_encoder", True))
                        and _has_erasure_tensors(t)
                        and "j_lens_readout" in (m.get("quality_report") or {})
                        and (m.get("pairs") or {}).get("sha256") == ps_check.sha256
                        for _, t, m in existing_items
                    )
                except Exception:
                    all_complete = False
                if all_complete:
                    print(
                        f"\n[{idx}/{len(all_stems)}] `{stem}` is up-to-date with {_display_path(tp)}; refreshing sidecars ..."
                    )
                    _refresh_sidecar_and_jlens(existing_items, all_rows)
                    continue
            print(f"\n[{idx}/{len(all_stems)}] Rebuilding `{stem}` from {_display_path(tp)} ...")
            target_out_dir = existing_items[0][0].parent if existing_items else vec_dir
            _rebuild_from_toml(tp, target_out_dir, stem_fams_str, all_rows)
            continue

        items = vecs_by_stem.get(stem, [])
        if not items:
            continue
        meta0 = items[0][2]
        item_out_dir = items[0][0].parent
        made_by = str(meta0.get("provenance", {}).get("made_by", ""))
        pairs_path = str(meta0.get("pairs", {}).get("path", ""))
        b_side = str(meta0.get("pairs", {}).get("b_side", "")).strip()
        stem_fams_str = (
            str(raw_fam_arg)
            if raw_fam_arg
            else _existing_families_for_items(items, default="fl2va")
        )
        stem_fams_set = set(_resolve_requested_families(stem_fams_str))
        existing_fams = {str(m.get("family", "")) for _, _, m in items}
        missing_fams = not stem_fams_set.issubset(existing_fams)
        needs_encoder = bool(getattr(args, "include_encoder", True)) and any(
            "vector.encoder" not in t for _, t, _ in items
        )
        is_compiled_low_pair = (
            pairs_path.startswith("<compiled:")
            and int((meta0.get("pairs") or {}).get("n_pairs", 0) or 0) < cv.MIN_ERASURE_PAIRS
            and not bool(getattr(args, "force_low_pair_erasure", False))
        )
        needs_erasure = False if is_compiled_low_pair else any(
            not _has_erasure_tensors(t) for _, t, _ in items
        )
        if made_by.startswith("j_lens.synthesize_from_words") or pairs_path == "j_lens.synthesize_from_words":
            print(f"\n[{idx}/{len(all_stems)}] Rebuilding J-Lens word vector `{stem}` ...")
            _rebuild_jlens_words(stem, items, item_out_dir, stem_fams_str, all_rows)
        elif (
            (force_rebuild or needs_encoder or needs_erasure or missing_fams)
            and b_side
            and not pairs_path.startswith("<media_pairs:")
            and not made_by.startswith("j_lens.save_composed_recipe_vector")
            and not made_by.startswith("bench/control_vectors.py::sculpt")
        ):
            print(f"\n[{idx}/{len(all_stems)}] Rebuilding compiled vector `{stem}` ...")
            _rebuild_compiled_words(stem, items, item_out_dir, stem_fams_str, all_rows)
        else:
            print(f"\n[{idx}/{len(all_stems)}] Refreshing sidecar & J-Lens readout for `{stem}` ({len(items)} file(s)) ...")
            _refresh_sidecar_and_jlens(items, all_rows)

    if vec_dir.is_dir():
        _refresh_dir_bank_orthogonality(vec_dir)
    if getattr(args, "_summary_rows_out", None) is not None:
        args._summary_rows_out.extend(all_rows)
    elapsed = time.perf_counter() - t_start
    print(
        f"\n=== Folder Rebuild Complete: {len(all_rows)} vector file(s) across {len(all_stems)} stem(s) updated in {elapsed:.2f}s ==="
    )
    return 0


def _refresh_dir_bank_orthogonality(vec_dir: Path) -> int:
    """Recompute `quality_report.bank_orthogonality` against final settled vectors in `vec_dir`."""
    updated = 0
    for fam in ("fl2va", "ref2va", "h3_image"):
        bank_vecs = cv.load_family_bank_vectors(vec_dir, family=fam)
        if len(bank_vecs) < 2:
            continue
        for f in sorted(vec_dir.glob(f"*__{fam}__*.safetensors")):
            try:
                tensors, meta = cv.load_vector(f)
            except Exception:
                continue
            v_pr = tensors.get("vector.post_refiner")
            if v_pr is None:
                continue
            stem = str(meta.get("name", f.stem.split("__")[0])).strip()
            fresh = cv.check_bank_orthogonality(v_pr, stem=stem, bank_vectors=bank_vecs)
            qrep = meta.setdefault("quality_report", {})
            if qrep.get("bank_orthogonality") != fresh:
                qrep["bank_orthogonality"] = fresh
                cv.save_vector(f, tensors, meta)
                updated += 1
    return updated


def _is_group_readable(path: Path) -> bool:
    try:
        mode = stat.S_IMODE(path.stat().st_mode)
    except OSError:
        return False
    return bool(mode & stat.S_IRGRP) and os.access(path, os.R_OK)


def _inspect_bundle_status(bundle_path: Path) -> tuple[list[str], list[str], dict[str, Any]]:
    from . import j_lens_builder

    issues: list[str] = []
    perm_issues: list[str] = []
    details: dict[str, Any] = {"path": str(bundle_path)}
    if not bundle_path.is_file():
        issues.append("missing_bundle")
        return issues, perm_issues, details
    if not os.access(bundle_path, os.R_OK):
        issues.append("unreadable_bundle")
        perm_issues.append(str(bundle_path))
        return issues, perm_issues, details
    if not _is_group_readable(bundle_path):
        perm_issues.append(str(bundle_path))
        issues.append("permissions_not_0664")

    with safe_open(str(bundle_path), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        meta = dict(f.metadata() or {})
    if meta.get("format") != "h3_j_lens_v1":
        issues.append(f"bad_format:{meta.get('format')!r}")
    if "J_ref_fl2va_base" not in keys or "J_wiener_fl2va_base" not in keys:
        issues.append("missing_fl2va_base")
    if "J_ref_h3_image" not in keys or "J_wiener_h3_image" not in keys:
        issues.append("missing_h3_image")

    raw_rh = meta.get("recipe_hashes_json")
    if not raw_rh:
        issues.append("missing_recipe_hashes_json")
    else:
        try:
            stored = json.loads(raw_rh)
            expected = j_lens_builder.compute_expected_recipe_hashes()
            details["recipe_hashes"] = stored
            for op_key in ("encoder", "fl2va", "fl2va_base", "ref2va", "h3_image"):
                exp_val = expected.get(op_key)
                if exp_val is not None and stored.get(op_key) != exp_val:
                    issues.append(f"recipe_mismatch:{op_key}")
        except Exception as exc:
            issues.append(f"invalid_recipe_hashes_json:{exc}")
    details["keys_count"] = len(keys)
    details["has_fl2va_base"] = "J_ref_fl2va_base" in keys and "J_wiener_fl2va_base" in keys
    details["has_h3_image"] = "J_ref_h3_image" in keys and "J_wiener_h3_image" in keys
    return issues, perm_issues, details


def _inspect_vectors_status(
    toml_dir: Path,
    vec_dir: Path,
    req_fams_set: set[str],
) -> tuple[list[str], list[Path]]:
    stale_stems: list[str] = []
    perm_paths: list[Path] = []
    toml_by_stem = {tp.stem: tp for tp in sorted(toml_dir.glob("*.toml"))} if toml_dir.is_dir() else {}

    vecs_by_stem: dict[str, list[tuple[Path, dict[str, torch.Tensor], dict[str, Any]]]] = {}
    if vec_dir.is_dir():
        for sp in _iter_vector_safetensors(vec_dir):
            if not _is_group_readable(sp):
                perm_paths.append(sp)
            md_p = sp.with_suffix(".md")
            if md_p.is_file() and not _is_group_readable(md_p):
                perm_paths.append(md_p)
            try:
                t, m = cv.load_vector(sp)
            except Exception:
                stale_stems.append(f"{sp.stem} (load_error)")
                continue
            stem = str(m.get("name", sp.stem.split("__")[0])).strip()
            vecs_by_stem.setdefault(stem, []).append((sp, t, m))

    for stem, tp in sorted(toml_by_stem.items()):
        items = vecs_by_stem.get(stem, [])
        if not items:
            stale_stems.append(f"{stem} (missing)")
            continue
        try:
            ps = cv.load_pairs(tp, bank_dir=cv_nodes.PROMPT_BANK_DIR)
        except Exception as exc:
            stale_stems.append(f"{stem} (toml_error: {exc})")
            continue
        existing_fams = {str(m.get("family", "")) for _, _, m in items}
        missing_fams = sorted(req_fams_set - existing_fams)
        if missing_fams:
            stale_stems.append(f"{stem} (missing_families={','.join(missing_fams)})")
            continue
        reasons = []
        for sp, t, m in items:
            if (m.get("pairs") or {}).get("sha256") != ps.sha256:
                reasons.append(f"{sp.name}:sha256_mismatch")
            if "vector.encoder" not in t:
                reasons.append(f"{sp.name}:missing_vector.encoder")
            if "j_lens_readout" not in (m.get("quality_report") or {}):
                reasons.append(f"{sp.name}:missing_j_lens_readout")
            if not _has_erasure_tensors(t):
                reasons.append(f"{sp.name}:missing_erasure")
        if reasons:
            stale_stems.append(f"{stem} ({'; '.join(reasons)})")
    return stale_stems, perm_paths


def _inspect_vector_advisories(
    toml_dir: Path,
    vec_dir: Path,
    req_fams_set: set[str],
) -> tuple[int, int]:
    """Count `toml_dir`-tracked `.safetensors` built with a non-default encoder or missing `refiner_transmission`."""
    toml_stems = {tp.stem for tp in toml_dir.glob("*.toml")} if toml_dir.is_dir() else set()
    if not toml_stems or not vec_dir.is_dir():
        return 0, 0
    expected_clip = Path(str(h3_config.MODELS["clip"])).name
    legacy_enc = 0
    null_rt = 0
    for sp in _iter_vector_safetensors(vec_dir):
        try:
            _t, m = cv.load_vector(sp)
        except Exception:
            continue
        stem = str(m.get("name", sp.stem.split("__")[0])).strip()
        fam = str(m.get("family", "")).strip()
        if stem not in toml_stems or (req_fams_set and fam not in req_fams_set):
            continue
        enc_file = str(((m.get("recipe") or {}).get("encoder") or {}).get("file") or "").strip()
        if enc_file and Path(enc_file).name != expected_clip:
            legacy_enc += 1
        qr = m.get("quality_report") or {}
        jl_ro = qr.get("j_lens_readout") or {}
        rd = jl_ro.get("readiness") if isinstance(jl_ro, dict) else None
        rt = (
            rd.get("refiner_transmission")
            if isinstance(rd, dict) and rd.get("refiner_transmission") is not None
            else qr.get("refiner_transmission")
        )
        if rt is None:
            null_rt += 1
    return legacy_enc, null_rt


def cmd_status(args: argparse.Namespace) -> int:
    """Inspect J-Lens bundle & control vector freshness and group permissions; optionally `--rebuild-stale`."""
    from . import j_lens_builder

    bundle_path = (
        Path(args.bundle).resolve()
        if getattr(args, "bundle", None)
        else j_lens.default_bundle_path()
    )
    vec_dir = (
        Path(args.vec_dir).resolve()
        if getattr(args, "vec_dir", None)
        else Path(_h.folder_paths.get_folder_paths(cv_nodes.CONTROL_VECTORS_FOLDER)[0]).resolve()
    )
    toml_dir = Path(args.toml_dir).resolve() if getattr(args, "toml_dir", None) else cv_nodes.PAIR_BANK_DIR
    req_fams_str = getattr(args, "families", None) or "fl2va"
    req_fams_set = set(_resolve_requested_families(req_fams_str))

    bundle_issues, bundle_perms, bundle_info = _inspect_bundle_status(bundle_path)
    stale_stems, vec_perms = _inspect_vectors_status(toml_dir, vec_dir, req_fams_set)

    if getattr(args, "rebuild_stale", False):
        for p_str in bundle_perms:
            j_lens._chmod_group_readable(Path(p_str))
        for vp in vec_perms:
            j_lens._chmod_group_readable(vp)
        needs_jlens_rebuild = any(
            not issue.startswith("permissions_not_0664") for issue in bundle_issues
        )
        if needs_jlens_rebuild:
            print("=== Status --rebuild-stale: rebuilding J-Lens operator bundle ===")
            jl_args = argparse.Namespace(
                out=str(bundle_path),
                base_bundle=str(bundle_path) if bundle_path.is_file() else None,
                overwrite=bundle_path.is_file(),
                num_prompts=24,
                max_tokens=64,
                encoder=None,
                fl2va_dit=None,
                ref2va_dit=None,
                h3_image_dit=None,
                no_lora=False,
                device="default",
                refiner_device="cpu",
            )
            j_lens_builder.cmd_build_j_lens(jl_args)
        if stale_stems:
            use_unit_mean = bool(getattr(args, "unit_mean", False))
            print(
                f"=== Status --rebuild-stale: rebuilding {len(stale_stems)} stale control vector stem(s) "
                f"(unit_mean={use_unit_mean}) ==="
            )
            reb_args = argparse.Namespace(
                target=None,
                vec_dir=str(vec_dir),
                toml_dir=str(toml_dir),
                vector_target=None,
                families=getattr(args, "families", None),
                pooling="diff_span",
                unit_mean=use_unit_mean,
                dit=None,
                encoder=None,
                lora=None,
                no_lora=False,
                no_holds=False,
                include_encoder=True,
                force=False,
                seed=0,
                device="default",
                refiner_device="auto",
                contrastive_alpha=float(getattr(args, "contrastive_alpha", cv.DEFAULT_CONTRASTIVE_ALPHA)),
                no_bus_descaffold=bool(getattr(args, "no_bus_descaffold", False)),
                l49_cache_dir=getattr(args, "l49_cache_dir", None),
            )
            cmd_rebuild(reb_args)
        bundle_issues, bundle_perms, bundle_info = _inspect_bundle_status(bundle_path)
        stale_stems, vec_perms = _inspect_vectors_status(toml_dir, vec_dir, req_fams_set)

    legacy_enc_n, null_rt_n = _inspect_vector_advisories(toml_dir, vec_dir, req_fams_set)
    print("=== H3 Control Vector & J-Lens Status ===")
    print(f"J-Lens bundle ({bundle_path.name}): {'OK' if not bundle_issues else ', '.join(bundle_issues)}")
    print(f"  fl2va_base={bundle_info.get('has_fl2va_base', False)}, h3_image={bundle_info.get('has_h3_image', False)}, recipe_hashes={'recipe_hashes' in bundle_info}")
    print(f"Control vectors ({_display_path(toml_dir)}): {len(stale_stems)} stale/missing, {len(vec_perms)} permission warning(s)")
    if legacy_enc_n or null_rt_n:
        print(
            f"  advisory: {legacy_enc_n} file(s) built under a non-default encoder (!= {h3_config.MODELS['clip']}), "
            f"{null_rt_n} file(s) missing refiner_transmission (run `rebuild --force --unit-mean` to refresh)"
        )
    for item in stale_stems:
        print(f"  - stale: {item}")
    for vp in vec_perms[:10]:
        print(f"  - perms (<0664): {vp.name}")
    if len(vec_perms) > 10:
        print(f"  - ... and {len(vec_perms) - 10} more file(s) with <0664 perms")
    return 0


def _parse_layer_range(spec: str) -> tuple[int, ...]:
    raw = str(spec or "15..36").strip()
    if ".." in raw:
        lo_s, hi_s = raw.split("..", 1)
        lo, hi = int(lo_s), int(hi_s)
        if lo > hi:
            lo, hi = hi, lo
        return tuple(range(lo, hi + 1))
    return tuple(sorted({int(part.strip()) for part in raw.split(",") if part.strip()}))


def _extra_cv_toml_dirs() -> list[Path]:
    try:
        from workflows import h3_env

        h3_env.load()
    except Exception:
        pass
    raw = str(os.environ.get("H3_EXTRA_CV_DIRS") or "").strip()
    if not raw:
        return []
    out: list[Path] = []
    seen: set[Path] = set()
    for part in raw.split(os.pathsep):
        s = part.strip()
        if not s:
            continue
        p = Path(s).expanduser()
        if not p.is_absolute():
            p = REPO_ROOT / p
        try:
            rp = p.resolve()
        except OSError:
            continue
        if rp.is_dir() and rp not in seen:
            seen.add(rp)
            out.append(rp)
    return out


def _resolve_midlayer_pair_source(source: str | Path) -> Path:
    raw = str(source or "").strip()
    cand = Path(raw)
    if cand.is_file():
        return cand.resolve()
    raw_toml = raw if raw.endswith(".toml") else f"{raw}.toml"
    for base in (cv_nodes.PAIR_BANK_DIR, cv_nodes.USER_PAIR_BANK_DIR, *_extra_cv_toml_dirs(), REPO_ROOT):
        p = base / raw_toml
        if p.is_file():
            return p.resolve()
    return cv_nodes.resolve_pair_file_path(source)


def cmd_build_midlayer(args: argparse.Namespace) -> int:
    """Build universal Qwen3-VL mid-layer (`L15..L36`) `.safetensors` steering vectors."""
    from steering import midlayer as ml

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
    toml_paths: list[Path] = []
    if getattr(args, "build_all", False):
        scan_dirs = [Path(explicit_dir)] if explicit_dir else [
            cv_nodes.PAIR_BANK_DIR,
            cv_nodes.USER_PAIR_BANK_DIR,
            *_extra_cv_toml_dirs(),
        ]
        seen_stems: set[str] = set()
        for td in scan_dirs:
            if not td.is_dir():
                continue
            for tp in sorted(td.glob("*.toml")):
                if tp.name.startswith((".", "_")):
                    continue
                if tp.stem not in seen_stems:
                    seen_stems.add(tp.stem)
                    toml_paths.append(tp)
    else:
        raw_sources = list(getattr(args, "sources", None) or [])
        if not raw_sources:
            raise ValueError("Pass one or more .toml pair paths/stems, or --all")
        for s in raw_sources:
            toml_paths.append(_resolve_midlayer_pair_source(s))

    if not toml_paths:
        raise ValueError("No .toml pair files found to build")

    is_default_layers = tuple(layers) == tuple(ml.MIDLAYER_DEFAULT_LAYERS)
    layer_suffix = ml.MIDLAYER_SUFFIX if is_default_layers else f"__qwen3vl_l{min(layers)}_{max(layers)}.safetensors"
    cur_er_cfg = (
        {
            "anchors": int(erasure_anchors),
            "max_rank": int(erasure_rank),
            "contrastive_alpha": float(ml.MIDLAYER_ERASURE_CONTRASTIVE_ALPHA),
        }
        if build_erasure
        else {"anchors": 0, "max_rank": 0, "contrastive_alpha": 0.0}
    )

    pending: list[tuple[cv.PairSet, str, Path]] = []
    skipped = 0
    for tp in toml_paths:
        ps = cv.load_pairs(tp, bank_dir=cv_nodes.PROMPT_BANK_DIR)
        out_path = out_dir / f"{ps.name}{layer_suffix}"
        if out_path.is_file() and not force:
            try:
                meta = ml.read_midlayer_metadata(out_path)
                prev_sha = str((meta.get("pairs") or {}).get("sha256") or "")
                prev_layers = meta.get("layers")
                prev_frac = float(meta.get("body_frac_per_layer", -1.0))
                prev_rt = meta.get("routing") if isinstance(meta.get("routing"), dict) else {}
                cur_rt = ps.routing.to_dict() if ps.routing is not None else {}
                prev_er_cfg = meta.get("erasure_config") if isinstance(meta.get("erasure_config"), dict) else {}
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




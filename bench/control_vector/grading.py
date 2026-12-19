"""CPU inspection (`inspect`) for v3 mid-layer (`h3-midlayer-vector/2`) control vectors."""

from __future__ import annotations

import argparse
import json

from steering import midlayer as ml
from steering import xray


def cmd_inspect(args: argparse.Namespace) -> int:
    """Inspect a saved v3 mid-layer `.safetensors` vector and optional CPU X-Ray readout."""
    ml.register_control_vectors_folder()
    vpath = ml.resolve_midlayer_vector_path(args.vector)
    vec = ml.load_midlayer_vector(vpath)
    meta = vec.metadata
    rt = vec.routing
    metrics = meta.get("metrics") or {}
    pairs_meta = meta.get("pairs") or {}

    print(f"=== Mid-Layer Control Vector Inspect: {vec.name} ===")
    print(f"  file            : {vpath.name}")
    print(f"  format          : {meta.get('format')}")
    print(f"  quality         : {meta.get('quality')}")
    print(f"  layers          : {list(vec.layers)} ({len(vec.layers)} layer(s))")
    print(f"  routing         : {json.dumps(rt, sort_keys=True)}")
    print(f"  pairs           : {json.dumps(pairs_meta, sort_keys=True)}")
    print(f"  metrics         : {json.dumps(metrics, sort_keys=True)}")
    if vec.erasure_layers:
        print(f"  erasure_layers  : {list(vec.erasure_layers)} (rank={int(vec.erasure_vr.shape[1]) if vec.erasure_vr is not None else 0})")
    else:
        print("  erasure_layers  : none")

    if xray.bundle_available():
        hold_paths = [ml.resolve_midlayer_vector_path(h) for h in (getattr(args, "hold", None) or ())]
        hold_words_arg = str(getattr(args, "hold_words", "") or "").strip() or None
        prompt_arg = str(getattr(args, "prompt", "") or "").strip() or None
        hold_alpha = float(getattr(args, "hold_alpha", 1.0))
        jl_rep = xray.decode_safetensors(
            vpath,
            holds=hold_paths if hold_paths else None,
            hold_words=hold_words_arg,
            alpha=hold_alpha,
            prompt=prompt_arg,
        )
        pr_jl = jl_rep.get("post_refiner") or {}
        enc_jl = jl_rep.get("encoder") or {}
        is_midlayer_ro = (
            str(jl_rep.get("format") or "").startswith("h3-midlayer-vector/")
            or (bool(enc_jl) and pr_jl.get("space") == "encoder")
        )
        if is_midlayer_ro and enc_jl:
            print(f"  x-ray (EN +)    : {enc_jl.get('pos_summary', '')}")
            print(f"  x-ray (EN -)    : {enc_jl.get('neg_summary', '')}")
        else:
            if pr_jl:
                print(f"  x-ray (PR +)    : {pr_jl.get('pos_summary', '')}")
                print(f"  x-ray (PR -)    : {pr_jl.get('neg_summary', '')}")
            if enc_jl:
                print(f"  x-ray (EN +)    : {enc_jl.get('pos_summary', '')}")
                print(f"  x-ray (EN -)    : {enc_jl.get('neg_summary', '')}")
    return 0

"""Argument parser and CLI command router for `bench/control_vectors.py` (v3 Mid-Layer Steering)."""

from __future__ import annotations

import argparse
import os
import sys

from workflows import h3_env

from .build_cmd import cmd_build_midlayer, cmd_status
from .grading import cmd_inspect
from .llm_pairs import DEFAULT_LLM_MAX_TOKENS, SUPPORTED_LLM_PROVIDERS, cmd_generate_pairs
from .talisman import cmd_talisman

CLI_DESCRIPTION = """Build, inspect, audit, and author MiniMax H3 v3 mid-layer control vectors."""


def _default_llm_provider() -> str:
    h3_env.load()
    explicit = os.environ.get("H3_LLM_PROVIDER", "").strip()
    if explicit:
        return explicit
    return "heylook" if os.environ.get("H3_HEYLOOK_URL", "").strip() else "transformers"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=CLI_DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    pmid = sub.add_parser(
        "build-midlayer",
        help="Build universal Qwen3-VL mid-layer (L15..L36) control vectors in models/control_vectors/midlayer/",
    )
    pmid.add_argument("sources", nargs="*", help=".toml pair file path(s) or stem(s)")
    pmid.add_argument(
        "--all",
        dest="build_all",
        action="store_true",
        help="Build all .toml banks under prompt_bank/control_vectors/, data/control_vectors/, and H3_EXTRA_CV_DIRS",
    )
    pmid.add_argument("--toml-dir", "--dir", dest="toml_dir", default=None, help="Optional .toml directory override for --all")
    pmid.add_argument("--out-dir", dest="out_dir", default=None, help="Output directory override (default: models/control_vectors/midlayer)")
    pmid.add_argument("--layers", default="15..36", help="1-based Qwen3-VL layer range (default: 15..36)")
    pmid.add_argument("--body-frac", dest="body_frac", type=float, default=0.039, help="Per-layer body-norm fraction anchoring strength=1.0 (default: 0.039)")
    pmid.add_argument("--snr-gamma", dest="snr_gamma", type=float, default=1.5, help="Layer-SNR weighting exponent on clamped PairCos (default: 1.5)")
    pmid.add_argument("--max-layer-weight", dest="max_layer_weight", type=float, default=2.0, help="Water-filling max per-layer SNR weight cap (default: 2.0)")
    pmid.add_argument("--no-erasure", dest="no_erasure", action="store_true", help="Disable stratified mid-layer Pole-A erasure build")
    pmid.add_argument("--erasure-anchors", dest="erasure_anchors", type=int, default=6, help="Number of stratified anchor layers for Pole-A erasure (default: 6)")
    pmid.add_argument("--erasure-rank", dest="erasure_rank", type=int, default=4, help="Max Contrastive-PCA erasure rank per anchor layer (default: 4)")
    pmid.add_argument("--encoder", default=None, help="Qwen3-VL-32B encoder checkpoint override")
    pmid.add_argument("--device", default="default", help="Encoder device (default: default)")
    pmid.add_argument("--force", action="store_true", help="Rebuild even if up to date with .toml SHA-256")

    pstat = sub.add_parser(
        "status",
        help="Check v3 mid-layer control vector staleness against .toml sources and 0664 group permissions",
    )
    pstat.add_argument("--rebuild-stale", dest="rebuild_stale", action="store_true", help="Fix permissions and rebuild stale/missing vectors")
    pstat.add_argument("--toml-dir", dest="toml_dir", default=None, help="Optional .toml bank directory override")
    pstat.add_argument("--out-dir", dest="out_dir", default=None, help="Optional midlayer .safetensors directory override")
    pstat.add_argument("--layers", default="15..36", help="1-based Qwen3-VL layer range (default: 15..36)")
    pstat.add_argument("--body-frac", dest="body_frac", type=float, default=0.039)
    pstat.add_argument("--snr-gamma", dest="snr_gamma", type=float, default=1.5)
    pstat.add_argument("--max-layer-weight", dest="max_layer_weight", type=float, default=2.0)
    pstat.add_argument("--no-erasure", dest="no_erasure", action="store_true")
    pstat.add_argument("--erasure-anchors", dest="erasure_anchors", type=int, default=6)
    pstat.add_argument("--erasure-rank", dest="erasure_rank", type=int, default=4)
    pstat.add_argument("--encoder", default=None)
    pstat.add_argument("--device", default="default")

    pi = sub.add_parser("inspect", help="Inspect a v3 mid-layer control vector file (+ optional CPU X-Ray readout)")
    pi.add_argument("vector", help="Stem or path in models/control_vectors/midlayer/")
    pi.add_argument("--hold", action="append", default=None, help="Optional mid-layer vector(s) to project out in X-Ray readout")
    pi.add_argument("--hold-words", dest="hold_words", default="", help="Optional nuisance words to project out on CPU")
    pi.add_argument("--prompt", default="", help="Optional target scene prompt for Prompt Receptor Scanning")
    pi.add_argument("--hold-alpha", dest="hold_alpha", type=float, default=1.0, help="Hold attenuation alpha in [0.0, 2.0]")

    pgen = sub.add_parser(
        "generate-pairs",
        help="Generate 10 surgical H3 Prompt A / Prompt B pairs using an LLM ('heylook', 'transformers', or 'exllamav3')",
    )
    pgen.add_argument("concept", nargs="?", default="", help="Target concept or 'pole_a -> pole_b' description")
    pgen.add_argument("--concept", dest="concept_flag", default="", help="Target concept or 'pole_a -> pole_b' description")
    pgen.add_argument("--from-concept", dest="from_concept", default="", help="Load a concept brief or pair TOML to drive generation")
    pgen.add_argument("--llm-provider", "--provider", dest="llm_provider", choices=SUPPORTED_LLM_PROVIDERS, default=_default_llm_provider())
    pgen.add_argument("--heylook-url", dest="heylook_url", default="")
    pgen.add_argument("--llm-model", "--model", dest="llm_model", default="")
    pgen.add_argument("--exl3-root", dest="exl3_root", default=os.environ.get("EXLLAMAV3_ROOT", ""))
    pgen.add_argument("--no-4bit", dest="no_4bit", action="store_true")
    pgen.add_argument("--max-new-tokens", dest="max_new_tokens", type=int, default=DEFAULT_LLM_MAX_TOKENS)
    pgen.add_argument("--temperature", type=float, default=0.7)
    pgen.add_argument("--name", default="")
    pgen.add_argument("--out-md", dest="out_md", default="")
    pgen.add_argument("--out-toml", dest="out_toml", default="")
    pgen.add_argument("--save-toml", dest="save_toml", action="store_true")
    pgen.add_argument("--a-side", dest="a_side", default=None)
    pgen.add_argument("--b-side", dest="b_side", default=None)
    pgen.add_argument("--quality", dest="quality", default=None)
    pgen.add_argument("--repair", action="store_true")
    pgen.add_argument("--overwrite", action="store_true")

    ptal = sub.add_parser(
        "talisman",
        help="Synthesize 512x512 Qwen3-VL-32B vision-tower feature-map ('talisman') PNGs from control vectors or --words (~2.4 GB VRAM, or 0 GB --dry-run)",
    )
    ptal.add_argument(
        "vectors",
        nargs="*",
        help="Mid-layer v3 control vector stem(s) or .safetensors path(s) to invert through sdclip.visual",
    )
    ptal.add_argument("--words", default="", help="Synthesize directly from J-Lens positive words instead of a saved vector")
    ptal.add_argument("--against-words", dest="against_words", default="", help="Optional negative/baseline words or @preset when using --words")
    ptal.add_argument("--hold-words", dest="hold_words", default="", help="Optional hold words when using --words")
    ptal.add_argument("--hold-alpha", dest="hold_alpha", type=float, default=1.0, help="Hold projection weight in [0.0, 2.0] (default: 1.0)")
    ptal.add_argument("--name", default="", help="Optional output slug override when synthesizing a single target")
    ptal.add_argument("--family", default="fl2va", choices=("fl2va", "ref2va", "h3_image"), help="Target family for J-Lens / vector lookup (default: fl2va)")
    ptal.add_argument("--target-mode", dest="target_mode", default="blend", choices=("blend", "wiener", "encoder"), help="5120-D target blend: 'blend' (0.5*encoder + 0.5*J_wiener@mu_d), 'wiener', or 'encoder'")
    ptal.add_argument("--mode", default="smooth", choices=("smooth", "rawpx", "both"), help="Parameterization: 'smooth' (Row-2 1/f^alpha Fourier + Lucid RGB + jitter), 'rawpx' (Row-1 pixels), or 'both'")
    ptal.add_argument("--size", type=int, default=512, help="Square output resolution (multiple of 32 >= 64; default: 512)")
    ptal.add_argument("--steps", type=int, default=120, help="Adam optimization steps (default: 120)")
    ptal.add_argument("--lr", type=float, default=0.05, help="Adam learning rate (default: 0.05)")
    ptal.add_argument("--alpha", type=float, default=1.1, help="2D Fourier power-law decay exponent (default: 1.1)")
    ptal.add_argument("--deepstack-weight", dest="deepstack_weight", type=float, default=0.5, help="Weight on summed DeepStack [8,16,24] cosine term (default: 0.5)")
    ptal.add_argument("--save-scrambled", dest="save_scrambled", action="store_true", help="Also write a 2D-FFT phase-scrambled, histogram-matched control PNG")
    ptal.add_argument("--out-dir", dest="out_dir", default=None, help="Output directory for PNGs (default: $H3_OUTPUT_DIR/talismans)")
    ptal.add_argument("--json-out", dest="json_out", default=None, help="Optional path to write synthesis or --dry-run JSON report")
    ptal.add_argument("--encoder", default=None, help="Optional Qwen3-VL-32B text encoder checkpoint filename override")
    ptal.add_argument("--seed", type=int, default=20261201, help="Random seed (default: 20261201)")
    ptal.add_argument("--dry-run", dest="dry_run", action="store_true", help="Run 0 GB VRAM CPU target resolution and Fourier/RoPE self-test without touching CUDA")
    ptal.add_argument("--allow-shared-gpu", dest="allow_shared_gpu", action="store_true", help="Skip non-ComfyUI peer GPU process guard")

    return p


def dispatch(args: argparse.Namespace) -> int:
    """Run the handler for a parsed CLI namespace."""
    if args.cmd == "build-midlayer":
        return cmd_build_midlayer(args)
    if args.cmd == "status":
        return cmd_status(args)
    if args.cmd == "inspect":
        return cmd_inspect(args)
    if args.cmd == "generate-pairs":
        return cmd_generate_pairs(args)
    if args.cmd == "talisman":
        return cmd_talisman(args)
    raise ValueError(f"no handler for subcommand {args.cmd!r}")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    from _lib import gpu_gate

    try:
        return int(dispatch(args) or 0)
    except (ValueError, FileExistsError, FileNotFoundError, gpu_gate.Refused) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

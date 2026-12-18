"""Modular v3 implementation package for `bench/control_vectors.py`."""

from __future__ import annotations

from .build_cmd import cmd_build_midlayer, cmd_status
from .cli import build_parser, main
from .grading import cmd_inspect
from .helpers import (
    BENCH_DIR,
    PACKAGE_DIR,
    PAIR_BANK_DIR,
    PROMPT_BANK_DIR,
    REPO_ROOT,
    USER_PAIR_BANK_DIR,
    _display_path,
    _extra_cv_toml_dirs,
    _free_idle_comfy_vram,
    _is_markdown_pairs_text,
    _load_clip,
    _pair_set_to_markdown,
    _resolve_midlayer_pair_source,
)
from .llm_pairs import (
    SUPPORTED_LLM_PROVIDERS,
    _extract_system_prompt_text,
    _generate_pairs_with_llm,
    _repair_multichange_markdown_pairs,
    _resolve_exl3_library_root,
    cmd_generate_pairs,
)

__all__ = [
    "BENCH_DIR",
    "PACKAGE_DIR",
    "PAIR_BANK_DIR",
    "PROMPT_BANK_DIR",
    "REPO_ROOT",
    "SUPPORTED_LLM_PROVIDERS",
    "USER_PAIR_BANK_DIR",
    "_display_path",
    "_extract_system_prompt_text",
    "_extra_cv_toml_dirs",
    "_free_idle_comfy_vram",
    "_generate_pairs_with_llm",
    "_is_markdown_pairs_text",
    "_load_clip",
    "_pair_set_to_markdown",
    "_repair_multichange_markdown_pairs",
    "_resolve_exl3_library_root",
    "_resolve_midlayer_pair_source",
    "build_parser",
    "cmd_build_midlayer",
    "cmd_generate_pairs",
    "cmd_inspect",
    "cmd_status",
    "main",
]

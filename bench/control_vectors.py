#!/usr/bin/env python3
"""Build, audit, inspect, and author MiniMax H3 v3 mid-layer control vectors."""

from __future__ import annotations

from pathlib import Path
import sys

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
if __name__ == "__main__":
    import importlib.util as _ilu
    import os as _os

    if _ilu.find_spec("torch") is None:
        _venv_py = REPO_ROOT.parent.parent / ".venv" / "bin" / "python"
        if _venv_py.is_file() and Path(sys.executable).resolve() != _venv_py.resolve():
            _os.execv(str(_venv_py), [str(_venv_py), *sys.argv])

sys.path = [p for p in sys.path if Path(p or ".").resolve() not in (REPO_ROOT, BENCH_DIR)]
sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(REPO_ROOT))

from bench._lib import bootstrap  # noqa: E402

bootstrap()

import folder_paths  # noqa: E402,F401
import torch  # noqa: E402,F401
from workflows import h3_config  # noqa: E402,F401

from bench.control_vector import (  # noqa: E402,F401
    BENCH_DIR,
    PACKAGE_DIR,
    PAIR_BANK_DIR,
    PROMPT_BANK_DIR,
    REPO_ROOT,
    SUPPORTED_LLM_PROVIDERS,
    USER_PAIR_BANK_DIR,
    _display_path,
    _extract_system_prompt_text,
    _free_idle_comfy_vram,
    _generate_pairs_with_llm,
    _is_markdown_pairs_text,
    _load_clip,
    _pair_set_to_markdown,
    _repair_multichange_markdown_pairs,
    _resolve_exl3_library_root,
    _resolve_midlayer_pair_source,
    build_parser,
    cmd_build_midlayer,
    cmd_generate_pairs,
    cmd_inspect,
    cmd_status,
    main,
)

if __name__ == "__main__":
    raise SystemExit(main())

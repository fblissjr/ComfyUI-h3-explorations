"""Shared helpers for the MiniMax H3 v3 mid-layer control vector CLI package."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch

from steering import data as _sd
from steering.constants import import_repo_module as _repo
from steering.midlayer import midlayer_stem_from_path

PACKAGE_DIR = Path(__file__).resolve().parent
BENCH_DIR = PACKAGE_DIR.parent
REPO_ROOT = BENCH_DIR.parent
PAIR_BANK_DIR = REPO_ROOT / "prompt_bank" / "control_vectors"
USER_PAIR_BANK_DIR = REPO_ROOT / "data" / "control_vectors"
PROMPT_BANK_DIR = REPO_ROOT / "prompt_bank"


def _free_idle_comfy_vram(min_free_gib: float = 18.0) -> bool:
    """Unload models from an idle local ComfyUI server when free VRAM is tight."""
    if not torch.cuda.is_available():
        return False
    try:
        free_b, _ = torch.cuda.mem_get_info(0)
        if free_b >= int(min_free_gib * (1024**3)):
            return False
    except Exception:
        return False
    import urllib.request

    base_url = (
        os.environ.get("H3_COMFY_URL")
        or os.environ.get("COMFY_URL")
        or "http://127.0.0.1:8188"
    ).rstrip("/")
    try:
        with urllib.request.urlopen(f"{base_url}/queue", timeout=1.5) as resp:
            q = json.loads(resp.read().decode("utf-8"))
        if q.get("queue_running"):
            return False
        req = urllib.request.Request(
            f"{base_url}/free",
            data=json.dumps({"unload_models": True, "free_memory": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5.0):
            pass
        return True
    except Exception:
        return False


def _hold_gpu_job_lock() -> None:
    """One GPU job outside the `:8188` queue at a time."""
    import sys

    from _lib import gpu_gate

    gpu_gate.hold_job_lock(" ".join(["control vectors", *sys.argv[1:2]]))


def _load_clip(encoder_name: str, device: str = "default") -> Any:
    """Load H3's Qwen3-VL text encoder via `MiniMaxH3EncoderLoader`."""
    if str(device).lower() != "cpu":
        if torch.cuda.is_available():
            _hold_gpu_job_lock()
        _free_idle_comfy_vram()
        try:
            import comfy.cli_args

            comfy.cli_args.args.mmap_torch_files = True
        except Exception:
            pass
    enc_loader_mod = _repo("h3_encoder_loader")
    (clip,) = enc_loader_mod.MiniMaxH3EncoderLoader.execute(
        encoder_name=encoder_name, device=device
    )
    csm = getattr(clip, "cond_stage_model", None)
    if csm is not None and not hasattr(csm, "memory_estimation_function"):
        csm.memory_estimation_function = lambda _tokens, device=None: 2560 * 1024 * 1024
    return clip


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
    for chunk in raw.split(os.pathsep):
        for part in chunk.split(","):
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
    if not raw:
        raise ValueError("pair source path/stem must not be empty")
    cand = Path(raw)
    if cand.is_file():
        return cand.resolve()
    stem = midlayer_stem_from_path(raw) or raw
    raw_toml = stem if stem.endswith(".toml") else f"{stem}.toml"
    for base in (USER_PAIR_BANK_DIR, PAIR_BANK_DIR, *_extra_cv_toml_dirs(), REPO_ROOT):
        p = base / raw_toml
        if p.is_file():
            return p.resolve()
    raise FileNotFoundError(
        f"pair TOML {raw!r} not found under {PAIR_BANK_DIR}, {USER_PAIR_BANK_DIR}, or H3_EXTRA_CV_DIRS"
    )


def _display_path(p: Path) -> str:
    resolved = p.resolve()
    if resolved.is_relative_to(REPO_ROOT.resolve()):
        return str(resolved.relative_to(REPO_ROOT.resolve()))
    parts = resolved.parts
    if "ComfyUI-h3-explorations" in parts:
        idx = parts.index("ComfyUI-h3-explorations")
        return str(Path(*parts[idx + 1 :]))
    return p.name


def _pair_set_to_markdown(toml_path: Path | None, ps: _sd.PairSet) -> str:
    tp_txt = ""
    if toml_path is not None:
        tp_cand = toml_path.parent / f"{toml_path.stem}_test_prompt.txt"
        if tp_cand.is_file():
            tp_txt = tp_cand.read_text(encoding="utf-8").strip()
        elif toml_path.is_file():
            raw_lines = toml_path.read_text(encoding="utf-8").splitlines()
            in_tp = False
            tp_lines: list[str] = []
            for line in raw_lines:
                if line.strip() == "# Test Scene Prompt:":
                    in_tp = True
                    continue
                if in_tp:
                    if line.startswith("#"):
                        tp_lines.append(line[1:].lstrip(" "))
                    else:
                        break
            tp_txt = "\n".join(tp_lines).strip()

    chunks: list[str] = []
    if tp_txt:
        chunks.append(f"### Test Scene Prompt\n\n{tp_txt}\n")
    chunks.append(f"### Contrastive Pairs (1–{len(ps.pairs)})\n")
    for idx, item in enumerate(ps.pairs, start=1):
        w_tag = f" (weight={item.weight:g})" if round(float(item.weight), 6) != 1.0 else ""
        chunks.append(
            f"#### Pair {idx}{w_tag}\n"
            f"##### Prompt A (Baseline)\n{item.a}\n\n"
            f"##### Prompt B (Steered)\n{item.b}\n"
        )
    if ps.holds:
        chunks.append("### Hold Pairs\n")
        for idx, h_item in enumerate(ps.holds, start=1):
            chunks.append(
                f"#### Hold {idx} ({h_item.group})\n"
                f"##### Prompt A (Baseline)\n{h_item.a}\n\n"
                f"##### Prompt B (Nuisance)\n{h_item.b}\n"
            )
    return "\n".join(chunks)


def _is_markdown_pairs_text(text: str) -> bool:
    return bool(_sd._PAIR_HEADING_RE.search(text))

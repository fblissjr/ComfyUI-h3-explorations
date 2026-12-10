"""Mid-layer Qwen3-VL (`L15..L36`) residual steering for MiniMax H3 (Image, T2VA, FL2VA, Ref2VA).

Why mid-layer Qwen3-VL instead of post-refiner Point C (`MiniMaxH3Steer`):
  - `Qwen3-VL-32B` (`L0..L49`, 5120-d) is identical across `MiniMax-H3-Image`,
    `fl2va`, `ref2va`, Base, and Pika checkpoints. One ~460 KB `.safetensors`
    file works everywhere with zero LoRA/refiner mismatch and zero DiT
    attention-hook conflicts.
  - Injecting normalized per-layer directions across 1-based layers `15..36`
    (`module indices 14..35`) with Row 0 held bitwise at `0.0x` lets Qwen3-VL's
    upper layers (`L37..L50`) and the DiT's `TokenRefiner` weave the concept
    into scene-specific contextual representations (`token_diversity ~ 0.45-0.57`,
    `body_norm_ratio ~ 0.96-1.00`) instead of adding a flat rank-1 broadcast.
  - Calibration law: storing unit `u_hat[l]` (after per-layer `[[hold]]` SVD
    orthogonalization) and extraction median `body_norm[l]` and injecting
    `delta[l] = strength * 0.039 * body_norm[l] * u_hat[l]` anchors
    `strength = 1.0` to `rel_L50 ~ 0.41-0.44` across all concepts with zero
    per-prompt calibration pass.
  - Dialogue (`<d>...</d>`), speaker tags `(S1)`, vision blocks (`tags == 0`),
    `retention_analysis:` (under `scene_only`), and Row 0 are kept bitwise
    untouched by default (`protect_dialogue=True`).
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import json
import logging
import math
import os
import tempfile
import types
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator, Mapping, Sequence

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .constants import ENCODER_DIM, import_repo_module as _repo

logger = logging.getLogger("h3_midlayer_steer")

REPO_ROOT = Path(__file__).resolve().parent.parent
COMFY_ROOT = REPO_ROOT.parent.parent

MIDLAYER_SUBDIR: str = "midlayer"
MIDLAYER_SUFFIX: str = "__qwen3vl_l15_36.safetensors"
MIDLAYER_FORMAT_VERSION: str = "h3-midlayer-vector/1"
MIDLAYER_ENCODER_NAME: str = "qwen3vl_32b"
MIDLAYER_ENCODER_DIM: int = ENCODER_DIM  # 5120
MIDLAYER_DEFAULT_START_LAYER: int = 15  # 1-based h3_lens numbering (module index 14)
MIDLAYER_DEFAULT_END_LAYER: int = 36  # 1-based h3_lens numbering (module index 35)
MIDLAYER_DEFAULT_LAYERS: tuple[int, ...] = tuple(
    range(MIDLAYER_DEFAULT_START_LAYER, MIDLAYER_DEFAULT_END_LAYER + 1)
)
MIDLAYER_BODY_FRAC_PER_LAYER: float = 0.039
MIDLAYER_DEFAULT_STRENGTH: float = 1.0
MIDLAYER_TARGETS: tuple[str, ...] = (
    "auto",
    "scene_only",
    "description_only",
    "soundscape_only",
    "all_text",
)
MIDLAYER_NODE_ID: str = "MiniMaxH3SteerEncoder"
_CLIP_SPECS_ATTR: str = "_h3_midlayer_specs"
_CLIP_ORIG_ENCODE_ATTR: str = "_h3_midlayer_orig_encode_from_tokens"
_CLIP_ORIG_CLONE_ATTR: str = "_h3_midlayer_orig_clone"

_spans = _repo("h3_spans")
_rules = _repo("h3_rules")
_lens = _repo("h3_lens")


def _control_vectors_root() -> Path:
    try:
        import folder_paths

        paths = folder_paths.get_folder_paths("control_vectors")
        if paths:
            return Path(paths[0])
        return Path(folder_paths.models_dir) / "control_vectors"
    except Exception:
        return COMFY_ROOT / "models" / "control_vectors"


def midlayer_dir() -> Path:
    return _control_vectors_root() / MIDLAYER_SUBDIR


def midlayer_relpath_for_stem(stem: str) -> str:
    clean = str(stem or "").strip()
    return f"{MIDLAYER_SUBDIR}/{clean}{MIDLAYER_SUFFIX}"


def midlayer_stem_from_path(name_or_path: str | Path) -> str | None:
    """Return the concept stem for a mid-layer vector path or filename, else None."""
    norm = str(name_or_path or "").strip().replace("\\", "/")
    if not norm:
        return None
    base = norm.rsplit("/", 1)[-1]
    if base.endswith(MIDLAYER_SUFFIX):
        stem = base[: -len(MIDLAYER_SUFFIX)]
        return stem if stem and "__" not in stem else None
    if "__qwen3vl_" in base and base.endswith(".safetensors"):
        stem = base.split("__qwen3vl_", 1)[0]
        return stem if stem and "__" not in stem else None
    return None


def is_midlayer_vector_ref(ref: str | Path | None) -> bool:
    """True when `ref` explicitly points to a mid-layer Qwen3-VL vector file."""
    if not ref:
        return False
    norm = str(ref).strip().replace("\\", "/")
    if not norm or norm == "none":
        return False
    if norm.startswith(f"{MIDLAYER_SUBDIR}/"):
        return True
    base = norm.rsplit("/", 1)[-1]
    return "__qwen3vl_" in base and base.endswith(".safetensors")


def list_midlayer_vector_files() -> list[str]:
    """Return sorted relative paths like `midlayer/<stem>__qwen3vl_l15_36.safetensors`."""
    root = midlayer_dir()
    if not root.is_dir():
        return []
    out: list[str] = []
    for p in sorted(root.glob("*.safetensors")):
        if p.is_file() and not p.name.startswith((".", "_")):
            out.append(f"{MIDLAYER_SUBDIR}/{p.name}")
    return out


def list_midlayer_stems(*, include_none: bool = True) -> list[str]:
    """Return sorted concept stems available in `control_vectors/midlayer/`."""
    stems: list[str] = []
    seen: set[str] = set()
    for rel in list_midlayer_vector_files():
        stem = midlayer_stem_from_path(rel) or rel
        if stem not in seen:
            seen.add(stem)
            stems.append(stem)
    stems.sort()
    return ["none", *stems] if include_none else stems


def resolve_midlayer_vector_path(name_or_path: str | Path) -> Path:
    """Resolve a bare stem, `midlayer/<file>`, or absolute path to an existing `.safetensors` file."""
    raw = str(name_or_path or "").strip()
    if not raw or raw == "none":
        raise ValueError("vector name must be non-empty and not 'none'")
    cand = Path(raw)
    if cand.is_file():
        return cand.resolve()
    root = _control_vectors_root()
    norm = raw.replace("\\", "/")
    for rel_cand in (
        root / norm,
        midlayer_dir() / norm,
        midlayer_dir() / f"{norm}{MIDLAYER_SUFFIX}",
    ):
        if rel_cand.is_file():
            return rel_cand.resolve()
    # Allow matching custom layer-range filenames under midlayer/<stem>__qwen3vl_*.safetensors
    mdir = midlayer_dir()
    if mdir.is_dir():
        matches = sorted(mdir.glob(f"{norm}__qwen3vl_*.safetensors"))
        if matches:
            return matches[0].resolve()
    raise FileNotFoundError(
        f"Mid-layer control vector {raw!r} not found under {midlayer_dir()}. "
        "Build it with `bench/control_vectors.py build-midlayer --all`."
    )


@dataclasses.dataclass(frozen=True)
class MidLayerVector:
    """Loaded Qwen3-VL mid-layer steering vector bundle."""

    name: str
    layers: tuple[int, ...]  # 1-based h3_lens layer indices
    u_hat: torch.Tensor  # [num_layers, 5120], float32, unit-norm rows
    body_norm: torch.Tensor  # [num_layers], float32
    raw_norm: torch.Tensor  # [num_layers], float32
    mu50: torch.Tensor | None  # [5120], float32 or None
    body_frac_per_layer: float
    metadata: dict[str, Any]
    path: Path | None = None

    @property
    def hidden_dim(self) -> int:
        return int(self.u_hat.shape[-1])

    @property
    def routing(self) -> dict[str, Any]:
        rt = self.metadata.get("routing")
        return dict(rt) if isinstance(rt, dict) else {}

    def default_target(self) -> str:
        raw = str(self.routing.get("target") or "scene_only").strip().lower()
        if raw == "soundscape_only":
            return "soundscape_only"
        if raw == "description_only":
            return "description_only"
        if raw == "all_text":
            return "all_text"
        return "scene_only"

    def layer_deltas(
        self,
        strength: float,
        *,
        start_layer: int | None = None,
        end_layer: int | None = None,
    ) -> dict[int, torch.Tensor]:
        """Compute `{layer_num: delta_vec[D]}` for the selected layer window."""
        s = float(strength)
        if not math.isfinite(s):
            raise ValueError(f"strength must be finite, got {strength!r}")
        if abs(s) < 1e-8:
            return {}
        lo = min(self.layers) if start_layer is None else int(start_layer)
        hi = max(self.layers) if end_layer is None else int(end_layer)
        if lo > hi:
            lo, hi = hi, lo
        frac = float(self.body_frac_per_layer)
        out: dict[int, torch.Tensor] = {}
        for idx, layer_num in enumerate(self.layers):
            if lo <= layer_num <= hi:
                scale = s * frac * float(self.body_norm[idx].item())
                out[int(layer_num)] = (self.u_hat[idx].to(dtype=torch.float32) * scale).contiguous()
        return out


@dataclasses.dataclass(frozen=True)
class MidLayerSteerSpec:
    """One active mid-layer steering directive attached to a cloned `CLIP`."""

    vector: str
    strength: float = MIDLAYER_DEFAULT_STRENGTH
    target: str = "auto"
    start_layer: int = MIDLAYER_DEFAULT_START_LAYER
    end_layer: int = MIDLAYER_DEFAULT_END_LAYER
    protect_dialogue: bool = True

    def is_active(self) -> bool:
        return bool(self.vector and self.vector != "none" and abs(float(self.strength)) >= 1e-6)


def save_midlayer_vector(path: str | Path, vec: MidLayerVector) -> Path:
    """Atomically write a `MidLayerVector` to `.safetensors` with `0o644` permissions."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if vec.u_hat.ndim != 2 or vec.u_hat.shape[0] != len(vec.layers):
        raise ValueError(
            f"u_hat shape {tuple(vec.u_hat.shape)} does not match {len(vec.layers)} layers"
        )
    tensors: dict[str, torch.Tensor] = {
        "u_hat": vec.u_hat.detach().to("cpu", dtype=torch.float32).contiguous(),
        "body_norm": vec.body_norm.detach().to("cpu", dtype=torch.float32).contiguous(),
        "raw_norm": vec.raw_norm.detach().to("cpu", dtype=torch.float32).contiguous(),
    }
    if vec.mu50 is not None:
        tensors["mu50"] = vec.mu50.detach().to("cpu", dtype=torch.float32).contiguous()

    meta_payload = dict(vec.metadata)
    meta_payload["format"] = MIDLAYER_FORMAT_VERSION
    meta_payload["steering_kind"] = "midlayer"
    meta_payload["name"] = vec.name
    meta_payload["encoder"] = MIDLAYER_ENCODER_NAME
    meta_payload["layers"] = [int(l) for l in vec.layers]
    meta_payload["body_frac_per_layer"] = float(vec.body_frac_per_layer)
    meta_payload.setdefault("recommended_strength", float(MIDLAYER_DEFAULT_STRENGTH))
    meta_payload.setdefault("created_utc", datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))

    rt = meta_payload.get("routing") or {}
    flat_meta = {
        "format": MIDLAYER_FORMAT_VERSION,
        "steering_kind": "midlayer",
        "name": str(vec.name),
        "encoder": MIDLAYER_ENCODER_NAME,
        "layers": f"{min(vec.layers)}..{max(vec.layers)}",
        "bus": str(rt.get("bus") or "look"),
        "target": str(rt.get("target") or "scene_only"),
        "h3_midlayer_json": json.dumps(meta_payload, ensure_ascii=False, separators=(",", ":")),
    }

    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_midlayer_", suffix=".safetensors", dir=str(target.parent))
    os.close(fd)
    try:
        save_file(tensors, tmp_name, metadata=flat_meta)
        os.chmod(tmp_name, 0o644)
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target


def read_midlayer_metadata(path: str | Path) -> dict[str, Any]:
    """Read only the JSON metadata header of a mid-layer `.safetensors` file (zero tensor load)."""
    p = Path(path)
    with safe_open(str(p), framework="pt", device="cpu") as f:
        raw_meta = f.metadata() or {}
    blob = raw_meta.get("h3_midlayer_json")
    if blob:
        try:
            parsed = json.loads(blob)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    return dict(raw_meta)


@functools.lru_cache(maxsize=128)
def _load_midlayer_cached(resolved_str: str, mtime_ns: int, size: int) -> MidLayerVector:
    del mtime_ns, size
    p = Path(resolved_str)
    with safe_open(resolved_str, framework="pt", device="cpu") as f:
        raw_meta = f.metadata() or {}
        u_hat = f.get_tensor("u_hat").to(dtype=torch.float32).contiguous()
        body_norm = f.get_tensor("body_norm").to(dtype=torch.float32).contiguous()
        raw_norm = (
            f.get_tensor("raw_norm").to(dtype=torch.float32).contiguous()
            if "raw_norm" in f.keys()
            else torch.ones_like(body_norm)
        )
        mu50 = f.get_tensor("mu50").to(dtype=torch.float32).contiguous() if "mu50" in f.keys() else None

    meta: dict[str, Any] = {}
    if raw_meta.get("h3_midlayer_json"):
        meta = json.loads(raw_meta["h3_midlayer_json"])
    else:
        meta = dict(raw_meta)

    layers_raw = meta.get("layers")
    if isinstance(layers_raw, list) and layers_raw:
        layers = tuple(int(x) for x in layers_raw)
    else:
        layers = tuple(
            range(MIDLAYER_DEFAULT_START_LAYER, MIDLAYER_DEFAULT_START_LAYER + int(u_hat.shape[0]))
        )
    if len(layers) != int(u_hat.shape[0]):
        raise ValueError(
            f"{p.name}: metadata layers ({len(layers)}) != u_hat rows ({u_hat.shape[0]})"
        )
    name = str(meta.get("name") or midlayer_stem_from_path(p) or p.stem)
    body_frac = float(meta.get("body_frac_per_layer", MIDLAYER_BODY_FRAC_PER_LAYER))
    return MidLayerVector(
        name=name,
        layers=layers,
        u_hat=u_hat,
        body_norm=body_norm,
        raw_norm=raw_norm,
        mu50=mu50,
        body_frac_per_layer=body_frac,
        metadata=meta,
        path=p,
    )


def load_midlayer_vector(name_or_path: str | Path) -> MidLayerVector:
    p = resolve_midlayer_vector_path(name_or_path)
    st = p.stat()
    return _load_midlayer_cached(str(p), int(st.st_mtime_ns), int(st.st_size))


# ---------------------------------------------------------------------------
# Runtime row masking & CLIP forward-hook injection
# ---------------------------------------------------------------------------


def _resolve_target_mode(requested: str, vec: MidLayerVector) -> str:
    req = str(requested or "auto").strip().lower()
    if req == "auto":
        return vec.default_target()
    if req not in MIDLAYER_TARGETS:
        raise ValueError(f"Unknown mid-layer target {requested!r}; expected one of {MIDLAYER_TARGETS}")
    return req


def resolve_midlayer_row_mask(
    entries: Sequence[Any],
    tags: Sequence[int] | torch.Tensor,
    tokenizer_or_clip: Any,
    *,
    target: str = "scene_only",
    protect_dialogue: bool = True,
) -> torch.BoolTensor:
    """Compute a `[L]` boolean row mask for mid-layer Qwen3-VL residual steering.

    Guarantees:
      - Row `0` is ALWAYS `False` (strict Row-0 `0.0x` gate).
      - Vision rows (`tags == 0`) are ALWAYS `False`.
      - When `protect_dialogue=True`, `<d>...</d>` dialogue and `(S1)` speaker
        tokens are ALWAYS `False`.
    """
    tag_t = torch.as_tensor(tags, dtype=torch.long).detach().cpu().flatten()
    L = int(tag_t.numel())
    if L == 0:
        return torch.zeros((0,), dtype=torch.bool)

    hf_tok = _spans.unwrap_hf_tokenizer(tokenizer_or_clip)
    decode_fn = (lambda ids: hf_tok.decode(ids, skip_special_tokens=False)) if hf_tok is not None else None
    try:
        expanded_ids = _spans.expand_token_ids(entries, tag_t)
        sm = _spans.spans(expanded_ids, tag_t, decode=decode_fn)
    except Exception as exc:
        logger.warning("[h3-midlayer] span mask fallback (tags==1, row0=False): %s", exc)
        mask = (tag_t != 0).clone()
        if L > 0:
            mask[0] = False
        return mask

    if target == "all_text":
        mask = (~sm["vision"]).clone()
    elif target in ("scene_only", "description_only", "soundscape_only"):
        mask = _spans.inference_mask(sm, target).clone()
    else:
        mask = _spans.inference_mask(sm, "scene_only").clone()

    if protect_dialogue:
        mask = mask & (~sm["dialogue"]) & (~sm["speaker"])
    mask = mask & (~sm["vision"])
    if L > 0:
        mask[0] = False
    return mask


def _find_transformer(clip: Any) -> Any | None:
    csm = getattr(clip, "cond_stage_model", None)
    if csm is None:
        return None
    for attr in ("qwen3vl_32b", "qwen3vl_4b", "qwen3vl_2b"):
        sub = getattr(csm, attr, None)
        tr = getattr(sub, "transformer", None)
        if tr is not None:
            return tr
    return getattr(csm, "transformer", None)


def _extract_token_sections(tokens: Any) -> list[list[Any]]:
    if not isinstance(tokens, Mapping) or not tokens:
        return []
    key = "qwen3vl_32b" if "qwen3vl_32b" in tokens else next(iter(tokens.keys()))
    sections = tokens.get(key)
    if not isinstance(sections, (list, tuple)):
        return []
    return [list(sec) for sec in sections]


def _resolve_active_specs(
    specs: Sequence[MidLayerSteerSpec],
) -> list[tuple[MidLayerSteerSpec, MidLayerVector, dict[int, torch.Tensor], str]]:
    resolved: list[tuple[MidLayerSteerSpec, MidLayerVector, dict[int, torch.Tensor], str]] = []
    for spec in specs:
        if not spec.is_active():
            continue
        vec = load_midlayer_vector(spec.vector)
        deltas = vec.layer_deltas(
            spec.strength,
            start_layer=spec.start_layer,
            end_layer=spec.end_layer,
        )
        if not deltas:
            continue
        target = _resolve_target_mode(spec.target, vec)
        resolved.append((spec, vec, deltas, target))
    return resolved


@contextlib.contextmanager
def midlayer_steer_context(
    clip: Any,
    specs: Sequence[MidLayerSteerSpec],
    *,
    tokens: Any | None = None,
    precomputed_masks: Sequence[torch.BoolTensor] | None = None,
    start_offset: int = 0,
) -> Generator[None, None, None]:
    """Install Qwen3-VL mid-layer forward hooks on `clip` for one encode pass.

    Supports both:
      - Standard `clip.encode_from_tokens(tokens)` (`start_offset = 0`, masks
        built lazily on the first hooked layer using `transformer.last_token_tags`).
      - Split-cached `reference_encode.condition_prompt(...)` (`start_offset = encoded.length`,
        `precomputed_masks` already sliced to `[count]`).
    """
    active = _resolve_active_specs(specs)
    if not active:
        yield
        return

    modules = _lens.encoder_layers(clip)
    depth = len(modules)
    transformer = _find_transformer(clip)
    sections = _extract_token_sections(tokens) if tokens is not None else []

    by_layer: dict[int, list[tuple[int, torch.Tensor, str, bool, str]]] = {}
    for spec_idx, (spec, vec, deltas, target) in enumerate(active):
        for layer_num, delta_vec in deltas.items():
            if 1 <= layer_num <= depth:
                by_layer.setdefault(layer_num, []).append(
                    (spec_idx, delta_vec, target, bool(spec.protect_dialogue), vec.name)
                )

    if not by_layer:
        yield
        return

    mask_cache: dict[tuple[int, int, int], torch.Tensor] = {}

    def _get_batch_mask(
        spec_idx: int,
        target: str,
        protect_dialogue: bool,
        batch_size: int,
        seq_len: int,
        device: torch.device,
    ) -> torch.Tensor:
        key = (spec_idx, batch_size, seq_len)
        cached = mask_cache.get(key)
        if cached is not None:
            return cached.to(device=device)

        if precomputed_masks is not None and spec_idx < len(precomputed_masks):
            pm = torch.as_tensor(precomputed_masks[spec_idx], dtype=torch.bool).detach().cpu()
            if pm.ndim == 1:
                if pm.numel() != seq_len:
                    raise RuntimeError(
                        f"MiniMaxH3SteerEncoder: precomputed mask length {pm.numel()} != seq_len {seq_len}"
                    )
                bm = pm.unsqueeze(0).expand(batch_size, -1).clone()
            elif pm.ndim == 2 and pm.shape == (batch_size, seq_len):
                bm = pm.clone()
            else:
                raise RuntimeError(
                    f"MiniMaxH3SteerEncoder: precomputed mask shape {tuple(pm.shape)} != ({batch_size}, {seq_len})"
                )
            if start_offset == 0 and seq_len > 0:
                bm[:, 0] = False
            mask_cache[key] = bm
            return bm.to(device=device)

        rows_list: list[torch.BoolTensor] = []
        last_tags = getattr(transformer, "last_token_tags", None) if transformer is not None else None
        for b in range(batch_size):
            entries = sections[b] if b < len(sections) else []
            if (
                batch_size == 1
                and isinstance(last_tags, torch.Tensor)
                and int(last_tags.numel()) == seq_len
            ):
                tags = last_tags.detach().cpu().flatten()
            elif entries and len(entries) == seq_len and all(
                isinstance(e[0] if isinstance(e, (tuple, list)) else e, int) for e in entries
            ):
                tags = torch.ones((seq_len,), dtype=torch.long)
            else:
                tags = None

            if entries and tags is not None:
                m = resolve_midlayer_row_mask(
                    entries,
                    tags,
                    clip,
                    target=target,
                    protect_dialogue=protect_dialogue,
                )
            else:
                m = torch.ones((seq_len,), dtype=torch.bool)
                if start_offset == 0 and seq_len > 0:
                    m[0] = False
            rows_list.append(m)

        bm = torch.stack(rows_list, dim=0)
        if start_offset == 0 and seq_len > 0:
            bm[:, 0] = False
        mask_cache[key] = bm
        return bm.to(device=device)

    handles = []

    def _make_hook(entries_at_layer: list[tuple[int, torch.Tensor, str, bool, str]]):
        def _hook(_mod, _inp, output):
            is_tuple = isinstance(output, tuple)
            x = output[0] if is_tuple else output
            if not isinstance(x, torch.Tensor) or x.ndim != 3:
                return output
            batch_size, seq_len, hidden_dim = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
            if seq_len == 0 or (start_offset == 0 and seq_len <= 1):
                return output

            x32 = x.to(dtype=torch.float32)
            x_new = x32.clone()
            touched = torch.zeros((batch_size, seq_len), dtype=torch.bool, device=x.device)
            any_touched = False

            for spec_idx, delta_cpu, target, protect_dialogue, vec_name in entries_at_layer:
                if int(delta_cpu.shape[0]) != hidden_dim:
                    raise ValueError(
                        f"MiniMaxH3SteerEncoder: vector {vec_name!r} has hidden_dim={delta_cpu.shape[0]}, "
                        f"but this encoder's hidden_dim={hidden_dim} (expected Qwen3-VL-32B 5120-d)."
                    )
                bm = _get_batch_mask(spec_idx, target, protect_dialogue, batch_size, seq_len, x.device)
                if not bool(bm.any()):
                    continue
                d = delta_cpu.to(device=x.device, dtype=torch.float32)
                x_new[bm] = x_new[bm] + d
                touched |= bm
                any_touched = True

            if not any_touched:
                return output

            x_out = x_new.to(dtype=x.dtype)
            untouched = ~touched
            if bool(untouched.any()):
                x_out[untouched] = x[untouched]
            if start_offset == 0:
                x_out[:, 0, :] = x[:, 0, :]
            return (x_out, *output[1:]) if is_tuple else x_out

        return _hook

    for layer_num, layer_entries in sorted(by_layer.items()):
        handles.append(
            modules[_lens.hook_index(layer_num, depth)].register_forward_hook(_make_hook(layer_entries))
        )
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def get_clip_midlayer_specs(clip: Any) -> tuple[MidLayerSteerSpec, ...]:
    raw = getattr(clip, _CLIP_SPECS_ATTR, None)
    if not raw:
        return ()
    return tuple(raw)


def _install_clip_wrappers(clip_obj: Any, specs: tuple[MidLayerSteerSpec, ...]) -> Any:
    setattr(clip_obj, _CLIP_SPECS_ATTR, specs)
    if not hasattr(clip_obj, _CLIP_ORIG_ENCODE_ATTR):
        setattr(clip_obj, _CLIP_ORIG_ENCODE_ATTR, clip_obj.encode_from_tokens)
    if not hasattr(clip_obj, _CLIP_ORIG_CLONE_ATTR):
        setattr(clip_obj, _CLIP_ORIG_CLONE_ATTR, clip_obj.clone)

    orig_encode = getattr(clip_obj, _CLIP_ORIG_ENCODE_ATTR)
    orig_clone = getattr(clip_obj, _CLIP_ORIG_CLONE_ATTR)

    def _wrapped_encode_from_tokens(self, tokens, return_pooled=False, return_dict=False):
        cur_specs = get_clip_midlayer_specs(self)
        if not cur_specs:
            return orig_encode(tokens, return_pooled=return_pooled, return_dict=return_dict)
        with midlayer_steer_context(self, cur_specs, tokens=tokens, start_offset=0):
            return orig_encode(tokens, return_pooled=return_pooled, return_dict=return_dict)

    def _wrapped_clone(self, *args, **kwargs):
        cloned = orig_clone(*args, **kwargs)
        cur_specs = get_clip_midlayer_specs(self)
        if cur_specs:
            _install_clip_wrappers(cloned, cur_specs)
        return cloned

    clip_obj.encode_from_tokens = types.MethodType(_wrapped_encode_from_tokens, clip_obj)
    clip_obj.clone = types.MethodType(_wrapped_clone, clip_obj)
    return clip_obj


def apply_midlayer_to_clip(clip: Any, spec: MidLayerSteerSpec) -> Any:
    """Return a cloned `CLIP` carrying `spec` (supporting multi-vector chaining)."""
    if not spec.is_active():
        return clip
    existing = get_clip_midlayer_specs(clip)
    orig_clone = getattr(clip, _CLIP_ORIG_CLONE_ATTR, None)
    cloned = orig_clone() if callable(orig_clone) else clip.clone()
    return _install_clip_wrappers(cloned, (*existing, spec))


def condition_prompt_midlayer_context(
    clip: Any,
    full_tokens: Any,
    full_tags: torch.Tensor,
    start_offset: int,
    suffix_len: int,
):
    """Context manager for `reference_encode.py::condition_prompt` suffix pass."""
    specs = get_clip_midlayer_specs(clip)
    if not specs:
        return contextlib.nullcontext()
    active = _resolve_active_specs(specs)
    if not active:
        return contextlib.nullcontext()
    sections = _extract_token_sections(full_tokens)
    entries = sections[0] if sections else []
    suffix_masks: list[torch.BoolTensor] = []
    for spec, _vec, _deltas, target in active:
        full_mask = resolve_midlayer_row_mask(
            entries,
            full_tags,
            clip,
            target=target,
            protect_dialogue=bool(spec.protect_dialogue),
        )
        sliced = full_mask[start_offset : start_offset + suffix_len].clone()
        if int(sliced.numel()) != suffix_len:
            raise RuntimeError(
                f"MiniMaxH3SteerEncoder: ref suffix mask length {sliced.numel()} != {suffix_len}"
            )
        suffix_masks.append(sliced)
    return midlayer_steer_context(
        clip,
        [spec for spec, _v, _d, _t in active],
        precomputed_masks=suffix_masks,
        start_offset=start_offset,
    )


# ---------------------------------------------------------------------------
# Batched extraction from pair banks (`prompt_bank/control_vectors/*.toml`)
# ---------------------------------------------------------------------------


def _encode_batch_capture_layers(
    clip: Any,
    texts: Sequence[str],
    layers: Sequence[int],
    *,
    max_batch_tokens: int = 3072,
    max_batch_size: int = 24,
    progress_cb=None,
) -> tuple[list[dict[int, torch.Tensor]], list[list[int]]]:
    """Run batched right-padded causal Qwen3-VL forwards capturing `layers` (1-based)."""
    modules = _lens.encoder_layers(clip)
    depth = len(modules)
    wanted = sorted({_lens._layer(int(l), depth) for l in layers})

    clean_texts = [_rules.normalize_prompt(t) for t in texts]
    tok_dicts = [clip.tokenize(ct) for ct in clean_texts]
    clip_key = next(iter(tok_dicts[0].keys()))
    entries_list: list[list[tuple[int, float]]] = [
        [(int(tid), 1.0) for tid, _w in td[clip_key][0]] for td in tok_dicts
    ]
    sub_clip = getattr(clip.cond_stage_model, clip_key)
    pad_id = int((getattr(sub_clip, "special_tokens", None) or {}).get("pad", 151643))
    csm = clip.cond_stage_model
    if not hasattr(csm, "memory_estimation_function"):
        csm.memory_estimation_function = lambda _tokens, device=None: 2560 * 1024 * 1024

    order = sorted(range(len(texts)), key=lambda i: len(entries_list[i]))
    chunks: list[list[int]] = []
    cur: list[int] = []
    for idx in order:
        cand_len = len(entries_list[idx])
        if cur and (
            len(cur) >= max_batch_size
            or (len(cur) + 1) * cand_len > max(cand_len, max_batch_tokens)
        ):
            chunks.append(cur)
            cur = [idx]
        else:
            cur.append(idx)
    if cur:
        chunks.append(cur)

    per_text_layers: list[dict[int, torch.Tensor]] = [{} for _ in texts]
    per_text_ids: list[list[int]] = [[tid for tid, _ in e] for e in entries_list]

    for c_idx, chunk in enumerate(chunks):
        max_len = max(len(entries_list[i]) for i in chunk)
        batch_sections = [
            entries_list[i] + [(pad_id, 1.0)] * (max_len - len(entries_list[i]))
            for i in chunk
        ]
        captured: dict[int, list[torch.Tensor]] = {l: [] for l in wanted}

        def make_hook(layer_num: int):
            def _hook(_mod, _inp, output):
                x = output[0] if isinstance(output, (tuple, list)) else output
                captured[layer_num].append(x.detach().to("cpu", dtype=torch.float32))

            return _hook

        handles = [
            modules[_lens.hook_index(l, depth)].register_forward_hook(make_hook(l))
            for l in wanted
        ]
        try:
            _ = clip.encode_from_tokens_scheduled({clip_key: batch_sections})
        finally:
            for h in handles:
                h.remove()

        for l in wanted:
            cat = torch.cat(captured[l], dim=0)
            if cat.shape[0] != len(chunk) or cat.shape[1] != max_len:
                raise RuntimeError(
                    f"chunk {c_idx} L{l}: captured shape {tuple(cat.shape)} != ({len(chunk)}, {max_len})"
                )
            for local_j, orig_i in enumerate(chunk):
                orig_len = len(entries_list[orig_i])
                per_text_layers[orig_i][l] = cat[local_j, :orig_len].contiguous()
        if callable(progress_cb):
            progress_cb(c_idx + 1, len(chunks), len(chunk), max_len)

    return per_text_layers, per_text_ids


def _diff_span_no_row0(ids_a: Sequence[int], ids_b: Sequence[int]) -> tuple[torch.BoolTensor, torch.BoolTensor]:
    """Boolean masks over differing token spans excluding Row 0 (causal anchor)."""
    ma, mb = _spans.differing_token_mask(ids_a, ids_b, min_shared_run=8)
    ma = ma.clone()
    mb = mb.clone()
    if ma.numel() > 1 and bool(ma[1:].any()):
        ma[0] = False
    if mb.numel() > 1 and bool(mb[1:].any()):
        mb[0] = False
    if not bool(ma.any()) or not bool(mb.any()):
        fd, ea, eb = _spans.differing_token_bounds(ids_a, ids_b)
        start = 1 if (fd == 0 and ea > 1 and eb > 1) else fd
        ma = torch.zeros((len(ids_a),), dtype=torch.bool)
        mb = torch.zeros((len(ids_b),), dtype=torch.bool)
        ma[start:ea] = True
        mb[start:eb] = True
    return ma, mb


def _pairwise_cos_summary(diffs: torch.Tensor) -> tuple[float, float]:
    """Return `(mean_pairwise_cos, split_half_cos)` for `[N, D]` float64 pair diffs."""
    n = int(diffs.shape[0])
    if n < 2:
        return 1.0, 1.0
    norms = torch.linalg.vector_norm(diffs, dim=-1, keepdim=True).clamp_min(1e-12)
    u = diffs / norms
    gram = u @ u.T
    mean_pair = float((gram.sum().item() - n) / (n * (n - 1)))
    half = n // 2
    m1 = diffs[:half].mean(dim=0)
    m2 = diffs[half:].mean(dim=0)
    denom = float(torch.linalg.vector_norm(m1).item() * torch.linalg.vector_norm(m2).item())
    split_cos = float(torch.dot(m1, m2).item() / max(denom, 1e-12))
    return mean_pair, split_cos


def extract_midlayer_vectors_batch(
    clip: Any,
    pair_sets: Sequence[tuple[Any, str]],
    *,
    layers: Sequence[int] = MIDLAYER_DEFAULT_LAYERS,
    body_frac_per_layer: float = MIDLAYER_BODY_FRAC_PER_LAYER,
    max_batch_tokens: int = 3072,
    max_batch_size: int = 24,
    progress_cb=None,
) -> list[MidLayerVector]:
    """Extract body-norm-normalized mid-layer vectors for one or more `PairSet`s in one batched GPU pass."""
    from .extract import hold_basis, project_out

    steer_layers = tuple(sorted({int(l) for l in layers}))
    modules = _lens.encoder_layers(clip)
    depth = len(modules)
    capture_layers = tuple(sorted({*steer_layers, depth}))

    # Deduplicate all unique normalized texts across all pair sets + holds
    unique_texts: list[str] = []
    text_to_idx: dict[str, int] = {}

    def _intern(text: str) -> int:
        norm = _rules.normalize_prompt(text)
        idx = text_to_idx.get(norm)
        if idx is None:
            idx = len(unique_texts)
            text_to_idx[norm] = idx
            unique_texts.append(norm)
        return idx

    indexed_sets = []
    for ps, source_path in pair_sets:
        p_idx = [(_intern(p.a), _intern(p.b), float(p.weight)) for p in ps.pairs]
        h_idx = [(_intern(h.a), _intern(h.b), str(h.group), float(h.weight)) for h in (ps.holds or ())]
        indexed_sets.append((ps, source_path, p_idx, h_idx))

    per_text_layers, per_text_ids = _encode_batch_capture_layers(
        clip,
        unique_texts,
        capture_layers,
        max_batch_tokens=max_batch_tokens,
        max_batch_size=max_batch_size,
        progress_cb=progress_cb,
    )

    results: list[MidLayerVector] = []
    for ps, source_path, p_idx, h_idx in indexed_sets:
        if not p_idx:
            raise ValueError(f"PairSet {ps.name!r} has no pairs")
        weights = torch.tensor([w for _, _, w in p_idx], dtype=torch.float64)
        w_denom = float(weights.abs().sum().item())
        if w_denom <= 1e-12:
            raise ValueError(f"PairSet {ps.name!r} weights sum to zero")

        pair_slices = [_diff_span_no_row0(per_text_ids[ia], per_text_ids[ib]) for ia, ib, _ in p_idx]
        hold_slices = [_diff_span_no_row0(per_text_ids[ia], per_text_ids[ib]) for ia, ib, _, _ in h_idx]

        u_hat_rows: list[torch.Tensor] = []
        body_norm_vals: list[float] = []
        raw_norm_vals: list[float] = []
        hold_max_loss_pct = 0.0
        mid_layer = steer_layers[len(steer_layers) // 2]
        mid_pair_cos = 0.0
        mid_split_cos = 0.0
        l50_pair_cos = 0.0
        mu50_vec: torch.Tensor | None = None

        for l in capture_layers:
            diffs_list = []
            body_norms_all = []
            for (ia, ib, _w), (sa, sb) in zip(p_idx, pair_slices):
                ha = per_text_layers[ia][l].to(dtype=torch.float64)
                hb = per_text_layers[ib][l].to(dtype=torch.float64)
                diffs_list.append(hb[sb].mean(dim=0) - ha[sa].mean(dim=0))
                if ha.shape[0] > 1:
                    body_norms_all.append(torch.linalg.vector_norm(ha[1:], dim=-1))
                if hb.shape[0] > 1:
                    body_norms_all.append(torch.linalg.vector_norm(hb[1:], dim=-1))
            diffs_mat = torch.stack(diffs_list, dim=0)  # [N, D]
            mu = (weights[:, None] * diffs_mat).sum(dim=0) / w_denom

            # Per-layer [[hold]] SVD orthogonalization
            if h_idx:
                ha_hold = []
                hb_hold = []
                h_groups = []
                h_weights = []
                for (ia, ib, grp, hw), (sa, sb) in zip(h_idx, hold_slices):
                    ha_hold.append(per_text_layers[ia][l][sa].to(dtype=torch.float64).mean(dim=0))
                    hb_hold.append(per_text_layers[ib][l][sb].to(dtype=torch.float64).mean(dim=0))
                    h_groups.append(grp)
                    h_weights.append(hw)
                try:
                    basis = hold_basis(
                        torch.stack(ha_hold, dim=0).to(dtype=torch.float32),
                        torch.stack(hb_hold, dim=0).to(dtype=torch.float32),
                        h_groups,
                        weights=torch.tensor(h_weights, dtype=torch.float32),
                    )
                    pre_nrm = float(torch.linalg.vector_norm(mu).item())
                    mu = project_out(mu.to(dtype=torch.float32), basis, alpha=1.0).to(dtype=torch.float64)
                    post_nrm = float(torch.linalg.vector_norm(mu).item())
                    if pre_nrm > 1e-12:
                        loss_pct = max(0.0, (1.0 - post_nrm / pre_nrm) * 100.0)
                        hold_max_loss_pct = max(hold_max_loss_pct, loss_pct)
                except ValueError as exc:
                    logger.warning("[h3-midlayer] %s L%d hold projection skipped: %s", ps.name, l, exc)

            if l == depth:
                mu50_vec = mu.to(dtype=torch.float32).contiguous()
                l50_pair_cos, _ = _pairwise_cos_summary(diffs_mat)
            if l in steer_layers:
                if l == mid_layer:
                    mid_pair_cos, mid_split_cos = _pairwise_cos_summary(diffs_mat)
                nrm = float(torch.linalg.vector_norm(mu).item())
                if nrm <= 1e-12:
                    raise ValueError(f"PairSet {ps.name!r} produced zero mean diff at L{l}")
                u_hat_rows.append((mu / nrm).to(dtype=torch.float32))
                raw_norm_vals.append(nrm)
                med_bn = (
                    float(torch.cat(body_norms_all, dim=0).median().item())
                    if body_norms_all
                    else 1.0
                )
                body_norm_vals.append(med_bn)

        rt_dict = ps.routing.to_dict() if getattr(ps, "routing", None) is not None else {
            "bus": "look",
            "regime": "a",
            "target": "scene_only",
            "streams": "both",
            "block_band": "all",
            "needs_ref_release": False,
            "families": ["fl2va", "ref2va", "h3_image"],
            "default_strength": 1.0,
        }
        # Mid-layer Qwen3-VL vectors are universal across every H3 family (except audio-only on h3_image).
        fams = list(rt_dict.get("families") or [])
        if "qwen3vl" not in fams:
            fams.append("qwen3vl")
        rt_dict["families"] = fams
        rt_dict["default_strength"] = float(MIDLAYER_DEFAULT_STRENGTH)

        metadata = {
            "format": MIDLAYER_FORMAT_VERSION,
            "steering_kind": "midlayer",
            "name": ps.name,
            "quality": getattr(ps, "quality", ""),
            "a_side": getattr(ps, "a_side", ""),
            "b_side": getattr(ps, "b_side", ""),
            "mode": getattr(ps, "mode", "t2va"),
            "frame": getattr(ps, "frame", "scene"),
            "encoder": MIDLAYER_ENCODER_NAME,
            "layers": list(steer_layers),
            "body_frac_per_layer": float(body_frac_per_layer),
            "recommended_strength": float(MIDLAYER_DEFAULT_STRENGTH),
            "routing": rt_dict,
            "pairs": {
                "path": str(source_path),
                "sha256": getattr(ps, "sha256", ""),
                "n_pairs": len(p_idx),
                "n_holds": len(h_idx),
                "a_side": getattr(ps, "a_side", ""),
                "b_side": getattr(ps, "b_side", ""),
            },
            "metrics": {
                "mean_pair_cos_mid": round(mid_pair_cos, 4),
                "split_half_cos_mid": round(mid_split_cos, 4),
                "mean_pair_cos_l50": round(l50_pair_cos, 4),
                "hold_max_norm_loss_pct": round(hold_max_loss_pct, 2),
                "mid_layer": int(mid_layer),
            },
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        results.append(
            MidLayerVector(
                name=ps.name,
                layers=steer_layers,
                u_hat=torch.stack(u_hat_rows, dim=0).contiguous(),
                body_norm=torch.tensor(body_norm_vals, dtype=torch.float32),
                raw_norm=torch.tensor(raw_norm_vals, dtype=torch.float32),
                mu50=mu50_vec,
                body_frac_per_layer=float(body_frac_per_layer),
                metadata=metadata,
            )
        )
    return results


# ---------------------------------------------------------------------------
# ComfyUI Node: MiniMaxH3SteerEncoder
# ---------------------------------------------------------------------------

try:
    from comfy_api.latest import io as _comfy_io
except Exception:
    _comfy_io = None


if _comfy_io is not None:

    class MiniMaxH3SteerEncoder(_comfy_io.ComfyNode):
        """Universal mid-layer Qwen3-VL (`L15..L36`) residual steering for Image & Video."""

        @classmethod
        def define_schema(cls):
            return _comfy_io.Schema(
                node_id=MIDLAYER_NODE_ID,
                display_name="MiniMax H3 Steer Encoder",
                category="MiniMaxH3/steering",
                description=(
                    "Steer Qwen3-VL-32B mid-layers (L15..L36) during prompt encoding with "
                    "Row 0 held bitwise at 0.0x and <d> dialogue / vision tokens protected. "
                    "Universal across MiniMax-H3-Image, T2VA, FL2VA, Ref2VA, Base, and Pika. "
                    "Chain multiple nodes to stack concepts cleanly."
                ),
                inputs=[
                    _comfy_io.Clip.Input(
                        "clip",
                        tooltip="Qwen3-VL-32B CLIP encoder (from CLIPLoader or MiniMaxH3EncoderLoader).",
                    ),
                    _comfy_io.Combo.Input(
                        "vector",
                        options=list_midlayer_stems(include_none=True),
                        default="none",
                        tooltip=(
                            "Mid-layer Qwen3-VL concept vector from models/control_vectors/midlayer/. "
                            "Choose 'none' to bypass cleanly."
                        ),
                    ),
                    _comfy_io.Float.Input(
                        "strength",
                        default=MIDLAYER_DEFAULT_STRENGTH,
                        min=-2.5,
                        max=2.5,
                        step=0.05,
                        tooltip=(
                            "Normalized steering strength. 1.0 lands at the calibrated rel_L50 ~ 0.42 "
                            "sweet spot (0.0 bypasses; negative steers toward pole A)."
                        ),
                    ),
                    _comfy_io.Combo.Input(
                        "target",
                        options=list(MIDLAYER_TARGETS),
                        default="auto",
                        tooltip=(
                            "Prompt rows to steer: 'auto' uses the vector's routing target "
                            "(scene_only for look, description_only for motion, soundscape_only for audio); "
                            "'all_text' steers all non-vision body rows (still protecting Row 0 and <d> when enabled)."
                        ),
                    ),
                    _comfy_io.Int.Input(
                        "start_layer",
                        default=MIDLAYER_DEFAULT_START_LAYER,
                        min=1,
                        max=50,
                        step=1,
                        tooltip="First 1-based Qwen3-VL layer to steer (default 15 = module index 14).",
                    ),
                    _comfy_io.Int.Input(
                        "end_layer",
                        default=MIDLAYER_DEFAULT_END_LAYER,
                        min=1,
                        max=50,
                        step=1,
                        tooltip="Last 1-based Qwen3-VL layer to steer inclusive (default 36 = module index 35).",
                    ),
                    _comfy_io.Boolean.Input(
                        "protect_dialogue",
                        default=True,
                        tooltip=(
                            "Keep <d>...</d> spoken dialogue and (S1) speaker tokens bitwise untouched "
                            "so heavy visual/style steering never slurs speech."
                        ),
                    ),
                ],
                outputs=[
                    _comfy_io.Clip.Output(display_name="clip"),
                    _comfy_io.String.Output(display_name="info"),
                ],
            )

        @classmethod
        def execute(
            cls,
            clip,
            vector="none",
            strength=MIDLAYER_DEFAULT_STRENGTH,
            target="auto",
            start_layer=MIDLAYER_DEFAULT_START_LAYER,
            end_layer=MIDLAYER_DEFAULT_END_LAYER,
            protect_dialogue=True,
        ):
            vec_name = str(vector or "none").strip()
            s = float(strength)
            if not vec_name or vec_name == "none" or abs(s) < 1e-6:
                return _comfy_io.NodeOutput(clip, "midlayer steer: bypassed")

            lo = int(start_layer)
            hi = int(end_layer)
            if lo > hi:
                lo, hi = hi, lo
            loaded = load_midlayer_vector(vec_name)
            resolved_target = _resolve_target_mode(str(target), loaded)
            spec = MidLayerSteerSpec(
                vector=vec_name,
                strength=s,
                target=resolved_target,
                start_layer=lo,
                end_layer=hi,
                protect_dialogue=bool(protect_dialogue),
            )
            steered_clip = apply_midlayer_to_clip(clip, spec)
            n_active = len(get_clip_midlayer_specs(steered_clip))
            info = (
                f"midlayer steer: {loaded.name} strength={s:+.2f} "
                f"layers=L{lo}..L{hi} target={resolved_target} "
                f"protect_dialogue={bool(protect_dialogue)} stack={n_active}"
            )
            logger.info("[h3-midlayer] %s", info)
            return _comfy_io.NodeOutput(steered_clip, info)
else:
    MiniMaxH3SteerEncoder = None  # type: ignore[assignment]

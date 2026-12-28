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
import threading
import types
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator, Mapping, Sequence

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .constants import CANONICAL_FAMILIES, ENCODER_DIM, import_repo_module as _repo, normalize_families

logger = logging.getLogger("h3_midlayer_steer")

REPO_ROOT = Path(__file__).resolve().parent.parent
COMFY_ROOT = REPO_ROOT.parent.parent

MIDLAYER_SUBDIR: str = "midlayer"
MIDLAYER_SUFFIX: str = "__qwen3vl_l15_36.safetensors"
MIDLAYER_FORMAT_VERSION: str = "h3-midlayer-vector/2"
MIDLAYER_LEGACY_FORMAT_VERSION: str = "h3-midlayer-vector/1"
MIDLAYER_SUPPORTED_FORMATS: tuple[str, ...] = (
    MIDLAYER_LEGACY_FORMAT_VERSION,
    MIDLAYER_FORMAT_VERSION,
)
MIDLAYER_ENCODER_NAME: str = "qwen3vl_32b"
MIDLAYER_ENCODER_DIM: int = ENCODER_DIM  # 5120
MIDLAYER_DEFAULT_START_LAYER: int = 15  # 1-based h3_lens numbering (module index 14)
MIDLAYER_DEFAULT_END_LAYER: int = 36  # 1-based h3_lens numbering (module index 35)
MIDLAYER_DEFAULT_LAYERS: tuple[int, ...] = tuple(
    range(MIDLAYER_DEFAULT_START_LAYER, MIDLAYER_DEFAULT_END_LAYER + 1)
)
MIDLAYER_BODY_FRAC_PER_LAYER: float = 0.039
MIDLAYER_DEFAULT_STRENGTH: float = 1.0
MIDLAYER_LAYER_WEIGHTING_MODES: tuple[str, ...] = ("snr", "flat")
MIDLAYER_DEFAULT_LAYER_WEIGHTING: str = "snr"
MIDLAYER_SNR_GAMMA: float = 1.5
MIDLAYER_MAX_LAYER_WEIGHT: float = 2.0
MIDLAYER_ERASURE_ANCHOR_COUNT: int = 6
MIDLAYER_ERASURE_MAX_RANK: int = 4
MIDLAYER_ERASURE_RIDGE_REL: float = 0.15
MIDLAYER_ERASURE_CONTRASTIVE_ALPHA: float = 0.5
MIDLAYER_ERASURE_DEFAULT_STRENGTH: float = 0.35
MIDLAYER_ERASURE_MAX_BODY_FRAC: float = 0.08
MIDLAYER_ERASURE_MIN_PAIRS: int = 6
MIDLAYER_STACK_KNEE_MULT: float = 1.6
MIDLAYER_STACK_CEIL_MULT: float = 2.2
MIDLAYER_TARGETS: tuple[str, ...] = (
    "auto",
    "scene_only",
    "description_only",
    "look_only",
    "soundscape_only",
    "after_dialogue",
    "all_text",
)
MIDLAYER_NODE_ID: str = "MiniMaxH3SteerEncoder"
CONTROL_VECTORS_FOLDER: str = "control_vectors"
_CLIP_SPECS_ATTR: str = "_h3_midlayer_specs"
_CLIP_ORIG_ENCODE_ATTR: str = "_h3_midlayer_orig_encode_from_tokens"
_CLIP_ORIG_CLONE_ATTR: str = "_h3_midlayer_orig_clone"
_ACTIVE_CONTEXT_LOCAL = threading.local()

_spans = _repo("h3_spans")
_rules = _repo("h3_rules")
_lens = _repo("h3_lens")


def register_control_vectors_folder() -> None:
    """Register `<ComfyUI models dir>/control_vectors` in `folder_paths`."""
    try:
        import folder_paths
    except ImportError:
        return
    default_cv_dir = os.path.join(folder_paths.models_dir, CONTROL_VECTORS_FOLDER)
    os.makedirs(default_cv_dir, exist_ok=True)
    folder_paths.add_model_folder_path(CONTROL_VECTORS_FOLDER, default_cv_dir, is_default=True)
    folder_paths.folder_names_and_paths[CONTROL_VECTORS_FOLDER] = (
        folder_paths.folder_names_and_paths[CONTROL_VECTORS_FOLDER][0],
        {".safetensors"},
    )


def _control_vectors_roots() -> list[Path]:
    """Return deduplicated configured `control_vectors` roots (`folder_paths` + default)."""
    cands: list[Path] = []
    try:
        import folder_paths

        for p in folder_paths.get_folder_paths("control_vectors") or ():
            cands.append(Path(p))
        if not cands:
            cands.append(Path(folder_paths.models_dir) / "control_vectors")
    except Exception:
        cands.append(COMFY_ROOT / "models" / "control_vectors")
    out: list[Path] = []
    seen: set[Path] = set()
    for c in cands:
        try:
            res = c.resolve()
        except Exception:
            res = c
        if res not in seen:
            seen.add(res)
            out.append(c)
    return out


def _control_vectors_root() -> Path:
    return _control_vectors_roots()[0]


def midlayer_dirs() -> list[Path]:
    return [r / MIDLAYER_SUBDIR for r in _control_vectors_roots()]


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
    """Return sorted relative paths like `midlayer/<stem>__qwen3vl_l15_36.safetensors` across roots."""
    seen: set[str] = set()
    for mdir in midlayer_dirs():
        if not mdir.is_dir():
            continue
        for p in sorted(mdir.glob("*.safetensors")):
            if p.is_file() and not p.name.startswith((".", "_")):
                seen.add(f"{MIDLAYER_SUBDIR}/{p.name}")
    return sorted(seen)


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
    """Resolve a bare stem, `midlayer/<file>`, or absolute path across all configured roots."""
    raw = str(name_or_path or "").strip()
    if not raw or raw == "none":
        raise ValueError("vector name must be non-empty and not 'none'")
    cand = Path(raw)
    if cand.is_file():
        return cand.resolve()
    norm = raw.replace("\\", "/")
    for root in _control_vectors_roots():
        mdir = root / MIDLAYER_SUBDIR
        for rel_cand in (
            root / norm,
            mdir / norm,
            mdir / f"{norm}{MIDLAYER_SUFFIX}",
        ):
            if rel_cand.is_file():
                return rel_cand.resolve()
    for mdir in midlayer_dirs():
        if mdir.is_dir():
            matches = sorted(mdir.glob(f"{norm}__qwen3vl_*.safetensors"))
            if matches:
                return matches[0].resolve()
    raise FileNotFoundError(
        f"Mid-layer control vector {raw!r} not found under {midlayer_dirs()}. "
        "Build it with `bench/control_vectors.py build-midlayer --all`."
    )


@dataclasses.dataclass(frozen=True)
class MidLayerVector:
    """Loaded Qwen3-VL mid-layer steering vector bundle (v1 flat or v2 SNR + erasure)."""

    name: str
    layers: tuple[int, ...]  # 1-based h3_lens layer indices
    u_hat: torch.Tensor  # [num_layers, 5120], float32, unit-norm rows
    body_norm: torch.Tensor  # [num_layers], float32
    raw_norm: torch.Tensor  # [num_layers], float32
    mu50: torch.Tensor | None  # [5120], float32 or None
    body_frac_per_layer: float
    metadata: dict[str, Any]
    path: Path | None = None
    layer_weight: torch.Tensor | None = None  # [num_layers], float32, mean == 1.0
    layer_pair_cos: torch.Tensor | None = None  # [num_layers], float32
    erasure_layers: tuple[int, ...] = ()  # sorted 1-based stratified anchor layers
    erasure_vr: torch.Tensor | None = None  # [K, r_max, 5120], float32, orthonormal rows per anchor
    erasure_diag: torch.Tensor | None = None  # [K, r_max], float32 in [0, 1]

    @property
    def hidden_dim(self) -> int:
        return int(self.u_hat.shape[-1])

    @property
    def routing(self) -> dict[str, Any]:
        rt = self.metadata.get("routing")
        return dict(rt) if isinstance(rt, dict) else {}

    def default_target(self) -> str:
        raw = str(self.routing.get("target") or "scene_only").strip().lower()
        if raw in ("soundscape_only", "description_only", "look_only", "after_dialogue", "all_text"):
            return raw
        return "scene_only"

    def layer_deltas(
        self,
        strength: float,
        *,
        start_layer: int | None = None,
        end_layer: int | None = None,
        layer_weighting: str = MIDLAYER_DEFAULT_LAYER_WEIGHTING,
    ) -> dict[int, torch.Tensor]:
        """Compute `{layer_num: delta_vec[D]}` for the selected layer window."""
        s = float(strength)
        if not math.isfinite(s):
            raise ValueError(f"strength must be finite, got {strength!r}")
        lw_mode = str(layer_weighting or MIDLAYER_DEFAULT_LAYER_WEIGHTING).strip().lower()
        if lw_mode not in MIDLAYER_LAYER_WEIGHTING_MODES:
            raise ValueError(
                f"layer_weighting must be one of {MIDLAYER_LAYER_WEIGHTING_MODES}, got {layer_weighting!r}"
            )
        if abs(s) < 1e-8:
            return {}
        lo = min(self.layers) if start_layer is None else int(start_layer)
        hi = max(self.layers) if end_layer is None else int(end_layer)
        if lo > hi:
            lo, hi = hi, lo
        frac = float(self.body_frac_per_layer)
        use_snr = lw_mode == "snr" and self.layer_weight is not None and len(self.layer_weight) == len(self.layers)
        out: dict[int, torch.Tensor] = {}
        for idx, layer_num in enumerate(self.layers):
            if lo <= layer_num <= hi:
                lw = float(self.layer_weight[idx].item()) if use_snr else 1.0
                scale = s * frac * float(self.body_norm[idx].item()) * lw
                out[int(layer_num)] = (self.u_hat[idx].to(dtype=torch.float32) * scale).contiguous()
        return out

    def layer_erasure_map(
        self,
        *,
        start_layer: int | None = None,
        end_layer: int | None = None,
    ) -> dict[int, tuple[torch.Tensor, torch.Tensor, float]]:
        """Return `{anchor_layer: (vr[r, D], diag[r], body_norm_f)}` within `[start_layer, end_layer]`."""
        if (
            self.erasure_vr is None
            or self.erasure_diag is None
            or not self.erasure_layers
        ):
            return {}
        lo = min(self.layers) if start_layer is None else int(start_layer)
        hi = max(self.layers) if end_layer is None else int(end_layer)
        if lo > hi:
            lo, hi = hi, lo
        bn_by_layer = {int(ln): float(self.body_norm[idx].item()) for idx, ln in enumerate(self.layers)}
        fallback_bn = float(self.body_norm.median().item()) if self.body_norm.numel() > 0 else 1.0
        out: dict[int, tuple[torch.Tensor, torch.Tensor, float]] = {}
        n_anchors = min(
            len(self.erasure_layers),
            int(self.erasure_vr.shape[0]),
            int(self.erasure_diag.shape[0]),
        )
        for k_idx in range(n_anchors):
            anchor_l = int(self.erasure_layers[k_idx])
            if not (lo <= anchor_l <= hi):
                continue
            d_row = self.erasure_diag[k_idx].to(dtype=torch.float32).clamp(0.0, 1.0)
            v_mat = self.erasure_vr[k_idx].to(dtype=torch.float32)
            keep = d_row > 1e-9
            if not bool(keep.any()):
                continue
            out[anchor_l] = (
                v_mat[keep].contiguous(),
                d_row[keep].contiguous(),
                bn_by_layer.get(anchor_l, fallback_bn),
            )
        return out

    def layer_eff_weights(
        self,
        *,
        start_layer: int | None = None,
        end_layer: int | None = None,
        layer_weighting: str = MIDLAYER_DEFAULT_LAYER_WEIGHTING,
    ) -> dict[int, float]:
        """Return `{layer_num: eff_weight}` matching `layer_deltas` scaling."""
        lw_mode = str(layer_weighting or MIDLAYER_DEFAULT_LAYER_WEIGHTING).strip().lower()
        if lw_mode not in MIDLAYER_LAYER_WEIGHTING_MODES:
            raise ValueError(
                f"layer_weighting must be one of {MIDLAYER_LAYER_WEIGHTING_MODES}, got {layer_weighting!r}"
            )
        lo = min(self.layers) if start_layer is None else int(start_layer)
        hi = max(self.layers) if end_layer is None else int(end_layer)
        if lo > hi:
            lo, hi = hi, lo
        use_snr = lw_mode == "snr" and self.layer_weight is not None and len(self.layer_weight) == len(self.layers)
        return {
            int(layer_num): (float(self.layer_weight[idx].item()) if use_snr else 1.0)
            for idx, layer_num in enumerate(self.layers)
            if lo <= layer_num <= hi
        }

    def layer_unit_map(
        self,
        *,
        start_layer: int | None = None,
        end_layer: int | None = None,
    ) -> dict[int, tuple[torch.Tensor, float]]:
        """Return `{layer_num: (u_hat[D], body_norm_f)}` within `[start_layer, end_layer]`."""
        lo = min(self.layers) if start_layer is None else int(start_layer)
        hi = max(self.layers) if end_layer is None else int(end_layer)
        if lo > hi:
            lo, hi = hi, lo
        return {
            int(ln): (
                self.u_hat[idx].to(dtype=torch.float32).contiguous(),
                float(self.body_norm[idx].item()),
            )
            for idx, ln in enumerate(self.layers)
            if lo <= ln <= hi
        }


@dataclasses.dataclass(frozen=True)
class MidLayerSteerSpec:
    """One active mid-layer steering directive attached to a cloned `CLIP`."""

    vector: str
    strength: float = MIDLAYER_DEFAULT_STRENGTH
    target: str = "auto"
    start_layer: int = MIDLAYER_DEFAULT_START_LAYER
    end_layer: int = MIDLAYER_DEFAULT_END_LAYER
    protect_dialogue: bool = True
    layer_weighting: str = MIDLAYER_DEFAULT_LAYER_WEIGHTING
    erasure_strength: float = MIDLAYER_ERASURE_DEFAULT_STRENGTH
    span_text: str = ""

    def is_active(self) -> bool:
        if not (self.vector and self.vector != "none"):
            return False
        return abs(float(self.strength)) >= 1e-6 or float(self.erasure_strength) >= 1e-6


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
    has_v3 = False
    if vec.layer_weight is not None:
        tensors["layer_weight"] = vec.layer_weight.detach().to("cpu", dtype=torch.float32).contiguous()
        has_v3 = True
    if vec.layer_pair_cos is not None:
        tensors["layer_pair_cos"] = vec.layer_pair_cos.detach().to("cpu", dtype=torch.float32).contiguous()
    if vec.erasure_layers and vec.erasure_vr is not None and vec.erasure_diag is not None:
        tensors["erasure_layers"] = torch.tensor([int(l) for l in vec.erasure_layers], dtype=torch.int32)
        tensors["erasure_vr"] = vec.erasure_vr.detach().to("cpu", dtype=torch.float32).contiguous()
        tensors["erasure_diag"] = vec.erasure_diag.detach().to("cpu", dtype=torch.float32).contiguous()
        has_v3 = True

    meta_payload = dict(vec.metadata)
    fmt = MIDLAYER_FORMAT_VERSION if has_v3 else str(meta_payload.get("format") or MIDLAYER_LEGACY_FORMAT_VERSION)
    meta_payload["format"] = fmt
    meta_payload["steering_kind"] = "midlayer"
    meta_payload["name"] = vec.name
    meta_payload["encoder"] = MIDLAYER_ENCODER_NAME
    meta_payload["layers"] = [int(l) for l in vec.layers]
    meta_payload["body_frac_per_layer"] = float(vec.body_frac_per_layer)
    if vec.erasure_layers and vec.erasure_vr is not None:
        meta_payload["erasure_layers"] = [int(l) for l in vec.erasure_layers]
        meta_payload["erasure_rank"] = int(vec.erasure_vr.shape[1])
    meta_payload.setdefault("recommended_strength", float(MIDLAYER_DEFAULT_STRENGTH))
    meta_payload.setdefault("created_utc", datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))

    rt = meta_payload.get("routing") or {}
    flat_meta = {
        "format": fmt,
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
        layer_weight = (
            f.get_tensor("layer_weight").to(dtype=torch.float32).contiguous()
            if "layer_weight" in f.keys()
            else None
        )
        layer_pair_cos = (
            f.get_tensor("layer_pair_cos").to(dtype=torch.float32).contiguous()
            if "layer_pair_cos" in f.keys()
            else None
        )
        erasure_layers_t = (
            f.get_tensor("erasure_layers").to(dtype=torch.int64).contiguous()
            if "erasure_layers" in f.keys()
            else None
        )
        erasure_vr = (
            f.get_tensor("erasure_vr").to(dtype=torch.float32).contiguous()
            if "erasure_vr" in f.keys()
            else None
        )
        erasure_diag = (
            f.get_tensor("erasure_diag").to(dtype=torch.float32).contiguous()
            if "erasure_diag" in f.keys()
            else None
        )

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
    if layer_weight is not None and int(layer_weight.numel()) != len(layers):
        raise ValueError(
            f"{p.name}: layer_weight len ({layer_weight.numel()}) != layers ({len(layers)})"
        )
    if layer_pair_cos is not None and int(layer_pair_cos.numel()) != len(layers):
        raise ValueError(
            f"{p.name}: layer_pair_cos len ({layer_pair_cos.numel()}) != layers ({len(layers)})"
        )
    erasure_layers: tuple[int, ...] = ()
    if erasure_layers_t is not None and erasure_layers_t.numel() > 0:
        erasure_layers = tuple(int(x) for x in erasure_layers_t.flatten().tolist())
    elif isinstance(meta.get("erasure_layers"), list) and meta["erasure_layers"]:
        erasure_layers = tuple(int(x) for x in meta["erasure_layers"])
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
        layer_weight=layer_weight,
        layer_pair_cos=layer_pair_cos,
        erasure_layers=erasure_layers,
        erasure_vr=erasure_vr,
        erasure_diag=erasure_diag,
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


def parse_span_phrases(span_text: str | Sequence[str] | None) -> tuple[str, ...]:
    """Parse optional pipe- or newline-separated prompt substrings for span-scoped steering."""
    if span_text is None:
        return ()
    if isinstance(span_text, str):
        raw_parts = span_text.replace("\n", "|").split("|")
    else:
        raw_parts = []
        for item in span_text:
            raw_parts.extend(str(item or "").replace("\n", "|").split("|"))
    out: list[str] = []
    seen: set[str] = set()
    for part in raw_parts:
        clean = part.strip()
        if clean and clean.lower() not in seen:
            seen.add(clean.lower())
            out.append(clean)
    return tuple(out)


def resolve_midlayer_row_mask(
    entries: Sequence[Any],
    tags: Sequence[int] | torch.Tensor,
    tokenizer_or_clip: Any,
    *,
    target: str = "scene_only",
    protect_dialogue: bool = True,
    span_text: str | Sequence[str] = "",
) -> torch.BoolTensor:
    """Compute a `[L]` boolean row mask for mid-layer Qwen3-VL residual steering.

    Guarantees:
      - Row `0` is ALWAYS `False` (strict Row-0 `0.0x` gate).
      - Vision rows (`tags == 0`) are ALWAYS `False`.
      - When `protect_dialogue=True`, `<d>...</d>` dialogue and `(S1)` speaker
        tokens are ALWAYS `False`.
      - When `span_text` is non-empty, restricts steering strictly to tokens
        overlapping the matched prompt substring(s) (failing safe to all-False
        rather than global steering if no tokens match).
    """
    tag_t = torch.as_tensor(tags, dtype=torch.long).detach().cpu().flatten()
    L = int(tag_t.numel())
    if L == 0:
        return torch.zeros((0,), dtype=torch.bool)

    phrases = parse_span_phrases(span_text)
    hf_tok = _spans.unwrap_hf_tokenizer(tokenizer_or_clip)
    decode_fn = (lambda ids: hf_tok.decode(ids, skip_special_tokens=False)) if hf_tok is not None else None
    try:
        expanded_ids = _spans.expand_token_ids(entries, tag_t)
        sm = _spans.spans(expanded_ids, tag_t, decode=decode_fn)
    except Exception as exc:
        if phrases:
            logger.warning(
                "[h3-midlayer] span_text=%r could not resolve spans (%s); bypassing to avoid global bleed",
                span_text,
                exc,
            )
            return torch.zeros((L,), dtype=torch.bool)
        logger.warning("[h3-midlayer] span mask fallback (tags==1, row0=False): %s", exc)
        mask = (tag_t != 0).clone()
        if L > 0:
            mask[0] = False
        return mask

    if target == "all_text":
        mask = (~sm["vision"]).clone()
    elif target in ("scene_only", "description_only", "look_only", "soundscape_only", "after_dialogue"):
        mask = _spans.inference_mask(sm, target).clone()
    else:
        mask = _spans.inference_mask(sm, "scene_only").clone()

    if phrases:
        try:
            p_mask, matched = _spans.phrase_token_mask(sm, phrases, tokenizer=hf_tok)
        except Exception as exc:
            logger.warning(
                "[h3-midlayer] span_text=%r phrase matching failed (%s); bypassing to avoid global bleed",
                span_text,
                exc,
            )
            return torch.zeros((L,), dtype=torch.bool)
        if not matched or not bool((mask & p_mask).any().item()):
            logger.warning(
                "[h3-midlayer] span_text=%r matched 0 steerable tokens (target=%s); bypassing steering for this spec",
                span_text,
                target,
            )
            return torch.zeros((L,), dtype=torch.bool)
        mask = mask & p_mask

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
) -> list[
    tuple[
        MidLayerSteerSpec,
        MidLayerVector,
        dict[int, torch.Tensor],
        dict[int, float],
        dict[int, tuple[torch.Tensor, float]],
        dict[int, tuple[torch.Tensor, torch.Tensor, float]],
        str,
        float,
    ]
]:
    resolved: list[
        tuple[
            MidLayerSteerSpec,
            MidLayerVector,
            dict[int, torch.Tensor],
            dict[int, float],
            dict[int, tuple[torch.Tensor, float]],
            dict[int, tuple[torch.Tensor, torch.Tensor, float]],
            str,
            float,
        ]
    ] = []
    for spec in specs:
        if not spec.is_active():
            continue
        vec = load_midlayer_vector(spec.vector)
        eff_weights = vec.layer_eff_weights(
            start_layer=spec.start_layer,
            end_layer=spec.end_layer,
            layer_weighting=spec.layer_weighting,
        )
        unit_map = vec.layer_unit_map(
            start_layer=spec.start_layer,
            end_layer=spec.end_layer,
        )
        if not unit_map:
            continue
        s_val = float(spec.strength)
        eff_er_beta = min(1.0, max(0.0, float(spec.erasure_strength)))
        deltas = (
            vec.layer_deltas(
                s_val,
                start_layer=spec.start_layer,
                end_layer=spec.end_layer,
                layer_weighting=spec.layer_weighting,
            )
            if abs(s_val) >= 1e-6
            else {}
        )
        erasure_map = (
            vec.layer_erasure_map(
                start_layer=spec.start_layer,
                end_layer=spec.end_layer,
            )
            if eff_er_beta >= 1e-6 and s_val >= -1e-6
            else {}
        )
        if not deltas and not erasure_map:
            continue
        target = _resolve_target_mode(spec.target, vec)
        resolved.append((spec, vec, deltas, eff_weights, unit_map, erasure_map, target, eff_er_beta))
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
    from .math_ops import orthogonalize_erasure_against_holds

    active = _resolve_active_specs(specs)
    if not active:
        yield
        return

    modules = _lens.encoder_layers(clip)
    depth = len(modules)
    transformer = _find_transformer(clip)
    sections = _extract_token_sections(tokens) if tokens is not None else []

    by_layer: dict[int, list[tuple[Any, ...]]] = {}
    for spec_idx, (spec, vec, deltas, eff_weights, unit_map, erasure_map, target, eff_er_beta) in enumerate(active):
        for layer_num, (u_hat_l, bn_l) in unit_map.items():
            if not (1 <= layer_num <= depth):
                continue
            delta_vec = deltas.get(layer_num)
            if delta_vec is None and layer_num not in erasure_map:
                continue
            if delta_vec is None:
                delta_vec = torch.zeros_like(u_hat_l)
            lw_l = float(eff_weights.get(layer_num, 1.0))
            er_l = erasure_map.get(layer_num)
            s_val_f = float(spec.strength)
            delta_nonzero = (abs(s_val_f) >= 1e-6) and (float(delta_vec.abs().max().item()) > 0.0)
            by_layer.setdefault(layer_num, []).append(
                (
                    spec_idx,
                    delta_vec,
                    u_hat_l,
                    float(bn_l),
                    lw_l,
                    s_val_f,
                    float(eff_er_beta),
                    float(vec.body_frac_per_layer),
                    er_l,
                    target,
                    bool(spec.protect_dialogue),
                    vec.name,
                    delta_nonzero,
                )
            )

    if not by_layer:
        yield
        return

    mask_cache: dict[
        tuple[int, int, int],
        tuple[torch.Tensor, bool, list[list[int]], dict[torch.device, torch.Tensor]],
    ] = {}

    def _get_batch_mask(
        spec_idx: int,
        target: str,
        protect_dialogue: bool,
        batch_size: int,
        seq_len: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor | None, bool, list[list[int]]]:
        key = (spec_idx, batch_size, seq_len)
        cached = mask_cache.get(key)
        if cached is not None:
            bm_cpu, has_any, row_pos, dev_map = cached
            if not has_any:
                return bm_cpu, None, False, row_pos
            bm_dev = dev_map.get(device)
            if bm_dev is None:
                bm_dev = bm_cpu if device.type == "cpu" else bm_cpu.to(device=device)
                dev_map[device] = bm_dev
            return bm_cpu, bm_dev, True, row_pos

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
            has_any = bool(bm.any().item())
            row_pos = [bm[b].nonzero(as_tuple=False).flatten().tolist() for b in range(batch_size)]
            dev_map: dict[torch.device, torch.Tensor] = {}
            bm_dev: torch.Tensor | None = None
            if has_any:
                bm_dev = bm if device.type == "cpu" else bm.to(device=device)
                dev_map[device] = bm_dev
            mask_cache[key] = (bm, has_any, row_pos, dev_map)
            return bm, bm_dev, has_any, row_pos

        rows_list: list[torch.BoolTensor] = []
        last_tags = getattr(transformer, "last_token_tags", None) if transformer is not None else None
        for b in range(batch_size):
            entries = sections[b] if b < len(sections) else []
            tags: torch.Tensor | None = None
            raw_items = [e[0] if isinstance(e, (tuple, list)) else e for e in entries]
            has_vision_dict = any(isinstance(x, dict) for x in raw_items)

            if isinstance(last_tags, torch.Tensor):
                cand_tags: torch.Tensor | None = None
                if last_tags.ndim == 2 and tuple(last_tags.shape) == (batch_size, seq_len):
                    cand_tags = last_tags[b].detach().cpu().flatten()
                elif batch_size == 1 and int(last_tags.numel()) == seq_len:
                    cand_tags = last_tags.detach().cpu().flatten()
                if cand_tags is not None and (not has_vision_dict or bool((cand_tags == 0).any())):
                    tags = cand_tags

            if tags is None and entries and len(raw_items) == seq_len and not has_vision_dict and all(
                isinstance(x, int) for x in raw_items
            ):
                in_vis = False
                tag_vals: list[int] = []
                for tok_id in raw_items:
                    if tok_id == _spans.VISION_START:
                        in_vis = True
                        tag_vals.append(0)
                    elif tok_id == _spans.VISION_END:
                        tag_vals.append(0)
                        in_vis = False
                    else:
                        tag_vals.append(0 if in_vis else 1)
                tags = torch.tensor(tag_vals, dtype=torch.long)
            elif tags is None and entries and has_vision_dict:
                # Try exact single-vision-block reconstruction when only one (VISION_START, dict, VISION_END) block exists.
                vis_blocks: list[int] = []
                other_dicts = False
                ii = 0
                while ii < len(raw_items):
                    if (
                        raw_items[ii] == _spans.VISION_START
                        and ii + 2 < len(raw_items)
                        and isinstance(raw_items[ii + 1], dict)
                        and raw_items[ii + 2] == _spans.VISION_END
                    ):
                        vis_blocks.append(ii)
                        ii += 3
                    elif isinstance(raw_items[ii], dict):
                        other_dicts = True
                        ii += 1
                    else:
                        ii += 1
                if len(vis_blocks) == 1 and not other_dicts:
                    vis_len = seq_len - (len(raw_items) - 3)
                    if vis_len >= 3:
                        b0 = vis_blocks[0]
                        tags = torch.ones((seq_len,), dtype=torch.long)
                        tags[b0 : b0 + vis_len] = 0

            span_text_spec = str(active[spec_idx][0].span_text or "").strip() if spec_idx < len(active) else ""
            if entries and tags is not None:
                m = resolve_midlayer_row_mask(
                    entries,
                    tags,
                    clip,
                    target=target,
                    protect_dialogue=protect_dialogue,
                    span_text=span_text_spec,
                )
            elif entries and has_vision_dict:
                # Multi-vision batch item without matching last_tags: protect all prefix/vision rows and
                # run exact span/dialogue resolution on the pure-text prompt tail after the last vision block.
                last_dict_idx = max(i for i, x in enumerate(raw_items) if isinstance(x, dict))
                tail_start = (
                    last_dict_idx + 2
                    if (last_dict_idx + 1 < len(raw_items) and raw_items[last_dict_idx + 1] == _spans.VISION_END)
                    else last_dict_idx + 1
                )
                tail_entries = entries[tail_start:]
                tail_len = len(tail_entries)
                prefix_len = seq_len - tail_len
                if (
                    tail_len > 0
                    and prefix_len >= 0
                    and all(isinstance(e[0] if isinstance(e, (tuple, list)) else e, int) for e in tail_entries)
                ):
                    logger.warning(
                        "[h3-midlayer] batch item %d/%d has multiple vision blocks without per-batch token tags; "
                        "protecting prefix [0:%d] and resolving prompt tail [%d:%d] with dialogue/vision guards",
                        b + 1,
                        batch_size,
                        prefix_len,
                        prefix_len,
                        seq_len,
                    )
                    dummy_entries = [
                        (_spans.VISION_START, 1.0),
                        ({"type": "image"}, 1.0),
                        (_spans.VISION_END, 1.0),
                        *tail_entries,
                    ]
                    dummy_tags = torch.cat(
                        [
                            torch.zeros((3,), dtype=torch.long),
                            torch.ones((tail_len,), dtype=torch.long),
                        ],
                        dim=0,
                    )
                    tail_mask = resolve_midlayer_row_mask(
                        dummy_entries,
                        dummy_tags,
                        clip,
                        target=target,
                        protect_dialogue=protect_dialogue,
                        span_text=span_text_spec,
                    )[3:]
                    m = torch.zeros((seq_len,), dtype=torch.bool)
                    m[prefix_len:] = tail_mask
                else:
                    logger.warning(
                        "[h3-midlayer] batch item %d/%d has unaligned vision entries (entries=%d, seq_len=%d) "
                        "without token tags; bypassing steering on this item to preserve vision/dialogue protection",
                        b + 1,
                        batch_size,
                        len(entries),
                        seq_len,
                    )
                    m = torch.zeros((seq_len,), dtype=torch.bool)
            else:
                if span_text_spec:
                    logger.warning(
                        "[h3-midlayer] batch item %d/%d could not align tokens for span_text=%r; "
                        "bypassing steering on this item to avoid global bleed",
                        b + 1,
                        batch_size,
                        span_text_spec,
                    )
                    m = torch.zeros((seq_len,), dtype=torch.bool)
                else:
                    if entries:
                        logger.warning(
                            "[h3-midlayer] batch item %d/%d token length mismatch (entries=%d, seq_len=%d) "
                            "without token tags; falling back to all non-row0 rows",
                            b + 1,
                            batch_size,
                            len(entries),
                            seq_len,
                        )
                    m = torch.ones((seq_len,), dtype=torch.bool)
                    if start_offset == 0 and seq_len > 0:
                        m[0] = False
            rows_list.append(m)

        bm = torch.stack(rows_list, dim=0)
        if start_offset == 0 and seq_len > 0:
            bm[:, 0] = False
        has_any = bool(bm.any().item())
        row_pos = [bm[b].nonzero(as_tuple=False).flatten().tolist() for b in range(batch_size)]
        dev_map: dict[torch.device, torch.Tensor] = {}
        bm_dev: torch.Tensor | None = None
        if has_any:
            bm_dev = bm if device.type == "cpu" else bm.to(device=device)
            dev_map[device] = bm_dev
        mask_cache[key] = (bm, has_any, row_pos, dev_map)
        return bm, bm_dev, has_any, row_pos

    handles = []

    def _make_hook(entries_at_layer: list[tuple[Any, ...]]):
        def _hook(_mod, _inp, output):
            is_tuple = isinstance(output, tuple)
            x = output[0] if is_tuple else output
            if not isinstance(x, torch.Tensor) or x.ndim != 3:
                return output
            batch_size, seq_len, hidden_dim = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
            if seq_len == 0 or (start_offset == 0 and seq_len <= 1):
                return output

            active_at_layer: list[tuple[Any, ...]] = []
            for (
                spec_idx,
                delta_cpu,
                u_hat_cpu,
                bn_l,
                lw_l,
                s_val,
                er_beta,
                body_frac_v,
                er_l,
                target,
                protect_dialogue,
                vec_name,
                delta_nonzero,
            ) in entries_at_layer:
                if int(delta_cpu.shape[0]) != hidden_dim:
                    raise ValueError(
                        f"MiniMaxH3SteerEncoder: vector {vec_name!r} has hidden_dim={delta_cpu.shape[0]}, "
                        f"but this encoder's hidden_dim={hidden_dim} (expected Qwen3-VL-32B 5120-d)."
                    )
                bm_cpu, bm_gpu, has_any, row_pos = _get_batch_mask(
                    spec_idx, target, protect_dialogue, batch_size, seq_len, x.device
                )
                if not has_any or bm_gpu is None:
                    continue
                active_at_layer.append(
                    (
                        spec_idx,
                        delta_cpu,
                        u_hat_cpu,
                        bn_l,
                        lw_l,
                        s_val,
                        er_beta,
                        body_frac_v,
                        er_l,
                        bm_cpu,
                        bm_gpu,
                        row_pos,
                        delta_nonzero,
                    )
                )

            if not active_at_layer:
                return output

            x32 = x.to(dtype=torch.float32)
            add_delta = torch.zeros_like(x32)
            hit_count_cpu = torch.zeros((batch_size, seq_len), dtype=torch.int32)
            bn_acc_cpu = torch.zeros((batch_size, seq_len), dtype=torch.float32)
            frac_w_acc_cpu = torch.zeros((batch_size, seq_len), dtype=torch.float32)
            touched = torch.zeros((batch_size, seq_len), dtype=torch.bool, device=x.device)

            for (
                _spec_idx,
                delta_cpu,
                _u_hat_cpu,
                bn_l,
                lw_l,
                _s_val,
                _er_beta,
                body_frac_v,
                _er_l,
                bm_cpu,
                bm_gpu,
                _row_pos,
                delta_nonzero,
            ) in active_at_layer:
                if not delta_nonzero:
                    continue
                d = delta_cpu.to(device=x.device, dtype=torch.float32)
                add_delta[bm_gpu] = add_delta[bm_gpu] + d
                hit_count_cpu[bm_cpu] += 1
                bn_acc_cpu[bm_cpu] += float(bn_l)
                frac_w_acc_cpu[bm_cpu] += float(body_frac_v) * float(lw_l)
                touched |= bm_gpu

            multi_mask_cpu = hit_count_cpu >= 2
            if bool(multi_mask_cpu.any().item()):
                multi_units = [
                    item[2]
                    for item in active_at_layer
                    if abs(float(item[5])) >= 1e-6 and bool((item[9] & multi_mask_cpu).any().item())
                ]
                has_distinct = False
                for ia in range(len(multi_units)):
                    for ib in range(ia + 1, len(multi_units)):
                        if abs(float(torch.dot(multi_units[ia], multi_units[ib]).item())) < 1.0 - 1e-4:
                            has_distinct = True
                            break
                    if has_distinct:
                        break
                if has_distinct:
                    hc_m = hit_count_cpu[multi_mask_cpu].to(dtype=torch.float32)
                    mean_bn = bn_acc_cpu[multi_mask_cpu] / hc_m
                    mean_w_frac = frac_w_acc_cpu[multi_mask_cpu] / hc_m
                    knee = (MIDLAYER_STACK_KNEE_MULT * mean_w_frac * mean_bn).to(device=x.device)
                    ceil = (MIDLAYER_STACK_CEIL_MULT * mean_w_frac * mean_bn).to(device=x.device)
                    multi_mask = multi_mask_cpu if x.device.type == "cpu" else multi_mask_cpu.to(device=x.device)
                    vecs_m = add_delta[multi_mask]
                    norms_m = torch.linalg.vector_norm(vecs_m, dim=-1)
                    span = (ceil - knee).clamp_min(1e-6)
                    capped = knee + span * torch.tanh((norms_m - knee) / span)
                    scale_over = capped / norms_m.clamp_min(1e-9)
                    scale_m = torch.where(norms_m > knee, scale_over, torch.ones_like(norms_m))
                    add_delta[multi_mask] = vecs_m * scale_m.unsqueeze(-1)

            x_new = x32 + add_delta

            # Stratified contractive Pole-A erasure with per-layer Peer-ROS and clamped union SVD
            # grouped by exact active-eraser tuple per token so overlapping non-identical masks unify cleanly.
            for b in range(batch_size):
                er_candidates: list[
                    tuple[int, torch.Tensor, float, tuple[torch.Tensor, torch.Tensor, float], torch.Tensor, list[int]]
                ] = []
                for item in active_at_layer:
                    (
                        spec_idx,
                        _delta_cpu,
                        u_hat_cpu,
                        _bn_l,
                        _lw_l,
                        s_val,
                        er_beta,
                        _body_frac_v,
                        er_l,
                        bm_cpu,
                        _bm_gpu,
                        row_pos,
                        _delta_nonzero,
                    ) = item
                    if er_l is None:
                        continue
                    if s_val < -1e-6 or er_beta < 1e-6:
                        continue
                    eff_beta = min(max(er_beta, 0.0), 1.0)
                    pos_b = row_pos[b]
                    if len(pos_b) < 2:
                        continue
                    er_candidates.append((spec_idx, u_hat_cpu, eff_beta, er_l, bm_cpu[b], pos_b))

                if not er_candidates:
                    continue

                pos_to_cidxs: dict[int, list[int]] = {}
                for c_idx, (_si, _uh, _eb, _el, _bm_b_cpu, pos_b) in enumerate(er_candidates):
                    for pos in pos_b:
                        pos_to_cidxs.setdefault(int(pos), []).append(c_idx)
                eq_groups: dict[tuple[int, ...], list[int]] = {}
                for pos, c_idxs in pos_to_cidxs.items():
                    eq_groups.setdefault(tuple(c_idxs), []).append(pos)

                for c_tuple, pos_list in eq_groups.items():
                    pos_sorted = sorted(pos_list)
                    idx_t = torch.tensor(pos_sorted, dtype=torch.long, device=x.device)
                    w_blocks: list[torch.Tensor] = []
                    fast_single: tuple[torch.Tensor, torch.Tensor] | None = None
                    max_bn = 0.0

                    for c_idx in c_tuple:
                        spec_idx, u_hat_j, eff_beta, er_l, _bm_b_cpu, _pos_b = er_candidates[c_idx]
                        vr_j, diag_j, bn_j = er_l
                        peer_u = [
                            other_item[2]
                            for other_item in active_at_layer
                            if other_item[0] != spec_idx
                            and abs(float(other_item[5])) >= 1e-6
                            and bool(other_item[9][b, pos_sorted].any().item())
                            and abs(float(torch.dot(u_hat_j, other_item[2]).item())) < 1.0 - 1e-4
                        ]
                        if peer_u:
                            ros = orthogonalize_erasure_against_holds(vr_j, diag_j, peer_u)
                            if ros is None:
                                continue
                            vr_j, diag_j = ros
                        max_bn = max(max_bn, float(bn_j))
                        d_scaled = (eff_beta * diag_j.to(dtype=torch.float64)).clamp(0.0, 1.0)
                        if len(c_tuple) == 1:
                            fast_single = (vr_j.to(dtype=torch.float32), d_scaled.to(dtype=torch.float32))
                        else:
                            w_blocks.append(torch.sqrt(d_scaled).unsqueeze(-1) * vr_j.to(dtype=torch.float64))

                    if fast_single is not None:
                        vr_u = fast_single[0].to(device=x.device, dtype=torch.float32)
                        d_u = fast_single[1].to(device=x.device, dtype=torch.float32)
                    elif w_blocks:
                        w_mat = torch.cat(w_blocks, dim=0)
                        if float(torch.linalg.matrix_norm(w_mat).item()) <= 1e-12:
                            continue
                        _u_svd, s_vals, vh = torch.linalg.svd(w_mat, full_matrices=False)
                        d_union = (s_vals ** 2).clamp(0.0, 1.0)
                        keep = d_union > 1e-9
                        if not bool(keep.any()):
                            continue
                        vr_u = vh[keep].to(device=x.device, dtype=torch.float32)
                        d_u = d_union[keep].to(device=x.device, dtype=torch.float32)
                    else:
                        continue

                    rows_pre = x32[b, idx_t]
                    if len(pos_sorted) >= 2:
                        span_mean = rows_pre.mean(dim=0, keepdim=True)
                    else:
                        union_bm_cpu = er_candidates[c_tuple[0]][4]
                        for c_idx in c_tuple[1:]:
                            union_bm_cpu = union_bm_cpu | er_candidates[c_idx][4]
                        union_bm = union_bm_cpu if x.device.type == "cpu" else union_bm_cpu.to(device=x.device)
                        span_mean = x32[b, union_bm].mean(dim=0, keepdim=True)
                    centered = rows_pre - span_mean
                    e_raw = ((centered @ vr_u.T) * d_u.unsqueeze(0)) @ vr_u
                    e_rms_t = torch.sqrt((e_raw ** 2).sum(dim=-1).mean())
                    valid = torch.isfinite(e_rms_t) & (e_rms_t > 1e-9)
                    cap_rms = MIDLAYER_ERASURE_MAX_BODY_FRAC * max_bn
                    if cap_rms > 0.0:
                        e_cap_t = torch.clamp(cap_rms / e_rms_t.clamp_min(1e-9), max=1.0)
                    else:
                        e_cap_t = torch.ones_like(e_rms_t)
                    e_step = torch.where(valid, e_cap_t * e_raw, torch.zeros_like(e_raw))
                    x_new[b, idx_t] = x_new[b, idx_t] - e_step
                    touched[b, idx_t] |= valid

            x_out = torch.where(touched.unsqueeze(-1), x_new.to(dtype=x.dtype), x)
            if start_offset == 0:
                x_out[:, 0, :] = x[:, 0, :]
            return (x_out, *output[1:]) if is_tuple else x_out

        return _hook

    for layer_num, layer_entries in sorted(by_layer.items()):
        handles.append(
            modules[_lens.hook_index(layer_num, depth)].register_forward_hook(_make_hook(layer_entries))
        )
    prev_depth = int(getattr(_ACTIVE_CONTEXT_LOCAL, "depth", 0))
    _ACTIVE_CONTEXT_LOCAL.depth = prev_depth + 1
    try:
        yield
    finally:
        _ACTIVE_CONTEXT_LOCAL.depth = prev_depth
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
        if not cur_specs or getattr(_ACTIVE_CONTEXT_LOCAL, "depth", 0) > 0:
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
    for spec, _vec, _deltas, _ew, _umap, _emap, target, _eb in active:
        full_mask = resolve_midlayer_row_mask(
            entries,
            full_tags,
            clip,
            target=target,
            protect_dialogue=bool(spec.protect_dialogue),
            span_text=str(spec.span_text or ""),
        )
        sliced = full_mask[start_offset : start_offset + suffix_len].clone()
        if int(sliced.numel()) != suffix_len:
            raise RuntimeError(
                f"MiniMaxH3SteerEncoder: ref suffix mask length {sliced.numel()} != {suffix_len}"
            )
        suffix_masks.append(sliced)
    return midlayer_steer_context(
        clip,
        [item[0] for item in active],
        precomputed_masks=suffix_masks,
        start_offset=start_offset,
    )


def canonical_midlayer_routing(routing: Any) -> dict[str, Any]:
    """Normalize a `RoutingSpec`, routing dict, or `None` into the canonical v3 metadata dict."""
    if routing is None:
        base: dict[str, Any] = {}
    elif hasattr(routing, "to_dict") and callable(routing.to_dict):
        base = dict(routing.to_dict())
    elif isinstance(routing, Mapping):
        base = dict(routing)
    else:
        base = {}
    bus = str(base.get("bus") or "look").strip() or "look"
    target = str(base.get("target") or "scene_only").strip() or "scene_only"
    default_fams = (
        ("video",)
        if (bus == "audio" or target == "soundscape_only")
        else CANONICAL_FAMILIES
    )
    fams = list(normalize_families(base.get("families"), default=default_fams))
    raw_fields = base.get("fields")
    fields = (
        [str(f).strip() for f in raw_fields if str(f).strip()]
        if isinstance(raw_fields, (list, tuple))
        else []
    )
    raw_des = base.get("default_erasure_strength")
    des: float | None = max(0.0, min(1.0, float(raw_des))) if raw_des is not None else None
    has_pure_erasure = des is not None and des > 0.0
    raw_ds = base.get("default_strength")
    if raw_ds is not None and (abs(float(raw_ds)) >= 1e-9 or has_pure_erasure):
        eff_ds = float(raw_ds)
    else:
        eff_ds = float(MIDLAYER_DEFAULT_STRENGTH)
    out: dict[str, Any] = {
        "bus": bus,
        "regime": str(base.get("regime") or "a").strip() or "a",
        "target": target,
        "fields": fields,
        "streams": str(base.get("streams") or "both").strip() or "both",
        "block_band": str(base.get("block_band") or "all").strip() or "all",
        "needs_ref_release": bool(base.get("needs_ref_release", False)),
        "families": fams,
        "default_strength": eff_ds,
    }
    if des is not None:
        out["default_erasure_strength"] = des
    return out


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


def _compute_snr_layer_weights(
    layer_pair_cos: Sequence[float],
    *,
    gamma: float = MIDLAYER_SNR_GAMMA,
    max_weight: float = MIDLAYER_MAX_LAYER_WEIGHT,
) -> torch.Tensor:
    """Compute water-filling SNR layer weights (mean == 1.0, max <= max_weight)."""
    n = len(layer_pair_cos)
    if n == 0:
        return torch.zeros((0,), dtype=torch.float32)
    cos_t = torch.tensor([float(c) for c in layer_pair_cos], dtype=torch.float64)
    if float(cos_t.max().item()) <= 0.02:
        return torch.ones((n,), dtype=torch.float32)
    g = float(gamma)
    raw = cos_t.clamp(min=0.0) ** g
    if float(raw.sum().item()) <= 1e-12:
        return torch.ones((n,), dtype=torch.float32)
    cap = max(1.0, float(max_weight))
    w = raw * (float(n) / float(raw.sum().item()))
    pinned = torch.zeros((n,), dtype=torch.bool)
    for _ in range(32):
        over = (~pinned) & (w >= cap - 1e-9)
        if not bool(over.any()):
            break
        pinned |= over
        w[pinned] = cap
        free = (~pinned) & (raw > 0.0)
        rem = float(n) - cap * float(pinned.sum().item())
        if not bool(free.any()) or rem <= 1e-12:
            break
        free_sum = float(raw[free].sum().item())
        if free_sum <= 1e-12:
            break
        w[free] = raw[free] * (rem / free_sum)
    total = float(w.sum().item())
    if not math.isfinite(total) or total <= 1e-12:
        return torch.ones((n,), dtype=torch.float32)
    return (w * (float(n) / total)).to(dtype=torch.float32).contiguous()


def _select_stratified_anchor_layers(
    steer_layers: Sequence[int],
    layer_pair_cos: Sequence[float],
    k: int = MIDLAYER_ERASURE_ANCHOR_COUNT,
) -> tuple[int, ...]:
    """Split `steer_layers` into `min(k, L)` contiguous bands and pick peak-PairCos per band."""
    n = len(steer_layers)
    if n == 0:
        return ()
    m = min(max(1, int(k)), n)
    picked: list[int] = []
    for b in range(m):
        lo = (b * n) // m
        hi = ((b + 1) * n) // m
        best_idx = lo
        best_cos = float(layer_pair_cos[lo]) if lo < len(layer_pair_cos) else 0.0
        for idx in range(lo + 1, hi):
            c = float(layer_pair_cos[idx]) if idx < len(layer_pair_cos) else 0.0
            if c > best_cos:
                best_cos = c
                best_idx = idx
        picked.append(int(steer_layers[best_idx]))
    return tuple(sorted(set(picked)))


def _build_midlayer_layer_erasure(
    a_centered: torch.Tensor,
    b_centered: torch.Tensor,
    *,
    hold_basis_l: torch.Tensor | None = None,
    max_rank: int = MIDLAYER_ERASURE_MAX_RANK,
    ridge_rel: float = MIDLAYER_ERASURE_RIDGE_REL,
    contrastive_alpha: float = MIDLAYER_ERASURE_CONTRASTIVE_ALPHA,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Build `(vr [r, D], diag [r])` at one layer via hold-orthogonalized Contrastive PCA."""
    if a_centered.ndim != 2 or b_centered.ndim != 2 or a_centered.shape[0] < 2:
        return None
    a_c = a_centered.detach().to(device="cpu", dtype=torch.float64)
    b_c = b_centered.detach().to(device="cpu", dtype=torch.float64)
    if hold_basis_l is not None and hold_basis_l.numel() > 0:
        bh = hold_basis_l.detach().to(device="cpu", dtype=torch.float64)
        a_c = a_c - (a_c @ bh.T) @ bh
        b_c = b_c - (b_c @ bh.T) @ bh

    c_alpha = float(contrastive_alpha)
    if c_alpha > 0.0 and b_c.shape[0] >= 2:
        joint = torch.cat([a_c, b_c], dim=0)
        _uj, sj, vhj = torch.linalg.svd(joint, full_matrices=False)
        if sj.numel() > 0 and float(sj[0].item()) > 1e-12:
            q_mat = vhj[sj > 1e-9 * sj[0]]
            aq = a_c @ q_mat.T
            bq = b_c @ q_mat.T
            cov_a = (aq.T @ aq) / float(a_c.shape[0])
            cov_b = (bq.T @ bq) / float(b_c.shape[0])
            c_mat = cov_a - c_alpha * cov_b
            c_mat = 0.5 * (c_mat + c_mat.T)
            evals, evecs = torch.linalg.eigh(c_mat)
            order = torch.argsort(evals, descending=True)
            evals = evals[order]
            evecs = evecs[:, order]
            if evals.numel() > 0 and float(evals[0].item()) > 1e-12:
                n_pos = int((evals > 1e-9 * evals[0]).sum().item())
                r = min(int(max_rank), n_pos)
                if r >= 1:
                    vr = (evecs[:, :r].T @ q_mat).contiguous()
                    vr_q, _ = torch.linalg.qr(vr.T, mode="reduced")
                    vr = vr_q.T.contiguous()
                    lam = float(ridge_rel) * float(evals[0].item())
                    ev_top = evals[:r]
                    diag = (ev_top / (ev_top + lam)).clamp(0.0, 1.0).contiguous()
                    return vr.to(dtype=torch.float32).contiguous(), diag.to(dtype=torch.float32).contiguous()

    _u, s_vals, vh = torch.linalg.svd(a_c, full_matrices=False)
    if s_vals.numel() == 0 or float(s_vals[0].item()) <= 1e-12:
        return None
    n_pos = int((s_vals > 1e-9 * s_vals[0]).sum().item())
    r = min(int(max_rank), n_pos)
    if r < 1:
        return None
    vr = vh[:r].contiguous()
    lam = float(ridge_rel) * float(s_vals[0].item() ** 2)
    s_sq = s_vals[:r] ** 2
    diag = (s_sq / (s_sq + lam)).clamp(0.0, 1.0).contiguous()
    return vr.to(dtype=torch.float32).contiguous(), diag.to(dtype=torch.float32).contiguous()


def extract_midlayer_vectors_batch(
    clip: Any,
    pair_sets: Sequence[tuple[Any, str]],
    *,
    layers: Sequence[int] = MIDLAYER_DEFAULT_LAYERS,
    body_frac_per_layer: float = MIDLAYER_BODY_FRAC_PER_LAYER,
    snr_gamma: float = MIDLAYER_SNR_GAMMA,
    max_layer_weight: float = MIDLAYER_MAX_LAYER_WEIGHT,
    build_erasure: bool = True,
    erasure_anchors: int = MIDLAYER_ERASURE_ANCHOR_COUNT,
    erasure_rank: int = MIDLAYER_ERASURE_MAX_RANK,
    erasure_contrastive_alpha: float = MIDLAYER_ERASURE_CONTRASTIVE_ALPHA,
    max_batch_tokens: int = 3072,
    max_batch_size: int = 24,
    progress_cb=None,
) -> list[MidLayerVector]:
    """Extract SNR-weighted mid-layer vectors + stratified Pole-A erasers in one batched GPU pass."""
    from .math_ops import hold_basis, project_out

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
        layer_pair_cos_vals: list[float] = []
        hold_basis_by_layer: dict[int, torch.Tensor] = {}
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
            diffs_proj = diffs_mat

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
                    hold_basis_by_layer[l] = basis
                    bh64 = basis.detach().to(device="cpu", dtype=torch.float64)
                    diffs_proj = diffs_mat - (diffs_mat @ bh64.T) @ bh64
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
                l50_pair_cos, _ = _pairwise_cos_summary(diffs_proj)
            if l in steer_layers:
                pc_l, sc_l = _pairwise_cos_summary(diffs_proj)
                layer_pair_cos_vals.append(pc_l)
                if l == mid_layer:
                    mid_pair_cos, mid_split_cos = pc_l, sc_l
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

        layer_pair_cos_t = torch.tensor(layer_pair_cos_vals, dtype=torch.float32)
        if len(p_idx) >= 2:
            layer_weight_t = _compute_snr_layer_weights(
                layer_pair_cos_vals,
                gamma=float(snr_gamma),
                max_weight=float(max_layer_weight),
            )
        else:
            layer_weight_t = torch.ones((len(steer_layers),), dtype=torch.float32)

        peak_pos = int(torch.argmax(layer_weight_t).item()) if layer_weight_t.numel() > 0 else 0
        peak_layer = int(steer_layers[peak_pos]) if steer_layers else int(mid_layer)

        erasure_layers_out: tuple[int, ...] = ()
        erasure_vr_out: torch.Tensor | None = None
        erasure_diag_out: torch.Tensor | None = None
        erasure_mean_diag = 0.0
        max_active_rank = 0
        if build_erasure and len(p_idx) >= MIDLAYER_ERASURE_MIN_PAIRS and len(steer_layers) >= 1:
            cand_anchors = _select_stratified_anchor_layers(
                steer_layers,
                layer_pair_cos_vals,
                k=int(erasure_anchors),
            )
            built_layers: list[int] = []
            built_vrs: list[torch.Tensor] = []
            built_diags: list[torch.Tensor] = []
            diag_means: list[float] = []
            r_cap = max(1, int(erasure_rank))
            for al in cand_anchors:
                a_rows_list = []
                b_rows_list = []
                for (ia, ib, pw), (sa, sb) in zip(p_idx, pair_slices):
                    ha = per_text_layers[ia][al].to(dtype=torch.float64)
                    hb = per_text_layers[ib][al].to(dtype=torch.float64)
                    ha_mean = ha[1:].mean(dim=0, keepdim=True) if ha.shape[0] > 1 else ha.mean(dim=0, keepdim=True)
                    hb_mean = hb[1:].mean(dim=0, keepdim=True) if hb.shape[0] > 1 else hb.mean(dim=0, keepdim=True)
                    w_scale = math.sqrt(abs(float(pw))) if float(pw) != 0.0 else 1.0
                    a_rows_list.append((ha[sa] - ha_mean) * w_scale)
                    b_rows_list.append((hb[sb] - hb_mean) * w_scale)
                a_c_all = torch.cat(a_rows_list, dim=0)
                b_c_all = torch.cat(b_rows_list, dim=0)
                er_res = _build_midlayer_layer_erasure(
                    a_c_all,
                    b_c_all,
                    hold_basis_l=hold_basis_by_layer.get(al),
                    max_rank=r_cap,
                    ridge_rel=MIDLAYER_ERASURE_RIDGE_REL,
                    contrastive_alpha=float(erasure_contrastive_alpha),
                )
                if er_res is None:
                    continue
                vr_l, diag_l = er_res
                r_got = int(vr_l.shape[0])
                max_active_rank = max(max_active_rank, r_got)
                vr_pad = torch.zeros((r_cap, vr_l.shape[1]), dtype=torch.float32)
                diag_pad = torch.zeros((r_cap,), dtype=torch.float32)
                vr_pad[:r_got] = vr_l
                diag_pad[:r_got] = diag_l
                built_layers.append(int(al))
                built_vrs.append(vr_pad)
                built_diags.append(diag_pad)
                diag_means.append(float(diag_l.mean().item()))
            if built_layers:
                erasure_layers_out = tuple(built_layers)
                erasure_vr_out = torch.stack(built_vrs, dim=0).contiguous()
                erasure_diag_out = torch.stack(built_diags, dim=0).contiguous()
                erasure_mean_diag = sum(diag_means) / len(diag_means)

        rt_dict = canonical_midlayer_routing(getattr(ps, "routing", None))
        eff_ds = float(rt_dict["default_strength"])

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
            "recommended_strength": eff_ds,
            "routing": rt_dict,
            "erasure_config": (
                {
                    "anchors": int(erasure_anchors),
                    "max_rank": int(erasure_rank),
                    "contrastive_alpha": float(erasure_contrastive_alpha),
                }
                if build_erasure
                else {
                    "anchors": 0,
                    "max_rank": 0,
                    "contrastive_alpha": 0.0,
                }
            ),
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
                "snr_min_weight": round(float(layer_weight_t.min().item()), 4),
                "snr_max_weight": round(float(layer_weight_t.max().item()), 4),
                "snr_peak_layer": int(peak_layer),
                "erasure_anchor_layers": list(erasure_layers_out),
                "erasure_rank": int(max_active_rank),
                "erasure_mean_diag": round(erasure_mean_diag, 4),
            },
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        prov = getattr(ps, "provenance", None)
        if isinstance(prov, Mapping) and prov:
            metadata["provenance"] = dict(prov)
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
                layer_weight=layer_weight_t,
                layer_pair_cos=layer_pair_cos_t,
                erasure_layers=erasure_layers_out,
                erasure_vr=erasure_vr_out,
                erasure_diag=erasure_diag_out,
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
                    _comfy_io.Combo.Input(
                        "layer_weighting",
                        options=list(MIDLAYER_LAYER_WEIGHTING_MODES),
                        default=MIDLAYER_DEFAULT_LAYER_WEIGHTING,
                        optional=True,
                        tooltip=(
                            "'snr' weights each layer by its empirical PairCos SNR profile "
                            "(water-filled up to 2.0x, mean=1.0); 'flat' applies uniform v1 weights."
                        ),
                    ),
                    _comfy_io.Float.Input(
                        "erasure_strength",
                        default=MIDLAYER_ERASURE_DEFAULT_STRENGTH,
                        min=0.0,
                        max=1.0,
                        step=0.05,
                        optional=True,
                        tooltip=(
                            "Soft stratified mid-layer Pole-A erasure weight for contradicting prompt cues "
                            "(default 0.35; 0.0 disables erasure; strength=0.0 with erasure_strength>0 runs pure Pole-A erasure)."
                        ),
                    ),
                    _comfy_io.String.Input(
                        "span_text",
                        default="",
                        optional=True,
                        tooltip=(
                            "Optional prompt substring(s) (pipe-separated, e.g. 'a man in a bright yellow raincoat') "
                            "restricting L15..L36 steering strictly to those token spans at 1.0x cost. Chain multiple "
                            "nodes with distinct span_text phrases for zero-bleed multi-subject steering in one pass. "
                            "Leave empty to steer all rows selected by target."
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
            layer_weighting=MIDLAYER_DEFAULT_LAYER_WEIGHTING,
            erasure_strength=MIDLAYER_ERASURE_DEFAULT_STRENGTH,
            span_text="",
        ):
            vec_name = str(vector or "none").strip()
            s = float(strength)
            lw_mode = str(layer_weighting or MIDLAYER_DEFAULT_LAYER_WEIGHTING).strip().lower()
            er_scale = min(
                1.0,
                max(
                    0.0,
                    float(
                        MIDLAYER_ERASURE_DEFAULT_STRENGTH
                        if erasure_strength is None
                        else erasure_strength
                    ),
                ),
            )
            span_clean = str(span_text or "").strip()

            is_bypass = (not vec_name or vec_name == "none" or (abs(s) < 1e-6 and er_scale < 1e-6))
            if is_bypass:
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
                layer_weighting=lw_mode,
                erasure_strength=er_scale,
                span_text=span_clean,
            )
            steered_clip = apply_midlayer_to_clip(clip, spec)
            n_active = len(get_clip_midlayer_specs(steered_clip))
            if s < -1e-6 and er_scale >= 1e-6:
                er_telemetry = f"0.00(disabled:neg_strength,req={er_scale:.2f})"
            elif s < -1e-6:
                er_telemetry = "0.00"
            else:
                er_telemetry = f"{er_scale:.2f}"
            span_bit = f" span={span_clean!r}" if span_clean else ""
            info = (
                f"midlayer steer: {loaded.name} strength={s:+.2f} "
                f"layers=L{lo}..L{hi} target={resolved_target} "
                f"protect_dialogue={bool(protect_dialogue)} "
                f"weighting={lw_mode} erasure={er_telemetry}{span_bit} stack={n_active}"
            )
            logger.info("[h3-midlayer] %s", info)
            return _comfy_io.NodeOutput(steered_clip, info)
else:
    MiniMaxH3SteerEncoder = None  # type: ignore[assignment]
